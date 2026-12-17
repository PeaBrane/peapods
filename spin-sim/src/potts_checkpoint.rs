//! Portable versioned Potts/FK chain state. Random streams are indexed by
//! update number, so a checkpoint needs no implementation-specific RNG dump.

use crate::potts::{Algorithm, Potts};

const MAGIC: &[u8; 8] = b"PPOTTS\0\x01";
const HEADER: usize = 8 + 2 + 2 * 4 + 4 * 8;

// Detect accidental file corruption. This is not an authentication tag.
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |a, &b| {
        (a ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}

impl Potts {
    /// Encode a restart at an update boundary. Measurement accumulators are
    /// deliberately external so runs can be resumed with different observables.
    pub fn checkpoint(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            HEADER + self.bonds().len().div_ceil(8) + self.colors().len() * 2 + 8,
        );
        out.extend(MAGIC);
        out.push(match self.algorithm() {
            Algorithm::Sw => 0,
            Algorithm::Wolff => 1,
            Algorithm::Cm => 2,
            Algorithm::Sweeny => 3,
        });
        out.push(self.periodic().into());
        for n in self.shape() {
            out.extend((n as u32).to_le_bytes());
        }
        out.extend(self.q().to_le_bytes());
        out.extend(self.p().to_le_bytes());
        out.extend(self.seed().to_le_bytes());
        out.extend(self.steps().to_le_bytes());
        for group in self.bonds().chunks(8) {
            let mut bits = 0u8;
            for (i, &active) in group.iter().enumerate() {
                bits |= u8::from(active) << i;
            }
            out.push(bits);
        }
        for &color in self.colors() {
            out.extend((color as u16).to_le_bytes());
        }
        out.extend(checksum(&out).to_le_bytes());
        out
    }

    /// Decode only this format version. Validate the full length before
    /// allocating a lattice, even for a file with a valid checksum.
    pub fn from_checkpoint(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < HEADER + 8 || !bytes.starts_with(MAGIC) {
            return Err("invalid or unsupported Potts checkpoint".into());
        }
        let (data, digest) = bytes.split_at(bytes.len() - 8);
        if checksum(data).to_le_bytes() != digest {
            return Err("Potts checkpoint checksum mismatch".into());
        }
        let algorithm = match data[8] {
            0 => Algorithm::Sw,
            1 => Algorithm::Wolff,
            2 => Algorithm::Cm,
            3 => Algorithm::Sweeny,
            _ => return Err("invalid checkpoint algorithm".into()),
        };
        let periodic = match data[9] {
            0 => false,
            1 => true,
            _ => return Err("invalid checkpoint boundary".into()),
        };
        let dim = |i| u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
        let word = |i| u64::from_le_bytes(data[i..i + 8].try_into().unwrap());
        let shape = [dim(10), dim(14)];
        let q = f64::from_bits(word(18));
        let p = f64::from_bits(word(26));
        let seed = word(34);
        let steps = word(42);
        let slots = shape[0]
            .checked_mul(shape[1])
            .and_then(|n| n.checked_mul(2))
            .ok_or("checkpoint shape overflow")?;
        let n_bytes = slots.div_ceil(8);
        let color_bytes = if matches!(algorithm, Algorithm::Sw | Algorithm::Wolff) {
            slots
        } else {
            0
        };
        if data.len().checked_sub(HEADER + n_bytes) != Some(color_bytes) {
            return Err("checkpoint lattice size does not match payload".into());
        }
        let mut chain = Self::new(shape, periodic, q, p, algorithm, seed)?;
        let (bits, labels) = data[HEADER..].split_at(n_bytes);
        if !slots.is_multiple_of(8) && bits[n_bytes - 1] >> (slots % 8) != 0 {
            return Err("invalid checkpoint padding".into());
        }
        let bonds: Vec<_> = (0..slots)
            .map(|i| bits[i / 8] & (1 << (i % 8)) != 0)
            .collect();
        let colors: Vec<_> = labels
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| u32::from(u16::from_le_bytes(b)))
            .collect();
        chain.restore(steps, &bonds, &colors)?;
        Ok(chain)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuation_preserves_the_entire_trajectory() {
        for (algorithm, q) in [
            (Algorithm::Sw, 3.),
            (Algorithm::Wolff, 4.),
            (Algorithm::Cm, 1.7),
            (Algorithm::Sweeny, 0.6),
        ] {
            for periodic in [false, true] {
                let mut a = Potts::new([5, 3], periodic, q, 0.53, algorithm, u64::MAX).unwrap();
                for _ in 0..17 {
                    a.step();
                }
                let mut b = Potts::from_checkpoint(&a.checkpoint()).unwrap();
                assert_eq!(a.checkpoint(), b.checkpoint());
                for _ in 0..29 {
                    a.step();
                    b.step();
                    a.refresh_bonds();
                    b.refresh_bonds();
                    assert_eq!(a.bonds(), b.bonds());
                    assert_eq!(a.colors(), b.colors());
                }
            }
        }
    }

    #[test]
    fn rejects_corrupt_truncated_or_inconsistent_files() {
        let mut bytes = Potts::new([3, 3], false, 2., 0.5, Algorithm::Sw, 8)
            .unwrap()
            .checkpoint();
        for i in 0..bytes.len() {
            assert!(Potts::from_checkpoint(&bytes[..i]).is_err());
        }
        bytes[10] ^= 1;
        assert!(Potts::from_checkpoint(&bytes).is_err());
        let n = bytes.len() - 8;
        let digest = checksum(&bytes[..n]).to_le_bytes();
        bytes[n..].copy_from_slice(&digest);
        assert!(Potts::from_checkpoint(&bytes).is_err());
    }
}
