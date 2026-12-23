//! Standalone unit-coupling sweep shared by rustc and Rattle's Rust dialect.
//! Spins and bonds stay in their wire format, with signed i8 arithmetic on load.

use std::io::{self, Read, StdinLock, Write};

struct System {
    rng: [u64; 4],
    thresholds: [i64; 13],
    spins: Vec<u8>,
    gain_sum: i64,
    magnetization: i64,
}

// Xoshiro256** followed by spin-sim's 62-bit uniform_draw.
#[inline]
fn draw(rng: &mut [u64; 4]) -> i64 {
    let [a, b, c, d] = *rng;
    let result = b.wrapping_mul(5).rotate_left(7).wrapping_mul(9);
    let c = c ^ a;
    let d = d ^ b;
    *rng = [a ^ d, b ^ c, c ^ b.wrapping_shl(17), d.rotate_left(45)];
    (result >> 2) as i64
}

// Each term is 0 or ±1. Gains fit in [-6, 6] and indices in [0, 12].
// Even 100_000 sweeps of 256³ sites add at most 6 * 100_000 * 256³
// in absolute value per system, so the wrapping operations below are exact.
#[inline]
fn attempt(system: &mut System, i: usize, field: i32, offset: i32) -> u8 {
    // Drawing first let Rattle compare directly against the threshold table.
    let x = draw(&mut system.rng);
    let current = &mut system.spins[i];
    let spin = *current as i8 as i32;
    let gain = (-spin).wrapping_mul(field);
    let threshold = system.thresholds[gain.wrapping_add(offset) as usize];
    // A true comparison sets all bits. XOR with -2 swaps +1 and -1.
    let mask = -((x < threshold) as i32);
    system.gain_sum = system.gain_sum.wrapping_add((gain & mask) as i64);
    system.magnetization = system
        .magnetization
        .wrapping_sub(((2 * spin) & mask) as i64);
    let new_spin = (spin ^ (mask & -2)) as u8;
    *current = new_spin;
    new_spin
}

#[inline]
fn adjacent(pos: usize, len: usize) -> (usize, usize) {
    let next = if pos + 1 == len { 0 } else { pos + 1 };
    let prev = if pos == 0 { len - 1 } else { pos - 1 };
    (next, prev)
}

#[inline]
fn term(spin: u8, bond: i8) -> i32 {
    (spin as i8 as i32) * (bond as i32)
}

// Forward and backward neighbors alternate. Every shape fits in 24 bits.
struct Site<const N: usize> {
    neighbor: [u32; N],
    coupling: [i8; N],
}

fn geometry<const N: usize>(shape: [usize; 3], bonds: &[u8]) -> Vec<Site<N>> {
    let ndim = N / 2;
    let n = shape[0] * shape[1] * shape[2];
    let mut sites = Vec::with_capacity(n);
    for i in 0..n {
        let mut site = Site {
            neighbor: [0; N],
            coupling: [0; N],
        };
        let mut stride = n;
        for axis in 0..ndim {
            let len = shape[axis];
            stride /= len;
            let pos = (i / stride) % len;
            let base = i - pos * stride;
            let (next, prev) = adjacent(pos, len);
            let back = base + prev * stride;
            site.neighbor[2 * axis] = (base + next * stride) as u32;
            site.neighbor[2 * axis + 1] = back as u32;
            site.coupling[2 * axis] = bonds[ndim * i + axis] as i8;
            // Both ends read the same forward bond, including across the seam.
            site.coupling[2 * axis + 1] = bonds[ndim * back + axis] as i8;
        }
        sites.push(site);
    }
    sites
}

fn visit<const K: usize, const N: usize>(systems: &mut [System; K], sites: &[Site<N>]) {
    // Only at a row boundary does the left neighbor still have its old spin.
    // For one system keep the draw state and totals local across the row updates.
    if K == 1 {
        let system = &mut systems[0];
        let mut rng = system.rng;
        let mut sum = system.gain_sum;
        let mut dm = system.magnetization;
        let s = &mut system.spins;
        let mut prev = 0i32;
        for (i, site) in sites.iter().enumerate() {
            let x = draw(&mut rng);
            let n = &site.neighbor;
            let c = &site.coupling;
            let j = n[N - 1] as usize;
            let left = if j > i { s[j] as i8 as i32 } else { prev };
            let mut h = term(s[n[0] as usize], c[0])
                + term(s[n[1] as usize], c[1])
                + term(s[n[2] as usize], c[2]);
            if N == 6 {
                h += term(s[n[4] as usize], c[4]) + term(s[n[3] as usize], c[3]);
            }
            let bond = c[N - 1] as i32;
            let spin = s[i] as i8 as i32;
            let gain = if N == 4 {
                // Both products can start before the preceding flip is known.
                let bias = -spin * h;
                let weight = spin * bond;
                bias - left * weight
            } else {
                (-spin).wrapping_mul(h + left * bond)
            };
            let threshold = system.thresholds[gain.wrapping_add(N as i32) as usize];
            let mask = -((x < threshold) as i32);
            sum = sum.wrapping_add((gain & mask) as i64);
            dm = dm.wrapping_sub(((2 * spin) & mask) as i64);
            prev = spin ^ (mask & -2);
            s[i] = prev as u8;
        }
        system.rng = rng;
        system.gain_sum = sum;
        system.magnetization = dm;
        return;
    }
    // Interleave independent systems to share the site data.
    let mut prev = [0u8; K];
    for (i, site) in sites.iter().enumerate() {
        for k in 0..K {
            let system = &mut systems[k];
            let s = &system.spins;
            let n = &site.neighbor;
            let c = &site.coupling;
            let j = n[N - 1] as usize;
            let left = if j > i { s[j] } else { prev[k] };
            let mut h = term(s[n[0] as usize], c[0])
                + term(s[n[1] as usize], c[1])
                + term(s[n[2] as usize], c[2])
                + term(left, c[N - 1]);
            if N == 6 {
                h += term(s[n[4] as usize], c[4]) + term(s[n[3] as usize], c[3]);
            }
            prev[k] = attempt(system, i, h, N as i32);
        }
    }
}

fn read_size(input: &mut StdinLock<'_>) -> usize {
    let mut bytes = [0u8; 4];
    input.read_exact(&mut bytes).unwrap();
    u32::from_le_bytes(bytes) as usize
}

fn read_word(input: &mut StdinLock<'_>) -> u64 {
    let mut bytes = [0u8; 8];
    input.read_exact(&mut bytes).unwrap();
    u64::from_le_bytes(bytes)
}

fn read_bytes(input: &mut StdinLock<'_>, n: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; n];
    input.read_exact(&mut bytes).unwrap();
    bytes
}

fn run<const K: usize>(input: &mut StdinLock<'_>, ndim: usize, shape: [usize; 3], sweeps: usize) {
    let ns = shape[0] * shape[1] * shape[2];
    let bonds = read_bytes(input, ns * ndim);
    assert!(bonds.iter().all(|&b| b == 255 || b <= 1));
    let mut systems: [System; K] = std::array::from_fn(|_| {
        let mut rng = [0u64; 4];
        for word in &mut rng {
            *word = read_word(input);
        }
        let mut thresholds = [0i64; 13];
        for entry in &mut thresholds[..4 * ndim + 1] {
            *entry = read_word(input) as i64;
        }
        let spins = read_bytes(input, ns);
        assert!(spins.iter().all(|&s| s == 255 || s == 1));
        System {
            rng,
            thresholds,
            spins,
            gain_sum: 0,
            magnetization: 0,
        }
    });

    if ndim == 2 {
        let sites = geometry::<4>(shape, &bonds);
        for _ in 0..sweeps {
            visit::<K, 4>(&mut systems, &sites);
        }
    } else {
        let sites = geometry::<6>(shape, &bonds);
        for _ in 0..sweeps {
            visit::<K, 6>(&mut systems, &sites);
        }
    }

    let mut output = io::stdout().lock();
    for system in &systems {
        for word in system.rng {
            output.write_all(&word.to_le_bytes()).unwrap();
        }
        // A flip with gain g = -s h raises -H by 2g.
        output
            .write_all(&(2 * system.gain_sum).to_le_bytes())
            .unwrap();
        output
            .write_all(&system.magnetization.to_le_bytes())
            .unwrap();
        output.write_all(&system.spins).unwrap();
    }
    output.flush().unwrap();
}

fn main() {
    let mut input = io::stdin().lock();
    let ndim = read_size(&mut input);
    let d0 = read_size(&mut input);
    let d1 = read_size(&mut input);
    let d2 = read_size(&mut input);
    let k = read_size(&mut input);
    let sweeps = read_size(&mut input);
    assert!((3..=256).contains(&d0) && (3..=256).contains(&d1));
    assert!((ndim == 2 && d2 == 1) || (ndim == 3 && (3..=256).contains(&d2)));
    assert!(sweeps <= 100_000);
    let shape = [d0, d1, d2];
    match k {
        1 => run::<1>(&mut input, ndim, shape, sweeps),
        2 => run::<2>(&mut input, ndim, shape, sweeps),
        3 => run::<3>(&mut input, ndim, shape, sweeps),
        4 => run::<4>(&mut input, ndim, shape, sweeps),
        _ => panic!("expected 1 to 4 systems"),
    }
}
