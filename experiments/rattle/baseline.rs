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

#[inline]
fn attempt(system: &mut System, i: usize, field: i32, offset: i32) {
    let spin = system.spins[i] as i8 as i32;
    let gain = -spin * field;
    let threshold = system.thresholds[(gain + offset) as usize];
    let flip = (draw(&mut system.rng) < threshold) as i32;
    system.gain_sum += (gain * flip) as i64;
    system.magnetization -= (2 * spin * flip) as i64;
    system.spins[i] = (spin * (1 - 2 * flip)) as u8;
}

#[inline]
fn adjacent(pos: usize, len: usize) -> (usize, usize) {
    let next = if pos + 1 == len { 0 } else { pos + 1 };
    let prev = if pos == 0 { len - 1 } else { pos - 1 };
    (next, prev)
}

#[inline]
fn term(spin: u8, bond: u8) -> i32 {
    (spin as i8 as i32) * (bond as i8 as i32)
}

// Each backward bond is the forward bond stored at the previous site.
fn square<const K: usize>(systems: &mut [System; K], bonds: &[u8], height: usize, width: usize) {
    for y in 0..height {
        let (down, up) = adjacent(y, height);
        let row = y * width;
        for x in 0..width {
            let (right, left) = adjacent(x, width);
            let i = row + x;
            for system in systems.iter_mut() {
                let s = &system.spins;
                let h = term(s[down * width + x], bonds[2 * i])
                    + term(s[up * width + x], bonds[2 * (up * width + x)])
                    + term(s[row + right], bonds[2 * i + 1])
                    + term(s[row + left], bonds[2 * (row + left) + 1]);
                attempt(system, i, h, 4);
            }
        }
    }
}

fn cubic<const K: usize>(systems: &mut [System; K], bonds: &[u8], shape: [usize; 3]) {
    let [d0, d1, d2] = shape;
    for x in 0..d0 {
        let (xf, xb) = adjacent(x, d0);
        for y in 0..d1 {
            let (yf, yb) = adjacent(y, d1);
            let row = (x * d1 + y) * d2;
            let xf_row = (xf * d1 + y) * d2;
            let xb_row = (xb * d1 + y) * d2;
            let yf_row = (x * d1 + yf) * d2;
            let yb_row = (x * d1 + yb) * d2;
            for z in 0..d2 {
                let (zf, zb) = adjacent(z, d2);
                let i = row + z;
                for system in systems.iter_mut() {
                    let s = &system.spins;
                    let h = term(s[xf_row + z], bonds[3 * i])
                        + term(s[xb_row + z], bonds[3 * (xb_row + z)])
                        + term(s[yf_row + z], bonds[3 * i + 1])
                        + term(s[yb_row + z], bonds[3 * (yb_row + z) + 1])
                        + term(s[row + zf], bonds[3 * i + 2])
                        + term(s[row + zb], bonds[3 * (row + zb) + 2]);
                    attempt(system, i, h, 6);
                }
            }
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
    let mut systems: [System; K] = std::array::from_fn(|_| {
        let mut rng = [0u64; 4];
        for word in &mut rng {
            *word = read_word(input);
        }
        let mut thresholds = [0i64; 13];
        for entry in &mut thresholds[..4 * ndim + 1] {
            *entry = read_word(input) as i64;
        }
        System {
            rng,
            thresholds,
            spins: read_bytes(input, ns),
            gain_sum: 0,
            magnetization: 0,
        }
    });

    for _ in 0..sweeps {
        if ndim == 2 {
            square(&mut systems, &bonds, shape[0], shape[1]);
        } else {
            cubic(&mut systems, &bonds, shape);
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
    assert!(d0 >= 3 && d0 <= 256 && d1 >= 3 && d1 <= 256);
    assert!((ndim == 2 && d2 == 1) || (ndim == 3 && d2 >= 3 && d2 <= 256));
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
