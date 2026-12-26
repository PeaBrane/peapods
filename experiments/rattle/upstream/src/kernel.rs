//! Shared Rust / Rattle implementation of the pilot's 2D seeded sweep.
use super::*;
use std::io::{self, Write};

pub struct Batch {
    pub workers: usize,
    pub count: usize,
    pub width: usize,
    pub height: usize,
    pub sweeps: usize,
    pub seed: u64,
    pub bonds: Vec<i8>,
    row: [i64; 9],
}

impl Batch {
    pub fn read() -> Batch {
        let args: Vec<_> = std::env::args().collect();
        let workers = args[1].parse::<usize>().unwrap();
        let count = args[2].parse::<usize>().unwrap();
        let width = args[3].parse::<usize>().unwrap();
        let height = args[4].parse::<usize>().unwrap();
        let sweeps = args[5].parse::<usize>().unwrap();
        let seed = args[6].parse::<u64>().unwrap();
        assert!(workers == 1 || workers == 4);
        assert!(count > 0 && count <= 256 && sweeps <= 10000);
        assert!(width >= 3 && width <= 256 && height >= 3 && height <= 256);
        let mut row = [0; 9];
        for i in 0..9 {
            row[i] = args[i + 7].parse::<i64>().unwrap();
        }
        let mut bonds = Vec::with_capacity(2 * width * height);
        for i in 0..2 * width * height {
            bonds.push(if splitmix(seed ^ i as u64) >> 63 == 0 {
                -1
            } else {
                1
            });
        }
        Batch {
            workers,
            count,
            width,
            height,
            sweeps,
            seed,
            bonds,
            row,
        }
    }
}

pub struct Output {
    pub spins: Vec<i8>,
    pub interaction: i64,
    pub magnetization: i64,
    pub next: [u64; 4],
}

#[inline]
fn adjacent(i: usize, len: usize) -> (usize, usize) {
    let next = if i + 1 == len { 0 } else { i + 1 };
    let prev = if i == 0 { len - 1 } else { i - 1 };
    (next, prev)
}

pub fn replica(b: &Batch, id: usize) -> Output {
    let seed = splitmix(b.seed ^ 0x53A9_17E1_4C2D_8B6F ^ splitmix(id as u64));
    let mut rng = Xoshiro256StarStar::seed_from_u64(seed);
    let w = b.width;
    let h = b.height;
    let mut spins = Vec::with_capacity(w * h);
    let mut magnetization = 0i64;
    for _ in 0..w * h {
        let spin = if rng.next_u64() >> 63 == 0 { -1i8 } else { 1 };
        magnetization += spin as i64;
        spins.push(spin);
    }
    let mut interaction = 0i64;
    let j = &b.bonds;
    for y in 0..h {
        let (down, _) = adjacent(y, h);
        for x in 0..w {
            let (right, _) = adjacent(x, w);
            let i = y * w + x;
            interaction += (spins[i]
                * (spins[down * w + x] * j[2 * i] + spins[y * w + right] * j[2 * i + 1]))
                as i64;
        }
    }
    for _ in 0..b.sweeps {
        for y in 0..h {
            let (down, up) = adjacent(y, h);
            let row = y * w;
            let mut left = spins[row + w - 1] as i32;
            for x in 0..w {
                let i = row + x;
                let (right, west) = adjacent(x, w);
                let draw = (rng.next_u64() >> 2) as i64;
                let spin = spins[i] as i32;
                let field = (spins[down * w + x] * j[2 * i]
                    + spins[up * w + x] * j[2 * (up * w + x)]
                    + spins[row + right] * j[2 * i + 1]) as i32;
                let gain = -spin * field - left * (spin * j[2 * (row + west) + 1] as i32);
                let mask = -((draw < b.row[(gain + 4) as usize]) as i32);
                interaction += (2 * (gain & mask)) as i64;
                magnetization -= ((2 * spin) & mask) as i64;
                left = spin ^ (mask & -2);
                spins[i] = left as i8;
            }
        }
    }
    let next = [
        rng.next_u64(),
        rng.next_u64(),
        rng.next_u64(),
        rng.next_u64(),
    ];
    Output {
        spins,
        interaction,
        magnetization,
        next,
    }
}

pub fn emit(workers: usize, elapsed: u128, rows: &[Output]) {
    let mut out = io::stdout().lock();
    writeln!(out, "{} {}", workers, elapsed).unwrap();
    for row in rows {
        for &v in &row.next {
            out.write_all(&v.to_le_bytes()).unwrap();
        }
        out.write_all(&row.interaction.to_le_bytes()).unwrap();
        out.write_all(&row.magnetization.to_le_bytes()).unwrap();
        let bytes: Vec<_> = row.spins.iter().map(|&s| s as u8).collect();
        out.write_all(&bytes).unwrap();
    }
    out.flush().unwrap();
}
