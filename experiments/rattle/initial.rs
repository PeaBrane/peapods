//! Smoke test adapter for Peapods system seeding and random initial spins.
use rand::RngCore;
use spin_sim::{Lattice, Realization};
use std::io::{self, Write};

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let h: usize = args.next().unwrap().parse().unwrap();
    let w: usize = args.next().unwrap().parse().unwrap();
    let seed: u64 = args.next().unwrap().parse().unwrap();
    let system: usize = args.next().unwrap().parse().unwrap();
    assert!((3..=256).contains(&h) && (3..=256).contains(&w) && system < 16);
    let n = h * w;
    let lattice = Lattice::new(vec![h, w]);
    let mut r = Realization::new(&lattice, vec![1.0; 2 * n], &[1.0], system + 1, seed);
    let mut output = io::stdout().lock();
    for _ in 0..4 {
        output.write_all(&r.rngs[system].next_u64().to_le_bytes())?;
    }
    for &s in &r.spins[system * n..] {
        output.write_all(&[s as u8])?;
    }
    output.flush()
}
