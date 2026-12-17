//! Phase timing for the four native kernels, including end-to-end observations.
//! Run with cargo run --release -p spin-sim --example bench_potts.
use spin_sim::fk_observe::Observer;
use spin_sim::potts::{Algorithm, Potts};
use std::hint::black_box;
use std::time::{Duration, Instant};

fn bench(method: Algorithm, q: f64, l: usize, draws: usize) {
    let p = q.sqrt() / (1.0 + q.sqrt());
    let mut chain = Potts::new([l, l], true, q, p, method, 2026).unwrap();
    let mut observer = Observer::new(
        [l, l],
        true,
        &[0, l / 2, l * l / 2, l * l / 2 + l / 2],
        None,
    )
    .unwrap();
    // A few hundred single-cluster moves can leave most of a large grid untouched.
    let warmup = if method == Algorithm::Wolff {
        l * l
    } else {
        500
    };
    for _ in 0..warmup {
        chain.step();
    }
    let mut update = Duration::ZERO;
    let mut observe = Duration::ZERO;
    let mut check = 0_u64;
    for _ in 0..draws {
        let start = Instant::now();
        chain.step();
        update += start.elapsed();
        let start = Instant::now();
        let s = black_box(observer.sample(&mut chain).unwrap());
        observe += start.elapsed();
        check = check.rotate_left(9) ^ s.graph.n_open as u64 ^ (s.graph.largest as u64) << 32;
    }
    let us = |t: Duration| t.as_secs_f64() * 1e6 / draws as f64;
    println!(
        "{method:?} q={q} L={l} n={draws} update={:.2} us observation={:.2} us checksum={check:x}",
        us(update),
        us(observe)
    );
}

fn main() {
    // Wolff steps advance one cluster. Other kernels advance one sweep.
    for l in [32, 96] {
        for (method, q) in [
            (Algorithm::Sw, 3.0),
            (Algorithm::Wolff, 4.0),
            (Algorithm::Cm, 2.5),
            (Algorithm::Cm, 1.0),
        ] {
            bench(method, q, l, 2_000_000 / (l * l));
        }
    }
    bench(Algorithm::Sweeny, 0.7, 12, 500);
}
