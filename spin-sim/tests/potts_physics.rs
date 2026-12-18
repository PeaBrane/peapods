//! One-step stationarity on a square. Restore independent exact draws at
//! distinct step indices so Pearson's test never sees correlated chain samples.

use rand::distributions::{Distribution, WeightedIndex};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256StarStar;
use spin_sim::potts::{Algorithm, Potts};

const TRIALS: usize = 32_768;
const EDGES: [(usize, usize); 8] = [
    (0, 2),
    (0, 1),
    (1, 3),
    (1, 0),
    (2, 0),
    (2, 3),
    (3, 1),
    (3, 2),
];
const OPEN: u8 = 0b0010_0111;

fn mask(bonds: &[bool]) -> u8 {
    bonds.iter().rev().fold(0, |m, &b| (m << 1) | u8::from(b))
}

fn product_weight(bonds: u8, edges: u8, p: f64) -> f64 {
    if bonds & !edges != 0 {
        return 0.0;
    }
    p.powi(bonds.count_ones() as i32) * (1.0 - p).powi((edges ^ bonds).count_ones() as i32)
}

fn check_law(case: &str, weights: &[f64], counts: &[usize]) {
    let scale = TRIALS as f64 / weights.iter().sum::<f64>();
    let mut chi2 = 0.0;
    let mut bins = 0;
    for (i, (&weight, &count)) in weights.iter().zip(counts).enumerate() {
        if weight == 0.0 {
            assert_eq!(count, 0, "{case}: impossible state {i}");
            continue;
        }
        let expected = weight * scale;
        assert!(
            expected >= 5.0,
            "{case}: only {expected} expected in bin {i}"
        );
        chi2 += (count as f64 - expected).powi(2) / expected;
        bins += 1;
    }
    // Upper chi-square tail bound with x=16, conservative even for 15 d.f.
    let df = f64::from(bins - 1);
    let limit = df + 2.0 * (16.0 * df).sqrt() + 32.0;
    assert!(chi2 < limit, "{case}: chi²={chi2:.2}, limit={limit:.2}");
}

#[test]
fn real_q_sweeps_preserve_the_full_random_cluster_law() {
    for (algorithm, q, p) in [
        (Algorithm::Sweeny, 0.5_f64, 0.38),
        (Algorithm::Sweeny, 1.0, 0.39),
        (Algorithm::Sweeny, 2.5, 0.55),
        (Algorithm::Cm, 1.0, 0.39),
        (Algorithm::Cm, 2.5, 0.55),
    ] {
        for periodic in [false, true] {
            let edges = if periodic { u8::MAX } else { OPEN };
            let weights: Vec<_> = (0..=u8::MAX)
                .map(|b| {
                    // Only connectivity collapses parallel pairs. Both copies
                    // contribute independently to the Bernoulli weight.
                    let sides = [(0, 4), (1, 3), (2, 6), (5, 7)]
                        .iter()
                        .filter(|&&(i, j)| b & ((1 << i) | (1 << j)) != 0)
                        .count();
                    let components = (4 - sides as i32).max(1);
                    product_weight(b, edges, p) * q.powi(components)
                })
                .collect();
            let law = WeightedIndex::new(&weights).unwrap();
            let mut rng = Xoshiro256StarStar::seed_from_u64(873);
            let mut chain = Potts::new([2, 2], periodic, q, p, algorithm, 77).unwrap();
            let mut counts = [0; 256];
            for i in 0..TRIALS {
                // Percolation must give a fresh product draw even from empty.
                let b = if q == 1.0 { 0 } else { law.sample(&mut rng) };
                let bonds: [bool; 8] = std::array::from_fn(|j| b & (1 << j) != 0);
                chain.restore(i as u64, &bonds, &[]).unwrap();
                chain.step();
                counts[mask(chain.bonds()) as usize] += 1;
            }
            check_law(
                &format!("{algorithm:?} q={q} periodic={periodic}"),
                &weights,
                &counts,
            );
        }
    }
}

#[test]
fn spin_updates_take_boltzmann_draws_to_the_joint_edwards_sokal_law() {
    for (q, beta, periodic) in [(2_u32, 0.30_f64, true), (3, 0.86, false)] {
        let edges = if periodic { u8::MAX } else { OPEN };
        let p = 1.0 - (if q == 2 { -2.0 * beta } else { -beta }).exp();
        let mut colors = Vec::new();
        let mut spin_weights = Vec::new();
        let mut joint = Vec::new();
        for code in 0..q.pow(4) {
            let c: [u32; 4] = std::array::from_fn(|i| code / q.pow(i as u32) % q);
            let matching = mask(&EDGES.map(|(i, j)| c[i] == c[j])) & edges;
            let equal = f64::from(matching.count_ones());
            // Unit Ising interactions s_i s_j = 2·1{equal} - 1 at q=2.
            let score = if q == 2 {
                2.0 * equal - f64::from(edges.count_ones())
            } else {
                equal
            };
            spin_weights.push((beta * score).exp());
            colors.push(c);
            for b in 0..=u8::MAX {
                joint.push(if b & !matching == 0 {
                    product_weight(b, edges, p)
                } else {
                    0.0
                });
            }
        }
        let law = WeightedIndex::new(&spin_weights).unwrap();
        for algorithm in [Algorithm::Sw, Algorithm::Wolff] {
            let mut rng = Xoshiro256StarStar::seed_from_u64(194);
            let mut chain = Potts::new([2, 2], periodic, q.into(), p, algorithm, 39).unwrap();
            let mut counts = vec![0; joint.len()];
            for i in 0..TRIALS {
                let c = &colors[law.sample(&mut rng)];
                chain.restore(i as u64, &[false; 8], c).unwrap();
                chain.step();
                chain.refresh_bonds();
                let code = chain.colors().iter().rev().fold(0, |id, &c| q * id + c);
                counts[256 * code as usize + mask(chain.bonds()) as usize] += 1;
            }
            let spin_counts: Vec<_> = counts
                .as_chunks::<256>()
                .0
                .iter()
                .map(|row| row.iter().sum())
                .collect();
            check_law(
                &format!("{algorithm:?} q={q} spins"),
                &spin_weights,
                &spin_counts,
            );
            check_law(&format!("{algorithm:?} q={q} joint"), &joint, &counts);
        }
    }
}

#[test]
fn one_move_from_aligned_spins_or_an_empty_graph() {
    // Stationarity alone would also accept a chain that never moves.
    let q: f64 = 3.0;
    let p: f64 = 0.6;
    let bridge_closed = q * (1.0 - p) / (p + q * (1.0 - p));
    for (algorithm, probability) in [
        (Algorithm::Sw, 1.0 - 1.0 / q),
        (Algorithm::Wolff, (1.0 - p).powi(2)),
        (Algorithm::Cm, p / q.powi(2)),
        (Algorithm::Sweeny, bridge_closed.powi(4)),
    ] {
        let mut chain = Potts::new([2, 2], false, q, p, algorithm, 12).unwrap();
        let zeros = vec![0; chain.colors().len()];
        let mut hits = 0;
        for i in 0..TRIALS {
            chain.restore(i as u64, &[false; 8], &zeros).unwrap();
            chain.step();
            let hit = match algorithm {
                Algorithm::Sw => chain.colors()[0] != 0,
                Algorithm::Wolff => chain.colors().iter().filter(|&&c| c != 0).count() == 1,
                Algorithm::Cm => chain.bonds()[0],
                Algorithm::Sweeny => !chain.bonds().iter().any(|&b| b),
            };
            hits += usize::from(hit);
        }
        let mean = probability * TRIALS as f64;
        let sd = (mean * (1.0 - probability)).sqrt();
        assert!(
            (hits as f64 - mean).abs() < 6.0 * sd,
            "{algorithm:?}: {hits} vs {mean:.1}"
        );
    }
}
