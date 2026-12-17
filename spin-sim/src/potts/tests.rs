use super::{Algorithm::*, Potts};
use rand::distributions::{Distribution, WeightedIndex};
use rand::{RngCore, SeedableRng};
use rand_xoshiro::{SplitMix64, Xoshiro256StarStar};

#[test]
fn independent_percolation_replicas_do_not_repeat_transposed_draws() {
    let mut samples = std::collections::HashSet::new();
    for i in 0..8 {
        let seed = SplitMix64::seed_from_u64(i).next_u64();
        let mut chain = Potts::new([8, 8], true, 1., 0.5, Cm, seed).unwrap();
        for _ in 0..8 {
            chain.step();
            assert!(samples.insert(chain.bonds().to_vec()));
        }
    }
}

#[test]
fn refuses_frozen_interior_transitions() {
    for (method, q, p) in [
        (Cm, 1e20, 0.5),
        (Sweeny, 1e-40, 1e-20),
        (Sweeny, 1e-25, 0.4),
    ] {
        assert!(Potts::new([2, 2], false, q, p, method, 0).is_err());
    }
}

#[test]
fn sample_refreshes_wolff_graph_and_reuses_observer_between_chains() {
    let mut observer = crate::fk_observe::Observer::new([2, 2], true, &[], None).unwrap();
    let mut chain = Potts::new([2, 2], true, 2., 0.5, Wolff, 0).unwrap();
    chain.restore(7, &[true; 8], &[0, 1, 1, 0]).unwrap();
    let sample = observer.sample(&mut chain).unwrap();
    let spin = sample.spin.unwrap();
    assert_eq!(
        (sample.graph.n_open, spin.energy, spin.magnetization),
        (0, 0., 0.)
    );
    chain.restore(7, &[false; 8], &[1; 4]).unwrap();
    let spin = observer.sample(&mut chain).unwrap().spin.unwrap();
    assert_eq!((spin.energy, spin.magnetization), (-2., 1.));
    let mut fk = Potts::new([2, 2], true, 1., 1., Cm, 0).unwrap();
    assert!(observer.sample(&mut fk).unwrap().spin.is_none());
}

#[test]
fn rejects_bad_domains_before_allocating() {
    for shape in [[1, 3], [4, 0], [usize::MAX, 2], [100_000, 100_000]] {
        assert!(Potts::new(shape, true, 2.0, 0.5, Sw, 1).is_err());
    }
    for (method, q) in [
        (Sw, 1.0),
        (Wolff, 2.25),
        (Sw, 65537.0),
        (Cm, 0.8),
        (Sweeny, 0.0),
        (Sweeny, -1.0),
        (Cm, f64::INFINITY),
        (Sweeny, f64::NAN),
    ] {
        assert!(Potts::new([3, 2], true, q, 0.4, method, 1).is_err());
    }
    for p in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(Potts::new([2, 2], true, 2.0, p, Sw, 0).is_err());
    }
}

#[test]
fn endpoints_and_open_boundary_padding() {
    let physical = [
        true, true, true, true, true, false, false, true, false, true, false, false,
    ];
    for method in [Sw, Wolff, Cm, Sweeny] {
        let spin = matches!(method, Sw | Wolff);
        let mut full = Potts::new([2, 3], false, 2.0, 1.0, method, 43).unwrap();
        let mut empty = Potts::new([2, 3], false, 2.0, 0.0, method, 43).unwrap();
        let before = empty.colors().to_vec();
        let old = full.colors().to_vec();
        for chain in [&mut full, &mut empty] {
            chain.step();
            chain.refresh_bonds();
            assert_eq!(chain.n_edges(), 7);
            assert_eq!(chain.colors().is_empty(), !spin);
        }
        assert_eq!(full.bonds(), physical);
        assert_eq!(full.equal_edges(), spin.then_some(7));
        assert_eq!(empty.bonds(), [false; 12]);
        assert!(empty.restore(3, full.bonds(), full.colors()).is_err());
        assert!(full.restore(3, empty.bonds(), empty.colors()).is_err());
        if method == Wolff {
            assert!(old.iter().zip(full.colors()).all(|(a, b)| a != b));
            assert_eq!(
                before
                    .iter()
                    .zip(empty.colors())
                    .filter(|(a, b)| a != b)
                    .count(),
                1
            );
        }
    }
}

#[test]
fn checkpoint_replay_independent_of_observation_times() {
    for (method, q) in [(Sw, 4.0), (Wolff, 3.0), (Cm, 1.35), (Sweeny, 0.65)] {
        let new = || Potts::new([5, 7], true, q, 0.55, method, 134).unwrap();
        let mut frequent = new();
        let mut sparse = new();
        for _ in 0..13 {
            frequent.step();
            frequent.refresh_bonds();
            sparse.step();
        }
        let mut resumed = new();
        resumed
            .restore(sparse.steps(), sparse.bonds(), sparse.colors())
            .unwrap();
        for _ in 0..17 {
            frequent.step();
            frequent.refresh_bonds();
            let snapshot = frequent.bonds().to_vec();
            frequent.refresh_bonds();
            assert_eq!(frequent.bonds(), snapshot);
            resumed.step();
            assert_eq!(resumed.colors(), frequent.colors());
        }
        resumed.refresh_bonds();
        assert_eq!(resumed.steps(), 30);
        assert_eq!(resumed.bonds(), frequent.bonds());
    }
}

#[test]
fn invalid_restore_is_atomic() {
    let mut chain = Potts::new([2, 2], false, 3.0, 0.5, Sw, 2).unwrap();
    let bonds = chain.bonds().to_vec();
    let colors = chain.colors().to_vec();
    assert!(chain.restore(2, &bonds[..7], &colors).is_err());
    assert!(chain.restore(2, &bonds, &[3; 4]).is_err());
    for slot in [3, 4, 6, 7] {
        let mut padded = [false; 8];
        padded[slot] = true;
        assert!(chain.restore(2, &padded, &[0; 4]).is_err());
    }
    let mut incompatible = [false; 8];
    incompatible[0] = true;
    assert!(chain.restore(2, &incompatible, &[0, 0, 1, 1]).is_err());
    assert_eq!(chain.bonds(), bonds);
    assert_eq!(chain.colors(), colors);
    assert_eq!(chain.steps(), 0);
}

const TRIALS: u64 = 12_000;

fn check_probability(observed: u64, expected: f64) {
    let rate = observed as f64 / TRIALS as f64;
    let sigma = (expected * (1.0 - expected) / TRIALS as f64).sqrt();
    assert!(
        (rate - expected).abs() <= 6.0 * sigma,
        "observed {rate}, expected {expected}"
    );
}

#[test]
fn wolff_parallel_edges_are_distinct_trials() {
    let p = 0.4;
    for periodic in [false, true] {
        let mut chain = Potts::new([2, 2], periodic, 3.0, p, Wolff, 42).unwrap();
        let original = [0, 1, 0, 1];
        let mut double = 0;
        for step in 0..TRIALS {
            chain.restore(step, &[false; 8], &original).unwrap();
            chain.step();
            let changed = chain
                .colors()
                .iter()
                .zip(&original)
                .filter(|(a, b)| a != b)
                .count();
            assert!((1..=2).contains(&changed));
            double += u64::from(changed == 2);
        }
        check_probability(double, if periodic { 1.0 - (1.0 - p).powi(2) } else { p });
    }
}

#[test]
fn sweeny_first_edge_conditions_on_every_other_edge() {
    let p = 0.35;
    for q in [0.4, 2.75] {
        let mut chain = Potts::new([2, 2], true, q, p, Sweeny, 3).unwrap();
        for alternate_path in [false, true] {
            let mut bonds = [false; 8];
            bonds[0] = true; // Must be excluded when testing connectivity.
            bonds[4] = alternate_path; // Parallel edge from site 2 to site 0.
            let mut open = 0;
            for step in 0..TRIALS {
                chain.restore(step, &bonds, &[]).unwrap();
                chain.step();
                open += u64::from(chain.bonds()[0]);
            }
            let bridge = p / (p + q * (1.0 - p));
            check_probability(open, if alternate_path { p } else { bridge });
        }
    }
}

#[test]
fn cm_draws_one_activation_per_component() {
    let p = 0.61;
    for q in [1.0, 1.7] {
        let mut chain = Potts::new([2, 2], true, q, p, Cm, 141).unwrap();
        for full in [false, true] {
            let mut open = 0;
            for step in 0..TRIALS {
                chain.restore(step, &[full; 8], &[]).unwrap();
                chain.step();
                open += u64::from(chain.bonds()[0]);
            }
            let expected = if full {
                1.0 - (1.0 - p) / q
            } else {
                p / q.powi(2)
            };
            check_probability(open, expected);
        }
    }
}

#[test]
fn sw_recolors_independent_components() {
    let p = 0.43;
    let q = 3.0;
    let mut chain = Potts::new([2, 2], true, q, p, Sw, 921).unwrap();
    let mut joined = 0;
    let mut same = 0;
    let mut third = 0;
    for step in 0..TRIALS {
        chain.restore(step, &[false; 8], &[0, 1, 0, 1]).unwrap();
        chain.step();
        let spins = chain.colors();
        assert!(!chain.bonds()[1] && !chain.bonds()[3]);
        let linked = chain.bonds()[0] || chain.bonds()[4];
        assert!(!linked || spins[0] == spins[2]);
        joined += u64::from(linked);
        same += u64::from(spins[0] == spins[2]);
        third += u64::from(spins[0] == 2);
    }
    let connected = 1.0 - (1.0 - p).powi(2);
    check_probability(joined, connected);
    check_probability(same, connected + (1.0 - connected) / q);
    check_probability(third, 1.0 / q);
}

#[test]
fn one_step_preserves_the_four_cycle_fk_law() {
    // At p = 1/2 each FK graph has mass q^k, each spin state has mass 2^#equal.
    // Sampling independent equilibrium inputs avoids a burn-in or autocorrelation estimate.
    let slots = [0, 1, 2, 5];
    let colors: Vec<_> = (0..81)
        .map(|s| [s % 3, s / 3 % 3, s / 9 % 3, s / 27])
        .collect();
    let spin_law = WeightedIndex::new(colors.iter().map(|&[a, b, c, d]| {
        1u32 << [a == b, a == c, b == d, c == d]
            .into_iter()
            .filter(|&v| v)
            .count()
    }))
    .unwrap();
    let mut rng = Xoshiro256StarStar::seed_from_u64(0x1bde);
    for (method, q) in [(Sw, 3.0_f64), (Wolff, 3.0), (Cm, 1.5), (Sweeny, 0.45)] {
        let mut chain = Potts::new([2, 2], false, q, 0.5, method, 1023).unwrap();
        let weights: Vec<_> = (0_u32..16)
            .map(|state| q.powi((4 - state.count_ones() as i32).max(1)))
            .collect();
        let fk_law = WeightedIndex::new(&weights).unwrap();
        let mut counts = [0; 16];
        for step in 0..TRIALS {
            if matches!(method, Sw | Wolff) {
                let spins = colors[spin_law.sample(&mut rng)];
                chain.restore(step, &[false; 8], &spins).unwrap();
            } else {
                let state = fk_law.sample(&mut rng);
                let mut bonds = [false; 8];
                for (bit, e) in slots.into_iter().enumerate() {
                    bonds[e] = state & (1 << bit) != 0;
                }
                chain.restore(step, &bonds, &[]).unwrap();
            }
            chain.step();
            chain.refresh_bonds();
            let index = slots.iter().enumerate().fold(0, |state, (bit, &e)| {
                state | (usize::from(chain.bonds()[e]) << bit)
            });
            counts[index] += 1;
        }
        let total = weights.iter().sum::<f64>();
        for (count, weight) in counts.into_iter().zip(weights) {
            check_probability(count, weight / total);
        }
    }
}
