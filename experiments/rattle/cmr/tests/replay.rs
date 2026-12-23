// test_cmr.py inserts the production searches at the two markers below.
use std::cell::{RefCell, RefMut};

const D: i64 = 1 << 62;

// Keep the production *sp_ptr.add(i) syntax, with bounds and borrow checks.
struct Spins(Vec<RefCell<i8>>);

impl Spins {
    fn add(&self, i: usize) -> RefMut<'_, i8> {
        self.0[i].borrow_mut()
    }
}

pub(crate) struct Xoshiro256StarStar {
    state: [u64; 4],
    draws: usize,
}

impl Xoshiro256StarStar {
    fn new(state: [u64; 4]) -> Self {
        Self { state, draws: 0 }
    }

    fn next_u64(&mut self) -> u64 {
        self.draws += 1;
        let s = &mut self.state;
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }
}

fn spin(up: bool) -> i8 {
    if up {
        1
    } else {
        -1
    }
}

fn compare(
    w: usize,
    a: &[bool],
    b: &[bool],
    bonds: &[i8],
    initial: [u64; 4],
    seed: usize,
    k: u8,
    pb: i64,
    pr: i64,
) -> (usize, usize, usize) {
    let n_spins = a.len();
    let lattice = &Lattice::new(vec![n_spins / w, w]);
    let n_neighbors = lattice.n_neighbors;
    let couplings: Vec<_> = bonds.iter().copied().map(f32::from).collect();
    let (base_a, base_b) = (0, n_spins);
    let sp_ptr = Spins(a.iter().chain(b).map(|&p| RefCell::new(spin(p))).collect());
    let rng = &mut Xoshiro256StarStar::new(initial);
    let supplied = |unit| BondSampler {
        neg_rate: f64::NAN,
        unit,
    };
    let blue_bond = supplied(pb);
    let red_bond = supplied(pr);
    // @cmr

    let (mut x, mut y) = (a.to_vec(), b.to_vec());
    let mut state = initial;
    let mut blue = vec![usize::MAX; n_spins];
    let mut grey = blue.clone();
    let mut stack = blue.clone();
    let result = cmr(
        w, n_spins, seed, &mut x, &mut y, bonds, pb, pr, k, &mut state, &mut blue, &mut grey,
        &mut stack,
    );
    let case = format!("w={w} n={n_spins} seed={seed} k={k} pb={pb} pr={pr} rng={initial:?}");
    let expected = (blue_draws, rng.draws - blue_draws, tally.moved_sites);
    assert_eq!(result, expected, "{case}");
    assert_eq!(state, rng.state, "{case}");
    for i in 0..n_spins {
        assert_eq!(blue[i] > 0, in_blue[i], "{case} blue[{i}]");
        assert_eq!(grey[i] > 0, in_cluster[i], "{case} grey[{i}]");
        assert_eq!(spin(x[i]), *sp_ptr.add(i), "{case} a[{i}]");
        assert_eq!(spin(y[i]), *sp_ptr.add(n_spins + i), "{case} b[{i}]");
    }

    // Identical replicas have no red edges. With k=2 only replica a
    // retains the blue flip, so it must match the Ising FK Wolff move.
    if a == b && k == 2 {
        let rng = &mut Xoshiro256StarStar::new(initial);
        let axis = ();
        let bond = E::bond_at(blue_bond);
        let mut spin_slice: Vec<_> = a.iter().copied().map(spin).collect();
        // @fk
        assert_eq!(result, (rng.draws, 0, visited), "{case}");
        assert_eq!(blue_state, rng.state, "{case}");
        assert_eq!(
            x.iter().copied().map(spin).collect::<Vec<_>>(),
            spin_slice,
            "{case}"
        );
        assert_eq!(y, b, "{case}");
        assert_eq!(in_blue, in_cluster, "{case}");
    }
    result
}

fn regressions() {
    let initial = [1, 2, 3, 4];
    let a = [true; 9];
    let mut b = a;
    b[1] = false;
    b[2] = false;
    // 0 -> 3 blue, 0 -> 1 red, 1 -> 2 blue after red. The negative
    // 3 -> 4 edge becomes doubly satisfied after the flip but must be skipped.
    let mut bonds = [0; 18];
    bonds[0] = 1;
    bonds[1] = 1;
    bonds[3] = 1;
    bonds[7] = -1;
    let check = |pb, pr, k| compare(3, &a, &b, &bonds, initial, 0, k, pb, pr);
    let mut rng = Xoshiro256StarStar::new(initial);
    let first = uniform_draw(&mut rng);
    let second = uniform_draw(&mut rng);
    assert_eq!(check(first, 0, 1), (1, 1, 1));
    assert_eq!(check(first + 1, 0, 1), (1, 1, 2));
    assert_eq!(check(D, second, 1), (1, 1, 2));
    assert_eq!(check(D, second + 1, 1), (1, 2, 4));
    assert_eq!(check(0, D, 2), (1, 2, 2));
    assert_eq!(check(D, D, 3), (1, 2, 2));
    assert_eq!(compare(3, &a, &a, &[1; 18], initial, 0, 2, D, D), (8, 0, 9));
    assert_eq!(compare(3, &a, &a, &[1; 18], initial, 0, 3, D, D), (8, 0, 0));
}

fn exercise(h: usize, w: usize, root: u64, system: u64, initial: [u64; 4]) {
    assert_eq!(stream(root, system), initial);
    let n = h * w;
    let mut data = Xoshiro256StarStar::new([root, system, 1, 2]);
    let a: Vec<_> = (0..n).map(|_| data.next_u64() >> 63 != 0).collect();
    let b: Vec<_> = (0..n).map(|_| data.next_u64() >> 63 != 0).collect();
    let bonds: Vec<_> = (0..2 * n)
        .map(|_| (data.next_u64() % 3) as i8 - 1)
        .collect();
    let thermal = (
        BondSampler::new(4.0, 2.25).unit,
        BondSampler::new(2.0, 2.25).unit,
    );
    for seed in 0..n {
        for (pb, pr) in [(0, 0), (D, D), (D / 2, D / 4), thermal] {
            for k in 1..=3 {
                compare(w, &a, &b, &bonds, initial, seed, k, pb, pr);
            }
            compare(w, &a, &a, &bonds, initial, seed, 2, pb, pr);
        }
    }
}
