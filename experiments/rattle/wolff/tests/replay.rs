// The Python harness includes the live Peapods implementation and geometry.
use geometry::Lattice;

fn compare_all_graphs() {
    let lattice = Lattice::new(vec![3, 3]);
    let mut stack = Vec::with_capacity(9);
    let mut rank = [usize::MAX; 9];
    let mut queue = [usize::MAX; 9];
    for mask in 0..1u32 << 18 {
        let active: [bool; 18] = std::array::from_fn(|k| mask & (1 << k) != 0);
        for seed in 0..9 {
            let mut seen = [false; 9];
            production::dfs_cluster(&lattice, seed, &mut seen, &mut stack, |i, j, d, fwd| {
                active[2 * if fwd { i } else { j } + d]
            });
            let t = grow(3, 9, seed, &active, &mut rank, &mut queue);
            assert_eq!(t, seen.iter().filter(|&&v| v).count());
            assert_eq!(rank.map(|x| x != 0), seen, "seed {seed}, mask {mask}");
            for (k, &i) in queue[..t].iter().enumerate() {
                assert_eq!(rank[i], k + 1);
            }
        }
    }
}

fn replay(
    w: usize,
    root: u64,
    system: u64,
    threshold: u64,
    s: &[bool],
    bonds: &[i8],
    expected_mask: &[bool],
    expected_spins: &[bool],
    expected_rng: [u64; 4],
    expected: (usize, usize, i64, i64),
) {
    let n = s.len();
    let mut rng = stream(root, system);
    let mut a = vec![true; 2 * n];
    let mut m = vec![usize::MAX; n];
    let mut q = vec![usize::MAX; n];
    let mut u = vec![false; n];
    let result = try_step(
        w, n, s, bonds, threshold, &mut rng, &mut a, &mut m, &mut q, &mut u,
    );
    assert_eq!(result, expected);
    assert_eq!(a, expected_mask);
    assert_eq!(u, expected_spins);
    assert_eq!(rng, expected_rng);
    let mut back = vec![false; n];
    assert_eq!(flip(&u, &m, &mut back), -result.3);
    assert_eq!(back, s);
    assert_eq!(change(w, n, &u, &back, bonds, &m), -result.2);
}

// Exact transition matrix at p = 3/4. All nine horizontal bonds and the
// vertical cycle in column zero are present. The other six bonds are absent.
fn check_transition_matrix() {
    let lattice = Lattice::new(vec![3, 3]);
    let bonds = [1, 1, 0, -1, 0, 1, 1, -1, 0, 1, 0, 1, -1, 1, 0, 1, 0, 1];
    let mut paths = vec![vec![0u64; 512]; 512];
    let mut weights = [0u64; 512];
    let mut m = [0; 9];
    let mut q = [0; 9];
    let mut u = [false; 9];
    for x in 0..512 {
        let spins: [bool; 9] = std::array::from_fn(|i| x & (1 << i) != 0);
        let mut satisfied = 0u32;
        for (k, &coupling) in bonds.iter().enumerate() {
            let i = k / 2;
            let j = lattice.neighbor_fwd(i, k % 2);
            if coupling != 0 && (spins[i] == spins[j]) == (coupling > 0) {
                satisfied |= 1 << k;
            }
        }
        let eligible = satisfied.count_ones();
        weights[x] = 4u64.pow(eligible);
        let mut mask = satisfied;
        loop {
            // On each satisfied bond 3 choices activate and 1 leaves it shut.
            // Each unsatisfied bond contributes 4 choices regardless of the mask.
            let ways = 3u64.pow(mask.count_ones()) * 4u64.pow(12 - eligible);
            let active: [bool; 18] = std::array::from_fn(|k| mask & (1 << k) != 0);
            for seed in 0..9 {
                grow(3, 9, seed, &active, &mut m, &mut q);
                flip(&spins, &m, &mut u);
                let y = u
                    .iter()
                    .rev()
                    .fold(0usize, |acc, &v| 2 * acc + usize::from(v));
                paths[x][y] += ways;
            }
            if mask == 0 {
                break;
            }
            mask = (mask - 1) & satisfied;
        }
        assert_eq!(paths[x].iter().sum::<u64>(), 9 * 4u64.pow(12));
    }
    for x in 0..512 {
        for y in 0..512 {
            assert_eq!(
                weights[x] * paths[x][y],
                weights[y] * paths[y][x],
                "{x} -> {y}"
            );
        }
    }
}
