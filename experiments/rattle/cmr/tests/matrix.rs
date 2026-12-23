// Four sites of a 3x3 torus. The other sites have no bonds and never move.
// Each entry gives two local vertices, the Peapods forward slot, and J.
const SITES: [usize; 4] = [0, 1, 4, 3];
const EDGES: [(usize, usize, usize, i8); 4] =
    [(0, 1, 1, 1), (1, 2, 2, 1), (2, 3, 7, -1), (3, 0, 0, 1)];

// Replace only the generator with a tape of four independent base-4 digits.
fn draw(tape: &mut [u64; 4]) -> i64 {
    assert!(tape[1] < 4, "more draws than bonds");
    let next = (tape[0] & 3) as i64;
    tape[0] >>= 2;
    tape[1] += 1;
    next
}

fn level(pair: usize, i: usize, j: usize, sign: i8) -> usize {
    let different = (pair >> i) ^ (pair >> j);
    [0, 4]
        .into_iter()
        .filter(|&shift| ((different >> shift) & 1 == 0) == (sign > 0))
        .count()
}

// Eager reference. Give each edge its own digit, then take transitive
// closures without a stack or an intermediate spin flip.
fn eager(pair: usize, seed: usize, tape: usize, red: usize) -> usize {
    let mut blue = 1 << seed;
    let mut grey = blue;
    loop {
        let before = (blue, grey);
        for (e, &(i, j, _, sign)) in EDGES.iter().enumerate() {
            let t = level(pair, i, j, sign);
            let digit = (tape >> (2 * e)) & 3;
            if digit >= [0, red, 3][t] {
                continue;
            }
            let endpoints = (1 << i) | (1 << j);
            if grey & endpoints != 0 {
                grey |= endpoints;
            }
            if t == 2 && blue & endpoints != 0 {
                blue |= endpoints;
            }
        }
        if before == (blue, grey) {
            return blue | (grey << 4);
        }
    }
}

fn pack(bits: [usize; 9]) -> usize {
    SITES
        .iter()
        .enumerate()
        .map(|(i, &site)| usize::from(bits[site] != 0) << i)
        .sum()
}

fn matrix(seed: usize, k: u8, red: usize) -> bool {
    let mut bonds = [0; 18];
    for &(_, _, slot, sign) in &EDGES {
        bonds[slot] = sign;
    }
    let mut flux = vec![[0usize; 256]; 256];
    for (pair, row) in flux.iter_mut().enumerate() {
        let mut expected = [0i32; 256];
        let mut weight = 1;
        for &(i, j, _, sign) in &EDGES {
            weight *= [1, 4 - red, 4][level(pair, i, j, sign)];
        }
        for tape in 0..256 {
            expected[eager(pair, seed, tape, red)] += 1;
            let (mut a, mut b) = ([false; 9], [false; 9]);
            for (i, &site) in SITES.iter().enumerate() {
                a[site] = pair & (1 << i) != 0;
                b[site] = pair & (16 << i) != 0;
            }
            let (mut blue, mut grey) = ([0; 9], [0; 9]);
            let mut words = [tape as u64, 0, 0, 0];
            cmr(
                3,
                9,
                SITES[seed],
                &mut a,
                &mut b,
                &bonds,
                3,
                red as i64,
                k,
                &mut words,
                &mut blue,
                &mut grey,
                &mut [0; 9],
            );
            expected[pack(blue) | (pack(grey) << 4)] -= 1;
            let next = pack(a.map(usize::from)) | (pack(b.map(usize::from)) << 4);
            row[next] += weight;
        }
        assert_eq!(expected, [0; 256], "pair={pair} seed={seed} k={k}");
    }
    (0..256).all(|i| (0..i).all(|j| flux[i][j] == flux[j][i]))
}

fn main() {
    for seed in 0..4 {
        for k in 1..=3 {
            assert!(matrix(seed, k, 2), "seed={seed} k={k}");
        }
    }
    // The same two traversals still agree with incompatible cutoffs, but
    // the weighted transition matrix need no longer be symmetric.
    assert!(!matrix(0, 1, 1));
}
