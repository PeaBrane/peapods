// Replay overlapping blocks against a global energy scan and transitive closure.
// The reference copies spins between rows. The implementation returns slot IDs.
const N: usize = 12;
const Q: u64 = 1 << 31;
type Spins = [bool; N];
type Edges = [(usize, usize, i8); 2 * N];

fn unsatisfied(s: Spins, edges: &Edges) -> usize {
    edges
        .iter()
        .filter(|&&(i, j, sign)| (s[i] == s[j]) == (sign < 0) && sign != 0)
        .count()
}

fn reference_row(
    pair: &mut [Spins],
    edges: &Edges,
    m: u64,
    seed: usize,
    k: u8,
    sites: &[[[u64; 4]; N]],
    bonds: &[u64; 2 * N],
) {
    for (s, tape) in pair.iter_mut().zip(sites) {
        for (i, draws) in tape.iter().enumerate() {
            let before = unsatisfied(*s, edges);
            s[i] = !s[i];
            let cost = unsatisfied(*s, edges).saturating_sub(before);
            if draws[..cost].iter().any(|&x| x >= m) {
                s[i] = !s[i];
            }
        }
    }

    let mut blue = 1u32 << seed;
    let mut grey = blue;
    loop {
        let old = (blue, grey);
        for (&(i, j, sign), &word) in edges.iter().zip(bonds) {
            if sign == 0 {
                continue;
            }
            let level = pair.iter().filter(|s| (s[i] == s[j]) == (sign > 0)).count();
            let closed = [Q * Q, Q * m, m * m][level];
            if word >= Q * Q - closed {
                continue;
            }
            let mask = (1 << i) | (1 << j);
            if mask & grey != 0 {
                grey |= mask;
            }
            if level == 2 && mask & blue != 0 {
                blue |= mask;
            }
        }
        if old == (blue, grey) {
            break;
        }
    }
    for (r, s) in pair.iter_mut().enumerate() {
        let flips = if k & (1 << r) != 0 { grey ^ blue } else { blue };
        for (i, bit) in s.iter_mut().enumerate() {
            *bit ^= flips & (1 << i) != 0;
        }
    }
}

fn main() {
    let mut state = 37u64;
    let mut word = |bound| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 1) % bound
    };
    for w in [3, 4] {
        let edges: Edges = std::array::from_fn(|z| {
            let i = z / 2;
            let j = if z % 2 == 0 {
                (i + w) % N
            } else {
                i - i % w + (i + 1) % w
            };
            (i, j, [-1, 0, 1, -1, 1][word(5u64) as usize])
        });
        let bonds = edges.map(|e| e.2);
        let mut actual: [Spins; 8] =
            std::array::from_fn(|_| std::array::from_fn(|_| word(17u64) < 8));
        let mut expected = actual;
        let mut marks = [[usize::MAX; N]; 5];
        let (mut ba, mut ga) = ([true; 2 * N], [false; 2 * N]);
        for temps in [[1, Q / 3, 3 * Q / 4, Q], [1, 1, Q, Q]] {
            for step in 0..36 {
                let r = [0, 1, 2, 1][step % 4];
                let (cold, hot) = (temps[r], temps[r + 1]);
                let seed = step % N;
                let k = 1 + (step / N) as u8;
                let sites: [[[u64; 4]; N]; 4] = std::array::from_fn(|_| {
                    std::array::from_fn(|_| std::array::from_fn(|_| word(Q)))
                });
                let colours: [[u64; 2 * N]; 2] =
                    std::array::from_fn(|_| std::array::from_fn(|_| word(Q * Q)));
                let swaps: [[u64; 2 * N]; 2] =
                    std::array::from_fn(|_| std::array::from_fn(|_| word(hot)));
                let base = 2 * r;
                for row in 0..2 {
                    let i = base + 2 * row;
                    reference_row(
                        &mut expected[i..i + 2],
                        &edges,
                        temps[r + row],
                        seed,
                        k,
                        &sites[2 * row..2 * row + 2],
                        &colours[row],
                    );
                }
                for (column, tape) in swaps.iter().enumerate() {
                    let i = base + column;
                    let d = unsatisfied(expected[i + 2], &edges)
                        .saturating_sub(unsatisfied(expected[i], &edges));
                    if tape[..d].iter().all(|&x| x < cold) {
                        expected.swap(i, i + 2);
                    }
                }
                let [u, g, v, h, queue] = &mut marks;
                let mut block: [Spins; 4] = actual[base..base + 4].try_into().unwrap();
                let [a, b, c, d] = &mut block;
                let ((i, k2), (l, m)) = cycle(
                    w,
                    N,
                    &bonds,
                    cold,
                    hot,
                    seed,
                    k,
                    a,
                    b,
                    c,
                    d,
                    &sites[0],
                    &sites[1],
                    &sites[2],
                    &sites[3],
                    &colours[0],
                    &colours[1],
                    &swaps[0],
                    &swaps[1],
                    &mut ba,
                    &mut ga,
                    u,
                    g,
                    v,
                    h,
                    queue,
                );
                actual[base..base + 4].copy_from_slice(&[i, l, k2, m].map(|index| block[index]));
                assert_eq!(actual, expected, "width {w}, step {step}, ladder {temps:?}");
            }
        }
    }
}
