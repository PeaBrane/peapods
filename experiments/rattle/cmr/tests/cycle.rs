// A negative bond crosses the right seam from site 2 to site 0. The other
// seven spins in each array evolve independently of this projection. Each
// proposal can increase the number of unsatisfied bonds by at most one.
const Q: u64 = 1 << 31;
const COLD: u64 = Q / 2;
const HOT: u64 = 3 * Q / 4;
const SLOT: usize = 5;
const SCALE: u64 = 4u64.pow(8) * 16 * 16 * 3 * 3;

fn target(state: usize) -> u64 {
    (0..4)
        .map(|i| {
            let pair = (state >> (2 * i)) & 3;
            if pair == 1 || pair == 2 {
                4
            } else if i < 2 {
                2
            } else {
                3
            }
        })
        .product()
}

fn unpack(x: usize, i: usize) -> [bool; 9] {
    let mut spins = [false; 9];
    spins[0] = x & (1 << (2 * i)) != 0;
    spins[2] = x & (2 << (2 * i)) != 0;
    spins
}

// Group draws by every cutoff they can cross. The second number is the
// interval length, in units of 1/16 for bonds and 1/3 for swaps.
fn outcomes(
    mut observe: impl FnMut(&[[[u64; 4]; 9]; 4], &[u64; 18], &[u64; 18], &[u64; 18], &[u64; 18], u64),
) {
    let unit = 1u64 << 58;
    let swap = [(0, 2), (COLD, 1)];
    for flags in 0..256 {
        let mut sites = [[[0u64; 4]; 9]; 4];
        let mut count = 1;
        for (i, row) in sites.iter_mut().enumerate() {
            let cut = if i < 2 { 2 } else { 3 };
            for (side, j) in [0, 2].into_iter().enumerate() {
                let reject = flags & (1 << (2 * i + side)) != 0;
                row[j][0] = if reject { cut * (Q / 4) } else { 0 };
                count *= if reject { 4 - cut } else { cut };
            }
        }
        for (cold, nc) in [(0, 8), (8, 4), (12, 4)] {
            let mut ab = [0; 18];
            ab[SLOT] = cold * unit;
            for (hot, nh) in [(0, 4), (4, 3), (7, 9)] {
                let mut cd = [0; 18];
                cd[SLOT] = hot * unit;
                for (a, na) in swap {
                    for (b, nb) in swap {
                        observe(
                            &sites,
                            &ab,
                            &cd,
                            &[a; 18],
                            &[b; 18],
                            count * nc * nh * na * nb,
                        );
                    }
                }
            }
        }
    }
}

fn main() {
    let mut j = [0; 18];
    j[SLOT] = -1;
    let mut flux = vec![[0u64; 256]; 256];
    let mut blue = [usize::MAX; 9];
    let mut grey = blue;
    let mut v = blue;
    let mut h = blue;
    let mut stack = blue;
    let mut ba = [true; 18];
    let mut ga = ba;
    outcomes(|sites, ab, cd, ac, bd, count| {
        for (x, row) in flux.iter_mut().enumerate() {
            let [mut a, mut b, mut c, mut d] = [0, 1, 2, 3].map(|i| unpack(x, i));
            let ((i, k), (l, m)) = cycle(
                3, 9, &j, COLD, HOT, 0, 1, &mut a, &mut b, &mut c, &mut d, &sites[0], &sites[1],
                &sites[2], &sites[3], ab, cd, ac, bd, &mut ba, &mut ga, &mut blue, &mut grey,
                &mut v, &mut h, &mut stack,
            );
            assert!(matches!((i, k), (0, 2) | (2, 0)));
            assert!(matches!((l, m), (1, 3) | (3, 1)));
            let bits = [a, b, c, d].map(|s| s[0] as usize + 2 * s[2] as usize);
            let y = bits[i] + 4 * bits[l] + 16 * bits[k] + 64 * bits[m];
            row[y] += count * target(x);
        }
    });
    for y in 0..256 {
        assert_eq!(flux[y].iter().sum::<u64>(), SCALE * target(y), "row {y}");
        let incoming: u64 = flux.iter().map(|row| row[y]).sum();
        assert_eq!(incoming, SCALE * target(y), "destination {y}");
    }
    // A fixed-order cycle need not satisfy detailed balance.
    assert!((0..256).any(|x| (0..x).any(|y| flux[x][y] != flux[y][x])));
}
