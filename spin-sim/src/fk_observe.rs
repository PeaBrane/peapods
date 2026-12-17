//! Connectivity observables for a single square-lattice FK bond configuration.

use crate::potts::Potts;
use std::collections::HashMap;

#[derive(Debug, PartialEq)]
pub struct Observation {
    pub n_open: usize,
    /// Includes isolated sites.
    pub n_clusters: usize,
    pub largest: usize,
    /// Sum over clusters of the squared fraction of sites in each cluster.
    pub s2: f64,
    /// Sum over clusters of the fourth power of each fraction.
    pub s4: f64,
    /// Opposite-face connections (open) or nonzero winding (periodic), by axis.
    pub spans: [bool; 2],
    /// Marked-site component labels in order of first appearance, starting at zero.
    pub partition: Vec<usize>,
    /// An occupied path between both square boundaries, if an annulus was requested.
    pub arm: Option<bool>,
}

/// Center, inner radius, outer radius in the square (Chebyshev) metric.
pub type Annulus = ([usize; 2], usize, usize);

/// One joint spin and bond observation at an update boundary.
#[derive(Debug, PartialEq)]
pub struct Sample {
    pub graph: Observation,
    /// Spin observables exist only for the integer spin kernels.
    pub spin: Option<SpinSample>,
}

#[derive(Debug, PartialEq)]
pub struct SpinSample {
    /// Minus the number of equal neighboring pairs per site, J = 1.
    pub energy: f64,
    /// (q times the largest color fraction minus one) / (q - 1).
    pub magnetization: f64,
}

/// Reusable scratch space for observing configurations of the same geometry.
#[derive(Debug)]
pub struct Observer {
    shape: [usize; 2],
    periodic: bool,
    points: Vec<usize>,
    annulus: Option<Annulus>,
    // A root stores its negative size. Other sites store a parent index.
    parent: Vec<isize>,
    // Only the last height + width joins can have nonzero shifts between torus copies.
    shifts: HashMap<usize, [isize; 2]>,
    color_counts: Vec<usize>,
}

impl Observer {
    /// Shape is `[height, width]`. Points are row-major site indices and may repeat.
    /// An annulus is `([row, column], inner, outer)` in Chebyshev distance. The
    /// entire outer square must fit in the cell, even with periodic boundaries.
    pub fn new(
        shape: [usize; 2],
        periodic: bool,
        points: &[usize],
        annulus: Option<Annulus>,
    ) -> Result<Self, String> {
        let [height, width] = shape;
        if height < 2 || width < 2 {
            return Err("both FK lattice dimensions must be at least 2".into());
        }
        let n = height
            .checked_mul(width)
            .ok_or("FK lattice size overflow")?;
        if let Some(i) = points.iter().find(|&&i| i >= n) {
            return Err(format!("marked site {i} outside FK lattice of size {n}"));
        }
        if let Some((center, inner, outer)) = annulus {
            if inner >= outer {
                return Err("annulus requires inner < outer".into());
            }
            for (x, extent) in center.into_iter().zip(shape) {
                if x < outer || x >= extent.saturating_sub(outer) {
                    return Err("annulus must fit inside the FK lattice cell".into());
                }
            }
        }
        let mut parent = Vec::new();
        parent
            .try_reserve_exact(n)
            .map_err(|_| format!("FK lattice too large for {n} sites"))?;
        Ok(Self {
            shape,
            periodic,
            points: points.to_vec(),
            annulus,
            parent,
            shifts: HashMap::new(),
            color_counts: Vec::new(),
        })
    }

    /// Sample a matched graph, including a complete conditional bond draw
    /// for a Wolff chain. Observation never consumes the update stream.
    pub fn sample(&mut self, chain: &mut Potts) -> Result<Sample, String> {
        if self.shape != chain.shape() || self.periodic != chain.periodic() {
            return Err("observer and chain must have identical geometry".into());
        }
        chain.refresh_bonds();
        let graph = self.measure(chain.bonds())?;
        let spin = chain.equal_edges().map(|equal| {
            let q = chain.q();
            let n = chain.colors().len() as f64;
            self.color_counts.resize(q as usize, 0);
            self.color_counts.fill(0);
            let mut largest = 0;
            for &color in chain.colors() {
                let count = &mut self.color_counts[color as usize];
                *count += 1;
                largest = largest.max(*count);
            }
            SpinSample {
                energy: -(equal as f64) / n,
                magnetization: (q * largest as f64 / n - 1.0) / (q - 1.0),
            }
        });
        Ok(Sample { graph, spin })
    }

    fn connect_bonds(&mut self, bonds: &[bool]) -> Result<(usize, [bool; 2]), String> {
        let [height, width] = self.shape;
        let parent = &mut self.parent;
        let n = height * width;
        if bonds.len() != 2 * n {
            return Err(format!(
                "expected {} FK bond slots, got {}",
                2 * n,
                bonds.len()
            ));
        }
        parent.clear();
        parent.resize(n, -1);
        let mut n_open = 0;
        for (row, slots) in bonds.chunks_exact(2 * width).enumerate() {
            for (col, pair) in slots.as_chunks::<2>().0.iter().enumerate() {
                let i = row * width + col;
                if pair[0] && row + 1 < height {
                    join(parent, i, i + width);
                    n_open += 1;
                }
                if pair[1] && col + 1 < width {
                    join(parent, i, i + 1);
                    n_open += 1;
                }
            }
        }

        let mut spans = [false; 2];
        self.shifts.clear();
        let bottom = (0..width).map(|j| (n - width + j, j, 0));
        let right = (0..n).step_by(width).map(|j| (j + width - 1, j, 1));
        for (i, j, axis) in bottom.chain(right) {
            if !bonds[2 * i + axis] {
                continue;
            }
            if !self.periodic {
                return Err(format!(
                    "occupied boundary padding at site {i}, axis {axis}"
                ));
            }
            n_open += 1;
            let (a, x) = lifted_root(parent, &self.shifts, i);
            let (b, y) = lifted_root(parent, &self.shifts, j);
            // Crossing this seam adds one copy on its axis. Closing a cycle
            // at a different lift of the same root witnesses winding.
            let mut shift = [x[0] - y[0], x[1] - y[1]];
            shift[axis] += 1;
            if a == b {
                spans[0] |= shift[0] != 0;
                spans[1] |= shift[1] != 0;
                continue;
            }
            let child = merge_roots(parent, a, b);
            if child == a {
                shift = shift.map(|d| -d);
            }
            self.shifts.insert(child, shift);
        }
        Ok((n_open, spans))
    }

    /// Slot `2*i + axis` is the bond from site i in the positive direction
    /// along that axis. Open boundaries retain the unused slots, set to false.
    /// On a periodic axis of length two the two parallel bonds are distinct.
    pub fn measure(&mut self, bonds: &[bool]) -> Result<Observation, String> {
        let (n_open, mut spans) = self.connect_bonds(bonds)?;
        let width = self.shape[1];
        let parent = &mut self.parent;
        let n = parent.len();
        let mut n_clusters = 0;
        let mut largest = 0;
        let mut sum2 = 0.0;
        let mut sum4 = 0.0;
        for entry in parent.iter_mut().filter(|x| **x < 0) {
            let size = (-*entry) as usize;
            n_clusters += 1;
            largest = largest.max(size);
            let square = (size as f64).powi(2);
            sum2 += square;
            sum4 += square * square;
            // Sizes are consumed. Reuse the root entries for marks and labels.
            *entry = -1;
        }
        if !self.periodic {
            spans[0] = connected(parent, 0..width, n - width..n);
            spans[1] = connected(parent, (0..n).step_by(width), (width - 1..n).step_by(width));
        }
        let arm = self.annulus.map(|(center, inner, outer)| {
            // Stop any connecting path at its first outer hit and start at
            // its last inner hit before that. No seam can be traversed in
            // between: every seam endpoint is at radius >= outer.
            connected(
                parent,
                ring(center, inner, width),
                ring(center, outer, width),
            )
        });
        let mut next = -2;
        let partition = self
            .points
            .iter()
            .map(|&site| {
                let root = find(parent, site);
                if parent[root] == -1 {
                    parent[root] = next;
                    next -= 1;
                }
                (-2 - parent[root]) as usize
            })
            .collect();
        let n2 = (n as f64).powi(2);
        Ok(Observation {
            n_open,
            n_clusters,
            largest,
            s2: sum2 / n2,
            s4: sum4 / (n2 * n2),
            spans,
            partition,
            arm,
        })
    }
}

#[inline]
fn find(parent: &mut [isize], mut i: usize) -> usize {
    while parent[i] >= 0 {
        let p = parent[i] as usize;
        if parent[p] < 0 {
            return p;
        }
        parent[i] = parent[p];
        i = parent[i] as usize;
    }
    i
}

#[inline]
fn join(parent: &mut [isize], i: usize, j: usize) {
    let a = find(parent, i);
    let b = find(parent, j);
    if a != b {
        merge_roots(parent, a, b);
    }
}

#[inline]
fn merge_roots(parent: &mut [isize], mut a: usize, mut b: usize) -> usize {
    if parent[a] > parent[b] {
        std::mem::swap(&mut a, &mut b);
    }
    parent[a] += parent[b];
    parent[b] = a as isize;
    b
}

// During seam processing keep the union-by-size tree intact: shifts are
// relative to the immediate parent. All interior edges have zero shift.
fn lifted_root(
    parent: &[isize],
    shifts: &HashMap<usize, [isize; 2]>,
    mut i: usize,
) -> (usize, [isize; 2]) {
    let mut offset = [0; 2];
    while parent[i] >= 0 {
        if let Some(shift) = shifts.get(&i) {
            offset[0] += shift[0];
            offset[1] += shift[1];
        }
        i = parent[i] as usize;
    }
    (i, offset)
}

fn connected(
    parent: &mut [isize],
    first: impl Iterator<Item = usize> + Clone,
    mut second: impl Iterator<Item = usize>,
) -> bool {
    for i in first.clone() {
        let root = find(parent, i);
        parent[root] = -2;
    }
    let hit = second.any(|i| {
        let root = find(parent, i);
        parent[root] == -2
    });
    for i in first {
        let root = find(parent, i);
        parent[root] = -1;
    }
    hit
}

fn ring(
    [row, col]: [usize; 2],
    radius: usize,
    width: usize,
) -> impl Iterator<Item = usize> + Clone {
    let top = row - radius;
    let bottom = row + radius;
    let left = col - radius;
    let right = col + radius;
    (left..=right)
        .flat_map(move |c| [top * width + c, bottom * width + c])
        .chain((top + 1..bottom).flat_map(move |r| [r * width + left, r * width + right]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_xoshiro::Xoshiro256StarStar;

    fn bonds(n: usize, edges: &[(usize, usize)]) -> Vec<bool> {
        let mut slots = vec![false; 2 * n];
        for &(i, axis) in edges {
            slots[2 * i + axis] = true;
        }
        slots
    }

    #[test]
    fn open_faces_moments_and_repeated_marks() {
        let marks = [3, 8, 2, 5, 1, 1, 11, 0, 3];
        let mut observer = Observer::new([3, 4], false, &marks, None).unwrap();
        let slots = bonds(12, &[(0, 0), (4, 0), (4, 1), (2, 1)]);
        let obs = observer.measure(&slots).unwrap();
        // Two nontrivial clusters of sizes four and two, plus six singletons.
        assert_eq!((obs.n_open, obs.n_clusters, obs.largest), (4, 8, 4));
        assert_eq!(obs.s2, 26.0 / 144.0);
        assert_eq!(obs.s4, 278.0 / 20736.0);
        assert_eq!(obs.spans, [true, false]);
        assert_eq!(obs.partition, [0, 1, 0, 1, 2, 2, 3, 1, 0]);
        assert_eq!(obs.arm, None);

        let horizontal = bonds(12, &[(4, 1), (5, 1), (6, 1)]);
        assert_eq!(observer.measure(&horizontal).unwrap().spans, [false, true]);
        let empty = observer.measure(&[false; 24]).unwrap();
        assert_eq!(empty.partition, [0, 1, 2, 3, 4, 4, 5, 6, 0]);
        assert_eq!(empty.spans, [false, false]);
    }

    #[test]
    fn seam_contacts_and_contractible_corner_loop_do_not_wrap() {
        let mut observer = Observer::new([3, 4], true, &[0, 3, 8, 11], None).unwrap();
        let corner = [(11, 0), (11, 1), (3, 1), (8, 0)];
        for len in 1..=4 {
            let obs = observer.measure(&bonds(12, &corner[..len])).unwrap();
            assert_eq!(obs.spans, [false, false]);
        }
        let slots = bonds(
            12,
            &[(0, 1), (1, 0), (5, 1), (6, 0), (10, 1), (11, 1), (8, 0)],
        );
        assert_eq!(observer.measure(&slots).unwrap().spans, [true, true]);
    }

    #[test]
    fn all_two_by_three_tori_match_a_walk_on_the_cover() {
        let mut observer = Observer::new([2, 3], true, &[0, 1, 2, 3, 4, 5], None).unwrap();
        let ends = [3, 1, 4, 2, 5, 0, 0, 4, 1, 5, 2, 3];
        for mask in 0u32..4096 {
            let slots: [bool; 12] = std::array::from_fn(|i| mask & (1 << i) != 0);
            let mut labels = [usize::MAX; 6];
            let mut positions = [[0; 2]; 6];
            let mut spans = [false; 2];
            let mut count = 0;
            for seed in 0..6 {
                if labels[seed] != usize::MAX {
                    continue;
                }
                labels[seed] = count;
                let mut stack = vec![seed];
                while let Some(i) = stack.pop() {
                    for (slot, &end) in ends.iter().enumerate() {
                        let start = slot / 2;
                        if !slots[slot] || (i != start && i != end) {
                            continue;
                        }
                        let (j, step) = if i == start { (end, 1) } else { (start, -1) };
                        let mut pos = positions[i];
                        pos[slot % 2] += step;
                        if labels[j] == usize::MAX {
                            labels[j] = count;
                            positions[j] = pos;
                            stack.push(j);
                            continue;
                        }
                        for d in 0..2 {
                            spans[d] |= pos[d] != positions[j][d];
                        }
                    }
                }
                count += 1;
            }
            let obs = observer.measure(&slots).unwrap();
            assert_eq!(obs.spans, spans, "mask {mask}");
            assert_eq!(obs.partition, labels, "mask {mask}");
            assert_eq!(obs.n_clusters, count, "mask {mask}");
            assert_eq!(obs.n_open, mask.count_ones() as usize);
        }
    }

    #[test]
    fn arms_match_search_confined_to_the_annulus() {
        let mut rng = Xoshiro256StarStar::seed_from_u64(13579);
        let radius = |i: usize| (i / 9).abs_diff(3).max((i % 9).abs_diff(5));
        for inner in [0, 1] {
            let mut observer = Observer::new([7, 9], true, &[], Some(([3, 5], inner, 3))).unwrap();
            for _ in 0..256 {
                let slots: [bool; 126] = std::array::from_fn(|_| rng.gen_bool(0.35));
                let mut stack: Vec<_> = (0..63).filter(|&i| radius(i) == inner).collect();
                let mut seen = [false; 63];
                let mut arm = false;
                while let Some(i) = stack.pop() {
                    if radius(i) == 3 {
                        arm = true;
                        break;
                    }
                    if seen[i] || radius(i) < inner {
                        continue;
                    }
                    seen[i] = true;
                    for (axis, stride) in [9, 1].into_iter().enumerate() {
                        if slots[2 * i + axis] {
                            stack.push(i + stride);
                        }
                        if slots[2 * (i - stride) + axis] {
                            stack.push(i - stride);
                        }
                    }
                }
                assert_eq!(observer.measure(&slots).unwrap().arm, Some(arm));
            }
        }
    }

    #[test]
    fn rejects_bad_geometry_and_slots_and_recovers_after_error() {
        assert!(Observer::new([1, 3], true, &[], None).is_err());
        assert!(Observer::new([usize::MAX, 3], false, &[], None).is_err());
        assert!(Observer::new([2, 3], true, &[6], None).is_err());
        for annulus in [
            ([1, 1], 1, 1),
            ([0, 1], 0, 1),
            ([1, 2], 0, 1),
            ([1, 1], 0, usize::MAX),
        ] {
            assert!(Observer::new([3, 3], true, &[], Some(annulus)).is_err());
        }
        let mut observer = Observer::new([2, 3], false, &[], None).unwrap();
        assert!(observer.measure(&[false; 11]).is_err());
        assert!(observer.measure(&[false; 13]).is_err());
        for padding in [(3, 0), (2, 1)] {
            assert!(observer.measure(&bonds(6, &[(0, 0), padding])).is_err());
        }
        assert_eq!(observer.measure(&[false; 12]).unwrap().n_clusters, 6);
    }
}
