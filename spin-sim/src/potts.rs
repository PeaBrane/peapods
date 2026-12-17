//! Ferromagnetic Potts and random-cluster chains on a rectangular square lattice.
//!
//! Sites are row-major. Slot `2*i + d` holds the edge from site `i` along
//! positive axis `d` (row, then column). Open-boundary padding stays false.
//! A periodic axis of length two gives two distinct parallel edges.

use crate::mcmc::{threshold_f64, uniform_draw};
use rand::distributions::{Distribution, Uniform};
use rand::{Rng, RngCore, SeedableRng};
use rand_xoshiro::{SplitMix64, Xoshiro256StarStar};

const MAX_SITES: usize = 1 << 23;
const MAX_COLORS: u32 = 1 << 16;
const INIT: u64 = 0xc7de_59a5_f84c_7293;
const UPDATE: u64 = 0x506f_7474_735f_4d43;
const OBSERVE: u64 = 0xb8b4_35e9_2cb4_9627;

fn stream(seed: u64, domain: u64, step: u64) -> Xoshiro256StarStar {
    // Expand the replica key before combining it with the counter. A single
    // seed XOR mix(step) aliases (i, j) and (j, i) for seeds mix(i).
    let mix = |x| SplitMix64::seed_from_u64(x).next_u64();
    let mut keys = SplitMix64::seed_from_u64(mix(seed));
    let mut state = [0; 32];
    for word in state.chunks_exact_mut(8) {
        let key = keys.next_u64().wrapping_add(step);
        word.copy_from_slice(&mix(key ^ domain).to_le_bytes());
    }
    Xoshiro256StarStar::from_seed(state)
}

fn bridge_probability(p: f64, q: f64) -> f64 {
    p / (p + q * (1.0 - p))
}

/// One call to [`Potts::step`] performs the indicated operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algorithm {
    /// Swendsen–Wang bond draw and component recoloring, integer q ≥ 2.
    Sw,
    /// One Wolff cluster recolored to a different color, integer q ≥ 2.
    Wolff,
    /// Single-active-color Chayes–Machta sweep, real q ≥ 1.
    Cm,
    /// Sweeny heat bath in fixed edge order, real q > 0. For small lattices.
    Sweeny,
}

#[derive(Clone, Copy)]
struct Grid {
    height: usize,
    width: usize,
    periodic: bool,
}

impl Grid {
    /// Each physical edge exactly once, with its endpoints and storage slot.
    #[inline]
    fn edges(self, mut visit: impl FnMut(usize, usize, usize)) {
        for row in 0..self.height {
            let start = row * self.width;
            let last_row = row + 1 == self.height;
            let next = if last_row { 0 } else { start + self.width };
            for col in 0..self.width {
                let i = start + col;
                if !last_row || self.periodic {
                    visit(i, next + col, 2 * i);
                }
                if col + 1 < self.width {
                    visit(i, i + 1, 2 * i + 1);
                } else if self.periodic {
                    visit(i, start, 2 * i + 1);
                }
            }
        }
    }

    /// Missing neighbors point back to the already visited site.
    #[inline]
    fn neighbors(self, i: usize) -> [(usize, usize); 4] {
        let w = self.width;
        let col = i % w;
        let wrap = if self.periodic {
            (self.height - 1) * w
        } else {
            0
        };
        let across = if self.periodic { w - 1 } else { 0 };
        let down = if i + w < self.height * w {
            i + w
        } else {
            i - wrap
        };
        let up = if i >= w { i - w } else { i + wrap };
        let right = if col + 1 < w { i + 1 } else { i - across };
        let left = if col > 0 { i - 1 } else { i + across };
        [
            (down, 2 * i),
            (up, 2 * up),
            (right, 2 * i + 1),
            (left, 2 * left + 1),
        ]
    }
}

/// Negative entries store the size of a root. Other entries are parent indices.
struct Components(Vec<i32>);

impl Components {
    #[inline]
    fn root(&mut self, mut i: usize) -> usize {
        while self.0[i] >= 0 {
            let parent = self.0[i] as usize;
            if self.0[parent] < 0 {
                return parent;
            }
            self.0[i] = self.0[parent];
            i = self.0[i] as usize;
        }
        i
    }

    #[inline]
    fn join(&mut self, i: usize, j: usize) {
        let mut a = self.root(i);
        let mut b = self.root(j);
        if a == b {
            return;
        }
        if self.0[a] > self.0[b] {
            std::mem::swap(&mut a, &mut b);
        }
        self.0[a] += self.0[b];
        self.0[b] = a as i32;
    }

    fn label<T: Copy>(&mut self, out: &mut [T], mut draw: impl FnMut() -> T) {
        for (label, &parent) in out.iter_mut().zip(&self.0) {
            if parent < 0 {
                *label = draw();
            }
        }
        for i in 0..out.len() {
            if self.0[i] >= 0 {
                out[i] = out[self.root(i)];
            }
        }
    }
}

/// One independent chain. Scratch space is reused between steps.
pub struct Potts {
    grid: Grid,
    algorithm: Algorithm,
    q: f64,
    p: f64,
    threshold: i64,
    seed: u64,
    steps: u64,
    bonds: Vec<bool>,
    colors: Vec<u32>,
    components: Components,
    marks: Vec<bool>,
    queue: Vec<usize>,
}

impl Potts {
    /// Create a chain on `[height, width]`, both sides ≥ 2, at most 2²³ sites.
    /// The edge probability is `p = 1 - exp(-βJ)` in the equal-color convention.
    /// Spin methods support up to 65536 colors. Initially spins are independent
    /// uniform colors and FK-only methods start empty. At p = 1 the initial
    /// state has all physical edges open and one uniform color if applicable.
    ///
    /// Endpoints need care with Wolff. At p = 0 it recolors just one site,
    /// so q = 2 has period two. At p = 1 an aligned state stays aligned
    /// (also period two for q = 2).
    pub fn new(
        shape: [usize; 2],
        periodic: bool,
        q: f64,
        p: f64,
        algorithm: Algorithm,
        seed: u64,
    ) -> Result<Self, String> {
        let [height, width] = shape;
        if height < 2 || width < 2 || height > MAX_SITES / width {
            return Err(format!(
                "shape requires sides >= 2 and at most {MAX_SITES} sites"
            ));
        }
        if !(0.0..=1.0).contains(&p) {
            return Err("p must be finite and in [0, 1]".into());
        }
        if !q.is_finite() || q <= 0.0 {
            return Err("q must be finite and positive".into());
        }
        let spin = matches!(algorithm, Algorithm::Sw | Algorithm::Wolff);
        if spin && (q.fract() != 0.0 || q < 2.0 || q > f64::from(MAX_COLORS)) {
            return Err(format!(
                "spin methods require integer q in [2, {MAX_COLORS}]"
            ));
        }
        if algorithm == Algorithm::Cm && q < 1.0 {
            return Err("Chayes-Machta requires q >= 1".into());
        }
        if p != 0.0 && p != 1.0 {
            let frozen = |x| threshold_f64(x) == 0 || x == 1.0;
            if frozen(p)
                || (algorithm == Algorithm::Cm && q > 1.0 && frozen(1.0 / q))
                || (algorithm == Algorithm::Sweeny && frozen(bridge_probability(p, q)))
            {
                return Err("transition probability outside sampler precision".into());
            }
        }

        let grid = Grid {
            height,
            width,
            periodic,
        };
        let n = height * width;
        let cm = algorithm == Algorithm::Cm && q != 1.0;
        let sweeny = algorithm == Algorithm::Sweeny && q != 1.0;
        let decompose = cm || algorithm == Algorithm::Sw;
        let explore = sweeny || algorithm == Algorithm::Wolff;
        let mut chain = Self {
            grid,
            algorithm,
            q,
            p,
            threshold: threshold_f64(p),
            seed,
            steps: 0,
            bonds: vec![false; 2 * n],
            colors: vec![0; if spin { n } else { 0 }],
            components: Components(vec![-1; if decompose { n } else { 0 }]),
            marks: vec![false; if cm || sweeny { n } else { 0 }],
            queue: Vec::with_capacity(if explore { n } else { 0 }),
        };
        if spin {
            let mut rng = stream(seed, INIT, 0);
            let color = Uniform::new(0, q as u32);
            if p == 1.0 {
                chain.colors.fill(color.sample(&mut rng));
            } else {
                chain.colors.fill_with(|| color.sample(&mut rng));
            }
            if algorithm == Algorithm::Wolff {
                chain.refresh_bonds();
            } else {
                chain.spin_bonds::<false>(&mut rng);
            }
        } else if p == 1.0 {
            grid.edges(|_, _, e| chain.bonds[e] = true);
        }
        Ok(chain)
    }

    pub fn shape(&self) -> [usize; 2] {
        [self.grid.height, self.grid.width]
    }

    pub fn periodic(&self) -> bool {
        self.grid.periodic
    }

    pub fn q(&self) -> f64 {
        self.q
    }

    pub fn p(&self) -> f64 {
        self.p
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn algorithm(&self) -> Algorithm {
        self.algorithm
    }

    /// Physical edges, excluding padding and counting parallel edges separately.
    pub fn n_edges(&self) -> usize {
        let [h, w] = self.shape();
        2 * h * w - if self.periodic() { 0 } else { h + w }
    }

    /// Number of equal-color edges, or `None` without spins.
    pub fn equal_edges(&self) -> Option<usize> {
        if self.colors.is_empty() {
            return None;
        }
        let mut equal = 0;
        self.grid
            .edges(|i, j, _| equal += usize::from(self.colors[i] == self.colors[j]));
        Some(equal)
    }

    /// Perform one update. The step index also selects the update RNG stream.
    pub fn step(&mut self) {
        let mut rng = stream(self.seed, UPDATE, self.steps);
        match self.algorithm {
            Algorithm::Sw => {
                self.spin_bonds::<true>(&mut rng);
                let color = Uniform::new(0, self.q as u32);
                self.components
                    .label(&mut self.colors, || color.sample(&mut rng));
            }
            Algorithm::Wolff => self.wolff(&mut rng),
            Algorithm::Cm | Algorithm::Sweeny if self.q == 1.0 => {
                self.grid
                    .edges(|_, _, e| self.bonds[e] = uniform_draw(&mut rng) < self.threshold);
            }
            Algorithm::Cm => self.chayes_machta(&mut rng),
            Algorithm::Sweeny => self.sweeny(&mut rng),
        }
        self.steps = self.steps.wrapping_add(1);
    }

    /// For Wolff, sample a full conditional FK graph given the current colors.
    /// Repeated calls at one step agree and do not change the update stream.
    /// The other algorithms maintain their own bonds, so this is a no-op.
    pub fn refresh_bonds(&mut self) {
        if self.algorithm == Algorithm::Wolff {
            self.spin_bonds::<false>(&mut stream(self.seed, OBSERVE, self.steps));
        }
    }

    /// Edge slots. With Wolff, call [`Self::refresh_bonds`] after stepping
    /// and before reading to avoid observing a stale graph.
    pub fn bonds(&self) -> &[bool] {
        &self.bonds
    }

    /// Row-major colors in 0..q, or empty for FK-only algorithms.
    pub fn colors(&self) -> &[u32] {
        &self.colors
    }

    /// Number of completed updates, modulo 2⁶⁴.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Restore a checkpoint. Use the same parameters and seed for exact replay.
    /// An invalid state leaves the chain untouched. Wolff's cached graph may
    /// be stale and is never used by a transition.
    pub fn restore(&mut self, steps: u64, bonds: &[bool], colors: &[u32]) -> Result<(), String> {
        if bonds.len() != self.bonds.len() || colors.len() != self.colors.len() {
            return Err("checkpoint dimensions do not match the chain".into());
        }
        if colors.iter().any(|&c| c >= self.q as u32) {
            return Err("checkpoint color outside 0..q".into());
        }
        if !self.grid.periodic {
            let w = self.grid.width;
            let n = self.grid.height * w;
            if (n - w..n).any(|i| bonds[2 * i])
                || (1..=self.grid.height).any(|r| bonds[2 * r * w - 1])
            {
                return Err("checkpoint has a bond outside the open boundary".into());
            }
        }
        if self.p == 0.0 && bonds.iter().any(|&open| open) {
            return Err("checkpoint has open edges at p = 0".into());
        }
        if self.p == 1.0
            && (bonds.iter().filter(|&&open| open).count() != self.n_edges()
                || colors.windows(2).any(|pair| pair[0] != pair[1]))
        {
            return Err("checkpoint at p = 1 requires all edges open and aligned spins".into());
        }
        if self.algorithm == Algorithm::Sw {
            let mut valid = true;
            self.grid
                .edges(|i, j, e| valid &= !bonds[e] || colors[i] == colors[j]);
            if !valid {
                return Err("checkpoint bonds join unequal Swendsen-Wang colors".into());
            }
        }
        self.steps = steps;
        self.bonds.copy_from_slice(bonds);
        self.colors.copy_from_slice(colors);
        Ok(())
    }

    fn spin_bonds<const JOIN: bool>(&mut self, rng: &mut Xoshiro256StarStar) {
        if JOIN {
            self.components.0.fill(-1);
        }
        self.grid.edges(|i, j, e| {
            let open = self.colors[i] == self.colors[j] && uniform_draw(rng) < self.threshold;
            self.bonds[e] = open;
            if open && JOIN {
                self.components.join(i, j);
            }
        });
    }

    fn wolff(&mut self, rng: &mut Xoshiro256StarStar) {
        let i = rng.gen_range(0..self.colors.len() as u32) as usize;
        let old = self.colors[i];
        let choice = rng.gen_range(0..self.q as u32 - 1);
        let new = choice + u32::from(choice >= old);
        // Changing color on discovery makes the spin itself the visited bit.
        self.colors[i] = new;
        self.queue.push(i);
        while let Some(i) = self.queue.pop() {
            for (j, _) in self.grid.neighbors(i) {
                if self.colors[j] == old && uniform_draw(rng) < self.threshold {
                    self.colors[j] = new;
                    self.queue.push(j);
                }
            }
        }
    }

    fn chayes_machta(&mut self, rng: &mut Xoshiro256StarStar) {
        self.components.0.fill(-1);
        self.grid.edges(|i, j, e| {
            if self.bonds[e] {
                self.components.join(i, j);
            }
        });
        let active = threshold_f64(1.0 / self.q);
        self.components
            .label(&mut self.marks, || uniform_draw(rng) < active);
        self.grid.edges(|i, j, e| {
            if self.marks[i] && self.marks[j] {
                self.bonds[e] = uniform_draw(rng) < self.threshold;
            }
        });
    }

    fn sweeny(&mut self, rng: &mut Xoshiro256StarStar) {
        let p = self.p;
        let bridge = threshold_f64(bridge_probability(p, self.q));
        let cycle = self.threshold;
        self.grid.edges(|i, j, e| {
            let draw = uniform_draw(rng);
            // Only search when connectivity can change the decision.
            if draw < bridge.min(cycle) {
                self.bonds[e] = true;
            } else if draw >= bridge.max(cycle) {
                self.bonds[e] = false;
            } else {
                self.bonds[e] = false;
                let connected = self.connected(i, j);
                self.bonds[e] = draw < if connected { cycle } else { bridge };
            }
        });
    }

    fn connected(&mut self, start: usize, end: usize) -> bool {
        self.queue.clear();
        self.queue.push(start);
        self.marks[start] = true;
        let mut head = 0;
        while head < self.queue.len() && !self.marks[end] {
            let i = self.queue[head];
            head += 1;
            for (j, e) in self.grid.neighbors(i) {
                if self.bonds[e] && !self.marks[j] {
                    self.marks[j] = true;
                    self.queue.push(j);
                }
            }
        }
        let found = self.marks[end];
        for &i in &self.queue {
            self.marks[i] = false;
        }
        found
    }
}

#[cfg(test)]
mod tests;
