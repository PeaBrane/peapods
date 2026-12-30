# Exact equilibrium cycles and two-replica CMR

The [checked program](src/main.rt) has two entry points for different
questions. `cycle` takes independent random tapes and uses a common exact
temperature parameter throughout. `cmr` follows the seeded, lazy traversal
used by Peapods. Only the former has the equilibrium result below.

## Equilibrium on a temperature ladder

Take a periodic rectangular lattice with both dimensions at least 3,
n ≤ 2²⁴ sites and couplings −1, 0 or +1. Each site owns a down and a
right bond, in that order. Give each temperature two replicas. Write
Q = 2³¹ and choose an integer 0 < m ≤ Q for each row. A replica with
U unsatisfied present bonds has relative mass (m/Q)ᵁ. A missing bond
contributes a constant factor in the integer proof and cancels from ratios.

[`program_equilibrium`](proofs/Lib.antt) proves that the decoded rows
preserve the product Gibbs law for any fixed finite schedule of allowed
adjacent blocks. Blocks may overlap. The proof counts all assignments
of the raw input arrays, including words the program never reads.
Every site, cluster and exchange kernel individually satisfies detailed
balance. Their fixed-order composition can have unequal forward and
reverse flux.

Let π(x) be the integer product mass, V the number of tape assignments
for the schedule and F(x,t) the final rows after executing it with tapes t.
For every natural-valued score h, the [theorem](proofs/EndToEnd.antt) gives

> Σₓ π(x) Σₜ h(F(x,t)) = V Σᵧ π(y) h(y).

It proves V > 0, Σₓ π(x) > 0 and exactly V outcomes counted with
multiplicity from every valid starting state. Take h to be the indicator
of any event and divide both sides by V Σₓ π(x). The probability of
that event at equilibrium is unchanged. This includes events involving
several replicas at once.

### Running one block

Call `cycle` with cold numerator a and hot numerator b, a ≤ b, and arrays
`[A, B, C, D]` in row order. Fix a common seed site and k in 1…3
independently of the spins. The cold row sweeps A then B in increasing
site order and takes a CMR step. The hot row does the same for C and D.
Finally attempt exchanges A ↔ C and B ↔ D. The spins stay in their
arrays during exchange. For returned IDs `((i, j), (l, r))`, use
`[i, l, j, r]` as the next row order, relative to the four input slots.
The [ladder replay](tests/ladder.rs) shows how to apply overlapping blocks.

Supply fresh independent uniform integers, independent of the input.
Allocate the full tapes even when a decision stops reading early.

| Inputs | Words per tape | Range | Decision |
|---|---:|---|---|
| `sa, sb, sc, sd` | n × 4 | [0,Q) | For a cost increase of d, the first d words must be below m. |
| `ab, cd` | 2n | [0,Q²) | One word per forward slot. The blue and red cutoffs are Q²−m² and Q²−mQ. |
| `ac, bd` | 2n | [0,b) | For an increase of d defects in the cold slot, the first d words must be below a. |

The count for a block is Q^(16n) · (Q²)^(4n) · b^(4n). Site and swap
costs use the positive part of the change. This construction uses 24n
64-bit tape words per block, plus the masks, marks and reusable queue.

### What connects the proofs to the code

Rattle checks [`cycle`](src/main.rt) against [`cycle_result`](specs/Lib.antt).
The only implementation premise in `program_equilibrium` is that a call
satisfies this deterministic postcondition on valid inputs.
[`Contract.unique`](proofs/Contract.antt) proves that every such result
decodes to the same rows, even when the search ranks differ.
[`reference_equilibrium`](proofs/Lib.antt) instantiates the theorem with
a [constructed implementation](proofs/Realize.antt) that satisfies the
contract.

The key intermediate result is [`EndToEnd.law`](proofs/EndToEnd.antt).
Counting executions gives the same answer as applying the
[transition operator](proofs/Ladder.antt) for **every** initial mass,
including correlated replicas, and every output score. Only the final
step specializes that identity to equilibrium.

The [logic target](BUILD.bazel) imports the separate
[AnTT Probability library](https://github.com/PeaBrane/antt-probability/tree/88b202573ac1165be0f84107c5c69de422e650f0).
CI and Modal fetch the [same pinned commit](../driver.py) into
`pilot/probability`. They also stage [AnTT Traversal](https://github.com/PeaBrane/antt-traversal/tree/v0.1.0)
in `pilot/traversal` for the queue ranks and spare-capacity proof. The native modules use natural numbers and require
no Mathlib checkout or classical axioms from the optional adapter.

| Reusable proof | Specialization in the cycle |
|---|---|
| [`Finite.Space`](https://github.com/PeaBrane/antt-probability/blob/88b202573ac1165be0f84107c5c69de422e650f0/src/Finite.antt) packages the laws for summing over valid states. | [`pair_space`](proofs/Fubini.antt) supplies them for two spin arrays. |
| [`Uniform`](https://github.com/PeaBrane/antt-probability/blob/88b202573ac1165be0f84107c5c69de422e650f0/src/Uniform.antt) counts bounded words and tapes. | [`Matrix.local_law`](proofs/Matrix.antt) turns the site arrays into ordered visits. [`Volume.input_total`](proofs/Volume.antt) counts the full block. |
| [`Metropolis`](https://github.com/PeaBrane/antt-probability/blob/88b202573ac1165be0f84107c5c69de422e650f0/src/Metropolis.antt) proves detailed balance for bounded site moves and replica swaps. | [`Kernels`](proofs/Kernels.antt) supplies the lattice energy changes and involutions. |
| [`Markov`](https://github.com/PeaBrane/antt-probability/blob/88b202573ac1165be0f84107c5c69de422e650f0/src/Markov.antt) composes stationary steps. | [`Ensemble`](proofs/Ensemble.antt) and [`Ladder`](proofs/Ladder.antt) apply these laws to the ordered schedule. |
| `Finite.sampling` turns single-destination counts into an identity for all scores. | [`sample_pair`](proofs/Operational.antt) applies it to sites, clusters and swaps using the [elementary counts](proofs/Execution.antt). |
| `Finite.parallel_dual` combines independent calls and `Finite.compose` sequences them. | [`block_dual`](proofs/Operational.antt) combines two rows, regroups them into columns for the swaps and restores row order. [`Hosting`](proofs/Hosting.antt) feeds each result into the next block. |

The host must supply independent uniform tapes and execute the specified
schedule and slot permutation. The proof covers the finite model at the
Rattle contract boundary. It does not verify the host, PRNG, production
Rust binary or floating-point cutoffs, or give a mixing-time guarantee.

[The exact matrix test](tests/cycle.rs) groups draws by cutoff on a 3×3
torus with one negative seam bond. For all 256 projected states it checks
outgoing and incoming mass and exhibits a failure of detailed balance for
the whole cycle. [The overlapping-block test](tests/ladder.rs) compares
all spins against global energy recounts and transitive closures on 3×4
and 4×3 rectangles. Both run the Rust-compatible bodies with annotations
removed.

## The seeded lazy move

A blue bond joins two sites whose coupling is satisfied in both replicas.
A red bond joins sites where exactly one replica satisfies it. Start from a
seed, grow its blue component, then follow both colours to grow its grey
component. The second search is where two plausible mistakes change the
simulation.

Consider the [3×3 example](src/main.rt) in `main`. Take both cutoffs at
their maximum and start at site 0.

| Edge | What the search does | Why |
|---|---|---|
| 0 → 3 | Draw blue | Both replicas satisfy it. |
| 3 → 4 | Skip | The first search already ruled out blue. Flipping sites 0 and 3 makes this edge look newly eligible. |
| 0 → 1 | Draw red | Only one replica satisfies it. |
| 1 → 2 | Draw blue | Site 1 is outside the original blue component. This edge is fresh. |

A red-only extension misses site 2. Retrying blue everywhere adds site 4.
The correct answer is `blue = {0,3}`, `grey = {0,1,2,3}`, with one draw in
the first search and two in the second. For `k = 3` the two flips cancel on
the original blue component. Only sites 1 and 2 move.

### What the compiler checked

[`cmr`](src/main.rt) takes two spin arrays, a periodic rectangle of width
and height at least 3 with at most 2²⁴ sites, one signed bond per forward
edge, a chosen seed site, two integer cutoffs, a four-word generator state
and `k` in 1…3. Each sign uses a common unit magnitude and zero denotes a
missing edge. The two masks and stack may contain old data.

The [functional reference](specs/Lib.antt) evaluates the second search on
spins with the blue component already flipped. The implementation postpones
all writes. For an edge leaving blue, flipping both replicas at one endpoint
preserves single satisfaction. Within grey, any unvisited neighbour is
outside blue. These facts let the checker connect the two implementations.

- Both masks, the draw counts and final generator state agree with the
  reference. The seed belongs to blue and blue is contained in grey.
  Each phase consumes at most four words per site. A skipped edge consumes
  none and equality with the cutoff rejects the edge.
- The [loop invariants](proofs/Invariants.antt) relate the number of marked
  sites to the stack height plus the number of pops while work remains.
  Marking a fresh site gives room for its push. After at most `n` pops the
  stack is empty. The bounded implementation idles on any remaining rounds.
- The final pair at every site matches the two flips, including cancellations.
  The reported count measures sites where at least one replica changed.
  A separate contract checks seed expansion in `stream`.

### What balance means here

Let `D` be the number of possible draws, `p` the blue cutoff and `r` the
red cutoff. For cutoffs in [0,D] the [proof](proofs/Lib.antt) uses these
unnormalized edge weights and counts of draws.

| Satisfied replicas | Weight | Closed | Blue | Red |
|---:|---:|---:|---:|---:|
| 2 | D | D − p | p | 0 |
| 1 | D − r | D − r | 0 | r |
| 0 | D − p | D | 0 | 0 |

A closed edge can change rows. Weight times closed count is the same in
every row exactly when **(D − r)² = D(D − p)**. With D = 4, p = 3 and
r = 2, the three products are 4 × 1, 2 × 2 and 1 × 4.

The `flux` postcondition specializes this identity to D = 2⁶² and the
actual input and output spins of `cmr`. For any compatible fixed colouring
of the present edges, the product of the edge weights times the number of
draw assignments producing those colours is unchanged. Compatibility means
every occupied edge stays on one side of the grey boundary and every blue
edge also stays on one side of the blue boundary.

Two issues remain for the seeded path. [Deferred decisions](https://github.com/PeaBrane/antt-probability/blob/88b202573ac1165be0f84107c5c69de422e650f0/src/Decisions.antt)
allows adaptive draws when every query removes a fresh coordinate. Applying
that result to this DFS still requires proving freshness for its physical
edges. The floating-point cutoffs can also miss the identity. For example, at
T = 2.25 a local run of the Rust unit-bond sampler gave
`p = 3832249685165180416` and `r = 2715765228847920128`. The two sides
differed by about 1.25 × 10⁻¹⁷ after division by D². That residual alone
says nothing about the bias of a measured observable.

### Independent checks and limits

[The matrix test](tests/matrix.rs) uses a frustrated four-site loop on a
3×3 torus with the other sites isolated. It replaces the generator with
all 256 four-digit base-4 tapes. For each of 256 spin pairs, four active
seeds and three choices of `k`, the lazy search and an eager graph closure
give identical joint distributions of blue and grey masks. With cutoffs
(3,2) the weighted transition matrices are symmetric. Changing only the
red cutoff to 1 preserves agreement of the searches and breaks symmetry
for seed 0 and `k = 1`.

[The replay](../test_cmr.py) compiles the Rust-compatible body with the
annotations removed and compares it with extracted Peapods traversal and
bond code. It checks 5,000 moves, including 1,249 comparisons with Ising
FK for identical replicas and `k = 2`. The harness supplies the seed site,
flip choice and cutoffs, uses a separate Xoshiro implementation and
substitutes bounds-checked spin access. Neither test verifies the production
Rust binary. The proof excludes range sampling, floating-point conversion,
parallel scheduling and the union-find update.

## Reproduction

Run from the repository root with the [pilot prerequisites](../README.md#reproduction).

```sh
.venv/bin/python -B -m unittest experiments.rattle.test_cmr
mkdir -p tmp/rattle-pilot
modal run experiments/rattle/modal_pilot.py --mode cmr --out tmp/rattle-pilot/cmr.json
```

The Modal command checks the executable and requires eleven deliberate errors
to fail at the intended obligations. They cover both wrong colour rules,
cutoff equality, drawing on a skip, the wrong stack end, a missed
cancellation, counting a cancelled move, weighting red draws as blue,
reusing the cold bond tape, reading the wrong replica's swap energy and
feeding the same tape to both exchanges in the input distribution.
