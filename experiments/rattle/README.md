# Rattle pilot for Peapods

The [replica benchmark](upstream/README.md) runs the upstream
`rattle-parallel` and `rattle-rand` libraries against Rayon and Peapods.
That timing target has proofs disabled. The checked programs import
[AnTT Probability](https://github.com/PeaBrane/antt-probability/tree/88b202573ac1165be0f84107c5c69de422e650f0)
for the sweep's uniform draws, [replica schedules](sweep/README.md#interleaving-two-seeded-systems)
and [CMR equilibrium proof](cmr/README.md),
[AnTT Numerics](https://github.com/PeaBrane/antt-numerics) for sweep
rounding bounds and [AnTT Traversal](https://github.com/PeaBrane/antt-traversal)
for mark counts and queue capacity in Wolff and CMR.

This experiment asks whether the sequential, unit-coupling Ising sweep can
keep its speed and produce a smaller standalone executable on x86-64 Linux.
The timed Rust optimization is in the four-system square loop. Follow-up
checks also found [three simulator bugs](#rust-regressions).
Rattle stays outside the Cargo workspace and release pipeline.

**Decision.** Keep the production sweep in Rust. The
[archived tuning run](#rattle-follow-up) cut Rattle's elapsed time by 12–30%.
The executable was 53% smaller than Rust's, but only one of eight workloads
met the speed target against production. None met it against rustc compiling
the same source.

**Current experiment.** The [kernel](kernel.rs) now draws before the threshold
lookup and keeps the RNG state and running totals local for a single system.
In 2D the contribution from the other three neighbors can be computed
independently of the previous flip. The tables below predate these changes. To inspect
the source used for the archived timings and cold builds, run
`git show a2d846a:experiments/rattle/kernel.rs`.

**Verification.** The separate [one-system program](sweep/src/main.rt)
has a checked functional proof from a seed and a finite acceptance parameter
through any u32 number of sweeps on a runtime-sized periodic rectangle.
See [what was proved](#a-whole-2d-sweep) and the [proof notes](sweep/README.md).

## Cold application builds

Three fresh Modal containers compiled the archived tuned source. Times
include compilation and linking. The compilers were installed in the image.
The direct comparison starts with standard-library artifacts available and
no compiled application. Rust used musl, O3, one codegen unit and abort on
panic. Rattle used `--unproved -O3 --whole-program --no-fallback --threads 8`.
The runtime and size comparisons below use checked Rattle builds.

| Build | Median | Min–max |
|---|---:|---:|
| Rattle, proofs off, direct | 0.387 s | 0.378–0.447 s |
| rustc, no fat LTO | 1.336 s | 1.135–1.415 s |
| rustc, fat LTO as benchmarked | 3.678 s | 3.495–4.060 s |
| Rattle, proofs off, empty Bazel workspace caches | 30.981 s | 24.779–80.393 s |

The last row includes Bazel startup, dependency resolution and building
library inputs. In each container the order was Rust without and then with
fat LTO, Bazel, then standalone Rattle with the library files Bazel produced.
Each command wrote a fresh executable. The OS page cache was uncontrolled.
The binaries were byte-identical across repetitions within each configuration.
Three samples illustrate the difference in setup costs and the variability
of starting from scratch.

## First run

**Keep the production sweep in Rust.** The pilot passed replay and size.
All eight workloads exceeded the 3% slowdown allowance against both baselines.
The table shows median Rattle time divided by baseline time, with the one-sided
upper bound in parentheses. Each upper bound needed to be ≤1.03.

| Lattice | Systems | Rule | T | vs rustc, same source | vs Peapods |
|---|---:|---|---:|---:|---:|
| 64² | 1 | Metropolis | 0.7 | 1.679 (1.719) | 1.683 (1.741) |
| 64² | 4 | Gibbs | 2.27 | 1.557 (1.585) | 1.207 (1.228) |
| 128² | 1 | Gibbs | 1.25 | 1.679 (1.723) | 1.730 (1.743) |
| 128² | 4 | Metropolis | 4.0 | 1.554 (1.587) | 1.206 (1.237) |
| 16³ | 1 | Gibbs | 0.7 | 1.268 (1.300) | 1.317 (1.367) |
| 16³ | 4 | Metropolis | 2.27 | 1.237 (1.259) | 1.275 (1.332) |
| 32³ | 1 | Metropolis | 1.25 | 1.292 (1.307) | 1.334 (1.361) |
| 32³ | 4 | Gibbs | 4.0 | 1.198 (1.214) | 1.274 (1.302) |

* **Scope.** Peapods `5c8799c`, Rattle `3237c1496`, rustc 1.90.0. One
  Modal worker, pinned to logical CPU 0. The guest reported an unknown CPU
  model. These are serial sweeps. The adapter does no parallel tempering.
* **Replay.** All 576 prefixes, 72 sign transformations and the strict
  threshold case agreed. Timed runs also matched at both lengths.
* **Size.** The stripped static binaries measured 219,960 bytes for Rattle
  and 438,872 for Rust, a 49.9% reduction. Python wheel size remains unmeasured.
* **Balance.** Across 100 gain pairs from 20 production rows, the largest
  absolute normalized residual was about 2.02 × 10⁻⁸ for Gibbs at T = 2.27
  and g = 1. At T = 0.1 both rules give zero probability to uphill steps
  with ΔH ≥ 6 in the tables. The ideal probabilities are positive. Both
  binaries inherit this discretization from the same rows.

## Rust follow-up

For ±1 spins and bonds in {−1, 0, 1}, multiplying two signed bytes and
then extending the result gives the same answer as widening both operands
first. The latter ran faster for four interleaved square systems. Applying
it to all shapes cost 3–5% on cubic simulations in a six-variant screen.
[The production change](../../spin-sim/src/mcmc/sweep.rs) keeps the original
expression for every other case.

The confirmation used the real `spin-sim` release example on one logical CPU
and compared the change to the parent source at `5c8799c`. Each row is 24
pairs, 12 in each order after a warmup. Times are arm medians in ms/sweep.
The last two columns are the median and upper bound of **within-pair** time
ratios. All state checksums agreed. Six preliminary pairs of identical
adapter runs gave a median ratio of 1.006.

| Lattice | Rule | PT | Stock | Changed | Ratio | Upper |
|---|---|---|---:|---:|---:|---:|
| 64² | Metropolis | off | 1.026 | 0.899 | 0.863 | 0.877 |
| 128² | Gibbs | off | 4.395 | 3.835 | 0.864 | 0.874 |
| 64² | Metropolis | on | 1.076 | 0.919 | 0.856 | 0.875 |
| 16³ | Metropolis | off | 1.207 | 1.193 | 0.996 | 1.010 |
| 32³ | Gibbs | off | 10.626 | 10.626 | 1.008 | 1.028 |

Each upper bound uses rank 20 of 24, conservative for the five simulations
and eight adapter controls together. Four of the six adapter controls
outside the intended 2D four-system case had upper bounds above 1.03.
Their medians were within 2.5% of baseline. The data do not establish
a 3% bound for every possible use of the crate.

To repeat a single arm, build the example at the desired revision with
`RUSTFLAGS=-Ctarget-cpu=x86-64-v3 cargo build --locked --release -p spin-sim --example bench`.
Pin the executable to one CPU on Linux. Use `RAYON_NUM_THREADS=1`,
`PEAPODS_SEQUENTIAL=1`, `PEAPODS_NREAL=1`, the default 16 temperatures,
two replicas and bimodal couplings. Set `PEAPODS_DIM`, `PEAPODS_L` and
`PEAPODS_SWEEP` as shown above. Use `PEAPODS_MODE=metropolis` for either
single-spin rule, `PEAPODS_MODE=pt` for the PT row and
`PEAPODS_SWEEPS` of 128, 32, 128, 128 and 16 respectively.

## Rattle follow-up

The new stripped static executable was **203,576 bytes** vs **434,776 bytes**
for the same source built by rustc. Replay reproduced the first run's digest
across all 576 prefixes, 72 transformations and the threshold boundary case.
All timing inputs and expected outputs matched their first-run SHA-256s.

Original and tuned are median nanoseconds per attempted flip on the same
worker. Comparisons are paired median time ratios, tuned divided by the
indicated arm. Parentheses contain the simultaneous upper bounds for the
two gate comparisons. Peapods includes the Rust change described above.

| Lattice | Systems | Rule | T | Original | Tuned | vs original | vs rustc | vs Peapods |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 64² | 1 | Metropolis | 0.7 | 13.81 | 9.76 | 0.707 | 1.311 (1.334) | 1.211 (1.233) |
| 64² | 4 | Gibbs | 2.27 | 8.74 | 7.10 | 0.805 | 1.088 (1.125) | 1.136 (1.168) |
| 128² | 1 | Gibbs | 1.25 | 13.83 | 9.68 | 0.698 | 1.301 (1.336) | 1.208 (1.231) |
| 128² | 4 | Metropolis | 4.0 | 8.58 | 6.95 | 0.816 | 1.071 (1.097) | 1.133 (1.160) |
| 16³ | 1 | Gibbs | 0.7 | 12.04 | 10.32 | 0.858 | 1.339 (1.350) | 1.126 (1.147) |
| 16³ | 4 | Metropolis | 2.27 | 10.35 | 8.20 | 0.796 | 1.047 (1.058) | 0.999 (1.016) |
| 32³ | 1 | Metropolis | 1.25 | 11.95 | 10.58 | 0.883 | 1.331 (1.356) | 1.170 (1.196) |
| 32³ | 4 | Gibbs | 4.0 | 10.75 | 8.73 | 0.815 | 1.086 (1.128) | 1.037 (1.087) |

All 192 timing blocks completed with no exclusions. The initial six A/A
pairs for the same Rust binary gave a median ratio of 1.009. With process
startup and setup included, long runs took 10–29% less time than original
Rattle, and short runs took 5–27% less.

[The original loop](baseline.rs) computed each neighbor on demand.
The archived tuned loop stores both directions of every bond once, then
carries the immediately preceding updated spin along the row. At the first
site the preceding spin is across the seam and still has its old value.
The new loop uses a mask to apply the spin and observable changes after the
same strict threshold comparison. Reading one raw RNG word per visit is
unchanged. Preprocessing costs time at startup and adds a table with 20
bytes of fields per site in 2D or 30 in 3D, before padding. The incremental
timings deliberately remove fixed costs, so short runs may fare worse.

Modal exposed eight logical CPUs, one NUMA node and a quota of eight CPUs.
SMT siblings, physical CPU type and frequency policy were unavailable.
`perf` events returned ENODEV and Callgrind could not start the Rattle
binary. GDB samples of the original pointed to the field, threshold and
spin update in the loop. All reported timings were taken without a profiler.

## What the checker sees

[The Rattle program](contracts/src/main.rt) checks four total functions.

* `adjacent` takes a coordinate and an extent of at least three. Both neighbors
  must be in range. Four clauses distinguish stepping from wrapping on each end.
* `check_axis` calls `adjacent` again at both neighbors. The three coordinates
  must be distinct, and both round trips must return to the starting point.
  Length two would violate distinctness even though both round trips work.
* `flip` takes a spin of ±1, a negatable i32 field and a Boolean decision.
  The proposed gain is −s h even when the move is rejected. On acceptance the
  change in the interaction sum −H is twice the gain. ΔM is new spin minus old.
* `check_step` computes the incident bond sum s h before and after the move.
  Returning zero requires their difference to equal the reported change.
  It also checks that replacing (s, h) by (−s, −h) preserves gain and Δ(−H)
  and reverses the final spin and ΔM for the same decision.

The proofs in `check_axis` and `check_step` range over all inputs meeting their
preconditions. The calls from `main` exercise examples. As a negative control
the driver changes the factor of two to one in a remote copy and requires
rejection at the `gained` postcondition. The checker found spin = field = +1
and an accepted move, with −1 reported where −2 was required.
No custom axioms are added. See the upstream
[trust assumptions](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md).

The timed [kernel](kernel.rs) is a separate program, compiled from exactly the
same Rust-dialect source by both compilers. Its Rattle build requests a checked
verdict. That does not transfer the functional contracts to the timed loop.

## A whole 2D sweep

[check_sweep](sweep/src/main.rt) is total for one system on a row-major
torus with w,h ≥ 3 and wh ≤ 2²⁴. Both spin slices must start equal. Each
site has a Boolean spin, right and down bonds interpreted by sign, and a
supplied signed 64-bit draw. A nine-entry signed threshold row is shared by
the sites. This proof uses physical H. The benchmark reports changes in −H.

* At every prefix, the cached state agrees with both a direct-read sweep
  and an [immutable recurrence](sweep/specs/Lib.antt). The reference
  computes its own neighbor indices and threshold index. The recurrence
  shares definitions of the field and bonds with the proof. Acceptance is
  strict, including ties.
* At every prefix, the running ΔH and ΔM equal the differences between the
  current and initial global sums. The [induction](sweep/proofs/Lib.antt)
  identifies the two changed bond sources per axis and sums their changes.
  [Loop invariants](sweep/proofs/Invariants.antt) carry these facts across
  writes to the spin slice. The executable also recomputes both sums and
  checks them before returning.
* The verified executable runs a 4×3 corner flip with eleven exact ties.
  [A Rust replay](test_sweep.py) separately checks the executable body,
  omitting the proof annotations, on 32 small inputs against the Python
  oracle.

### From a system seed to the final observables

The same checked target also contains a single-system specialization of
the tuned algorithm. `seeded` takes the Peapods realization seed, system
index, initial spin and bond arrays, an initialization flag, an update
rule, an integer weight q and a sweep count. It builds the neighbor table
and nine thresholds and uses a cached left neighbor and a bit mask to
update each spin. The returned tuple is (four RNG words, ΔH, ΔM, H, M).
The final spins are written into the input buffer.

* The compiler checked agreement with a [pure recurrence](sweep/specs/Lib.antt)
  at each site of a pass and after each pass. The initial state is either
  supplied or drawn from the system stream. The final RNG equals the
  derived stream advanced by wh words per sweep and another wh when
  initializing randomly. A certain acceptance still consumes a draw.
* One initial count and the accumulated changes give the final global
  energy and magnetization. This holds for 0 through 2³²−1 sweeps. The
  [proof](sweep/proofs/Lib.antt) covers signed arithmetic, unsigned
  wrapping and valid indexing under the documented preconditions.
* q/65536 represents the weight exp(−2/T). For Metropolis and Gibbs,
  [`accepted_cutoff`](sweep/specs/Lib.antt) proves that the strict signed
  comparison accepts exactly the floored cutoff among 2⁶² possible draws.
  If the probability before rounding differs from a rational reference
  by at most ε, `accepted_error` bounds the error under a uniform draw
  by strictly less than ε + 2⁻⁶². This assumes an input error bound.
  It gives no accuracy guarantee for Rust's `exp` or the native table
  that `simulate` can consume.
* On the same 62-bit word, how often can two rules disagree?
  The `coupling` clause of [`cutoff`](sweep/src/main.rt) counts exactly
  |k − t| such words, where k is the expected accepted count for the
  selected rule and t is any reference count between 0 and 2⁶² inclusive.
  The proof connects the signed machine comparison to
  [`threshold_gap`](https://github.com/PeaBrane/antt-probability/blob/88b202573ac1165be0f84107c5c69de422e650f0/src/Coupling.antt)
  on natural numbers. Dividing by 2⁶² gives the disagreement probability
  for one uniform word. Two trajectories can diverge after that decision.
* For weight x/2⁶⁴ in [0, 1], `accepted_pair` proves
  |p(uphill) − (x/2⁶⁴) p(downhill)| < 2⁻⁶² for the two acceptance
  fractions. This allows a nonzero residual. At q = 1 and gain magnitude
  four, `rounded_pair` shows that Metropolis accepts no uphill draws and
  every downhill draw.

The checked executable also runs five seeded Gibbs sweeps and checks every
spin, all four final words and both pairs of observables. [The seeded
tests](test_seeded.py) exercise 120 cases with an independent rational
table and scalar recount. The local tests use rustc to run the executable
body of the checked program with the annotations removed. They also
enumerate all 524,296 forward/reverse pairs in the finite model. Each
absolute single-site flux residual was below 2⁻⁶² for ideal uniform draws.

The `smoke` run checked four random starts against [Peapods'
initializer](initial.rs), comparing spins and four subsequent outputs.
All 120 replays from the resulting fixture format matched the scalar
oracle on the production adapter and both timed binaries. Their Rust
and Rattle executable hashes matched the full benchmark. The [proof
notes](sweep/README.md) explain how to repeat these checks.
There is no correspondence theorem for
`kernel.rs`, production Rust or 3D, and no claim of ideal randomness,
detailed balance, mixing or convergence.

## A Wolff cluster update

The separate [Wolff program and proof](wolff/README.md) check a complete
2D Ising single-cluster move. The cluster is exactly the seed component,
the queue terminates without duplicates, and the boundary energy update
equals the global difference. A finite detailed-balance identity holds
for a common list of valid seed-and-mask events. The program preassigns
bond draws. The production DFS samples lazily. Their memberships matched
for every 3×3 mask and seed with the same active edges. The timing and
size tables above cover single-spin sweeps only.

## Two-replica CMR and replica exchange

The [exact cycle](cmr/README.md#equilibrium-on-a-temperature-ladder)
combines Metropolis sweeps, indexed CMR bond draws and replica exchange.
For two replicas per temperature on the signed 2D lattice,
[`program_equilibrium`](cmr/proofs/Lib.antt) proves that counting the
decoded outputs of calls satisfying the checked `cycle` contract preserves
the product Gibbs law. The proof covers fixed sequences of overlapping
adjacent blocks, independent uniform integer tapes and a common rational
weight grid. The host scheduler and random source remain external.
The whole cycle can violate detailed balance. The pilot timings above
cover the single-spin kernels only.

The [CMR program and proof](cmr/README.md) follow the lazy search used by
Peapods. Both masks, final spins, moved-site count and generator state
match a reference that performs the blue flip before the second search.
The proof also relates the actual output to a fixed-colouring balance
identity when the integer cutoffs are compatible. An exact transition
matrix test explores the distinction between matching the traversal and
preserving balance. An independent replay checks 5,000 moves against the
production traversal code.

## Rust regressions

Code review and failing Rust tests uncovered three issues while building
the CMR comparison. The timings above predate these corrections.

- [Splitting a simulation](../../spin-sim/src/simulation/mod.rs) between
  an RMC step and a CMR update lost a deferred snapshot. With statistics
  off, this could change the graph algorithm and the final spins. Pending
  snapshots now survive the call boundary with the same interval.
- At J = T = 2⁻¹²⁶, a [cluster activation rate](../../spin-sim/src/clusters/utils.rs)
  overflowed before multiplication by J. The seeded regression opened
  512 of 512 blue bonds instead of the 501 observed at J = T = 1. The
  sampler widens the division when the single-precision rate overflows.
- At T = 2⁻¹²⁷, the [generic sweep](../../spin-sim/src/mcmc/sweep.rs)
  multiplied a zero field by infinity. Metropolis flipped zero of 16 spins
  instead of all 16. The fallback moves the factor of two onto the field.

## What the experiment compares

[The adapter](production.rs.in) runs the actual `single_spin_sweep` in an isolated
copy of the crate. It supplies the original f32 lookup rows to all
executables. For replay, the harness supplies identical ±1 spins, bonds drawn
uniformly from {−1, 0, 1} and raw Xoshiro256** states. It bypasses production
seed expansion and initialization.
The standalone binaries return every final state word. The adapter uses
the next four raw draws to compare the private generator state without unsafe
layout assumptions.

[The scalar reference](fixtures.py) enumerates forward edges using coordinates,
applies each attempted flip immediately and recomputes both totals after each
sweep. Replay shapes 3×5 and 3×4×5 have periodic boundaries. The
harness reruns every prefix from zero through eight sweeps, for 1–4 systems,
both acceptance rules and four temperatures. A separate test puts two systems
on opposite sides of the strict acceptance threshold. Sign changes use
sᵢ → ηᵢ sᵢ and Jᵢⱼ → ηᵢ ηⱼ Jᵢⱼ. These predict new final spins and ΔM while
preserving every bond contribution and the final random stream.

[Balance checks](balance.py) use exact rational intervals for the normalized
single-site flux difference p(−g) − exp(−2g/T) p(+g) for every positive gain g.
Each probability counts accepted integers out of 2⁶² under an ideal uniform
draw. The temperature is the exact binary32 value used by the adapter.
This measures numerical asymmetry of a table. It gives no bound on mixing,
equilibrium bias or the reversibility of a deterministic sweep.

## Gates and measurement

* Require exact byte agreement on the common outputs. A mismatch stops the run.
* Require at least a 10% reduction in stripped, statically linked executable size
  against rustc with musl. The timing uses the original binaries. Startup code,
  standard libraries and linkers differ. This gate says nothing about wheel size.
* Require at most 3% slowdown in each of eight workloads against both the
  same-source Rust and production baselines. Use 24 paired rounds on one
  logical CPU. The follow-up adds original Rattle as a fourth arm, so each
  permutation occurs once and each relative order of the three gate
  executables occurs four times. Subtract a run with one eighth
  as many sweeps from each long run to estimate the incremental cost of
  14,680,064 attempted flips. Check all outputs outside the timing interval.
  The one-sided median upper bound is order statistic 20 of 24 from a sign
  test with a Bonferroni correction across 16 comparisons. Nominal family
  coverage is at least 95% assuming independent timing pairs within a case.
  One cloud worker cannot establish performance across machines.
* Keep the broader functional verification gate separate. Proof of the local
  specifications alone cannot pass it.

## Continuous checks

The [Rattle parity workflow](../../.github/workflows/rattle.yml) runs on
changes to the pilot, Rust simulator or build inputs. On x86-64 Linux,
[`ci.py`](ci.py) checks the flip, seeded sweep, Wolff and CMR programs
and executes their examples. It compares the published binaries with the
checker verdicts, including for the timed kernel.

The timed kernel, rustc on the same source and a production Rust adapter
must agree on 576 trajectory prefixes, 72 gauge transformations, a strict
cutoff case and 120 seeded prefixes. The seeded checks also compare four
native starts. Separate unit tests cover the cluster replays and exact
small transition matrices. These jobs use GitHub runners without Modal
credentials. Timing and mutation checks stay in the manual pilot.

Pushes to `main` reuse Bazel's disk and repository caches when the runner
has at least 20 GiB free for the cache and a fresh build. The GitHub
cache key includes the runner architecture and hashes of the toolchain
pins and build script. Bazel checks the inputs of each action, including
the proof sources. The job requests the intermediate `.verdict` files
even on cache hits and compares them with all five executables. A manual
workflow run or pull request starts with an empty cache.

To run the workflow locally, use x86-64 Linux with AVX2, Rust 1.90.0 with
the musl target, Python 3.11 or later, Git, curl, tar and zstd. Run the
unit tests below followed by `.venv/bin/python -B -u experiments/rattle/ci.py`.
The script downloads the pinned toolchain into a temporary directory and
runs Bazel in batch mode. CI and Modal use the [same commit pins](driver.py)
for the AnTT libraries. CI fetches each dependency once under `pilot/`.
Modal fetches only the selected program's dependencies and records their
revisions in the JSON report. Set `RATTLE_BAZEL_CACHE` to a dedicated trusted
directory outside the checkout to reuse build actions across local runs.

## Reproduction

From the repository root, with an existing Modal profile and enough credit,
run the following in order. Each invocation uses one 8-core, 32 GiB function
with a 40-minute ceiling and no application retries. The launcher sends only
the selected pilot files, manifests, lockfile and tracked Rust crate sources.
It uses the pinned upstream source and the unofficial
[prebuilt compiler](https://github.com/CS21B043/rattle-bench/releases/tag/rattle-3237c1496)
with archive and compiler digests checked. The compiler digest is also
[reported by independent bootstraps](https://github.com/anthropics/rattle/issues/13).
Use trusted input only.

```sh
.venv/bin/python -B -m unittest discover -s experiments/rattle
mkdir -p tmp/rattle-pilot
modal run experiments/rattle/modal_pilot.py --mode cold --out tmp/rattle-pilot/cold.json
modal run experiments/rattle/modal_pilot.py --mode probe --out tmp/rattle-pilot/probe.json
modal run experiments/rattle/modal_pilot.py --mode contracts --out tmp/rattle-pilot/contracts.json
modal run experiments/rattle/modal_pilot.py --mode sweep --out tmp/rattle-pilot/proved.json
modal run experiments/rattle/modal_pilot.py --mode wolff --out tmp/rattle-pilot/wolff.json
modal run experiments/rattle/modal_pilot.py --mode cmr --out tmp/rattle-pilot/cmr.json
modal run experiments/rattle/modal_pilot.py --mode smoke --out tmp/rattle-pilot/smoke.json
modal run experiments/rattle/modal_pilot.py --mode bench --out tmp/rattle-pilot/bench.json
```

The benchmark command exits successfully when it produces a valid report.
Read `size_pass` and each timing's `rust.passed` and `production.passed` for
the gate decisions. The report includes source hashes and raw paired timings.

The volume `peapods-rattle-3237c14-pilot` caches build actions and downloads.
The separate `cold` mode uses fresh Bazel output and repository directories,
disables the action cache on disk and builds only the unproved target. It
also runs the standalone compiler from a directory containing just the
application source with standard-library inputs supplied separately. No
unproved executable is run. The `probe` command checks the proof toolchain
and is optional for timing. The `bench` command times checked executables.
