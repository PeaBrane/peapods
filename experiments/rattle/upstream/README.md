# Seeded replicas with upstream parallel and rand

This runtime experiment builds both source archives without patches.

| Source | Commit |
| --- | --- |
| [alexvresearch/rattle-parallel](https://github.com/alexvresearch/rattle-parallel/tree/6a96f12363c6b198b5b9f506dfb71530c3a24db4) | `6a96f12363c6b198b5b9f506dfb71530c3a24db4` |
| [PraxisGrove/rattle-rand](https://github.com/PraxisGrove/rattle-rand/tree/591bf1a4521b8908aacb0092309779397eba5938) | `591bf1a4521b8908aacb0092309779397eba5938` |
| [anthropics/rattle](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) | `3237c1496bb7566637d2bacf51c67d8c984d4e56` |

**The executable is unproved.** The upstream RNG package declares
`proved = False`. Rattle prevents a verified client from depending on it.
The [binary rule](BUILD.bazel) builds in the Rust dialect at O3 with proofs
disabled. No safety or correctness theorem covers this binary or its use of
the libraries. The [checked single-system sweep](../sweep/README.md) is a
separate target. The build uses the [pilot's pinned compiler](../toolchain.py)
and the source tree and standard library matching that compiler. The compiler
itself comes from the pilot's digest-checked prebuilt archive.

## Workload

Each batch simulates one periodic 2D ±1 bond realization with independent,
randomly initialized Ising replicas at T = 2.27. Seeding follows
`Realization::new` and uses the system index, so scheduling cannot change a
stream. The two forward bonds of site i are the high-bit signs of SplitMix64
at seed XOR (2i + axis). Each spin update compares the top 62 bits of a
fresh Xoshiro256** word against a native Peapods acceptance threshold, even
for certain acceptance. The sweep order is row major.

* [Rattle](src/main.rs) uses `Pool::with_min_len(workers, 1).map_range`,
  `rattle_rand::SplitMix64` and `rattle_rand::Xoshiro256StarStar`.
  Grain 1 matters because the default would serialize these batches.
* [Rust](src/rayon.rs.in) uses Rayon 1.11 and rand_xoshiro 0.6 under the
  workspace lockfile, Cargo release and `-Ctarget-cpu=x86-64-v3`. The Rayon
  and Rattle paths compile the same [replica code](src/kernel.rs). A task
  owns its replica from seeding through the last sweep.
* The additional production control uses `spin_sim::Realization::new` and
  compiles the repository's private `single_spin_sweep`, geometry and parallel
  helpers directly into the worker adapter. It uses the parallel path with
  an inter-replica barrier after every sweep. It includes extra initialization,
  native table construction and a final copy into per-replica output vectors.
  Use the same-source Rayon comparison for a closer match in work.

The control runs twice unchanged. The harness requires exact agreement
between all six combinations of implementation and worker count on **every**
run. It compares all spins, the integer interaction sum (−H), magnetization
and four subsequent RNG words per replica, in order. The four words test
advancement through the public API. Private state is inaccessible. A Python
recount checks the final sums. For the small fixtures the [scalar
oracle](../fixtures.py) independently replays every attempted flip using
[the pilot's seed expansion](../test_seeded.py) and the same native table.
The smoke fixtures include singleton, uneven and non-square cases, zero
sweeps, one sweep and seven sweeps under both update rules.

## Reproduction

Run from the Peapods root with the pilot's configured Modal CLI and a
populated pilot cache. The worker mounts the cache read-only and builds
from a fresh directory. Cargo runs offline, so a new account first needs
the Rust dependencies cached by the [pilot smoke run](../README.md#reproduction).
The launcher sends the two archives, benchmark source, fixture helpers,
manifests, lockfile and tracked spin-sim Rust source files. Optional
`BENCH_TOOLS` points to a directory containing `measure_guard.sh` and
`host_preflight.sh` for logging host details. Only use trusted scripts.
Each invocation runs one 8-vCPU, 32 GiB function for at most 15 minutes,
with retries disabled. Choose new output paths for each run.

```sh
mkdir -p tmp/replicas
curl -fsSL https://codeload.github.com/alexvresearch/rattle-parallel/tar.gz/6a96f12363c6b198b5b9f506dfb71530c3a24db4 -o tmp/replicas/parallel.tar.gz
curl -fsSL https://codeload.github.com/PraxisGrove/rattle-rand/tar.gz/591bf1a4521b8908aacb0092309779397eba5938 -o tmp/replicas/rand.tar.gz
PYTHONPATH="$PWD/experiments/rattle" modal run experiments/rattle/upstream/modal_replicas.py --sources tmp/replicas --out tmp/replicas/smoke
PYTHONPATH="$PWD/experiments/rattle" modal run experiments/rattle/upstream/modal_replicas.py --sources tmp/replicas --out tmp/replicas/bench --mode bench
```

The launcher rejects unexpected archive digests. Each output directory
contains `inputs.json`, `run.log` and `receipt.json`. A nonzero exit code
invalidates the run. The smoke mode exercises timing with a small workload.
Use only the full mode for comparison.

## Timing protocol

Both workloads attempt 16,777,216 flips per batch. Metropolis runs 64
replicas on a 64×64 lattice for 64 sweeps with seed 24301. Gibbs runs 32
replicas on a 128×128 lattice for 32 sweeps with seed 51966. One full
replay per arm warms the file cache and validates output before sampling.
Four back-to-back A/A pairs repeat Rayon with four workers. Each of 24
subsequent blocks contains all six arms in shuffled, balanced order. Every
arm occupies every position four times, and each relative order occurs
12 times per pair. The harness excludes no observations.

Each observation starts a fresh process. The in-process `Instant` timer
covers one full batch from dispatch or production initialization to
ordered output vectors, including replica allocation, seeding, initial
spins, initial and incremental sums, all attempted flips and four trailing
RNG draws. Startup, pool construction, bond generation, input parsing,
serialization, validation and teardown are outside the timer. The first
dispatch can include worker startup. Pool sizes are checked. As a separate
concurrency check the runner measures total child CPU seconds divided by
elapsed process seconds, including startup and I/O. Its median must reach
1.2 for each four-worker arm in a full run. This coarse measurement cannot
establish that exactly four threads ran simultaneously.

The comparison uses median within-block elapsed-time ratios, with the
7th and 18th ordered ratios giving a two-sided sign interval with at least
95% coverage for independent, identically distributed pairs. Coverage
is per comparison. A 3% difference is of practical interest following
the pilot. The larger pilot's release criteria use different workloads,
timers and multiple-comparison adjustments.

## Results

The [recorded run](results.json) used one x86-64 Linux container with
eight virtual CPUs and the same four-CPU affinity mask for all arms. The
platform hid the physical CPU model, frequency policy and SMT topology.
All 288 timed batches reproduced the exact reference output. Times are
median milliseconds per batch. The last column reports the paired median
ratio against the shared-source Rust implementation with its sign interval.

| Workload | Workers | Rattle | Rayon | Production | Rattle / Rayon |
| --- | ---: | ---: | ---: | ---: | ---: |
| Metropolis 64² | 1 | 189.49 | 128.46 | 145.50 | 1.47 [1.45, 1.49] |
| Metropolis 64² | 4 | 49.18 | 31.60 | 42.00 | 1.56 [1.51, 1.59] |
| Gibbs 128² | 1 | 193.68 | 132.05 | 147.83 | 1.48 [1.44, 1.49] |
| Gibbs 128² | 4 | 49.94 | 32.44 | 42.34 | 1.56 [1.52, 1.58] |

Rattle's paired speedups from one to four workers were 3.84× and 3.85×.
Its four-worker runs averaged 3.73 and 3.74 CPUs by the process-level
check. Four-worker Rattle took 17% and 19% longer than production.
The same-source gap was already present with one worker. These results
alone cannot assign that gap to the scheduler, RNG or compiler. In the
four-worker Rayon A/A runs the second/first ratio ranged from 0.93 to
1.03. The four-worker Rattle/Rayon median ratio stayed above 1.52 in both
relative orders and in both halves of each run.

The JSON contains the ordered nanosecond observations under `blocks_ns`,
the control pairs, per-arm summaries, source and executable digests,
and output digests. Each block lists its arms in invocation order.
Results describe these two workloads on one virtualized host. They do
not cover cluster updates, replica exchange, Python bindings or
statistical convergence.

A separate diagnostic added only `#[inline(always)]` to
`Xoshiro256StarStar::next_u64` in a disposable copy of the RNG source.
After rebuilding, the entire Rattle executable was byte-identical to
the one measured here. That change provides no benefit for this build.
The Rattle update loop still contains signed overflow checks. Cargo
release uses its default overflow policy. The cost of those checks
has not been isolated.
