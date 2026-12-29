# A checked Wolff move

Can the code flip *exactly* the connected component of the seed, even if it
wraps around both seams, and still get both global observables right? The
[Rattle program](src/main.rt) checks that contract. The [AnTT proof](proofs/Lib.antt)
also gives a finite detailed-balance identity for the cluster transition.

## What runs

The input is a rectangle of width w with N = wh sites. Both sides are at least
three and N ≤ 2²⁴. Spins are Boolean with true representing +1. The vertical
and horizontal forward couplings at i occupy slots 2i and 2i+1. Their signs
represent −1, 0 and +1. Separate output and scratch slices have the lengths
in the contracts. The example uses a realization seed of 42 and system 3.

* `try_step` consumes one 62-bit draw to choose a site. It accepts only the
  largest initial range divisible by N. A draw in the remainder returns the
  sentinel N, advances the RNG once and leaves every other buffer untouched.
  A caller can retry with the advanced state. The totality proof covers
  one attempt. It makes no claim about how many retries a caller will need.
* `wolff` accepts a chosen site. `activate` spends one draw on each of 2N
  physical bonds. A bond opens only when Jᵢⱼ sᵢ sⱼ > 0 and draw < p.
  A successful `try_step` thus advances the stream by 1 + 2N words. The
  threshold p is an integer from 0 to D = 2⁶². Temperature conversion is
  outside the contract.
* `grow` returns the cluster size. The first size entries of q enumerate
  exactly those sites. m[i] is the one-based discovery rank or zero.
  `flip` writes a new spin buffer and returns ΔM. `change` scans the
  forward edges but adds only crossing contributions to ΔH.

The [Peapods fast path](../../../spin-sim/src/clusters/fk.rs) uses a stack,
samples lazily and chooses the site with rand's range sampler. Equal starting
RNG states generally diverge between these implementations. Here we can
separate the mathematical question about a fixed graph from the order in
which the sampler visits it. The proof covers this 2D Ising implementation.
It doesn't cover production Rust, general coupling magnitudes, CMR, XY or
Swendsen–Wang.

## Why the queue proof works

The key definition is [component](specs/Lib.antt). The marked set contains
the seed and is closed under every active edge. It is also contained in
*every* closed set containing the seed. The first condition prevents a
missed branch. The second rules out including a disconnected component.

At cursor c the [loop invariant](proofs/Invariants.antt) says that the first c
directed edge checks already satisfy closure. Each newly reached endpoint
inherits membership in every closed set from its parent. The inverse ranks
prove uniqueness, and the number of marked sites equals the queue length t.
An unmarked endpoint implies t < N, so its insertion fits. The measure is
4N − c. Using 4t − c would fail because t can increase.

For energy, count each physical bond once in H = −Σ Jᵢⱼ sᵢ sⱼ. Flipping
both endpoints leaves their product unchanged. Flipping just one reverses
it. The proof accumulates these identities over every edge, including
inactive bonds that cross the cluster boundary.

    ΔH = 2 Σ(crossing bonds) Jᵢⱼ sᵢ sⱼ = H(after) − H(before)
    ΔM = M(after) − M(before)

## What detailed balance means here

For an ideal independent uniform draw per edge, the relative weight of an
unsatisfied nonzero bond is (D − p)/D. At a physical temperature T the
intended ratio is exp(−2/T). The finite integer threshold defines the
ratio actually used here. Rounding can change it. At p = D a frustrated
lattice may have no configuration of positive weight.

For each bond, multiply its equilibrium weight by the number of draws
producing its open or closed state. These are the factors in `mass` and
`ways`. `draw_interval` checks the cutoff and complementary counts.

| Bond before the flip | Weight | Draws opening it | Draws closing it |
|---|---:|---:|---:|
| Satisfied | D | p | D − p |
| Unsatisfied | D − p | 0 | D |
| Absent | D | 0 | D |

An open edge cannot cross the boundary. A nonzero crossing edge is therefore
closed. Its product is D(D − p) in **both** directions, even though the
flip exchanges satisfied and unsatisfied. Every other edge keeps its
interaction. `balance` multiplies this identity over the whole lattice.
`same_component` and `involution` show why reversing the move works even if
the discovery ranks differ.

For states s and u, `detailed_balance` proves the following integer identity
for any common finite list of valid (seed, mask, component) records.

    weight(s) × paths(s → u) = weight(u) × paths(u → s)

Here paths sums the draw multiplicities of exactly the records that take
one state to the other. Taking one record for every seed and every mask
gives the full independent-draw transition after dividing by the common
N × D^(2N). The theorem is parameterized by a valid list. It doesn't construct
that exhaustive list or prove normalization of the resulting distribution.
The interpretation assumes a uniform seed and independent draws. A particular
deterministic xoshiro stream is checked against its bit recurrence. Randomness,
mixing time and convergence are separate questions.

## Reproduce

From the repository root, with the [pilot prerequisites](../README.md#reproduction),
run the differential tests and then the full compiler check.

```sh
.venv/bin/python -B -m unittest discover -s experiments/rattle -p test_wolff.py
mkdir -p tmp/rattle-pilot
modal run experiments/rattle/modal_pilot.py --mode wolff --out tmp/rattle-pilot/wolff.json
```

The checked executable exercises a six-site component crossing both seams
and a deliberately rejected site draw. The launcher mutates a disposable
copy one line at a time and requires failures at specific obligations.
For iteration in the pinned compiler tree, place the [pinned traversal library](../driver.py)
in `pilot/traversal/` alongside `pilot/wolff/`. CI and Modal stage it automatically. Use
`bazel run //pilot/wolff:wolff.dev -- --only grow`. Finish with the full
`bazel build //pilot/wolff:wolff` and run the executable.

The [local harness](../test_wolff.py) compiles the executable body with
rustc after removing annotations. These are independent tests.

* All 262,144 masks and nine seed sites on a 3×3 torus agree with the
  repository's actual DFS and lattice indexer, with a fixed-mask callback.
* 128 seeded fixtures use scalar union-find, global recounts, strict
  ties, extreme thresholds and all four final generator words.
* The [matrix test](tests/replay.rs) enumerates all 512 configurations
  of a frustrated, diluted 3×3 example at p/D = 3/4. It checks every row
  sum and all 262,144 directed pairs with exact integer weights.
