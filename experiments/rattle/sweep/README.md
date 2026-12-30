# Proving periodic Ising sweeps

Start at [check_sweep](src/main.rt). It accepts dimensions, equal initial
spin buffers, signed bonds, draws and a threshold row. The result is the
change in **physical H** followed by the change in M. Both buffers are
updated. This is a checked experiment. The timed multi-system binary uses
other code.

## Following the seed

The second entry point, `seeded`, takes a realization seed and a system
index. The rectangle has w,h ≥ 3 and n = wh ≤ 2²⁴. The two bond buffers,
spin buffer and scratch table have n entries each. The scratch table can
contain anything. The signs of the right and down bonds are the couplings.
Here is the data flow, in pseudocode.

```text
g = stream(root, system)
if random: s, g = start(s, g, n)
h0, m0 = totals(s)
row = thresholds(q, gibbs)
s, g, dh, dm = simulate(s, g, row, sweeps)
return g, dh, dm, h0 + dh, m0 + dm
```

The program counts once *after* initialization, then updates the two
observables incrementally. The contract compares the returned totals with
the mathematical sums on the final spin buffer. A caller that has a row
and stream already can use `simulate` directly.

**Finite probabilities.** For q from 0 to 65536 and gain g from −4 to 4,
let x = (q/65536)^|g|, with x = 1 at g = 0. Set the numerator to x
for g < 0 and 1 otherwise. Divide by 1 for Metropolis or 1+x for Gibbs.
The cutoff is floor(2⁶² times that probability). In the program, each
weight is scaled by 2⁶⁴ so even the fourth power is integral. The largest
shifted numerator is 2¹²⁶ and the largest denominator is 2⁶⁵. Both fit
in u128. Floating-point temperature conversion and the distribution of
the generator are separate questions.

**How close is single-site balance?** For an ideal uniform 62-bit draw,
write p(g) for the fraction accepted at gain g. The [Rust replay
harness](../test_sweep.py) enumerates all 65,537 q values, both rules and
four positive gains. For each of these 524,296 pairs, the test checks
|p(−g) − (q/65536)ᵍ p(g)| < 2⁻⁶² by cross multiplication in u128.
The residual can still be nonzero. When q = 1 and g = 4 the uphill
Metropolis probability before rounding is 2⁻⁶⁴, and the cutoff rounds
to zero. This exhaustive test concerns the finite input weight. It
doesn't cover the conversion from T or reversibility of a whole sweep.

**Two independent obligations.** The state after site i must agree with
the immutable reference, including the four-word generator state. The
generator alone must also agree with advancing the starting state n×k
times for k sweeps, plus n when `random` is true. The latter expression
doesn't mention a spin, bond or threshold. It captures the convention
that even guaranteed moves advance the stream. The theorem states equality
of states. It makes no claim that a particular state uniquely identifies
the number of calls.

## Interleaving two seeded systems

[`interleaved_launches`](specs/Lib.antt) schedules two systems for a and b
whole sweeps on the same bond geometry. Each has its own spin buffer and
generator state. For any policy choosing a system with remaining work,
a + b dispatches give exactly the two `launched` results, including both
final generator states. The `trajectory` and `stream` clauses of
[`seeded`](src/main.rt) describe those same observations.

The proof identifies one complete sweep with one local state transition
and then uses [`pathwise`](https://github.com/PeaBrane/antt-probability/blob/88b202573ac1165be0f84107c5c69de422e650f0/src/Schedule.antt).
The seeds may coincide. The theorem neither assumes random seeds nor
justifies sharing a generator, exchanging spins, or interleaving updates
inside one lattice. It concerns the checked recurrence. A parallel runtime
would still have to establish isolation and correct dispatch.

## What took proof work

1. **Ask for the whole result first.** The initial version compared two
   buffers and returned a nonzero status on a failed recount. With only
   the default tactic, the first diagnostic listed 113 goals and requested
   loop invariants. Two invariants and measures reduced that to eight. These
   are counts of printed goals for that draft, not proof coverage. A goal
   can depend on an earlier unsolved one.
2. **Specify a prefix.** Just before visiting site i, both states equal
   [run](specs/Lib.antt) at i. It starts from the original spin list and
   uses one strict comparison per site. The cache holds the previous
   *updated* spin when i > 0. At x = 0 the code ignores it. The two running
   deltas are global differences on this mixed state. At most 8 units of H
   and 2 units of M can change per visit, so |de| ≤ 8i and |dm| ≤ 2i also
   bound the machine arithmetic. Both loops decrease the remaining count.
3. **Use the right snapshot.** In [Invariants.antt](proofs/Invariants.antt),
   `now.s.old` is the current buffer and `now.args.s.old` is the initial
   one. Keep the final borrow destinations too. In the program, after writing
   the candidate and before writing the reference, the latter still contains
   the pre-step state. This is the easiest place to apply `energy_change`.
4. **Expose one fact at a time.** The solver had trouble with two different
   quotient/remainder formulas. Expressing the reference row start as
   `i - x` and giving the four coordinate equalities to `prove!` worked.
   `with_elements` relates slice reads to `get_or`. The explicit hypotheses
   establish bounds, so the default in `get_or` is never how the program
   handles an invalid index. `prove!` creates a checked goal.
5. **Induct on a sum independently of the loop.** [Lib.antt](proofs/Lib.antt)
   proves `mag_change` by induction. For energy, first prove the inverse
   neighbor identities. `edge_change` handles a single directed bond,
   `axis_change` accumulates the two affected source indices, and
   `energy_change` combines the two axes. While summing a prefix, the
   contribution from the predecessor enters only once its source is in
   that prefix. A flipped site may precede that source.
6. **Keep expressions small.** Expanding every sign and bond simultaneously
   exhausted the tactic's case splits. Keeping `pair` and `term` opaque
   except in specific proofs, then rewriting the regrouping of sums with
   associativity and commutativity, worked. The last loop step supplies
   the tuple of facts explicitly. Its order follows the loop invariant.
   After changing a `prove!`, check the generated claim numbers in both
   the manual proof and the mutation runner.
7. **Separate machine arithmetic from the recurrence.** `draw` uses
   wrapping u64 operations and rotations. Its specification uses unbounded
   natural numbers with reduction modulo 2⁶⁴, division and XOR. The solver
   handled the generator and cutoff contracts with intermediate bounds on
   the powers of q. For the mask, `masked-prove` first enumerates the nine
   possible gains, then the solver discharges the signed bit operations.
8. **Keep table construction out of the hot loop proof.** `built` quantifies
   over the first i records. After writing a record, use `at_set_same` for
   that index and `at_set_other` for the rest. `cached_field` then needs
   just one matching record and the previous updated spin.
9. **Project out what doesn't matter.** The compiler proved the RNG state
   agrees with `launched`. It needed a separate argument for the `words`
   clause. In `prefix_stream` the inductive step is just
   `ap advance (prefix_stream s r d g row w n i)`. Lift that through the
   outer loop with `skip_add`, then combine it with the initialization
   lemma. Rewrite only the final goal using `launched_stream`.

## Reproduce

From the Peapods root with the [pilot prerequisites](../README.md#reproduction),
run the local differential test and the checked build on Modal.

```sh
.venv/bin/python -B -m unittest discover -s experiments/rattle
mkdir -p tmp/rattle-pilot
modal run experiments/rattle/modal_pilot.py --mode sweep --out tmp/rattle-pilot/proved.json
```

The launcher builds the full target and runs a 4×3 corner flip followed by
five Gibbs sweeps on signed, diluted bonds with seed 42 and system index 7.
It changes one line at a time in the temporary copy. Each negative control must fail at
the designated proof obligation. A compiler crash or unrelated error fails
the run.

For interactive work, keep the same Linux container and Bazel server alive.
The quickest feedback came from focusing a trial on the changed function.
In the pinned upstream `rattle/` directory, with this
package at `pilot/sweep/`, place the [pinned dependencies](../driver.py) in
`pilot/numerics/` and `pilot/probability/`. CI and Modal do this automatically.
The [upstream guide](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/GUIDE.md#setting-up-a-crate)
also documents a narrower development command. Finish with the full build.

```sh
bazel run //pilot/sweep:periodic.dev -- --only check_sweep
bazel run //pilot/sweep:periodic.dev -- --only seeded
bazel build //pilot/sweep:periodic
bazel-bin/pilot/sweep/periodic
```

No added axioms, excluded modules or skipped proof builds are needed.
The mathematical recurrence shares the definitions of the field and
coupling signs. Independent replay against the Python oracle is useful for
detecting a shared error in the specification. See the
[compiler trust assumptions](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md).
