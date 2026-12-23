# Proving one periodic Ising sweep

Start at [check_sweep](src/main.rt). It accepts dimensions, equal initial
spin buffers, signed bonds, draws and a threshold row. The result is the
change in **physical H** followed by the change in M. Both buffers are
updated. This is a checked experiment. The timed multi-system binary uses
other code.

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

## Reproduce

From the Peapods root with the [pilot prerequisites](../README.md#reproduction),
run the local differential test and the checked build on Modal.

```sh
.venv/bin/python -B -m unittest discover -s experiments/rattle -p test_sweep.py
mkdir -p tmp/rattle-pilot
modal run experiments/rattle/modal_pilot.py --mode sweep --out tmp/rattle-pilot/proved.json
```

The launcher builds the full target and runs a 4×3 corner flip. It changes
one line at a time in the temporary copy. Each negative control must fail at
the designated proof obligation. A compiler crash or unrelated error fails
the run.

For interactive work, keep the same Linux container and Bazel server alive.
We used repeated normal builds, first on just the arithmetic lemmas, then
on the whole program. In the pinned upstream `rattle/` directory, with this
package at `pilot/sweep/`, the [upstream guide](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/GUIDE.md#setting-up-a-crate)
also documents a narrower development command. Finish with the full build.

```sh
bazel run //pilot/sweep:periodic.dev -- --only check_sweep
bazel build //pilot/sweep:periodic
bazel-bin/pilot/sweep/periodic
```

No added axioms, excluded modules or skipped proof builds are needed.
The mathematical recurrence shares the definitions of the field and
coupling signs. Independent replay against the Python oracle is useful for
detecting a shared error in the specification. See the
[compiler trust assumptions](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md).
