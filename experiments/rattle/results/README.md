# Reproducing the Rattle case study

From the repository root, with Python 3.10+ and rustc available, run

```sh
python3 experiments/rattle/cmr/equilibrium.py | diff -u experiments/rattle/results/equilibrium.csv -
python3 -B -m unittest experiments.rattle.test_cmr
```

Use the project's Python interpreter in a local development environment.
Both checks use only the Python standard library. The CSV gives exact rational
errors for a four-edge frustrated cycle. The unit of energy is the total
interaction energy per replica, averaged over the two replicas. The signed
error is stationary minus Boltzmann. Total variation uses the joint law.

Each move selects a uniform active seed and a uniform flip choice in 1…3.
The four edge draws are independent and uniform on 0…D−1. With q = exp(−2β),
the first two rows use a matched and a deliberately mismatched red cutoff.
The remaining rows use q = 2/3 and round D(1−q²) and D(1−q) independently
to the nearest integers. No floating-point conversion or seeded generator is
involved. The solver checks all 256 stationary equations after solving a
smaller system. For both D = 4 controls at q = 1/2 the Rust test separately
uses all draw tapes to check candidate masses against the lazy move.
This experiment cannot estimate bias in a production run.

## Recorded runs

[pilot.json](pilot.json) collects fields from the original Linux pilot reports
for the [benchmark](../README.md#rattle-follow-up), proof controls and cold
builds. The original timing worker predates the three Rust fixes. These
durations are historical measurements, with no reproducibility tolerance
implied on different hardware. The kernel is identified by SHA-256.
For fresh runs use the [pilot commands](../README.md#reproduction).

- `checks` gives the tested executables' hashes and the failed obligations
  in deliberately modified builds. The small contracts example has one
  negative control. The other targets list the individual mutations.
- `stripped_rust_rattle` lists static artifacts in that order.
  `cold_seconds` lists three fresh containers, with the direct and Bazel
  Rattle builds both using proofs off.
- Each timing row records the 24 execution orders (r = rustc, s = Rattle,
  t = production, o = original Rattle). Regardless of order the four data
  columns are always r, s, t, o. Subtract short from long within each
  pair, divide the s difference by each baseline difference within the
  same round, and sort the 24 ratios. The gate uses the twentieth smallest.
  See [compare.py](../compare.py) for the full procedure.
