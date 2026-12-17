# Critical random-cluster runs

Two studies share these periodic square-lattice trajectories. One tests how to choose a change in log q for histogram reweighting. The other compares temporal fluctuations of two observables measured on each graph. The rows are run summaries. Regenerate the paths with the included seeds and sampler.

## Reproduce

From the repository root at this revision, check the files and regenerate the tables. Only the Python standard library is needed to summarize the recorded output.

```sh
shasum -a 256 -c validation/fk_critical/SHA256SUMS
python3 validation/fk_critical/summary.py
```

For a fresh run, use a release build of this checkout. On a clean checkout with uv and Rust installed, run

```sh
uv venv --python 3.13
uv pip install --python .venv/bin/python maturin==1.12.4 numpy==2.2.6
VIRTUAL_ENV=.venv .venv/bin/maturin develop --release --locked
.venv/bin/python -B -W error validation/fk_critical/study.py > replay.csv
.venv/bin/python -B validation/fk_critical/summary.py replay.csv
cmp validation/fk_critical/runs.csv replay.csv
```

The reference run used macOS on Apple silicon, Python 3.13 and Rust 1.90.0. The original and replay files were byte identical on that setup. Last-place floating-point differences can occur across platforms. A byte mismatch calls for comparison of the affected columns and the printed results.

## Design and columns

Every source run discards 4,096 sweeps and keeps the next 16,384 graphs, sampled every sweep. The schedule uses the square self-dual bond probability sqrt(q)/(1 + sqrt(q)). All sizes, source weights, algorithms, replica indices and seeds are explicit in [runs.csv](runs.csv). Each combination of algorithm, q and L has eight replicas. The study uses four worker processes. Jobs, seeds and output order are independent of scheduling.

- `cm` uses single-active-color Chayes–Machta from empty bonds. At q = 1 it redraws all bonds. `sw` uses Swendsen–Wang starting with independent uniform colors. See the [sampler](../../spin-sim/src/potts.rs).
- `M` is the mean number of open bonds and `X` is the mean of K + M/2, where K counts components including isolated sites. `density` is the open fraction and `wrap` is the frequency of nonzero winding along the row axis. A `_drift` column gives the second-half mean minus the first-half mean.
- `_var` uses sample variance. For B = 64, 256 or 1024, `_B` gives B times the sample variance of consecutive disjoint block averages divided by the sample variance of individual measurements. The primary window is 256. Both variances use one degree of freedom for the mean.
- Only CM rows have the remaining fields. A separate 4,096-sweep pilot after 4,096 warmup sweeps uses seed + 1 and gives `pilot_sd`, the sample standard deviation of X. The three step magnitudes in log q are 0.2, 3.8/L and sqrt(log 2)/pilot_sd. The sign is positive at q = 1, 2 and negative otherwise. The shortcut was chosen after earlier exploration near q = 2. These seeds are separate.
- `fixed_fraction`, `proxy_fraction` and `pilot_fraction` measure the normalized Kish fraction for each step. Only the pilot step determines `target`. The weighted means at this target use normalized exponential weights. Each direct comparison uses seed + 2 at that same target with the production schedule. The standard error uses eight paired differences across runs.

## Recreate the reported numbers

| Study | Result | Output of [summary.py](summary.py) using [study.py](study.py) and [runs.csv](runs.csv) |
| --- | --- | --- |
| Choosing a step in continuous q | Table 1, Figure 1 | First section, columns for the three fractions, median absolute misses and paired differences with standard errors. Figure 1 selects L = 64. |
| Choosing a step in continuous q | Abstract, calibration and drift | Pooled misses, paired wins, cell counts, target range and absolute half differences following the table. |
| Bond and cluster fluctuations | Table 1, Figure 1 | Second section, block factors, within-run ratios, primary win counts and standardized half differences. Figure 1 selects q = 4. |
| Bond and cluster fluctuations | Abstract and checks | Final four lines give counts and ratio extrema for q > 1 and the q = 1 control. |

These comparisons describe finite trajectories. A high weight fraction can coexist with correlated observations. Block factors at the observed windows do not establish an asymptotic autocorrelation time or an equilibration guarantee.
