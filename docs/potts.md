# Potts and random-cluster models

Use `Potts` for integer spins and their Fortuin–Kasteleyn (FK) clusters.
Use `RandomCluster` to sample bonds directly, even for noninteger q. Both
measure the same connectivity events. For example, estimate a top-to-bottom
crossing and the chance that four marked sites share one cluster.

```python
from peapods import RandomCluster
from peapods.potts import partition_probabilities

model = RandomCluster((16, 16), q=2.5, critical=True, boundary="open", seed=42)
points = [(4, 4), (4, 12), (12, 4), (12, 12)]
data = model.sample(2048, warmup_sweeps=512, measure_interval=2,
                    points=points, annulus=((8, 8), 1, 6))
freq = partition_probabilities(data["partition"])
print(data["span"][:, 0].mean(), freq["1234"])
```

## Choose a model and coupling

The square lattice has shape `(rows, columns)`, both at least 2, with up
to 2²³ sites. Coordinates start at zero. Both axes use `boundary="periodic"`
(default) or `"open"`. A periodic axis of length two gives parallel edges.

| Model | q | Default algorithm | Alternative |
|---|---|---|---|
| `Potts` | Integer 2 to 65,536 | `"sw"` (Swendsen–Wang) | `"wolff"` |
| `RandomCluster` | Real q ≥ 1 | `"cm"` (Chayes–Machta) | `"sweeny"` |
| `RandomCluster` | Real 0 < q < 1 | `"sweeny"` | — |

Set `algorithm` to choose an update. Sweeny's connectivity searches can take
quadratic time per sweep, so start with small grids. At q = 1 each sweep
redraws independent Bernoulli bonds.

Pass exactly one of the following keywords.

- `p` in [0, 1] sets the FK bond parameter. A graph with m open edges,
  E total edges and k components has weight `p**m * (1-p)**(E-m) * q**k`.
- `beta` sets the finite, nonnegative Potts inverse temperature. Each
  equal-color edge contributes −1 to the energy. Then `p = 1 - exp(-beta)`.
  For q = 2, use twice the inverse temperature of a unit-coupling Ising
  ferromagnet with spins ±1.
- `critical=True` sets the square-lattice value `p = sqrt(q)/(1 + sqrt(q))`
  for q ≥ 1.

The native sampler uses 62-bit uniform draws. It rejects interior transition
probabilities rounded to zero or one. Pass `p=0` or `p=1` for an exact endpoint.

## Read the measurements

`sample(n_sweeps, warmup_sweeps=0, measure_interval=1)` advances through
warmup **plus** `n_sweeps` updates. Choose `1 <= measure_interval <= n_sweeps`.
Each call records every complete interval after warmup and advances through
any remainder. The example records 1,024 samples at steps 514, 516, …, 2,560.
Check `model.steps` for the cumulative count or call `model.advance(n_sweeps)`
to move without measuring.

**One Wolff step recolors one cluster.** The other algorithms count full sweeps.
Wolff measurements draw a complete FK graph given the current spins, using a
separate random stream. Measuring more often leaves the updates unchanged.
For q = 2 at p = 0 or 1 the Wolff chain has period two, so prefer `"sw"` there.

Every array has a leading time axis. Write N for the number of sites and f
for the fraction of sites in an FK cluster.

| Key | One measurement |
|---|---|
| `n_open`, `bond_density` | Open edge count and count divided by E, excluding padding |
| `n_clusters`, `largest_fraction` | Component count including isolated sites, and maximum f |
| `s2`, `s4` | Sums of f² and f⁴ over all clusters |
| `span` | Two booleans in row, column order. Open grids measure top-to-bottom and left-to-right crossings. Periodic grids measure nonzero winding on each axis. |
| `partition` | With `points`, one `uint8` cluster label per mark |
| `arm` | With `annulus`, a boolean for an occupied path joining the two square boundaries |
| `energy` | Potts only. Minus the number of equal-color edges divided by N |
| `magnetization` | Potts only. `(q * largest_color_fraction - 1) / (q - 1)` |

Supply 1 to 9 marked points in order. Each row of `partition` numbers
clusters from zero as they first appear. Labels `[0, 1, 0, 1]` correspond
to `"13|24"`, two distinct clusters containing marks 1 and 3, and 2 and 4.
Different clusters can have the same Potts color. Use
`model.connectivities(points, 1024)` to sample another 1,024 steps and return
all pattern frequencies, including zeros. To reuse existing samples, call
`partition_probabilities` as above.

`annulus=((row, column), inner, outer)` uses integer radii in the maximum
coordinate distance, with `0 <= inner < outer`. The outer square must fit
inside the cell even with periodic boundaries.

For the current configuration, `model.bonds` returns a boolean copy of shape
`(rows, columns, 2)`. The last axis selects the positive row or column edge.
Unused open-boundary slots are false. `Potts.colors` returns a copy of shape
`(rows, columns)` with values from 0 to q − 1.

## Save and resume

Use an unsigned 64-bit `seed` for replay. Record `model.seed` if you let the
sampler choose it. A checkpoint saves the parameters, configuration, seed
and step count atomically. Keep measurement arrays separately.

```python
from peapods import Potts

spins = Potts((16, 16), q=3, critical=True, seed=7)
first = spins.sample(1024, warmup_sweeps=256)
spins.save("spins.chk")
restored = Potts.load("spins.chk")
second = restored.sample(1024)
```

Load a bond chain with `RandomCluster.load`. Each call restarts the measurement
interval. Split production at multiples of that interval to preserve the
measurement times, and omit warmup when continuing an equilibrated chain.

The CLI saves sample arrays and run metadata in an NPZ file. Repeat
`--point` for each mark. When resuming, select the same model and let the
checkpoint supply the lattice and coupling.

```sh
peapods potts --model fk --shape 16 16 --q 2.5 --critical --boundary open \
    --seed 42 --warmup-sweeps 512 --n-sweeps 2048 --measure-interval 2 \
    --point 4 4 --point 12 12 --checkpoint fk.chk -o first.npz
peapods potts --model fk --resume fk.chk --n-sweeps 2048 --measure-interval 2 \
    --point 4 4 --point 12 12 -o second.npz
```

From the repository root, try `peapods potts --config examples/potts.toml`
for a spin run. CLI flags override the TOML settings.

## Check a small grid

Both exact solvers default to **open** boundaries. Match the boundary
explicitly when comparing with a simulation. `exact.fk` enumerates up to
20 edges and omits zero-weight patterns from `partitions`. It returns
`span` only for open grids. `exact.potts_strip` uses a transfer matrix
across the shorter side, with at most 1,024 row states and a work limit.

```python
from math import exp, isclose
from peapods import exact

beta = 0.8
spin = exact.potts_strip((2, 3), 3, beta, boundary="open")
fk = exact.fk((2, 3), 3, 1 - exp(-beta), boundary="open")
assert isclose(spin["log_z"], fk["log_z"] + 7 * beta)  # seven edges
print(spin["energy"], fk["bond_density"])
```

The partition functions differ by the factor `exp(beta * E)`. A second
check links the mean open edge count to the mean energy per site through
`mean_n_open = -p * N * mean_energy`.

## Estimate finite-size slopes and errors

Check equilibration across seeds and longer warmups. Successive measurements
can remain correlated even with spacing. Use blocks longer than the correlation
time and increase their length until the standard errors stabilize. The short
runs here illustrate the API.

```python
import numpy as np
from peapods import RandomCluster, scaling

sizes = [8, 12, 16, 24]
series = []
for size in sizes:
    chain = RandomCluster((size, size), q=1, critical=True, seed=size)
    series.append(chain.sample(2048)["largest_fraction"])
blocks = scaling.block_means(np.column_stack(series), block_size=64)
fit = scaling.fit_power_law(sizes, blocks)
print(fit.exponent.value, fit.exponent.stderr)
print(scaling.effective_exponents(sizes, blocks).value)
```

Each column represents one size. Choose a block size dividing the sample
count. The jackknife drops one entire row at a time, preserving correlations
between columns. Passing just one mean per size gives `stderr=None`.
For `Y ≈ A L**x`, a decay gives a negative x. Full and leave-one-block-out
means must be positive. Check sensitivity to dropping the smallest sizes.

`scaling.crossing(grid, first, second, bracket=(low, high))` interpolates
two curves on the same increasing coupling grid. Each curve can be a vector
of means or a block matrix with one column per coupling. Every jackknife
replicate must retain a unique crossing. Vary the grid to check interpolation
bias, which the sampling error excludes.

## Reuse a sample at nearby parameters

For a fixed graph the sufficient statistics for changing q and p are the
cluster count k and the open edge count m. Keep their **per-draw** values.

```python
from peapods import Potts, scaling

model = Potts((16, 16), 2, critical=True, seed=42)
data = model.sample(4096, warmup_sweeps=1024)
q = 2.2
w = scaling.fk_weights(data["n_open"], data["n_clusters"], q=model.q, p=model.p,
                       target_q=q, target_p=q**0.5 / (1 + q**0.5))
print((w.weights * data["bond_density"]).sum(), w.fraction)
```

The fraction is the Kish effective sample size divided by the number of draws.
Small values mean a few graphs carry most of the weight. Even a large value
can miss rare graphs or long autocorrelations. Always compare with direct draws.
On the critical curve, the log weight changes by `log(q_new/q) * (k + m/2)`
up to a constant. The example in `validation/fk_reweight.py` uses a short
pilot to pick a step in log q, then tests it on independent chains.
