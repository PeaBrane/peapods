# PeaPods

[![CI](https://github.com/PeaBrane/peapods/actions/workflows/ci.yml/badge.svg)](https://github.com/PeaBrane/peapods/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/peapods)](https://pypi.org/project/peapods/)
[![crates.io](https://img.shields.io/crates/v/spin-sim)](https://crates.io/crates/spin-sim)
[![docs.rs](https://docs.rs/spin-sim/badge.svg)](https://docs.rs/spin-sim)
[![docs](https://img.shields.io/badge/docs-mkdocs-blue)](https://peabrane.github.io/peapods/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2602.19045-b31b1b.svg)](https://arxiv.org/abs/2602.19045)

<p align="center">
  <img src="https://raw.githubusercontent.com/PeaBrane/peapods/main/docs/assets/xy_quench.webp" alt="Animated 2D XY model quenched below the BKT temperature: vortex-antivortex pairs annihilate until a single ordered domain remains" width="100%">
</p>
<p align="center"><sub>A 2D XY model quenched to T = 0.1: vortex–antivortex pairs, where every color meets, annihilate until one domain remains (<a href="validation/plot/xy_quench_banner.py">script</a>).</sub></p>

PeaPods simulates Ising, XY, Potts and random-cluster models in Python with a
Rust Monte Carlo core. Study spin glasses with parallel tempering and replica
overlaps, or measure how distant sites connect through random bonds.

## Reproduces published results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/PeaBrane/peapods/main/docs/assets/spin_glass_3d_tc_dark.png">
  <img src="https://raw.githubusercontent.com/PeaBrane/peapods/main/docs/assets/spin_glass_3d_tc.png" alt="Spin-glass correlation length xi/L against temperature for 3D ±J lattices L = 4 to 12, and the crossing temperatures of L and 2L extrapolated to T_c = 1.085(42), next to the Janus value 1.1019(29)">
</picture>

- **3D ±J spin glass.** The spin-glass correlation lengths ξ/L of L = 4 to 12
  (3840 disorder samples each) cross at T = 1.204(17), 1.178(19) and 1.146(18) for
  (L, 2L) = (4, 8), (5, 10), (6, 12). With the Janus correction exponent the crossings
  extrapolate to T_c = 1.085(42), against Janus's 1.1019(29) (Baity-Jesi et al. 2013);
  ξ/L at the crossings rises from 0.56 toward their 0.652 as L grows
  ([`validation/spin_glass_3d/`](validation/spin_glass_3d/), about 5 hours on 96 CPU cores).
- **2D XY at the BKT point.** At β = 1.1199 the helicity modulus, ξ/L and χ for
  L = 16 and 32 agree with Hasenbusch (2005), Table 1, within 1.9 combined standard
  errors ([`validation/xy_finite_size.py`](validation/xy_finite_size.py)).
- **Ising ferromagnets.** Binder cumulants of square and triangular lattices (exact
  T_c) and simple-cubic, BCC and FCC lattices cross at the known T_c on every CI run
  ([`tests/binder_crossings.py`](tests/binder_crossings.py)).

Scripts and references for each result are listed in [`validation/`](validation/).

## Features

- Ising ferromagnets and spin glasses on periodic Bravais lattices (hypercubic, triangular, or any custom neighbor offsets)
- XY vectors with signed couplings, site/bond dilution, embedded SW/Wolff and optional overrelaxation
- Physical XY thermodynamics, helicity, structure factors, uniform correlation lengths, optional correlations and angle winding
- [Potts spins and real-q random clusters](docs/potts.md) on open or periodic square lattices, with crossings, winding and marked-point connectivities
- Arbitrary, bimodal (±J), or Gaussian coupling distributions
- Multiple replicas with overlap statistics for spin glass order parameters

The following algorithms are currently supported:

- Single-spin flips ([Metropolis](https://en.wikipedia.org/wiki/Metropolis%E2%80%93Hastings_algorithm) and [Gibbs sampling](https://en.wikipedia.org/wiki/Gibbs_sampling))
- [Swendsen-Wang cluster updates](https://en.wikipedia.org/wiki/Swendsen%E2%80%93Wang_algorithm)
- [Wolff cluster updates](https://en.wikipedia.org/wiki/Wolff_algorithm)
- Chayes–Machta and Sweeny updates for the random-cluster model
- [Parallel tempering](https://en.wikipedia.org/wiki/Parallel_tempering)
- [Houdayer isoenergetic cluster move](https://arxiv.org/abs/cond-mat/0101116) (replica cluster move for spin glasses)
- [Jörg move](https://arxiv.org/abs/cond-mat/0410328) (stochastic overlap cluster move)
- [CMR move](https://doi.org/10.1103/PhysRevE.62.8114) (Chayes-Machta-Redner blue-bond overlap cluster move)
- [Replica Monte Carlo](https://arxiv.org/abs/cond-mat/0407273) (Swendsen-Wang τ-cluster move between adjacent temperatures)
- Passive full-graph FK and overlap-cluster observations with per-disorder statistics
- Full-ladder parallel tempering diagnostics and reproducible optional seeds

## Quickstart

Run simulations directly from the terminal:

<!--pytest-codeblocks:skip-->
```bash
# 2D ferromagnet with cluster updates and parallel tempering
peapods simulate --shape 32 32 --temp-min 1.5 --temp-max 3.0 \
    --n-sweeps 5000 --cluster-interval 1 --pt-interval 1 --n-replicas 2

# 3D spin glass with Houdayer ICM
peapods simulate --shape 8 8 8 --couplings bimodal \
    --temp-min 0.8 --temp-max 1.4 --n-temps 24 --n-sweeps 10000 \
    --pt-interval 1 --overlap-cluster-update-interval 1 --n-replicas 4

# Save full results to .npz
peapods simulate --shape 16 16 --temp-min 1.5 --temp-max 3.0 \
    --n-sweeps 5000 --pt-interval 1 --n-replicas 2 -o results.npz
```

For full control over geometry and parameters, use the Python API directly:

```python
import numpy as np
from peapods import Ising

# Triangular lattice ferromagnet (T_c = 4/ln(3) ≈ 3.641)
tri = Ising((32, 32), temperatures=np.linspace(3.0, 4.2, 32),
            n_replicas=2, neighbor_offsets=[[1, 0], [0, 1], [1, -1]])
tri.sample(n_sweeps=5000, sweep_mode="metropolis",
           cluster_update_interval=1, pt_interval=1)
print(tri.binder_cumulant)
```

Pass an explicit seed for deterministic couplings and dynamics. Full SW-style
graphs can be measured without acting on spins:

<!--pytest-codeblocks:skip-->
```python
model = Ising((32, 32), couplings="bimodal", temperatures=np.linspace(1, 3, 16),
              n_replicas=2, seed=42)
result = model.sample(n_sweeps=5000, cluster_update_interval=10,
                      cluster_mode="sw", cluster_action="observe",
                      pt_interval=1, pt_schedule="full_ladder")
fk = result["per_disorder"]["cluster_observations"]["fk"]
```

Autocorrelation diagnostics use the exact bounded-memory ring backend by
default. Set `autocorrelation_backend="fft"` together with
`autocorrelation_max_lag` for faster evaluation when retaining the full
measurement history and its higher memory use are acceptable.

More complete examples:

- [`validation/spin_glass_3d/`](validation/spin_glass_3d/): spin-glass correlation length and T_c crossings, end to end
- [`validation/plot/overlap_csd.py`](validation/plot/overlap_csd.py): CMR blue-cluster size distribution of the 2D ±J spin glass
- [`skills/simulate/sweep_config.toml`](skills/simulate/sweep_config.toml): a `peapods sweep --config` template
- The [agent skills](#agent-skills) index every model, lattice, move and output

## Potts and random-cluster models

How often do four sites belong to the same Fortuin–Kasteleyn (FK) cluster?
Here `"1234"` groups all four marks together and `"13|24"` groups them into
two separate pairs.

```python
from peapods import Potts

model = Potts((16, 16), q=3, critical=True, seed=42)
points = [(4, 4), (4, 12), (12, 4), (12, 12)]
freq = model.connectivities(points, 1024, warmup_sweeps=256)
print(freq["1234"], freq["13|24"])
```

Use `RandomCluster` for any real `q > 0`, including bond percolation at
`q=1`. The [Potts and FK guide](docs/potts.md) covers the CLI, checkpoints,
exact checks on small grids and finite-size scaling with block errors.

## XY models

The Rust and Python APIs support periodic hypercubic XY systems with finite signed
couplings. See the [XY guide](docs/xy.md) for conventions, dilution, block errors,
examples, and bounded comparison with published finite-size measurements.
CLI and sweep-framework XY integration are deferred.

```python
from peapods import XY

xy = XY((8, 8), temperatures=[0.6, 1.0, 2.0], seed=42)
result = xy.sample(1024, collect_blocks=True)
print(result["helicity_modulus"])
```

## Installation

We recommend [uv](https://docs.astral.sh/uv/) for package management. Bare `pip` works too (if you don't mind using a worse management tool).

<!--pytest-codeblocks:skip-->
```bash
uv venv
source .venv/bin/activate
uv pip install peapods
```

Pre-built wheels are available for Linux (x86_64, aarch64), macOS (Intel, Apple Silicon), and Windows (x86_64).

## Agent skills

[`skills/`](skills/) holds [Agent Skills](https://agentskills.io) that index peapods for
coding agents: [`simulate`](skills/simulate/SKILL.md) (models, lattices, moves, outputs),
[`analyze`](skills/analyze/SKILL.md) (equilibration, errors, critical points),
[`benchmark`](skills/benchmark/SKILL.md), [`develop`](skills/develop/SKILL.md), and
[`restore-private-files`](skills/restore-private-files/SKILL.md) (optional private files).
In Claude Code, install them as a plugin:

<!--pytest-codeblocks:skip-->
```text
/plugin marketplace add PeaBrane/peapods
/plugin install peapods@peapods
```

Other agents can load the `SKILL.md` files directly.

## Private project files

PeaBrane and collaborators with access to `PeaBrane/peapods-research` can restore
the private notes, ledger, manuscripts, references, and figures into this checkout.
The [restore-private-files skill](skills/restore-private-files/SKILL.md) owns the
instructions and transfer helper. With Git, an authenticated GitHub CLI (`gh`),
and the local Python environment available, run from the checkout root:

<!--pytest-codeblocks:skip-->
```bash
.venv/bin/python skills/restore-private-files/scripts/private_files.py restore
```

The helper preserves existing local work and removes its temporary clone. Read
the skill for conflict handling, optional previews, and snapshot exports. After
restoring, `notes/AGENTS.md` describes the notes and ledger workflow.

## Building from source

Requires a Rust toolchain and [maturin](https://www.maturin.rs/):

<!--pytest-codeblocks:skip-->
```bash
uv pip install maturin numpy
maturin develop --release
python -c 'import peapods'
```

If an Apple Silicon build reports `mis-aligned LINKEDIT string pool` on
import, try `maturin develop --release -- -C link-arg=-Wl,-fixup_chains`
and repeat the import check.
