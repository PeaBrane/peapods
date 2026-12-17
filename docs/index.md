# PeaPods

![A 2D XY model quenched below the BKT temperature: vortex-antivortex pairs annihilate until one domain remains](assets/xy_quench.webp)

PeaPods simulates Ising, XY, Potts and random-cluster models in Python with a
Rust Monte Carlo core.

## Reproduces published results

![Spin-glass correlation length xi/L against temperature for 3D ±J lattices L = 4 to 12, and the crossing temperatures of L and 2L extrapolated to T_c](assets/spin_glass_3d_tc_dark.png)

The ξ/L crossings of the 3D ±J spin glass (L = 4 to 12) extrapolate to
T_c = 1.085(42), against the Janus collaboration's 1.1019(29). The 2D XY model at
β = 1.1199 matches Hasenbusch (2005) within 1.9 standard errors ([XY guide](xy.md)).
Scripts are in the repository's `validation/` directory.

## Features

- Ising ferromagnets and spin glasses on periodic Bravais lattices (hypercubic, triangular, or any custom neighbor offsets)
- Arbitrary, bimodal (±J), or Gaussian coupling distributions
- Multiple replicas with overlap statistics for spin glass order parameters
- XY vectors with signed couplings, site/bond dilution, embedded SW/Wolff and optional overrelaxation ([XY guide](xy.md))
- [Potts and real-q random clusters](potts.md) on open or periodic square lattices, with marked-point connectivities, crossings, winding and finite-size scaling
- Metropolis, Gibbs, Swendsen-Wang, Wolff, parallel tempering, Houdayer ICM, Jörg, CMR, and replica Monte Carlo algorithms ([overlap moves guide](overlap_moves.md))

## Quickstart

```python
import numpy as np
from peapods import Ising

# 2D ferromagnet with cluster updates and parallel tempering
model = Ising((32, 32), temperatures=np.linspace(1.5, 3.0, 32), n_replicas=2)
model.sample(n_sweeps=5000, sweep_mode="metropolis",
             cluster_update_interval=1, pt_interval=1)
print(model.binder_cumulant)
```

## Installation

```bash
uv pip install peapods
```

Pre-built wheels are available for Linux (x86_64, aarch64), macOS (Intel, Apple Silicon), and Windows (x86_64).
