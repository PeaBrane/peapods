"""Square-lattice Potts spins and Fortuin–Kasteleyn bond configurations."""

import math
import os
import secrets
from contextlib import contextmanager
from itertools import islice
from numbers import Integral, Real
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from peapods._core import PottsSimulation
from peapods._square import _lattice, _marks

_MAX_SITES = 2**23
# Checkpoint v1 has a 50-byte header, 2 bits per site, at most 2 bytes
# per site for colors, and an 8-byte checksum.
_MAX_CHECKPOINT = 50 + _MAX_SITES // 4 + 2 * _MAX_SITES + 8


@contextmanager
def _atomic_output(path):
    path = Path(path)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            yield tmp
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _integer(value, name, minimum=0):
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not minimum <= int(value) < 2**64
    ):
        raise ValueError(f"{name} must be an integer in [{minimum}, 2**64)")
    return int(value)


def _probability(q, p, beta, critical):
    if (
        not isinstance(critical, bool)
        or sum((p is not None, beta is not None, critical)) != 1
    ):
        raise ValueError("select exactly one of p, beta (Potts only), or critical=True")
    if critical:
        if q < 1:
            raise ValueError("critical=True requires q >= 1")
        p = math.sqrt(q) / (1 + math.sqrt(q))
        if p == 1:
            raise ValueError("critical probability rounds to one")
    elif beta is not None:
        if (
            isinstance(beta, bool)
            or not isinstance(beta, Real)
            or not math.isfinite(beta)
            or beta < 0
        ):
            raise ValueError("beta must be finite and nonnegative")
        p = -math.expm1(-beta)
        if p == 1 or (p == 0 and beta > 0):
            raise ValueError(
                "beta gives an endpoint after rounding, use p=0 or p=1 for an exact limit"
            )
    if isinstance(p, bool) or not isinstance(p, Real) or not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    probability = float(p)
    if 0 < p < 1 and probability in (0, 1):
        raise ValueError("p rounds to an endpoint")
    return probability


def _patterns(size, labels=(0,)):
    if len(labels) == size:
        yield labels
        return
    for label in range(max(labels) + 2):
        yield from _patterns(size, (*labels, label))


def _key(labels):
    groups = [""] * (max(labels) + 1)
    for i, label in enumerate(labels, 1):
        groups[label] += str(i)
    return "|".join(groups)


def partition_probabilities(labels):
    """Turn sample partition rows into a full law, including unobserved patterns.

    Sites are numbered in input order. '13|24' means marks 1 and 3 form one
    group and 2 and 4 another. A block can contain other, unmarked sites.
    """
    rows = np.asarray(labels)
    if (
        rows.ndim != 2
        or not len(rows)
        or not 1 <= rows.shape[1] <= 9
        or rows.dtype.kind not in "iu"
        or np.any(rows < 0)
        or np.any(rows > 8)
    ):
        raise ValueError("expected a nonempty matrix of labels for 1 to 9 marks")
    # A decimal digit per mark permits a fast one-dimensional histogram.
    powers = 10 ** np.arange(rows.shape[1] - 1, -1, -1)
    codes, counts = np.unique(rows.astype(np.int64) @ powers, return_counts=True)
    frequencies = dict(zip(codes, counts / len(rows)))
    law = {}
    for labels in _patterns(rows.shape[1]):
        code = sum(label * power for label, power in zip(labels, powers))
        law[_key(labels)] = float(frequencies.pop(code, 0))
    if frequencies:
        raise ValueError("partition labels must start at zero in first-seen order")
    return law


class _Chain:
    def __init__(self, shape, q, p, beta, critical, boundary, algorithm, seed):
        height, width, periodic = _lattice(shape, boundary)
        if height * width > _MAX_SITES:
            raise ValueError("shape exceeds 2**23 sites")
        if (
            isinstance(q, bool)
            or not isinstance(q, Real)
            or not math.isfinite(q)
            or q <= 0
        ):
            raise ValueError("q must be finite and positive")
        q = float(q)
        if algorithm is None:
            algorithm = "cm" if q >= 1 else "sweeny"
        if algorithm not in self._algorithms:
            raise ValueError(f"algorithm must be one of {self._algorithms}")
        seed = secrets.randbits(64) if seed is None else _integer(seed, "seed")
        self._native = PottsSimulation(
            (height, width),
            periodic,
            q,
            _probability(q, p, beta, critical),
            algorithm,
            seed,
        )

    @property
    def shape(self):
        return tuple(self._native.shape)

    @property
    def boundary(self):
        return "periodic" if self._native.periodic else "open"

    @property
    def q(self):
        return self._native.q

    @property
    def p(self):
        return self._native.p

    @property
    def seed(self):
        return self._native.seed

    @property
    def steps(self):
        return self._native.steps

    @property
    def algorithm(self):
        return self._native.algorithm

    @property
    def bonds(self):
        """Copy of forward row and column bonds, with closed open-edge padding."""
        return self._native.bonds().reshape(*self.shape, 2)

    def advance(self, n_sweeps):
        """Advance without measurements. A Wolff step updates one cluster."""
        self._native.advance(_integer(n_sweeps, "n_sweeps"))

    def sample(
        self,
        n_sweeps,
        *,
        warmup_sweeps=0,
        measure_interval=1,
        points=None,
        annulus=None,
    ):
        """Measure every interval after warmup, advancing any leftover steps.

        A Wolff step updates one cluster. Return arrays indexed by observation,
        including bond counts, cluster statistics, and spans in axis order
        (crossings for open grids, winding for periodic grids). Potts adds
        energy per site and normalized largest-color magnetization.

        Mark up to nine (row, column) pairs for first-seen partition labels.
        Pass ((row, column), inner, outer) for an open arm between square
        rings. Both rings must fit inside the fundamental rectangle.
        """
        steps = _integer(n_sweeps, "n_sweeps", 1)
        warmup = _integer(warmup_sweeps, "warmup_sweeps")
        interval = _integer(measure_interval, "measure_interval", 1)
        marks = _marks(points, *self.shape)
        if annulus is not None:
            (r, c), inner, outer = annulus
            r, c, inner, outer = (
                _integer(x, "annulus coordinate or radius")
                for x in (r, c, inner, outer)
            )
            annulus = ((r, c), inner, outer)
        result = self._native.sample(steps, warmup, interval, marks, annulus)
        result["span"] = result["span"].reshape(-1, 2)
        result["bond_density"] = result["n_open"] / self._native.n_edges
        if marks:
            result["partition"] = result["partition"].reshape(-1, len(marks))
        return result

    def connectivities(self, points, n_sweeps, *, warmup_sweeps=0, measure_interval=1):
        """Estimate all partitions of 1–9 marked sites, e.g. '1234' or '12|34'."""
        points = list(islice(points, 10)) if points is not None else []
        if not points:
            raise ValueError("connectivities requires at least one point")
        data = self.sample(
            n_sweeps,
            warmup_sweeps=warmup_sweeps,
            measure_interval=measure_interval,
            points=points,
        )
        return partition_probabilities(data["partition"])

    def save(self, path):
        """Atomically replace a local checkpoint of the chain at its current step."""
        with _atomic_output(path) as tmp:
            tmp.write(self._native.checkpoint())

    @classmethod
    def load(cls, path):
        """Restore model configuration and state. Sample arrays are separate."""
        with Path(path).open("rb") as source:
            if os.fstat(source.fileno()).st_size > _MAX_CHECKPOINT:
                raise ValueError("file is too large for a Potts checkpoint")
            data = source.read(_MAX_CHECKPOINT + 1)
        native = PottsSimulation.from_checkpoint(data)
        if native.algorithm not in cls._algorithms:
            raise ValueError(f"checkpoint does not contain a {cls.__name__} chain")
        model = cls.__new__(cls)
        model._native = native
        return model


class Potts(_Chain):
    """Ferromagnetic q-state spins with H = -sum_edges [colors match].

    Use beta, p = 1-exp(-beta), or critical=True. For q=2 the equivalent
    unit-coupling Ising inverse temperature is half the Potts beta.
    """

    _algorithms = ("sw", "wolff")

    def __init__(
        self,
        shape,
        q,
        *,
        beta=None,
        p=None,
        critical=False,
        boundary="periodic",
        algorithm="sw",
        seed=None,
    ):
        super().__init__(shape, q, p, beta, critical, boundary, algorithm, seed)

    @property
    def colors(self):
        """Copy of the current zero-based spin colors."""
        return self._native.colors().reshape(self.shape)


class RandomCluster(_Chain):
    """Random-cluster bonds for real q > 0 with density proportional to q**k
    relative to independent Bernoulli(p) bonds, counting isolated sites.

    Chayes–Machta (cm) is the default for q >= 1. Sweeny heat bath (sweeny)
    works below one as well, with potentially quadratic work per sweep.
    """

    _algorithms = ("cm", "sweeny")

    def __init__(
        self,
        shape,
        q,
        *,
        p=None,
        critical=False,
        boundary="periodic",
        algorithm=None,
        seed=None,
    ):
        super().__init__(shape, q, p, None, critical, boundary, algorithm, seed)
