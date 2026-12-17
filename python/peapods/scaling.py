"""Finite-size scaling from observable means or aligned Monte Carlo blocks.

Pass one mean per size (or coupling) for a point estimate. For standard errors,
pass an array of shape (n_blocks, n_points) with independent, equally weighted
rows. Columns can be correlated. Each delete-one-block jackknife replicate drops
one entire row, including both curves for a crossing.

For example, given one equilibrated time series per lattice size::

    blocks = block_means(np.column_stack(series_by_size), block_size=128)
    slopes = effective_exponents(sizes, blocks)
    fit = fit_power_law(sizes, blocks, correction_exponent=1.0)
    print(fit.exponent.value, fit.exponent.stderr)

Choose blocks longer than the autocorrelation time and check that errors
stabilize as block size increases. Errors describe sampling fluctuations only.
Vary the fit range or coupling grid to assess finite-size or interpolation bias.
"""

import math
from itertools import chain
from typing import NamedTuple

import numpy as np


class Estimate(NamedTuple):
    """Full-sample estimate and jackknife standard error, if blocks were given."""

    value: float | np.ndarray
    stderr: float | np.ndarray | None


class PowerLawFit(NamedTuple):
    """Power-law parameters and root mean square residual in log space."""

    exponent: Estimate
    amplitude: Estimate
    correction: Estimate | None
    rms_log_residual: float


class FKWeights(NamedTuple):
    """Normalized weights and Kish effective fraction, ignoring serial correlations."""

    weights: np.ndarray
    fraction: float


def _array(data, name):
    a = np.asarray(data)
    if a.dtype.kind not in "buif" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return a


def fk_weights(n_open, n_clusters, *, q, p, target_q, target_p):
    """Reweight FK graphs on the same lattice to nearby (target_q, target_p).

    Use the per-draw counts from sample(), including isolated sites. The
    fraction 1 / (N sum(w**2)) diagnoses weight concentration only. It cannot
    detect missing tails or correct for autocorrelation. Check independent
    simulations at the target before trusting extrapolations.
    """
    counts = []
    for name, data, lower in (("n_open", n_open, 0), ("n_clusters", n_clusters, 1)):
        a = _array(data, name)
        if a.ndim != 1 or not len(a) or a.dtype.kind not in "iu" or np.any(a < lower):
            raise ValueError(f"{name} must be a vector of integer counts >= {lower}")
        counts.append(a.astype(float))
    m, k = counts
    if len(m) != len(k):
        raise ValueError("count arrays must have the same length")
    params = _array([q, p, target_q, target_p], "FK parameters")
    if params.shape != (4,) or not (
        0 < p < 1 and 0 < target_p < 1 and q > 0 and target_q > 0
    ):
        raise ValueError(
            "require q, target_q > 0 and p, target_p strictly between 0 and 1"
        )
    # All other factors in the mass ratio are constant on a fixed graph.
    log_odds = math.log(target_p) - math.log1p(-target_p) - math.log(p) + math.log1p(-p)
    log_w = (math.log(target_q) - math.log(q)) * k + log_odds * m
    weights = np.exp(log_w - log_w.max())
    weights /= weights.sum()
    return FKWeights(weights, float(1 / (len(m) * np.sum(weights**2))))


def block_means(samples, block_size):
    """Average successive, non-overlapping blocks along the first (time) axis.

    Preserves all trailing axes. Boolean event indicators become frequencies.
    Trim any incomplete block explicitly so no samples are silently discarded.
    """
    if (
        not isinstance(block_size, (int, np.integer))
        or isinstance(block_size, bool)
        or block_size <= 0
    ):
        raise ValueError("block_size must be a positive integer")
    data = _array(samples, "samples")
    if data.ndim == 0 or not data.size or len(data) % int(block_size):
        raise ValueError("sample count must be a positive multiple of block_size")
    blocks = data.reshape(-1, int(block_size), *data.shape[1:])
    return blocks.mean(axis=1, dtype=float)


def _grid(points, name):
    grid = _array(points, name).astype(float, copy=False)
    if grid.ndim != 1 or grid.size < 2 or np.any(grid[1:] <= grid[:-1]):
        raise ValueError(f"{name} must be a strictly increasing 1D grid of length >= 2")
    return grid


def _observations(values, n_points):
    data = _array(values, "values").astype(float, copy=False)
    if data.ndim not in (1, 2) or data.shape[-1] != n_points:
        raise ValueError(f"expected {n_points} means or a block matrix of that width")
    if data.ndim == 2 and len(data) < 2:
        raise ValueError("jackknife requires at least two independent blocks")
    return data


def _means(data):
    """Row zero is the full mean, followed by leave-one-out means if blocked."""
    if data.ndim == 1:
        return data[None, :]
    # Preserve the low part of a sum when deleting a nearly cancelling
    # block. A spurious sign change can give coincident curves a unique root.
    total = np.array([math.fsum(column) for column in data.T])
    residual = np.array(
        [math.fsum(chain(column, [-s])) for column, s in zip(data.T, total)]
    )
    leave_out = (total - data + residual) / (len(data) - 1)
    return np.vstack((total / len(data), leave_out))


def _estimate(results):
    if not np.isfinite(results).all():
        raise ValueError("nonfinite estimate")
    if len(results) == 1:
        return Estimate(results[0], None)
    replicates = results[1:]
    scale = np.max(np.abs(replicates), axis=0)
    relative = replicates / np.where(scale == 0, 1, scale)
    stderr = np.sqrt(len(replicates) - 1) * relative.std(axis=0) * scale
    if not np.isfinite(stderr).all():
        raise ValueError("nonfinite jackknife error")
    return Estimate(results[0], stderr)


def _log_data(sizes, values):
    sizes = _grid(sizes, "sizes")
    if np.any(sizes <= 0):
        raise ValueError("sizes must be positive")
    log_sizes = np.log(sizes)
    if np.any(np.diff(log_sizes) < np.sqrt(np.finfo(float).eps)):
        raise ValueError("sizes too close for stable log slopes")
    means = _means(_observations(values, len(sizes)))
    if np.any(means <= 0):
        raise ValueError("full and leave-one-out means must all be positive")
    return log_sizes, np.log(means)


def effective_exponents(sizes, values):
    """Return adjacent log-log slopes for strictly increasing positive sizes.

    Entry i estimates x in Y ~ L**x from sizes i and i+1. A decaying observable
    gives a negative slope. Adjacent slopes share data and can be correlated.
    Full and leave-one-out means must be positive, even for sparse event data.
    """
    log_sizes, log_values = _log_data(sizes, values)
    return _estimate(np.diff(log_values, axis=1) / np.diff(log_sizes))


def fit_power_law(sizes, values, *, correction_exponent=None):
    """Fit log Y = log A + x log L, optionally adding c L**(-omega).

    Supply a finite, positive fixed omega via `correction_exponent` for the
    leading correction in *log* Y. The returned amplitude, exponent and
    correction estimate A, x and c respectively. Without omega the correction
    is None. Use at least two sizes, or three with a correction.

    Least squares gives each size equal weight. With blocks, errors come from
    refitting each jackknife replicate, including the transform back to A.
    The RMS log residual measures fit quality, not uncertainty in x.
    """
    log_sizes, log_values = _log_data(sizes, values)
    columns = [np.ones_like(log_sizes), log_sizes]
    if correction_exponent is not None:
        omega = _array(correction_exponent, "correction_exponent")
        if omega.ndim or omega <= 0 or omega.dtype.kind == "b":
            raise ValueError("correction_exponent must be a positive scalar")
        with np.errstate(over="ignore"):
            columns.append(np.exp(-float(omega) * log_sizes))

    design = np.column_stack(columns)
    if len(log_sizes) < len(columns) or not np.isfinite(design).all():
        raise ValueError("insufficient sizes or nonfinite correction term")
    params, _, rank, _ = np.linalg.lstsq(
        design, log_values.T, rcond=np.sqrt(np.finfo(float).eps)
    )
    if rank < len(columns):
        raise ValueError("ill-conditioned power-law fit")
    residual = log_values[0] - design @ params[:, 0]
    with np.errstate(over="ignore", under="ignore"):
        amplitudes = np.exp(params[0])
    if np.any(amplitudes == 0) or not np.isfinite(amplitudes).all():
        raise ValueError("fitted amplitude outside floating-point range")
    return PowerLawFit(
        exponent=_estimate(params[1]),
        amplitude=_estimate(amplitudes),
        correction=_estimate(params[2]) if len(columns) == 3 else None,
        rms_log_residual=float(np.sqrt(np.mean(residual**2))),
    )


def _curve_differences(first, second):
    # A common power of two preserves roots and prevents sum overflow.
    n = len(first) if first.ndim == 2 else 1
    if max(np.abs(first).max(), np.abs(second).max()) > np.finfo(float).max / (2 * n):
        shift = -(2 * n).bit_length()
        first, second = np.ldexp(first, shift), np.ldexp(second, shift)
    if first.ndim == 1:
        return (first - second)[None, :]

    # Subtracting each pair before summation can invent a sign when
    # two columns contain exactly the same observations in different order.
    # Retain the low part for deletions. Each row has a common denominator,
    # so the unnormalized sums give exactly the same crossing locations.
    differences = np.empty((n + 1, first.shape[1]))
    for j, (a, b) in enumerate(zip(first.T, second.T)):
        terms = np.concatenate((a, -b))
        total = math.fsum(terms)
        low = math.fsum(chain(terms, [-total]))
        differences[0, j] = total
        differences[1:, j] = [math.fsum((total, low, -x, y)) for x, y in zip(a, b)]
    return differences


def _root(grid, delta):
    if not np.isfinite(delta).all():
        raise ValueError("nonfinite difference between curves")
    zeros = np.flatnonzero(delta == 0)
    changes = np.flatnonzero(np.abs(np.diff(np.sign(delta))) == 2)
    if len(zeros) + len(changes) != 1:
        raise ValueError("expected exactly one crossing in the bracket")
    if len(zeros):
        i = zeros[0]
        if 0 < i < len(grid) - 1 and np.sign(delta[i - 1]) == np.sign(delta[i + 1]):
            raise ValueError("curves touch without crossing")
        return grid[i]
    i = changes[0]
    # Normalize first so opposite signs near the float limit cannot overflow.
    distances = np.abs(delta[i : i + 2])
    left, right = distances / distances.max()
    fraction = left / (left + right)
    return (1 - fraction) * grid[i] + fraction * grid[i + 1]


def crossing(couplings, first, second, *, bracket=None):
    """Locate one crossing of two piecewise-linear curves on a common grid.

    Couplings must increase strictly. The optional closed `(low, high)` bracket
    can cut through grid intervals but must stay inside the measured range.
    An isolated equality at an endpoint counts. Interior touches, coincident
    segments, missing or multiple crossings raise ValueError.

    Supply two vectors of means or two aligned block matrices of identical
    shape. Every leave-one-out curve must also have a unique crossing in the
    same bracket. No unsuccessful replicates are dropped.
    """
    grid = _grid(couplings, "couplings")
    a = _observations(first, len(grid))
    b = _observations(second, len(grid))
    if a.shape != b.shape:
        raise ValueError("curves must have identical shapes")
    search = grid
    if bracket is not None:
        ends = _grid(bracket, "bracket")
        if len(ends) != 2 or ends[0] < grid[0] or ends[1] > grid[-1]:
            raise ValueError("bracket must be two endpoints inside the coupling grid")
        inside = grid[(grid > ends[0]) & (grid < ends[1])]
        search = np.concatenate(([ends[0]], inside, [ends[1]]))

    roots = []
    for i, delta in enumerate(_curve_differences(a, b)):
        if bracket is not None:
            # np.interp forms explicit slopes, even for opposite large values.
            delta = np.interp(search, grid, delta / max(1.0, np.abs(delta).max()))
        try:
            roots.append(_root(search, delta))
        except ValueError as exc:
            if i == 0:
                raise
            raise ValueError(f"omitting block {i - 1}: {exc}") from exc
    return _estimate(np.asarray(roots))
