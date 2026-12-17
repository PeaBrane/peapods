"""Small square-lattice references independent of the Monte Carlo kernels."""

import math
from collections import Counter, defaultdict
from numbers import Integral, Real

import numpy as np

from peapods._square import _lattice, _marks

__all__ = ["fk", "potts_strip"]


def _edges(height, width, periodic):
    for row in range(height):
        for col in range(width):
            site = row * width + col
            if periodic or row + 1 < height:
                yield site, ((row + 1) % height) * width + col
            if periodic or col + 1 < width:
                yield site, row * width + (col + 1) % width


def _bond_counts(n_sites, edges, p):
    """Count subsets exactly, merging identical partitions at each bond count."""
    if p == 1:
        return {((0,) * n_sites, len(edges)): 1}
    counts = {(tuple(range(n_sites)), 0): 1}
    if p == 0:
        return counts
    for a, b in edges:
        updated = counts.copy()  # Closed edge.
        for (labels, m), count in counts.items():
            # The least vertex in each component labels every site in it.
            if labels[a] != labels[b]:
                keep, drop = sorted((labels[a], labels[b]))
                labels = tuple(keep if x == drop else x for x in labels)
            key = labels, m + 1
            updated[key] = updated.get(key, 0) + count
        counts = updated
    return counts


def fk(shape, q, p, *, boundary="open", points=None):
    """Enumerate the random-cluster law on up to 20 nearest-neighbor edges.

    For shape (height, width), periodic axes of length two have parallel edges.
    The mass of a bond set with m open edges and k components is
    p**m * (1-p)**(E-m) * q**k for real q > 0. log_z is the log total mass.

    n_open and n_clusters are expected counts. bond_density and largest_fraction
    use the actual edge count and site count, respectively. s2 and s4 average
    the sums of squared and fourth powers of component fractions. Open grids
    also return span, the [top-bottom, left-right] crossing probabilities.
    partitions maps connectivity patterns to probabilities for up to 9 marked
    (row, column) pairs, allowing repetitions. For example, '13|24' connects
    the first and third marks separately from the second and fourth. Missing
    patterns have probability zero. Unmarked grids return an empty mapping.
    """
    height, width, periodic = _lattice(shape, boundary)
    if not isinstance(q, Real) or not math.isfinite(q) or q <= 0:
        raise ValueError("q must be finite and positive")
    if not isinstance(p, Real) or not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    n = height * width
    edge_count = 2 * n if periodic else 2 * n - height - width
    if edge_count > 20:
        raise ValueError("FK enumeration is limited to 20 edges")
    marks = _marks(points, height, width)
    edges = list(_edges(height, width, periodic))
    counts = _bond_counts(n, edges, p)
    log_open = math.log(p) if p else 0.0
    log_closed = math.log1p(-p) if p < 1 else 0.0
    log_q = math.log(q)
    log_weights = np.array(
        [
            math.log(count)
            + m * log_open
            + (edge_count - m) * log_closed
            + len(set(labels)) * log_q
            for (labels, m), count in counts.items()
        ]
    )
    offset = log_weights.max()
    weights = np.exp(log_weights - offset)
    total = weights.sum()
    weights /= total

    stats = np.empty((len(counts), 5 if periodic else 7))
    partitions = defaultdict(float)
    for i, (labels, m) in enumerate(counts):
        sizes = Counter(labels).values()
        stats[i, :5] = (
            m,
            len(sizes),
            max(sizes) / n,
            sum(s**2 for s in sizes) / n**2,
            sum(s**4 for s in sizes) / n**4,
        )
        if not periodic:
            stats[i, 5] = not set(labels[:width]).isdisjoint(labels[-width:])
            stats[i, 6] = not set(labels[::width]).isdisjoint(
                labels[width - 1 :: width]
            )
        if marks:
            groups = defaultdict(str)
            for j, site in enumerate(marks, 1):
                groups[labels[site]] += str(j)
            partitions["|".join(groups.values())] += float(weights[i])

    means = weights.dot(stats)
    m, k, largest, s2, s4 = means[:5]
    result = {
        "log_z": float(offset + math.log(total)),
        "n_open": float(m),
        "bond_density": float(m / edge_count),
        "n_clusters": float(k),
        "largest_fraction": float(largest),
        "s2": float(s2),
        "s4": float(s4),
        "partitions": dict(partitions),
    }
    if not periodic:
        result["span"] = means[5:]
    return result


def potts_strip(shape, q, beta, *, boundary="open"):
    """Dense row transfer for integer q >= 2 and finite beta >= 0.

    Return log_z and mean energy per site for H = -sum_edges [spin_a == spin_b].
    Both axes use the same boundary, with parallel edges for periodic lengths
    of two. Transfer uses the shorter side as the row. Limits are 1024 row
    states, 100,000 rows and length * states**d <= 10**8 (d=2 open, 3 periodic).
    """
    height, width, periodic = _lattice(shape, boundary)
    if not isinstance(q, Integral) or q < 2:
        raise ValueError("q must be an integer >= 2")
    if not isinstance(beta, Real) or not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")
    q, beta = int(q), float(beta)
    width, length = sorted((height, width))
    if width > 10 or q**width > 1024:
        raise ValueError("transfer is limited to 1024 row states")
    states = q**width
    if length > 100_000 or length * states ** (3 if periodic else 2) > 10**8:
        raise ValueError("strip exceeds the transfer work limit")
    n = width * length
    edge_count = 2 * n if periodic else 2 * n - width - length
    if not math.isfinite(beta * edge_count):
        raise ValueError("beta is too large to represent log_z")

    rows = np.indices((q,) * width).reshape(width, states).T
    within = (rows[:, :-1] == rows[:, 1:]).sum(axis=1)
    if periodic:
        within += rows[:, -1] == rows[:, 0]
    # Each transition counts vertical bonds and the new row's horizontal bonds.
    matches = np.broadcast_to(within, (states, states)).copy()
    for column in rows.T:
        matches += column[:, None] == column[None, :]
    transfer = np.exp(beta * (matches - matches.max()))
    weighted_matches = transfer * matches

    if periodic:
        mass = np.eye(states)
        equal = np.zeros_like(mass)
        steps = length
        reduce = np.trace
    else:
        mass = np.exp(beta * (within - within.max()))
        equal = mass * within
        steps = length - 1
        reduce = np.sum

    # Propagate the weighted equal-bond count with the same scaling as the
    # mass. The shifts in the exponent remove exactly beta * E in total.
    log_z = beta * edge_count
    for _ in range(steps):
        equal = equal.dot(transfer) + mass.dot(weighted_matches)
        mass = mass.dot(transfer)
        scale = mass.max()
        mass /= scale
        equal /= scale
        log_z += math.log(scale)
    z = reduce(mass)
    return {
        "log_z": log_z + math.log(z),
        "energy": float(-reduce(equal) / z / n),
    }
