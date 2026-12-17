import math

import numpy as np
import pytest
from peapods import exact


def _spin_sum(shape, q, beta, periodic):
    """Direct spin enumeration, including the two bonds along a periodic pair."""
    n = math.prod(shape)
    spins = np.indices((q,) * n).reshape(n, -1).T.reshape(-1, *shape)
    if periodic:
        horizontal = spins == np.roll(spins, 1, axis=2)
        vertical = spins == np.roll(spins, 1, axis=1)
    else:
        horizontal = spins[:, :, :-1] == spins[:, :, 1:]
        vertical = spins[:, :-1, :] == spins[:, 1:, :]
    equal = horizontal.sum(axis=(1, 2)) + vertical.sum(axis=(1, 2))
    mass = np.exp(beta * equal)
    same_color = spins[:, 0, 0] == spins[:, -1, -1]
    return (
        mass.sum(),
        np.average(equal, weights=mass),
        np.average(same_color, weights=mass),
    )


@pytest.mark.parametrize("boundary", ["open", "periodic"])
@pytest.mark.parametrize("shape,q", [((2, 2), 4), ((2, 3), 3), ((3, 3), 2)])
def test_spin_sum_transfer_and_edwards_sokal_agree(shape, q, boundary):
    beta = 0.79
    p = -math.expm1(-beta)
    h, w = shape
    edges = 2 * h * w if boundary == "periodic" else 2 * h * w - h - w
    z, equal, same_color = _spin_sum(shape, q, beta, boundary == "periodic")
    spin = exact.potts_strip(shape, q, beta, boundary=boundary)
    assert spin["log_z"] == pytest.approx(math.log(z), rel=1e-12)
    assert spin["energy"] == pytest.approx(-equal / (h * w), rel=1e-12)

    fk = exact.fk(shape, q, p, boundary=boundary, points=[(0, 0), (h - 1, w - 1)])
    assert fk["log_z"] == pytest.approx(math.log(z) - beta * edges, abs=1e-12)
    assert fk["n_open"] == pytest.approx(p * equal, rel=1e-12)
    assert fk["bond_density"] == pytest.approx(p * equal / edges, rel=1e-12)
    connected = fk["partitions"]["12"]
    assert same_color == pytest.approx(connected + (1 - connected) / q, abs=1e-12)
    assert ("span" in fk) == (boundary == "open")


@pytest.mark.parametrize("q", [0.6, 2.75])
def test_four_cycle_components_and_mark_probabilities(q):
    p = 0.43
    result = exact.fk((2, 2), q, p, points=[(0, 0), (0, 1), (1, 0), (1, 1)])
    # On a four-cycle the only ambiguous component sizes occur with two
    # edges: four adjacent pairs make a triple and two disjoint pairs do not.
    classes = [
        (0, 1, (1, 1, 1, 1)),
        (1, 4, (2, 1, 1)),
        (2, 4, (3, 1)),
        (2, 2, (2, 2)),
        (3, 4, (4,)),
        (4, 1, (4,)),
    ]
    weights = [
        count * p**m * (1 - p) ** (4 - m) * q ** len(sizes)
        for m, count, sizes in classes
    ]
    z = sum(weights)
    assert result["log_z"] == pytest.approx(math.log(z))
    for name, observable in {
        "n_clusters": len,
        "largest_fraction": lambda sizes: max(sizes) / 4,
        "s2": lambda sizes: sum((s / 4) ** 2 for s in sizes),
        "s4": lambda sizes: sum((s / 4) ** 4 for s in sizes),
    }.items():
        expected = np.average(
            [observable(sizes) for _, _, sizes in classes], weights=weights
        )
        assert result[name] == pytest.approx(expected)
    parts = result["partitions"]
    assert sum(parts.values()) == pytest.approx(1)
    assert parts["1234"] == pytest.approx((weights[4] + weights[5]) / z)
    assert parts["12|34"] == pytest.approx(weights[3] / (2 * z))
    assert parts["13|24"] == pytest.approx(weights[3] / (2 * z))
    assert "14|23" not in parts


def test_percolation_crossing_axes_on_rectangle():
    p = 0.32
    wide = exact.fk((2, 4), 1, p)
    tall = exact.fk((4, 2), 1, p)
    assert wide["log_z"] == pytest.approx(0, abs=1e-14)
    assert wide["bond_density"] == pytest.approx(p)
    assert wide["span"][0] == pytest.approx(1 - (1 - p) ** 4)
    assert wide["span"][1] < wide["span"][0]
    np.testing.assert_allclose(wide["span"], tall["span"][::-1])
    assert wide["partitions"] == {}


def test_endpoints_extreme_q_and_repeated_marks():
    marks = [(1, 2), (0, 1), (1, 2), (0, 0)]
    empty = exact.fk((2, 3), 1e-200, 0, points=marks)
    assert empty["log_z"] == pytest.approx(6 * math.log(1e-200))
    assert empty["partitions"] == {"13|2|4": 1}
    assert empty["n_clusters"] == 6
    assert empty["s4"] == pytest.approx(6**-3)
    np.testing.assert_array_equal(empty["span"], [0, 0])
    full = exact.fk((2, 3), 1e200, 1, points=marks)
    assert full["log_z"] == pytest.approx(math.log(1e200))
    assert full["partitions"] == {"1234": 1}
    assert full["n_open"] == 7
    assert full["s2"] == full["s4"] == 1
    np.testing.assert_array_equal(full["span"], [1, 1])


def test_log_normalization_when_every_raw_mass_underflows():
    # At p = q each of the 15 forests on a four-cycle has mass asymptotic
    # to p**4. The all-open cycle carries one extra power of p.
    p = 1e-200
    result = exact.fk((2, 2), p, p)
    assert result["log_z"] == pytest.approx(4 * math.log(p) + math.log(15), abs=1e-12)
    assert result["n_open"] == pytest.approx(28 / 15, rel=1e-12)


@pytest.mark.parametrize("boundary, edges", [("open", 2998), ("periodic", 4000)])
def test_scaled_transfer_in_hot_and_cold_limits(boundary, edges):
    hot = exact.potts_strip((2, 1000), 3, 0, boundary=boundary)
    assert hot["log_z"] == pytest.approx(2000 * math.log(3))
    assert hot["energy"] == pytest.approx(-edges / (3 * 2000))
    cold = exact.potts_strip((1000, 2), 3, 1000, boundary=boundary)
    assert cold["log_z"] == pytest.approx(1000 * edges + math.log(3), abs=1e-8)
    assert cold["energy"] == pytest.approx(-edges / 2000)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shape": (1, 3)},
        {"shape": (3.5, 2)},
        {"shape": (4, 4)},
        {"shape": (2, 6), "boundary": "periodic"},
        {"q": 0},
        {"q": np.inf},
        {"p": np.nan},
        {"p": -0.1},
        {"p": 1.1},
        {"boundary": "mixed"},
        {"points": [(0, 3)]},
        {"points": [(1, -1)]},
        {"points": [(0.5, 1)]},
        {"points": [(0, 0)] * 10},
    ],
)
def test_fk_guards(kwargs):
    with pytest.raises(ValueError):
        exact.fk(**({"shape": (2, 3), "q": 1, "p": 0.5} | kwargs))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shape": (10**9, 10**9)},
        {"shape": (10**9, 2)},
        {"shape": (5, 5), "q": 4, "boundary": "periodic"},
        {"q": 2.5},
        {"q": 1},
        {"beta": -0.2},
        {"beta": np.inf},
        {"beta": 1e308},
    ],
)
def test_transfer_guards(kwargs):
    with pytest.raises(ValueError):
        exact.potts_strip(**({"shape": (2, 3), "q": 2, "beta": 0.5} | kwargs))
