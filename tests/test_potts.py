import math
from fractions import Fraction

import numpy as np
import pytest
from peapods import Potts, RandomCluster, exact
from peapods.potts import partition_probabilities

MODES = [
    (Potts, 3, "sw"),
    (Potts, 2, "wolff"),
    (RandomCluster, 2.5, "cm"),
    (RandomCluster, 0.7, "sweeny"),
]
CORNERS = [(0, 0), (1, 0), (0, 2), (1, 2)]


def test_coupling_conventions_and_algorithm_defaults():
    model = Potts((2, 3), 4, beta=math.log(3), seed=0)
    assert model.p == pytest.approx(2 / 3)
    assert model.algorithm == "sw"
    assert model.boundary == "periodic"
    critical = Potts((2, 3), 4, critical=True, seed=0)
    np.testing.assert_equal(model.sample(10), critical.sample(10))
    assert RandomCluster((2, 3), 1, critical=True).algorithm == "cm"
    assert RandomCluster((2, 3), 0.7, p=0.4).algorithm == "sweeny"
    q = 1.5
    fk = RandomCluster((2, 3), q, critical=True)
    assert fk.p == pytest.approx(math.sqrt(q) / (1 + math.sqrt(q)))


def test_interior_probabilities_must_stay_interior():
    for p in [Fraction(2**60 - 1, 2**60), Fraction(1, 2**1100)]:
        with pytest.raises(ValueError, match="endpoint"):
            RandomCluster((2, 2), 2**100, p=p, algorithm="sweeny")
    assert RandomCluster((2, 2), 2**100, p=1, algorithm="sweeny").bonds.all()


def test_bounds_on_external_inputs(tmp_path):
    def too_many():
        for _ in range(10):
            yield (0, 0)
        pytest.fail("read beyond the first invalid mark")

    model = Potts((2, 3), 3, p=0.4)
    with pytest.raises(ValueError, match="9"):
        model.connectivities(too_many(), 5)
    path = tmp_path / "oversized"
    with path.open("wb") as f:
        f.truncate(32 * 1024 * 1024)
    with pytest.raises(ValueError, match="too large"):
        Potts.load(path)


def test_impossible_output_size_is_rejected_before_warmup():
    model = Potts((2, 3), 2, critical=True)
    with pytest.raises(MemoryError):
        model.sample(2**62, warmup_sweeps=5)
    assert model.steps == 0


def test_one_wolff_step_at_zero_coupling_recolors_one_site():
    model = Potts((5, 7), 65536, beta=0, algorithm="wolff", seed=2)
    before = model.colors
    model.advance(1)
    assert np.count_nonzero(before != model.colors) == 1
    assert not model.bonds.any()


@pytest.mark.parametrize(
    "cls,q,options",
    [
        (Potts, 1, {"p": 0.5}),
        (Potts, 2.5, {"p": 0.5}),
        (Potts, 65537, {"p": 0.5}),
        (Potts, 2, {}),
        (Potts, 2, {"beta": 0, "p": 0}),
        (Potts, 2, {"beta": -0.1}),
        (Potts, 2, {"beta": np.nan}),
        (Potts, 2, {"p": 0.5, "algorithm": "cm"}),
        (Potts, 2, {"p": 1.1}),
        (Potts, 2, {"p": 0.5, "seed": 2**64}),
        (RandomCluster, 0, {"p": 0.4}),
        (RandomCluster, np.inf, {"p": 0.4}),
        (RandomCluster, 0.5, {"critical": True}),
        (RandomCluster, 0.5, {"p": 0.4, "algorithm": "cm"}),
        (RandomCluster, 2, {"p": 0.5, "algorithm": "sw"}),
        (RandomCluster, 1, {"p": 0.5, "critical": True}),
        (RandomCluster, 1, {"p": 0.5, "boundary": "mixed"}),
        (RandomCluster, 1, {"p": np.nan}),
    ],
)
def test_invalid_model_parameters(cls, q, options):
    with pytest.raises(ValueError):
        cls((2, 3), q, **options)


@pytest.mark.parametrize("shape", [(3,), (3, 3, 3), (2.5, 3), (2, 1), (4096, 2049)])
def test_invalid_shape(shape):
    with pytest.raises(ValueError):
        Potts(shape, 2, p=0.5)


@pytest.mark.parametrize("cls,q,algorithm", MODES)
def test_sampling_schedule_and_remainder(cls, q, algorithm):
    model = cls((5, 7), q, p=0.53, algorithm=algorithm, seed=91)
    reference = cls((5, 7), q, p=0.53, algorithm=algorithm, seed=91)
    opts = {"points": CORNERS, "annulus": ((2, 3), 1, 2)}
    dense = reference.sample(15, **opts)
    model.advance(0)
    sparse = model.sample(11, warmup_sweeps=4, measure_interval=3, **opts)
    assert model.steps == 15
    np.testing.assert_equal(sparse, {k: v[6::3] for k, v in dense.items()})
    np.testing.assert_array_equal(model.bonds, reference.bonds)
    model.advance(5)
    reference.sample(5, **opts)
    np.testing.assert_equal(model.sample(4, points=[]), reference.sample(4))


@pytest.mark.parametrize("cls,q,algorithm", MODES)
def test_checkpoint_resumes_without_changing_trajectory(tmp_path, cls, q, algorithm):
    model = cls((4, 7), q, p=0.61, boundary="open", algorithm=algorithm, seed=2**64 - 1)
    path = tmp_path / "restart"
    model.save(path)
    model.advance(9)
    model.save(path)
    restored = cls.load(path)
    assert restored.steps == 9
    assert restored.seed == 2**64 - 1
    assert restored.shape == (4, 7)
    assert restored.boundary == "open"
    assert (restored.q, restored.p, restored.algorithm) == (q, 0.61, algorithm)
    np.testing.assert_array_equal(restored.bonds, model.bonds)
    if cls is Potts:
        np.testing.assert_array_equal(restored.colors, model.colors)
    np.testing.assert_equal(
        restored.sample(17, points=CORNERS), model.sample(17, points=CORNERS)
    )

    other = Potts if cls is RandomCluster else RandomCluster
    with pytest.raises(ValueError):
        other.load(path)
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError):
        cls.load(path)


def test_failed_checkpoint_replacement_preserves_previous_state(tmp_path, monkeypatch):
    model = RandomCluster((4, 5), 1.5, critical=True, seed=10)
    path = tmp_path / "state"
    model.save(path)
    original = path.read_bytes()
    model.advance(4)

    def fail_replace(src, dst):
        raise OSError("simulated failure")

    monkeypatch.setattr("peapods.potts.os.replace", fail_replace)
    with pytest.raises(OSError, match="simulated failure"):
        model.save(path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "method,args,kwargs",
    [
        ("advance", (-1,), {}),
        ("sample", (0,), {}),
        ("sample", (2,), {"warmup_sweeps": -1}),
        ("sample", (2,), {"measure_interval": 0}),
        ("sample", (2,), {"measure_interval": 3}),
        ("sample", (2,), {"points": [(0, 5)]}),
        ("sample", (2,), {"points": [(-1, 1)]}),
        ("sample", (2,), {"points": [(1, 1)] * 10}),
        ("sample", (2,), {"annulus": ((2, 2), 1, 1)}),
        ("sample", (2,), {"annulus": ((2, 1), 0, 2)}),
        ("connectivities", ([], 2), {}),
        ("connectivities", ([(5, 0)], 2), {"warmup_sweeps": 10}),
    ],
)
def test_invalid_call_does_not_change_the_chain(method, args, kwargs):
    model = Potts((5, 5), 3, p=0.55, seed=99)
    reference = Potts((5, 5), 3, p=0.55, seed=99)
    model.advance(3)
    reference.advance(3)
    with pytest.raises(ValueError):
        getattr(model, method)(*args, **kwargs)
    assert model.steps == 3
    np.testing.assert_array_equal(model.bonds, reference.bonds)
    np.testing.assert_array_equal(model.colors, reference.colors)
    np.testing.assert_equal(model.sample(4), reference.sample(4))


@pytest.mark.parametrize("boundary", ["open", "periodic"])
@pytest.mark.parametrize("algorithm", ["sw", "wolff"])
def test_spin_observables_and_bonds_match_color_snapshot(boundary, algorithm):
    model = Potts((3, 5), 3, p=0.56, boundary=boundary, algorithm=algorithm, seed=17)
    sample = model.sample(10)
    assert "arm" not in sample and "partition" not in sample
    colors, bonds = model.colors, model.bonds
    assert colors.shape == (3, 5)
    assert np.all((0 <= colors) & (colors < 3))
    assert bonds.shape == (3, 5, 2) and bonds.dtype == np.bool_
    matches = np.stack([colors == np.roll(colors, -1, axis=i) for i in (0, 1)], -1)
    if boundary == "open":
        matches[-1, :, 0] = False
        matches[:, -1, 1] = False
    assert np.all(matches[bonds])
    assert sample["n_open"][-1] == bonds.sum()
    assert sample["energy"][-1] == pytest.approx(-matches.sum() / colors.size)
    largest = np.bincount(colors.ravel()).max() / colors.size
    assert sample["magnetization"][-1] == pytest.approx((3 * largest - 1) / 2)
    colors[:] = 3
    bonds[:] = ~bonds
    assert np.all(model.colors < 3)
    np.testing.assert_array_equal(model.bonds, ~bonds)


@pytest.mark.parametrize("boundary", ["open", "periodic"])
@pytest.mark.parametrize("p", [0, 1])
def test_empty_and_full_graph_observations(p, boundary):
    model = RandomCluster((3, 3), 1, p=p, boundary=boundary, seed=13)
    data = model.sample(2, points=list(np.ndindex(3, 3)), annulus=((1, 1), 0, 1))
    assert "energy" not in data and "magnetization" not in data
    assert data["span"].shape == (2, 2) and data["span"].dtype == np.bool_
    assert data["arm"].shape == (2,) and data["arm"].dtype == np.bool_
    assert data["partition"].shape == (2, 9) and data["partition"].dtype == np.uint8
    np.testing.assert_array_equal(data["span"], bool(p))
    np.testing.assert_array_equal(data["arm"], bool(p))
    np.testing.assert_array_equal(
        data["partition"], np.tile(np.arange(9) * (1 - p), (2, 1))
    )
    np.testing.assert_array_equal(
        data["n_open"], (18 if boundary == "periodic" else 12) * p
    )
    np.testing.assert_array_equal(data["n_clusters"], 1 if p else 9)


def test_connectivities_include_unobserved_patterns_and_repeated_sites():
    points = [(1, 2), (0, 0)] * 2
    model = RandomCluster((2, 3), 2.5, p=0, seed=42)
    probs = model.connectivities(points, 11, warmup_sweeps=4, measure_interval=3)
    assert model.steps == 15
    assert len(probs) == 15
    assert probs["13|24"] == 1
    assert all(p == 0 for key, p in probs.items() if key != "13|24")
    labels = np.array([[0, 1, 0, 1], [0, 0, 0, 0], [0, 1, 0, 1]], dtype=np.uint8)
    assert partition_probabilities(labels) == probs | {"13|24": 2 / 3, "1234": 1 / 3}


@pytest.mark.parametrize(
    "labels", [[[1, 0]], [[0, 2, 1]], [[0, -1]], [[0, 0.25]], [[0] * 10], [0, 1]]
)
def test_reject_invalid_partition_rows(labels):
    with pytest.raises(ValueError):
        partition_probabilities(labels)


@pytest.mark.parametrize("boundary", ["open", "periodic"])
@pytest.mark.parametrize("cls,q,algorithm", [*MODES, (RandomCluster, 1, "cm")])
def test_seeded_equilibrium_against_exact_enumeration(cls, q, algorithm, boundary):
    shape = (2, 3)
    p = 0.48
    fk = exact.fk(shape, q, p, boundary=boundary, points=CORNERS)
    model = cls(shape, q, p=p, boundary=boundary, algorithm=algorithm, seed=817)
    data = model.sample(20_000, warmup_sweeps=100, points=CORNERS)
    edges = 7 if boundary == "open" else 12
    np.testing.assert_allclose(data["bond_density"], data["n_open"] / edges)
    # Compare bounded observables on a common per-site or per-edge scale.
    for name in ("bond_density", "largest_fraction", "s2", "s4"):
        assert data[name].mean() == pytest.approx(fk[name], abs=0.03)
    assert data["n_clusters"].mean() == pytest.approx(fk["n_clusters"], abs=0.03 * 6)
    if boundary == "open":
        np.testing.assert_allclose(data["span"].mean(axis=0), fk["span"], atol=0.03)
    probs = partition_probabilities(data["partition"])
    assert fk["partitions"].keys() <= probs.keys()
    assert probs == pytest.approx(
        {k: fk["partitions"].get(k, 0) for k in probs}, abs=0.03
    )
    if cls is Potts:
        spin = exact.potts_strip(shape, q, -math.log1p(-p), boundary=boundary)
        assert data["energy"].mean() == pytest.approx(spin["energy"], abs=0.05)
