import numpy as np
import pytest
from peapods import exact, scaling


def test_reweighting_all_square_subsets_reproduces_exact_target():
    # At q=1 and p=1/2 all 16 subgraphs of the four-cycle are equally likely.
    m = np.array([s.bit_count() for s in range(16)], dtype=np.uint64)
    k = np.maximum(1, 4 - m)
    for q, p in [(1, 0.5), (2.5, 0.7), (0.3, 0.1)]:
        w, fraction = scaling.fk_weights(m, k, q=1, p=0.5, target_q=q, target_p=p)
        target = exact.fk((2, 2), q, p)
        assert w.sum() == pytest.approx(1)
        assert w @ m == pytest.approx(target["n_open"])
        assert w @ k == pytest.approx(target["n_clusters"])
        assert fraction == pytest.approx(1 / (1 + (w.std() / w.mean()) ** 2))


def test_weights_are_stable_for_extensive_counts_and_reverse_shift():
    kw = dict(q=2, p=0.6, target_q=3, target_p=0.64)
    w, _ = scaling.fk_weights([1, 2], [2, 1], **kw)
    shifted, _ = scaling.fk_weights([50001, 50002], [10002, 10001], **kw)
    assert shifted == pytest.approx(w)
    back, _ = scaling.fk_weights([1, 2], [2, 1], q=3, p=0.64, target_q=2, target_p=0.6)
    assert np.ptp(back * w) == pytest.approx(0)


@pytest.mark.parametrize(
    "m,k,p,q",
    [
        ([], [], 0.5, 1),
        ([1], [1, 2], 0.5, 1),
        ([1], [0], 0.5, 1),
        ([1], [1], 0, 2),
        ([1], [1], 1, 1),
        ([1], [1], 0.2, -1),
        ([1.2], [2], 0.2, 1),
        ([1], [1], 0.2, np.inf),
    ],
)
def test_bad_inputs(m, k, p, q):
    with pytest.raises(ValueError):
        scaling.fk_weights(m, k, q=q, p=p, target_q=2, target_p=0.5)
