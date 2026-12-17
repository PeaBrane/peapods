import numpy as np
import pytest
from peapods.scaling import block_means, crossing, effective_exponents, fit_power_law


def test_block_event_series_keeps_sweeps_aligned():
    events = np.array([[0, 1], [0, 0], [1, 0], [1, 0], [1, 1], [0, 1]], dtype=bool)
    expected = [[0.0, 0.5], [1.0, 0.0], [0.5, 1.0]]
    np.testing.assert_array_equal(block_means(events, 2), expected)
    np.testing.assert_array_equal(block_means(events[:, 0], 2), [0, 1, 0.5])


@pytest.mark.parametrize("size", [0, -1, 1.5, True, 3, 8])
def test_block_means_rejects_invalid_sizes_and_incomplete_blocks(size):
    with pytest.raises(ValueError):
        block_means(np.arange(4), size)


def test_power_law_nonuniform_sizes_and_sign():
    sizes = np.array([6, 8, 15, 25, 64])
    values = 0.85 * sizes ** (-0.125)
    slopes = effective_exponents(sizes, values)
    np.testing.assert_allclose(slopes.value, np.full(4, -0.125))
    assert slopes.stderr is None
    fit = fit_power_law(sizes, values)
    assert fit.exponent.value == pytest.approx(-0.125)
    assert fit.amplitude.value == pytest.approx(0.85)
    assert fit.exponent.stderr is fit.amplitude.stderr is fit.correction is None
    assert fit.rms_log_residual < 1e-14


def test_fixed_correction_recovers_exponent_and_common_noise_cancels():
    sizes = np.array([4, 8, 16, 32, 64, 128], dtype=float)
    values = 2 * sizes**1.75 * np.exp(-3.0 * sizes ** (-0.8))
    factors = np.array([0.7, 0.9, 1.1, 1.3])
    blocks = factors[:, None] * values
    uncorrected = fit_power_law(sizes, blocks)
    assert uncorrected.exponent.value > 1.8
    assert uncorrected.rms_log_residual > 0.01

    fit = fit_power_law(sizes, blocks, correction_exponent=0.8)
    assert fit.exponent.value == pytest.approx(1.75)
    assert fit.amplitude.value == pytest.approx(2)
    assert fit.correction.value == pytest.approx(-3)
    assert fit.rms_log_residual < 1e-13
    assert fit.exponent.stderr < 1e-13
    assert fit.correction.stderr < 1e-13
    assert fit.amplitude.stderr == pytest.approx(2 * factors.std(ddof=1) / 2)
    slopes = effective_exponents(sizes, blocks)
    np.testing.assert_allclose(slopes.stderr, 0, atol=1e-13)
    assert slopes.value[0] > slopes.value[-1] > 1.75


def test_exponent_jackknife_uses_log_of_means_and_delete_one_scaling():
    # Ratios of the three leave-one-out means are 6, 5 and 3.
    blocks = [[1, 2], [1, 4], [1, 8]]
    loo = np.log2([6, 5, 3])
    expected = np.sqrt((2 / 3) * np.sum((loo - loo.mean()) ** 2))
    slopes = effective_exponents([8, 16], blocks)
    np.testing.assert_allclose(slopes.value, [np.log2(14 / 3)])
    np.testing.assert_allclose(slopes.stderr, [expected])
    fit = fit_power_law([8, 16], blocks)
    assert fit.exponent.value == pytest.approx(np.log2(14 / 3))
    assert fit.exponent.stderr == pytest.approx(expected)


@pytest.mark.parametrize("estimate", [fit_power_law, effective_exponents])
@pytest.mark.parametrize(
    "sizes, values",
    [
        ([0, 1], [2, 3]),
        ([8, 8], [2, 3]),
        ([8, 8 + 1e-12], [2, 3]),
        ([8, 4], [2, 3]),
        ([8, 16], [2, 3, 4]),
        ([8, 16], [0, 1]),
        ([8, 16], [1, np.inf]),
        ([8, 16], [[2, 3]]),
        ([8, 16], [[0, 2], [1, 3], [0, 1]]),
    ],
)
def test_invalid_or_unstable_slopes(estimate, sizes, values):
    with pytest.raises(ValueError):
        estimate(sizes, values)


@pytest.mark.parametrize("omega", [0, -0.1, np.nan, np.inf, [1], 1e-10, 1000])
def test_bad_or_unidentifiable_correction(omega):
    with pytest.raises(ValueError):
        fit_power_law([4, 8, 16], [2, 3, 4], correction_exponent=omega)


def test_correction_requires_three_sizes():
    with pytest.raises(ValueError, match="insufficient"):
        fit_power_law([4, 8], [2, 3], correction_exponent=1)


@pytest.mark.parametrize("values", [[1, 1e30], [1e30, 1]])
def test_unrepresentable_positive_amplitudes_are_rejected(values):
    with pytest.raises(ValueError, match="amplitude"):
        fit_power_law([100, 101], values)


def test_opposite_signs_near_float_limit_still_interpolate():
    assert crossing([0, 1], [1e308, -1e308], [0, 0]).value == 0.5
    assert crossing([0, 1], [1e308, -1e308], [0, 0], bracket=(0.25, 0.75)).value == 0.5


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_jackknife_error_respects_amplitude_scale(scale):
    fit = fit_power_law([2, 4], np.array([[1, 1], [2, 2]]) * scale)
    assert fit.amplitude.stderr / scale == pytest.approx(0.5)


@pytest.mark.parametrize("shift", range(3))
def test_coincident_curves_after_deletion_are_not_a_precise_crossing(shift):
    first = np.roll([[0, 0.1], [0.4, 0], [0, 0.4]], shift, axis=0)
    with pytest.raises(ValueError, match=f"omitting block {shift}"):
        crossing([0, 1], first, first[:, ::-1])


def test_permuted_blocks_have_coincident_means():
    first = np.array([[1, 0.1], [0.1, 0.2], [0.2, 1]])
    with pytest.raises(ValueError, match="exactly one"):
        crossing([0, 1], first, first[:, ::-1])
    more = np.vstack((first, [0.9, 0.2]))
    with pytest.raises(ValueError, match="omitting block 3"):
        crossing([0, 1], more, more[:, ::-1])


def test_large_blocked_values_with_opposite_signs():
    a = np.array([[1e308, -1e308], [1e308, -1e308]])
    assert crossing([0, 1], a, -a).value == 0.5


def test_crossing_bracket_selects_one_of_two_roots_inside_grid_intervals():
    grid = [0.1, 0.5, 0.7]
    first = [0.1, 0.6, 0.7]
    second = [0.2, 0.5, 1.0]
    with pytest.raises(ValueError, match="exactly one"):
        crossing(grid, first, second)
    left = crossing(grid, first, second, bracket=(0.2, 0.35))
    assert left.value == pytest.approx(0.3)
    assert left.stderr is None
    right = crossing(grid, first, second, bracket=(0.4, 0.6))
    assert right.value == pytest.approx(0.55)


@pytest.mark.parametrize("root", [0, 1, 2])
def test_exact_crossing_including_endpoints(root):
    assert crossing([0, 1, 2], [0, 1, 2], [root] * 3).value == root


def test_crossing_paired_uncertainty_for_linear_curves():
    grid = np.array([0.3, 0.5, 0.7])
    roots = np.array([0.4, 0.5, 0.6, 0.58])
    common_noise = np.array([-0.1, 0.1, 0.05, -0.05])[:, None]
    first = grid + common_noise
    second = (roots[:, None] + grid) / 2 + common_noise
    result = crossing(grid, first, second)
    assert result.value == pytest.approx(roots.mean())
    assert result.stderr == pytest.approx(roots.std(ddof=1) / np.sqrt(len(roots)))


def test_crossing_never_discards_a_failed_replicate():
    first = [[0, 1], [0, 0.4], [0, 0.4]]
    second = np.full((3, 2), 0.5)
    with pytest.raises(ValueError, match="omitting block 0"):
        crossing([0, 1], first, second)


@pytest.mark.parametrize(
    "delta",
    [[1, 2, 3], [1, 0, 1], [0, 0, 1], [0, 1, 0], [0, -1, 1], [1, np.nan, -1]],
)
def test_missing_touching_and_ambiguous_crossings(delta):
    with pytest.raises(ValueError):
        crossing([0, 1, 2], delta, [0, 0, 0])


@pytest.mark.parametrize("bracket", [(-1, 2), (0, 3), (1, 1), (2, 0), (0, 1, 2)])
def test_crossing_does_not_extrapolate_or_guess_bracket(bracket):
    with pytest.raises(ValueError, match="bracket"):
        crossing([0, 1, 2], [-1, 0, 1], [0, 0, 0], bracket=bracket)


def test_crossing_rejects_implicit_broadcasting():
    with pytest.raises(ValueError, match="identical shapes"):
        crossing([0, 1], [[0, 1], [0, 1]], [0.5, 0.5])
