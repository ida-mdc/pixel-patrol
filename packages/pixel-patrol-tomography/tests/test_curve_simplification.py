import numpy as np
import pytest

from pixel_patrol_tomography.axis_profile_processor import SIMPLIFIED_CURVE_POINTS
from pixel_patrol_tomography.curve_simplification import simplify_curve_to_n_points


def make_noisy_curve(length: int) -> np.ndarray:
    rng = np.random.default_rng(seed=0)
    return (100 + np.cumsum(rng.normal(size=length))).astype(np.float32)


def test_short_curve_stays_unchanged() -> None:
    curve = make_noisy_curve(SIMPLIFIED_CURVE_POINTS)  # exactly at the budget

    indices, values = simplify_curve_to_n_points(curve)

    assert list(indices) == list(range(SIMPLIFIED_CURVE_POINTS)), "all points must be kept"
    assert values.tolist() == curve.tolist(), "values must be unchanged"


def test_long_curve_becomes_max_points_values() -> None:
    curve = make_noisy_curve(1000)

    indices, values = simplify_curve_to_n_points(curve)

    assert len(indices) == SIMPLIFIED_CURVE_POINTS, ("expected the full point budget", len(indices))
    assert len(values) == SIMPLIFIED_CURVE_POINTS, len(values)
    assert indices[0] == 0 and indices[-1] == 999, ("both end points must be kept", indices[[0, -1]])
    assert np.all(np.diff(indices) > 0), "indices must be strictly increasing"
    assert values.tolist() == curve[indices].tolist(), "values must be the original curve values at the indices"


def test_long_curve_keeps_a_single_spike() -> None:
    curve = np.full(5000, 10.0, dtype=np.float32)
    curve[1234] = 500  # e.g. a hot sensor column

    indices, values = simplify_curve_to_n_points(curve)

    assert 1234 in indices, "the spike must survive the simplification"
    assert values[list(indices).index(1234)] == 500


def test_long_constant_curve_is_reconstructed_exactly() -> None:
    curve = np.full(1000, 7.0, dtype=np.float32)

    indices, values = simplify_curve_to_n_points(curve)

    assert len(indices) <= SIMPLIFIED_CURVE_POINTS, len(indices)
    assert indices[0] == 0 and indices[-1] == 999, ("both end points must be kept", indices[[0, -1]])
    assert np.interp(np.arange(1000), indices, values) == pytest.approx(curve), "constant curve must stay constant"


def test_nan_runs_are_kept_as_gaps_of_the_same_extent() -> None:
    curve = make_noisy_curve(1000)
    curve[300:310] = np.nan  # run of 10
    curve[700] = np.nan  # single point
    curve[-1] = np.inf  # at the end

    indices, values = simplify_curve_to_n_points(curve)

    nan_indices = indices[~np.isfinite(values)]
    assert nan_indices.tolist() == [300, 309, 700, 999], ("first and last point of each non-finite run", nan_indices)
    assert np.isfinite(values).sum() <= SIMPLIFIED_CURVE_POINTS, "non-finite points must not use up the point budget"
    assert np.isfinite(values).sum() > SIMPLIFIED_CURVE_POINTS - 5, "the finite points should still fill the budget"


def test_curve_with_only_nan_keeps_only_the_edges_of_the_gap() -> None:
    curve = np.full(500, np.nan, dtype=np.float32)

    indices, values = simplify_curve_to_n_points(curve)

    assert indices.tolist() == [0, 499], indices
    assert np.isnan(values).all(), values
