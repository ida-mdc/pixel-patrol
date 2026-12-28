from collections.abc import Iterator
from pathlib import Path

import mrcfile
import numpy as np
import polars as pl
import pytest
from dask.distributed import Client

from pixel_patrol_base.core.processing import _compute_memory_chunk_specs, _task_budget_mb, build_records_df
from pixel_patrol_base.core.processing_config import ProcessingConfig
from pixel_patrol_tomography.axis_profile_processor import (
    SIMPLIFIED_CURVE_POINTS,
    STORED_COLUMNS,
    AxisProfileProcessor,
)
from pixel_patrol_tomography.curve_simplification import simplify_curve_to_n_points
from pixel_patrol_tomography.mrc_loader import MrcLoader


@pytest.fixture(scope="module", autouse=True)
def dask_client() -> Iterator[Client]:
    """One small in-process cluster for all tests; build_records_df reuses it via get_client()."""
    with Client(processes=False, n_workers=1, threads_per_worker=1, dashboard_address=None) as client:
        yield client


def expand_profile(global_row: dict, axis: str, length: int) -> np.ndarray:
    """Linearly interpolate the stored (possibly simplified) profile back to one value per coordinate."""
    values_column, index_column, _ = STORED_COLUMNS[axis.upper()]
    values = global_row[values_column]
    index = global_row.get(index_column)  # None / missing for profiles stored unchanged
    x = np.arange(len(values)) if index is None else index
    return np.interp(np.arange(length), x, values)


def write_mrc_stack(path: Path, arr: np.ndarray) -> None:
    with mrcfile.new(path) as mrc:
        mrc.set_data(arr)
        mrc.set_image_stack()


def test_processor_on_small_tilt_series_gives_hand_computed_profiles(tmp_path: Path) -> None:
    # write tilt series
    tilt_series = np.array(
        [
            [[1, 2, 3], [4, 5, 6]],
            [[7, 8, 9], [10, 11, 12]],
        ],
        dtype=np.uint16,
    )
    write_mrc_stack(tmp_path / "tilt.st", tilt_series)  # shape (A=2, Y=2, X=3)

    # process it
    df, _ = build_records_df([tmp_path],
                             loader=MrcLoader(),
                             processors=[AxisProfileProcessor()],
                             config=ProcessingConfig())
    global_row = df.filter(pl.col("obs_level") == 0).row(0, named=True)
    slice_rows = df.filter(pl.col("obs_level") > 0)

    stored_columns = {"x_profile_columns_mean", "y_profile_rows_mean", "x_profile_overall_median", "y_profile_overall_median"}
    assert stored_columns.issubset(set(global_row)), ("profile columns missing!", set(global_row))
    assert global_row.get("x_profile_columns_index") is None, "short profiles are stored unchanged, without index"
    assert len(slice_rows) == 2, ("There should be only 2 slices!", len(slice_rows))
    assert slice_rows.height == 2, ("expected one row per tilt", slice_rows.height)

    # columns: (1+4+7+10)/4, (2+5+8+11)/4, (3+6+9+12)/4
    assert global_row["x_profile_columns_mean"] == pytest.approx([5.5, 6.5, 7.5]), global_row["x_profile_columns_mean"]
    # rows: (1+2+3+7+8+9)/6, (4+5+6+10+11+12)/6
    assert global_row["y_profile_rows_mean"] == pytest.approx([5.0, 8.0]), global_row["y_profile_rows_mean"]
    assert global_row["x_profile_overall_median"] == pytest.approx(6.5), global_row["x_profile_overall_median"]
    assert global_row["y_profile_overall_median"] == pytest.approx(6.5), global_row["y_profile_overall_median"]
    assert slice_rows["x_profile_columns_mean"].null_count() == 2, "per-tilt rows must not carry profiles"


@pytest.mark.filterwarnings("ignore:Data array contains NaN values:RuntimeWarning")
def test_processor_ignores_nan_and_infinite_pixels(tmp_path: Path) -> None:
    # write tilt series
    tilt_series = np.array(
        [
            [[1,      2, 3,  np.nan], [ 4,      5,       6, np.inf]],
            [[7, np.nan, 9, -np.inf], [10, np.inf, -np.inf, np.nan]],
        ],
        dtype=np.float32,
    )
    write_mrc_stack(tmp_path / "tilt.st", tilt_series)  # shape (A=2, Y=2, X=4)

    # process it
    df, _ = build_records_df([tmp_path],
                             loader=MrcLoader(),
                             processors=[AxisProfileProcessor()],
                             config=ProcessingConfig())
    global_row = df.filter(pl.col("obs_level") == 0).row(0, named=True)

    # columns: (1+4+7+10)/4, (2+5)/2, (3+6+9)/3, no finite pixel -> NaN
    expected_x = [5.5, 3.5, 6.0, np.nan]
    assert global_row["x_profile_columns_mean"] == pytest.approx(expected_x, nan_ok=True), global_row["x_profile_columns_mean"]
    # rows: (1+2+3+7+9)/5, (4+5+6+10)/4
    assert global_row["y_profile_rows_mean"] == pytest.approx([4.4, 6.25]), global_row["y_profile_rows_mean"]


def test_processor_gives_correct_profiles_for_tilt_series_processed_in_chunks(tmp_path: Path) -> None:
    n_tilts = 7
    n_rows = 251
    n_cols = 503
    a, y, x = np.meshgrid(np.arange(n_tilts), np.arange(n_rows), np.arange(n_cols), indexing="ij")
    tilt_series = (10 * a + 1000 * y + x).astype(np.float32)
    write_mrc_stack(tmp_path / "tilt.st", tilt_series)  # (7, 251, 503), 883771 voxels, 3535084=3.5MB

    config = ProcessingConfig(mb_per_worker=0.8)  # results in 0.1 MB per task/for array data
    specs = _compute_memory_chunk_specs(
        tmp_path / "tilt.st",
        dim_order="AYX",
        shape=tilt_series.shape,
        dtype=tilt_series.dtype,
        task_mb=_task_budget_mb(config),
        leaf_block_shape=config.slice_size,
    )
    assert specs is not None, "expected the file to be split into memory chunks"
    sizes_per_axis = [
        {len(range(*spec.slices[axis_index].indices(axis_size))) for spec in specs}
        for axis_index, axis_size in enumerate(tilt_series.shape)
    ]
    assert any(len(sizes) > 1 for sizes in sizes_per_axis), ("expected chunks of unequal size", sizes_per_axis)
    assert len({spec.origin[0] for spec in specs}) > 1, ("expected a split along A", specs)
    assert len({spec.origin[2] for spec in specs}) > 1, ("expected a split along X", specs)

    # process it
    df, _ = build_records_df([tmp_path], loader=MrcLoader(), processors=[AxisProfileProcessor()], config=config)
    global_row = df.filter(pl.col("obs_level") == 0).row(0, named=True)
    slice_rows = df.filter(pl.col("obs_level") > 0)

    # mean over A is 30, mean over Y is 1000 * 125, mean over X is 251
    expected_x = np.arange(n_cols) + 1000 * 125 + 30
    expected_y = 1000 * np.arange(n_rows) + 251 + 30
    # the profiles are longer than SIMPLIFIED_CURVE_POINTS values, so they are stored simplified; the lines are straight, so they
    # can be reconstructed exactly
    assert len(global_row["x_profile_columns_mean"]) == SIMPLIFIED_CURVE_POINTS, "X profile should be simplified"
    assert len(global_row["x_profile_columns_index"]) == SIMPLIFIED_CURVE_POINTS, "X profile index missing"
    assert expand_profile(global_row, "x", n_cols) == pytest.approx(expected_x), "X profile wrong after merging chunks"
    assert expand_profile(global_row, "y", n_rows) == pytest.approx(expected_y), "Y profile wrong after merging chunks"
    assert global_row["x_profile_overall_median"] == pytest.approx(np.median(expected_x)), "median is from the full profile"
    assert slice_rows["x_profile_columns_mean"].null_count() == slice_rows.height, "per-tilt rows must not carry profiles"


def test_processor_on_2d_image_gives_hand_computed_profiles(tmp_path: Path) -> None:
    # write 2D image
    image = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint16)  # shape (Y=2, X=3)
    with mrcfile.new(tmp_path / "image.mrc") as mrc:
        mrc.set_data(image)

    # process it
    df, _ = build_records_df([tmp_path],
                             loader=MrcLoader(),
                             processors=[AxisProfileProcessor()],
                             config=ProcessingConfig())
    global_row = df.filter(pl.col("obs_level") == 0).row(0, named=True)
    slice_rows = df.filter(pl.col("obs_level") > 0)

    # columns: (1+4)/2, (2+5)/2, (3+6)/2
    assert global_row["x_profile_columns_mean"] == pytest.approx([2.5, 3.5, 4.5]), global_row["x_profile_columns_mean"]
    # rows: (1+2+3)/3, (4+5+6)/3
    assert global_row["y_profile_rows_mean"] == pytest.approx([2.0, 5.0]), global_row["y_profile_rows_mean"]
    assert slice_rows.height == 0, ("a 2D image has nothing to slice", slice_rows.height)


@pytest.mark.parametrize("mb_per_worker, n_chunks", [(0.4, 140), (0.8, 84), (3.0, 21), (1000.0, 1)])
def test_processor_gives_same_profiles_for_different_chunk_sizes(
    tmp_path: Path, mb_per_worker: float, n_chunks: int
) -> None:
    rng = np.random.default_rng(seed=0)
    tilt_series = rng.normal(loc=100, scale=10, size=(7, 251, 503)).astype(np.float32)
    tilt_series[rng.random(tilt_series.shape) < 0.01] = np.nan
    tilt_series[rng.random(tilt_series.shape) < 0.01] = np.inf
    tilt_series[:, :, 5] = np.nan  # a column without any finite pixel
    write_mrc_stack(tmp_path / "tilt.st", tilt_series)

    config = ProcessingConfig(mb_per_worker=mb_per_worker)
    specs = _compute_memory_chunk_specs(
        tmp_path / "tilt.st", "AYX", tilt_series.shape, tilt_series.dtype, _task_budget_mb(config), config.slice_size
    )
    assert len(specs or [None]) == n_chunks, ("unexpected number of chunks", mb_per_worker, specs)

    df, _ = build_records_df([tmp_path], loader=MrcLoader(), processors=[AxisProfileProcessor()], config=config)
    global_row = df.filter(pl.col("obs_level") == 0).row(0, named=True)

    finite = np.isfinite(tilt_series)
    summed = np.where(finite, tilt_series, 0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        full_x = (summed.sum(axis=(0, 1)) / finite.sum(axis=(0, 1))).astype(np.float32)
        full_y = (summed.sum(axis=(0, 2)) / finite.sum(axis=(0, 2))).astype(np.float32)
    assert np.isnan(full_x[5]), "test setup: column 5 should have no finite pixel"

    # same result for every chunk size: the simplification of the profile computed in one go
    for axis, full_profile in (("X", full_x), ("Y", full_y)):
        values_column, index_column, median_column = STORED_COLUMNS[axis]
        expected_index, expected_values = simplify_curve_to_n_points(full_profile, SIMPLIFIED_CURVE_POINTS)
        assert list(global_row[index_column]) == list(expected_index), (axis, mb_per_worker)
        assert global_row[values_column] == pytest.approx(expected_values, rel=1e-5, nan_ok=True), axis
        assert global_row[median_column] == pytest.approx(np.nanmedian(full_profile), rel=1e-5), axis
