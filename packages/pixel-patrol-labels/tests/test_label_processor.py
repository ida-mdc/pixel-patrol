"""Tests for the label processor - run_chunk and get_aggregation."""

import numpy as np
import pytest
import dask.array as da

from pixel_patrol_base.core.processing_config import ProcessingConfig
from pixel_patrol_base.core.project import _filter_processors
from pixel_patrol_base.core.record import record_from
from pixel_patrol_base.plugin_registry import discover_processor_plugins
from pixel_patrol_labels.plugins.processors.label_processor import (
    LabelProcessor,
)


@pytest.fixture
def proc():
    return LabelProcessor()


def _make_record(arr, dim_order="YX"):
    return record_from(arr, {"dim_order": dim_order}, kind="label")


# ---------------------------------------------------------------------------
# Output keys
# ---------------------------------------------------------------------------


def test_label_processor_keys(proc):
    data = np.array([[0, 1], [1, 2]], dtype=np.uint8)
    record = _make_record(data)
    row = proc.run_chunk(record)

    assert set(row.keys()) == {
        "label_count",
        "label_ids",
        "label_areas",
        "label_min_size",
        "label_min_size_id",
        "label_max_size",
        "label_max_size_id",
        "label_mean_size",
        "label_median_size",
        "label_size_std",
    }

# ---------------------------------------------------------------------------
# Metric values
# ---------------------------------------------------------------------------

def test_label_metric_values(proc):
    data = np.array([
        [0, 0, 0, 0],
        [0, 2, 2, 5],
        [0, 2, 5, 5],
    ], dtype=np.uint8)

    record = _make_record(data)
    row = proc.run_chunk(record)

    assert row["label_count"] == 3

    np.testing.assert_array_equal(row["label_ids"], [0, 2, 5])
    np.testing.assert_array_equal(row["label_areas"], [6, 3, 3])

    assert row["label_min_size"] == 3
    assert row["label_min_size_id"] == 2

    assert row["label_max_size"] == 6
    assert row["label_max_size_id"] == 0

    assert row["label_mean_size"] == pytest.approx(4.0)
    assert row["label_median_size"] == pytest.approx(3.0)
    assert row["label_size_std"] == pytest.approx(np.sqrt(2))


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_single_label(proc):
    data = np.full((4, 4), 5, dtype=np.uint8)
    row = proc.run_chunk(_make_record(data))

    assert row["label_count"] == 1

    np.testing.assert_array_equal(row["label_ids"], [5])
    np.testing.assert_array_equal(row["label_areas"], [16])

    assert row["label_min_size"] == 16
    assert row["label_max_size"] == 16
    assert row["label_min_size_id"] == 5
    assert row["label_max_size_id"] == 5
    assert row["label_mean_size"] == pytest.approx(16.0)
    assert row["label_median_size"] == pytest.approx(16.0)
    assert row["label_size_std"] == pytest.approx(0.0)


def test_zero_only_mask(proc):
    data = np.zeros((4, 4), dtype=np.uint8)
    row = proc.run_chunk(_make_record(data))

    assert row["label_count"] == 1
    np.testing.assert_array_equal(row["label_ids"], [0])
    np.testing.assert_array_equal(row["label_areas"], [16])


def test_equal_label_sizes(proc):
    data = np.array([[5, 2], [2, 5]], dtype=np.uint8)
    row = proc.run_chunk(_make_record(data))

    assert row["label_min_size"] == 2
    assert row["label_max_size"] == 2
    assert row["label_min_size_id"] == 2
    assert row["label_max_size_id"] == 2
    assert row["label_size_std"] == pytest.approx(0.0)


def test_negative_label_ids(proc):
    data = np.array([[-5, 0], [-5, 2]], dtype=np.int16)
    row = proc.run_chunk(_make_record(data))

    assert row["label_count"] == 3
    np.testing.assert_array_equal(row["label_ids"], [-5, 0, 2])
    np.testing.assert_array_equal(row["label_areas"], [2, 1, 1])


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_float_mask_rejected(proc, dtype):
    data = np.array([[0, 1], [1, 2]], dtype=dtype)

    with pytest.raises(ValueError, match="Label masks must contain integer IDs"):
        proc.run_chunk(_make_record(data))

def test_empty_mask(proc):
    data = np.empty((0, 0), dtype=np.uint8)
    row = proc.run_chunk(_make_record(data))

    assert row == {}


def test_large_label_ids(proc):
    data = np.array([
        [0, 2**53 + 1],
        [2**53 + 1, 2**53 + 2],
    ], dtype=np.int64)

    row = proc.run_chunk(_make_record(data))

    assert row["label_count"] == 3

    np.testing.assert_array_equal(
        row["label_ids"], [0, 2**53 + 1, 2**53 + 2]
    )
    np.testing.assert_array_equal(row["label_areas"], [1, 2, 1])

    assert row["label_max_size_id"] == 2**53 + 1


# ---------------------------------------------------------------------------
# Data types and dimensions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
])
def test_integer_dtypes(proc, dtype):
    data = np.array([[0, 1], [1, 2]], dtype=dtype)
    row = proc.run_chunk(_make_record(data))

    assert row["label_count"] == 3
    np.testing.assert_array_equal(row["label_ids"], [0, 1, 2])
    np.testing.assert_array_equal(row["label_areas"], [1, 2, 1])


def test_3d_label_mask(proc):
    data = np.array([
        [[0, 1], [1, 2]],
        [[0, 1], [2, 2]],
    ], dtype=np.uint16)

    row = proc.run_chunk(_make_record(data, "ZYX"))

    assert row["label_count"] == 3
    np.testing.assert_array_equal(row["label_ids"], [0, 1, 2])
    np.testing.assert_array_equal(row["label_areas"], [2, 3, 3])

    assert sum(row["label_areas"]) == 8


def test_dask_array_gives_same_result_as_numpy(proc):
    np_arr = np.array([
        [0, 1, 1, 2],
        [0, 1, 2, 2],
    ], dtype=np.uint16)

    dask_arr = da.from_array(np_arr, chunks=(1, 2))

    np_row = proc.run_chunk(_make_record(np_arr))
    dask_row = proc.run_chunk(_make_record(dask_arr))

    assert np_row.keys() == dask_row.keys()

    for key in np_row:
        np.testing.assert_array_equal(np_row[key], dask_row[key])


# ---------------------------------------------------------------------------
# RGB-encoded masks
# ---------------------------------------------------------------------------

def test_rgb_mask_encoded_as_hex_color_ids(proc):
    data = np.array([
        [[0, 0, 0], [120, 200, 20]],
        [[120, 200, 20], [120, 200, 20]],
    ], dtype=np.uint8)

    row = proc.run_chunk(_make_record(data, "YXS"))

    assert row["label_count"] == 2
    np.testing.assert_array_equal(row["label_ids"], [0, 0x78C814])
    np.testing.assert_array_equal(row["label_areas"], [1, 3])


def test_rgb_3d_mask(proc):
    data = np.zeros((2, 2, 2, 3), dtype=np.uint8)
    data[1] = [64, 0, 128]

    row = proc.run_chunk(_make_record(data, "ZYXS"))

    assert row["label_count"] == 2
    np.testing.assert_array_equal(row["label_ids"], [0, 0x400080])
    np.testing.assert_array_equal(row["label_areas"], [4, 4])


@pytest.mark.parametrize("samples", [2, 4])
def test_non_rgb_sample_axis_rejected(proc, samples):
    data = np.zeros((2, 2, samples), dtype=np.uint8)

    with pytest.raises(ValueError, match="must be RGB"):
        proc.run_chunk(_make_record(data, "YXS"))


def test_rgb_mask_non_uint8_rejected(proc):
    data = np.zeros((2, 2, 3), dtype=np.uint16)

    with pytest.raises(ValueError, match="must be uint8"):
        proc.run_chunk(_make_record(data, "YXS"))


# ---------------------------------------------------------------------------
# get_aggregation
# ---------------------------------------------------------------------------

def test_get_aggregation_callable_for_own_columns(proc):
    for name in proc.OUTPUT_SCHEMA:
        assert callable(proc.get_aggregation(name)), f"expected callable for {name}"


def test_get_aggregation_none_for_unknown(proc):
    assert proc.get_aggregation("no_such_column") is None


def test_single_chunk_aggregation(proc):
    data = np.array([[0, 1], [1, 2]], dtype=np.uint8)
    row = proc.run_chunk(_make_record(data))

    for name in proc.OUTPUT_SCHEMA:
        fn = proc.get_aggregation(name)
        result = fn([row], ())

        np.testing.assert_array_equal(result, row[name])


def test_empty_aggregation_returns_none(proc):
    for name in proc.OUTPUT_SCHEMA:
        fn = proc.get_aggregation(name)

        assert fn([], ()) is None


def test_multiple_chunks_aggregation_not_supported(proc):
    data = np.array([[0, 1], [1, 2]], dtype=np.uint8)
    row = proc.run_chunk(_make_record(data))

    for name in proc.OUTPUT_SCHEMA:
        fn = proc.get_aggregation(name)

        with pytest.raises(
            NotImplementedError,
            match="Aggregation across multiple label chunks is not supported yet",
        ):
            fn([row, row], ())


# ---------------------------------------------------------------------------
# Processor selection
# ---------------------------------------------------------------------------


def test_label_processor_included_in_intensity_mode_raises():
    config = ProcessingConfig(record_kind="intensity", processors_included={LabelProcessor.NAME})

    with pytest.raises(ValueError, match="not compatible with record kind"):
        _filter_processors(discover_processor_plugins(), config)