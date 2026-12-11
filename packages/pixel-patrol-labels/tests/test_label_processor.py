import dask.array as da
import numpy as np
import pytest

from pixel_patrol_base.core.contracts import ChunkKind
from pixel_patrol_base.core.processing_config import ProcessingConfig
from pixel_patrol_base.core.project import _filter_processors
from pixel_patrol_base.core.record import record_from
from pixel_patrol_base.plugin_registry import discover_processor_plugins
from pixel_patrol_labels.plugins.processors.label_processor import LabelProcessor


@pytest.fixture
def proc() -> LabelProcessor:
    return LabelProcessor()


def _run(proc, data, dim_order: str = "YX") -> dict:
    return proc.run_chunk(record_from(data, {"dim_order": dim_order}, kind="label"))


# ---------------------------------------------------------------------------
# Processor contract
# ---------------------------------------------------------------------------

def test_chunk_kind(proc):
    assert proc.CHUNK_KIND is ChunkKind.MEMORY


def test_output_keys_match_schema(proc):
    row = _run(proc, np.array([[0, 1], [1, 2]], dtype=np.uint8))
    assert set(row) == set(proc.OUTPUT_SCHEMA)


def test_included_in_intensity_mode_raises():
    config = ProcessingConfig(record_kind="intensity", processors_included={LabelProcessor.NAME})
    with pytest.raises(ValueError, match="not compatible with record kind"):
        _filter_processors(discover_processor_plugins(), config)


# ---------------------------------------------------------------------------
# Metric values
# ---------------------------------------------------------------------------

def test_metric_values(proc):
    data = np.array([
        [0, 0, 0, 0],
        [0, 2, 2, 5],
        [0, 2, 5, 5],
    ], dtype=np.uint8)
    row = _run(proc, data)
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
    row = _run(proc, np.full((4, 4), 5, dtype=np.uint8))
    assert row["label_count"] == 1
    np.testing.assert_array_equal(row["label_ids"], [5])
    np.testing.assert_array_equal(row["label_areas"], [16])
    assert row["label_min_size"] == row["label_max_size"] == 16
    assert row["label_min_size_id"] == row["label_max_size_id"] == 5
    assert row["label_mean_size"] == pytest.approx(16.0)
    assert row["label_median_size"] == pytest.approx(16.0)
    assert row["label_size_std"] == pytest.approx(0.0)


def test_zero_only_mask(proc):
    row = _run(proc, np.zeros((4, 4), dtype=np.uint8))
    assert row["label_count"] == 1
    np.testing.assert_array_equal(row["label_ids"], [0])
    np.testing.assert_array_equal(row["label_areas"], [16])


def test_equal_label_sizes(proc):
    row = _run(proc, np.array([[5, 2], [2, 5]], dtype=np.uint8))
    assert row["label_min_size"] == row["label_max_size"] == 2
    assert row["label_min_size_id"] == row["label_max_size_id"] == 2
    assert row["label_size_std"] == pytest.approx(0.0)


def test_negative_label_ids(proc):
    row = _run(proc, np.array([[-5, 0], [-5, 2]], dtype=np.int16))
    assert row["label_count"] == 3
    np.testing.assert_array_equal(row["label_ids"], [-5, 0, 2])
    np.testing.assert_array_equal(row["label_areas"], [2, 1, 1])


def test_large_label_ids(proc):
    big = 2**53 + 1
    row = _run(proc, np.array([[0, big], [big, big + 1]], dtype=np.int64))
    assert row["label_count"] == 3
    np.testing.assert_array_equal(row["label_ids"], [0, big, big + 1])
    np.testing.assert_array_equal(row["label_areas"], [1, 2, 1])
    assert row["label_max_size_id"] == big


def test_empty_mask(proc):
    assert _run(proc, np.empty((0, 0), dtype=np.uint8)) == {}


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_float_mask_rejected(proc, dtype):
    with pytest.raises(ValueError, match="Label masks must contain integer IDs"):
        _run(proc, np.array([[0, 1], [1, 2]], dtype=dtype))


# ---------------------------------------------------------------------------
# Data types and dimensions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [
    np.uint8, np.uint16, np.uint32, np.uint64,
    np.int8, np.int16, np.int32, np.int64,
])
def test_integer_dtypes(proc, dtype):
    row = _run(proc, np.array([[0, 1], [1, 2]], dtype=dtype))
    assert row["label_count"] == 3
    np.testing.assert_array_equal(row["label_ids"], [0, 1, 2])
    np.testing.assert_array_equal(row["label_areas"], [1, 2, 1])


def test_3d_label_mask(proc):
    data = np.array([
        [[0, 1], [1, 2]],
        [[0, 1], [2, 2]],
    ], dtype=np.uint16)
    row = _run(proc, data, "ZYX")
    assert row["label_count"] == 3
    np.testing.assert_array_equal(row["label_ids"], [0, 1, 2])
    np.testing.assert_array_equal(row["label_areas"], [2, 3, 3])


def test_dask_array_input(proc):
    data = np.array([[0, 1, 1, 2], [0, 1, 2, 2]], dtype=np.uint16)
    np_row = _run(proc, data)
    dask_row = _run(proc, da.from_array(data, chunks=(1, 2)))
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
    row = _run(proc, data, "YXS")
    assert row["label_count"] == 2
    np.testing.assert_array_equal(row["label_ids"], [0, 0x78C814])
    np.testing.assert_array_equal(row["label_areas"], [1, 3])


def test_rgb_3d_mask(proc):
    data = np.zeros((2, 2, 2, 3), dtype=np.uint8)
    data[1] = [64, 0, 128]
    row = _run(proc, data, "ZYXS")
    assert row["label_count"] == 2
    np.testing.assert_array_equal(row["label_ids"], [0, 0x400080])
    np.testing.assert_array_equal(row["label_areas"], [4, 4])


@pytest.mark.parametrize("samples", [2, 4])
def test_non_rgb_sample_axis_rejected(proc, samples):
    with pytest.raises(ValueError, match="must be RGB"):
        _run(proc, np.zeros((2, 2, samples), dtype=np.uint8), "YXS")


def test_rgb_mask_non_uint8_rejected(proc):
    with pytest.raises(ValueError, match="must be uint8"):
        _run(proc, np.zeros((2, 2, 3), dtype=np.uint16), "YXS")


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def test_get_aggregation_callable_for_own_columns(proc):
    for name in proc.OUTPUT_SCHEMA:
        assert callable(proc.get_aggregation(name)), f"Missing aggregation: {name}"


def test_get_aggregation_none_for_unknown(proc):
    assert proc.get_aggregation("no_such_column") is None


def test_single_chunk_aggregation(proc):
    row = _run(proc, np.array([[0, 1], [1, 2]], dtype=np.uint8))
    for name in proc.OUTPUT_SCHEMA:
        np.testing.assert_array_equal(proc.get_aggregation(name)([row], ()), row[name])


def test_empty_aggregation_returns_none(proc):
    for name in proc.OUTPUT_SCHEMA:
        assert proc.get_aggregation(name)([], ()) is None


def test_multiple_chunks_aggregation_rejected(proc):
    row = _run(proc, np.array([[0, 1], [1, 2]], dtype=np.uint8))
    for name in proc.OUTPUT_SCHEMA:
        with pytest.raises(ValueError, match="--mb-per-worker"):
            proc.get_aggregation(name)([row, row], ())
