"""Unit tests for _run_record: metadata stamping and processor-failure isolation.

Uses REAL processor classes (not mocks) with run_chunk monkeypatched to raise, so the
failure-isolation tests exercise the actual per-processor try/except in
_process_memory_chunk (processing.py) and the actual _rollup emit-even-if-empty
behavior, not a hand-built stand-in.
"""
from __future__ import annotations

import numpy as np
import pytest

from pixel_patrol_base.core.processing import _WarningSummary, _rollup, _run_record
from pixel_patrol_base.core.processing_config import ProcessingConfig
from pixel_patrol_base.core.record import record_from
from pixel_patrol_base.plugins.processors.raster_processor import BasicMetricsProcessor, HistogramProcessor
from pixel_patrol_base.plugins.processors.thumbnail_processor import ThumbnailProcessor
from _processing_mocks import MockLeafProcessor, MockMemoryProcessor

PROCESSORS = [BasicMetricsProcessor(), HistogramProcessor(), ThumbnailProcessor()]


def _raise(self, record):
    raise RuntimeError(f"{type(self).__name__} exploded")


def _real_record(shape=(64, 64), dim_order="YX"):
    arr = np.random.randint(0, 255, size=shape, dtype=np.uint16)
    return record_from(arr, {"dim_order": dim_order}, kind="intensity")


def test_full_shape_reflects_the_unsliced_record_not_the_chunk():
    seen_meta = {}

    class SpyProcessor(MockMemoryProcessor):
        def run_chunk(self, record):
            seen_meta.update(record.meta)
            return {}

    record = _real_record(shape=(6, 20, 20), dim_order="ZYX")
    data   = record.data[0:2]  # a chunk covering only Z=[0,2) of the full Z=6
    result = _run_record(record, data, (0, 0, 0), file_index=0, child_id=None,
                         processors=[SpyProcessor("spy", {})], config=ProcessingConfig(),
                         file_path="mock")

    assert seen_meta["full_shape"] == (6, 20, 20)
    assert result.image_meta.get("full_shape") is None  # never leaks into obs rows


def test_processors_succeed_sanity_check():
    """Baseline: confirms the record/processors are wired correctly before we break them."""
    record = _real_record()
    result = _run_record(record, record.data, (0, 0), 0, None, PROCESSORS, ProcessingConfig(), "/data/x.tif")

    assert result.leaf_rows, "expected leaf rows when processors succeed"
    assert result.chunk_rows, "expected chunk rows (thumbnail) when processors succeed"


def test_all_processors_raising_still_produces_metadata_row(monkeypatch):
    monkeypatch.setattr(BasicMetricsProcessor, "run_chunk", _raise)
    monkeypatch.setattr(HistogramProcessor, "run_chunk", _raise)
    monkeypatch.setattr(ThumbnailProcessor, "run_chunk", _raise)

    record = _real_record()
    result = _run_record(record, record.data, (0, 0), 0, None, PROCESSORS, ProcessingConfig(), "/data/x.tif")

    assert result.leaf_rows == []
    assert result.chunk_rows == {}
    assert result.image_meta.get("size_Y") == 64
    assert result.image_meta.get("size_X") == 64
    assert result.image_meta.get("dtype") == "uint16"

    obs_rows = _rollup([result], PROCESSORS, ProcessingConfig().slice_size)
    assert len(obs_rows) == 1
    row = obs_rows[0]
    assert row["num_pixels"] == 0
    assert row["size_Y"] == 64 and row["size_X"] == 64
    for metric_col in ("mean_intensity", "min_intensity", "max_intensity", "thumbnail"):
        assert metric_col not in row


def test_one_processor_raising_leaves_the_others_output_intact(monkeypatch):
    monkeypatch.setattr(HistogramProcessor, "run_chunk", _raise)

    record = _real_record()
    result = _run_record(record, record.data, (0, 0), 0, None, PROCESSORS, ProcessingConfig(), "/data/x.tif")

    assert result.leaf_rows, "BasicMetricsProcessor should still have produced a leaf row"
    assert "min_intensity" in result.leaf_rows[0]
    assert "histogram_min" not in result.leaf_rows[0]  # the raising processor contributed nothing
    assert result.chunk_rows, "ThumbnailProcessor (memory-kind) is unaffected by the leaf-kind failure"

    obs_rows = _rollup([result], PROCESSORS, ProcessingConfig().slice_size)
    assert len(obs_rows) == 1
    assert obs_rows[0]["num_pixels"] == 4096
    assert "min_intensity" in obs_rows[0]
    assert "histogram_min" not in obs_rows[0]


def test_downstream_processor_receives_upstream_features():
    seen = {}

    class Upstream(MockLeafProcessor):
        def run_chunk(self, record):
            return {"upstream_val": 42}

    class Downstream(MockLeafProcessor):
        REQUIRED_PROCESSORS = ("up",)

        def run_chunk(self, record):
            seen.update(record.features)
            record.features["upstream_val"] = -1  # mutating copy must not alter leaf_row
            return {"downstream_val": seen["upstream_val"] * 2}

    record = _real_record(shape=(8, 8), dim_order="YX")
    procs = [Upstream("up", {"upstream_val": int}), Downstream("down", {"downstream_val": int})]
    result = _run_record(record, record.data, (0, 0), 0, None, procs, ProcessingConfig(), "/data/x.tif")

    assert seen["upstream_val"] == 42
    assert result.leaf_rows[0]["upstream_val"] == 42
    assert result.leaf_rows[0]["downstream_val"] == 84
    assert result.warnings == {}


def test_processor_only_sees_declared_dependency_features():
    """record.features exposes only direct REQUIRED_PROCESSORS outputs, not undeclared earlier processors."""
    seen: dict[str, dict] = {}

    class A(MockLeafProcessor):
        def run_chunk(self, record):
            seen["a"] = dict(record.features)
            return {"a_val": 1}

    class B(MockLeafProcessor):
        REQUIRED_PROCESSORS = ("a",)

        def run_chunk(self, record):
            seen["b"] = dict(record.features)
            return {"b_val": 2}

    class C(MockLeafProcessor):
        REQUIRED_PROCESSORS = ("b",)

        def run_chunk(self, record):
            seen["c"] = dict(record.features)
            return {"c_val": 3}

    class Independent(MockLeafProcessor):
        def run_chunk(self, record):
            seen["ind"] = dict(record.features)
            return {"ind_val": 4}

    record = _real_record(shape=(8, 8), dim_order="YX")
    procs = [
        A("a", {"a_val": int}),
        B("b", {"b_val": int}),
        C("c", {"c_val": int}),
        Independent("ind", {"ind_val": int}),
    ]
    _run_record(record, record.data, (0, 0), 0, None, procs, ProcessingConfig(), "/data/x.tif")

    assert seen["a"] == {}
    assert seen["b"] == {"a_val": 1}
    assert seen["c"] == {"b_val": 2}        # does not leak undeclared grandparent A
    assert seen["ind"] == {}                # does not leak any earlier processor


@pytest.mark.parametrize("up_fn,expect_fail_warn", [
    (_raise, True),
    (lambda self, record: {}, False),
], ids=["upstream_raises", "upstream_empty"])
def test_downstream_skipped_when_upstream_produces_no_output(up_fn, expect_fail_warn):
    called = []

    class Upstream(MockLeafProcessor):
        run_chunk = up_fn

    class Downstream(MockLeafProcessor):
        REQUIRED_PROCESSORS = ("up",)

        def run_chunk(self, record):
            called.append(True)
            return {"downstream_val": 1}

    record = _real_record(shape=(2, 8, 8), dim_order="ZYX")  # 2 leaf blocks (Z=0, Z=1)
    procs = [Upstream("up", {"upstream_val": int}), Downstream("down", {"downstream_val": int})]
    result = _run_record(record, record.data, (0, 0, 0), 0, None, procs, ProcessingConfig(), "/data/x.tif")

    assert not called
    assert result.warnings["Processor 'down' skipped: dependency 'up' produced no output"] == (2, "")
    fail_key = "Processor 'up' failed on leaf chunk (RuntimeError)"
    if expect_fail_warn:
        assert result.warnings[fail_key] == (2, "Upstream exploded")
    else:
        assert fail_key not in result.warnings


def test_varying_exception_messages_merge_under_single_warning_key(caplog):
    """Per-chunk varying messages (e.g. shapes/indices) merge under one key and keep the first sample."""
    calls = 0

    class Flaky(MockLeafProcessor):
        def run_chunk(self, record):
            nonlocal calls
            calls += 1
            raise ValueError(f"bad chunk #{calls}")

    record = _real_record(shape=(3, 8, 8), dim_order="ZYX")  # 3 leaf blocks
    with caplog.at_level("DEBUG", logger="pixel_patrol_base.core.processing"):
        result = _run_record(record, record.data, (0, 0, 0), 0, None,
                             [Flaky("flaky", {})], ProcessingConfig(), "/data/x.tif")

    key = "Processor 'flaky' failed on leaf chunk (ValueError)"
    assert result.warnings == {key: (3, "bad chunk #1")}
    debug_records = [r for r in caplog.records if r.levelname == "DEBUG" and "flaky" in r.getMessage()]
    assert len(debug_records) == 3
    assert all(r.exc_info is not None for r in debug_records)


def test_warning_summary_formatting():
    summary = _WarningSummary()
    summary.add(2, 0, "/data/a.tif")
    summary.add(3, 0, "/data/a.tif")  # same file (e.g. second memory chunk or container sub-image)
    assert summary.format("oops") == "oops (5 chunk(s) in /data/a.tif)."

    summary.add(1, 1, "/data/b.tif")
    assert summary.format("oops") == "oops (6 chunk(s) across 2 file(s), e.g. /data/a.tif)."

    detailed = _WarningSummary()
    detailed.add(2, 0, "/data/a.tif", "bad chunk #1")
    detailed.add(1, 1, "/data/b.tif", "bad chunk #2")
    assert detailed.format("Processor 'p' failed on leaf chunk (ValueError)") == (
        "Processor 'p' failed on leaf chunk (ValueError): bad chunk #1 "
        "(3 chunk(s) across 2 file(s), e.g. /data/a.tif)."
    )
