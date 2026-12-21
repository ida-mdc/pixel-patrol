"""Tests for raster processors - run_chunk and get_aggregation."""

from dataclasses import replace
import warnings

import numpy as np
import pytest

from pixel_patrol_base.config import HISTOGRAM_BINS
from pixel_patrol_base.core.record import record_from
from pixel_patrol_base.plugins.processors.raster_image_processor import (
    QualityMetricsProcessor,
)
from pixel_patrol_base.plugins.processors.raster_processor import (
    BasicMetricsProcessor,
    HistogramProcessor,
    MetricNames,
    RasterMetricSpec,
    _weighted_mean_agg,
)


@pytest.fixture
def proc():
    return BasicMetricsProcessor()


@pytest.fixture
def hist_proc():
    return HistogramProcessor()


@pytest.fixture
def quality_proc():
    return QualityMetricsProcessor()


def _chunk(proc, np_arr, dim_order_str, origin=None):
    """Run a single chunk through a processor, replicating pipeline coordinate-stamping."""
    dim_order_upper = dim_order_str.upper()
    origin = origin or [0] * len(dim_order_upper)
    record = record_from(np_arr, {"dim_order": dim_order_upper})
    row = proc.run_chunk(record)
    # Stamp coordinates and shape info the same way the pipeline does.
    row.update({f"dim_{d.lower()}": origin[i] for i, d in enumerate(dim_order_upper)})
    row["num_pixels"] = int(np.prod(np_arr.shape))
    row.update({f"size_{d}": np_arr.shape[i] for i, d in enumerate(dim_order_upper)})
    return row


def _blurred(sharp):
    """Box-blur a 2-D float32 array 8 times to produce a heavily blurred version."""
    b = sharp.copy()
    for _ in range(8):
        b[1:-1, 1:-1] = (
            b[:-2, :-2] + b[:-2, 1:-1] + b[:-2, 2:] +
            b[1:-1, :-2] + b[1:-1, 1:-1] + b[1:-1, 2:] +
            b[2:, :-2]  + b[2:, 1:-1]  + b[2:, 2:]
        ) / 9.0
    return b


# ---------------------------------------------------------------------------
# Output keys
# ---------------------------------------------------------------------------

def test_basic_processor_keys(proc):
    row = _chunk(proc, np.arange(16, dtype=np.uint8).reshape(4, 4), "YX")
    for k in ("mean_intensity", "std_intensity", "min_intensity", "max_intensity", "finite_pixel_count", "nan_fraction"):
        assert k in row, f"Missing key: {k}"


def test_histogram_processor_keys(hist_proc):
    row = _chunk(hist_proc, np.arange(16, dtype=np.uint8).reshape(4, 4), "YX")
    for k in ("histogram_counts", "histogram_min", "histogram_max", "histogram_nan_count"):
        assert k in row, f"Missing key: {k}"


def test_quality_processor_keys(quality_proc):
    row = _chunk(quality_proc, np.arange(16, dtype=np.uint8).reshape(4, 4), "YX")
    keys = set(row.keys())
    assert {"laplacian_variance", "spectral_slope", "dark_clipping_fraction", "bright_clipping_fraction"} <= keys
    assert not keys & {"ringing_index", "jpeg_block_ratio", "estimated_noise_std", "min_value_pixel_fraction", "fraction_at_image_max", "noise_mad"}


# ---------------------------------------------------------------------------
# Metric values
# ---------------------------------------------------------------------------

def test_mean_std_min_max(proc):
    data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32)
    row = _chunk(proc, data, "YX")
    assert row["mean_intensity"] == pytest.approx(5.0, rel=1e-5)
    assert row["min_intensity"]  == pytest.approx(1.0, rel=1e-5)
    assert row["max_intensity"]  == pytest.approx(9.0, rel=1e-5)
    assert row["std_intensity"]  == pytest.approx(2.5819888, rel=1e-5)


@pytest.mark.parametrize("dtype,scale", [(np.float32, 1e20), (np.float16, 300)])
def test_std_extreme_magnitude_no_overflow(proc, dtype, scale):
    """Sum-of-squared-deviations can overflow a narrow float dtype even when the true std fits
    fine - std must be computed with enough precision to avoid a false inf."""
    rng = np.random.default_rng(0)
    data = (rng.standard_normal((16, 16)) * scale).astype(dtype)
    expected = float(np.std(data.astype(np.float64)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        row = _chunk(proc, data, "YX")
    assert row["std_intensity"] == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize(
    "dtype,max_abs,shape",
    [(np.float32, 9e18, (16, 16)),
     (np.float16, 100, (8, 8))])
def test_std_below_upcast_threshold_no_overflow(proc, dtype, max_abs, shape):
    """Values just below sqrt(dtype max)/2: every squared deviation fits the dtype, but their sum
    does not - an upcast decided by pixel magnitude alone misses this and std becomes inf."""
    rng = np.random.default_rng(0)
    data = rng.uniform(-max_abs, max_abs, shape).astype(dtype)
    expected = float(np.std(data.astype(np.float64)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        row = _chunk(proc, data, "YX")
    assert row["std_intensity"] == pytest.approx(expected, rel=1e-5)


def test_std_float16_all_ones(proc):
    """have many values might overflow the std accumulator"""
    data = np.ones((256, 256), np.float16)  # 256^2=65k > MAX_FLOAT16
    expected = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        row = _chunk(proc, data, "YX")
    assert row["std_intensity"] == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("dtype,value", [(np.float32, 9.97e36), (np.float16, 6e4)])
def test_mean_large_values_no_overflow(proc, dtype, value):
    """The sum of many large values overflows a narrow accumulator even when the mean fits."""
    data = np.full((64, 64), value, dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        row = _chunk(proc, data, "YX")
    assert row["mean_intensity"] == pytest.approx(float(dtype(value)), rel=1e-6)


def test_nan_excluded(proc):
    data = np.array([[0, 1, 2, 3, 4, np.nan]], dtype=np.float32)
    row = _chunk(proc, data, "YX")
    assert row["mean_intensity"]     == pytest.approx(2.0, rel=1e-5)
    assert row["finite_pixel_count"] == 5


def test_nan_fraction(proc):
    row = _chunk(proc, np.array([[0, 1, 2, 3, 4, np.nan]], dtype=np.float32), "YX")
    assert row["nan_fraction"] == pytest.approx(1 / 6)
    # Inf is not NaN: nan_fraction stays 0 while finite_pixel_count still drops it.
    row_inf = _chunk(proc, np.array([[0, 1, np.inf]], dtype=np.float32), "YX")
    assert row_inf["nan_fraction"] == 0.0
    assert row_inf["finite_pixel_count"] == 2
    # Integer dtypes can't hold NaN: always 0, no isnan() dtype error.
    row_int = _chunk(proc, np.arange(4, dtype=np.uint8).reshape(2, 2), "YX")
    assert row_int["nan_fraction"] == 0.0


@pytest.mark.parametrize("finite_counts,expected", [
    (None, 1.2),           # absent -> falls back to num_pixels (not unweighted 2.0)
    ((None, None), 1.2),   # explicit None -> falls back to num_pixels
    ((100, 900), 2.8),     # finite_pixel_count takes precedence over num_pixels
    ((0, 0), None),        # zero finite pixels -> does not fall back to num_pixels
])
def test_weighted_mean_agg(finite_counts, expected):
    """Weights by finite_pixel_count when present; falls back to num_pixels when absent."""
    spec = RasterMetricSpec(name="laplacian_variance", data_type=np.float32,
                            aggregate_rows=_weighted_mean_agg)
    rows = [
        {"laplacian_variance": 1.0, "num_pixels": 900},
        {"laplacian_variance": 3.0, "num_pixels": 100},
    ]
    if finite_counts is not None:
        for row, fc in zip(rows, finite_counts):
            row[MetricNames.FINITE_PIXEL_COUNT] = fc
    assert _weighted_mean_agg(spec, rows) == (None if expected is None else pytest.approx(expected))


def test_nan_fraction_aggregated_across_chunks(proc):
    """One chunk all-NaN, one chunk clean - aggregated fraction is pixel-count-weighted,
    not a plain average of per-chunk fractions."""
    nan_chunk = _chunk(proc, np.full((2, 2), np.nan, dtype=np.float32), "YX")
    real_chunk = _chunk(proc, np.ones((6, 2), dtype=np.float32), "YX")
    frac = proc.get_aggregation("nan_fraction")([nan_chunk, real_chunk], ())
    assert frac == pytest.approx(4 / 16)


def test_all_nan_chunk_no_warnings(proc, hist_proc, quality_proc):
    data = np.full((8, 8), np.nan, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        basic = _chunk(proc, data, "YX")
        hist = _chunk(hist_proc, data, "YX")
        quality = _chunk(quality_proc, data, "YX")
    for k in ("mean_intensity", "std_intensity", "min_intensity", "max_intensity"):
        assert np.isnan(basic[k])
    assert basic["finite_pixel_count"] == 0
    assert basic["nan_fraction"] == 1.0
    assert np.isnan(hist["histogram_min"])
    assert np.isnan(hist["histogram_max"])
    assert hist["histogram_nan_count"] == 64
    assert hist["histogram_counts"].sum() == 0
    for k in ("laplacian_variance", "spectral_slope", "dark_clipping_fraction", "bright_clipping_fraction"):
        assert np.isnan(quality[k])


def test_mixed_chunks_all_nan_chunk_ignored_in_aggregation(proc):
    """One memory chunk of an image is all-NaN, another has real data - aggregation
    across chunks must use the real data, not be poisoned by the all-NaN chunk."""
    nan_chunk = _chunk(proc, np.full((4, 4), np.nan, dtype=np.float32), "YX")
    real_chunk = _chunk(proc, np.array([[1, 2], [3, 4]], dtype=np.float32), "YX")
    assert proc.get_aggregation("min_intensity")([nan_chunk, real_chunk], ()) == pytest.approx(1.0)
    assert proc.get_aggregation("max_intensity")([nan_chunk, real_chunk], ()) == pytest.approx(4.0)
    assert proc.get_aggregation("mean_intensity")([nan_chunk, real_chunk], ()) == pytest.approx(2.5)


def test_inf_pixels_excluded_from_mean_and_std(proc):
    """Mean/std cover finite pixels only; min/max still show the Inf; all-Inf chunk is NaN."""
    clean = _chunk(proc, np.array([[10, 10, 10, 10]], dtype=np.float32), "YX")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inf_row = _chunk(proc, np.array([[20, 20, 20, np.inf]], dtype=np.float32), "YX")
        all_inf = _chunk(proc, np.array([[np.inf, -np.inf]], dtype=np.float32), "YX")
    assert inf_row["mean_intensity"] == pytest.approx(20.0)
    assert inf_row["std_intensity"] == pytest.approx(0.0)
    assert inf_row["max_intensity"] == np.inf
    assert np.isnan(all_inf["mean_intensity"]) and np.isnan(all_inf["std_intensity"])
    assert proc.get_aggregation("mean_intensity")([clean, inf_row], ()) == pytest.approx(100 / 7)


def test_inf_chunk_histogram_uses_finite_range(hist_proc):
    """Inf pixels must not give the histogram infinite bounds; finite pixels still bin correctly."""
    data = np.array([[0, 1, 2, 3, np.inf, -np.inf, np.nan, 4]], dtype=np.float32)
    clean = _chunk(hist_proc, np.array([[0, 1, 2, 3, 4]], dtype=np.float32), "YX")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inf_row = _chunk(hist_proc, data, "YX")
        merged = hist_proc.get_aggregation("histogram_counts")([inf_row, clean], ())
    assert (inf_row["histogram_min"], inf_row["histogram_max"]) == (0.0, 4.0)
    assert inf_row["histogram_counts"].sum() == 5
    assert inf_row["histogram_nan_count"] == 1
    assert merged.sum() == 10


def test_all_inf_chunk_histogram_empty(hist_proc):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        row = _chunk(hist_proc, np.array([[np.inf, -np.inf]], dtype=np.float32), "YX")
    assert np.isnan(row["histogram_min"]) and row["histogram_counts"].sum() == 0


def test_aggregate_histogram_all_nan_chunk_with_real_chunks(hist_proc):
    """An all-NaN chunk merged with real chunks must add nothing and raise no warnings."""
    nan_row = _chunk(hist_proc, np.full((2, 5), np.nan, dtype=np.float32), "YX")
    real_a = _chunk(hist_proc, np.array([[0, 1, 2, 3, 4]], dtype=np.float32), "YX")
    real_b = _chunk(hist_proc, np.array([[1, 2, 3, 4, 5]], dtype=np.float32), "YX")
    fn = hist_proc.get_aggregation("histogram_counts")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        merged = fn([nan_row, real_a, real_b], ())
    assert merged.sum() == 10


def test_multi_dim_chunk_reduces_over_all_dims(proc):
    """run_chunk reduces over all dims including leading ones."""
    data = np.array(
        [[[1.0, 2.0], [3.0, 4.0]], [[np.nan, np.nan], [np.nan, np.nan]]],
        dtype=np.float32,
    )
    row = _chunk(proc, data, "TYX")
    assert row["mean_intensity"] == pytest.approx(2.5, rel=1e-5)
    assert row["min_intensity"]  == pytest.approx(1.0, rel=1e-5)


def test_lowercase_dim_order(quality_proc):
    data = np.random.default_rng(0).integers(10, 200, (8, 8), dtype=np.uint8).astype(np.float32)
    row = _chunk(quality_proc, data, "yx")
    assert np.isfinite(row["laplacian_variance"])


# ---------------------------------------------------------------------------
# Origin / coordinates
# ---------------------------------------------------------------------------

def test_origin_embedded_in_row(proc):
    row = _chunk(proc, np.ones((8, 8), dtype=np.float32), "YX", origin=[256, 512])
    assert row["dim_y"] == 256
    assert row["dim_x"] == 512


def test_nonspatial_origin(proc):
    row = _chunk(proc, np.ones((1, 8, 8), dtype=np.float32), "TYX", origin=[3, 0, 0])
    assert row["dim_t"] == 3


# ---------------------------------------------------------------------------
# Histograms
# ---------------------------------------------------------------------------

def test_histogram_uint8_bins(hist_proc):
    data = np.array([[0, 128, 255], [50, 100, 200]], dtype=np.uint8)
    row = _chunk(hist_proc, data, "YX")
    counts = row["histogram_counts"]
    assert len(counts) == HISTOGRAM_BINS
    assert int(counts.sum()) == 6
    assert row["histogram_min"] == 0.0
    assert row["histogram_max"] == float(HISTOGRAM_BINS)
    for v in (0, 50, 100, 128, 200, 255):
        assert counts[v] == 1


def test_histogram_uint8_narrow_span_anchors_to_dtype(hist_proc):
    data = np.array([[10, 15, 20], [12, 18, 11]], dtype=np.uint8)
    row = _chunk(hist_proc, data, "YX")
    assert row["histogram_min"] == 0.0
    assert row["histogram_max"] == float(HISTOGRAM_BINS)
    for v in (10, 11, 12, 15, 18, 20):
        assert row["histogram_counts"][v] == 1


def test_histogram_uint16_narrow_span_stays_tight(hist_proc):
    data = np.array([[100, 110, 120], [105, 115, 101]], dtype=np.uint16)
    row = _chunk(hist_proc, data, "YX")
    assert row["histogram_min"] == 100.0
    assert row["histogram_max"] == 100.0 + HISTOGRAM_BINS


def test_histogram_int_wide_span_keeps_true_range(hist_proc):
    data = np.arange(HISTOGRAM_BINS * 4, dtype=np.uint16).reshape(2, -1)
    row = _chunk(hist_proc, data, "YX")
    assert row["histogram_min"] == 0.0
    assert row["histogram_max"] == float(HISTOGRAM_BINS * 4 - 1)


def test_histogram_nan_count(hist_proc):
    data = np.array([[0.0, 1.0, 2.0, 1.0], [np.nan, np.nan, np.nan, 255.0]], dtype=np.float32)
    assert _chunk(hist_proc, data, "YX")["histogram_nan_count"] == 3


# ---------------------------------------------------------------------------
# laplacian_variance
# ---------------------------------------------------------------------------

def test_laplacian_variance_finite(quality_proc):
    data = np.linspace(0, 1, 40 * 40, dtype=np.float32).reshape(40, 40)
    assert np.isfinite(_chunk(quality_proc, data, "YX")["laplacian_variance"])


def test_laplacian_variance_sharper_scores_higher(quality_proc):
    rng = np.random.default_rng(42)
    sharp = rng.integers(0, 256, (32, 32), dtype=np.uint8).astype(np.float32)
    row_sharp   = _chunk(quality_proc, sharp,          "YX")
    row_blurred = _chunk(quality_proc, _blurred(sharp), "YX")
    assert row_sharp["laplacian_variance"] > row_blurred["laplacian_variance"]


def test_laplacian_variance_small_image_returns_nan(quality_proc):
    row = _chunk(quality_proc, np.ones((2, 2), dtype=np.float32), "YX")
    assert np.isnan(row.get("laplacian_variance", np.nan))


@pytest.mark.parametrize("dtype,val", [(np.uint8, 255), (np.float64, 1e200)])
def test_laplacian_variance_flat_image_scores_zero(quality_proc, dtype, val):
    data = np.full((8, 8), val, dtype=dtype)
    assert _chunk(quality_proc, data, "YX")["laplacian_variance"] == pytest.approx(0.0, abs=1e-6)


def test_laplacian_variance_tiled_matches_full_plane(quality_proc):
    """Multi-tile image (>512x512, non-multiple of tile size) must match exact full-plane float64 variance."""
    rng = np.random.default_rng(11)
    data = rng.integers(0, 65535, (600, 700), dtype=np.uint16)
    f = data.astype(np.float64)
    lap = f[1:-1, :-2] + f[1:-1, 2:] + f[:-2, 1:-1] + f[2:, 1:-1] - 4.0 * f[1:-1, 1:-1]
    expected = float(np.var(lap))
    row = _chunk(quality_proc, data, "YX")
    assert row["laplacian_variance"] == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("dtype,scale", [(np.float32, 1e18), (np.float32, 1e20), (np.float16, 300)])
def test_laplacian_variance_large_values_no_overflow(quality_proc, dtype, scale):
    """Large float values must not overflow internal float32 squaring (#349)."""
    rng = np.random.default_rng(12)
    data = (rng.standard_normal((64, 64)) * scale).astype(dtype)
    f = data.astype(np.float64)
    lap = f[1:-1, :-2] + f[1:-1, 2:] + f[:-2, 1:-1] + f[2:, 1:-1] - 4.0 * f[1:-1, 1:-1]
    expected = float(np.var(lap))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        row = _chunk(quality_proc, data, "YX")
    assert np.isfinite(row["laplacian_variance"])
    assert row["laplacian_variance"] == pytest.approx(expected, rel=1e-6)


def test_quality_metrics_inf_pixels_excluded(quality_proc):
    """Scattered Inf pixels must not poison laplacian_variance or spectral_slope; all-Inf returns NaN."""
    rng = np.random.default_rng(13)
    data = rng.standard_normal((64, 64)).astype(np.float32) * 50.0 + 100.0
    data[10, 10] = np.inf
    data[20, 20] = -np.inf
    all_inf = np.full((64, 64), np.inf, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        row = _chunk(quality_proc, data, "YX")
        row_inf = _chunk(quality_proc, all_inf, "YX")
    assert np.isfinite(row["laplacian_variance"])
    assert np.isfinite(row["spectral_slope"])
    assert np.isnan(row_inf["laplacian_variance"])
    assert np.isnan(row_inf["spectral_slope"])


# ---------------------------------------------------------------------------
# spectral_slope
# ---------------------------------------------------------------------------

def test_spectral_slope_finite(quality_proc):
    data = np.random.default_rng(0).integers(10, 200, (64, 64), dtype=np.uint8).astype(np.float32)
    assert np.isfinite(_chunk(quality_proc, data, "YX")["spectral_slope"])


def test_spectral_slope_small_image_returns_nan(quality_proc):
    row = _chunk(quality_proc, np.ones((16, 16), dtype=np.float32), "YX")
    assert np.isnan(row.get("spectral_slope", np.nan))


def test_spectral_slope_blur_steepens(quality_proc):
    # Blur concentrates power at low frequencies -> more negative slope.
    rng = np.random.default_rng(3)
    sharp = rng.integers(0, 256, (64, 64), dtype=np.uint8).astype(np.float32)
    row_s = _chunk(quality_proc, sharp,          "YX")
    row_b = _chunk(quality_proc, _blurred(sharp), "YX")
    assert row_b["spectral_slope"] < row_s["spectral_slope"]


def test_spectral_slope_negative_for_natural_content(quality_proc):
    # Natural images have 1/f^alpha spectra with alpha > 0, so slope is negative.
    rng = np.random.default_rng(5)
    data = rng.integers(0, 256, (64, 64), dtype=np.uint8).astype(np.float32)
    # Even random noise has slope close to 0 (white), so blur it slightly to
    # get a realistic image-like spectrum that's clearly negative.
    blurred = _blurred(data)
    assert _chunk(quality_proc, blurred, "YX")["spectral_slope"] < 0


@pytest.mark.parametrize("dtype,scale,offset", [
    (np.float32, 1e20, 0.0),
    (np.float32, 1e35, 1e36),
    (np.float64, 1e200, 0.0),
    (np.float64, 1.0, 1e5),
    (np.float32, 1.0, 100.0),
])
def test_spectral_slope_scale_and_offset_invariant_no_overflow(quality_proc, dtype, scale, offset):
    """spectral_slope is invariant to affine intensity scaling/DC offset and must not overflow (#349)."""
    rng = np.random.default_rng(14)
    base = _blurred(rng.standard_normal((64, 64)).astype(np.float64))
    ref = _chunk(quality_proc, base.astype(np.float32), "YX")["spectral_slope"]
    scaled = (base * scale + offset).astype(dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = _chunk(quality_proc, scaled, "YX")["spectral_slope"]
    assert np.isfinite(got)
    assert got == pytest.approx(ref, rel=1e-2)


def test_spectral_slope_recovers_known_power_law_across_tiles(quality_proc):
    """Multi-tile Welch PSD + radial binning recovers a synthetic 1/f^3 slope accurately."""
    h, w = 800, 900
    rng = np.random.default_rng(15)
    F = np.fft.rfft2(rng.standard_normal((h, w)))
    r = np.sqrt(np.fft.fftfreq(h)[:, None] ** 2 + np.fft.rfftfreq(w)[None, :] ** 2)
    r[0, 0] = 1.0
    F *= r ** (-3.0 / 2.0)
    F[0, 0] = 0.0
    img = (np.fft.irfft2(F, s=(h, w)) * 50.0 + 1000.0).astype(np.float32)
    slope = _chunk(quality_proc, img, "YX")["spectral_slope"]
    assert slope == pytest.approx(-3.0, abs=0.15)


def test_quality_processor_bounded_memory(quality_proc):
    """Peak working memory of raster-quality must stay bounded even on large uint8 planes (#341)."""
    import tracemalloc
    rng = np.random.default_rng(16)
    # 3072x3072 uint8 = 9 MB; old implementation allocated ~500 MB (>50x).
    data = rng.integers(0, 256, (3072, 3072), dtype=np.uint8)
    rec = record_from(data, {"dim_order": "YX"})
    # Warm up LRU grid cache before measuring per-call working memory.
    quality_proc.run_chunk(rec)
    tracemalloc.start()
    try:
        row = quality_proc.run_chunk(rec)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert np.isfinite(row["laplacian_variance"])
    assert np.isfinite(row["spectral_slope"])
    assert peak_bytes < 50 * 1024 * 1024, f"Peak memory too high: {peak_bytes / 1e6:.1f} MB"


# ---------------------------------------------------------------------------
# Leading dims / edge cases
# ---------------------------------------------------------------------------

def test_quality_metrics_leading_dims_average(quality_proc):
    # Two identical channels: nanmean over leading dim must equal the single-slice result.
    rng = np.random.default_rng(7)
    single = rng.integers(10, 245, (64, 64), dtype=np.uint8).astype(np.float32)
    stack = np.stack([single, single])  # (2, 64, 64)
    row_2d = _chunk(quality_proc, single, "YX")
    row_3d = _chunk(quality_proc, stack, "CYX")
    assert row_3d["laplacian_variance"] == pytest.approx(row_2d["laplacian_variance"], rel=1e-4)
    assert row_3d["spectral_slope"] == pytest.approx(row_2d["spectral_slope"], rel=1e-4)


def test_quality_metrics_all_nan_returns_nan(quality_proc):
    data = np.full((64, 64), np.nan, dtype=np.float32)
    row = _chunk(quality_proc, data, "YX")
    assert np.isnan(row["laplacian_variance"])
    assert np.isnan(row["spectral_slope"])


# ---------------------------------------------------------------------------
# dark_clipping_fraction
# ---------------------------------------------------------------------------

def test_dark_clipping_fraction_counts_zero_pixels(quality_proc):
    data = np.array([[0, 0, 255, 255], [0, 255, 255, 255]], dtype=np.uint8)
    assert _chunk(quality_proc, data, "YX")["dark_clipping_fraction"] == pytest.approx(3 / 8, rel=1e-5)


def test_dark_clipping_fraction_signed_int(quality_proc):
    # int16 min is -32768; pixels at that value should be counted.
    data = np.zeros((8, 8), dtype=np.int16)
    data[0, 0] = -32768
    data[0, 1] = -32768
    assert _chunk(quality_proc, data, "YX")["dark_clipping_fraction"] == pytest.approx(2 / 64, rel=1e-5)


def test_dark_clipping_fraction_nan_for_float(quality_proc):
    data = np.linspace(0, 1, 8 * 8, dtype=np.float32).reshape(8, 8)
    assert np.isnan(_chunk(quality_proc, data, "YX")["dark_clipping_fraction"])


# ---------------------------------------------------------------------------
# bright_clipping_fraction
# ---------------------------------------------------------------------------

def test_bright_clipping_fraction_uint8(quality_proc):
    data = np.array([[255, 255, 0, 0], [255, 0, 0, 0]], dtype=np.uint8)
    assert _chunk(quality_proc, data, "YX")["bright_clipping_fraction"] == pytest.approx(3 / 8, rel=1e-5)


def test_bright_clipping_fraction_12bit_in_uint16(quality_proc):
    # 12-bit data in uint16: image max is 4095, not 65535 (dtype ceiling).
    # bright_clipping_fraction uses dtype ceiling, so this should be 0.
    data = np.zeros((8, 8), dtype=np.uint16)
    data[0, 0] = 4095
    data[0, 1] = 4095
    assert _chunk(quality_proc, data, "YX")["bright_clipping_fraction"] == pytest.approx(0.0, rel=1e-5)


def test_bright_clipping_fraction_uint16_at_ceiling(quality_proc):
    data = np.zeros((8, 8), dtype=np.uint16)
    data[0, 0] = 65535
    data[0, 1] = 65535
    assert _chunk(quality_proc, data, "YX")["bright_clipping_fraction"] == pytest.approx(2 / 64, rel=1e-5)


def test_bright_clipping_fraction_nan_for_float(quality_proc):
    data = np.linspace(0, 1, 8 * 8, dtype=np.float32).reshape(8, 8)
    assert np.isnan(_chunk(quality_proc, data, "YX")["bright_clipping_fraction"])


# ---------------------------------------------------------------------------
# get_aggregation
# ---------------------------------------------------------------------------

def test_get_aggregation_callable_for_own_columns(proc):
    for name in proc.OUTPUT_SCHEMA:
        assert callable(proc.get_aggregation(name)), f"expected callable for {name}"


def test_get_aggregation_none_for_unknown(proc):
    assert proc.get_aggregation("no_such_column") is None


def test_get_aggregation_mean_is_correct(proc):
    row1 = _chunk(proc, np.full((4, 4), 2.0, dtype=np.float32), "YX")
    row2 = _chunk(proc, np.full((4, 4), 4.0, dtype=np.float32), "YX")
    fn = proc.get_aggregation("mean_intensity")
    assert fn([row1, row2], ()) == pytest.approx(3.0, rel=1e-4)


def test_get_aggregation_histogram_callable(hist_proc):
    assert callable(hist_proc.get_aggregation("histogram_counts"))


def test_get_aggregation_min_max_all_nan_is_null_not_nan(proc, hist_proc):
    """An all-NaN image must aggregate to None (SQL NULL), not float NaN - NaN in a
    numeric column poisons downstream SQL MIN/MAX aggregates (treated as the largest
    value), while NULL is already handled correctly everywhere."""
    row = _chunk(proc, np.full((4, 4), np.nan, dtype=np.float32), "YX")
    assert proc.get_aggregation("min_intensity")([row], ()) is None
    assert proc.get_aggregation("max_intensity")([row], ()) is None
    hrow = _chunk(hist_proc, np.full((4, 4), np.nan, dtype=np.float32), "YX")
    assert hist_proc.get_aggregation("histogram_min")([hrow], ()) is None
    assert hist_proc.get_aggregation("histogram_max")([hrow], ()) is None


def test_aggregate_histogram_all_nan_chunks_no_warnings(hist_proc):
    """All chunks of an all-NaN image carry histogram_min/max=NaN; aggregating
    them across chunks must not hit numpy's all-NaN nanmin/nanmax warning."""
    data = np.full((8, 8), np.nan, dtype=np.float32)
    rows = [_chunk(hist_proc, data, "YX") for _ in range(2)]
    fn = hist_proc.get_aggregation("histogram_counts")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        counts = fn(rows, ())
    assert counts.sum() == 0


@pytest.mark.parametrize("arr", [
    np.arange(10, 200, dtype=np.uint8).reshape(10, 19),                # unclipped uint8
    np.array([[0, 128, 255], [0, 50, 255]], dtype=np.uint8),           # clipped uint8
    np.full((8, 8), 500, dtype=np.uint16),                             # constant uint16
    np.array([[1.0, np.nan, 3.0], [4.0, 5.0, np.nan]], dtype=np.float32),
    np.full((8, 8), np.nan, dtype=np.float32),                         # all-NaN
    np.array([[1.0, np.inf, -np.inf], [2.0, 3.0, np.nan]], dtype=np.float32),
    np.array([[1e100, 1.0], [2.0, 3.0]], dtype=np.float64),            # float64 overflow on float32 cast
], ids=["unclipped_u8", "clipped_u8", "const_u16", "float_nan", "all_nan", "float_inf", "float64_overflow"])
def test_feature_reuse_matches_standalone(proc, hist_proc, quality_proc, arr):
    """Reusing raster-basic outputs in record.features produces exact same results as standalone."""
    rec = record_from(arr, {"dim_order": "YX"})
    rec_with_basic = replace(rec, features=proc.run_chunk(rec))
    for downstream in (hist_proc, quality_proc):
        standalone = downstream.run_chunk(rec)
        reused = downstream.run_chunk(rec_with_basic)
        assert reused.keys() == standalone.keys()
        for k in standalone:
            a, b = standalone[k], reused[k]
            if isinstance(a, np.ndarray):
                np.testing.assert_array_equal(b, a)
            elif isinstance(a, float) and np.isnan(a):
                assert np.isnan(b)
            else:
                assert b == a


# ---------------------------------------------------------------------------
# Declared nodata masking (#348)
# ---------------------------------------------------------------------------

def test_nodata_excluded_and_separated_from_nan(proc, hist_proc, quality_proc):
    """Finite nodata (e.g. NetCDF 9.97e36) is excluded from stats/hist/quality without
    being merged into nan_fraction or histogram_nan_count, and standalone matches feature reuse."""
    rng = np.random.default_rng(21)
    arr = (rng.standard_normal((64, 64)) * 10.0 + 100.0).astype(np.float32)
    fill = np.float32(9.97e36)
    arr[:10, :] = fill        # 640 declared nodata pixels
    arr[10, :12] = np.nan     # 12 real IEEE NaN pixels
    valid = arr[np.isfinite(arr) & (arr != fill)]

    # Pass Python float (float64) nodata_value to verify float32 casting match.
    rec = record_from(arr, {"dim_order": "YX", "nodata_value": float(fill)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        basic = proc.run_chunk(rec)
        rec_with_basic = replace(rec, features=basic)
        hist = hist_proc.run_chunk(rec_with_basic)
        hist_standalone = hist_proc.run_chunk(rec)
        qual = quality_proc.run_chunk(rec_with_basic)
        qual_standalone = quality_proc.run_chunk(rec)

    assert basic["finite_pixel_count"] == valid.size
    assert basic["nan_fraction"] == pytest.approx(12 / arr.size)
    assert basic["min_intensity"] == pytest.approx(float(valid.min()), rel=1e-5)
    assert basic["max_intensity"] == pytest.approx(float(valid.max()), rel=1e-5)
    assert basic["mean_intensity"] == pytest.approx(float(valid.mean(dtype=np.float64)), rel=1e-5)
    assert basic["std_intensity"] == pytest.approx(float(valid.std(dtype=np.float64)), rel=1e-5)

    assert hist["histogram_nan_count"] == 12
    assert hist["histogram_counts"].sum() == valid.size
    assert hist["histogram_max"] == pytest.approx(float(valid.max()), rel=1e-5)
    np.testing.assert_array_equal(hist["histogram_counts"], hist_standalone["histogram_counts"])

    assert np.isfinite(qual["laplacian_variance"]) and qual["laplacian_variance"] < 1e6
    assert np.isfinite(qual["spectral_slope"])
    assert qual == pytest.approx(qual_standalone, nan_ok=True)


def test_nodata_integer_clipping_and_all_nodata(proc, hist_proc, quality_proc):
    """Integer nodata at dtype.min (e.g. SRTM -32768) does not count as dark clipping,
    and an all-nodata chunk yields NaN stats with 0 NaN count and no warnings."""
    arr = np.full((32, 32), 500, dtype=np.int16)
    arr[:16, :] = -32768  # half declared nodata at int16.min
    arr[16, :8] = 32767   # 8 genuine bright-clipped pixels out of 512 valid

    rec = record_from(arr, {"dim_order": "YX", "nodata_value": -32768})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        basic = proc.run_chunk(rec)
        qual = quality_proc.run_chunk(replace(rec, features=basic))
        qual_standalone = quality_proc.run_chunk(rec)

    assert basic["min_intensity"] == 500.0
    assert basic["finite_pixel_count"] == 512
    assert qual["dark_clipping_fraction"] == 0.0
    assert qual["bright_clipping_fraction"] == pytest.approx(8 / 512, rel=1e-5)
    assert qual == qual_standalone

    # All-nodata chunk: zero warnings, NaN stats, 0 finite/nan pixels, empty histogram.
    all_nd = record_from(np.zeros((16, 16), dtype=np.uint8), {"dim_order": "YX", "nodata_value": 0})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = proc.run_chunk(all_nd)
        h = hist_proc.run_chunk(replace(all_nd, features=b))
        q = quality_proc.run_chunk(replace(all_nd, features=b))
    assert b["finite_pixel_count"] == 0 and b["nan_fraction"] == 0.0
    assert np.isnan(b["mean_intensity"]) and np.isnan(h["histogram_min"])
    assert h["histogram_nan_count"] == 0 and h["histogram_counts"].sum() == 0
    for k in ("laplacian_variance", "spectral_slope", "dark_clipping_fraction", "bright_clipping_fraction"):
        assert np.isnan(q[k])


def test_nodata_out_of_range_and_nan_nodata_safe(proc, quality_proc):
    """Out-of-range integer nodata and NaN nodata_value are safely ignored."""
    u8 = np.arange(16, dtype=np.uint8).reshape(4, 4)
    b = proc.run_chunk(record_from(u8, {"dim_order": "YX", "nodata_value": -9999}))
    assert b["finite_pixel_count"] == 16 and b["min_intensity"] == 0.0

    f32 = np.array([[1.0, np.nan], [2.0, 3.0]], dtype=np.float32)
    b2 = proc.run_chunk(record_from(f32, {"dim_order": "YX", "nodata_value": float("nan")}))
    assert b2["finite_pixel_count"] == 3 and b2["nan_fraction"] == pytest.approx(0.25)


def test_histogram_float64_above_float32_max(proc, hist_proc):
    """float64 values > float32.max are binned instead of overflowing to Inf."""
    arr = np.array([[1e40, 2e40], [3e40, np.nan]], dtype=np.float64)
    rec = record_from(arr, {"dim_order": "YX"})
    b = proc.run_chunk(rec)
    h = hist_proc.run_chunk(replace(rec, features=b))
    assert h["histogram_counts"].sum() == 3
    assert h["histogram_nan_count"] == 1

