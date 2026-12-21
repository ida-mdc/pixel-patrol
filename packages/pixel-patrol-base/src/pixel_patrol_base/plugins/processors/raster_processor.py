"""
N-D raster metric processors: shared types, aggregation helpers,
and concrete processors that work on the full leaf chunk without spatial axis assumptions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np

from pixel_patrol_base.config import HISTOGRAM_BINS
from pixel_patrol_base.core.contracts import ChunkKind
from pixel_patrol_base.core.record import Record
from pixel_patrol_base.core.specs import RecordSpec


_STRIP_PIXELS = 512 * 512


def resolve_nodata(meta: Optional[Mapping[str, Any]], dtype: np.dtype) -> Optional[Any]:
    """Cast declared ``nodata_value`` from record metadata to ``dtype``, or return None.

    Returns None when unset, non-finite (NaN/Inf are already excluded by finiteness),
    fractional on an integer array, or outside ``dtype``'s representable range.
    """
    if not meta:
        return None
    raw = meta.get("nodata_value")
    if raw is None or isinstance(raw, (bool, np.bool_)):
        return None
    try:
        f = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None

    dt = np.dtype(dtype)
    if np.issubdtype(dt, np.integer):
        if f != math.trunc(f):
            return None
        i = int(f)
        info = np.iinfo(dt)
        if i < info.min or i > info.max:
            return None
        return dt.type(i)
    if np.issubdtype(dt, np.floating):
        val = dt.type(f)
        return val if np.isfinite(val) else None
    return None


def _iter_strips(arr: np.ndarray, max_elems: int = _STRIP_PIXELS) -> Iterator[np.ndarray]:
    """Yield 1-D or 2-D views of ``arr`` with at most ``max_elems`` elements, without copying."""
    if arr.size <= max_elems or arr.ndim == 0:
        yield arr
        return
    if arr.ndim == 1:
        for i in range(0, arr.shape[0], max_elems):
            yield arr[i:i + max_elems]
        return
    step = max(1, max_elems // max(arr.shape[-1], 1))
    for idx in np.ndindex(arr.shape[:-2]):
        plane = arr[idx]
        for y in range(0, plane.shape[0], step):
            yield plane[y:y + step]


def _scan_with_nodata(chunk: np.ndarray, nodata: Any) -> Dict[str, Any]:
    """Single O(1)-RAM pass computing nan/valid counts, min/max, and float64 Chan mean/std."""
    is_float = np.issubdtype(chunk.dtype, np.floating)
    nan_count = 0
    valid_count = 0
    s_min = float("inf")
    s_max = float("-inf")
    has_pos_inf = False
    has_neg_inf = False
    mean_total = 0.0
    m2_total = 0.0

    for strip in _iter_strips(chunk):
        if is_float:
            nan_mask = np.isnan(strip)
            n_nan = int(np.count_nonzero(nan_mask))
            nan_count += n_nan
            fin_mask = np.isfinite(strip)
            if int(np.count_nonzero(fin_mask)) + n_nan < strip.size:
                if bool(np.any(np.isposinf(strip))):
                    has_pos_inf = True
                if bool(np.any(np.isneginf(strip))):
                    has_neg_inf = True
            vals = strip[fin_mask & (strip != nodata)]
        else:
            vals = strip[strip != nodata]

        n_b = int(vals.size)
        if n_b == 0:
            continue

        lo = float(vals.min())
        hi = float(vals.max())
        if lo < s_min:
            s_min = lo
        if hi > s_max:
            s_max = hi

        if is_float and vals.dtype.itemsize < 8 and max(abs(lo), abs(hi)) > np.sqrt(np.finfo(vals.dtype).max) / 2:
            vals = vals.astype(np.float64)
        m_b = float(vals.mean(dtype=np.float64))
        m2_b = float(np.var(vals, dtype=np.float64)) * n_b
        if valid_count == 0:
            valid_count = n_b
            mean_total = m_b
            m2_total = m2_b
        else:
            delta = m_b - mean_total
            n_new = valid_count + n_b
            mean_total += delta * (n_b / n_new)
            m2_total += m2_b + delta * delta * (valid_count * n_b / n_new)
            valid_count = n_new

    return {
        "nan_count": nan_count,
        "valid_count": valid_count,
        "s_min": s_min if valid_count > 0 else float("nan"),
        "s_max": s_max if valid_count > 0 else float("nan"),
        "min_ext": -np.inf if has_neg_inf else (s_min if valid_count > 0 else float("nan")),
        "max_ext": np.inf if has_pos_inf else (s_max if valid_count > 0 else float("nan")),
        "mean": mean_total if valid_count > 0 else float("nan"),
        "std": math.sqrt(max(0.0, m2_total / valid_count)) if valid_count > 0 else float("nan"),
    }


def _effective_nodata(
    chunk: np.ndarray,
    nodata: Any,
    finite_count: Optional[Any],
    nan_frac: Optional[Any],
) -> Any:
    """Return None when upstream counts prove no nodata pixel exists in ``chunk``."""
    if nodata is None or finite_count is None or nan_frac is None:
        return nodata
    nan_count = round(float(nan_frac) * chunk.size) if np.issubdtype(chunk.dtype, np.floating) else 0
    return None if int(finite_count) + nan_count == chunk.size else nodata


@dataclass
class MetricContext:
    """Per-chunk compute context shared across all metrics for one run_chunk call."""
    s_min: Optional[float] = None
    s_max: Optional[float] = None
    cache: Dict = field(default_factory=dict)
    all_nan: bool = False
    all_invalid: bool = False             # True when 0 valid (finite, non-nodata) pixels exist
    nan_count: int = 0                    # true IEEE NaN count only (excludes nodata and Inf)
    valid_count: Optional[int] = None     # finite non-nodata pixels contributing to statistics
    nodata: Any = None                    # dtype-cast declared nodata scalar, or None if absent
    finite: Optional[np.ndarray] = None   # finite pixel values, set only for chunks containing Inf (without nodata)

    @classmethod
    def from_chunk(
        cls,
        chunk: np.ndarray,
        features: Optional[Mapping[str, Any]] = None,
        nodata: Any = None,
    ) -> Optional[MetricContext]:
        """Build context for ``chunk``, reusing exact stats from ``features`` when available."""
        is_float = np.issubdtype(chunk.dtype, np.floating)

        if features and chunk.size > 0:
            nan_frac = features.get(MetricNames.NAN_FRACTION)
            finite_count = features.get(MetricNames.FINITE_PIXEL_COUNT)
            s_min = features.get(MetricNames.MIN_INTENSITY)
            s_max = features.get(MetricNames.MAX_INTENSITY)
            if nan_frac is not None and finite_count is not None:
                nan_count = round(float(nan_frac) * chunk.size) if is_float else 0
                finite_int = int(finite_count)
                if finite_int == 0:
                    return cls(
                        s_min=float("nan"), s_max=float("nan"),
                        all_nan=(nan_frac == 1.0), all_invalid=True,
                        nan_count=nan_count, valid_count=0, nodata=nodata,
                    )
                if s_min is not None and s_max is not None and np.isfinite(s_min) and np.isfinite(s_max):
                    eff_nodata = _effective_nodata(chunk, nodata, finite_int, nan_frac)
                    return cls(
                        s_min=float(s_min), s_max=float(s_max),
                        nan_count=nan_count, valid_count=finite_int, nodata=eff_nodata,
                    )

        if nodata is not None:
            if chunk.size == 0:
                return cls(s_min=float("nan"), s_max=float("nan"), all_invalid=True, valid_count=0, nodata=nodata)
            scan = _scan_with_nodata(chunk, nodata)
            vc = scan["valid_count"]
            nc = scan["nan_count"]
            all_nan = chunk.size > 0 and nc == chunk.size
            eff_nodata = None if (vc + nc == chunk.size) else nodata
            return cls(
                s_min=scan["s_min"], s_max=scan["s_max"],
                all_nan=all_nan, all_invalid=(vc == 0),
                nan_count=nc, valid_count=vc, nodata=eff_nodata,
                cache={
                    "mean": scan["mean"],
                    "std": scan["std"],
                    "min_ext": scan["min_ext"],
                    "max_ext": scan["max_ext"],
                },
            )

        nan_count = int(np.count_nonzero(np.isnan(chunk))) if is_float else 0
        if chunk.size > 0 and nan_count == chunk.size:
            return cls(s_min=float("nan"), s_max=float("nan"), all_nan=True, all_invalid=True, nan_count=nan_count, valid_count=0)
        try:
            if nan_count == 0:
                s_min, s_max = float(chunk.min()), float(chunk.max())
            else:
                s_min, s_max = float(np.nanmin(chunk)), float(np.nanmax(chunk))
        except (TypeError, ValueError):
            return None
        finite = None
        if not (np.isfinite(s_min) and np.isfinite(s_max)):
            # Inf pixels: mean, std and histogram range cover finite pixels only.
            finite = chunk[np.isfinite(chunk)]
            s_min, s_max = (float(finite.min()), float(finite.max())) if finite.size else (float("nan"), float("nan"))
        valid_count = int(finite.size) if finite is not None else chunk.size - nan_count
        return cls(
            s_min=s_min, s_max=s_max,
            all_invalid=(valid_count == 0),
            nan_count=nan_count, valid_count=valid_count, finite=finite,
        )


def _is_all_nan(arr: np.ndarray) -> bool:
    return arr.size > 0 and np.issubdtype(arr.dtype, np.floating) and bool(np.all(np.isnan(arr)))


class MetricNames(StrEnum):
    MAX_INTENSITY       = "max_intensity"
    MIN_INTENSITY       = "min_intensity"
    MEAN_INTENSITY      = "mean_intensity"
    STD_INTENSITY       = "std_intensity"
    FINITE_PIXEL_COUNT  = "finite_pixel_count"
    NAN_FRACTION        = "nan_fraction"
    HISTOGRAM_MIN       = "histogram_min"
    HISTOGRAM_MAX       = "histogram_max"
    HISTOGRAM_NAN_COUNT = "histogram_nan_count"
    HISTOGRAM_COUNTS    = "histogram_counts"


@dataclass(frozen=True, slots=True)
class RasterMetricSpec:
    """Declares one output column: its type, how to aggregate it across rows, and a human description."""
    name:           str
    data_type:      Any
    aggregate_rows: Callable[[RasterMetricSpec, List[Dict[str, Any]]], Any]
    description:    str = ""


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def _scalar_rows_agg(fn):
    def agg(spec: RasterMetricSpec, rows: List[Dict]) -> Any:
        vals = [r[spec.name] for r in rows if spec.name in r]
        if not vals:
            return None
        arr = np.asarray(vals, dtype=float)
        return float(fn(arr)) if np.any(np.isfinite(arr)) else None
    return agg


def _pooled_std_agg(spec: RasterMetricSpec, rows: List[Dict]) -> Any:
    """Pooled std: σ = √(Σ nᵢ·(σᵢ² + (μᵢ − μ)²) / Σ nᵢ)."""
    ns, means, stds = [], [], []
    for r in rows:
        if spec.name not in r or MetricNames.MEAN_INTENSITY not in r:
            continue
        n = float(r.get(MetricNames.FINITE_PIXEL_COUNT, 0) or 0)
        if n <= 0:
            continue
        s, m = float(r[spec.name]), float(r[MetricNames.MEAN_INTENSITY])
        if np.isfinite(s) and np.isfinite(m):
            ns.append(n); means.append(m); stds.append(s)
    if not ns:
        return None
    ns, means, stds = np.array(ns), np.array(means), np.array(stds)
    total = ns.sum()
    mu = (ns * means).sum() / total
    return float(np.sqrt(max(0.0, (ns * (stds**2 + (means - mu)**2)).sum() / total)))


def _integer_sum_agg(spec: RasterMetricSpec, rows: List[Dict]) -> Any:
    """Integer-preserving sum - keeps count columns as int so polars schema stays consistent."""
    vals = [r[spec.name] for r in rows if spec.name in r and r[spec.name] is not None]
    if not vals:
        return None
    return int(sum(int(v) for v in vals))


def _pixel_weighted_mean_agg(spec: RasterMetricSpec, rows: List[Dict]) -> Any:
    """Per-chunk-pixel-count-weighted mean of a per-chunk fraction metric. Weights by
    num_pixels (every pixel), unlike _weighted_mean_agg which weights by finite_pixel_count -
    needed for fractions that describe pixels excluded from the "finite" count itself."""
    num = den = 0.0
    for r in rows:
        if spec.name not in r:
            continue
        w = float(r.get("num_pixels", 0) or 0)
        if w <= 0:
            continue
        v = float(r[spec.name])
        if np.isfinite(v):
            num += v * w
            den += w
    return (num / den) if den > 0 else None


def _weighted_mean_agg(spec: RasterMetricSpec, rows: List[Dict]) -> Any:
    """Pixel-count-weighted mean of a metric across rows (images/chunks).

    Weights by FINITE_PIXEL_COUNT when present; falls back to num_pixels when
    FINITE_PIXEL_COUNT is absent (e.g. when BasicMetricsProcessor didn't run).
    """
    weighted_sum_finite = total_weight_finite = 0.0
    weighted_sum_pixels = total_weight_pixels = 0.0
    for row in rows:
        raw_val = row.get(spec.name)
        if raw_val is None:
            continue
        raw_finite = row.get(MetricNames.FINITE_PIXEL_COUNT)
        if raw_finite is not None:
            weight = float(raw_finite)
            if weight > 0:
                value = float(raw_val)
                if np.isfinite(value):
                    weighted_sum_finite += value * weight
                    total_weight_finite += weight
        else:
            weight = float(row.get("num_pixels", 0) or 0)
            if weight > 0:
                value = float(raw_val)
                if np.isfinite(value):
                    weighted_sum_pixels += value * weight
                    total_weight_pixels += weight

    if total_weight_finite > 0:
        return weighted_sum_finite / total_weight_finite
    if total_weight_pixels > 0:
        return weighted_sum_pixels / total_weight_pixels
    return None


def _aggregate_histograms(rows: List[Dict]) -> Any:
    """Merge per-chunk histograms onto a shared range via bin-centre remapping."""
    h_mins   = [r[MetricNames.HISTOGRAM_MIN]    for r in rows if MetricNames.HISTOGRAM_MIN    in r]
    h_maxs   = [r[MetricNames.HISTOGRAM_MAX]    for r in rows if MetricNames.HISTOGRAM_MAX    in r]
    h_counts = [r[MetricNames.HISTOGRAM_COUNTS] for r in rows if MetricNames.HISTOGRAM_COUNTS in r]
    if not h_counts:
        return None
    if np.all(np.isnan(h_mins)):
        res = np.zeros(HISTOGRAM_BINS, dtype=np.int64)
        res[0] = sum(int(np.sum(c)) for c in h_counts)
        return res
    g_min, g_max = np.nanmin(h_mins), np.nanmax(h_maxs)
    if g_min == g_max:
        res = np.zeros(HISTOGRAM_BINS, dtype=np.int64)
        res[0] = sum(int(np.sum(c)) for c in h_counts)
        return res
    if all(np.isclose(m, g_min, rtol=1e-9, atol=1e-9) for m in h_mins) and \
       all(np.isclose(m, g_max, rtol=1e-9, atol=1e-9) for m in h_maxs):
        return np.sum(np.stack([np.asarray(c, dtype=np.int64) for c in h_counts], axis=0), axis=0)
    target_bins = np.linspace(g_min, g_max, HISTOGRAM_BINS + 1)
    combined = np.zeros(HISTOGRAM_BINS, dtype=np.int64)
    for counts, s_min, s_max in zip(h_counts, h_mins, h_maxs):
        if s_min == s_max:
            idx = np.clip(np.searchsorted(target_bins, s_min) - 1, 0, HISTOGRAM_BINS - 1)
            combined[idx] += int(np.sum(counts))
            continue
        src_centers = np.linspace(s_min, s_max, len(counts), endpoint=False) + (s_max - s_min) / len(counts) / 2
        tgt = np.clip(np.searchsorted(target_bins, src_centers) - 1, 0, HISTOGRAM_BINS - 1)
        np.add.at(combined, tgt, np.asarray(counts, dtype=np.int64))
    return combined


# ---------------------------------------------------------------------------
# NumPy n-D backend
# ---------------------------------------------------------------------------

def _hist_bounds(arr: np.ndarray, s_min: float, s_max: float) -> Tuple[float, float]:
    """Value range the histogram bins span. Integer data whose span is narrower than
    the (fixed) bin count is widened to exactly HISTOGRAM_BINS so every bin is one
    integer level wide - otherwise 256 bins over a handful of levels produce a sparse
    'comb' of empty bins. Float data (and integer data spanning ≥ HISTOGRAM_BINS
    levels, where bins are already ≥ 1 wide) keeps its true span.

    The widened window is anchored to the dtype's representable range: it slides left
    so the top edge never lands past dtype.max + 1, so e.g. any uint8 image bins over
    [0, 256) to match the data type rather than spilling outside it."""
    if not (np.isfinite(s_min) and np.isfinite(s_max)):
        return s_min, s_max
    if np.issubdtype(arr.dtype, np.floating) or (s_max - s_min) >= HISTOGRAM_BINS:
        return s_min, s_max
    try:
        info = np.iinfo(arr.dtype)
    except ValueError:      # non-integer, non-float (e.g. bool): no representable range to anchor to
        return s_min, s_min + HISTOGRAM_BINS
    lo = min(s_min, float(info.max) + 1 - HISTOGRAM_BINS)   # slide left so the top edge stays in-range
    lo = max(lo, float(info.min))                           # ...but never below the dtype minimum
    return lo, lo + HISTOGRAM_BINS


def _histogram_counts(arr: np.ndarray, s_min: float, s_max: float, ctx: Optional[MetricContext] = None) -> np.ndarray:
    B = HISTOGRAM_BINS
    if ctx is not None and (ctx.all_nan or ctx.all_invalid):
        return np.zeros(B, dtype=np.int64)
    if ctx is not None and ctx.nodata is not None:
        h = np.zeros(B, dtype=np.int64)
        nodata = ctx.nodata
        is_float = np.issubdtype(arr.dtype, np.floating)
        u8_direct = arr.dtype == np.uint8 and B == 256 and s_min == 0.0 and s_max == 256.0
        inv_width = (B / (s_max - s_min)) if s_min < s_max else 0.0
        for strip in _iter_strips(arr):
            vals = strip[np.isfinite(strip) & (strip != nodata)] if is_float else strip[strip != nodata]
            if vals.size == 0:
                continue
            if u8_direct:
                h += np.bincount(vals, minlength=B)
            elif s_min < s_max:
                bins = np.clip(np.floor((vals.astype(np.float64, copy=False) - s_min) * inv_width).astype(np.int32), 0, B - 1)
                h += np.bincount(bins, minlength=B)
            else:
                h[0] += vals.size
        return h
    if arr.dtype == np.uint8 and B == 256 and s_min == 0.0 and s_max == 256.0:
        return np.bincount(arr.ravel(), minlength=B).astype(np.int64, copy=False)
    h = np.zeros(B, dtype=np.int64)
    bin_dtype = np.float64 if arr.dtype.itemsize > 4 else np.float32
    if ctx is not None and ctx.finite is not None:
        finite = ctx.finite.astype(bin_dtype, copy=False)
    else:
        flat = arr.ravel().astype(bin_dtype, copy=False)
        skip_filter = ctx is not None and ctx.nan_count == 0 and arr.dtype.itemsize <= 4
        finite = flat if (not np.issubdtype(arr.dtype, np.floating) or skip_filter) else flat[np.isfinite(flat)]
    if s_min < s_max:
        bins = np.clip(np.floor((finite - s_min) / ((s_max - s_min) / B)).astype(np.int32), 0, B - 1)
        np.add.at(h, bins, 1)
    else:
        h[0] = len(finite)
    return h


def numpy_compute(spec: RasterMetricSpec, arr: np.ndarray, ctx: MetricContext):
    """NumPy backend: compute one n-D metric on the chunk.

    invalid='ignore': Inf pixels make nanmean/nanstd hit inf-inf=NaN internally
    (a correct result - variance of an infinite signal is undefined) - suppress
    the resulting RuntimeWarning rather than the computation itself.
    """
    with np.errstate(invalid='ignore'):
        match spec.name:
            case MetricNames.MIN_INTENSITY:
                if "min_ext" in ctx.cache:
                    return float(ctx.cache["min_ext"])
                return float("nan") if ctx.all_nan else (ctx.s_min if ctx.finite is None else float(np.nanmin(arr)))
            case MetricNames.MAX_INTENSITY:
                if "max_ext" in ctx.cache:
                    return float(ctx.cache["max_ext"])
                return float("nan") if ctx.all_nan else (ctx.s_max if ctx.finite is None else float(np.nanmax(arr)))
            case MetricNames.MEAN_INTENSITY:
                if "mean" in ctx.cache:
                    return float(ctx.cache["mean"])
                vals = arr if ctx.finite is None else ctx.finite
                if ctx.all_nan or ctx.all_invalid or vals.size == 0:
                    return float("nan")
                mean_fn = np.nanmean if (ctx.finite is None and ctx.nan_count > 0) else np.mean
                return float(mean_fn(vals, dtype=np.float64))
            case MetricNames.STD_INTENSITY:
                if "std" in ctx.cache:
                    return float(ctx.cache["std"])
                vals = arr if ctx.finite is None else ctx.finite
                if ctx.all_nan or ctx.all_invalid or vals.size == 0:
                    return float("nan")
                # Squared deviations can overflow a narrow float dtype: upcast only when values are large enough.
                is_float = np.issubdtype(vals.dtype, np.floating)
                is_narrow_float = vals.dtype.itemsize < 8  # float16/32
                max_absolute_value = max(abs(ctx.s_min), abs(ctx.s_max))
                # keep is_float first: np.finfo() can only be run on inexact dtypes like float
                if is_float and is_narrow_float and max_absolute_value > np.sqrt(np.finfo(vals.dtype).max) / 2:
                    vals = vals.astype(np.float64)
                std_fn = np.nanstd if (ctx.finite is None and ctx.nan_count > 0) else np.std
                return float(std_fn(vals, dtype=np.float64))
            case MetricNames.FINITE_PIXEL_COUNT:
                if ctx.valid_count is not None:
                    return ctx.valid_count
                return len(ctx.finite) if ctx.finite is not None else arr.size - ctx.nan_count
            case MetricNames.HISTOGRAM_MIN:      return float(_hist_bounds(arr, ctx.s_min, ctx.s_max)[0])
            case MetricNames.HISTOGRAM_MAX:      return float(_hist_bounds(arr, ctx.s_min, ctx.s_max)[1])
            case MetricNames.HISTOGRAM_NAN_COUNT: return ctx.nan_count
            case MetricNames.HISTOGRAM_COUNTS:   return _histogram_counts(arr, *_hist_bounds(arr, ctx.s_min, ctx.s_max), ctx)
            case MetricNames.NAN_FRACTION:       return ctx.nan_count / arr.size if arr.size else float("nan")
            case _:                              return None


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class RasterProcessor:
    NAME:        str = ""
    DESCRIPTION: str = ""
    CHUNK_KIND  = ChunkKind.LEAF
    REQUIRED_PROCESSORS: Tuple[str, ...] = ()
    METRICS:    Tuple[RasterMetricSpec, ...] = ()
    INPUT       = RecordSpec(axes=set(), kinds={"intensity"})
    OUTPUT      = "features"
    OUTPUT_SCHEMA: Dict[str, Any] = {}
    OUTPUT_SCHEMA_DESCRIPTIONS: Dict[str, str] = {}

    def run_chunk(self, record: Record) -> Dict:
        chunk = record.data.compute() if hasattr(record.data, "compute") else np.asarray(record.data)
        nodata = resolve_nodata(record.meta, chunk.dtype)
        ctx = MetricContext.from_chunk(chunk, record.features, nodata=nodata)
        if ctx is None:
            return {}
        return {
            spec.name: val
            for spec in self.METRICS
            if (val := numpy_compute(spec, chunk, ctx)) is not None
        }

    def get_aggregation(self, name: str):
        spec = next((s for s in self.METRICS if s.name == name), None)
        if spec is None:
            return None
        return lambda rows, g_dims: spec.aggregate_rows(spec, rows)


# ---------------------------------------------------------------------------
# Concrete processors
# ---------------------------------------------------------------------------

class BasicMetricsProcessor(RasterProcessor):
    NAME        = "raster-basic"
    DESCRIPTION = "Computes basic per-image intensity statistics (min, max, mean, std), the finite-pixel count, and the NaN fraction, aggregated across chunks and dimensions."
    METRICS = (
        RasterMetricSpec(name=MetricNames.MIN_INTENSITY,      data_type=np.float32, aggregate_rows=_scalar_rows_agg(np.nanmin),
                         description="Minimum intensity over valid pixels in the covered extent."),
        RasterMetricSpec(name=MetricNames.MAX_INTENSITY,      data_type=np.float32, aggregate_rows=_scalar_rows_agg(np.nanmax),
                         description="Maximum intensity over valid pixels in the covered extent."),
        RasterMetricSpec(name=MetricNames.MEAN_INTENSITY,     data_type=np.float32, aggregate_rows=_weighted_mean_agg,
                         description="Pixel-count-weighted mean intensity over the covered extent."),
        RasterMetricSpec(name=MetricNames.STD_INTENSITY,      data_type=np.float32, aggregate_rows=_pooled_std_agg,
                         description="Pooled standard deviation of intensity over the covered extent."),
        RasterMetricSpec(name=MetricNames.FINITE_PIXEL_COUNT, data_type=np.uint64,  aggregate_rows=_integer_sum_agg,
                         description="Number of finite (non-NaN/Inf/nodata) pixels contributing to the statistics."),
        RasterMetricSpec(name=MetricNames.NAN_FRACTION, data_type=np.float32, aggregate_rows=_pixel_weighted_mean_agg,
                         description="Fraction of pixels excluded as NaN."),
    )
    OUTPUT_SCHEMA = {m.name: m.data_type for m in METRICS}
    OUTPUT_SCHEMA_DESCRIPTIONS = {m.name: m.description for m in METRICS}


class HistogramProcessor(RasterProcessor):
    NAME        = "raster-histogram"
    DESCRIPTION = "Computes a per-image intensity histogram, merging per-chunk histograms onto a shared value range."
    REQUIRED_PROCESSORS = ("raster-basic",)
    METRICS = (
        RasterMetricSpec(name=MetricNames.HISTOGRAM_MIN,       data_type=np.float32, aggregate_rows=_scalar_rows_agg(np.nanmin),
                         description="Lower bound of the histogram's value range."),
        RasterMetricSpec(name=MetricNames.HISTOGRAM_MAX,       data_type=np.float32, aggregate_rows=_scalar_rows_agg(np.nanmax),
                         description="Upper bound of the histogram's value range."),
        RasterMetricSpec(name=MetricNames.HISTOGRAM_NAN_COUNT, data_type=np.uint64,  aggregate_rows=_integer_sum_agg,
                         description="Number of NaN pixels excluded from the histogram."),
        RasterMetricSpec(name=MetricNames.HISTOGRAM_COUNTS,    data_type=np.ndarray, aggregate_rows=lambda spec, rows: _aggregate_histograms(rows),
                         description="Per-bin pixel counts over the histogram value range (fixed number of bins; integer data uses one-level-wide bins)."),
    )
    OUTPUT_SCHEMA = {m.name: m.data_type for m in METRICS}
    OUTPUT_SCHEMA_DESCRIPTIONS = {m.name: m.description for m in METRICS}
