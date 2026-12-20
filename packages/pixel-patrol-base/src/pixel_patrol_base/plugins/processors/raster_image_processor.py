"""
Image-specific raster metric processors: base class and concrete processors
that require Y and X axes (transposed to last before kernel computation).
"""

import warnings
from typing import Any, Dict, Tuple

import numpy as np

from pixel_patrol_base.core.contracts import ChunkKind
from pixel_patrol_base.core.record import Record
from pixel_patrol_base.core.specs import RecordSpec
from pixel_patrol_base.plugins.processors.raster_image_numpy_metrics import (
    _XY_AXES,
    bright_clipping_fraction,
    dark_clipping_fraction,
    laplacian_variance,
    spectral_slope,
)
from pixel_patrol_base.plugins.processors.raster_processor import (
    MetricContext,
    MetricNames,
    RasterMetricSpec,
    _effective_nodata,
    _is_all_nan,
    _weighted_mean_agg,
    resolve_nodata,
)


# Small non-contiguous chunks (e.g. transposed Z-slices of a 3-D volume) are materialized
# once so every metric reads contiguous cache lines instead of repeating strided DRAM walks.
_CONTIGUOUS_COPY_MAX_BYTES = 16 * 1024 * 1024


def _known_abs_max(ctx: MetricContext):
    if (ctx.s_min is not None and ctx.s_max is not None
            and np.isfinite(ctx.s_min) and np.isfinite(ctx.s_max)):
        return max(abs(float(ctx.s_min)), abs(float(ctx.s_max)))
    return None


def numpy_image_compute(spec: RasterMetricSpec, arr: np.ndarray, ctx: MetricContext):
    """NumPy backend: compute one image metric on an (..., H, W) array.

    Metric functions reduce over the last two (spatial) axes, returning a value
    per non-spatial leading dim. nanmean collapses those to one scalar for the row.
    """
    if ctx.all_nan or ctx.all_invalid:
        return float("nan")
    known_max = _known_abs_max(ctx)
    nodata = ctx.nodata
    # invalid='ignore': Inf pixels produce inf-inf=NaN in Laplacian stencils (filtered out cleanly).
    with np.errstate(invalid='ignore', divide='ignore'), \
         warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Mean of empty slice', RuntimeWarning)
        warnings.filterwarnings('ignore', 'All-NaN slice encountered', RuntimeWarning)
        warnings.filterwarnings('ignore', 'Degrees of freedom <= 0', RuntimeWarning)
        match spec.name:
            case "laplacian_variance":
                return float(np.nanmean(laplacian_variance(arr, ctx.cache, known_abs_max=known_max, nodata=nodata)))
            case "spectral_slope":
                if (ctx.s_min is not None and ctx.s_max is not None
                        and (not np.issubdtype(arr.dtype, np.integer) or arr.dtype.itemsize <= 4)
                        and np.isfinite(ctx.s_min) and ctx.s_min == ctx.s_max):
                    return float("nan")
                return float(np.nanmean(spectral_slope(arr, ctx.cache, known_abs_max=known_max, nodata=nodata)))
            case "dark_clipping_fraction":
                if (ctx.s_min is not None and np.issubdtype(arr.dtype, np.integer)
                        and arr.dtype.itemsize <= 4 and ctx.s_min > np.iinfo(arr.dtype).min):
                    return 0.0
                return float(np.nanmean(dark_clipping_fraction(arr, _XY_AXES, ctx.cache, nodata=nodata)))
            case "bright_clipping_fraction":
                if (ctx.s_max is not None and np.issubdtype(arr.dtype, np.integer)
                        and arr.dtype.itemsize <= 4 and ctx.s_max < np.iinfo(arr.dtype).max):
                    return 0.0
                return float(np.nanmean(bright_clipping_fraction(arr, _XY_AXES, ctx.cache, nodata=nodata)))
            case _:                          return None


class RasterImageProcessor:
    """Base class for image processors requiring Y and X at the last two axes."""

    NAME:        str = ""
    DESCRIPTION: str = ""
    CHUNK_KIND  = ChunkKind.LEAF
    REQUIRED_PROCESSORS: Tuple[str, ...] = ()
    METRICS:    Tuple[RasterMetricSpec, ...] = ()
    INPUT       = RecordSpec(axes={"X", "Y"}, kinds={"intensity"}, capabilities={"spatial-2d"})
    OUTPUT      = "features"
    OUTPUT_SCHEMA: Dict[str, Any] = {}
    OUTPUT_SCHEMA_DESCRIPTIONS: Dict[str, str] = {}

    def run_chunk(self, record: Record) -> Dict:
        chunk = record.data.compute() if hasattr(record.data, "compute") else np.asarray(record.data)
        dim_order_out = record.dim_order
        y_ax = dim_order_out.index("Y")
        x_ax = dim_order_out.index("X")
        if y_ax != len(dim_order_out) - 2 or x_ax != len(dim_order_out) - 1:
            other = [i for i in range(chunk.ndim) if i not in (y_ax, x_ax)]
            chunk = chunk.transpose(other + [y_ax, x_ax])
        if not chunk.flags.c_contiguous and chunk.nbytes <= _CONTIGUOUS_COPY_MAX_BYTES:
            chunk = np.ascontiguousarray(chunk)
        features = record.features
        nan_frac = features.get(MetricNames.NAN_FRACTION)
        finite_count = features.get(MetricNames.FINITE_PIXEL_COUNT)
        nodata = _effective_nodata(chunk, resolve_nodata(record.meta, chunk.dtype), finite_count, nan_frac)
        all_nan = (chunk.size > 0 and nan_frac == 1.0) if nan_frac is not None else _is_all_nan(chunk)
        all_invalid = all_nan or (chunk.size > 0 and finite_count == 0)
        ctx = MetricContext(
            s_min=features.get(MetricNames.MIN_INTENSITY),
            s_max=features.get(MetricNames.MAX_INTENSITY),
            all_nan=all_nan,
            all_invalid=all_invalid,
            nodata=nodata,
        )
        return {
            spec.name: val
            for spec in self.METRICS
            if (val := numpy_image_compute(spec, chunk, ctx)) is not None
        }

    def get_aggregation(self, name: str):
        spec = next((s for s in self.METRICS if s.name == name), None)
        if spec is None:
            return None
        return lambda rows, g_dims: spec.aggregate_rows(spec, rows)


class QualityMetricsProcessor(RasterImageProcessor):
    NAME        = "raster-quality"
    DESCRIPTION = "Computes no-reference image quality metrics (sharpness, noise, spectral characteristics, clipping) over the 2D spatial extent of each image."
    REQUIRED_PROCESSORS = ("raster-basic",)
    # Cosmetic order only - actual widget order is qualityMetricRank in quality_metrics.js
    # (kept in sync by hand); parquet columns get alphabetized upstream regardless.
    METRICS = (
        RasterMetricSpec(name="laplacian_variance", data_type=np.float32, aggregate_rows=_weighted_mean_agg,
                         description="High-frequency content measure. Blur and heavy compression push values down; sharpness, noise, and fine texture push values up. A smooth, featureless scene will score low regardless of focus quality. Clipped pixels inflate the score."),
        RasterMetricSpec(name="spectral_slope", data_type=np.float32, aggregate_rows=_weighted_mean_agg,
                         description="Log-log slope of the radially averaged power spectrum, fit over the mid-frequency band (5–40% of Nyquist). Typical range: −2 to −4. Closer to 0 indicates noise or uniform content. More negative values indicate blur or stronger low-frequency dominance."),
        RasterMetricSpec(name="dark_clipping_fraction", data_type=np.float32, aggregate_rows=_weighted_mean_agg,
                         description="Fraction of pixels at the dtype's minimum representable value (0 for unsigned integers; NaN for float). Detects underexposure, background, and nodata at the dark end."),
        RasterMetricSpec(name="bright_clipping_fraction", data_type=np.float32, aggregate_rows=_weighted_mean_agg,
                         description="Fraction of pixels at the dtype's maximum representable value (integer types only; NaN for float). Detects sensor saturation at the dtype ceiling."),
    )
    OUTPUT_SCHEMA = {m.name: m.data_type for m in METRICS}
    OUTPUT_SCHEMA_DESCRIPTIONS = {m.name: m.description for m in METRICS}
