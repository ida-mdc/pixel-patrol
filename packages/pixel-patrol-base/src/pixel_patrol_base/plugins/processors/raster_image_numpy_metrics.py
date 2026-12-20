"""Image-specific metric kernels (Y, X at last two axes).

All kernels operate tile-by-tile (one 2-D plane at a time) so working memory
stays bounded (~10–25 MB) regardless of image dimensions or leading axes, while
computing in float64 to avoid narrow-float overflows on large pixel values.
"""

from functools import lru_cache
from typing import Any, Dict, Optional, Tuple

import numpy as np


# Spatial (Y, X) axes within any (..., H, W) array.
_XY_AXES = (-2, -1)

# Internal spatial tile sizes (purely inside the kernels; no effect on pipeline chunking).
_LAP_TILE = 512
_WELCH_TILE = 512
# Avoid ~98% redundant overlap when a dim is barely above 512 (e.g. 520x696 microscopy).
_WELCH_SINGLE_LIMIT = 768
_WELCH_BATCH_PIXELS = 4 * _WELCH_TILE * _WELCH_TILE  # ~4 tiles of 512x512 (~20 MB working RAM)
_STRIP_PIXELS = 512 * 512  # caps row-strip working memory to ~256 KB–2 MB for any aspect ratio

# Spectral slope frequency band (cycles/pixel; Nyquist = 0.5) and radial bin count.
_SPECTRAL_F_MIN = 0.05
_SPECTRAL_F_MAX = 0.40
_SPECTRAL_N_BINS = 24
_SPECTRAL_MIN_VALID_BINS = 6
_SPECTRAL_MIN_TILE_VALID_FRAC = 0.5

# Thresholds beyond which float64 squaring can overflow or underflow.
_F64_MAX_SAFE = 1e140
_F64_MIN_SAFE = 1e-140


def _tile_starts(length: int, tile: int) -> Tuple[int, ...]:
    """Evenly spaced start indices covering [0, length) with tiles of size ``tile``."""
    if length <= tile:
        return (0,)
    n_tiles = (length + tile - 1) // tile
    return tuple(int(v) for v in np.linspace(0, length - tile, n_tiles, dtype=int))


def _finite_abs_max_f64(plane: np.ndarray, nodata: Any = None) -> Optional[float]:
    """Maximum absolute finite (non-nodata) value in a float64 2-D plane, or None if no valid pixels."""
    if nodata is None:
        lo = float(plane.min())
        hi = float(plane.max())
        if np.isfinite(lo) and np.isfinite(hi):
            return max(abs(lo), abs(hi))
    max_abs: Optional[float] = None
    h, w = plane.shape
    step = max(1, _STRIP_PIXELS // max(w, 1))
    for y in range(0, h, step):
        strip = plane[y:y + step]
        mask = np.isfinite(strip) if nodata is None else (np.isfinite(strip) & (strip != nodata))
        valid = strip[mask]
        if valid.size:
            m = max(abs(float(valid.min())), abs(float(valid.max())))
            if max_abs is None or m > max_abs:
                max_abs = m
    return max_abs


def _f64_scale(plane: np.ndarray, known_abs_max: Optional[float], nodata: Any = None) -> Optional[float]:
    """Rescale factor for float64 planes to prevent squaring overflow/underflow.

    Returns None when no valid finite (non-nodata) pixel exists, 0.0 when all valid
    pixels are zero, 1.0 when safely in range, or max_abs when rescaling is needed.
    """
    if plane.dtype != np.float64:
        return 1.0
    if known_abs_max is not None and _F64_MIN_SAFE <= known_abs_max <= _F64_MAX_SAFE:
        return 1.0
    max_abs = _finite_abs_max_f64(plane, nodata=nodata)
    if max_abs is None or max_abs == 0.0:
        return max_abs
    if max_abs > _F64_MAX_SAFE or max_abs < _F64_MIN_SAFE:
        return max_abs
    return 1.0


def _rfft2_power(arr: np.ndarray) -> np.ndarray:
    """Squared magnitude |rfft2(arr)|^2 computed in-place over the FFT output buffer."""
    fft = np.fft.rfft2(arr, axes=(-2, -1))
    re = fft.real
    im = fft.imag
    np.square(re, out=re)
    np.square(im, out=im)
    re += im
    return re


def _laplacian_variance_plane(
    plane: np.ndarray,
    known_abs_max: Optional[float] = None,
    nodata: Any = None,
) -> float:
    """Exact 5-point Laplacian variance on one 2-D plane via tiled float64 Chan accumulation."""
    h, w = plane.shape
    is_float = np.issubdtype(plane.dtype, np.floating)
    has_invalid = is_float or nodata is not None

    # 8/16-bit integers and float16 have stencil max <= 262,140 (exact/safe in float32),
    # giving ~2x faster stencil ops while variance accumulation stays in float64.
    use_f32 = (not is_float and plane.dtype.itemsize <= 2) or plane.dtype == np.float16
    stencil_dtype = np.float32 if use_f32 else np.float64

    scale = _f64_scale(plane, known_abs_max, nodata=nodata)
    if scale is None:
        return float("nan")
    if scale == 0.0:
        return 0.0

    n_total = 0
    mean_total = 0.0
    m2_total = 0.0

    # Tile the interior (h - 2, w - 2) with a 1-px halo on each side -> bit-for-bit
    # identical stencil to the full-plane 5-point Laplacian, with O(1) memory.
    inner_h = h - 2
    inner_w = w - 2
    single_tile = inner_h <= _LAP_TILE and inner_w <= _LAP_TILE
    four = stencil_dtype(4.0)
    for y0 in range(0, inner_h, _LAP_TILE):
        y1 = min(y0 + _LAP_TILE, inner_h)
        for x0 in range(0, inner_w, _LAP_TILE):
            x1 = min(x0 + _LAP_TILE, inner_w)
            raw_patch = plane[y0:y1 + 2, x0:x1 + 2]
            if scale != 1.0:
                patch = np.array(raw_patch, dtype=np.float64, order="C", copy=True)
                if nodata is not None:
                    patch[raw_patch == nodata] = np.nan
                patch /= scale
            elif nodata is not None:
                patch = np.array(raw_patch, dtype=stencil_dtype, order="C", copy=True)
                patch[raw_patch == nodata] = np.nan
            else:
                patch = np.ascontiguousarray(raw_patch, dtype=stencil_dtype)
            lap = patch[1:-1, :-2] + patch[1:-1, 2:]
            lap += patch[:-2, 1:-1]
            lap += patch[2:, 1:-1]
            lap -= four * patch[1:-1, 1:-1]

            vals = lap.ravel()
            if has_invalid:
                m_b = float(vals.mean(dtype=np.float64))
                if not np.isfinite(m_b):
                    vals = vals[np.isfinite(vals)]
                    if vals.size == 0:
                        continue
                    m_b = float(vals.mean(dtype=np.float64))
            elif not single_tile:
                m_b = float(vals.mean(dtype=np.float64))

            if single_tile:
                var = float(np.var(vals, dtype=np.float64))
                if scale != 1.0 and var != 0.0:
                    var *= scale * scale
                return var

            n_b = int(vals.size)
            m2_b = float(np.var(vals, dtype=np.float64)) * n_b

            if n_total == 0:
                n_total = n_b
                mean_total = m_b
                m2_total = m2_b
            else:
                delta = m_b - mean_total
                n_new = n_total + n_b
                mean_total += delta * (n_b / n_new)
                m2_total += m2_b + delta * delta * (n_total * n_b / n_new)
                n_total = n_new

    if n_total == 0:
        return float("nan")
    var = m2_total / n_total
    if scale != 1.0 and var != 0.0:
        var *= scale * scale
    return float(var)


def laplacian_variance(
    arr: np.ndarray,
    cache: Optional[Dict] = None,
    known_abs_max: Optional[float] = None,
    nodata: Any = None,
) -> np.ndarray:
    """Variance of the discrete Laplacian -- high-frequency content measure.

    Low values reliably indicate blur or heavy compression. High values are
    ambiguous: genuine sharpness, noise, quantization artifacts, and
    transmission errors all produce high scores. Clipped pixels create
    artificial high-frequency edges at clip boundaries and inflate the score;
    check bright_clipping_fraction and dark_clipping_fraction when interpreting.
    """
    h, w = arr.shape[-2], arr.shape[-1]
    if h < 3 or w < 3:
        return np.full(arr.shape[:-2], np.nan, dtype=np.float64)
    planes = arr.reshape(-1, h, w)
    plane_abs_max = known_abs_max if planes.shape[0] == 1 else None
    out = np.empty(planes.shape[0], dtype=np.float64)
    for i in range(planes.shape[0]):
        out[i] = _laplacian_variance_plane(planes[i], known_abs_max=plane_abs_max, nodata=nodata)
    return out.reshape(arr.shape[:-2])


@lru_cache(maxsize=4)
def _spectral_grid(th: int, tw: int):
    """Precompute 2-D Hanning window and linearly spaced radial frequency bins for a (th, tw) tile."""
    win = np.hanning(th)[:, None] * np.hanning(tw)[None, :]

    fy = np.fft.fftfreq(th)
    fx = np.fft.rfftfreq(tw)
    rw = fx.size
    freq = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)

    # Multiplicity of each rfft2 column in full fft2: kx=0 (and Nyquist if tw is even) appear once, interior twice.
    col_mult = np.full(rw, 2.0, dtype=np.float64)
    col_mult[0] = 1.0
    if tw % 2 == 0:
        col_mult[-1] = 1.0
    mult = np.broadcast_to(col_mult[None, :], (th, rw))

    band_mask = (freq >= _SPECTRAL_F_MIN) & (freq <= _SPECTRAL_F_MAX)
    freq_band = freq[band_mask]
    w_band = np.ascontiguousarray(mult[band_mask])

    edges = np.linspace(_SPECTRAL_F_MIN, _SPECTRAL_F_MAX, _SPECTRAL_N_BINS + 1)
    bin_idx = np.clip(np.searchsorted(edges, freq_band, side="right") - 1, 0, _SPECTRAL_N_BINS - 1)

    bin_w = np.bincount(bin_idx, weights=w_band, minlength=_SPECTRAL_N_BINS)
    bin_lf_num = np.bincount(bin_idx, weights=np.log(freq_band) * w_band, minlength=_SPECTRAL_N_BINS)
    with np.errstate(invalid="ignore", divide="ignore"):
        bin_lf = np.where(bin_w > 0, bin_lf_num / bin_w, np.nan)

    return win, band_mask, bin_idx, w_band, bin_w, bin_lf


def _prepare_welch_tile(
    raw_tile: np.ndarray,
    is_float: bool,
    scale: float,
    win: np.ndarray,
    min_valid_frac: float,
    nodata: Any = None,
) -> Optional[np.ndarray]:
    """Center, optionally rescale, and Hanning-window one tile; return None if too sparse."""
    tile = np.array(raw_tile, dtype=np.float64, order="C", copy=True)
    if nodata is not None:
        valid = raw_tile != nodata
        if is_float:
            valid &= np.isfinite(tile)
        n_valid = int(np.count_nonzero(valid))
        if n_valid < 2 or n_valid < min_valid_frac * tile.size:
            return None
        if n_valid == tile.size:
            tile -= float(tile.mean())
        else:
            tile_mean = float(tile[valid].mean())
            tile = np.where(valid, tile - tile_mean, 0.0)
    else:
        tile_mean = float(tile.mean())
        if is_float and not np.isfinite(tile_mean):
            finite = np.isfinite(tile)
            n_finite = int(np.count_nonzero(finite))
            if n_finite < 2 or n_finite < min_valid_frac * tile.size:
                return None
            tile_mean = float(tile[finite].mean())
            tile = np.where(finite, tile - tile_mean, 0.0)
        else:
            tile -= tile_mean

    if scale != 1.0:
        tile /= scale
    tile *= win
    return tile


def _spectral_slope_plane(
    plane: np.ndarray,
    known_abs_max: Optional[float] = None,
    nodata: Any = None,
) -> float:
    """Log-log slope of the radially averaged 2-D Welch power spectrum on one 2-D plane."""
    h, w = plane.shape
    is_float = np.issubdtype(plane.dtype, np.floating)

    # Fast-path constant integer planes in standalone calls (pipeline already checked s_min == s_max).
    if not is_float and nodata is None and known_abs_max is None and plane.min() == plane.max():
        return float("nan")
    scale = _f64_scale(plane, known_abs_max, nodata=nodata)
    if scale is None or scale == 0.0:
        return float("nan")

    th = h if h < _WELCH_SINGLE_LIMIT else _WELCH_TILE
    tw = w if w < _WELCH_SINGLE_LIMIT else _WELCH_TILE
    win, band_mask, bin_idx, w_band, bin_w, bin_lf = _spectral_grid(th, tw)
    if int(np.count_nonzero(bin_w > 0)) < _SPECTRAL_MIN_VALID_BINS:
        return float("nan")

    ys = _tile_starts(h, th)
    xs = _tile_starts(w, tw)
    n_tiles = len(ys) * len(xs)
    batch_size = min(n_tiles, max(1, _WELCH_BATCH_PIXELS // (th * tw)))

    def _accumulate(min_valid_frac: float) -> Tuple[np.ndarray, int]:
        if n_tiles == 1:
            tile = _prepare_welch_tile(plane, is_float, scale, win, min_valid_frac, nodata=nodata)
            if tile is None:
                return np.empty(0), 0
            return _rfft2_power(tile), 1

        psd = np.zeros((th, tw // 2 + 1), dtype=np.float64)
        batch_buf = np.empty((batch_size, th, tw), dtype=np.float64)
        k = 0
        n_used = 0
        for y in ys:
            for x in xs:
                tile = _prepare_welch_tile(
                    plane[y:y + th, x:x + tw], is_float, scale, win, min_valid_frac, nodata=nodata,
                )
                if tile is None:
                    continue
                batch_buf[k] = tile
                k += 1
                n_used += 1
                if k >= batch_size:
                    psd += _rfft2_power(batch_buf).sum(axis=0)
                    k = 0
        if k > 0:
            psd += _rfft2_power(batch_buf[:k]).sum(axis=0)
        return psd, n_used

    # Prefer tiles that are at least 50% valid (avoids artificial step edges at large NaN/nodata borders);
    # fall back to any tile with finite data only if every tile is sparse.
    psd, n_used = _accumulate(_SPECTRAL_MIN_TILE_VALID_FRAC)
    if n_used == 0 and (is_float or nodata is not None):
        psd, n_used = _accumulate(0.0)
    if n_used == 0:
        return float("nan")

    bin_p = np.bincount(bin_idx, weights=psd[band_mask] * w_band, minlength=_SPECTRAL_N_BINS)
    valid = (bin_w > 0) & (bin_p > 0) & np.isfinite(bin_p)
    if int(np.count_nonzero(valid)) < _SPECTRAL_MIN_VALID_BINS:
        return float("nan")

    lf = bin_lf[valid]
    lp = np.log(bin_p[valid] / bin_w[valid])
    lf_c = lf - lf.mean()
    denom = float(np.dot(lf_c, lf_c))
    if denom == 0.0:
        return float("nan")
    return float(np.dot(lf_c, lp - lp.mean()) / denom)


def spectral_slope(
    arr: np.ndarray,
    cache: Optional[Dict] = None,
    known_abs_max: Optional[float] = None,
    nodata: Any = None,
) -> np.ndarray:
    """Log-log slope of the radially averaged power spectrum.

    Computes the 2-D Welch power spectral density across 512x512 (or smaller)
    Hanning-windowed, mean-centered tiles, radially averages power into
    uniformly spaced frequency rings over the mid-frequency band (5-40% of
    Nyquist), and fits log(power) = alpha * log(frequency) + const.

    Blur suppresses high-frequency energy and steepens the slope (more negative).
    Noise adds flat energy across all frequencies and flattens the slope (toward
    zero). This is the only metric in this set that maps blur and noise to
    *opposite directions* on a single axis -- laplacian_variance cannot make
    this distinction.

    Typical values for natural and scientific images: -2 to -4 (well-focused,
    low noise). Blurry images trend toward -4 or steeper. Noisy or
    transmission-error images trend toward -1 or flatter.

    Returns NaN for spatial extents smaller than 32x32, constant planes, or
    where the fit is ill-conditioned.
    """
    h, w = arr.shape[-2], arr.shape[-1]
    if h < 32 or w < 32:
        return np.full(arr.shape[:-2], np.nan, dtype=np.float32)
    planes = arr.reshape(-1, h, w)
    plane_abs_max = known_abs_max if planes.shape[0] == 1 else None
    out = np.empty(planes.shape[0], dtype=np.float32)
    for i in range(planes.shape[0]):
        out[i] = _spectral_slope_plane(planes[i], known_abs_max=plane_abs_max, nodata=nodata)
    return out.reshape(arr.shape[:-2])


def _value_fraction(arr: np.ndarray, target: int, axes: Tuple[int, int], nodata: Any = None) -> np.ndarray:
    """Fraction of valid (non-nodata) integer pixels equal to ``target``."""
    if axes != _XY_AXES:
        if nodata is None:
            return np.mean(arr == target, axis=axes).astype(np.float32)
        valid = arr != nodata
        hits = (arr == target) & valid
        v_sum = np.sum(valid, axis=axes)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(v_sum > 0, np.sum(hits, axis=axes) / v_sum, np.nan).astype(np.float32)
    h, w = arr.shape[-2], arr.shape[-1]
    if h == 0 or w == 0:
        return np.full(arr.shape[:-2], np.nan, dtype=np.float32)
    planes = arr.reshape(-1, h, w)
    total = float(h * w)
    step = max(1, _STRIP_PIXELS // max(w, 1))
    out = np.empty(planes.shape[0], dtype=np.float32)
    for i in range(planes.shape[0]):
        plane = planes[i]
        if nodata is None:
            count = 0
            for y in range(0, h, step):
                count += int(np.count_nonzero(plane[y:y + step] == target))
            out[i] = count / total
        elif target == nodata:
            # Declared nodata pixels are excluded, so no valid pixel can equal target.
            has_valid = False
            for y in range(0, h, step):
                if bool(np.any(plane[y:y + step] != nodata)):
                    has_valid = True
                    break
            out[i] = 0.0 if has_valid else np.nan
        else:
            count = 0
            valid_count = 0
            for y in range(0, h, step):
                strip = plane[y:y + step]
                valid_count += int(np.count_nonzero(strip != nodata))
                count += int(np.count_nonzero(strip == target))
            out[i] = (count / valid_count) if valid_count > 0 else np.nan
    return out.reshape(arr.shape[:-2])


def dark_clipping_fraction(arr: np.ndarray, axes: Tuple[int, int] = _XY_AXES,
                           cache: Optional[Dict] = None, nodata: Any = None) -> np.ndarray:
    """Fraction of valid pixels at the dtype's minimum representable value (0 for unsigned integers).

    Detects underexposure, background/void regions, and undeclared nodata at the dark end.
    Declared nodata pixels are excluded. Returns NaN for floating-point arrays.
    """
    if not np.issubdtype(arr.dtype, np.integer):
        return np.full(arr.shape[:-2], np.nan)
    return _value_fraction(arr, np.iinfo(arr.dtype).min, axes, nodata=nodata)


def bright_clipping_fraction(arr: np.ndarray, axes: Tuple[int, int] = _XY_AXES,
                             cache: Optional[Dict] = None, nodata: Any = None) -> np.ndarray:
    """Fraction of valid pixels at the dtype's maximum representable value (integer types only).

    Detects sensor saturation or storage-format clipping at the dtype ceiling
    (e.g. 255 for uint8, 65535 for uint16). Declared nodata pixels are excluded.
    Returns NaN for floating-point arrays, which have no fixed upper bound.
    """
    if not np.issubdtype(arr.dtype, np.integer):
        return np.full(arr.shape[:-2], np.nan)
    return _value_fraction(arr, np.iinfo(arr.dtype).max, axes, nodata=nodata)
