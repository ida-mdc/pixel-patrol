"""Window processor - the most telling tiles of ONE image, with their pixels.

A window is one tile. Its row is the tile's own row (its statistics are of the whole tile) plus pictures of it:
``window_tile``, the whole tile reduced to at most WINDOW_PX across, and ``window_pixels``, a WINDOW_PX square cut from
it at full resolution, placed where the tile is most like the reason it was picked (the most detailed part of the most
detailed tile, the smoothest of the smoothest, the noisiest, the highest-contrast, ...). Empty background is never picked. A tile no larger than WINDOW_PX is its own picture and
has no crop. Two side views through the middle of the crop run along Z. The rows have ``type = "window"``.

Each memory chunk ranks its tiles once their statistics are done, at a few positions along the stack axis and per
channel together, and builds the rows of the ones worth looking at, so the rest of the image's pixels are never kept.
An image in several chunks gets the best of what the chunks offer: ``get_rows`` chooses again among the offered rows, on the
statistics they carry, and drops the rest. Nothing is recomputed there.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import warnings

import numpy as np

from pixel_patrol_base.config import SPRITE_SIZE
from pixel_patrol_base.core.contracts import ChunkKind
from pixel_patrol_base.core.record import Record
from pixel_patrol_base.core.specs import RecordSpec
from pixel_patrol_base.plugins.processors.raster_processor import MetricNames
from pixel_patrol_base.plugins.processors.slice_views_processor import (
    CHANNEL, PLANE, _cut, _spread, depth_axis, positions_per_axis, stack_axes)

WINDOW_PX = SPRITE_SIZE        # edge of the pictures kept of a tile: its reduced thumbnail, and the crop at full resolution
KEEP = 64                      # windows kept in all, shared out over the positions along the stack axis
SHARE = 8                      # of the tiles a position has, at most one in SHARE is kept, so no position is nearly all windows
APART = 1.5                    # tiles picked are at least this many tiles apart: never next to each other
SIDE_SPAN = WINDOW_PX // 4     # planes along Z a side view covers, centred on the window
FEATURES = (MetricNames.MEAN_INTENSITY, "laplacian_variance", MetricNames.STD_INTENSITY, "spectral_slope")      # brightness, detail, contrast, noise (the last is optional)
REQUIRED = 3                   # of FEATURES: without the quality metrics a tile can still be ranked on these
REASONS = ("most detail", "smoothest", "noisiest", "most contrast")        # what the tiles are picked for, besides a typical one and variety


def _zscores(f: np.ndarray) -> np.ndarray:
    """Each column on its own scale; a column nothing is known of stays NaN."""
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean, std = np.nanmean(f, axis=0), np.nanstd(f, axis=0)
    return (f - mean) / np.where(std > 1e-9, std, 1)


def blank_tiles(rows: Dict[int, Dict[tuple, dict]]) -> set:
    """Tiles with nothing in them: every pixel has the one lowest value of the image (in every channel). Whatever else a tile holds is signal.
    The viewer marks the same tiles (`blankTiles` in plugin_image.js); they are never picked, or they would always be the smoothest."""
    blank = None
    for by in rows.values():
        lowest = min((r["min_intensity"] for r in by.values() if r.get("min_intensity") is not None), default=None)
        here = {t for t, r in by.items() if lowest is not None and r.get("min_intensity") == lowest and r.get("max_intensity") == lowest}
        blank = here if blank is None else blank & here
    return blank or set()


def choose_windows(features: Dict[Any, tuple], positions: Dict[Any, tuple], keep: int = KEEP, apart: float = 0, blank: Sequence = ()) -> Dict[Any, dict]:
    """Pick the windows worth a closer look: the most detailed, the smoothest, the noisiest and the highest-contrast tile (each with its
    reason), a typical one, then whatever adds variety, in feature space and across the image. The `blank` tiles are never picked.
    Windows closer than `apart` on both axes would overlap, so only one of them is taken; fewer than `keep` come back when no more fit.
    {window: {"why", "rank"}}, rank = order of picking. A feature is (brightness, detail, contrast, noise); noise may be NaN."""
    sites = list(features)
    f = np.array([features[k] for k in sites], dtype=float)
    z = np.nan_to_num(_zscores(f))
    raw = np.array([positions[k] for k in sites], dtype=float)
    xy = (raw - raw.min(0)) / np.where(np.ptp(raw, axis=0) > 0, np.ptp(raw, axis=0), 1)
    shown = np.array([k not in set(blank) for k in sites])         # blank tiles score -inf: never taken
    chosen: Dict[Any, dict] = {}

    def overlaps(i: int) -> bool:
        return any(np.all(np.abs(raw[i] - raw[j]) < apart) for j, k in enumerate(sites) if k in chosen)

    def take(why: str, score: np.ndarray) -> bool:
        if len(chosen) >= keep:
            return False
        score = np.where(shown & np.isfinite(score), score, -np.inf)
        for i in np.argsort(-score):                       # best window not yet taken, clear of those taken
            if score[i] == -np.inf:
                return False
            if sites[i] not in chosen and not overlaps(i):
                chosen[sites[i]] = {"why": why, "rank": len(chosen)}
                return True
        return False
    take("most detail", f[:, 1]); take("smoothest", -f[:, 1]); take("noisiest", f[:, 3]); take("most contrast", f[:, 2])
    take("typical", -np.linalg.norm(z - np.median(z[shown], axis=0), axis=1) if shown.any() else np.zeros(len(sites)))
    while len(chosen) < min(keep, len(sites)):             # farthest from everything chosen so far; no reason to give
        taken = [i for i, k in enumerate(sites) if k in chosen]
        far = np.array([min(np.linalg.norm(np.append(z[i], 2 * xy[i]) - np.append(z[j], 2 * xy[j])) for j in taken) for i in range(len(sites))])
        if not take("", far):
            break
    return chosen


def _positions_along(sizes: Dict[str, int], axis: Optional[str]) -> List[Optional[int]]:
    """Where windows are kept along the stack axis: every position the planes are shown at."""
    return _spread(sizes[axis], positions_per_axis(sizes)[axis]) if axis else [None]


def _where(sizes: Dict[str, int]) -> List[Dict[str, int]]:
    """The planes windows are kept at: every position of the stepping axis, the other stack axes in the middle."""
    stack = stack_axes(sizes)
    stepping = depth_axis(stack) or (stack[0] if stack else None)       # the axis windows are kept at several positions of
    spread = {a: _spread(sizes[a], k) for a, k in positions_per_axis(sizes).items()}
    mid = {a: p[len(p) // 2] for a, p in spread.items()}
    return [{**mid, **({stepping: p} if stepping else {})} for p in _positions_along(sizes, stepping)]


def _covers(row: dict, letter: str, plane: int) -> bool:
    start = row.get(f"dim_{letter.lower()}", 0)
    return start <= plane < start + row.get(f"size_{letter}", 1)


def _averaged_down(a: np.ndarray, axes: Sequence[int]) -> np.ndarray:
    """Each of the given axes reduced to WINDOW_PX by the mean of the pixels that fall into each step; same data type."""
    out = a
    for axis in axes:
        n = out.shape[axis]
        if n <= WINDOW_PX:
            continue
        starts = np.linspace(0, n, WINDOW_PX + 1).astype(int)
        sums = np.add.reduceat(out.astype(np.float64), starts[:-1], axis=axis)
        sums = sums / np.moveaxis(np.diff(starts).reshape((-1,) + (1,) * (out.ndim - 1)), 0, axis)
        out = np.rint(sums).astype(a.dtype) if np.issubdtype(a.dtype, np.integer) else sums.astype(a.dtype)
    return out


# ── where in a tile to cut the crop ───────────────────────────────────────────────────────────

_MAP_PX = 256   # the search for the best square runs on the tile reduced to about this many pixels across


def _block_mean(a: np.ndarray, f: int) -> np.ndarray:
    if f == 1:
        return a
    h, w = a.shape[0] // f * f, a.shape[1] // f * f
    return a[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3))


def _square_means(a: np.ndarray, k: int) -> np.ndarray:
    """The mean of every k x k square of a (summed-area table), indexed by the square's top left corner."""
    c = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def _best_square(tile: np.ndarray, why: str) -> Tuple[int, int]:
    """(row, column) of the WINDOW_PX square of a tile that shows why the tile was picked: the strongest edges for the most detailed,
    the weakest for the smoothest, the most high-frequency energy per edge for the noisiest, the widest spread for the most contrast.
    For a typical tile, the square most like the rest of the tile; for the ones picked for variety, the square least like it."""
    h, w = tile.shape
    t = tile.astype(np.float64)
    t[~np.isfinite(t)] = t[np.isfinite(t)].mean() if np.isfinite(t).any() else 0.0
    f = max(1, -(-max(h, w) // _MAP_PX))
    k = max(1, min(-(-WINDOW_PX // f), h // f, w // f))
    step = np.abs(np.diff(t, axis=0, append=t[-1:])) + np.abs(np.diff(t, axis=1, append=t[:, -1:]))      # edge strength
    if why in ("most detail", "smoothest"):
        score = _square_means(_block_mean(step, f), k) * (1 if why == "most detail" else -1)
    elif why == "noisiest":                                # fine texture without edges: second differences against first differences
        lap = np.abs(np.diff(t, 2, axis=0, append=t[-2:])) + np.abs(np.diff(t, 2, axis=1, append=t[:, -2:]))
        score = _square_means(_block_mean(lap, f), k) / (_square_means(_block_mean(step, f), k) + 1e-3 * (np.ptp(t) or 1.0))
    elif why == "most contrast":
        score = _square_means(_block_mean(t * t, f), k) - _square_means(_block_mean(t, f), k) ** 2           # variance of the square
    else:                                                  # typical / variety: compare every square (brightness, edges, contrast) with the usual one
        mean, edge = _square_means(_block_mean(t, f), k), _square_means(_block_mean(step, f), k)
        feats = np.stack([mean, edge, _square_means(_block_mean(t * t, f), k) - mean ** 2]).reshape(3, -1)
        z = (feats - np.median(feats, axis=1, keepdims=True)) / np.where(feats.std(axis=1, keepdims=True) > 1e-9, feats.std(axis=1, keepdims=True), 1)
        score = np.linalg.norm(z, axis=0).reshape(mean.shape) * (-1 if why == "typical" else 1)
    i, j = np.unravel_index(int(np.argmax(score)), score.shape)
    return min(int(i) * f, h - WINDOW_PX), min(int(j) * f, w - WINDOW_PX)


def _weighted(rows: List[dict], col: str) -> Optional[float]:
    pairs = [(row[col], row.get("num_pixels", 1)) for row in rows if row.get(col) is not None and np.isfinite(row[col])]
    total = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / total if total else None


def _window_features(rows: List[dict]) -> Optional[tuple]:
    values = tuple(_weighted(rows, col) for col in FEATURES)
    return None if any(v is None for v in values[:REQUIRED]) else tuple(np.nan if v is None else v for v in values)


class WindowProcessor:
    NAME        = "windows"
    DESCRIPTION = ("The most telling tiles of one image (most detail, smoothest, noisiest, most contrast, typical, "
                   "and others that differ; never empty background), as rows beside the tiles: the tile's statistics, a picture of the whole tile, "
                   "a crop of it at full resolution where it is most like the reason it was picked, and side views along Z.")
    CHUNK_KIND  = ChunkKind.AFTER_LEAF
    OPT_IN      = True   # for one image: `pixel-patrol process <file>` switches it on
    INPUT       = RecordSpec(axes={"X", "Y"}, kinds={"intensity"}, capabilities={"spatial-2d"})
    OUTPUT      = "features"
    OUTPUT_SCHEMA = {"window_why": str, "window_rank": int, "window_side_from": int, "window_dtype": str, "window_tile": bytes,
                     "window_pixels": bytes, "window_crop_x": int, "window_crop_y": int, "window_side_x": bytes, "window_side_y": bytes}
    OUTPUT_SCHEMA_DESCRIPTIONS = {
        "window_why": "Why the tile was picked (most detail, smoothest, noisiest, most contrast, typical); empty for the ones that add variety.",
        "window_rank": "Order in which the windows of one position were picked.",
        "window_side_from": "First plane along Z of the side views; they run to the last plane the chunk holds within a few planes of the window.",
        "window_dtype": "Data type of window_tile, window_pixels and the side views: the image's own (uint8, uint16, float32, ...); float64 for 64-bit types.",
        "window_tile": "The whole tile as pixels of that type, row by row, reduced (averaged) to at most WINDOW_PX across; a tile that small is kept as it is.",
        "window_pixels": "A WINDOW_PX square of the tile at full resolution, row by row: where the tile is most like the reason it was picked. Empty for a tile no larger than WINDOW_PX.",
        "window_crop_x": "Column of the tile the crop starts at (pixels, from the tile's left edge).",
        "window_crop_y": "Row of the tile the crop starts at (pixels, from the tile's top edge).",
        "window_side_x": "Same data type: the stack through the middle row of the crop (Z down, X across).",
        "window_side_y": "Same data type: the stack through the middle column of the crop (Y down, Z across).",
    }

    def run_chunk(self, record: Record, leaf_rows: Sequence[dict] = ()) -> Dict[str, Any]:
        if not leaf_rows:                      # tiles are ranked on their statistics
            return {}
        order = record.dim_order.upper()
        full = dict(zip(order, record.meta.get("full_shape", record.data.shape)))
        origin = {d: record.meta.get(f"dim_{d.lower()}", 0) for d in order}
        data = record.data.compute() if hasattr(record.data, "compute") else np.asarray(record.data)
        kept = []
        for plane in _where(full):
            kept += self._windows_at(plane, data, order, origin, full, leaf_rows)
        return {"__windows__": kept} if kept else {}

    def _windows_at(self, plane, data, order, origin, full, leaf_rows) -> List[dict]:
        here = [r for r in leaf_rows if all(_covers(r, a, p) for a, p in plane.items())]
        channels = sorted({r.get("dim_c", 0) for r in here})
        edge = max([int(r.get("size_X") or 0) for r in here] or [0])
        per_channel: Dict[int, Dict[tuple, dict]] = {}
        for r in here:
            if r.get("dim_c", 0) in channels and r.get("size_X") == edge and r.get("size_Y") == edge:      # whole tiles only
                per_channel.setdefault(r.get("dim_c", 0), {}).setdefault((r["dim_x"], r["dim_y"]), r)
        sites = set.intersection(*(set(v) for v in per_channel.values())) if per_channel else set()
        if not sites:
            return []
        features = {c: {t: _window_features([row]) for t, row in by.items() if t in sites} for c, by in per_channel.items()}
        if any(f is None for by in features.values() for f in by.values()):
            return []
        features = self._averaged_over_channels(features)
        keep = max(1, min(KEEP // len(_where(full)), -(-len(features) // SHARE)))
        chosen = choose_windows(features, {t: t for t in features}, keep=keep, apart=APART * edge, blank=blank_tiles(per_channel))
        entries = []
        for tile, why in chosen.items():
            pictures = {c: self._tile_pixels(data, order, origin, plane, c, per_channel[c][tile]) for c in channels}
            crop = self._crop_of(pictures[channels[0]], why["why"])      # one place for every channel
            entries += [self._window_row(data, order, origin, plane, c, per_channel[c][tile], pictures[c], crop, why, full) for c in channels]
        return entries

    @staticmethod
    def _averaged_over_channels(features: Dict[int, Dict[tuple, tuple]]) -> Dict[tuple, tuple]:
        """Every channel on its own scale first, so a bright channel does not decide for the others."""
        scaled = []
        for by in features.values():
            f = np.array(list(by.values()), dtype=float)
            scaled.append(dict(zip(by, _zscores(f))))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return {w: tuple(np.nanmean([s[w] for s in scaled], axis=0)) for w in scaled[0]}

    @staticmethod
    def _tile_pixels(data, order, origin, plane, c, row) -> np.ndarray:
        fixed = {**plane, **({CHANNEL: c} if CHANNEL in order else {})}
        picture = _cut(data, order, tuple(origin[d] for d in order), fixed, PLANE)
        x, y = row["dim_x"] - origin["X"], row["dim_y"] - origin["Y"]
        return np.asarray(picture[y:y + int(row["size_Y"]), x:x + int(row["size_X"])])

    @staticmethod
    def _crop_of(tile: np.ndarray, why: str) -> Optional[Tuple[int, int]]:
        """Where the crop starts (row, column) in the tile; None when the tile is no larger than a crop."""
        if max(tile.shape) <= WINDOW_PX:
            return None
        return _best_square(tile, why)

    def _window_row(self, data, order, origin, plane, c, row, tile, crop, why, full) -> dict:
        size = min(WINDOW_PX, *tile.shape)
        cy, cx = crop or (0, 0)
        out = {k: v for k, v in row.items() if not k.startswith("_")}              # the tile's own row, as it is
        out.update({"type": "window", "window_why": why["why"], "window_rank": why["rank"],
                    "window_dtype": _stored_dtype(str(data.dtype)).name,
                    "window_tile": _values(_averaged_down(tile, (0, 1)), data.dtype),
                    "window_pixels": _values(tile[cy:cy + size, cx:cx + size], data.dtype) if crop else None,
                    "window_crop_x": cx if crop else None, "window_crop_y": cy if crop else None})
        depth = depth_axis(stack_axes(full))
        if depth:
            fixed = {**plane, **({CHANNEL: c} if CHANNEL in order else {})}
            x0, y0 = row["dim_x"] + cx, row["dim_y"] + cy
            side_x = self._side(data, order, origin, fixed, depth, "X", y0 + size // 2, x0, size, plane[depth])
            side_y = self._side(data, order, origin, fixed, depth, "Y", x0 + size // 2, y0, size, plane[depth])
            out.update({"window_side_from": (side_x or {}).get("d0"),
                        "window_side_x": _values((side_x or {}).get("plane"), data.dtype),
                        "window_side_y": _values((side_y or {}).get("plane"), data.dtype)})
        return out

    @staticmethod
    def _side(data, order, origin, fixed, depth, along, across_at, start, length, at) -> Optional[dict]:
        """The stack through one line of the crop: rows = depth for X (columns across), columns = depth for Y."""
        other = "Y" if along == "X" else "X"
        keep = (depth, "X") if along == "X" else ("Y", depth)
        piece = _cut(data, order, tuple(origin[d] for d in order), {**fixed, other: across_at}, keep)
        if piece is None:
            return None
        lo = max(at - SIDE_SPAN // 2, origin[depth])
        hi = min(at + SIDE_SPAN // 2, origin[depth] + data.shape[order.index(depth)])
        if along == "X":
            return {"plane": np.asarray(piece[lo - origin[depth]:hi - origin[depth], start - origin["X"]:start - origin["X"] + length]), "d0": lo}
        return {"plane": np.asarray(piece[start - origin["Y"]:start - origin["Y"] + length, lo - origin[depth]:hi - origin[depth]]), "d0": lo}

    def get_rows(self, chunk_rows: List[dict], leaf_rows: List[dict], aggregate, active_dims: List[str]) -> List[dict]:
        """Every chunk offers its own picks; the image keeps the best of them (one choice per plane, across all chunks). Nothing is recomputed:
        the choice runs on the statistics the offered rows already carry."""
        offered = [row for chunk in chunk_rows for row in chunk["__windows__"]]
        rows = self._best_of_all_chunks(offered) if len(chunk_rows) > 1 else offered
        keep = set(active_dims) | {"dim_x", "dim_y"}
        return [{**{k: (None if k.startswith("dim_") and k not in keep else v) for k, v in row.items()}, "obs_level": len(active_dims) + 1}
                for row in rows]

    def _best_of_all_chunks(self, offered: List[dict]) -> List[dict]:
        planes: Dict[tuple, List[dict]] = {}
        for row in offered:
            planes.setdefault(tuple(sorted((k, v) for k, v in row.items() if k.startswith("dim_") and k[4:] not in ("x", "y", "c"))), []).append(row)
        kept = []
        for rows in planes.values():
            per_channel: Dict[int, Dict[tuple, dict]] = {}
            for r in rows:
                per_channel.setdefault(r.get("dim_c", 0), {})[(r["dim_x"], r["dim_y"])] = r
            sites = set.intersection(*(set(by) for by in per_channel.values()))
            features = self._averaged_over_channels({c: {t: _window_features([by[t]]) for t in sites} for c, by in per_channel.items()})
            edge = max(int(r.get("size_X") or 0) for r in rows)
            chosen = choose_windows(features, {t: t for t in features}, keep=max(1, KEEP // len(planes)), apart=APART * edge)
            ranked = sorted(chosen.items(), key=lambda kv: kv[1]["rank"])
            for rank, (tile, why) in enumerate(ranked):
                kept += [{**by[tile], "window_rank": rank} for by in per_channel.values() if by[tile]["window_why"] == why["why"]]    # its crop was cut for this reason
        return kept

    def get_aggregation(self, name: str):
        return None


def _stored_dtype(name: str) -> np.dtype:
    """The image's own type when the browser has an array for it; 64-bit types and the like go as float64."""
    dtype = np.dtype(name)
    return dtype if dtype.name in ("uint8", "int8", "uint16", "int16", "uint32", "int32", "float32") else np.dtype("float64")


def _values(plane: Optional[np.ndarray], dtype) -> Optional[bytes]:
    return np.ascontiguousarray(plane, dtype=_stored_dtype(str(dtype))).tobytes() if plane is not None and plane.size else None
