"""Slice views processor - a few larger 2D slices of ONE image, stored in the table so the report can show them.

X and Y span every slice and C counts the channels; every other axis with more than one position is a stack axis,
whatever it is called. Per channel: XY planes at a handful of positions along each stack axis, the side views through the
middle of the image along Z (only an image with a Z axis has them).
(The squares that stand out are rows of their own: see window_processor.)
Memory chunks each contribute the pieces they hold; ``get_aggregation`` stitches them, stretches every channel to one grey
range and packs the PNGs into a single blob (see ``unpack``).
"""

import io
import json
import struct
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from pixel_patrol_base.core.contracts import ChunkKind
from pixel_patrol_base.core.record import Record
from pixel_patrol_base.core.specs import RecordSpec

MAX_PX = 512          # long side of a stored slice
MAX_PLANES = 16       # XY planes stored per channel in all, shared out over the stack axes by their length
PICTURES = 256        # XY pictures stored in all: with many channels each gets fewer planes, down to the middle one
MIN_POSITIONS = 3     # positions along a stack axis, as far as it is long enough
MAGIC = b"PPSV"
PLANE = ("Y", "X")    # rows, columns of every slice
CHANNEL = "C"
DEPTH = "Z"             # the axis side views are cut along


def _spread(size: int, n: int) -> List[int]:
    """n positions spread over an axis, each at the middle of an equal band."""
    n = min(n, size)
    return [int((i + 0.5) * size / n) for i in range(n)]


def plane_budget(sizes: Dict[str, int]) -> int:
    """XY planes per channel: MAX_PLANES, fewer when there are so many channels that the pictures of all of them would be too many."""
    return max(1, min(MAX_PLANES, PICTURES // max(1, sizes.get(CHANNEL, 1))))


def positions_per_axis(sizes: Dict[str, int], budget: Optional[int] = None) -> Dict[str, int]:
    """How many positions each stack axis is shown at. The planes make a cross (one axis moves, the others stay in the middle), so
    n axes with k_a positions give 1 + sum(k_a - 1) planes. Every axis gets MIN_POSITIONS (or all it has); the rest of the budget goes to
    the axis with the most unseen planes per shown one, so longer axes get more and a short one is shown completely."""
    stack = stack_axes(sizes)
    budget = plane_budget(sizes) if budget is None else budget
    count = {a: min(sizes[a], MIN_POSITIONS if 1 + (MIN_POSITIONS - 1) * len(stack) <= budget else 1) for a in stack}
    while 1 + sum(k - 1 for k in count.values()) < budget:
        open_axes = [a for a in stack if count[a] < sizes[a]]
        if not open_axes:
            break
        count[max(open_axes, key=lambda a: sizes[a] / count[a])] += 1
    return count


def stack_axes(sizes: Dict[str, int]) -> List[str]:
    return [a for a, n in sizes.items() if a not in (*PLANE, CHANNEL) and n > 1]


def depth_axis(stack: List[str]) -> Optional[str]:
    return DEPTH if DEPTH in stack else None


def plan(sizes: Dict[str, int]) -> List[dict]:
    """The slices to store for an image of these sizes: {id, kind, c, pos, at, fixed}.
    ``pos`` is the position along each stack axis; side views name the depth ``axis`` they run along."""
    stack = stack_axes(sizes)
    depth = depth_axis(stack)
    spread = {a: _spread(sizes[a], k) for a, k in positions_per_axis(sizes).items()}
    mid = {a: positions[len(positions) // 2] for a, positions in spread.items()}
    planes = [mid] + [{**mid, a: p} for a in stack for p in spread[a] if p != mid[a]]   # one axis moves, the others stay in the middle

    def spec(kind, c, pos, k=None, at=None, free=(), **extra):
        label = ":".join([kind, str(c), *(f"{a}{pos[a]}" for a in stack), *([] if k is None else [str(k)])])
        fixed = {CHANNEL: c, **{a: p for a, p in pos.items() if a not in free}, **extra.pop("fixed", {})}
        return {"id": label, "kind": kind, "c": c, "pos": pos, "at": at, "fixed": fixed, **({} if k is None else {"k": k}), **extra}

    specs = []
    for c in range(sizes.get(CHANNEL, 1)):
        specs += [spec("xy", c, pos) for pos in planes]
        if depth:
            specs.append(spec("xd", c, mid, at=sizes["Y"] // 2, free=(depth,), axis=depth, fixed={"Y": sizes["Y"] // 2}))
            specs.append(spec("yd", c, mid, at=sizes["X"] // 2, free=(depth,), axis=depth, fixed={"X": sizes["X"] // 2}))
    return specs


def _axes(kind: str, depth: Optional[str]) -> tuple:
    """Rows, columns of a kind of slice."""
    return {"xy": PLANE, "xd": (depth, "X"), "yd": ("Y", depth)}[kind]




def _where(spec: dict) -> tuple:
    return tuple(sorted(spec["pos"].items()))


def _cut(data: np.ndarray, order: str, origin: tuple, fixed: Dict[str, int], keep: tuple) -> Optional[np.ndarray]:
    """The 2D piece of this chunk (rows, columns = keep) at the fixed positions; None if the chunk does not hold them."""
    for axis in reversed(range(len(order))):
        letter = order[axis]
        if letter in keep:
            continue
        if letter in fixed:
            local = fixed[letter] - origin[axis]
            if not 0 <= local < data.shape[axis]:
                return None
            data = np.take(data, local, axis=axis)
        else:
            data = data.mean(axis=axis)          # e.g. the colour samples of an RGB image
    rest = [d for d in order if d in keep]
    return data if rest == list(keep) else data.T


def _scaled(origin: int, size: int, scale: float) -> tuple[int, int]:
    """Output span of a chunk piece; neighbouring pieces telescope, so they meet without gaps."""
    return round(origin * scale), round((origin + size) * scale)


def _shrink(piece: np.ndarray, rows: int, cols: int) -> np.ndarray:
    if piece.shape == (rows, cols):
        return piece
    return np.asarray(Image.fromarray(piece.astype(np.float32), mode="F").resize((cols, rows), Image.BOX))


def _grey_range(canvases: List[np.ndarray]) -> tuple[float, float]:
    values = np.concatenate([c[np.isfinite(c)].ravel()[::7] for c in canvases] or [np.zeros(1)])
    lo, hi = (float(v) for v in np.percentile(values, (0.5, 99.5))) if values.size else (0.0, 1.0)
    return lo, max(hi, lo + 1e-9)


def _png(plane: np.ndarray, lo: float, hi: float) -> bytes:
    grey = np.clip((np.nan_to_num(plane, nan=lo) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(grey).save(out, format="PNG", optimize=True)
    return out.getvalue()


def _assemble(rows: List[Dict]) -> Optional[bytes]:
    canvases: Dict[str, np.ndarray] = {}
    specs: Dict[str, dict] = {}
    for row in rows:
        for patch in row.get("__patches__", []):
            specs[patch["spec"]["id"]] = patch["spec"]
            canvas = canvases.setdefault(patch["spec"]["id"], np.full(patch["shape"], np.nan, np.float32))
            r, c = patch["r0"], patch["c0"]
            canvas[r:r + patch["arr"].shape[0], c:c + patch["arr"].shape[1]] = patch["arr"]
    if not canvases:
        return None
    ranges = {c: _grey_range([canvases[i] for i in canvases if specs[i]["c"] == c]) for c in {s["c"] for s in specs.values()}}
    header, blobs, offset = [], [], 0
    for i, spec in sorted(specs.items(), key=lambda kv: (kv[1]["c"], kv[1]["kind"], _where(kv[1]))):
        lo, hi = ranges[spec["c"]]
        blob = _png(canvases[i], lo, hi)
        header.append({k: v for k, v in spec.items() if k != "fixed"} |
                      {"h": canvases[i].shape[0], "w": canvases[i].shape[1], "lo": lo, "hi": hi, "offset": offset, "length": len(blob)})
        blobs.append(blob)
        offset += len(blob)
    head = json.dumps({"slices": header}).encode()
    return MAGIC + struct.pack("<I", len(head)) + head + b"".join(blobs)


def unpack(blob: bytes) -> tuple[List[dict], bytes]:
    """The slice list (with offset/length into the returned PNG bytes) of a ``slice_views`` blob."""
    assert blob[:4] == MAGIC
    (n,) = struct.unpack("<I", blob[4:8])
    return json.loads(blob[8:8 + n])["slices"], blob[8 + n:]


def _windows(spec: dict, full: Dict[str, int]) -> list:
    """Per axis of the slice (rows, columns): (start, stop, scale) of what is stored: all of it, shrunk to MAX_PX."""
    keep = _axes(spec["kind"], spec.get("axis"))
    scale = min(1.0, MAX_PX / max(full[a] for a in keep))
    return [(0, full[a], scale) for a in keep]


def _patch(spec: dict, piece: np.ndarray, origin: Dict[str, int], full: Dict[str, int]) -> Optional[dict]:
    """The part of a slice that this chunk holds, placed on the slice's canvas (a slice may straddle chunks)."""
    spans = []
    for axis, (letter, (lo, hi, scale)) in enumerate(zip(_axes(spec["kind"], spec.get("axis")), _windows(spec, full))):
        a0, a1 = max(lo, origin[letter]), min(hi, origin[letter] + piece.shape[axis])
        if a1 <= a0:
            return None
        out0, out1 = _scaled(a0 - lo, a1 - a0, scale)
        if out1 <= out0:
            return None
        spans.append((a0 - origin[letter], a1 - origin[letter], out0, out1, max(1, round((hi - lo) * scale))))
    (ra, rb, r0, r1, rows), (ca, cb, c0, c1, cols) = spans
    arr = _shrink(np.asarray(piece[ra:rb, ca:cb], dtype=np.float32), r1 - r0, c1 - c0)
    return {"spec": {k: v for k, v in spec.items() if k != "fixed"}, "r0": r0, "c0": c0, "shape": (rows, cols), "arr": arr}


class SliceViewsProcessor:
    NAME        = "slice-views"
    DESCRIPTION = ("A few larger 2D slices of one image (XY at several positions along each stack axis and side views through the middle; per channel) "
                   "stored as PNGs in one column, so the report can show the image without the file.")
    CHUNK_KIND  = ChunkKind.MEMORY
    OPT_IN      = True   # large; only for one image: `pixel-patrol process <file>` switches it on
    INPUT       = RecordSpec(axes={"X", "Y"}, kinds={"intensity"}, capabilities={"spatial-2d"})
    OUTPUT      = "features"
    OUTPUT_SCHEMA = {"slice_views": bytes}
    OUTPUT_SCHEMA_DESCRIPTIONS = {"slice_views": "PNG slices of the image (planes and side views), packed; see slice_views_processor.unpack."}

    def run_chunk(self, record: Record) -> Dict[str, Any]:
        order = record.dim_order.upper()
        full = dict(zip(order, record.meta.get("full_shape", record.data.shape)))
        origin = tuple(record.meta.get(f"dim_{d.lower()}", 0) for d in order)
        data = record.data.compute() if hasattr(record.data, "compute") else np.asarray(record.data)
        at = dict(zip(order, origin))
        patches = []
        for spec in plan(full):
            piece = _cut(data, order, origin, spec["fixed"], _axes(spec["kind"], spec.get("axis")))
            patch = _patch(spec, piece, at, full) if piece is not None else None
            if patch:
                patches.append(patch)
        return {"__patches__": patches}

    def get_aggregation(self, name: str):
        if name not in self.OUTPUT_SCHEMA:
            return None
        return lambda rows, g_dims: _assemble(rows)
