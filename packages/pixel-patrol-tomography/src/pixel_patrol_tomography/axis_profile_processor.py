"""Mean intensity profiles along X and Y, e.g. to spot dead sensor rows or columns at the image borders."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from pixel_patrol_base.core.contracts import ChunkKind
from pixel_patrol_base.core.record import Record
from pixel_patrol_base.core.specs import RecordSpec

PROFILE_AXES = ("X", "Y")
SIMPLIFIED_CURVE_POINTS = 96
# stored columns per axis: simplified values, x of each value, median of the full profile
STORED_COLUMNS = {
    "X": ("x_profile_columns_mean", "x_profile_columns_index", "x_profile_overall_median"),
    "Y": ("y_profile_rows_mean", "y_profile_rows_index", "y_profile_overall_median"),
}


def get_profile_sum_key(axis: str) -> str:
    """Private leaf-row key: read by the aggregation only, never written to the table."""
    return f"_{axis.lower()}_profile_sum"


def get_profile_count_key(axis: str) -> str:
    """Private leaf-row key: read by the aggregation only, never written to the table."""
    return f"_{axis.lower()}_profile_count"


def compute_axis_sums(
    arr: np.ndarray, axis_index: int
) -> tuple[np.ndarray, np.ndarray]:
    """Get an image (chunk) and calculate the sum and count of the finite pixels over all axes except axis_index."""
    other_axes = tuple(index for index in range(arr.ndim) if index != axis_index)
    if np.issubdtype(arr.dtype, np.floating):
        finite = np.isfinite(arr)
        sums = np.sum(arr, axis=other_axes, where=finite, dtype=np.float64)
        counts = np.sum(finite, axis=other_axes, dtype=np.int64)
    else:
        sums = np.sum(arr, axis=other_axes, dtype=np.float64)
        # the number of pixels is determined by the array shape: total pixel count / dim_size
        counts = np.full(
            shape=arr.shape[axis_index],
            fill_value=arr.size // arr.shape[axis_index],
            dtype=np.int64,
        )
    return sums, counts


def find_edges_of_gaps(is_not_finite: np.ndarray) -> set[int]:
    # keep the first and last point of each gap (run of consecutive non-finite points)
    # 1 where non-finite, with a 0 on both sides so that gaps at the ends of the curve also have a start and an end
    is_gap = np.concatenate(([0], is_not_finite.astype(int), [0]))
    # positions where the value changes: alternately the start of a gap and the position after its end
    gap_start_or_end = np.flatnonzero(np.diff(is_gap))
    gap_starts = gap_start_or_end[0::2]
    gap_ends = gap_start_or_end[1::2] - 1
    gap_edges = set(gap_starts) | set(gap_ends)
    return gap_edges


def simplify_curve_to_n_points(values: np.ndarray, max_points: int = SIMPLIFIED_CURVE_POINTS) -> tuple[
    np.ndarray[tuple[int], np.dtype[np.integer]],
    np.ndarray[tuple[int], np.dtype[np.floating]],
]:
    """Simplify a curve, so that it has fewer values, thereby compressing it.

    Uses the Ramer-Douglas-Peucker algorithm [1] with a set budget of points. This algorithm
    works by iteratively finding the segment that has the worst deviation between straight line and
    actual curve.

    NaN/Inf values are not simplified: the point budget is used for the finite values only. The first and last point
    of each run of non-finite values is kept additionally, so that gaps stay visible and keep their extent. This could
    baloon the storage size for outlier cases (eg. when every other row is NaN or Inf), but this should be rare
    in practice.

    Returns a 1D int array with the x-positions of the simplified curve and
    a 1D float array with the y-positions of it.

    [1]: https://en.wikipedia.org/wiki/Ramer%E2%80%93Douglas%E2%80%93Peucker_algorithm
    """
    if len(values) <= max_points:
        return np.arange(len(values)), values

    is_finite = np.isfinite(values)
    positions = np.flatnonzero(is_finite)  # x positions of the finite values
    finite_values = values[positions]

    def push_worst_point(start: int, stop: int) -> tuple[float, int, int, int] | None:
        """Find the point that deviates the most from the segment connecting start and end points."""
        if stop - start < 2:  # segment with two points not divisible
            return None
        # start and stop are indices into positions/finite_values, so the x-distance is not their difference
        slope = (finite_values[stop] - finite_values[start]) / (positions[stop] - positions[start])
        # y values of the line for each segment x
        line = finite_values[start] + slope * (positions[start + 1 : stop] - positions[start])
        # how much do the actual curve values deviate from the straight line?
        deviations = np.abs(finite_values[start + 1 : stop] - line)
        # whats the x offset of the most deviating point within the segment (start+1...end-1)
        worst_x_offset = int(np.argmax(deviations))
        worst_deviation_value = float(deviations[worst_x_offset])
        worst_x = start + 1 + worst_x_offset
        candidate = (worst_deviation_value, start, worst_x, stop)
        return candidate

    # indices (into positions) of the finite points in the simplified curve; empty if there is no finite value
    kept = {0, len(positions) - 1} if len(positions) else set()
    # (deviation, start, worst, stop) per segment
    candidates: list[tuple[float, int, int, int]] = []
    candidate = push_worst_point(0, len(positions) - 1)
    if candidate: candidates.append(candidate)

    while candidates and len(kept) < max_points:
        # pick the segment with the largest deviation
        # max(list[tuple]) starts with the first value in each tuple, worst_deviation_value
        best = max(candidates)
        candidates.remove(best)
        _, start_seg, worst_seg, stop_seg = best
        kept.add(worst_seg)  # add the x position of the worst point to the kept points
        # search again for the most deviation point in the two new segments formed by splitting
        # the curve here
        candidate = push_worst_point(start_seg, worst_seg)
        if candidate: candidates.append(candidate)
        candidate = push_worst_point(worst_seg, stop_seg)
        if candidate: candidates.append(candidate)

    gap_edges = find_edges_of_gaps(is_not_finite=~is_finite)
    # merge indices that are kept with indices of the gap start/ends
    kept_finite_x = set(positions[sorted(kept)])
    kept_points_and_gap_ends = sorted(kept_finite_x | gap_edges)
    indices = np.array(kept_points_and_gap_ends, dtype=int)
    return indices, values[indices]


def merge_axis_profiles(rows: list[dict[str, Any]], axis: str) -> np.ndarray | None:
    """Aggregate mean profile of leaf rows into the profile of the whole image."""
    sums_key = get_profile_sum_key(axis)
    counts_key = get_profile_count_key(axis)
    offset_key = f"dim_{axis.lower()}"

    rows = [row for row in rows if sums_key in row and counts_key in row]
    if not rows:
        return None

    starts = [int(row.get(offset_key) or 0) for row in rows]
    origin = min(starts)
    stop = max(start + len(row[sums_key]) for start, row in zip(starts, rows))

    # initialize empty arrays for sum and counts
    image_sums = np.zeros(stop - origin, dtype=np.float64)
    image_counts = np.zeros(stop - origin, dtype=np.int64)

    # aggregate the leaf sums and counts into image sums and counts
    for leaf_start, row in zip(starts, rows):
        leaf_sums = np.asarray(row[sums_key], dtype=np.float64)
        leaf_counts = np.asarray(row[counts_key], dtype=np.int64)

        # add sum|counts of leaf to the one of the whole image
        window = slice(leaf_start - origin, leaf_start - origin + len(leaf_sums))
        image_sums[window] += leaf_sums
        image_counts[window] += leaf_counts

    # TODO downsample, because this would blow up for large (30k px) images...
    with np.errstate(invalid="ignore", divide="ignore"):
        profile = (image_sums / image_counts).astype(np.float32)
    simplified_profile = simplify_curve_to_n_points(profile)
    return profile


class AxisProfileProcessor:
    """Per-column (X) and per-row (Y) mean intensity, averaged over all other dimensions of the image.

    Each leaf block contributes its per-coordinate pixel sums and finite-pixel counts; the aggregation adds them up
    at their global X/Y offsets and divides once. No slicing along X or Y is needed. The profiles are only stored
    in the global row (obs_level 0), not per slice.
    """

    NAME = "axis-profile"
    DESCRIPTION = (
        "Computes mean intensity profiles along X (per column) and Y (per row), averaged over all other "
        "dimensions, e.g. to spot dead sensor rows or columns at the image borders."
    )
    CHUNK_KIND = ChunkKind.LEAF
    INPUT = RecordSpec(axes={"X", "Y"}, kinds={"intensity"})
    OUTPUT = "features"

    OUTPUT_SCHEMA: dict[str, Any] = {
        "x_profile_columns_mean": np.ndarray,
        "x_profile_columns_index": np.ndarray,
        "x_profile_overall_median": float,
        "y_profile_rows_mean": np.ndarray,
        "y_profile_rows_index": np.ndarray,
        "y_profile_overall_median": float,
    }
    OUTPUT_SCHEMA_DESCRIPTIONS: dict[str, str] = {
        "x_profile_columns_mean": (
            "Mean intensity of every column (one value per X coordinate), averaged over Y and all other dimensions "
            "(NaN/Inf ignored). Dead or hot columns show up as dips or spikes. Only per image, not per slice. "
            f"Profiles with more than {SIMPLIFIED_CURVE_POINTS} values are simplified; the X coordinate of each "
            "stored value is then in x_profile_columns_index."
        ),
        "x_profile_columns_index": (
            "X coordinate of each value in x_profile_columns_mean. Empty if the profile has at most "
            f"{SIMPLIFIED_CURVE_POINTS} values and is stored unchanged (coordinates 0, 1, 2, ...)."
        ),
        "x_profile_overall_median": (
            "Median of the full (not simplified) X profile, NaN/Inf ignored. Used to show profiles relative to "
            "the typical intensity of the image."
        ),
        "y_profile_rows_mean": (
            "Mean intensity of every row (one value per Y coordinate), averaged over X and all other dimensions "
            "(NaN/Inf ignored). Dead or hot rows show up as dips or spikes. Only per image, not per slice. "
            f"Profiles with more than {SIMPLIFIED_CURVE_POINTS} values are simplified; the Y coordinate of each "
            "stored value is then in y_profile_rows_index."
        ),
        "y_profile_rows_index": (
            "Y coordinate of each value in y_profile_rows_mean. Empty if the profile has at most "
            f"{SIMPLIFIED_CURVE_POINTS} values and is stored unchanged (coordinates 0, 1, 2, ...)."
        ),
        "y_profile_overall_median": (
            "Median of the full (not simplified) Y profile, NaN/Inf ignored. Used to show profiles relative to "
            "the typical intensity of the image."
        ),
    }
    OUTPUT_SCHEMA_PATTERNS: list[tuple] = []

    def run_chunk(self, record: Record) -> dict[str, Any]:
        arr = (
            record.data.compute()
            if hasattr(record.data, "compute")
            else np.asarray(record.data)
        )
        if arr.size == 0:
            return {}
        row: dict[str, Any] = {}
        for axis in PROFILE_AXES:
            axis_idx = record.dim_order.index(axis)
            sums, counts = compute_axis_sums(arr, axis_idx)
            for column in STORED_COLUMNS[axis]:
                row[column] = None  # placeholder, gets filled by get_aggregation()
            row[get_profile_sum_key(axis)] = sums
            row[get_profile_count_key(axis)] = counts
        return row

    def get_aggregation(
        self, name: str
    ) -> Callable[[list[dict[str, Any]], dict[str, Any]], Any] | None:
        axis = next(
            (axis for axis in PROFILE_AXES if get_profile_column(axis) == name), None
        )
        if axis is None:
            return None
        return lambda rows, group_dims: (
            None if group_dims else merge_axis_profiles(rows, axis)
        )
