"""Mean intensity profiles along X and Y, e.g. to spot dead sensor rows or columns at the image borders."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from pixel_patrol_base.core.contracts import ChunkKind
from pixel_patrol_base.core.record import Record
from pixel_patrol_base.core.specs import RecordSpec

from pixel_patrol_tomography.curve_simplification import simplify_curve_to_n_points

PROFILE_AXES = ("X", "Y")
SIMPLIFIED_CURVE_POINTS = 96
# stored columns per axis: simplified values, x of each value, median of the full profile
STORED_COLUMNS = {
    "X": ("x_profile_columns_mean", "x_profile_columns_index", "x_profile_overall_median"),
    "Y": ("y_profile_rows_mean", "y_profile_rows_index", "y_profile_overall_median"),
}

PROFILE_COUNTS_KEY = lambda axis: f"_{axis.lower()}_profile_count"
PROFILE_SUMS_KEY = lambda axis: f"_{axis.lower()}_profile_sum"


def compute_axis_sums(
    arr: np.ndarray, axis_index: int
) -> tuple[np.ndarray, np.ndarray]:
    """Get an image (chunk) and calculate the sum and count of the finite pixels over all axes except axis_index.

    Doing isfinite only for float saves a little time (compute_axis_sums for int only data is 2-3x faster), but
    its also only 45µs vs 112µs (current branching vs. always using isfinite), so neglectable (60s saved for 1M
    images).
    """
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


def merge_axis_profiles(rows: list[dict[str, Any]], axis: str) -> np.ndarray | None:
    """Aggregate mean profile of leaf rows into the profile of the whole image."""
    sums_key = PROFILE_SUMS_KEY(axis)
    counts_key = PROFILE_COUNTS_KEY(axis)
    offset_key = f"dim_{axis.lower()}"

    rows = [row for row in rows if sums_key in row and counts_key in row]
    if not rows:
        return None

    starts = [int(row.get(offset_key) or 0) for row in rows]
    origin = min(starts)  # is probably 0 all the time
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

    with np.errstate(invalid="ignore", divide="ignore"):
        return (image_sums / image_counts).astype(np.float32)


def reduce_profile_for_storage(profile: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Get what is stored for a full profile: (values, x of each value, median of the full profile).

    Profiles with at most SIMPLIFIED_CURVE_POINTS values are stored unchanged and get no x (None, meaning 0, 1, 2, ...),
    which is cheaper than storing it. Longer ones are simplified. The median is always taken from the full
    profile (ignoring NaN/Inf), because the points of a simplified profile are biased towards the extremes.
    """
    finite_values = profile[np.isfinite(profile)]
    median = float(np.median(finite_values)) if len(finite_values) else float("nan")
    if len(profile) <= SIMPLIFIED_CURVE_POINTS:
        return profile, None, median
    else:
        indices, values = simplify_curve_to_n_points(profile, max_points=SIMPLIFIED_CURVE_POINTS)
        return values, indices.astype(np.int32), median


class AxisProfileProcessor:
    """Per-column (X) and per-row (Y) mean intensity, averaged over all other dimensions of the image.

    The needed data of each leaf block are calculated and then aggregated into the whole image profile.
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
            "Mean intensity of every image column, averaged over Y and all other dimensions. "
            "Dead or hot columns show up as dips or spikes. Only per image, not per slice. "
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
            "Mean intensity of every image row, averaged over X and all other dimensions. "
            "Dead or hot rows show up as dips or spikes. Only per image, not per slice. "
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
        """Get the sum of each image row/column for later mean calculation in get_aggregation()."""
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
            row[PROFILE_SUMS_KEY(axis)] = sums
            row[PROFILE_COUNTS_KEY(axis)] = counts
        return row

    def get_aggregation(
        self, name: str
    ) -> Callable[[list[dict[str, Any]], dict[str, Any]], Any] | None:
        """Use the sums and counts for each row/col of the leafs to calculate the mean profiles for the whole image."""
        for axis in PROFILE_AXES:
            stored_columns = STORED_COLUMNS[axis]
            if name in stored_columns:
                column_to_aggregate = stored_columns.index(name)  # 0: values, 1: index, 2: median

                def aggregate(rows: list[dict[str, Any]], group_dims: dict[str, Any]) -> Any:
                    if group_dims:  # profiles are only stored per image, not per slice
                        return None
                    return self.get_stored_profile_part(rows, axis, column_to_aggregate)

                return aggregate
        return None

    @staticmethod
    def get_stored_profile_part(rows: list[dict[str, Any]], axis: str, part: int) -> Any:
        """Merge the leaf rows into the full profile and return one part of what is stored for it."""
        profile = merge_axis_profiles(rows, axis)
        if profile is None:
            return None
        return reduce_profile_for_storage(profile)[part]
