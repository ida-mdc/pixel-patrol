from __future__ import annotations

import numpy as np

from pixel_patrol_tomography.axis_profile_processor import SIMPLIFIED_CURVE_POINTS


def simplify_curve_to_n_points(values: np.ndarray, max_points: int = SIMPLIFIED_CURVE_POINTS) -> tuple[
    np.ndarray[tuple[int], np.dtype[np.integer]],
    np.ndarray[tuple[int], np.dtype[np.floating]],
]:
    """Simplify a curve, so that it has fewer values, thereby compressing it.

    Uses the Ramer-Douglas-Peucker algorithm [1] with a set budget of points. This algorithm
    works by iteratively finding the segment that has the worst deviation between a straight line connecting two points
    and the actual curve.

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
