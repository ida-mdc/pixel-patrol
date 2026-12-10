import io
from types import SimpleNamespace

import numpy as np
from PIL import Image

from pixel_patrol_base.plugins.processors.slice_views_processor import SliceViewsProcessor, plan, unpack


def _chunk(data, origin, full, order="ZCYX"):
    meta = {"full_shape": full, **{f"dim_{d.lower()}": o for d, o in zip(order, origin)}}
    return SimpleNamespace(data=data, dim_order=order, meta=meta)


def _slices(rows):
    blob = SliceViewsProcessor().get_aggregation("slice_views")(rows, {})
    listing, png = unpack(blob)
    return {s["id"]: np.asarray(Image.open(io.BytesIO(png[s["offset"]:s["offset"] + s["length"]]))) for s in listing}, listing


def test_plan_has_xy_planes_and_both_sections_per_channel():
    specs = plan({"X": 50, "Y": 40, "Z": 3, "C": 2})
    assert sorted({s["kind"] for s in specs}) == ["xd", "xy", "yd"]
    assert len([s for s in specs if s["kind"] == "xy"]) == 3 * 2   # three Z positions, two channels


def test_a_flat_single_channel_image_gets_one_plane():
    assert [s["kind"] for s in plan({"X": 50, "Y": 40})] == ["xy"]   # no Z, so no side views


def test_pieces_from_two_chunks_meet_exactly():
    rng = np.random.default_rng(0)
    data = rng.integers(0, 255, (3, 2, 40, 50)).astype(np.float32)
    proc = SliceViewsProcessor()
    whole, listing = _slices([proc.run_chunk(_chunk(data, (0, 0, 0, 0), data.shape))])
    split = _slices([proc.run_chunk(_chunk(data[..., :20], (0, 0, 0, 0), data.shape)),
                     proc.run_chunk(_chunk(data[..., 20:], (0, 0, 0, 20), data.shape))])[0]
    assert len([s for s in listing if s["kind"] in ("xy", "xd", "yd")]) == 2 * (3 + 2)
    assert set(whole) == set(split) and all((whole[k] == split[k]).all() for k in whole)


def test_long_sides_are_shrunk_and_channels_keep_their_own_range():
    data = np.zeros((1, 2, 1600, 800), np.float32)
    data[:, 1] = 1000
    slices, listing = _slices([SliceViewsProcessor().run_chunk(_chunk(data, (0,) * 4, data.shape))])
    assert max(slices["xy:0"].shape) == 512
    assert {s["c"]: s["hi"] > s["lo"] for s in listing} == {0: True, 1: True}


def test_stack_axes_may_have_any_name_and_only_a_z_gets_side_views():
    specs = plan({"A": 4, "B": 3, "C": 1, "Y": 60, "X": 80})
    assert {tuple(s["pos"]) for s in specs} == {("A", "B")}
    assert not [s for s in specs if s["kind"] in ("xd", "yd")]
    assert len({s["pos"]["A"] for s in specs if s["kind"] == "xy"}) == 4
    with_z = plan({"A": 4, "Z": 5, "C": 1, "Y": 60, "X": 80})
    assert {s["axis"] for s in with_z if s["kind"] in ("xd", "yd")} == {"Z"}


def test_a_time_series_has_planes_at_several_times_but_no_side_views():
    data = np.random.default_rng(6).integers(0, 255, (8, 60, 80)).astype(np.float32)
    _, listing = _slices([SliceViewsProcessor().run_chunk(_chunk(data, (0, 0, 0), data.shape, order="TYX"))])
    assert {s["kind"] for s in listing} == {"xy"} and len({s["pos"]["T"] for s in listing}) == 8      # 8 planes fit the budget: all of them


def test_the_planes_stored_follow_the_size_of_the_stack_axes_within_a_budget():
    from pixel_patrol_base.plugins.processors.slice_views_processor import MAX_PLANES, positions_per_axis
    assert positions_per_axis({"X": 99, "Y": 99, "Z": 2}) == {"Z": 2}                      # a short axis is shown completely
    assert positions_per_axis({"X": 99, "Y": 99, "Z": 300}) == {"Z": MAX_PLANES}           # a long one gets the whole budget
    both = positions_per_axis({"X": 99, "Y": 99, "Z": 1000, "T": 4})
    assert both["Z"] > both["T"] >= 3 and 1 + sum(k - 1 for k in both.values()) == MAX_PLANES


def test_any_number_of_channels_is_stored_with_fewer_planes_each():
    from pixel_patrol_base.plugins.processors.slice_views_processor import PICTURES, plan, positions_per_axis
    sizes = {"X": 99, "Y": 99, "C": 40, "Z": 50}
    pictures = [s for s in plan(sizes) if s["kind"] == "xy"]
    assert {s["c"] for s in pictures} == set(range(40)) and len(pictures) <= PICTURES      # every channel, within the picture budget
    assert positions_per_axis({"X": 9, "Y": 9, "C": 1000, "Z": 50}) == {"Z": 1}              # many channels: the middle plane only
