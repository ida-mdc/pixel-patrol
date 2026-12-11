from types import SimpleNamespace

import numpy as np

from pixel_patrol_base.plugins.processors.window_processor import SIDE_SPAN, WINDOW_PX, WindowProcessor, _best_square, choose_windows

TILE = 32


def _chunk(data, origin, full, order="ZCYX"):
    meta = {"full_shape": full, **{f"dim_{d.lower()}": o for d, o in zip(order, origin)}}
    return SimpleNamespace(data=data, dim_order=order, meta=meta)


def _tiles(data, origin=(0, 0, 0, 0), order="ZCYX", TILE=TILE):
    """The leaf rows of a chunk: one per tile, with the statistics the windows are ranked on."""
    rows = []
    for z in range(data.shape[0]):
        for c in range(data.shape[1]):
            for y in range(0, data.shape[2], TILE):
                for x in range(0, data.shape[3], TILE):
                    t = data[z, c, y:y + TILE, x:x + TILE]
                    rows.append({"dim_z": origin[0] + z, "dim_c": origin[1] + c, "dim_y": origin[2] + y, "dim_x": origin[3] + x,
                                 "size_Z": 1, "size_C": 1, "size_Y": t.shape[0], "size_X": t.shape[1], "num_pixels": t.size,
                                 "mean_intensity": float(t.mean()), "std_intensity": float(t.std()), "min_intensity": float(t.min()),
                                 "max_intensity": float(t.max()), "laplacian_variance": float(np.abs(np.diff(t, axis=0)).mean())})
    return rows


def _no_aggregation(*args):
    raise AssertionError("the windows are finished in the chunks: nothing is aggregated afterwards")


def _rows(data, tile=TILE):
    proc = WindowProcessor()
    kept = proc.run_chunk(_chunk(data, (0,) * 4, data.shape), _tiles(data, TILE=tile))
    return proc.get_rows([kept], [], _no_aggregation, ["dim_c", "dim_z", "dim_y", "dim_x"])           # no tile rows are read either


def test_choice_names_what_stands_out_and_stays_spread():
    rng = np.random.default_rng(2)
    features = {k: (0.5 + rng.random(), 0.3 + rng.random(), 0.3 + rng.random(), rng.random()) for k in range(30)}   # (brightness, detail, contrast, noise)
    features[7] = (1.0, 0.01, 0.4, 0.5); features[8] = (1.0, 9.0, 0.4, 0.5); features[9] = (1.0, 0.5, 0.4, 9.0); features[10] = (1.0, 0.5, 9.0, 0.5)
    picked = choose_windows(features, {k: (k % 6, k // 6) for k in features}, keep=10)
    assert len(picked) == 10 and sorted(p["rank"] for p in picked.values()) == list(range(10))
    assert (picked[7]["why"], picked[8]["why"], picked[9]["why"], picked[10]["why"]) == ("smoothest", "most detail", "noisiest", "most contrast")


def test_blank_tiles_are_never_picked_so_they_are_not_always_the_smoothest():
    from pixel_patrol_base.plugins.processors.window_processor import blank_tiles
    flat = lambda lo, hi=None: {"min_intensity": lo, "max_intensity": lo if hi is None else hi}
    by = {k: (flat(5) if k < 12 else flat(5 + k, 9 + k)) for k in range(24)}              # tiles of one value, the lowest ...
    by[12] = flat(30)                                                                      # ... one flat tile that is not the lowest value is signal
    assert blank_tiles({0: by}) == set(range(12)) and blank_tiles({0: by, 1: by}) == set(range(12))
    features = {k: (0.1 if k < 12 else 5.0 + k, 0.0 if k < 12 else 1.0 + k, 0.0 if k < 12 else 2.0 + k, 0.1) for k in range(24)}
    picked = choose_windows(features, {k: (k % 6, k // 6) for k in features}, keep=24, blank=blank_tiles({0: by}))
    assert picked and all(k >= 12 for k in picked)


def test_a_window_is_one_tile_with_its_own_statistics_and_its_picture():
    data = np.random.default_rng(4).integers(0, 255, (5, 2, 200, 300)).astype(np.float32)
    data[:, :, 64:128, 128:192] = 255                                                  # one flat bright tile: the smoothest that shows something
    rows = _rows(data)
    assert rows and {r["type"] for r in rows} == {"window"}
    assert {(r["dim_x"] % TILE, r["dim_y"] % TILE) for r in rows} == {(0, 0)} and {(r["size_X"], r["size_Y"]) for r in rows} == {(TILE, TILE)}
    assert {r["dim_z"] for r in rows} == {0, 1, 2, 3, 4} and {r["dim_c"] for r in rows} == {0, 1}      # every stored depth, every channel
    assert all(sum(r["dim_z"] == z and r["dim_c"] == 0 for r in rows) <= 12 for z in range(5))      # 64 windows over 5 positions
    brightest = next(r for r in rows if r["window_why"] == "smoothest" and r["dim_c"] == 0)
    assert 128 <= brightest["dim_x"] < 192 and 64 <= brightest["dim_y"] < 128 and brightest["mean_intensity"] == 255      # the tile's row, as it was
    tile = np.frombuffer(brightest["window_tile"], np.float32)
    assert brightest["window_dtype"] == "float32" and tile.size == TILE ** 2 and (tile == 255).all()
    assert brightest["window_pixels"] is None and brightest["window_crop_x"] is None                          # a tile this small is its own picture
    assert len(brightest["window_side_x"]) % (4 * TILE) == 0
    assert 0 <= brightest["window_side_from"] and brightest["window_side_from"] + SIDE_SPAN <= 5 + SIDE_SPAN


def test_a_larger_tile_has_a_reduced_thumbnail_and_a_crop_at_full_resolution_in_the_image_type():
    data = np.random.default_rng(5).integers(0, 255, (1, 1, 400, 400)).astype(np.uint16)
    data[:, :, 300:400, 300:400] = 1000
    rows = _rows(data, tile=100)
    assert rows and {(r["size_X"], r["size_Y"]) for r in rows} == {(100, 100)} and {(r["dim_x"] % 100, r["dim_y"] % 100) for r in rows} == {(0, 0)}
    bright = next(r for r in rows if r["window_why"] == "smoothest")
    assert (bright["dim_x"], bright["dim_y"]) == (300, 300) and bright["window_dtype"] == "uint16"
    tile, crop = (np.frombuffer(bright[c], np.uint16) for c in ("window_tile", "window_pixels"))
    assert tile.size == crop.size == WINDOW_PX ** 2 and (tile == 1000).all() and (crop == 1000).all()
    assert 0 <= bright["window_crop_x"] <= 100 - WINDOW_PX and 0 <= bright["window_crop_y"] <= 100 - WINDOW_PX


def test_the_crop_is_cut_where_the_tile_is_most_like_the_reason_it_was_picked():
    data = np.zeros((1, 1, 400, 400), dtype=np.uint8) + 20                       # empty background everywhere ...
    patch = np.random.default_rng(8).integers(0, 255, (64, 64)).astype(np.uint8)
    data[:, :, 130:194, 40:104] = patch                                          # ... but a textured patch inside the tile at (0, 0)
    rows = _rows(data, tile=200)
    detailed = next(r for r in rows if r["window_why"] == "most detail")
    assert (detailed["dim_x"], detailed["dim_y"]) == (0, 0)
    assert (detailed["window_crop_x"], detailed["window_crop_y"]) == (40, 130)
    assert (np.frombuffer(detailed["window_pixels"], np.uint8).reshape(64, 64) == patch).all()
    again = next(r for r in _rows(data, tile=200) if r["window_why"] == "most detail")
    assert again["window_pixels"] == detailed["window_pixels"]                  # the same on every run


def test_windows_are_never_next_to_each_other_and_never_background():
    data = np.full((1, 1, 640, 640), 20, dtype=np.uint16)                        # a mostly empty image ...
    data[:, :, 192:448, 192:448] = np.random.default_rng(7).integers(200, 600, (256, 256))      # ... with a patch of tissue
    rows = _rows(data, tile=64)
    spots = [(r["dim_x"], r["dim_y"]) for r in rows]
    assert len(spots) > 3 and all(max(abs(a[0] - b[0]), abs(a[1] - b[1])) >= 2 * 64 for i, a in enumerate(spots) for b in spots[:i])
    assert all(r["mean_intensity"] > 100 for r in rows)                          # tissue only, whatever the reason


def test_an_image_in_several_chunks_keeps_the_best_of_what_they_offer():
    data = np.random.default_rng(9).integers(0, 255, (1, 1, 400, 400)).astype(np.float32)
    proc, offered = WindowProcessor(), []
    for y in (0, 200):                                                           # two memory chunks, one above the other
        part = data[:, :, y:y + 200]
        offered.append(proc.run_chunk(_chunk(part, (0, 0, y, 0), data.shape), _tiles(part, (0, 0, y, 0), TILE=100)))
    rows = proc.get_rows(offered, [], _no_aggregation, ["dim_c", "dim_z", "dim_y", "dim_x"])
    reasons = [r["window_why"] for r in rows if r["window_why"]]
    assert sum(len(c["__windows__"]) for c in offered) > len(rows) > 0           # the rest is discarded
    assert len(reasons) == len(set(reasons))                                     # one smoothest, one noisiest, ... for the whole image
    assert sorted(r["window_rank"] for r in rows) == list(range(len(rows)))


def test_a_typical_tile_is_cropped_where_it_is_ordinary_and_a_variety_tile_where_it_is_unusual():
    tile = np.random.default_rng(0).normal(100, 2, (300, 300))
    tile[20:84, 200:264] += np.random.default_rng(1).normal(0, 40, (64, 64))        # one odd patch in an otherwise even tile
    odd = lambda at: abs(at[0] - 20) < 40 and abs(at[1] - 200) < 40
    assert not odd(_best_square(tile, "typical"))
    assert odd(_best_square(tile, ""))
    assert _best_square(tile, "") == _best_square(tile, "")                          # no randomness: the same tile, the same place
