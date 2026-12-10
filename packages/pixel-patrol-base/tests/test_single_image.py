import sys
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from pixel_patrol_base.api import single_image_slicing
from pixel_patrol_base.cli import cli


def _stub_loader(monkeypatch, module, **header):
    monkeypatch.setattr(sys.modules[module], "discover_loader",
                        lambda name: SimpleNamespace(read_header=lambda path: SimpleNamespace(**header)))


def test_a_file_of_several_images_is_a_collection_and_is_not_tiled(tmp_path, monkeypatch):
    cli_module = sys.modules["pixel_patrol_base.cli"]
    image = tmp_path / "stack.tif"
    image.write_bytes(b"")
    _stub_loader(monkeypatch, "pixel_patrol_base.cli", n_images=1)
    assert cli_module._holds_one_image(image, "bioio")
    _stub_loader(monkeypatch, "pixel_patrol_base.cli", n_images=3)
    assert not cli_module._holds_one_image(image, "bioio")

    monkeypatch.setattr(cli_module, "create_project", lambda *a, **k: (_ for _ in ()).throw(SystemExit(0)))
    monkeypatch.setattr(cli_module, "process_image", lambda *a, **k: pytest.fail("a collection is not processed as one image"))
    result = CliRunner().invoke(cli, ["process", str(image), "-o", str(tmp_path / "out.parquet")])
    assert "several images" in result.output


def test_three_stack_axes_use_the_whole_block_budget(monkeypatch):
    _stub_loader(monkeypatch, "pixel_patrol_base.api", dim_order="TZQYX", shape=(30, 30, 30, 300, 300))
    assert single_image_slicing("x.tif", "bioio") == {"X": 64, "Y": 64, "T": 8, "Z": 8, "Q": 8}          # 4 blocks each: 64 in all


def test_an_image_with_fewer_than_three_tiles_on_a_side_is_not_tiled(monkeypatch):
    _stub_loader(monkeypatch, "pixel_patrol_base.api", dim_order="TYX", shape=(30, 150, 400))
    assert single_image_slicing("x.tif", "bioio") == {}            # 150 px is two tiles of 64 and a bit
    _stub_loader(monkeypatch, "pixel_patrol_base.api", dim_order="YX", shape=(192, 400))
    assert single_image_slicing("x.tif", "bioio")["X"] == 64


def test_a_single_image_adds_slice_views_to_what_would_run_anyway():
    from pixel_patrol_base.api import _single_image_processors
    assert _single_image_processors({"raster-basic"}, None) == {"raster-basic", "slice-views", "windows"}
    default = _single_image_processors(None, {"raster-histogram"})
    assert _single_image_processors({"raster-basic"}, None, tiled=False) == {"raster-basic", "slice-views"}     # no tiles, no windows
    assert {"slice-views", "windows", "raster-basic"} <= default and "raster-histogram" not in default


def test_excluding_a_preview_processor_switches_it_off():
    import pytest
    from pixel_patrol_base.api import _single_image_processors
    from pixel_patrol_base.exceptions import UserValueError
    assert "windows" not in _single_image_processors(None, {"windows"}) and "slice-views" in _single_image_processors(None, {"windows"})
    assert "slice-views" not in _single_image_processors(None, {"slice-views"})
    with pytest.raises(UserValueError):                                  # as for any other run: one list or the other
        _single_image_processors({"raster-basic"}, {"slice-views"})
    with pytest.raises(UserValueError):
        _single_image_processors(None, {"no-such-processor"})
def test_many_tiles_and_channels_mean_fewer_blocks(monkeypatch):
    import sys
    from types import SimpleNamespace
    header = SimpleNamespace(dim_order="TCZYX", shape=(1, 2, 64, 1567, 2048))          # 800 tiles x 2 channels
    monkeypatch.setattr(sys.modules["pixel_patrol_base.api"], "discover_loader", lambda name: SimpleNamespace(read_header=lambda path: header))
    cut = single_image_slicing("x.tif", "bioio")
    assert cut["X"] == cut["Y"] == 64 and -(-64 // cut["Z"]) * 800 * 2 <= 20_000 and -(-64 // cut["Z"]) > 1       # fewer than 64 blocks, still several
