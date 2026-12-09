import sys

import numpy as np
import polars as pl
import pytest
import tifffile
from click.testing import CliRunner

from pixel_patrol_base.api import single_image_slicing
from pixel_patrol_base.cli import cli


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "stack.tif"
    tifffile.imwrite(path, np.random.default_rng(0).integers(0, 255, (3, 2, 200, 240), dtype=np.uint8),
                     metadata={"axes": "ZCYX"})
    return path


def test_slicing_tiles_x_and_y_and_blocks_long_stacks(tmp_path):
    path = tmp_path / "long.tif"
    tifffile.imwrite(path, np.zeros((1100, 200, 200), dtype=np.uint8), metadata={"axes": "ZYX"})
    assert single_image_slicing(path, "bioio") == {"X": 64, "Y": 64, "Z": 18}


def test_the_blocks_of_several_stack_axes_share_one_budget(tmp_path):
    path = tmp_path / "two.tif"
    tifffile.imwrite(path, np.zeros((200, 200, 200, 200), dtype=np.uint8), metadata={"axes": "TZYX"})
    assert single_image_slicing(path, "bioio") == {"X": 64, "Y": 64, "T": 25, "Z": 25}


def test_an_image_with_fewer_than_three_tiles_on_a_side_is_not_tiled(tmp_path):
    path = tmp_path / "small.tif"
    tifffile.imwrite(path, np.zeros((30, 150, 400), dtype=np.uint8), metadata={"axes": "ZYX"})
    assert single_image_slicing(path, "bioio") == {}                    # 150 px is two tiles of 64 and a bit


def test_process_accepts_a_single_image(image, tmp_path):
    out = tmp_path / "out.parquet"
    result = CliRunner().invoke(cli, ["process", str(image), "-o", str(out)])
    assert result.exit_code == 0, result.output
    df = pl.read_parquet(out)
    assert df.filter(pl.col("slice_views").is_not_null()).height == 1                 # the opt-in processor ran
    assert df.filter((pl.col("type") == "file") & pl.col("dim_x").is_not_null() & pl.col("dim_y").is_not_null() & pl.col("dim_z").is_not_null()
                     & pl.col("dim_c").is_not_null()).height == 4 * 4 * 3 * 2          # tiles x Z x C


def test_output_is_optional_and_opens_the_report(image, monkeypatch):
    opened = []
    monkeypatch.setattr(sys.modules["pixel_patrol_base.cli"], "api_view", opened.append)
    result = CliRunner().invoke(cli, ["process", str(image)])
    assert result.exit_code == 0, result.output
    assert len(opened) == 1 and opened[0].suffix == ".parquet" and opened[0].exists()


def test_process_accepts_a_folder_that_is_one_image(tmp_path):
    zarr = pytest.importorskip("zarr")
    store = tmp_path / "image.zarr"
    zarr.open(str(store), mode="w", shape=(3, 2, 64, 64), dtype="uint8")[:] = 7
    out = tmp_path / "out.parquet"
    result = CliRunner().invoke(cli, ["process", str(store), "-l", "zarr", "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert pl.read_parquet(out).filter(pl.col("slice_views").is_not_null()).height == 1


def test_a_file_that_cannot_be_read_gets_a_clear_message(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("not an image")
    result = CliRunner().invoke(cli, ["process", str(notes), "-o", str(tmp_path / "out.parquet")])
    assert result.exit_code != 0
    assert "Could not read 'notes.txt'" in result.output
    assert "Traceback" not in result.output
