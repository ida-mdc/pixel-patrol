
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


def test_process_accepts_a_single_image(image, tmp_path):
    out = tmp_path / "out.parquet"
    result = CliRunner().invoke(cli, ["process", str(image), "-o", str(out)])
    assert result.exit_code == 0, result.output
    df = pl.read_parquet(out)
    assert df.filter(pl.col("slice_views").is_not_null()).height == 1                 # the opt-in processor ran
    assert df.filter(pl.col("dim_x").is_not_null() & pl.col("dim_y").is_not_null() & pl.col("dim_z").is_not_null()
                     & pl.col("dim_c").is_not_null()).height == 4 * 4 * 3 * 2          # tiles x Z x C


def test_many_tiles_and_channels_mean_fewer_blocks(monkeypatch):
    import sys
    from types import SimpleNamespace
    header = SimpleNamespace(dim_order="TCZYX", shape=(1, 2, 64, 1567, 2048))          # 800 tiles x 2 channels
    monkeypatch.setattr(sys.modules["pixel_patrol_base.api"], "discover_loader", lambda name: SimpleNamespace(read_header=lambda path: header))
    cut = single_image_slicing("x.tif", "bioio")
    assert cut["X"] == cut["Y"] == 64 and -(-64 // cut["Z"]) * 800 * 2 <= 20_000 and -(-64 // cut["Z"]) > 1       # fewer than 64 blocks, still several
