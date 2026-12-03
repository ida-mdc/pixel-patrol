"""Tests for scoped CLI error handling (clean user errors vs preserved bug tracebacks)."""

from __future__ import annotations

import click
import pytest
from click.testing import CliRunner

from pixel_patrol_base import cli as cli_module
from pixel_patrol_base import viewer_server
from pixel_patrol_base.exceptions import (
    LoaderNotFoundError,
    UserFileNotFoundError,
    UserPermissionError,
    UserValueError,
)


def _group_with_raising_command(exc: BaseException):
    @click.group(cls=cli_module.ClickGroupWithStackTraceOutputHidden)
    def g():
        pass

    @g.command()
    def cmd():
        raise exc

    return g


@pytest.mark.parametrize(
    "exc, expected_msg",
    [
        (LoaderNotFoundError("unknown loader"), "Error: unknown loader"),
        (UserValueError("bad value"), "Error: bad value"),
        (UserFileNotFoundError("missing file"), "Error: missing file"),
        (UserPermissionError("not writable"), "Error: not writable"),
        (KeyboardInterrupt(), "Cancelled."),
    ],
)
def test_cli_group_handles_expected_errors_cleanly(exc, expected_msg):
    result = CliRunner().invoke(_group_with_raising_command(exc), ["cmd"], catch_exceptions=False)
    assert result.exit_code == 1
    assert expected_msg in result.output


@pytest.mark.parametrize("exc", [AttributeError("no attribute"), RuntimeError("boom"), KeyError("k")])
def test_cli_group_preserves_traceback_for_unexpected_bugs(exc):
    with pytest.raises(type(exc)):
        CliRunner().invoke(_group_with_raising_command(exc), ["cmd"], catch_exceptions=False)


@pytest.mark.parametrize(
    "extra_args, expected_substr",
    [
        (["--loader", "not-a-loader"], "Unknown loader 'not-a-loader'"),
        (["--processors-include", "bogus"], "Unknown processor(s): bogus"),
        (["--processors-exclude", "bogus"], "Unknown processor(s): bogus"),
        (["--processors-exclude", "raster-basic"], "Processor 'raster-quality' requires processor(s) not enabled: raster-basic"),
        (["--processors-include", "raster-quality"], "Processor 'raster-quality' requires processor(s) not enabled: raster-basic"),
        (["-p", "does-not-exist"], "Invalid path(s)"),
        (["--name", "   "], "Project name cannot be empty"),
        (["--scheduler", "not-a-url"], "Could not connect to Dask scheduler"),
    ],
)
def test_process_user_errors_print_clean_message(tmp_path, extra_args, expected_substr):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    out = tmp_path / "out.parquet"

    result = CliRunner().invoke(
        cli_module.cli,
        ["process", str(data_dir), "-o", str(out), *extra_args],
        catch_exceptions=False,
    )

    assert result.exit_code == 1
    assert "Error:" in result.output
    assert expected_substr in result.output


def test_process_glob_output_path_prints_clean_message(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    result = CliRunner().invoke(
        cli_module.cli,
        ["process", str(data_dir), "-o", str(tmp_path / "out*.parquet")],
        catch_exceptions=False,
    )

    assert result.exit_code == 1
    assert "Error: Output path must not contain" in result.output


@pytest.mark.parametrize("bad_slice", ["Z", "=1", "Z=abc", "Z=0", "Z=-2"])
def test_process_invalid_slice_size_fails_before_creating_output_dir(tmp_path, bad_slice):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    out_dir = tmp_path / "should_not_exist"

    result = CliRunner().invoke(
        cli_module.cli,
        ["process", str(data_dir), "-o", str(out_dir / "out.parquet"), "--slice-size", bad_slice],
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert "Error:" in result.output
    assert not out_dir.exists()


@pytest.mark.parametrize(
    "filename, content, expected_substr",
    [
        ("plain.txt", "hello", "Expected a .parquet file"),
        ("corrupt.parquet", "not a parquet file", "Could not read parquet file"),
    ],
)
def test_view_invalid_file_prints_clean_message(tmp_path, filename, content, expected_substr):
    target = tmp_path / filename
    target.write_text(content)

    result = CliRunner().invoke(
        cli_module.cli,
        ["view", str(target), "--no-browser"],
        catch_exceptions=False,
    )

    assert result.exit_code == 1
    assert "Error:" in result.output
    assert expected_substr in result.output
    assert "read_parquet" not in result.output


def test_view_missing_viewer_dist_prints_clean_message(monkeypatch, tmp_path):
    target = tmp_path / "empty.parquet"
    target.write_text("x")
    monkeypatch.setattr(
        viewer_server,
        "find_viewer_dist",
        lambda: (_ for _ in ()).throw(UserFileNotFoundError("Viewer not built.")),
    )

    result = CliRunner().invoke(
        cli_module.cli,
        ["view", str(target), "--no-browser"],
        catch_exceptions=False,
    )

    assert result.exit_code == 1
    assert "Error: Viewer not built." in result.output


@pytest.mark.parametrize(
    "filter_args",
    [
        ["--filter-col", "dtype"],
        ["--filter-col", "dtype", "--filter-op", "eq"],
        ["--filter-val", "uint8"],
    ],
)
def test_view_partial_filter_options_rejected(tmp_path, filter_args):
    target = tmp_path / "dummy.parquet"
    target.write_text("x")

    result = CliRunner().invoke(
        cli_module.cli,
        ["view", str(target), "--no-browser", *filter_args],
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert "all three options together" in result.output


@pytest.mark.parametrize("bad_dim", ["z1", "=1", "z=", "z=z1"])
def test_view_invalid_dim_rejected(tmp_path, bad_dim):
    target = tmp_path / "dummy.parquet"
    target.write_text("x")

    result = CliRunner().invoke(
        cli_module.cli,
        ["view", str(target), "--no-browser", "--dim", bad_dim],
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert "Error:" in result.output


@pytest.mark.parametrize("cmd", ["view", "launch"])
@pytest.mark.parametrize("bad_port", ["-1", "99999"])
def test_invalid_port_rejected(tmp_path, cmd, bad_port):
    args = [cmd]
    if cmd == "view":
        target = tmp_path / "dummy.parquet"
        target.write_text("x")
        args.append(str(target))
    args.extend(["--no-browser", "--port", bad_port])

    result = CliRunner().invoke(cli_module.cli, args, catch_exceptions=False)

    assert result.exit_code == 2
    assert "Error:" in result.output


@pytest.mark.parametrize("cmd_args", [["build-viewer-html"], ["schema", "--no-widgets"]])
def test_readonly_output_prints_clean_permission_error(monkeypatch, tmp_path, cmd_args):
    def _deny(*args, **kwargs):
        raise PermissionError("denied")

    if cmd_args[0] == "build-viewer-html":
        monkeypatch.setattr(cli_module, "api_build_viewer", _deny)
    else:
        monkeypatch.setattr("pathlib.Path.write_text", _deny)

    result = CliRunner().invoke(
        cli_module.cli,
        [*cmd_args, "-o", str(tmp_path / "out.html")],
        catch_exceptions=False,
    )

    assert result.exit_code == 1
    assert "Error: Cannot write to" in result.output
