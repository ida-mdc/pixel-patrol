import tempfile
from functools import partial
from pathlib import Path

import click
from dask.distributed import Client

from pixel_patrol_base.api import (
    create_project,
    add_paths,
    process_files,
    process_image,
    view as api_view,
    build_viewer as api_build_viewer,
)

from pixel_patrol_base.exceptions import PixelPatrolUserError, UserPermissionError, UserValueError
from pixel_patrol_base.launch_server import serve_launch
from pixel_patrol_base.plugin_registry import discover_loader
from pixel_patrol_base.process_args import PROCESS_ARGS


class ClickGroupWithStackTraceOutputHidden(click.Group):
    """Click group that prints expected user errors cleanly without a traceback.

    Unexpected exceptions propagate normally so real bugs keep their full stack traces.
    """

    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except KeyboardInterrupt:
            click.echo("\nCancelled.", err=True)
            raise SystemExit(1)
        except PixelPatrolUserError as e:
            click.echo(f"Error: {e}", err=True)
            raise SystemExit(1)


def _process_options(command):
    """Add every arg in PROCESS_ARGS to a click command, in list order."""
    for arg in reversed(PROCESS_ARGS):
        if arg.argument:
            command = click.argument(arg.name, type=arg.type)(command)
            continue
        kwargs = (dict(is_flag=True) if arg.flag else
                  dict(type=arg.type, metavar=arg.metavar, multiple=arg.multiple, required=arg.required))
        command = click.option(*arg.cli_flags, arg.name, help=arg.full_help, **kwargs)(command)
    return command


@click.group(cls=ClickGroupWithStackTraceOutputHidden)
@click.version_option(package_name="pixel-patrol-base")
def cli():
    """
    A command-line tool for processing image reports with PixelPatrol.

    Two-step workflow:
      1. pixel-patrol process  - scan images, write a .parquet table
      2. pixel-patrol view     - open the table in the viewer as an interactive report
    """
    pass

def _is_one_file(path: Path, loader: str | None) -> bool:
    """A file, or a folder the loader reads as one unit (a Zarr store), rather than a folder of files."""
    return path.is_file() or bool(loader and path.is_dir() and discover_loader(loader).is_folder_supported(path))


def _holds_one_image(path: Path, loader: str) -> bool:
    """False for a container of several images (multi-series TIFF, LIF, ...): that is a collection, not one image."""
    try:
        return discover_loader(loader).read_header(path).n_images == 1
    except Exception as e:
        raise UserValueError(f"Could not read '{path.name}' with the {loader} loader: {e}") from e


@cli.command()
@_process_options
def process(base_directory: Path, output: Path | None, loader: str | None, paths: tuple[str, ...],
            file_extensions: tuple[str, ...], name: str | None, flavor: str | None, description: str | None,
            processors_include: tuple[str, ...], processors_exclude: tuple[str, ...],
            slice_size: tuple[str, ...],
            max_workers: int | None, mb_per_worker: float | None,
            max_images_per_task: int | None, scheduler: str | None,
            rows_per_part: int | None, parquet_row_group_size: int | None,
            log_file: bool, omit_base_dir: bool, open_viewer: bool):
    """
    Scan images in BASE_DIRECTORY, process them, and write a .parquet table.

    BASE_DIRECTORY may also be a single image: a file, or a folder the loader reads as one image (--loader zarr). It is then cut into tiles
    (and long Z / T into blocks) and carries previews, so the report can show
    the one image in detail. A file holding several images (a multi-series
    TIFF, a LIF) is processed like a folder of images instead.

    The two-step workflow (e.g. with the bioio loader):

    \b
      pixel-patrol process path/to/images/ -o results.parquet --loader bioio
      pixel-patrol view results.parquet

    Or in one step:

    \b
      pixel-patrol process path/to/images/ -o results.parquet --loader bioio --view
    """
    parsed_slice_size = _parse_slice_size(slice_size) if slice_size else None
    single_image, one_image = None, False

    base_directory = base_directory.resolve()

    if _is_one_file(base_directory, loader):
        loader = loader or "bioio"
        name = name or base_directory.name
        if _holds_one_image(base_directory, loader):
            one_image = True
        else:
            click.echo(f"'{name}' holds several images: processing them as a collection.")
        single_image = base_directory
        base_directory = base_directory.parent

    if name is None:
        name = base_directory.name
        click.echo(f"Project name not provided, deriving from base directory: '{name}'")

    if output is None:
        output = Path(tempfile.mkdtemp(prefix="pp_report_")) / f"{name}.parquet"
        click.echo(f"No --output given, writing to '{output}'.")
        open_viewer = True

    my_project = create_project(name, str(base_directory), loader=loader, output_path=output)

    if single_image and not one_image:
        my_project.paths = [single_image]          # a container of several images, not the folder around it
    elif paths and not one_image:
        add_paths(my_project, paths)
    elif not one_image:
        add_paths(my_project, base_directory)

    selected_extensions = set(file_extensions) if file_extensions else "all"

    _process_kwargs = dict(
        selected_file_extensions=selected_extensions,
        processors_included=set(processors_include) if processors_include else None,
        processors_excluded=set(processors_exclude) if processors_exclude else None,
        mb_per_worker=mb_per_worker,
        max_images_per_task=max_images_per_task,
        slice_size=parsed_slice_size,
        rows_per_part=rows_per_part,
        flavor=flavor or None,
        description=description or None,
        omit_base_dir=omit_base_dir,
        parquet_row_group_size=parquet_row_group_size,
        log_file=log_file,
    )

    process = partial(process_image, image=single_image) if one_image else process_files
    if scheduler:
        click.echo(f"Connecting to Dask scheduler at '{scheduler}'...")
        try:
            client = Client(scheduler)
        except (ValueError, OSError, TimeoutError) as e:
            raise UserValueError(f"Could not connect to Dask scheduler '{scheduler}': {e}") from e
        with client:
            process(my_project, **_process_kwargs)
    else:
        process(my_project, max_workers=max_workers, **_process_kwargs)

    if not my_project.output_written:
        click.echo("No output written, see warnings above.", err=True)
        raise SystemExit(1)

    resolved_output = output if output.suffix.lower() == ".parquet" else output.with_suffix(".parquet")
    if open_viewer:
        api_view(resolved_output)


@cli.command()
@click.option('--port', type=click.IntRange(0, 65535), default=8051, show_default=True,
              help='Port number for the report manager server.')
@click.option('--no-browser', is_flag=True, default=False,
              help='Do not open the browser automatically.')
def launch(port: int, no_browser: bool):
    """
    Launch the PixelPatrol report manager.

    Lists existing reports, lets you add new ones (processing runs in the
    background), and opens any report in the built-in viewer - all on a single
    port. Reports are stored in PIXEL_PATROL_REPORTS_DIR
    (default: ~/pixel-patrol-reports).
    """
    serve_launch(port=port, open_browser=not no_browser)


def _filter_options(fn):
    """Decorator that adds --group-by, --filter-*, --dim, --widgets-exclude, --sig flags."""
    fn = click.option('--group-by', type=str, default=None,
                      help='Column name to group by.')(fn)
    fn = click.option('--filter-col', 'filter_col', type=str, default=None,
                      help='Column name to filter on.')(fn)
    fn = click.option('--filter-op', type=click.Choice(
                          ["contains", "not_contains", "eq", "gt", "ge", "lt", "le", "in"]),
                      default=None, help='Filter operation.')(fn)
    fn = click.option('--filter-val', 'filter_value', type=str, default=None,
                      help='Filter value.')(fn)
    fn = click.option('--dim', 'dims', multiple=True,
                      help='Dimension selection, repeatable. Format: t=0  z=1  c=0')(fn)
    fn = click.option('--widgets-exclude', multiple=True, type=str,
                      help='Plugin IDs to hide (e.g. histogram). Repeatable.')(fn)
    fn = click.option('--significance', 'is_show_significance', is_flag=True, default=False,
                      help='Show statistical significance brackets.')(fn)
    fn = click.option('--palette', type=str, default=None,
                      help='Color palette name (default: tab10).')(fn)
    return fn


@cli.command()
@click.argument('parquet_file',
                type=click.Path(exists=True, file_okay=True, dir_okay=False, readable=True, path_type=Path))
@click.option('--port', type=click.IntRange(0, 65535), default=8052, show_default=True,
              help='Port for the local viewer server.')
@click.option('--no-browser', is_flag=True, default=False,
              help='Do not open the browser automatically.')
@_filter_options
def view(parquet_file, port, no_browser,
         group_by, filter_col, filter_op, filter_value, dims,
         widgets_exclude, is_show_significance, palette):
    """
    Open a parquet file in the PixelPatrol static viewer.

    PARQUET_FILE is the path to a .parquet file produced by the 'process' command.
    Starts a local HTTP server backed by native DuckDB and opens the viewer in
    the browser.

    Examples:

    \b
      pixel-patrol view results.parquet
      pixel-patrol view results.parquet --group-by file_extension
      pixel-patrol view results.parquet --filter-col dtype --filter-op eq --filter-val uint8
      pixel-patrol view results.parquet --dim t=0 --dim c=1
      pixel-patrol view results.parquet --widgets-exclude histogram --widgets-exclude summary
    """
    api_view(
        parquet_file,
        port=port,
        open_browser=not no_browser,
        group_col=group_by,
        filter_by=_parse_filter(filter_col, filter_op, filter_value),
        dimensions=_parse_dims(dims),
        widgets_excluded=set(widgets_exclude) if widgets_exclude else None,
        is_show_significance=is_show_significance,
        palette=palette,
    )


@cli.command("build-viewer-html")
@click.option(
    "--output",
    "-o",
    type=click.Path(exists=False, file_okay=True, dir_okay=True, writable=True, path_type=Path),
    required=True,
    help='Output path. Use .html/.htm for a single HTML file, '
         'or a directory for a GitHub Pages-style site folder (viewer in OUTPUT/viewer/).')
@click.option(
    "--offline/--no-offline",
    default=False,
    help='For single-file (.html) output, inline EVERYTHING incl. DuckDB WASM '
         'for a fully self-contained (~50 MB+) file that needs no network. '
         'Default: inline the app bundle but load DuckDB WASM from a CDN (~7 MB).')
def build_viewer_html(output: Path, offline: bool):
    """
    Build static viewer output from the installed web viewer bundle.

    If OUTPUT ends in .html/.htm, writes a single HTML file (light by default;
    pass --offline to inline all dependencies).
    Otherwise, writes a GitHub Pages-style site folder; the viewer (index.html + assets +
    extensions) is in OUTPUT/viewer/.
    """
    try:
        api_build_viewer(output, offline=offline)
    except PermissionError as e:
        raise UserPermissionError(f"Cannot write to '{output}': permission denied.") from e


@cli.command("list")
@click.option("--loaders",    "show_loaders",    is_flag=True, default=False, help="List available loader IDs.")
@click.option("--processors", "show_processors", is_flag=True, default=False, help="List available processor IDs.")
def list_plugins(show_loaders: bool, show_processors: bool):
    """
    List available loaders and processors from installed extensions.

    With no flags, lists both. Use --loaders or --processors to narrow down.
    """
    from pixel_patrol_base.plugin_registry import discover_plugins_from_entrypoints, discover_processor_plugins

    show_all = not show_loaders and not show_processors

    if show_all or show_loaders:
        loaders = discover_plugins_from_entrypoints("pixel_patrol.loader_plugins")
        click.echo("Loaders:    " + (", ".join(p.NAME for p in loaders) or "(none)"))

    if show_all or show_processors:
        processors = discover_processor_plugins()
        click.echo("Processors: " + (", ".join(p.NAME for p in processors) or "(none)"))


@cli.command()
@click.option('--output', '-o',
              type=click.Path(exists=False, file_okay=True, dir_okay=False, writable=True, path_type=Path),
              default=Path('schema.json'),
              show_default=True,
              help='Path to write the catalog JSON to.')
@click.option('--print', 'print_', is_flag=True, default=False,
              help='Print to stdout instead of writing a file.')
@click.option('--no-widgets', is_flag=True, default=False,
              help='Skip viewer-widget metadata (which requires Node to read the JS plugins).')
@click.option('--format', 'fmt',
              type=click.Choice(['catalog', 'row-schema']), default='catalog', show_default=True,
              help='catalog: full plugin catalog. row-schema: JSON Schema document for one table row.')
def schema(output: Path, print_: bool, no_widgets: bool, fmt: str):
    """
    Export the table schema and plugin catalog as JSON.

    catalog (default): full plugin catalog with loaders, processors, widgets and
    every column - descriptions, types, producers, and connections.

    row-schema: a standard JSON Schema document (json-schema.org) describing one
    parquet table row, with patternProperties for per-axis column families.
    """
    import json
    from pixel_patrol_base.core.schema_catalog import build_catalog, render_json_schema

    catalog = build_catalog(include_widgets=not no_widgets)
    text = json.dumps(render_json_schema(catalog) if fmt == 'row-schema' else catalog, indent=2)
    if print_:
        click.echo(text)
    else:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(text)
        except PermissionError as e:
            raise UserPermissionError(f"Cannot write to '{output}': permission denied.") from e
        click.echo(f"Wrote schema {fmt} to '{output}'.")


def _parse_slice_size(items: tuple) -> dict:
    """Parse ('Z=1', 'Y=256') → {'Z': 1, 'Y': 256}. Values are ints; -1 means no slicing."""
    result = {}
    for item in items:
        if "=" not in item:
            raise click.BadParameter(f"Expected format DIM=SIZE (e.g. Z=1), got: {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise click.BadParameter(f"Expected format DIM=SIZE (e.g. Z=1), got: {item!r}")
        try:
            sz = int(v.strip())
        except ValueError:
            raise click.BadParameter(f"Size must be an integer, got: {v!r}")
        if sz != -1 and sz < 1:
            raise click.BadParameter(f"Size for '{k}' must be -1 or a positive integer, got: {sz}")
        result[k] = sz
    return result


def _parse_dims(dims: tuple) -> dict:
    """Parse ('t=0', 'z=1') → {'t': '0', 'z': '1'}."""
    result = {}
    for item in dims:
        s = str(item)
        if "=" not in s:
            raise click.BadParameter(f"Expected format key=value (e.g. z=1), got: {s!r}")
        k, v = s.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k or not v:
            raise click.BadParameter(f"Expected format key=value (e.g. z=1), got: {s!r}")
        if v.startswith(k):
            raise click.BadParameter(f"Use {k}=<value> (e.g. {k}=1), not {k}={v}")
        result[k] = v
    return result


def _parse_filter(filter_col, filter_op, filter_value) -> dict | None:
    """Build filter_by dict from CLI args, or None if none given. Rejects partial flags."""
    provided = [filter_col is not None, filter_op is not None, filter_value is not None]
    if any(provided) and not all(provided):
        raise click.BadParameter(
            "Filtering requires all three options together: --filter-col, --filter-op, and --filter-val."
        )
    if all(provided):
        return {filter_col: {"op": filter_op, "value": filter_value}}
    return None


if __name__ == '__main__':
    cli()
