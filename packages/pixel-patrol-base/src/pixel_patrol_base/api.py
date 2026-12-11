import logging
from datetime import datetime
from pathlib import Path
from typing import Union, Iterable, List, Optional, Callable, Set, Dict
from pixel_patrol_base.config import SPRITE_SIZE
from pixel_patrol_base.core.processing import check_processor_selection, processors_running_by_default, without_excluded
from pixel_patrol_base.core.project import Project
from pixel_patrol_base.core.processing_config import ProcessingConfig
from pixel_patrol_base.core.project_metadata import ProjectMetadata
from pixel_patrol_base.exceptions import UserFileNotFoundError, UserValueError
from pixel_patrol_base.io.parquet_io import load_parquet
from pixel_patrol_base.plugin_registry import discover_loader, discover_processor_plugins
from pixel_patrol_base.plugins.processors.slice_views_processor import SliceViewsProcessor
from pixel_patrol_base.plugins.processors.window_processor import WindowProcessor
from pixel_patrol_base.viewer_pages import build_single_file_viewer_html, build_github_pages_site
from pixel_patrol_base.viewer_server import serve_viewer


logger = logging.getLogger(__name__)

def create_project(name: str,
                   base_dir: Union[str, Path],
                   loader: Optional[str] = None,
                   output_path: Optional[Union[str, Path]] = None
                   ) -> Project:
    logger.debug(f"API Call: Creating new project '{name}' with base directory '{base_dir}'.")
    return Project(name, base_dir, loader, output_path)

def add_paths(project: Project, paths: Union[str, Path, Iterable[Union[str, Path]]]) -> Project:
    logger.debug(f"API Call: Adding paths to project '{project.name}'.")
    return project.add_paths(paths)

def delete_path(project: Project, path: str) -> Project:
    logger.debug(f"API Call: deleting paths from project '{project.name}'.")
    return project.delete_path(path)


def process_files(
        project: Project,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        # --- Processor selection ---
        processors_included: Optional[Set[str]] = None,
        processors_excluded: Optional[Set[str]] = None,
        # --- File selection ---
        selected_file_extensions: Union[Set[str], str, None] = None,
        # --- Run behaviour ---
        max_workers: Optional[int] = None,
        mb_per_worker: Optional[float] = None,
        max_images_per_task: Optional[int] = None,
        slice_size: Optional[Dict[str, int]] = None,
        rows_per_part: Optional[int] = None,
        parquet_row_group_size: Optional[int] = None,
        # --- Metadata ---
        flavor: Optional[str] = None,
        description: Optional[str] = None,
        omit_base_dir: bool = False,
        # --- Logging ---
        log_file: bool = False,
) -> Project:
    """
    Process files in the project and write the .parquet table.

    Args:
        project:                    The project to process.
        progress_callback:          Optional callback(done: int, total: int) called per
                                    completed record. total is -1 until the full count is known.
        processors_included:        Run only these processor IDs, e.g. {"raster-basic", "thumbnail"}.
                                    Required dependencies are enabled automatically.
                                    Cannot be combined with processors_excluded.
        processors_excluded:        Skip these processor IDs (and any processors that depend on
                                    them), e.g. {"raster-quality"}. Cannot be combined with
                                    processors_included.
        selected_file_extensions:   Extensions to process, e.g. {"tif", "nd2"}, or "all".
                                    Defaults to "all": all extensions supported by the loader
                                    (every file if no loader is set).
        max_workers:                Maximum number of parallel Dask workers. None = as many
                                    as fit in free RAM, at most the CPU count. Use 1 to
                                    disable parallelism.
                                    Ignored when a Dask client already exists.
        mb_per_worker:              RAM per worker in MB (default: 4096). More RAM per worker
                                    means fewer parallel workers. Images larger than 1/8 of this
                                    are split into chunks; smaller images are batched up to that
                                    size. With an existing Dask cluster, defaults to the smallest
                                    worker's memory.
        max_images_per_task:        Max images per batch task or sub-images per container task
                                    (default: 200).
        slice_size:                 Per-dimension granularity of statistics in the output table.
                                    {"Z": 1} produces one set of statistics per Z slice;
                                    {"Z": 5} groups every 5 slices. By default X and Y are
                                    not sliced and all other dims step by 1. Use -1 for no
                                    slicing along that dimension. None = default.
        rows_per_part:              Rows buffered before flushing to a temporary file (default: 10000).
        parquet_row_group_size:     Rows per row group in the final parquet (default: 2048).
                                    Smaller values speed up thumbnail sampling in the viewer.
        flavor:                     Label shown next to the title in the viewer.
        description:                Free-form description shown below the title in the viewer and embedded in the parquet metadata.
        omit_base_dir:              If True, the base directory is not stored in the parquet
                                    metadata. Useful when sharing tables without revealing
                                    local filesystem paths (default: False).
        log_file:                   Write a DEBUG-level log file alongside the output parquet.
                                    INFO and WARNING still appear in the terminal as usual.

    Returns:
        The project (use api.load(output_path) to access the results as a DataFrame).
    """
    if log_file:
        _setup_file_logging(project)
    processing_config = ProcessingConfig.from_user_args(
        processors_included=processors_included or set(),
        processors_excluded=processors_excluded or set(),
        selected_file_extensions=selected_file_extensions or "all",
        max_workers=max_workers,
        mb_per_worker=mb_per_worker,
        max_images_per_task=max_images_per_task,
        slice_size=slice_size,
        rows_per_part=rows_per_part,
        parquet_row_group_size=parquet_row_group_size,
        metadata=ProjectMetadata(
            flavor=flavor or "",
            description=description or "",
            omit_base_dir=omit_base_dir,
        ),
    )
    logger.debug(f"API Call: Processing files and building DataFrame for project '{project.name}'.")
    return project.process_records(progress_callback=progress_callback, processing_config=processing_config)


def view(
        source: Union[Project, Path, str],
        port: int = 8052,
        open_browser: bool = True,
        group_col: Optional[str] = None,
        filter_by: Optional[Dict] = None,
        dimensions: Optional[Dict[str, str]] = None,
        widgets_excluded: Optional[Set[str]] = None,
        is_show_significance: bool = False,
        palette: Optional[str] = None,
) -> None:
    """
    Open a parquet file in the PixelPatrol viewer backed by a local Python server.

    Args:
        source:               A processed Project or path to a .parquet file.
        port:                 Port for the local server (default 8052).
        open_browser:         Open the viewer in the default browser (default True).
        group_col:            Column to group by on first load.
        filter_by:            Initial filter, e.g. {"file_extension": {"op": "in", "value": "tif,png"}}.
        dimensions:           Dimension selections, e.g. {"t": "0", "z": "1"}.
        widgets_excluded:     Set of plugin IDs to hide, e.g. {"histogram", "summary"}.
        is_show_significance: Show statistical significance brackets.
        palette:              Color palette name (default "tab10").

    Example:
        >>> from pixel_patrol_base import api
        >>> api.view(
        ...     "my_project.parquet",
        ...     group_col="file_extension",
        ...     filter_by={"file_extension": {"op": "in", "value": "tif,png"}},
        ...     dimensions={"t": "0"},
        ...     widgets_excluded={"histogram"},
        ... )
    """

    path = _resolve_parquet_path(source)
    serve_viewer(
        path,
        port=port,
        open_browser=open_browser,
        group_col=group_col,
        filter_by=filter_by,
        dimensions=dimensions,
        widgets_excluded=widgets_excluded,
        is_show_significance=is_show_significance,
        palette=palette,
    )


_MIN_TILE = SPRITE_SIZE   # a tile is never smaller than the pictures kept of the telling ones
_MIN_TILES_PER_SIDE = 3  # a smaller image is not tiled: a grid of one or two squares says nothing about it
_MAX_STACK_BLOCKS = 64   # the planes of a stack are measured in at most this many blocks in all ...
_MAX_MEASUREMENTS = 20_000   # ... and fewer when tiles x blocks x channels would be more measurements than this: every one is a row, and a few minutes of work


def single_image_slicing(image: Union[str, Path], loader: str, grid: int = 32) -> Dict[str, int]:
    """Slice sizes for processing ONE image: about ``grid`` X/Y tiles along the long side, each at least _MIN_TILE pixels across (none when X or Y would get fewer than _MIN_TILES_PER_SIDE), channels one at a time,
    and the stack axes cut so that together they make at most _MAX_STACK_BLOCKS blocks, fewer for an image with so many tiles and channels that every tile-and-block pair would be more than _MAX_MEASUREMENTS measurements."""
    info = discover_loader(loader).read_header(Path(image))
    sizes = dict(zip(info.dim_order.upper(), info.shape))
    long_side = max(sizes["X"], sizes["Y"])
    tile = max(_MIN_TILE, -(-long_side // grid))
    slicing = {"X": tile, "Y": tile} if min(sizes["X"], sizes["Y"]) // tile >= _MIN_TILES_PER_SIDE else {}
    stack = [axis for axis in sizes if axis not in "XYC" and sizes[axis] > 1]
    tiles = -(-sizes["X"] // tile) * -(-sizes["Y"] // tile) if slicing else 1
    blocks = max(1, min(_MAX_STACK_BLOCKS, _MAX_MEASUREMENTS // (tiles * sizes.get("C", 1))))
    per_axis = next(k for k in range(blocks, 0, -1) if k ** len(stack) <= blocks) if stack else 1
    for axis in stack:
        if sizes[axis] > per_axis:
            slicing[axis] = -(-sizes[axis] // per_axis)
    return slicing


def _single_image_processors(included: Optional[Set[str]], excluded: Optional[Set[str]], tiled: bool = True) -> Set[str]:
    """What a single image runs: what would run anyway, plus the opt-in processors that keep its previews, less what is excluded
    and what needs an excluded processor. Windows are tiles worth a closer look, so an image that is not cut into tiles has none."""
    known = discover_processor_plugins()
    check_processor_selection(known, set(included or ()), set(excluded or ()))
    previews = {SliceViewsProcessor.NAME, *({WindowProcessor.NAME} if tiled else set())}
    chosen = [p for p in known if p.NAME in included] if included else processors_running_by_default(known)
    wanted = chosen + [p for p in known if p.NAME in previews and p not in chosen]
    return {p.NAME for p in without_excluded(wanted, set(excluded or ()))}


def process_image(project: Project, image: Union[str, Path], slice_size: Optional[Dict[str, int]] = None,
                  processors_included: Optional[Set[str]] = None, processors_excluded: Optional[Set[str]] = None,
                  **process_kwargs) -> Project:
    """
    Process ONE image in detail and write the .parquet table, so the report can show that image on its own.

    The image is cut into tiles (and long stack axes into blocks) with `single_image_slicing`, unless `slice_size` says otherwise, and keeps
    the previews the one-image report shows (slice views and, for a tiled image, windows) next to the processors that would run anyway.
    Every other argument is the one of `process_files`. The project needs a loader.
    """
    if project.loader is None:
        raise UserValueError("Processing a single image needs a loader.")
    project.paths = [Path(image)]                      # the image itself, not the folder around it
    slice_size = slice_size or single_image_slicing(image, project.loader.NAME)
    tiled = bool({"X", "Y"} & set(slice_size))
    return process_files(project, slice_size=slice_size, processors_included=_single_image_processors(processors_included, processors_excluded, tiled),
                         processors_excluded=None, **process_kwargs)


def build_viewer(
    output: Union[str, Path],
    offline: bool = False,
) -> Path:
    """
    Build a static viewer from the installed web viewer bundle.

    If OUTPUT ends in .html or .htm, writes a single HTML file - share it
    alongside your .parquet file. By default this is a light (~7 MB) file that
    inlines the app bundle but loads DuckDB WASM from a CDN; it works for any
    installed version and needs a network connection only for DuckDB.

    Pass offline=True to inline all JS/CSS/WASM into a large self-contained file
    that works with no network access.

    Otherwise OUTPUT is treated as a directory and a GitHub Pages-style site
    is written there, with the viewer (index.html + assets + extensions) in
    OUTPUT/viewer/ - deploy to any static host and open it with a ?data= URL
    pointing to your parquet.
    (offline does not apply to the directory build.)

    Args:
        output: Path to a .html file or a directory.
        offline: For single-file builds, inline all dependencies (incl. WASM).

    Returns:
        Path to the written file or directory.

    Examples:
        >>> from pixel_patrol_base import api
        >>> api.build_viewer("viewer.html")                 # light single file
        >>> api.build_viewer("viewer.html", offline=True)   # self-contained
        # OR
        >>> api.build_viewer("site/")                       # site folder
    """

    output = Path(output)
    if output.suffix.lower() in {".html", ".htm"}:
        out = build_single_file_viewer_html(output, offline=offline)
        logger.info("Single-file viewer written to: '%s'", out)
    else:
        out = build_github_pages_site(output)
        logger.info("Static viewer site written to: '%s'", out)
    return out


def load(src: Path) -> tuple:
    """
    Load a saved project parquet file.
    Returns (records_df, metadata).

    Args:
        src: Path to the .parquet file saved by process_files.
    """
    logger.debug(f"API Call: Loading project from '{src}'.")
    records_df, metadata = load_parquet(src)
    logger.debug(f"API Call: Loaded '{metadata.project_name}' from '{src}'.")
    return records_df, metadata


def get_name(project: Project) -> str:
    return project.get_name()

def get_base_dir(project: Project) -> Optional[Path]:
    return project.get_base_dir()

def get_paths(project: Project) -> List[Path]:
    return project.get_paths()


def _setup_file_logging(project: Project) -> None:
    """Attach a DEBUG-level FileHandler to the root logger, adjacent to the output parquet.

    Existing handlers (e.g. the terminal StreamHandler) are kept at INFO so
    terminal output is unchanged - only the file receives DEBUG messages.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = project.output_path.with_name(f"{project.output_path.stem}_{ts}.log")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for h in root.handlers:
        if not isinstance(h, logging.FileHandler):
            h.setLevel(logging.INFO)
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s", datefmt="%H:%M:%S"))
    root.addHandler(fh)
    # These two loggers never propagate to root - attach fh directly or the debug file misses them.
    logging.getLogger("distributed").addHandler(fh)
    logging.getLogger("distributed.worker.memory").addHandler(fh)
    logger.info("Debug log → '%s'", log_path)


def _resolve_parquet_path(source: Union[Project, Path, str]) -> Path:
    if isinstance(source, Project):
        p = source.get_output_path()
        if p is None:
            raise UserValueError(
                "Project has no output path. "
                "Pass an explicit parquet path or call process_files() first."
            )
        path = Path(p).resolve()
    else:
        path = Path(source).resolve()

    if not path.exists():
        raise UserFileNotFoundError(f"Parquet file not found: {path}")
    if path.suffix.lower() != ".parquet":
        raise UserValueError(f"Expected a .parquet file, got: {path}")
    return path