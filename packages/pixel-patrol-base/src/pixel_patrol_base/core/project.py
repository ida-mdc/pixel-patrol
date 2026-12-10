import logging
import os
import sys
from pathlib import Path
import dataclasses
from typing import Any, Dict, List, Union, Iterable, Optional, Set, Callable
import click
import polars as pl

from pixel_patrol_base.core import processing, validation
from pixel_patrol_base.core.contracts import PixelPatrolLoader
from pixel_patrol_base.core.processing_config import ProcessingConfig
from pixel_patrol_base.exceptions import UserValueError
from pixel_patrol_base.plugin_registry import discover_loader, discover_processor_plugins
from pixel_patrol_base.utils.path_utils import process_new_paths_for_redundancy, resolve_parquet_output_path
from pixel_patrol_base.io.parquet_io import save_parquet


logger = logging.getLogger(__name__)


class Project:

    def __init__(self, name: str, base_dir: Union[str, Path], loader: Optional[str]=None, output_path: Optional[Union[str, Path]]=None):

        validation.validate_project_name(name)
        self.name: str = name
        self.base_dir = base_dir

        if output_path is None:
            output_path = Path(self.base_dir) / f"{self.name}.parquet"
            logger.debug(f"Project Core: No output_path specified; inferring: '{output_path}'.")
        self.output_path: Path = resolve_parquet_output_path(output_path)

        self.loader: Optional[PixelPatrolLoader] = discover_loader(loader_id=loader) if loader else None
        self.paths: List[Path] = [self.base_dir]
        self.output_written: bool = False

        if loader is None:
            logger.warning(f"Project Core: No loader specified for project '{self.name}'. Only basic file information will be extracted.")
        logger.debug(f"Project Core: Project '{self.name}' initialized with loader {self.loader.NAME if self.loader else 'None' } and base dir: {self.base_dir}.")


    @property
    def base_dir(self) -> Optional[Path]:
        return self._base_dir

    @base_dir.setter
    def base_dir(self, value: Union[str, Path]) -> None:
        """Set and validate the project base directory."""
        logger.debug(f"Project Core: Attempting to set project base directory to '{value}'.")
        resolved_base = validation.resolve_and_validate_base_dir(value)
        self._base_dir = resolved_base
        logger.debug(f"Project Core: Project base directory set to: '{self._base_dir}'.")


    def add_paths(self, paths: Union[str, Path, Iterable[Union[str, Path]]]) -> "Project":
        logger.debug(f"Project Core: Attempting to add paths to project '{self.name}'.")

        paths_to_add_raw = validation.validate_paths_type(paths)

        validated_paths_to_process = [validation.resolve_and_validate_project_path(p, self.base_dir)
                                      for p in paths_to_add_raw]
        invalid = [f"'{p}'" for p, v in zip(paths_to_add_raw, validated_paths_to_process) if v is None]
        if invalid:
            raise UserValueError(f"Invalid path(s), not a folder inside '{self.base_dir}': {', '.join(invalid)}")

        if not validated_paths_to_process:
            logger.info(f"Project Core: No paths provided to add to project '{self.name}'. No change.")
            return self

        initial_paths_set = set(self.paths)
        temp_final_paths_set = set(self.paths).copy()  # Start with current paths
        if len(self.paths) == 1 and self.paths[0] == self.base_dir:
            logger.debug(
                "Project Core: Explicit paths being added, removing base directory from initial paths set for redundancy check.")
            temp_final_paths_set.clear()

        updated_paths_set = process_new_paths_for_redundancy(
            validated_paths_to_process,
            temp_final_paths_set  # Use the potentially modified set
        )

        self.paths = sorted(list(updated_paths_set))

        if set(self.paths) != initial_paths_set:
            logger.debug(f"Project Core: Paths updated for project '{self.name}'. Total paths count: {len(self.paths)}.")
        else:
            logger.debug(
                f"Project Core: No change to project paths for '{self.name}'. Total paths count: {len(self.paths)}.")

        logger.debug(f"Project Core: Current project paths: {self.paths}")
        return self


    def delete_path(self, path: Union[str, Path]) -> "Project":
        logger.debug(f"Project Core: Attempting to delete path '{path}' from project '{self.name}'.")

        resolved_p_to_delete = validation.resolve_and_validate_project_path(path, self.base_dir)

        if resolved_p_to_delete is None:
            logger.error(f"Project Core: Invalid or inaccessible path '{path}' provided for deletion. Cannot proceed.")
            raise UserValueError(f"Cannot delete path: '{path}' is invalid, inaccessible, or outside the project base.")

        if len(self.paths) == 1 and self.paths[0] == resolved_p_to_delete:
            self.paths = [self.base_dir]
            logger.info(
                f"Project Core: Last specific path '{resolved_p_to_delete}' deleted; re-added base directory '{self.base_dir}'.")
            return self

        initial_len = len(self.paths)
        self.paths = [p for p in self.paths if p != resolved_p_to_delete]

        if len(self.paths) < initial_len:
            logger.debug(f"Project Core: Successfully deleted path '{resolved_p_to_delete}' from project '{self.name}'.")

        else:
            logger.warning(
                f"Project Core: Path '{resolved_p_to_delete}' was not found in project '{self.name}' paths. No change.")

        return self


    def _prepare_processing_config(
            self,
            processing_config: Optional[ProcessingConfig],
    ) -> tuple:
        """Resolve config, select processors, populate metadata, and log the run header.

        Returns (config, processors) so process_records stays a thin orchestrator.
        """
        config: ProcessingConfig = processing_config or ProcessingConfig()
        config = dataclasses.replace(
            config,
            selected_file_extensions=_resolve_extensions(config.selected_file_extensions, self.loader),
        )
        self.metadata = config.metadata.populate_from_project(self)

        processors = _filter_processors(discover_processor_plugins(), config)

        logger.info("Input:      %s", ", ".join(str(p) for p in self.paths))
        logger.info("Output:     %s", self.output_path)
        logger.info("Loader:     %s", self.loader.NAME if self.loader else "none")
        logger.info("Processors: %s", ", ".join(p.NAME for p in processors) or "none")

        return config, processors


    def process_records(
            self,
            processing_config: Optional[ProcessingConfig] = None,
            progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> "Project":
        """Process files and save the result parquet.

        Args:
            processing_config: Runtime options (extensions, processors, flush behaviour, …).
                               If None, defaults are used.
            progress_callback: Optional callback(done, total) called per completed record.
        """
        config, processors = self._prepare_processing_config(processing_config)
        parts_dir = self.output_path.parent / f"_parts_{self.output_path.stem}"
        processing.cleanup_chunks_dir(parts_dir)  # clear any stale parts from a previous run

        records_df, stats = processing.build_records_df(
            bases=self.paths,
            base_dir=self.base_dir,
            loader=self.loader,
            processors=processors,
            config=config,
            parts_dir=parts_dir,
            on_progress=progress_callback,
        )

        self._save_result(records_df, stats, parts_dir, config, processors)
        return self


    def _save_result(
            self,
            records_df: Optional[pl.DataFrame],
            processing_stats: dict,
            parts_dir:  Path,
            config:     ProcessingConfig,
            processors: list,
    ) -> None:
        """Write the final parquet via the appropriate path.

          - records_df is None  → parts on disk → save_parquet_from_parts (streaming)
          - records_df is set   → in-memory     → save_parquet
        """
        rgs_kwargs: Dict = {}
        if config.parquet_row_group_size is not None:
            rgs_kwargs["row_group_size"] = config.parquet_row_group_size

        expected_parts = [Path(p) for p in processing_stats.pop("part_paths", [])]  # not persisted metadata
        raw_failed = processing_stats.pop("failed_files", [])  # not persisted in stats
        if raw_failed:
            self.metadata.failed_files = _sanitize_failed_files(raw_failed, self.base_dir)

        if processing_stats:
            for k, v in _processing_params(config).items():
                processing_stats.setdefault(k, v)  # the pipeline's own value wins (e.g. cluster-derived mb_per_worker)
            self.metadata.processing_stats = processing_stats
            _log_processing_summary(self.name, processing_stats)

        # Computed once, embedded in the parquet footer and printed below.
        params = {k: processing_stats.get(k, v) for k, v in _processing_params(config).items()}
        self.metadata.privacy_summary = _privacy_disclosure_lines(
            self.loader, processors, config.metadata.omit_base_dir, params
        )

        saved = False

        if records_df is None:
            parts_on_disk = set(parts_dir.glob("part_*.parquet")) if parts_dir.exists() else set()
            stale = parts_on_disk - set(expected_parts)
            missing = set(expected_parts) - parts_on_disk
            if stale:
                logger.warning("Project Core: ignoring %d unexpected leftover part file(s) in '%s'",
                               len(stale), parts_dir)
            if missing:
                logger.warning("Project Core: %d expected part file(s) are missing from '%s'; output may be incomplete",
                               len(missing), parts_dir)
            parts_to_save = sorted(p for p in expected_parts if p in parts_on_disk)
            if not parts_to_save:
                logger.warning("Project Core: No files found/processed.")
                return
            logger.info("Project Core: streaming %d parts → '%s'", len(parts_to_save), self.output_path)
            try:
                processing.save_parquet_from_parts(
                    parts_to_save, self.output_path, self.metadata, **rgs_kwargs
                )
                processing.cleanup_chunks_dir(parts_dir)
                saved = True
            except Exception as e:
                logger.warning("Project Core: Could not save parquet to '%s': %s", self.output_path, e)

        elif records_df.is_empty():
            logger.warning("Project Core: No files found/processed.")

        else:
            try:
                save_parquet(records_df, self.output_path, self.metadata, **rgs_kwargs)
                processing.cleanup_chunks_dir(parts_dir)
                saved = True
            except Exception as e:
                logger.warning("Project Core: Could not save parquet to '%s': %s", self.output_path, e)

        if saved:
            self.output_written = True
            _log_privacy_disclosure(self.metadata.privacy_summary)
            logger.info(_output_log_style("Output → '%s'", fg="green", bold=True), self.output_path)
            n_failed = processing_stats.get("n_images_failed", 0)
            if n_failed:
                logger.warning(_output_log_style(
                    "%d image(s) failed and are missing from the table - see errors/warnings "
                    "above; try raising --mb-per-worker or lowering --max-workers.",
                    fg="red", bold=True,
                ), n_failed)


    def get_name(self) -> str:
        """Get the project name."""
        return self.name

    def get_base_dir(self) -> Optional[Path]:
        return self.base_dir

    def get_paths(self) -> List[Path]:
        """Get the list of directory paths added to the project."""
        return self.paths

    def get_loader(self) -> PixelPatrolLoader:
        return self.loader

    def get_output_path(self) -> Path:
        return self.output_path


def _sanitize_failed_files(raw: list, base_dir: Optional[str]) -> list:
    base = Path(base_dir) if base_dir and base_dir != "/" else None
    def _sanitize(f: dict) -> dict:
        p = Path(f["path"])
        path = str(p.relative_to(base)) if base and p.is_relative_to(base) else f["path"]
        error = f["error"]
        if base:
            for base_str in dict.fromkeys([str(base), base_dir]):  # deduplicated, order-preserving
                for sep in (os.sep, "/"):
                    prefix = base_str + sep
                    if prefix in error:
                        error = error.replace(prefix, "<base_path>/")
        return {**f, "path": path, "error": error}
    return [_sanitize(f) for f in raw]


def _processing_params(config) -> Dict[str, Any]:
    """Processing-config fields that affect the resulting statistics (chunking, aggregation
    granularity, …). Single source of truth for pp_processing_stats and the privacy disclosure.
    """
    return {
        "mb_per_worker":       config.effective_mb_per_worker(),
        "max_images_per_task": config.max_images_per_task,
        "slice_size":          config.slice_size,
    }


def _privacy_disclosure_lines(loader, processors: list, omit_base_dir: bool, params: Dict[str, Any]) -> List[str]:
    """Human-readable summary of what this run stores in the parquet, so users know
    what they're sharing before they hand the file to someone else.
    """
    lines = [
        "- base directory: "
        + ("omitted (--omit-base-dir)" if omit_base_dir
           else "included in file metadata (pass --omit-base-dir to exclude)"),
        "- file paths relative to base directory",
    ]

    if loader is not None:
        lines.append(f"- image metadata from the '{loader.NAME}' loader: can include any metadata field the loader extracted")

    proc_names = [p.NAME for p in processors]
    if "thumbnail" in proc_names:
        lines.append("- small image thumbnails")
    stat_procs = [n for n in proc_names if n != "thumbnail"]
    if stat_procs:
        lines.append(f"- derived image data statistics from: {', '.join(stat_procs)}")

    params_str = ", ".join(f"{k}={v}" for k, v in params.items())
    lines.append(f"- processing parameters affecting results: {params_str}")

    return lines


def _log_privacy_disclosure(lines: List[str]) -> None:
    """Print a hard-to-miss "what's in this file" banner, once, after the parquet
    is actually written - i.e. the last thing on screen, not buried under the
    progress bar and pipeline noise that precedes it.

    Takes the already-computed lines (same ones embedded in the parquet footer
    as pp_privacy_summary) rather than recomputing them, so the CLI banner and
    the viewer's report footer can never say different things.
    """
    banner = "=" * 70
    logger.info(_output_log_style(banner, fg="yellow", bold=True))
    logger.info(_output_log_style("WHAT'S IN THIS FILE (read before sharing):", fg="yellow", bold=True))
    for line in lines:
        logger.info(line)
    logger.info("Details: https://pixelpatrol.app/docs/latest/privacy/")
    logger.info(_output_log_style(banner, fg="yellow", bold=True))


def _log_processing_summary(project_name: str, stats: dict) -> None:
    wall_s  = stats.get("wall_s", 0.0)
    n_files = stats.get("n_files", 0)
    n_tasks = stats.get("n_tasks", 0)
    n_w     = stats.get("n_workers", 0)
    load_s  = stats.get("load_cpu_s", 0.0)
    proc_s  = {k[5:]: v for k, v in stats.items() if k.startswith("proc_")}

    def _fmt_s(s: float) -> str:
        if s < 60:
            return f"{s:.1f} s"
        m, sec = divmod(int(s), 60)
        return f"{m}m {sec:02d}s" if m < 60 else f"{m // 60}h {m % 60:02d}m"

    throughput = n_files / wall_s if wall_s > 0 else 0.0
    n_images = stats.get("n_images_processed", 0) + stats.get("n_images_failed", 0)
    if n_images > n_files:
        logger.info("Done:       %d files x %d images in %s  ·  %.1f files/s",
                    n_files, n_images, _fmt_s(wall_s), throughput)
    else:
        logger.info("Done:       %d files in %s  ·  %.1f files/s", n_files, _fmt_s(wall_s), throughput)

    total_cpu = load_s + sum(proc_s.values())
    logger.debug("processing stats: wall=%s cpu=%s tasks=%d workers=%d",
                 _fmt_s(wall_s), _fmt_s(total_cpu), n_tasks, n_w)
    for stage, cpu_s in ([("loading", load_s)] + list(proc_s.items())):
        logger.debug("  %-20s %s  (%.1f s/file)", stage, _fmt_s(cpu_s),
                     cpu_s / n_files if n_files else 0)


def _collect_related_processors(
    initial_names: Set[str],
    neighbors: Dict[str, Iterable[str]],
) -> tuple[Set[str], Dict[str, Set[str]]]:
    """Walk ``neighbors`` from ``initial_names``; return ``(all_reached, {added: {triggered_by}})``."""
    reached = set(initial_names)
    added_by: Dict[str, Set[str]] = {}
    queue = list(initial_names)
    while queue:
        src = queue.pop()
        for dst in neighbors.get(src, ()):
            if dst not in reached:
                reached.add(dst)
                queue.append(dst)
            if dst not in initial_names:
                added_by.setdefault(dst, set()).add(src)
    return reached, added_by


def _filter_processors(processors: list, config: "ProcessingConfig") -> list:
    """Apply config.processors_included/excluded and resolve REQUIRED_PROCESSORS order."""
    by_name = {p.NAME: p for p in processors}
    unknown = (config.processors_included | config.processors_excluded) - by_name.keys()
    if unknown:
        raise UserValueError(f"Unknown processor(s): {', '.join(sorted(unknown))}. "
                             f"Available: {', '.join(sorted(by_name))}.")
    if config.processors_included and config.processors_excluded:
        raise UserValueError("Cannot set both processors_included and processors_excluded.")

    if config.processors_included:
        deps = {p.NAME: [d for d in (getattr(p, "REQUIRED_PROCESSORS", ()) or ()) if d in by_name]
                for p in processors}
        selected_names, auto_enabled = _collect_related_processors(config.processors_included, deps)
        for dep, requirers in sorted(auto_enabled.items()):
            logger.info("Auto-enabling processor '%s' (required by %s).", dep, ", ".join(sorted(requirers)))
        selected = [p for p in processors if p.NAME in selected_names]
    elif config.processors_excluded:
        dependents: Dict[str, List[str]] = {}
        for p in processors:
            for dep in getattr(p, "REQUIRED_PROCESSORS", ()) or ():
                dependents.setdefault(dep, []).append(p.NAME)
        excluded_names, skipped = _collect_related_processors(config.processors_excluded, dependents)
        for name, reasons in sorted(skipped.items()):
            logger.warning("Skipping processor '%s': requires excluded processor(s) %s.", name, ", ".join(sorted(reasons)))
        selected = [p for p in processors if p.NAME not in excluded_names]
    else:
        selected = list(processors)

    return processing.resolve_processor_dependencies(selected)


def _resolve_extensions(
        proposed: Union[Set[str], str],
        loader: Optional[PixelPatrolLoader],
) -> Union[Set[str], str]:
    """
    Resolves selected_file_extensions against the loader's supported extensions.

    Rules:
    - "all" with loader    -> loader.SUPPORTED_EXTENSIONS
    - "all" without loader -> "all"
    - Set[str] with loader -> lowercased, filtered against SUPPORTED_EXTENSIONS (warns on unknowns)
    - Set[str] no loader   -> lowercased as-is
    - Empty set            -> empty set (caller decides whether to error)
    - Other type           -> TypeError
    """
    if isinstance(proposed, str) and proposed.lower() == "all":
        if loader is None:
            logger.debug("Project Core: All file extensions are selected.")
            return "all"
        else:
            logger.debug(f"Project Core: Using loader-supported extensions: {loader.SUPPORTED_EXTENSIONS}")
            return loader.SUPPORTED_EXTENSIONS

    if isinstance(proposed, set):
        proposed = {x.lower() for x in proposed if isinstance(x, str)}
        if not proposed:
            logger.warning("Project Core: selected_file_extensions is an empty set - no file will be processed.")
            return set()
        if loader is None:
            logger.debug(f"Project Core: File extensions selected: {proposed}")
            return proposed
        else:
            resolved = validation.validate_and_filter_extensions(proposed, loader.SUPPORTED_EXTENSIONS)
            if not resolved:
                logger.warning(
                    "Project Core: No loader-supported file extensions provided. No files will be processed.")
                return set()
            logger.debug(f"Project Core: File extensions set to: {resolved}.")
            return resolved

    logger.error(f"Project Core: Invalid type for selected_file_extensions: {type(proposed)}")
    raise TypeError("selected_file_extensions must be 'all' or a Set[str].")


def _output_log_style(text: str, **kwargs) -> str:
    """click.style, but only when stderr is a real terminal - avoids leaking raw
    ANSI escapes into piped output or log files."""
    return click.style(text, **kwargs) if sys.stderr.isatty() else text
