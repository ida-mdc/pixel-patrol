import logging
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple, Union
import os
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# Marks a discovered path as a folder dataset (zarr store, cell folder, …). Private to
# the discovery → planning handoff: the planner pops it, so it never reaches the table.
FOLDER_DATASET_KEY = "__folder_dataset"


def _folder_dataset_size(path: Path) -> int:
    """Total size of the files inside a folder dataset.

    A directory's own st_size is its inode - a few KB whatever it holds - so a
    folder-based record has to add its contents up to report the size_bytes the schema
    promises ("aggregated for folders"). One metadata pass per claimed dataset.
    """
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.stat(os.path.join(root, name)).st_size
            except OSError:
                continue
    return total


def _discover_files(
    bases:                 List[Path],
    accepted_extensions:   Union[Set[str], str],
    folder_extensions:     Optional[Set[str]] = None,
    base_dir:              Optional[Path] = None,
    is_folder_dataset:     Optional[Callable[[Path], bool]] = None,
    folder_file_extension: Optional[str] = None,
) -> Iterator[Tuple[Path, dict]]:
    """Yield (file_path, file_metadata) for every matching file under bases, one at a time.

    accepted_extensions:
      "all"     → accept every file regardless of extension
      Set[str]  → accept only files whose suffix is in the set (dot-prefixed, lowercase);
                  compound extensions like "nii.gz" are supported and matched against the
                  joined last two suffixes (e.g. ".nii.gz").

    folder_extensions: dot-stripped lowercase extensions that identify folder datasets
      (e.g. {"zarr"}).  Matching directories are yielded as files and their contents
      are not descended into.

    is_folder_dataset: callable that returns True for directories that are one dataset.
    folder_file_extension: file_extension to report for is_folder_dataset hits (folders have no suffix).

    file_metadata contains all filesystem attributes compatible with the original
    processing output: path, name, type, depth, size_bytes, file_extension,
    modification_date, imported_path, common_base, and
    imported_path_short (only when len(bases) > 1).  Folder datasets are sized by their
    contents and marked with FOLDER_DATASET_KEY, so planning can route them by header.

    No file is opened or loaded. Runs concurrently with _plan_tasks via the generator
    protocol - yields tasks to workers before the scan completes.
    """
    extensions: Optional[Set[str]] = (
        None if accepted_extensions == "all"
        else {e.lower() if e.startswith(".") else "." + e.lower() for e in accepted_extensions}
    )
    folder_exts: Set[str] = {e.lower().lstrip(".") for e in (folder_extensions or set())}

    str_bases = [str(Path(b).resolve()) for b in bases]
    common_base_path = os.path.commonpath(str_bases) if len(str_bases) > 1 else str_bases[0]
    common_base_name = Path(common_base_path).name or common_base_path
    multiple_bases   = len(bases) > 1

    for base in bases:
        base_path  = Path(base).resolve()
        base_str   = str(base_path)
        path_short = base_str[len(common_base_path):].lstrip(os.sep) if multiple_bases else None

        def _make_meta(path: Path, stat, depth: int) -> Dict[str, Any]:
            ext = path.suffix.lower().lstrip(".")
            # Prefer compound extension (e.g. "nii.gz") when it is in the accepted set.
            if extensions is not None and len(path.suffixes) >= 2:
                compound = "".join(path.suffixes[-2:]).lower().lstrip(".")
                if ("." + compound) in extensions:
                    ext = compound
            anchor = base_dir if base_dir is not None else None
            path_val   = str(path.relative_to(anchor))   if anchor else str(path)
            import_val = str(base_path.relative_to(anchor)) if anchor else base_str
            m: Dict[str, Any] = {
                "path":              path_val,
                "name":              path.name,
                "type":              "file",
                "depth":             depth,
                "size_bytes":        stat.st_size,
                "file_extension":    ext,
                "modification_date": datetime.fromtimestamp(stat.st_mtime),
                "imported_path":     import_val,
                "common_base":       common_base_name,
            }
            if multiple_bases:
                m["imported_path_short"] = path_short
            return m

        def _is_dataset_folder(sub: Path) -> bool:
            ext_raw = sub.suffix.lower().lstrip(".")
            by_ext = ext_raw in folder_exts and (extensions is None or ("." + ext_raw) in extensions)
            return sub.is_dir() and (by_ext or (is_folder_dataset is not None and is_folder_dataset(sub)))

        def _holds_datasets(folder: Path) -> bool:
            """A folder some of whose sub-folders are datasets is a collection (a root of series), however recursive the loader's own check is."""
            try:
                return any(_is_dataset_folder(sub) for sub in folder.iterdir())
            except OSError:
                return False

        def _folder_dataset_meta(sub: Path, depth: int) -> Dict[str, Any]:
            meta = {**_make_meta(sub, sub.stat(), depth),
                    "size_bytes": _folder_dataset_size(sub),
                    FOLDER_DATASET_KEY: True}
            if sub.suffix.lower().lstrip(".") not in folder_exts and folder_file_extension is not None:
                meta["file_extension"] = folder_file_extension
            return meta

        if base_path.is_file():                                       # a single image named directly
            yield base_path, _make_meta(base_path, base_path.stat(), 0)
            continue
        if _is_dataset_folder(base_path) and not _holds_datasets(base_path):
            yield base_path, _folder_dataset_meta(base_path, 0)             # a store named directly: one image, not a folder of them
            continue

        for dirpath, dirnames, filenames in os.walk(base_path, topdown=True):
            dir_path = Path(dirpath)
            depth    = len(dir_path.parts) - len(base_path.parts)

            if folder_exts or is_folder_dataset is not None:
                keep_dirs: List[str] = []
                for dname in sorted(dirnames):
                    if dname.startswith("."):
                        continue
                    sub = dir_path / dname
                    if _is_dataset_folder(sub):
                        try:
                            meta = _folder_dataset_meta(sub, depth + 1)
                        except OSError:
                            continue
                        yield sub, meta
                    else:
                        keep_dirs.append(dname)
                dirnames[:] = keep_dirs
            else:
                dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))

            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                path = dir_path / fname
                ext  = path.suffix.lower()
                if extensions is not None:
                    compound = "".join(path.suffixes[-2:]).lower() if len(path.suffixes) >= 2 else ext
                    if ext not in extensions and compound not in extensions:
                        continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                yield path, _make_meta(path, stat, depth + 1)
