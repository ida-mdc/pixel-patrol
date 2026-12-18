from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, Iterator, Set, Any, Dict, List, Optional, Tuple

from pathlib import Path

from pixel_patrol_base.core.record import Record
from pixel_patrol_base.core.specs import RecordSpec, ProcessorOutput


class SkipFile(Exception):
    """Raised by read_header when a file is valid but not a supported image (e.g. DICOM SR).
    Silently skipped by the pipeline - no warning emitted."""


class ChunkKind(StrEnum):
    """Declares which level of chunking a processor operates on.

    LEAF        - operates on leaf chunks (user-configured granularity: XY tiles,
                  TZ slices, etc.). Most metric processors are this kind.
    MEMORY      - operates on memory-safe chunks, ignoring user leaf config.
                  Thumbnail is this kind - it computes on the full spatial extent.
    AFTER_LEAF  - runs on a memory chunk once its leaf blocks are done, sees their rows, and
                  returns what it needs to add rows of its own (see get_rows).
    FULL_RECORD - receives the full record with no chunking applied.
                  Not yet handled by the pipeline; reserved for future use.
    """
    LEAF        = "leaf"
    MEMORY      = "memory"
    AFTER_LEAF  = "after_leaf"
    FULL_RECORD = "full_record"


@dataclass(frozen=True)
class FileInfo:
    """Header-level metadata returned by loader.read_header() - no pixel data loaded.

    Used by _plan_tasks to decide task routing (batch vs. chunk vs. sub-image)
    without loading any pixel data.
    """
    shape:         Tuple[int, ...]
    dtype:         Any                # numpy dtype or compatible
    dim_order:     str                # e.g. 'ZYX', specifying 'X' and 'Y' is important for many processors
    n_images:      int = 1            # >1 for container formats (LMDB, multi-series OME-TIFF, …)
    deferred_dims: Optional[str] = None  # dims to defer in memory-chunk splitting (after primary dims, before spatial fallback); optional


class PixelPatrolLoader(Protocol):
    NAME: str
    SUPPORTED_EXTENSIONS: Set[str]
    OUTPUT_SCHEMA: Dict[str, Any]
    OUTPUT_SCHEMA_PATTERNS: List[tuple[str, Any]]
    FOLDER_EXTENSIONS: Set[str]
    CONTAINER_EXTENSIONS: Set[str]  # always call read_header (n_images > 1, or on-disk size understates uncompressed size)

    def is_folder_supported(self, path: Path) -> bool:
        """True when this directory is one dataset (and must not be descended into)."""
        ...

    def read_header(self, file_path: Path) -> FileInfo:
        """Read file header only; return shape/dtype/dim_order without loading pixels.

        For container formats (n_images > 1), shape/dtype/dim_order describe the
        largest of a small sample of sub-images. n_images is the total count.
        Must be picklable - no open file handles in instance state after return.
        """
        ...

    def load(self, file_path: Path) -> Record:
        """Load pixel data for a single-image file; return a Record.

        For container formats use load_range() instead.
        Must be picklable - no open file handles in instance state after return.
        """
        ...

    def load_range(self, file_path: Path, start: int, stop: int) -> Iterator[Tuple[str, Record]]:
        """Yield (child_id, record) for sub-images [start, stop) one at a time.

        Required only for container formats (FileInfo.n_images > 1).
        child_id is a stable string identifier for the sub-image within the container.
        Streams sub-images so each can be freed before the next is loaded.
        Must be picklable - no open file handles in instance state after return.
        """
        ...


class PixelPatrolProcessor(Protocol):
    """Protocol for processor plugins.

    Optional class attributes (not required by the protocol):
      - DESCRIPTION: str
      - OUTPUT_SCHEMA_DESCRIPTIONS: Dict[str, str]
      - REQUIRED_PROCESSORS: Tuple[str, ...]  (LEAF only; upstream processor NAMEs)
    """
    NAME: str
    CHUNK_KIND: ChunkKind
    INPUT: RecordSpec
    OUTPUT: ProcessorOutput            # "features" or "record"
    OUTPUT_SCHEMA: Dict[str, Any]
    def run_chunk(self, record: Record) -> Dict[str, Any]: ...
    def get_aggregation(self, name: str) -> Optional[Any]: ...


