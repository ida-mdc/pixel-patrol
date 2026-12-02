"""User-facing exception types for PixelPatrol.

The CLI catches PixelPatrolUserError and prints a clean error message without a
traceback. All other exceptions propagate normally so unexpected bugs retain
their full stack traces.
"""


class PixelPatrolUserError(Exception):
    """Base class for expected user-facing errors (bad CLI args, invalid files, etc.)."""


class LoaderNotFoundError(PixelPatrolUserError, RuntimeError):
    """Raised when a requested loader plugin ID is not installed."""


class UserValueError(PixelPatrolUserError, ValueError):
    """User-facing invalid value or input error."""


class UserFileNotFoundError(PixelPatrolUserError, FileNotFoundError):
    """User-facing missing file or asset error."""


class UserPermissionError(PixelPatrolUserError, PermissionError):
    """User-facing permission error."""
