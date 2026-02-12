"""Backend configuration utilities.

Provides helpers for selecting and configuring storage backends. Ragas supports
several built-in backends:

- local/csv  : CSV files in a local directory (simple, human-readable)
- local/jsonl: JSONL files in a local directory (preserves data types)
- inmemory   : In-memory storage (ephemeral, useful for testing)

Custom backends can be registered via the BackendRegistry.
"""

import logging
import typing as t

from ragas.backends import get_registry

logger = logging.getLogger(__name__)

# Default backend configuration
DEFAULT_BACKEND = "local/csv"
DEFAULT_ROOT_DIR = "."


def list_available_backends() -> t.List[str]:
    """List all registered backend names.

    Returns:
        A list of backend identifier strings that can be passed to
        Dataset() or @experiment().
    """
    registry = get_registry()
    names = list(registry.keys())
    logger.info("Available backends: %s", names)
    return names


def get_backend_kwargs(
    backend: str = DEFAULT_BACKEND,
    root_dir: str = DEFAULT_ROOT_DIR,
) -> t.Dict[str, t.Any]:
    """Build keyword arguments for backend initialization.

    Args:
        backend: Backend identifier string.
        root_dir: Root directory for file-based backends.

    Returns:
        Dictionary of keyword arguments to pass when creating a Dataset
        or Experiment with a string backend.
    """
    kwargs: t.Dict[str, t.Any] = {}

    if backend in ("local/csv", "local/jsonl"):
        kwargs["root_dir"] = root_dir

    return kwargs
