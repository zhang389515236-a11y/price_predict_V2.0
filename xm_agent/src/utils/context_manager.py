# Context manager utilities
from contextlib import contextmanager
from typing import Generator, Any


@contextmanager
def managed_context() -> Generator[Any, None, None]:
    """Basic context manager."""
    try:
        yield
    finally:
        pass
