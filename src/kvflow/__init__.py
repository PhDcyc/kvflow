"""Paged KV-cache allocation primitives."""

from .cache import CacheStats, OutOfBlocks, PagedKVCache

__all__ = ["CacheStats", "OutOfBlocks", "PagedKVCache"]
__version__ = "0.1.0"
