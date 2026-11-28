"""Disk cache for external API responses.

Lives in ${CLAUDE_PLUGIN_DATA} when running as a plugin (persists across plugin
updates); falls back to ~/.cache/gp-trip-planner for local development.
"""

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import diskcache

logger = logging.getLogger(__name__)

# Never part of a cache key, and never stored.
_SECRET_PARAMS = {"api_key"}

_cache: diskcache.Cache | None = None


def cache_dir() -> Path:
    base = os.environ.get("CLAUDE_PLUGIN_DATA")
    root = Path(base) if base else Path.home() / ".cache" / "gp-trip-planner"
    return root / "cache"


def _get_cache() -> diskcache.Cache:
    global _cache
    if _cache is None:
        _cache = diskcache.Cache(str(cache_dir()))
    return _cache


def make_key(namespace: str, params: dict[str, Any]) -> str:
    """Deterministic key from params, excluding secrets."""
    filtered = {k: v for k, v in params.items() if k not in _SECRET_PARAMS}
    raw = json.dumps({"ns": namespace, "params": filtered}, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def get(namespace: str, params: dict[str, Any]) -> Any | None:
    key = make_key(namespace, params)
    value = _get_cache().get(key)
    logger.info("cache %s ns=%s key=%s", "HIT" if value is not None else "MISS", namespace, key[:12])
    return value


def put(namespace: str, params: dict[str, Any], value: Any, ttl_seconds: int) -> None:
    key = make_key(namespace, params)
    _get_cache().set(key, value, expire=ttl_seconds)
    logger.info("cache SET ns=%s key=%s ttl=%ds", namespace, key[:12], ttl_seconds)


def reset_for_tests(directory: Path) -> None:
    """Point the cache at a throwaway directory."""
    global _cache
    if _cache is not None:
        _cache.close()
    _cache = diskcache.Cache(str(directory))
