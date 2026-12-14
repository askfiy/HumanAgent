"""Lightweight, hot-reloading Prompt & Copy Store backed by YAML files.

Keeps Python modules completely free of hardcoded Chinese prompt walls while allowing
each agent instance to override any kernel prompt cleanly via its own `prompts.yaml`.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger("human_agent.prompts")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class _SafeDict(dict[str, Any]):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


class PromptStore:
    """Loads dotted-key templates from a base YAML and optional instance override YAML."""

    def __init__(self, base_path: Path, override_path: Path | None = None) -> None:
        self.base_path = Path(base_path)
        self.override_path = Path(override_path) if override_path else None
        self._mtimes: tuple[float, float] = (-1.0, -1.0)
        self._data: dict[str, Any] = {}
        self._reload_if_needed()

    def _file_mtime(self, p: Path | None) -> float:
        if not p or not p.exists():
            return 0.0
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    def _reload_if_needed(self) -> None:
        cur = (self._file_mtime(self.base_path), self._file_mtime(self.override_path))
        if cur == self._mtimes and self._data:
            return
        merged: dict[str, Any] = {}
        for p in (self.base_path, self.override_path):
            if p and p.exists():
                try:
                    loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                    if isinstance(loaded, dict):
                        merged = _deep_merge(merged, loaded)
                except Exception as e:
                    logger.warning("Failed to load prompt YAML %s: %r", p, e)
        self._data = merged
        self._mtimes = cur

    def get(self, key: str, default: Any = "") -> Any:
        self._reload_if_needed()
        cur: Any = self._data
        for part in key.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return default
        return cur

    def render(self, key: str, **kwargs: Any) -> str:
        raw = self.get(key, "")
        if not isinstance(raw, str):
            return str(raw)
        if not kwargs:
            return raw.strip()
        return raw.format_map(_SafeDict(**kwargs)).strip()


CORE_PROMPTS_PATH = Path(__file__).resolve().parent / "prompts.yaml"
