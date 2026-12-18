"""Lightweight Real-World Signals Context (0 LLM cost; refreshes every 3 hours).

Fetches organic, non-political Chinese lifestyle/tech/culture trending topics (Bilibili + Toutiao)
so the agent and WorldEventsContext can occasionally resonate with real-world events today.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from core.prompts import PromptStore

logger = logging.getLogger("wechat_agent.context.signals")
_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36"


class RealWorldSignalsContext:
    """ContextProtocol plugin injecting 4~5 lighthearted real-world trending topics (auto in idle; self-loaded in chat)."""

    name = "real_world_signals"
    scopes = ("idle",)

    def __init__(self, prompts: PromptStore, *, refresh_sec: float = 10800.0, max_items: int = 5) -> None:
        self.prompts = prompts
        self.refresh_sec = refresh_sec
        self.max_items = max_items
        self._last_ts: float = 0.0
        self._items: list[str] = []

    def _is_clean(self, title: str, skip_kws: list[str]) -> bool:
        t = (title or "").strip()
        if len(t) < 4 or len(t) > 36:
            return False
        low = t.lower()
        return not any(k in low for k in skip_kws if k)

    async def refresh(self) -> list[str]:
        skip_kws = [str(k).lower() for k in (self.prompts.get("real_world_signals.skip_keywords", []) or [])]
        picked: list[str] = []
        seen: set[str] = set()

        def _add(txt: str) -> None:
            t = (txt or "").strip()
            if not t or t in seen or not self._is_clean(t, skip_kws):
                return
            seen.add(t)
            picked.append(t)

        headers = {"User-Agent": _UA}
        try:
            async with httpx.AsyncClient(timeout=5.5, headers=headers, follow_redirects=True) as c:
                # 1. Bilibili trending (tech, culture, games, entertainment — great match for young urban devs)
                try:
                    r1 = await c.get("https://api.bilibili.com/x/web-interface/search/square?limit=15")
                    if r1.status_code == 200:
                        for item in (r1.json().get("data", {}).get("trending", {}).get("list") or []):
                            if isinstance(item, dict):
                                _add(str(item.get("show_name") or item.get("keyword") or ""))
                                if len(picked) >= 3:
                                    break
                except Exception:
                    pass

                # 2. Toutiao hot board (filtered lifestyle/seasonal/consumer topics)
                try:
                    r2 = await c.get("https://www.toutiao.com/hot-event/hot-board/?origin=toutiao_pc")
                    if r2.status_code == 200:
                        for item in (r2.json().get("data") or [])[:25]:
                            if isinstance(item, dict):
                                _add(str(item.get("Title") or ""))
                                if len(picked) >= self.max_items:
                                    break
                except Exception:
                    pass
        except Exception as e:
            logger.debug("RealWorldSignals refresh skipped: %r", e)

        self._last_ts = time.time()
        if picked:
            self._items = picked[: self.max_items]
            logger.info("RealWorldSignals refreshed (%d topics): %s", len(self._items), " | ".join(self._items))
        return self._items

    async def get_items(self) -> list[str]:
        if (time.time() - self._last_ts) > self.refresh_sec or not self._items:
            await self.refresh()
        return list(self._items)

    async def get_text(self, env: dict[str, Any]) -> str:
        items = await self.get_items()
        if not items:
            return ""
        prefix = self.prompts.render("real_world_signals.header")
        return f"{prefix}{'；'.join(items)}"
