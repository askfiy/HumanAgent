"""Dynamic Self-Scheduled Life & Memory Maintenance Loop.

Zero rigid 3-minute polling spam: checks the clock every 30s (0 LLM calls while sleeping),
wakes IdleAgent ONLY when `now >= next_wake_ts`, and runs Daily Wiki Compile once per night
plus periodic Wiki Lint every 4 days.
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta

from .engine import HumanAgentEngine
from .memory import now_dt, today_str

logger = logging.getLogger("human_agent.scheduler")


class LifeScheduler:
    def __init__(self, engine: HumanAgentEngine, *, lint_interval_days: int = 4) -> None:
        self.engine = engine
        self.lint_interval_days = lint_interval_days
        self._stop = asyncio.Event()
        self._compile_retry_after: dict[str, float] = {}

    def stop(self) -> None:
        self._stop.set()

    async def run_forever(self) -> None:
        logger.info("LifeScheduler started (next wake at %s).", time.strftime("%H:%M", time.localtime(self.engine.mem.get_next_wake_ts())))
        while not self._stop.is_set():
            try:
                await self._tick()
            except Exception as e:
                logger.warning("LifeScheduler tick error: %r", e)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=30.0)
            except asyncio.TimeoutError:
                pass

    async def _tick(self) -> None:
        dt = now_dt()
        now_ts = time.time()

        # 0. Background world pulse for any Context plugin implementing tick_background(env)
        bg_env = {
            "scope": "background",
            "engine": self.engine,
            "memory": self.engine.mem,
            "llm": self.engine.llm,
        }
        for ctx in self.engine.contexts:
            if hasattr(ctx, "tick_background"):
                try:
                    await ctx.tick_background(bg_env)
                except Exception as e:
                    logger.debug("Context %s tick_background error: %r", getattr(ctx, "name", "?"), e)

        # 1. Daily Wiki & Timeline Compile once per night (after 23:35 for today, or yesterday if missed; 15m backoff on error)
        yest_str = (dt - timedelta(days=1)).strftime("%Y-%m-%d")
        if not self.engine.mem.is_date_compiled(yest_str) and now_ts >= self._compile_retry_after.get(yest_str, 0.0):
            ok = await self.engine.compiler.daily_compile(yest_str)
            if not ok:
                self._compile_retry_after[yest_str] = now_ts + 900.0
        td_str = today_str()
        if dt.hour == 23 and dt.minute >= 35 and not self.engine.mem.is_date_compiled(td_str) and now_ts >= self._compile_retry_after.get(td_str, 0.0):
            ok = await self.engine.compiler.daily_compile(td_str)
            if not ok:
                self._compile_retry_after[td_str] = now_ts + 900.0

        # 2. Periodic Wiki Lint (every N days at night)
        if dt.hour == 23 and dt.minute >= 45:
            last_lint = self.engine.mem.get_last_lint_date()
            need_lint = True
            if last_lint:
                try:
                    delta_d = (dt.date() - datetime.strptime(last_lint, "%Y-%m-%d").date()).days
                    need_lint = delta_d >= self.lint_interval_days
                except ValueError:
                    need_lint = True
            if need_lint:
                await self.engine.compiler.lint_wiki()

        # 3. Dynamic self-scheduled idle wake (0 LLM calls until next_wake_ts!)
        next_wake = self.engine.mem.get_next_wake_ts()
        if next_wake <= 0:
            await self.engine.mem.postpone_wake_after_chat(min_minutes=25)
            return
        if now_ts < next_wake:
            return

        # Quiet deep night guard: sleep until ~08:05 without burning tokens
        if 1 <= dt.hour < 7:
            next_morning = dt.replace(hour=8, minute=5, second=0, microsecond=0).timestamp()
            self.engine.mem._meta["next_wake_ts"] = next_morning
            await self.engine.mem.save_meta()
            return

        # Don't collide with any ongoing live conversation
        for cid in list((self.engine.mem._meta.get("chats") or {}).keys()):
            if self.engine.is_chat_busy(cid, quiet_sec=180.0):
                await self.engine.mem.postpone_wake_after_chat(min_minutes=15)
                return

        await self.engine.run_idle_wake()
