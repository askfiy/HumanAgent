"""Pluggable World Events Context — Dual-Track LLM Real-World Director.

All prompts and scene keyword lists live cleanly in `prompts.yaml` (hot-reloaded).
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any

from core.engine import clean_speech
from core.memory import now_dt, today_str
from core.prompts import PromptStore

logger = logging.getLogger("wechat_agent.context.world_events")


class WorldEventsContext:
    """ContextProtocol plugin injecting both daily life events and active-scene live beats."""

    name = "world_events"

    def __init__(
        self,
        *,
        store_path: Path,
        prompts: PromptStore,
        clock_ctx: Any = None,
        weather_ctx: Any = None,
        max_per_day: int = 4,
        max_scene_per_day: int = 8,
        min_gap_hours: float = 2.0,
        max_gap_hours: float = 3.5,
        scene_min_gap_min: float = 6.0,
        scene_max_gap_min: float = 12.0,
    ) -> None:
        self.store_path = Path(store_path)
        self.prompts = prompts
        self.clock_ctx = clock_ctx
        self.weather_ctx = weather_ctx
        self.max_per_day = max_per_day
        self.max_scene_per_day = max_scene_per_day
        self.min_gap_hours = min_gap_hours
        self.max_gap_hours = max_gap_hours
        self.scene_min_gap_min = scene_min_gap_min
        self.scene_max_gap_min = scene_max_gap_min
        self._lock = asyncio.Lock()
        self._rolling_scene = False
        self._state: dict[str, Any] = self._load_state()

    def _load_state(self) -> dict[str, Any]:
        if self.store_path.exists():
            try:
                data = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("events"), list):
                    data.setdefault("next_scene_eligible_ts", 0.0)
                    return data
            except Exception as e:
                logger.warning("Failed to load world_events.json: %r", e)
        return {"events": [], "next_eligible_ts": 0.0, "next_scene_eligible_ts": 0.0}

    def _save_state(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self._state["events"] = list(self._state.get("events") or [])[-32:]
        tmp = self.store_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.store_path)

    def _today_events(self, *, track: str | None = None) -> list[dict[str, Any]]:
        td = today_str()
        out = [e for e in (self._state.get("events") or []) if str(e.get("date") or "") == td]
        if track == "scene":
            return [e for e in out if e.get("track") == "scene" or e.get("category") == "scene"]
        if track == "daily":
            return [e for e in out if e.get("track") != "scene" and e.get("category") != "scene"]
        return out

    def _recent_chat_snippet(self, mem: Any, chat_id: str = "") -> tuple[str, float]:
        if not mem or not hasattr(mem, "get_short_messages"):
            return "", 999999.0
        target_cid = chat_id
        if not target_cid and hasattr(mem, "_meta"):
            chats = mem._meta.get("chats") or {}
            best_cid, best_ts = "", 0.0
            for cid, info in chats.items():
                if not isinstance(info, dict):
                    continue
                lt = max(float(info.get("last_user_ts") or 0.0), float(info.get("last_bot_ts") or 0.0))
                if lt > best_ts:
                    best_ts = lt
                    best_cid = cid
            target_cid = best_cid
        if not target_cid:
            return "", 999999.0
        msgs = mem.get_short_messages(target_cid, limit=8)
        if not msgs:
            return "", 999999.0
        newest_ts = float(msgs[-1].get("ts") or 0.0)
        age = max(0.0, time.time() - newest_ts) if newest_ts > 0 else 999999.0
        lines = [
            f"[{m.get('time', '')}] {m.get('sender_name', '')}: {str(m.get('text', ''))[:90]}"
            for m in msgs
        ]
        return "\n".join(lines), age

    def _is_active_scene(self, now_md: str, recent_chat: str, chat_age_sec: float) -> bool:
        if any(k in (now_md or "") for k in ("睡觉", "入睡", "已睡", "睡着")):
            return False
        if chat_age_sec > 2700.0:
            return False
        kws = [str(k).lower() for k in (self.prompts.get("world_events.active_scene_keywords", []) or [])]
        blob = f"{now_md}\n{recent_chat}".lower()
        return any(k in blob for k in kws)

    def _should_roll_daily(self, now_md: str) -> bool:
        dt = now_dt()
        hm = dt.hour * 60 + dt.minute
        if hm >= 23 * 60 + 30 or hm < 8 * 60 + 15:
            return False
        if any(k in (now_md or "") for k in ("睡觉", "入睡", "已睡", "睡着")):
            return False
        today_daily = self._today_events(track="daily")
        if len(today_daily) >= self.max_per_day:
            return False
        now_ts = time.time()
        if now_ts < float(self._state.get("next_eligible_ts") or 0.0):
            return False
        prob = 0.85 if (len(today_daily) == 0 and dt.hour >= 11) else 0.50
        if random.random() > prob:
            self._state["next_eligible_ts"] = now_ts + random.uniform(35, 65) * 60
            self._save_state()
            return False
        return True

    def _should_roll_scene(self, now_md: str, recent_chat: str, chat_age_sec: float, *, from_idle: bool) -> bool:
        dt = now_dt()
        hm = dt.hour * 60 + dt.minute
        if hm >= 23 * 60 + 45 or hm < 7 * 60 + 30:
            return False
        if not self._is_active_scene(now_md, recent_chat, chat_age_sec):
            return False
        today_scene = self._today_events(track="scene")
        if len(today_scene) >= self.max_scene_per_day:
            return False
        now_ts = time.time()
        if now_ts < float(self._state.get("next_scene_eligible_ts") or 0.0):
            return False
        prob = 0.88 if from_idle else 0.58
        if random.random() > prob:
            self._state["next_scene_eligible_ts"] = now_ts + random.uniform(2.5, 4.5) * 60
            self._save_state()
            return False
        return True

    async def roll_event_now(
        self,
        env: dict[str, Any],
        *,
        force: bool = False,
        mode: str = "auto",
    ) -> dict[str, Any] | None:
        async with self._lock:
            mem = env.get("memory")
            llm = env.get("llm")
            engine = env.get("engine")
            if not llm or not mem:
                return None

            now_md = mem.read_now() if hasattr(mem, "read_now") else ""
            today_sum = mem.read_today_summary() if hasattr(mem, "read_today_summary") else ""
            recent_chat, chat_age = self._recent_chat_snippet(mem, str(env.get("chat_id") or ""))
            from_idle = env.get("scope") == "idle"

            chosen_mode = mode
            if chosen_mode == "auto":
                if self._should_roll_scene(now_md, recent_chat, chat_age, from_idle=from_idle):
                    chosen_mode = "scene"
                elif self._should_roll_daily(now_md):
                    chosen_mode = "daily"
                else:
                    return None
            elif not force:
                if chosen_mode == "scene" and not self._should_roll_scene(now_md, recent_chat, chat_age, from_idle=from_idle):
                    return None
                if chosen_mode == "daily" and not self._should_roll_daily(now_md):
                    return None

            clock_line = await self.clock_ctx.get_text(env) if self.clock_ctx else f"现在时间：{now_dt().strftime('%Y-%m-%d %H:%M')}"
            weather_line = await self.weather_ctx.get_text(env) if self.weather_ctx else ""
            bg_snip = (engine.read_background() if engine and hasattr(engine, "read_background") else "")[:320]

            recent_evts = list(self._state.get("events") or [])[-10:]
            recent_lines = (
                "\n".join(f"- [{e.get('date')} {e.get('time')}] ({e.get('category', 'life')}) {e.get('summary')}" for e in recent_evts)
                if recent_evts
                else "（暂无）"
            )

            tmpl_key = "world_events.scene_prompt" if chosen_mode == "scene" else "world_events.daily_prompt"
            prompt = self.prompts.render(
                tmpl_key,
                bg_snip=bg_snip,
                clock_line=clock_line,
                weather_line=weather_line,
                now_md=now_md,
                today_sum=today_sum or "（暂无）",
                recent_chat=recent_chat or "（暂无）",
                recent_lines=recent_lines,
            )

            try:
                extra = llm.extra_body("low") if hasattr(llm, "extra_body") else None
                kwargs: dict[str, Any] = {
                    "model": llm.model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.85,
                    "top_p": 0.88,
                    "max_tokens": 1200,
                }
                if extra:
                    kwargs["extra_body"] = extra
                resp = await asyncio.wait_for(llm.client.chat.completions.create(**kwargs), timeout=28.0)
                raw = str((resp.choices[0].message.content or "") if resp.choices else "").strip()
                if not raw:
                    logger.warning("WorldEventsContext LLM roll (%s) returned empty content", chosen_mode)
                    return None
            except Exception as e:
                logger.warning("WorldEventsContext LLM roll (%s) failed: %r", chosen_mode, e)
                return None

            raw_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I).strip()
            category = "scene" if chosen_mode == "scene" else "life"
            summary = ""
            try:
                obj = json.loads(raw_clean)
                if isinstance(obj, dict):
                    category = str(obj.get("category") or category).strip()[:16]
                    summary = clean_speech(str(obj.get("summary") or ""))
            except Exception:
                m = re.search(r'"summary"\s*:\s*"([^"]+)"', raw_clean)
                summary = clean_speech(m.group(1) if m else raw_clean)

            if not summary or len(summary) < 8:
                return None

            dt = now_dt()
            now_ts = time.time()
            evt = {
                "date": dt.strftime("%Y-%m-%d"),
                "time": dt.strftime("%H:%M"),
                "ts": now_ts,
                "track": chosen_mode,
                "category": category,
                "summary": summary[:110],
            }
            self._state.setdefault("events", []).append(evt)
            if chosen_mode == "scene":
                gap_sec = random.uniform(self.scene_min_gap_min, self.scene_max_gap_min) * 60.0
                self._state["next_scene_eligible_ts"] = now_ts + gap_sec
                logger.info("[WorldEvent][scene] %s (next scene eligible in %.1fm)", summary, gap_sec / 60.0)
            else:
                gap_sec = random.uniform(self.min_gap_hours, self.max_gap_hours) * 3600.0
                self._state["next_eligible_ts"] = now_ts + gap_sec
                logger.info("[WorldEvent][daily/%s] %s (next daily eligible in %.1fh)", category, summary, gap_sec / 3600.0)
            self._save_state()

            if hasattr(mem, "append_raw_note"):
                await mem.append_raw_note("world_event", f"({category}) {summary}", extra={"category": category, "track": chosen_mode})

            return evt

    async def _bg_roll_scene(self, env: dict[str, Any]) -> None:
        if self._rolling_scene:
            return
        self._rolling_scene = True
        try:
            await self.roll_event_now(env, force=False, mode="scene")
        except Exception as e:
            logger.debug("Background scene roll skipped: %r", e)
        finally:
            self._rolling_scene = False

    async def get_text(self, env: dict[str, Any]) -> str:
        scope = env.get("scope")
        if scope == "idle":
            await self.roll_event_now(env, force=False, mode="auto")
        elif scope == "chat" and not self._rolling_scene:
            if time.time() >= float(self._state.get("next_scene_eligible_ts") or 0.0):
                asyncio.create_task(self._bg_roll_scene(dict(env)))

        today_evts = self._today_events()
        if not today_evts:
            return ""

        now_ts = time.time()
        lines = [self.prompts.render("world_events.header")]
        for e in today_evts[-5:]:
            age = now_ts - float(e.get("ts") or 0.0)
            tag = "【刚发生】" if age <= 18 * 60 else ""
            lines.append(f"- [{e.get('time', '')}]{tag}{e.get('summary', '')}")
        return "\n".join(lines)
