"""Pluggable World Events Context — Dual-Track Director with Multi-Day Story Arcs & Real-World Signals.

Features:
1. Structured `in_scene` gating: reads authoritative `mem.is_in_active_scene()` (set by `update_now`)
   so reminiscing/planning ("昨晚脱口秀", "下周末吃火锅") NEVER false-triggers `scene` mode.
2. Multi-Day Story Arcs (`active_arcs` in `world_events.json`): 2~4 day organic mini-storylines
   (e.g., buying a cat tree -> missing screw -> assembly -> cat sleeps in the cardboard box).
3. Real-World Resonance: lightly feeds today's `RealWorldSignalsContext` into daily event generation.
All prompts live cleanly in `prompts.yaml` (hot-reloaded).
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from core.engine import clean_speech
from core.memory import now_dt, today_str
from core.prompts import PromptStore

logger = logging.getLogger("wechat_agent.context.world_events")


class WorldEventsContext:
    """ContextProtocol plugin injecting daily events, multi-day Story Arcs, and live scene beats."""

    name = "world_events"

    def __init__(
        self,
        *,
        store_path: Path,
        prompts: PromptStore,
        clock_ctx: Any = None,
        weather_ctx: Any = None,
        signals_ctx: Any = None,
        max_per_day: int = 4,
        max_scene_per_day: int = 8,
        max_active_arcs: int = 2,
        min_gap_hours: float = 2.0,
        max_gap_hours: float = 3.5,
        scene_min_gap_min: float = 6.0,
        scene_max_gap_min: float = 12.0,
    ) -> None:
        self.store_path = Path(store_path)
        self.prompts = prompts
        self.clock_ctx = clock_ctx
        self.weather_ctx = weather_ctx
        self.signals_ctx = signals_ctx
        self.max_per_day = max_per_day
        self.max_scene_per_day = max_scene_per_day
        self.max_active_arcs = max_active_arcs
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
                    data.setdefault("active_arcs", [])
                    data.setdefault("completed_arcs", [])
                    return data
            except Exception as e:
                logger.warning("Failed to load world_events.json: %r", e)
        return {
            "events": [],
            "active_arcs": [],
            "completed_arcs": [],
            "next_eligible_ts": 0.0,
            "next_scene_eligible_ts": 0.0,
        }

    def _save_state(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self._state["events"] = list(self._state.get("events") or [])[-36:]
        self._state["completed_arcs"] = list(self._state.get("completed_arcs") or [])[-12:]
        tmp = self.store_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.store_path)

    def _prune_stale_arcs(self) -> None:
        """Auto-archives any active arc idle for >6 days so storylines never linger forever."""
        cur_d = now_dt().date()
        kept: list[dict[str, Any]] = []
        changed = False
        for arc in list(self._state.get("active_arcs") or []):
            ld = str(arc.get("last_date") or arc.get("started_date") or "")
            stale = False
            try:
                if ld and (cur_d - datetime.strptime(ld, "%Y-%m-%d").date()).days > 6:
                    stale = True
            except ValueError:
                pass
            if stale or arc.get("status") == "resolved":
                arc["status"] = "resolved"
                self._state.setdefault("completed_arcs", []).append(arc)
                changed = True
            else:
                kept.append(arc)
        if changed:
            self._state["active_arcs"] = kept
            self._save_state()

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

    def _is_active_scene(self, mem: Any, now_md: str, chat_age_sec: float) -> tuple[bool, str]:
        """Authoritative scene detection via structured `in_scene` state from `update_now` (zero chat false positives)."""
        if any(k in (now_md or "") for k in ("睡觉", "入睡", "已睡", "睡着", "关了灯")):
            return False, ""
        if chat_age_sec > 2700.0:
            return False, ""
        if mem and hasattr(mem, "is_in_active_scene"):
            in_sc, sc_name = mem.is_in_active_scene()
            return in_sc, sc_name
        return False, ""

    def _pick_advanceable_arc(self) -> dict[str, Any] | None:
        self._prune_stale_arcs()
        now_ts = time.time()
        td = today_str()
        candidates = []
        for arc in (self._state.get("active_arcs") or []):
            if arc.get("status") != "active":
                continue
            last_ts = float(arc.get("last_ts") or 0.0)
            # Advance across days OR after >=4.5 hours within the same day
            if str(arc.get("last_date") or "") != td or (now_ts - last_ts) >= 4.5 * 3600.0:
                candidates.append(arc)
        return random.choice(candidates) if candidates else None

    def _should_roll_daily(self, now_md: str) -> bool:
        dt = now_dt()
        hm = dt.hour * 60 + dt.minute
        if hm >= 23 * 60 + 30 or hm < 8 * 60 + 15:
            return False
        if any(k in (now_md or "") for k in ("睡觉", "入睡", "已睡", "睡着", "关了灯")):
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

    def _should_roll_scene(self, mem: Any, now_md: str, chat_age_sec: float, *, from_idle: bool) -> bool:
        dt = now_dt()
        hm = dt.hour * 60 + dt.minute
        if hm >= 23 * 60 + 45 or hm < 7 * 60 + 30:
            return False
        in_sc, _ = self._is_active_scene(mem, now_md, chat_age_sec)
        if not in_sc:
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

            self._prune_stale_arcs()
            now_md = mem.read_now() if hasattr(mem, "read_now") else ""
            today_sum = mem.read_today_summary() if hasattr(mem, "read_today_summary") else ""
            recent_chat, chat_age = self._recent_chat_snippet(mem, str(env.get("chat_id") or ""))
            from_idle = env.get("scope") == "idle"
            target_arc: dict[str, Any] | None = None

            chosen_mode = mode
            if chosen_mode == "auto":
                if self._should_roll_scene(mem, now_md, chat_age, from_idle=from_idle):
                    chosen_mode = "scene"
                elif self._should_roll_daily(now_md):
                    cand_arc = self._pick_advanceable_arc()
                    if cand_arc and random.random() < 0.55:
                        chosen_mode = "arc_advance"
                        target_arc = cand_arc
                    else:
                        chosen_mode = "daily"
                else:
                    return None
            elif chosen_mode == "arc_advance":
                target_arc = self._pick_advanceable_arc()
                if not target_arc:
                    if not force:
                        return None
                    chosen_mode = "daily"
            elif not force:
                if chosen_mode == "scene" and not self._should_roll_scene(mem, now_md, chat_age, from_idle=from_idle):
                    return None
                if chosen_mode == "daily" and not self._should_roll_daily(now_md):
                    return None

            clock_line = await self.clock_ctx.get_text(env) if self.clock_ctx else f"现在时间：{now_dt().strftime('%Y-%m-%d %H:%M')}"
            weather_line = await self.weather_ctx.get_text(env) if self.weather_ctx else ""
            signals_items = await self.signals_ctx.get_items() if self.signals_ctx and hasattr(self.signals_ctx, "get_items") else []
            signals_line = "；".join(signals_items) if signals_items else "（暂无）"
            bg_snip = (engine.read_background() if engine and hasattr(engine, "read_background") else "")[:320]

            recent_evts = list(self._state.get("events") or [])[-10:]
            recent_lines = (
                "\n".join(f"- [{e.get('date')} {e.get('time')}] ({e.get('category', 'life')}) {e.get('summary')}" for e in recent_evts)
                if recent_evts
                else "（暂无）"
            )
            active_arcs = list(self._state.get("active_arcs") or [])
            arcs_summary = (
                "\n".join(f"- {a.get('title')}（已进行 {len(a.get('steps') or [])} 步）：{(a.get('steps') or [''])[-1]}" for a in active_arcs)
                if active_arcs
                else "（暂无）"
            )

            if chosen_mode == "scene":
                _, sc_name = self._is_active_scene(mem, now_md, chat_age)
                prompt = self.prompts.render(
                    "world_events.scene_prompt",
                    bg_snip=bg_snip,
                    clock_line=clock_line,
                    weather_line=weather_line,
                    now_md=now_md,
                    scene_name=sc_name or "当前外出活动",
                    today_sum=today_sum or "（暂无）",
                    recent_chat=recent_chat or "（暂无）",
                    recent_lines=recent_lines,
                )
            elif chosen_mode == "arc_advance" and target_arc is not None:
                steps_txt = "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(target_arc.get("steps") or []))
                prompt = self.prompts.render(
                    "world_events.arc_advance_prompt",
                    bg_snip=bg_snip,
                    clock_line=clock_line,
                    weather_line=weather_line,
                    now_md=now_md,
                    arc_title=str(target_arc.get("title") or ""),
                    arc_steps=steps_txt,
                    step_count=len(target_arc.get("steps") or []),
                )
            else:
                can_start_arc = len(active_arcs) < self.max_active_arcs
                prompt = self.prompts.render(
                    "world_events.daily_prompt",
                    bg_snip=bg_snip,
                    clock_line=clock_line,
                    weather_line=weather_line,
                    now_md=now_md,
                    signals_line=signals_line,
                    arcs_summary=arcs_summary,
                    recent_lines=recent_lines,
                    can_start_arc="可以" if can_start_arc else "当前已有两条进行中的支线，本次请设 start_arc=false",
                )

            raw = ""
            models_to_try: list[str] = []
            for m in (
                getattr(llm, "compiler_model_name", ""),
                getattr(llm, "model_name", ""),
                getattr(llm, "fallback_model_name", ""),
            ):
                m_s = str(m or "").strip()
                if m_s and m_s not in models_to_try:
                    models_to_try.append(m_s)
            for m_name in models_to_try:
                try:
                    extra = llm.extra_body("low") if hasattr(llm, "extra_body") and m_name == getattr(llm, "model_name", "") else None
                    kwargs: dict[str, Any] = {
                        "model": m_name,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.85,
                        "top_p": 0.88,
                        "max_tokens": 2048,
                    }
                    if extra:
                        kwargs["extra_body"] = extra
                    resp = await asyncio.wait_for(llm.client.chat.completions.create(**kwargs), timeout=28.0)
                    raw = str((resp.choices[0].message.content or "") if resp.choices else "").strip()
                    if raw:
                        break
                    logger.warning("WorldEventsContext LLM roll (%s, model=%s) returned empty content", chosen_mode, m_name)
                except Exception as e:
                    logger.warning("WorldEventsContext LLM roll (%s, model=%s) failed: %r", chosen_mode, m_name, e)
            if not raw:
                return None

            raw_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I).strip()
            category = "scene" if chosen_mode == "scene" else (str(target_arc.get("category") or "life") if target_arc else "life")
            summary = ""
            obj: dict[str, Any] = {}
            try:
                parsed = json.loads(raw_clean)
                if isinstance(parsed, dict):
                    obj = parsed
                    category = str(obj.get("category") or category).strip()[:16]
                    summary = clean_speech(str(obj.get("summary") or ""))
            except Exception:
                m = re.search(r'"summary"\s*:\s*"([^"]+)"', raw_clean)
                summary = clean_speech(m.group(1) if m else raw_clean)

            if not summary or len(summary) < 8:
                return None

            dt = now_dt()
            now_ts = time.time()
            td = dt.strftime("%Y-%m-%d")
            hm = dt.strftime("%H:%M")
            evt: dict[str, Any] = {
                "date": td,
                "time": hm,
                "ts": now_ts,
                "track": chosen_mode,
                "category": category,
                "summary": summary[:120],
            }

            if chosen_mode == "arc_advance" and target_arc is not None:
                step_line = f"[{dt.strftime('%m-%d')} {hm}] {summary[:120]}"
                target_arc.setdefault("steps", []).append(step_line)
                target_arc["last_date"] = td
                target_arc["last_ts"] = now_ts
                new_status = str(obj.get("status") or "active").strip().lower()
                if new_status == "resolved" or len(target_arc["steps"]) >= 4:
                    target_arc["status"] = "resolved"
                    self._state["active_arcs"] = [a for a in active_arcs if a.get("id") != target_arc.get("id")]
                    self._state.setdefault("completed_arcs", []).append(target_arc)
                evt["arc_id"] = target_arc.get("id")
                evt["arc_title"] = target_arc.get("title")
                logger.info("[WorldEvent][arc:%s status=%s] %s", target_arc.get("title"), target_arc.get("status"), summary)
            elif chosen_mode == "daily":
                if bool(obj.get("start_arc")) and len(active_arcs) < self.max_active_arcs:
                    arc_title = clean_speech(str(obj.get("arc_title") or summary[:16]))[:24]
                    arc_id = f"arc_{dt.strftime('%m%d_%H%M')}"
                    new_arc = {
                        "id": arc_id,
                        "title": arc_title,
                        "category": category,
                        "started_date": td,
                        "last_date": td,
                        "last_ts": now_ts,
                        "steps": [f"[{dt.strftime('%m-%d')} {hm}] {summary[:120]}"],
                        "status": "active",
                    }
                    self._state.setdefault("active_arcs", []).append(new_arc)
                    evt["arc_id"] = arc_id
                    evt["arc_title"] = arc_title
                    logger.info("[WorldEvent][new_arc:%s] %s", arc_title, summary)
                else:
                    logger.info("[WorldEvent][daily/%s] %s", category, summary)

            self._state.setdefault("events", []).append(evt)
            if chosen_mode == "scene":
                gap_sec = random.uniform(self.scene_min_gap_min, self.scene_max_gap_min) * 60.0
                self._state["next_scene_eligible_ts"] = now_ts + gap_sec
                logger.info("[WorldEvent][scene] %s (next scene eligible in %.1fm)", summary, gap_sec / 60.0)
            else:
                gap_sec = random.uniform(self.min_gap_hours, self.max_gap_hours) * 3600.0
                self._state["next_eligible_ts"] = now_ts + gap_sec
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
            mem = env.get("memory")
            if mem and hasattr(mem, "is_in_active_scene") and mem.is_in_active_scene()[0]:
                if time.time() >= float(self._state.get("next_scene_eligible_ts") or 0.0):
                    asyncio.create_task(self._bg_roll_scene(dict(env)))

        self._prune_stale_arcs()
        blocks: list[str] = []

        today_evts = self._today_events()
        if today_evts:
            now_ts = time.time()
            lines = [self.prompts.render("world_events.header")]
            for e in today_evts[-5:]:
                age = now_ts - float(e.get("ts") or 0.0)
                tag = "【刚发生】" if age <= 18 * 60 else ""
                lines.append(f"- [{e.get('time', '')}]{tag}{e.get('summary', '')}")
            blocks.append("\n".join(lines))

        active_arcs = [a for a in (self._state.get("active_arcs") or []) if a.get("status") == "active"]
        if active_arcs:
            arc_lines = [self.prompts.render("world_events.arcs_header")]
            for a in active_arcs[: self.max_active_arcs]:
                latest = (a.get("steps") or [""])[-1]
                arc_lines.append(f"- 「{a.get('title', '')}」最新进展：{latest}")
            blocks.append("\n".join(arc_lines))

        return "\n\n".join(blocks)
