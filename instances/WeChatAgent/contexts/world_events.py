"""Pluggable Open-World Events Context — Per-Day Storage, 1h/15m Cadence, Multi-Day Story Arcs & Major Cooldowns.

Features:
1. Per-Day Storage: saves each day's timeline cleanly in `data/world_events/YYYY/MM/DD.json`,
   plus cross-day state (`active_arcs`, `completed_arcs`, `major_cooldowns`, timers) in `state.json`
   (auto-migrates legacy `data/world_events.json` cleanly).
2. Reliable Cadence via `tick_background(env)` (called by LifeScheduler; 0 LLM cost while sleeping):
   - Regular awake life (`daily` / `arc_advance`): triggers every ~1 hour (08:15~23:30).
   - High-frequency live activity (`in_scene=True`): triggers every ~15 minutes until `in_scene=False` or sleep.
3. Structured `in_scene` gating: reads authoritative `mem.is_in_active_scene()` (set by `update_now`),
   eliminating false triggers from casual chat mentions.
4. Multi-Day Story Arcs + Long-Cooldown Major Life Events (`housing`, `family_visit`, `friend_visit`,
   `job_change`, `health` — 21-day cooldown each) driven organically by LLM + full persona backstory.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from core.engine import clean_speech
from core.memory import now_dt, today_str
from core.prompts import PromptStore

logger = logging.getLogger("wechat_agent.context.world_events")

MAJOR_EVENT_LABELS: dict[str, str] = {
    "housing": "租房/续约/看房换房",
    "family_visit": "妈妈或家人来杭州探望",
    "friend_visit": "外地老友/大学同学来访或聚会",
    "job_change": "跳槽/面试/岗位大变动",
    "health": "明显生病/看医生/体检",
}

# Structural Chinese function/location words & permanent persona anchors excluded from dynamic motif cooldowns.
_DEDUP_PARTICLES = set("的了着在是和与被把给到就也都很更再又才还那这你我他她它们吧呢呀啊嘛哦嗯哈个只把张条杯碗袋块片句件次下上里外前后左右中")
_DEDUP_STOP_WORDS: set[str] = {
    "杭州", "西湖", "公司", "工位", "办公", "茶水", "小区", "楼下", "楼道", "门口", "窗外", "窗边",
    "家里", "客厅", "沙发", "阳台", "厨房", "桌面", "桌边", "桌上", "手里", "手边", "旁边", "对面",
    "路边", "街头", "巷口", "地铁", "公交", "微信", "手机", "屏幕", "消息", "通知", "语音", "电话",
    "群里", "同事", "邻座", "隔壁", "物业", "大叔", "阿姨", "老板", "师傅", "外卖", "快递", "汤圆",
    "老妈", "妈妈", "思琪", "林周", "今天", "明天", "昨天", "今晚", "明早", "早上", "上午", "中午",
    "下午", "傍晚", "晚上", "深夜", "刚才", "此刻", "现在", "最近", "平时", "偶尔", "突然", "正好",
    "刚好", "顺手", "顺路", "一边", "一下", "一点", "一阵", "半天", "结果", "发现", "听到", "看到",
    "收到", "传来", "发出", "过来", "出来", "进去", "起来", "下去", "回来", "过去", "准备", "开始",
    "已经", "没有", "不是", "还是", "不过", "但是", "因为", "所以", "然后", "觉得", "知道", "时候",
    "东西", "声音", "天气", "工作", "生活", "日常", "下班", "上班", "回家", "出门", "吃饭", "午饭",
    "晚饭", "早饭", "睡觉", "朋友", "好友", "大家", "自己", "别人", "人家", "什么", "怎么", "哪里",
    "有点", "有些", "一直", "还是", "差点", "几乎", "居然", "竟然", "居然", "原来", "好像", "似乎",
}


_STOP_RE = re.compile("|".join(sorted((re.escape(w) for w in _DEDUP_STOP_WORDS), key=len, reverse=True)))


def _extract_content_terms(text: str, *, min_n: int = 2, max_n: int = 3) -> set[str]:
    """Extracts generic Chinese content n-grams (zero hardcoded topic/food lists) for dynamic deduplication."""
    if not text:
        return set()
    cleaned = _STOP_RE.sub(" ", text)
    terms: set[str] = set()
    for seg in re.findall(r"[\u4e00-\u9fff]+", cleaned):
        L = len(seg)
        for n in range(min_n, max_n + 1):
            if L < n:
                continue
            for i in range(L - n + 1):
                g = seg[i : i + n]
                if g in _DEDUP_STOP_WORDS:
                    continue
                if any(c in _DEDUP_PARTICLES for c in g):
                    continue
                terms.add(g)
    return terms


def _char_bigrams(text: str) -> set[str]:
    cleaned = "".join(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+", text or ""))
    if len(cleaned) < 2:
        return set()
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def _compute_blocked_motifs(
    recent_evts: list[dict[str, Any]],
    today_evts: list[dict[str, Any]],
    *,
    max_motifs: int = 14,
) -> list[str]:
    """Dynamically detects ANY repeating prop/food/topic across recent events so echo-loops self-break."""
    df: dict[str, int] = {}
    for e in recent_evts:
        s = str(e.get("summary") or "")
        for t in _extract_content_terms(s, min_n=2, max_n=3):
            df[t] = df.get(t, 0) + 1

    # Also catch any 2-3 char concrete motif appearing >=2 times in recent events OR >=2 times in today's summaries
    hot: list[tuple[int, int, str]] = []
    for term, cnt in df.items():
        if cnt >= 2:
            hot.append((cnt, -len(term), term))

    # Collapse redundant superstrings (e.g. if both '红薯' and '烤红薯' triggered, keep '红薯' so all variants are blocked)
    hot.sort(reverse=True)
    chosen: list[str] = []
    for _, _, term in hot:
        if any((existing in term) for existing in chosen):
            continue
        # If new shorter term covers already-chosen longer terms, replace them with the shorter root
        chosen = [c for c in chosen if term not in c]
        chosen.append(term)
        if len(chosen) >= max_motifs:
            break
    return chosen


def _check_duplicate_event(
    summary: str,
    recent_evts: list[dict[str, Any]],
    today_evts: list[dict[str, Any]],
    blocked_motifs: list[str],
) -> tuple[bool, str]:
    """Programmatic dedup gate: blocks repeated motifs, same-day prop echo-loops, and near-duplicate events."""
    for m in blocked_motifs:
        if m in summary:
            return True, f"命中自动冷却词「{m}」"

    cand_bg = _char_bigrams(summary)
    if cand_bg:
        for e in recent_evts[-12:]:
            prev_s = str(e.get("summary") or "")
            prev_bg = _char_bigrams(prev_s)
            if not prev_bg:
                continue
            jacc = len(cand_bg & prev_bg) / max(1, len(cand_bg | prev_bg))
            if jacc >= 0.25:
                return True, f"与近期事件高度雷同(sim={jacc:.2f}): {prev_s[:24]}"

    cand_3 = _extract_content_terms(summary, min_n=3, max_n=3)
    if cand_3:
        for e in today_evts[-4:]:
            prev_3 = _extract_content_terms(str(e.get("summary") or ""), min_n=3, max_n=3)
            overlap = cand_3 & prev_3
            if overlap:
                hit = sorted(overlap, key=len, reverse=True)[0]
                return True, f"与今日刚发生事件道具/题材接龙「{hit}」"

    return False, ""


class WorldEventsContext:
    """ContextProtocol plugin simulating an open-world daily life with 1h regular & 15m scene cadence."""

    name = "world_events"

    def __init__(
        self,
        *,
        store_dir: Path | None = None,
        store_path: Path | None = None,  # Backwards-compatible alias (migrated automatically)
        legacy_store_path: Path | None = None,
        prompts: PromptStore,
        clock_ctx: Any = None,
        weather_ctx: Any = None,
        signals_ctx: Any = None,
        wallet_store: Any = None,
        max_per_day: int = 4,
        max_scene_per_day: int = 24,
        max_active_arcs: int = 2,
        major_cooldown_days: int = 21,
        daily_min_gap_min: float = 180.0,
        daily_max_gap_min: float = 300.0,
        scene_min_gap_min: float = 14.0,
        scene_max_gap_min: float = 16.0,
    ) -> None:
        if store_dir is not None:
            self.store_dir = Path(store_dir)
            self.legacy_path = Path(legacy_store_path) if legacy_store_path else None
        elif store_path is not None:
            sp = Path(store_path)
            self.store_dir = sp.with_suffix("") if sp.suffix == ".json" else sp
            self.legacy_path = sp if sp.suffix == ".json" else None
        else:
            self.store_dir = Path("world_events")
            self.legacy_path = None

        self.state_path = self.store_dir / "state.json"
        self.prompts = prompts
        self.clock_ctx = clock_ctx
        self.weather_ctx = weather_ctx
        self.signals_ctx = signals_ctx
        self.wallet_store = wallet_store
        self.max_per_day = max_per_day
        self.max_scene_per_day = max_scene_per_day
        self.max_active_arcs = max_active_arcs
        self.major_cooldown_days = major_cooldown_days
        self.daily_min_gap_min = daily_min_gap_min
        self.daily_max_gap_min = daily_max_gap_min
        self.scene_min_gap_min = scene_min_gap_min
        self.scene_max_gap_min = scene_max_gap_min
        self._lock = asyncio.Lock()
        self._bg_rolling = False
        self._reacting_thoughts = False
        self._state: dict[str, Any] = self._load_or_migrate_state()

    # ── Per-Day Storage (YYYY/MM/DD.json) + Cross-Day state.json ──

    def _day_file(self, date_str: str) -> Path:
        parts = (date_str or today_str()).split("-")
        if len(parts) == 3:
            return self.store_dir / parts[0] / parts[1] / f"{parts[2]}.json"
        return self.store_dir / f"{date_str}.json"

    @staticmethod
    def _atomic_write_json(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    def _load_day_events(self, date_str: str) -> list[dict[str, Any]]:
        fp = self._day_file(date_str)
        if not fp.exists():
            return []
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("events"), list):
                return list(data["events"])
        except Exception as e:
            logger.warning("Failed to load %s: %r", fp, e)
        return []

    def _save_day_events(self, date_str: str, events: list[dict[str, Any]]) -> None:
        self._atomic_write_json(self._day_file(date_str), {"date": date_str, "events": events})

    def _append_day_event(self, evt: dict[str, Any]) -> None:
        d = str(evt.get("date") or today_str())
        evts = self._load_day_events(d)
        evts.append(evt)
        self._save_day_events(d, evts)

    def _load_recent_events(self, days: int = 3, limit: int = 16) -> list[dict[str, Any]]:
        dt = now_dt()
        all_evts: list[dict[str, Any]] = []
        for offset in range(days - 1, -1, -1):
            ds = (dt - timedelta(days=offset)).strftime("%Y-%m-%d")
            all_evts.extend(self._load_day_events(ds))
        return all_evts[-limit:]

    def _load_or_migrate_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data.setdefault("active_arcs", [])
                    data.setdefault("completed_arcs", [])
                    data.setdefault("major_cooldowns", {})
                    data.setdefault("next_eligible_ts", 0.0)
                    data.setdefault("next_scene_eligible_ts", 0.0)
                    return data
            except Exception as e:
                logger.warning("Failed to load world_events/state.json: %r", e)

        # Auto-migrate legacy single-file data/world_events.json cleanly into per-day files
        state: dict[str, Any] = {
            "active_arcs": [],
            "completed_arcs": [],
            "major_cooldowns": {},
            "next_eligible_ts": 0.0,
            "next_scene_eligible_ts": 0.0,
        }
        if self.legacy_path and self.legacy_path.exists():
            try:
                old = json.loads(self.legacy_path.read_text(encoding="utf-8"))
                if isinstance(old, dict):
                    state["active_arcs"] = list(old.get("active_arcs") or [])
                    state["completed_arcs"] = list(old.get("completed_arcs") or [])
                    state["next_eligible_ts"] = float(old.get("next_eligible_ts") or 0.0)
                    state["next_scene_eligible_ts"] = float(old.get("next_scene_eligible_ts") or 0.0)
                    by_day: dict[str, list[dict[str, Any]]] = {}
                    for e in (old.get("events") or []):
                        if isinstance(e, dict) and e.get("date"):
                            by_day.setdefault(str(e["date"]), []).append(e)
                    for d, evts in by_day.items():
                        if not self._day_file(d).exists():
                            self._save_day_events(d, evts)
                    self._atomic_write_json(self.state_path, state)
                    logger.info("Migrated legacy world_events.json into %d per-day files under %s", len(by_day), self.store_dir)
            except Exception as e:
                logger.warning("Legacy world_events migration skipped: %r", e)
        return state

    def _save_state(self) -> None:
        self._state["completed_arcs"] = list(self._state.get("completed_arcs") or [])[-16:]
        self._atomic_write_json(self.state_path, self._state)

    # ── Arcs, Major Cooldowns & Scene Detection ──

    def _prune_stale_arcs(self) -> None:
        arcs = list(self._state.get("active_arcs") or [])
        if not arcs:
            return
        now_ts = time.time()
        kept: list[dict[str, Any]] = []
        changed = False
        for a in arcs:
            if not isinstance(a, dict):
                changed = True
                continue
            last_ts = float(a.get("last_ts") or 0.0)
            steps = a.get("steps") or []
            if a.get("status") != "active" or len(steps) >= 5 or (last_ts > 0 and (now_ts - last_ts) > 7 * 86400.0):
                a["status"] = "resolved"
                self._state.setdefault("completed_arcs", []).append(a)
                changed = True
            else:
                kept.append(a)
        if changed:
            self._state["active_arcs"] = kept
            self._save_state()

    def _today_events(self, track: str | None = None) -> list[dict[str, Any]]:
        out = self._load_day_events(today_str())
        if track == "scene":
            return [e for e in out if e.get("track") == "scene" or e.get("category") == "scene"]
        if track == "daily":
            return [e for e in out if e.get("track") != "scene" and e.get("category") != "scene"]
        return out

    def _major_cooldown_summary(self) -> str:
        cd_map = self._state.get("major_cooldowns") or {}
        today_d = now_dt().date()
        avail, cooling = [], []
        for key, label in MAJOR_EVENT_LABELS.items():
            last_d_str = str(cd_map.get(key) or "").strip()
            in_cd = False
            rem = 0
            if last_d_str:
                try:
                    delta = (today_d - datetime.strptime(last_d_str, "%Y-%m-%d").date()).days
                    if delta < self.major_cooldown_days:
                        in_cd = True
                        rem = self.major_cooldown_days - delta
                except ValueError:
                    pass
            if in_cd:
                cooling.append(f"{label}({key}，冷却剩{rem}天)")
            else:
                avail.append(f"{label}({key})")
        parts = []
        if avail:
            parts.append("可选极低频重大支线（仅在极其自然且想开跨天长线时偶发，平时绝不硬凑）：" + "、".join(avail))
        if cooling:
            parts.append("以下重大支线正处于长周期冷却中，本次严禁再触发：" + "、".join(cooling))
        return "\n".join(parts) if parts else "（暂无重大支线限制）"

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

    def _is_active_scene(self, mem: Any, now_md: str) -> tuple[bool, str]:
        """Authoritative scene detection via structured `in_scene` state from `update_now`."""
        if any(k in (now_md or "") for k in ("睡觉", "入睡", "已睡", "睡着", "关了灯")):
            return False, ""
        if mem and hasattr(mem, "is_in_active_scene"):
            return mem.is_in_active_scene()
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
            # Advance across days OR after >=3.5 hours within the same day
            if str(arc.get("last_date") or "") != td or (now_ts - last_ts) >= 3.5 * 3600.0:
                candidates.append(arc)
        return random.choice(candidates) if candidates else None

    def _should_roll_daily(self, now_md: str) -> bool:
        dt = now_dt()
        hm = dt.hour * 60 + dt.minute
        if hm >= 23 * 60 + 30 or hm < 8 * 60 + 15:
            return False
        if any(k in (now_md or "") for k in ("睡觉", "入睡", "已睡", "睡着", "关了灯")):
            return False
        if len(self._today_events(track="daily")) >= self.max_per_day:
            return False
        return time.time() >= float(self._state.get("next_eligible_ts") or 0.0)

    def _should_roll_scene(self, mem: Any, now_md: str) -> bool:
        dt = now_dt()
        hm = dt.hour * 60 + dt.minute
        if hm >= 23 * 60 + 45 or hm < 7 * 60 + 30:
            return False
        in_sc, _ = self._is_active_scene(mem, now_md)
        if not in_sc:
            return False
        if len(self._today_events(track="scene")) >= self.max_scene_per_day:
            return False
        return time.time() >= float(self._state.get("next_scene_eligible_ts") or 0.0)

    # ── Core LLM Event Roll ──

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
            recent_chat, _ = self._recent_chat_snippet(mem, str(env.get("chat_id") or ""))
            target_arc: dict[str, Any] | None = None

            chosen_mode = mode
            if chosen_mode == "auto":
                if self._should_roll_scene(mem, now_md):
                    chosen_mode = "scene"
                elif self._should_roll_daily(now_md):
                    cand_arc = self._pick_advanceable_arc()
                    if cand_arc and random.random() < 0.75:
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
                if chosen_mode == "scene" and not self._should_roll_scene(mem, now_md):
                    return None
                if chosen_mode == "daily" and not self._should_roll_daily(now_md):
                    return None

            clock_line = await self.clock_ctx.get_text(env) if self.clock_ctx else f"现在时间：{now_dt().strftime('%Y-%m-%d %H:%M')}"
            weather_line = await self.weather_ctx.get_text(env) if self.weather_ctx else ""
            signals_items = await self.signals_ctx.get_items() if self.signals_ctx and hasattr(self.signals_ctx, "get_items") else []
            signals_line = "；".join(signals_items) if signals_items else "（暂无）"
            # Feed full rich persona backstory (city, college, rent, noise, old friends, hobbies) to the director!
            bg_snip = (engine.read_background() if engine and hasattr(engine, "read_background") else "")[:1800]

            recent_evts = self._load_recent_events(days=3, limit=18)
            today_evts = self._today_events()
            recent_lines = (
                "\n".join(f"- [{e.get('date')} {e.get('time')}] ({e.get('category', 'life')}) {e.get('summary')}" for e in recent_evts[-14:])
                if recent_evts
                else "（暂无）"
            )
            blocked_motifs = _compute_blocked_motifs(recent_evts, today_evts)
            dedup_parts: list[str] = []
            if blocked_motifs:
                dedup_parts.append(
                    "【系统自动去重冷却词（近3天已反复出现，本次严禁再提任何包含这些词的物品/食物/道具/梗，违者直接打回重写）】\n"
                    + "、".join(blocked_motifs)
                )
            recent_cats = [str(e.get("category") or "") for e in today_evts[-2:] if e.get("category")]
            if len(recent_cats) == 2 and recent_cats[0] == recent_cats[1]:
                dedup_parts.append(f"【题材轮换】最近连续 2 条都是 `{recent_cats[0]}` 类，本次优先换完全不同的生活维度！")
            dedup_block = ("\n\n" + "\n".join(dedup_parts)) if dedup_parts else ""

            active_arcs = list(self._state.get("active_arcs") or [])
            arcs_summary = (
                "\n".join(f"- {a.get('title')}（已进行 {len(a.get('steps') or [])} 步）：{(a.get('steps') or [''])[-1]}" for a in active_arcs)
                if active_arcs
                else "（暂无）"
            )

            if chosen_mode == "scene":
                _, sc_name = self._is_active_scene(mem, now_md)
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
                    dedup_block=dedup_block,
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
                vibe_parts: list[str] = []
                if today_sum:
                    vibe_parts.append(today_sum[:360])
                if mem and hasattr(mem, "get_recent_inner_thoughts"):
                    ths = mem.get_recent_inner_thoughts(limit=4)
                    if ths:
                        moods = "、".join(f"{t.get('mood','')}({t.get('warmth','')})" for t in ths if t.get("mood"))
                        if moods:
                            vibe_parts.append(f"近期情绪基调：{moods}")
                recent_vibe = "\n".join(vibe_parts) if vibe_parts else "（常规平静日常）"
                prompt = self.prompts.render(
                    "world_events.daily_prompt",
                    bg_snip=bg_snip,
                    clock_line=clock_line,
                    weather_line=weather_line,
                    now_md=now_md,
                    recent_vibe=recent_vibe,
                    signals_line=signals_line,
                    arcs_summary=arcs_summary,
                    major_status=self._major_cooldown_summary(),
                    recent_lines=recent_lines,
                    dedup_block=dedup_block,
                    can_start_arc="可以" if can_start_arc else f"当前已有 {len(active_arcs)} 条进行中的支线，本次请设 start_arc=false",
                )

            models_to_try: list[str] = []
            for m in (
                getattr(llm, "compiler_model_name", ""),
                getattr(llm, "model_name", ""),
                getattr(llm, "fallback_model_name", ""),
            ):
                m_s = str(m or "").strip()
                if m_s and m_s not in models_to_try:
                    models_to_try.append(m_s)

            category = "scene" if chosen_mode == "scene" else (str(target_arc.get("category") or "life") if target_arc else "life")
            summary = ""
            obj: dict[str, Any] = {}
            max_dedup_attempts = 1 if chosen_mode == "arc_advance" else 3
            retry_feedback = ""

            for attempt in range(max_dedup_attempts):
                cur_prompt = prompt if not retry_feedback else f"{prompt}\n\n【去重打回重写指令】\n{retry_feedback}"
                raw = ""
                for m_name in models_to_try:
                    try:
                        extra = llm.extra_body("low") if hasattr(llm, "extra_body") and m_name == getattr(llm, "model_name", "") else None
                        kwargs: dict[str, Any] = {
                            "model": m_name,
                            "messages": [{"role": "user", "content": cur_prompt}],
                            "temperature": min(1.0, 0.88 + attempt * 0.05),
                            "top_p": 0.90,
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
                cand_cat = "scene" if chosen_mode == "scene" else (str(target_arc.get("category") or "life") if target_arc else "life")
                cand_summary = ""
                cand_obj: dict[str, Any] = {}
                try:
                    parsed = json.loads(raw_clean)
                    if isinstance(parsed, dict):
                        cand_obj = parsed
                        cand_cat = str(cand_obj.get("category") or cand_cat).strip()[:16]
                        cand_summary = clean_speech(str(cand_obj.get("summary") or ""))
                except Exception:
                    m = re.search(r'"summary"\s*:\s*"([^"]+)"', raw_clean)
                    cand_summary = clean_speech(m.group(1) if m else raw_clean)

                if not cand_summary or len(cand_summary) < 8:
                    continue

                if chosen_mode != "arc_advance":
                    is_dup, dup_reason = _check_duplicate_event(cand_summary, recent_evts, today_evts, blocked_motifs)
                    if is_dup:
                        logger.warning(
                            "[WorldEvent][DEDUP] rejected attempt %d/%d (%s): %s",
                            attempt + 1,
                            max_dedup_attempts,
                            dup_reason,
                            cand_summary[:60],
                        )
                        retry_feedback = (
                            f"上一次草稿「{cand_summary[:50]}」因【{dup_reason}】被系统自动去重拦截。"
                            f"严禁继续围绕同一物品/食物/梗接龙，请彻底换一个完全无关的全新生活维度重新生成！"
                        )
                        continue

                category = cand_cat
                summary = cand_summary
                obj = cand_obj
                break

            if not summary or len(summary) < 8:
                logger.warning("[WorldEvent][DEDUP] all %d attempts rejected or empty; skipping this roll", max_dedup_attempts)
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
                "summary": summary[:130],
            }

            major_type = str(obj.get("major_type") or "").strip().lower()
            if major_type in MAJOR_EVENT_LABELS:
                evt["major_type"] = major_type
                self._state.setdefault("major_cooldowns", {})[major_type] = td

            if chosen_mode == "arc_advance" and target_arc is not None:
                step_line = f"[{dt.strftime('%m-%d')} {hm}] {summary[:130]}"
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
                logger.info("[WorldEvent][%s arc:%s status=%s] %s", td, target_arc.get("title"), target_arc.get("status"), summary)
            elif chosen_mode == "daily":
                if bool(obj.get("start_arc")) and len(active_arcs) < self.max_active_arcs:
                    arc_title = clean_speech(str(obj.get("arc_title") or summary[:16]))[:24]
                    arc_id = f"arc_{dt.strftime('%m%d_%H%M')}"
                    new_arc = {
                        "id": arc_id,
                        "title": arc_title,
                        "category": category,
                        "major_type": major_type if major_type in MAJOR_EVENT_LABELS else "",
                        "started_date": td,
                        "last_date": td,
                        "last_ts": now_ts,
                        "steps": [f"[{dt.strftime('%m-%d')} {hm}] {summary[:130]}"],
                        "status": "active",
                    }
                    self._state.setdefault("active_arcs", []).append(new_arc)
                    evt["arc_id"] = arc_id
                    evt["arc_title"] = arc_title
                    logger.info("[WorldEvent][%s new_arc:%s] %s", td, arc_title, summary)
                else:
                    logger.info("[WorldEvent][%s daily/%s] %s", td, category, summary)
            else:
                logger.info("[WorldEvent][%s scene] %s", td, summary)

            self._append_day_event(evt)
            if chosen_mode == "scene":
                gap_sec = random.uniform(self.scene_min_gap_min, self.scene_max_gap_min) * 60.0
                self._state["next_scene_eligible_ts"] = now_ts + gap_sec
            else:
                gap_sec = random.uniform(self.daily_min_gap_min, self.daily_max_gap_min) * 60.0
                self._state["next_eligible_ts"] = now_ts + gap_sec
            self._save_state()

            if hasattr(mem, "append_raw_note"):
                await mem.append_raw_note(
                    "world_event",
                    f"({category}) {summary}",
                    extra={"category": category, "track": chosen_mode, **({"major_type": major_type} if major_type in MAJOR_EVENT_LABELS else {})},
                )

            return evt

    async def _react_to_unseen_events(self, env: dict[str, Any]) -> None:
        """Records authentic first-person inner reactions for any newly arrived objective world events."""
        if self._reacting_thoughts:
            return
        engine = env.get("engine")
        if not engine or not hasattr(engine, "record_event_thought"):
            return
        self._reacting_thoughts = True
        try:
            today_evts = self._today_events()
            if not today_evts:
                return
            watermark = float(self._state.get("last_thought_event_ts") or 0.0)
            if watermark <= 0.0:
                # First initialization: only react to recent events (within 30 min), skip older history
                watermark = time.time() - 1800.0
            unseen = [
                e for e in today_evts
                if float(e.get("ts") or 0.0) > watermark and str(e.get("summary") or "").strip()
            ]
            if not unseen:
                if not self._state.get("last_thought_event_ts"):
                    self._state["last_thought_event_ts"] = max(float(e.get("ts") or 0.0) for e in today_evts)
                    self._save_state()
                return
            if self.wallet_store and hasattr(self.wallet_store, "check_monthly_recurring"):
                await self.wallet_store.check_monthly_recurring()
            for e in unseen[:3]:
                res = await engine.record_event_thought(
                    event_summary=str(e.get("summary") or "").strip(),
                    event_time=str(e.get("time") or "").strip(),
                    category=str(e.get("category") or "life").strip(),
                )
                thought_str = str(res.get("thought") or "").strip() if isinstance(res, dict) else ""
                tx_label = ""
                if self.wallet_store and hasattr(self.wallet_store, "settle_world_event"):
                    tx = await self.wallet_store.settle_world_event(
                        event_summary=str(e.get("summary") or "").strip(),
                        inner_thought=thought_str,
                        event_date=str(e.get("date") or today_str()),
                        event_time=str(e.get("time") or "").strip(),
                        llm=env.get("llm"),
                    )
                    if isinstance(tx, dict) and tx.get("delta"):
                        d_val = float(tx["delta"])
                        sign = "+" if d_val >= 0 else "-"
                        tx_label = f"{sign}¥{abs(d_val):,.2f} · {tx.get('title', '')}"
                if (isinstance(res, dict) and res.get("thought")) or tx_label:
                    # Persist directly onto the event record in YYYY/MM/DD.json so the world timeline keeps it permanently
                    td = str(e.get("date") or today_str())
                    day_evts = self._load_day_events(td)
                    changed = False
                    for item in day_evts:
                        if item.get("ts") == e.get("ts") or (item.get("time") == e.get("time") and item.get("summary") == e.get("summary")):
                            if isinstance(res, dict) and res.get("thought"):
                                item["inner_mood"] = str(res.get("mood") or "有感")
                                item["inner_thought"] = str(res.get("thought") or "").strip()
                                changed = True
                            if tx_label:
                                item["wallet_tx"] = tx_label
                                changed = True
                            break
                    if changed:
                        self._save_day_events(td, day_evts)
                self._state["last_thought_event_ts"] = max(
                    float(self._state.get("last_thought_event_ts") or 0.0),
                    float(e.get("ts") or time.time()),
                )
                self._save_state()
        except Exception as e:
            logger.debug("React to unseen world events skipped: %r", e)
        finally:
            self._reacting_thoughts = False

    async def tick_background(self, env: dict[str, Any]) -> None:
        """Called every 30s by LifeScheduler: enforces exact 1h regular & 15m scene cadence without waiting for chat."""
        # Always catch newly injected or rolled objective world events so her inner thought updates live
        await self._react_to_unseen_events(env)
        if self._bg_rolling:
            return
        mem = env.get("memory")
        if not mem:
            return
        now_md = mem.read_now() if hasattr(mem, "read_now") else ""
        if not (self._should_roll_scene(mem, now_md) or self._should_roll_daily(now_md)):
            return
        self._bg_rolling = True
        try:
            evt = await self.roll_event_now(env, force=False, mode="auto")
            if evt:
                await self._react_to_unseen_events(env)
        except Exception as e:
            logger.debug("Background world event tick skipped: %r", e)
        finally:
            self._bg_rolling = False

    async def get_text(self, env: dict[str, Any]) -> str:
        scope = env.get("scope")
        mem = env.get("memory")
        now_md = mem.read_now() if mem and hasattr(mem, "read_now") else ""

        if scope == "idle":
            await self.roll_event_now(env, force=False, mode="auto")
        elif scope == "chat" and not self._bg_rolling and self._should_roll_scene(mem, now_md):
            # Trigger non-blocking background scene beat during live high-frequency activity
            asyncio.create_task(self.tick_background(dict(env)))

        self._prune_stale_arcs()
        today_evts = self._today_events()
        active_arcs = list(self._state.get("active_arcs") or [])
        if not today_evts and not active_arcs:
            return ""

        now_ts = time.time()
        sections: list[str] = []
        if scope == "chat":
            # Keep chat context lean: only inject up to 2 recent events from the last 2.5 hours;
            # earlier today's events & arcs can be self-loaded via check_life_info(topic="today_events").
            recent = [
                e for e in today_evts[-3:]
                if (now_ts - float(e.get("ts") or 0.0)) <= 9000.0
            ][-2:]
            if recent:
                lines = []
                for e in recent:
                    age_min = (now_ts - float(e.get("ts") or 0.0)) / 60.0
                    fresh_tag = "【刚发生】" if age_min <= 25 else ""
                    lines.append(f"- [{e.get('time', '')}]{fresh_tag}{e.get('summary', '')}")
                sections.append("## 刚发生不久的小插曲（聊到才顺口提，更早的见闻可用 check_life_info 查）\n" + "\n".join(lines))
            return "\n\n".join(sections)

        if today_evts:
            lines = []
            # Idle wake gets full rich today's events + active arcs
            for e in today_evts[-6:]:
                age_min = (now_ts - float(e.get("ts") or 0.0)) / 60.0
                fresh_tag = "【刚发生】" if age_min <= 25 else ""
                lines.append(f"- [{e.get('time', '')}]{fresh_tag}{e.get('summary', '')}")
            hdr = self.prompts.render("world_events.header").strip().rstrip("：:")
            sections.append(f"## {hdr}\n" + "\n".join(lines))

        if active_arcs:
            arc_lines = []
            for a in active_arcs[: self.max_active_arcs]:
                steps = a.get("steps") or []
                latest = steps[-1] if steps else ""
                arc_lines.append(f"- 「{a.get('title', '')}」最新进展：{latest}")
            arc_hdr = self.prompts.render("world_events.arcs_header").strip().rstrip("：:")
            sections.append(f"## {arc_hdr}\n" + "\n".join(arc_lines))

        return "\n\n".join(sections)
