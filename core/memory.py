"""Human-first transparent Markdown + JSONL Memory System.

Layout under `<mem_root>`:
  - now.md                       # LLM-maintained 4-line live awareness + next wake time
  - raw/YYYY/MM/DD.jsonl         # Append-only immutable raw log (never mutated)
  - timeline/
      INDEX.md                   # ~100-char overview (1 line per year)
      YYYY/INDEX.md              # ~100-char year summary (1 line per month)
      YYYY/MM/INDEX.md           # ~100-char month summary (1 line per day, 30-day mid-term)
      YYYY/MM/DD.md              # Daily ~150-char summary + key events + raw#HH:MM anchors
  - wiki/                        # LLM Wiki (entity pages, cross-linked, human-editable)
      index.md                   # 1-line directory map of all wiki pages
      log.md                     # Append-only audit log of wiki edits
      self.md                    # Goals, recent interests, little things on her mind
      global.md                  # Shared agreements / things asked to remember
      people/<name>.md           # Unified per-person profile & evolving impression
      groups/<name>.md           # Per-group vibe & member dynamics
  - chat_meta.json               # Lightweight runtime metadata (chat names, members, timestamps)
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .bm25 import MemoryBM25Index, tokenize as bm25_tokenize

logger = logging.getLogger("human_agent.memory")
TZ = timezone(timedelta(hours=8))


def now_dt() -> datetime:
    return datetime.now(TZ)


def today_str() -> str:
    return now_dt().strftime("%Y-%m-%d")


def fmt_age(ts: float, ref: float | None = None) -> str:
    if not ts:
        return "从未"
    d = max(0, int((ref or time.time()) - ts))
    if d < 30:
        return "刚刚"
    if d < 60:
        return f"{d}秒前"
    if d < 3600:
        return f"{d // 60}分钟前"
    if d < 86400:
        return f"{d // 3600}小时前"
    return f"{d // 86400}天前"


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n]+', "_", (name or "").strip()).strip(". ")
    return cleaned[:48] or "unknown"


class MemorySystem:
    def __init__(self, mem_root: Path) -> None:
        self.root = Path(mem_root)
        self.raw_dir = self.root / "raw"
        self.chats_dir = self.root / "chats"
        self.timeline_dir = self.root / "timeline"
        self.diary_dir = self.root / "diary"
        self.wiki_dir = self.root / "wiki"
        self.people_dir = self.wiki_dir / "people"
        self.groups_dir = self.wiki_dir / "groups"
        self.now_path = self.root / "now.md"
        self.today_summary_path = self.root / "today_summary.md"
        self.media_queue_path = self.root / "recent_media.json"
        self.inner_thoughts_path = self.root / "inner_thoughts.jsonl"
        self.meta_path = self.root / "chat_meta.json"

        self._lock = asyncio.Lock()
        self._meta: dict[str, Any] = {}
        self._short_windows: dict[str, list[dict[str, Any]]] = {}
        self._recent_images: dict[str, tuple[str, float]] = {}  # chat_id -> (data_url, ts)
        self._recent_media: list[dict[str, Any]] = []  # persistent FIFO queue of last 20 photo/media events

        self._ensure_dirs()
        self._load_meta()
        self._load_recent_media()
        self._hydrate_recent_short_windows()
        self.bm25 = MemoryBM25Index(self.root)

    def _ensure_dirs(self) -> None:
        for d in (self.root, self.raw_dir, self.chats_dir, self.timeline_dir, self.diary_dir, self.wiki_dir, self.people_dir, self.groups_dir):
            d.mkdir(parents=True, exist_ok=True)

    def ensure_initialized(self, *, initial_self_md: str = "", initial_global_md: str = "") -> None:
        """Creates clean starter files ONLY when missing (never overwrites existing memory)."""
        if not self.now_path.exists():
            t = now_dt()
            wake = (t + timedelta(minutes=35)).strftime("%H:%M")
            self.now_path.write_text(
                f"更新时间：{t.strftime('%Y-%m-%d %H:%M')}\n"
                f"此刻：刚拿起手机看一眼，挺放松的\n"
                f"今天已做完：暂无\n"
                f"待会儿打算：看当下心情和时间自由安排\n"
                f"下次看手机：{wake}\n",
                encoding="utf-8",
            )
        idx = self.timeline_dir / "INDEX.md"
        if not idx.exists():
            idx.write_text("# 时间线总览\n\n（刚开始记录生活，暂无历史归档）\n", encoding="utf-8")

        w_idx = self.wiki_dir / "index.md"
        if not w_idx.exists():
            w_idx.write_text(
                "# Wiki 目录\n\n"
                "- `self.md`：自己的近期想法、目标与心里记挂的小事\n"
                "- `global.md`：重要的通用约定与备忘\n",
                encoding="utf-8",
            )
        w_log = self.wiki_dir / "log.md"
        if not w_log.exists():
            w_log.write_text(f"# Wiki 变更日志\n\n- [{now_dt().strftime('%Y-%m-%d %H:%M')}] 初始化空白记忆库\n", encoding="utf-8")

        w_self = self.wiki_dir / "self.md"
        if not w_self.exists():
            w_self.write_text(
                initial_self_md.strip() + "\n"
                if initial_self_md.strip()
                else "# 关于我自己（近期目标与念想）\n\n## 这阵子想做的事\n- 过好自己的小日子，随手记录生活\n\n## 心里记挂着的小事\n- 暂无\n",
                encoding="utf-8",
            )
        w_global = self.wiki_dir / "global.md"
        if not w_global.exists():
            w_global.write_text(
                initial_global_md.strip() + "\n"
                if initial_global_md.strip()
                else "# 备忘与约定\n\n- 暂无特别约定\n",
                encoding="utf-8",
            )

    def _load_meta(self) -> None:
        if self.meta_path.exists():
            try:
                data = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._meta = data
                    return
            except Exception as e:
                logger.warning("Failed to load chat_meta.json: %s", e)
        self._meta = {
            "chats": {},
            "people_map": {},          # sender_id -> display_name
            "daily_stats": {},         # YYYY-MM-DD -> {moments_posted, last_moments_browse_ts, compiled, last_lint_date}
            "next_wake_ts": time.time() + 25 * 60,
        }
        self._save_meta_sync()

    def _save_meta_sync(self) -> None:
        self._write_json_sync(self.meta_path, self._meta)

    async def save_meta(self) -> None:
        async with self._lock:
            snapshot = json.loads(json.dumps(self._meta, ensure_ascii=False))
            await asyncio.to_thread(self._write_json_sync, self.meta_path, snapshot)

    @staticmethod
    def _write_json_sync(path: Path, data: dict[str, Any]) -> None:
        tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex[:8]}.tmp")
        payload = json.dumps(data, ensure_ascii=False, indent=2)
        try:
            tmp.write_text(payload, encoding="utf-8")
            for attempt in range(4):
                try:
                    os.replace(tmp, path)
                    return
                except PermissionError:
                    if attempt == 3:
                        raise
                    time.sleep(0.03 * (attempt + 1))
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def _load_recent_media(self) -> None:
        """Loads persistent 20-item FIFO photo/media queue; backfills from recent raw/*.jsonl if empty."""
        if self.media_queue_path.exists():
            try:
                data = json.loads(self.media_queue_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    self._recent_media = data[-20:]
                    return
            except Exception as e:
                logger.warning("Failed to load recent_media.json: %r", e)
        # Backfill from existing raw/*.jsonl chronologically
        items: list[dict[str, Any]] = []
        if self.raw_dir.exists():
            for rp in sorted(self.raw_dir.rglob("*.jsonl")):
                try:
                    for ln in rp.read_text(encoding="utf-8", errors="replace").splitlines():
                        ln = ln.strip()
                        if not ln:
                            continue
                        rec = json.loads(ln)
                        item = self._extract_media_item(rec)
                        if item:
                            items.append(item)
                except Exception:
                    continue
        self._recent_media = items[-20:]
        if self._recent_media:
            self._save_recent_media_sync()

    @staticmethod
    def _extract_media_item(rec: dict[str, Any]) -> dict[str, Any] | None:
        et = str(rec.get("event_type") or "")
        kind = str(rec.get("kind") or "")
        txt = str(rec.get("text") or "").strip()
        if et == "message" and kind == "image":
            role = str(rec.get("role") or "")
            cname = str(rec.get("chat_name") or rec.get("chat_id") or "")
            sender = str(rec.get("sender_name") or "")
            # Clean "[发了照片:...]" or "[图片：...]" wrapper
            summary = re.sub(r"^\[(?:发了照片|发了图片|图片)\s*[:：]?\s*", "", txt)
            summary = re.sub(r"\]$", "", summary).strip()
            direction = f"我发给「{cname}」" if role == "assistant" else f"「{sender or cname}」发来"
            return {
                "ts": float(rec.get("ts") or 0.0),
                "date": str(rec.get("date") or ""),
                "time": str(rec.get("time") or "")[:5],
                "direction": direction,
                "chat_id": str(rec.get("chat_id") or ""),
                "summary": summary[:90] or "一张照片",
            }
        if et == "moment_post" and txt:
            return {
                "ts": float(rec.get("ts") or 0.0),
                "date": str(rec.get("date") or ""),
                "time": str(rec.get("time") or "")[:5],
                "direction": "我发朋友圈",
                "chat_id": "",
                "summary": txt[:90],
            }
        return None

    def _save_recent_media_sync(self) -> None:
        self._write_json_sync(self.media_queue_path, self._recent_media[-20:])

    def _format_recent_media(self, *, limit: int = 5, skip_memes: bool = True, today_only: bool = False) -> str:
        if not self._recent_media:
            return ""
        td = today_str()
        filtered = [
            it for it in self._recent_media
            if not (skip_memes and str(it.get("summary") or "").startswith("表情包:"))
            and (not today_only or str(it.get("date") or "") == td)
        ]
        lines: list[str] = []
        for it in filtered[-limit:]:
            md = str(it.get("date") or "")[5:]  # MM-DD
            tm = str(it.get("time") or "")[:5]
            lines.append(f"- [{md} {tm}] {it.get('direction', '')}：{str(it.get('summary', ''))[:70]}")
        return "\n".join(lines)

    def _raw_path_for(self, dt: datetime | None = None) -> Path:
        d = dt or now_dt()
        p = self.raw_dir / d.strftime("%Y") / d.strftime("%m") / f"{d.strftime('%d')}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _hydrate_recent_short_windows(self) -> None:
        """Reloads recent ~24 turns per chat from the last 2 days of raw JSONL on restart."""
        today = now_dt()
        chats_meta = self._meta.get("chats") or {}
        for offset in (1, 0):
            d = today - timedelta(days=offset)
            rp = self.raw_dir / d.strftime("%Y") / d.strftime("%m") / f"{d.strftime('%d')}.jsonl"
            if not rp.exists():
                continue
            try:
                for line in rp.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    cid = str(rec.get("chat_id") or "")
                    if not cid or rec.get("event_type") != "message":
                        continue
                    reset_ts = float((chats_meta.get(cid) or {}).get("short_reset_ts") or 0.0)
                    if reset_ts and float(rec.get("ts") or 0.0) <= reset_ts:
                        continue
                    win = self._short_windows.setdefault(cid, [])
                    win.append(rec)
                    if len(win) > 80:
                        self._short_windows[cid] = win[-80:]
            except Exception as e:
                logger.debug("Hydrate raw %s skipped: %s", rp, e)

    def ensure_chat(self, chat_id: str, is_group: bool, name: str = "") -> dict[str, Any]:
        chats = self._meta.setdefault("chats", {})
        c = chats.get(chat_id)
        if not isinstance(c, dict):
            c = {
                "chat_id": chat_id,
                "is_group": is_group,
                "name": name or chat_id[:12],
                "members": {},
                "last_user_ts": 0.0,
                "last_bot_ts": 0.0,
                "last_proactive_ts": 0.0,
                "unanswered_proactive": 0,
                "always_voice": False,
            }
            chats[chat_id] = c
        elif name and not name.startswith("wxid_"):
            c["name"] = name
        return c

    def update_chat_members(self, chat_id: str, members: dict[str, str]) -> None:
        if not members:
            return
        c = self.ensure_chat(chat_id, is_group=True)
        c.setdefault("members", {}).update(members)
        pmap = self._meta.setdefault("people_map", {})
        for wx, nm in members.items():
            if wx and nm and not nm.startswith("wxid_"):
                pmap[wx] = nm

    def cache_image(self, chat_id: str, data_url: str) -> None:
        if chat_id and data_url:
            self._recent_images[chat_id] = (data_url, time.time())

    def get_active_image(self, chat_id: str, *, max_age_sec: float = 900.0) -> tuple[str | None, float]:
        item = self._recent_images.get(chat_id)
        if not item:
            return None, 999999.0
        data_url, ts = item
        age = time.time() - ts
        if age > max_age_sec:
            self._recent_images.pop(chat_id, None)
            return None, age
        return data_url, age

    async def append_message(
        self,
        *,
        chat_id: str,
        is_group: bool,
        role: str,
        sender_id: str,
        sender_name: str,
        text: str,
        kind: str = "text",
        proactive: bool = False,
    ) -> None:
        dt = now_dt()
        ts = time.time()
        c = self.ensure_chat(chat_id, is_group, name=(sender_name if (not is_group and role == "user") else ""))
        if sender_id and sender_id != "__self__" and sender_name and not sender_name.startswith("wxid_"):
            self._meta.setdefault("people_map", {})[sender_id] = sender_name

        if role == "user":
            c["last_user_ts"] = ts
            c["unanswered_proactive"] = 0
        else:
            c["last_bot_ts"] = ts
            if proactive:
                c["last_proactive_ts"] = ts
                c["unanswered_proactive"] = int(c.get("unanswered_proactive") or 0) + 1

        rec = {
            "event_type": "message",
            "ts": ts,
            "time": dt.strftime("%H:%M:%S"),
            "date": dt.strftime("%Y-%m-%d"),
            "chat_id": chat_id,
            "chat_name": c.get("name") or chat_id[:12],
            "is_group": is_group,
            "role": role,
            "sender_id": sender_id,
            "sender_name": sender_name,
            "kind": kind,
            "text": text,
            "proactive": proactive,
        }
        win = self._short_windows.setdefault(chat_id, [])
        win.append(rec)
        if len(win) > 80:
            self._short_windows[chat_id] = win[-80:]

        rp = self._raw_path_for(dt)
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        media_item = self._extract_media_item(rec)
        if media_item:
            self._recent_media.append(media_item)
            self._recent_media = self._recent_media[-20:]
        async with self._lock:
            await asyncio.to_thread(self._append_line_sync, rp, line)
            if media_item:
                await asyncio.to_thread(self._save_recent_media_sync)
        await self.save_meta()

    async def append_inner_thought(
        self,
        *,
        chat_id: str,
        speaker_name: str,
        mood: str,
        warmth: int | None = None,
        thought: str,
        user_said: str = "",
        bot_said: str = "",
        kind: str = "chat",
    ) -> None:
        """Appends a real-time first-person inner thought entry to inner_thoughts.jsonl."""
        dt = now_dt()
        rec: dict[str, Any] = {
            "ts": time.time(),
            "date": dt.strftime("%Y-%m-%d"),
            "time": dt.strftime("%H:%M:%S"),
            "kind": kind or "chat",
            "chat_id": chat_id,
            "speaker_name": speaker_name,
            "mood": (mood or "")[:16],
            "warmth": max(0, min(100, int(warmth))) if warmth is not None else None,
            "thought": (thought or "").strip()[:240],
            "user_said": (user_said or "").strip()[:160],
            "bot_said": (bot_said or "").strip()[:140],
        }
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        async with self._lock:
            self.inner_thoughts_path.parent.mkdir(parents=True, exist_ok=True)
            with self.inner_thoughts_path.open("a", encoding="utf-8") as f:
                f.write(line)

    def diary_path(self, date_str: str) -> Path:
        parts = (date_str or today_str()).split("-")
        if len(parts) == 3:
            return self.diary_dir / parts[0] / parts[1] / f"{parts[2]}.md"
        return self.diary_dir / f"{date_str}.md"

    def save_diary(self, date_str: str, content: str) -> Path:
        p = self.diary_path(date_str)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text((content or "").strip() + "\n", encoding="utf-8")
        return p

    def list_diaries(self, limit: int = 30) -> list[dict[str, str]]:
        if not self.diary_dir.exists():
            return []
        files = sorted(self.diary_dir.rglob("*.md"), reverse=True)
        out: list[dict[str, str]] = []
        for f in files[:limit]:
            try:
                rel = str(f.relative_to(self.diary_dir)).replace("\\", "/")
                ds = rel.replace(".md", "").replace("/", "-")
                out.append({"date": ds, "content": f.read_text(encoding="utf-8", errors="replace").strip()})
            except Exception:
                continue
        return out

    def get_recent_inner_thoughts(self, limit: int = 25) -> list[dict[str, Any]]:
        if not self.inner_thoughts_path.exists():
            return []
        out: list[dict[str, Any]] = []
        try:
            for ln in self.inner_thoughts_path.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]:
                ln = ln.strip()
                if not ln:
                    continue
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    out.append(obj)
        except Exception:
            pass
        return out

    async def append_raw_note(self, category: str, text: str, extra: dict[str, Any] | None = None) -> None:
        dt = now_dt()
        rec = {
            "event_type": category,
            "ts": time.time(),
            "time": dt.strftime("%H:%M:%S"),
            "date": dt.strftime("%Y-%m-%d"),
            "text": text,
            "extra": extra or {},
        }
        rp = self._raw_path_for(dt)
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        media_item = self._extract_media_item(rec)
        if media_item:
            self._recent_media.append(media_item)
            self._recent_media = self._recent_media[-20:]
        async with self._lock:
            await asyncio.to_thread(self._append_line_sync, rp, line)
            if media_item:
                await asyncio.to_thread(self._save_recent_media_sync)

    @staticmethod
    def _append_line_sync(path: Path, line: str) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)

    def get_short_messages(self, chat_id: str, limit: int = 44) -> list[dict[str, Any]]:
        return list((self._short_windows.get(chat_id) or [])[-limit:])

    def get_fifo_window(self, chat_id: str, *, base_size: int = 12, max_spill_buffer: int = 5) -> list[dict[str, Any]]:
        """Gapless FIFO sliding window: keeps `base_size` (12) live verbatim messages, softly holding
        up to `max_spill_buffer` spilled unsummarized messages until FIFO spillover flushes them to chats/<id>.jsonl."""
        unsummarized = self.get_unsummarized_messages(chat_id, limit=80)
        if len(unsummarized) <= base_size:
            return self.get_short_messages(chat_id, limit=base_size)
        return unsummarized[-(base_size + max_spill_buffer) :]

    def get_recent_cross_chat_awareness(self, *, exclude_chat_id: str = "", limit: int = 6) -> str:
        """Full unified human awareness across ALL chats (DM & Group), clearly labeled with source ([私聊]/[群聊])."""
        now_ts = time.time()
        cutoff = now_ts - 6 * 3600
        items: list[tuple[float, str]] = []
        for cid, msgs in self._short_windows.items():
            if cid == exclude_chat_id or not msgs:
                continue
            recent = [m for m in msgs[-10:] if float(m.get("ts") or 0.0) >= cutoff]
            if not recent:
                continue
            last_ts = float(recent[-1].get("ts") or 0.0)
            is_g = bool(recent[-1].get("is_group"))
            cname = str(recent[-1].get("chat_name") or cid[:12])
            tag = f"[群聊:{cname} (id={cid})]" if is_g else f"[私聊:{cname} (id={cid})]"
            # Very recent chats (<45m) include up to 8 turns so she remembers the actual conversation, not just the last sticker!
            take = 8 if (now_ts - last_ts) <= 2700 else 4
            snip = " / ".join(f"{m.get('sender_name')}:{str(m.get('text') or '')[:55]}" for m in recent[-take:])
            items.append((last_ts, f"- {tag} ({fmt_age(last_ts)}): {snip}"))
        items.sort(key=lambda x: x[0], reverse=True)
        if not items:
            return ""
        return "（来源已标明，如果当前有人问起别的窗口聊了啥，请如实结合这里的全貌或调用 recall_memory 查看，别只看最后一句瞎编）\n" + "\n".join(x[1] for x in items[:limit])

    # ── now.md & Dynamic Self-Scheduled Wake Clock ──

    def read_now(self) -> str:
        if self.now_path.exists():
            return self.now_path.read_text(encoding="utf-8").strip()
        return ""

    def read_today_summary(self) -> str:
        if not self.today_summary_path.exists():
            return ""
        txt = self.today_summary_path.read_text(encoding="utf-8").strip()
        if not txt:
            return ""
        # Auto-expire at midnight when date header no longer matches today
        m = re.search(r"日期[:：]\s*(\d{4}-\d{2}-\d{2})", txt)
        if m and m.group(1) != today_str():
            return ""
        return txt[:800]

    async def update_now(
        self,
        *,
        current: str,
        done_append: str = "",
        next_plan: str = "",
        next_check_minutes: int = 40,
        going_to_sleep: bool = False,
        in_scene: bool | None = None,
        scene_name: str = "",
    ) -> str:
        """Updates now.md, structured in_scene state, and next wake timestamp with thin safety clamps."""
        dt = now_dt()
        old = self.read_now()
        old_done = ""
        m_done = re.search(r"^今天已做完：(.*)$", old, flags=re.M)
        m_date = re.search(r"^更新时间：(\d{4}-\d{2}-\d{2})", old, flags=re.M)
        if m_done and m_date and m_date.group(1) == dt.strftime("%Y-%m-%d"):
            old_done = m_done.group(1).strip()
            if old_done in ("暂无", "无"):
                old_done = ""

        done_parts = [x.strip() for x in old_done.split("；") if x.strip()]
        if done_append.strip() and done_append.strip() not in done_parts:
            done_parts.append(done_append.strip()[:80])
        done_str = "；".join(done_parts[-6:]) if done_parts else "暂无"

        # Compute next wake time: thin guardrail 15..120 min daytime; sleep until ~08:05 next morning
        # Guardrail: prevent premature full-night sleep loops before 22:30
        is_late_enough_to_sleep = (dt.hour >= 23) or (dt.hour == 22 and dt.minute >= 30) or (dt.hour < 7)
        if going_to_sleep and not is_late_enough_to_sleep:
            going_to_sleep = False
        if going_to_sleep or (1 <= dt.hour < 7):
            next_dt = dt.replace(hour=8, minute=5, second=0, microsecond=0)
            if dt.hour >= 8:
                next_dt += timedelta(days=1)
            next_wake_ts = next_dt.timestamp()
            wake_label = next_dt.strftime("%m-%d %H:%M（睡醒后）")
        else:
            mins = max(15, min(120, int(next_check_minutes or 40)))
            next_dt = dt + timedelta(minutes=mins)
            # If next wake crosses into deep night (01:00-07:30), sleep until morning
            if 1 <= next_dt.hour < 7:
                next_dt = next_dt.replace(hour=8, minute=5, second=0, microsecond=0)
                wake_label = next_dt.strftime("%m-%d %H:%M（睡醒后）")
            else:
                wake_label = next_dt.strftime("%H:%M")
            next_wake_ts = next_dt.timestamp()

        # Structured in_scene state (authoritative flag for scene-mode world events)
        prev_sc = self._meta.get("scene_state") if isinstance(self._meta.get("scene_state"), dict) else {}
        if going_to_sleep:
            sc_active, sc_label = False, ""
        elif in_scene is not None:
            sc_active = bool(in_scene)
            sc_label = (scene_name or (current.strip()[:24] if sc_active else "")).strip()[:40]
        else:
            sc_active = bool(prev_sc.get("in_scene", False))
            sc_label = str(prev_sc.get("scene_name") or "")
        self._meta["scene_state"] = {
            "in_scene": sc_active,
            "scene_name": sc_label if sc_active else "",
            "updated_ts": time.time(),
        }

        scene_line = f"当前现场：进行中（{sc_label}）\n" if sc_active and sc_label else ""
        content = (
            f"更新时间：{dt.strftime('%Y-%m-%d %H:%M')}\n"
            f"此刻：{current.strip()[:120]}\n"
            f"{scene_line}"
            f"今天已做完：{done_str}\n"
            f"待会儿打算：{(next_plan or '随性看看').strip()[:120]}\n"
            f"下次看手机：{wake_label}\n"
        )
        self.now_path.write_text(content, encoding="utf-8")
        self._meta["next_wake_ts"] = next_wake_ts
        await self.save_meta()
        await self.append_raw_note("life", f"此刻：{current.strip()[:100]}" + (f"｜已完成：{done_append.strip()[:60]}" if done_append.strip() else ""))
        return content

    def is_in_active_scene(self, max_age_sec: float = 10800.0) -> tuple[bool, str]:
        """Returns (is_in_scene, scene_name) from structured update_now state (auto-expires after 3h)."""
        sc = self._meta.get("scene_state")
        if not isinstance(sc, dict) or not sc.get("in_scene"):
            return False, ""
        upd = float(sc.get("updated_ts") or 0.0)
        if upd <= 0 or (time.time() - upd) > max_age_sec:
            return False, ""
        now_md = self.read_now()
        if any(k in now_md for k in ("睡觉", "入睡", "已睡", "睡着", "关了灯")):
            return False, ""
        return True, str(sc.get("scene_name") or "")

    def get_next_wake_ts(self) -> float:
        return float(self._meta.get("next_wake_ts") or 0.0)

    async def postpone_wake_after_chat(self, min_minutes: int = 20) -> None:
        """Naturally pushes next idle wake back after an active conversation."""
        target = time.time() + min_minutes * 60
        if target > float(self._meta.get("next_wake_ts") or 0.0):
            self._meta["next_wake_ts"] = target
            await self.save_meta()

    # ── Daily Stats (pure objective facts, no hard limits) ──

    def _today_stats(self) -> dict[str, Any]:
        td = today_str()
        ds = self._meta.setdefault("daily_stats", {})
        cur = ds.setdefault(td, {"moments_posted": 0, "last_moment_ts": 0.0, "last_moments_browse_ts": 0.0, "compiled": False})
        # Prune old stats > 14 days
        if len(ds) > 14:
            for k in sorted(ds.keys())[:-14]:
                ds.pop(k, None)
        return cur

    async def record_moment_posted(self) -> None:
        st = self._today_stats()
        st["moments_posted"] = int(st.get("moments_posted") or 0) + 1
        st["last_moment_ts"] = time.time()
        await self.save_meta()

    async def record_moments_browsed(self) -> None:
        st = self._today_stats()
        st["last_moments_browse_ts"] = time.time()
        await self.save_meta()

    def is_date_compiled(self, date_str: str) -> bool:
        return bool((self._meta.get("daily_stats") or {}).get(date_str, {}).get("compiled"))

    def format_day_digest(self, date_str: str, max_chars: int = 16000) -> str:
        """Builds a compact full-day chronological transcript from raw/YYYY/MM/DD.jsonl."""
        try:
            dt = datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            return ""
        raw_p = self.root / "raw" / dt.strftime("%Y") / dt.strftime("%m") / f"{dt.strftime('%d')}.jsonl"
        if not raw_p.exists():
            return ""
        lines: list[str] = []
        for raw_ln in raw_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            raw_ln = raw_ln.strip()
            if not raw_ln:
                continue
            try:
                rec = json.loads(raw_ln)
            except Exception:
                continue
            et = str(rec.get("event_type") or "chat")
            if et == "moments_read":
                continue
            t = str(rec.get("time") or "")[:5]
            txt = re.sub(r"\s+", " ", str(rec.get("text") or "")).strip()
            if not txt:
                continue
            if et in ("chat", "message"):
                cname = str(rec.get("chat_name") or rec.get("chat_id") or "")[:12]
                sname = str(rec.get("sender_name") or ("我" if rec.get("role") == "assistant" else "对方"))
                tag = f"群:{cname}" if rec.get("is_group") else f"私聊:{cname}"
                lines.append(f"[{t}][{tag}] {sname}: {txt[:160]}")
            else:
                lines.append(f"[{t}][{et}] {txt[:160]}")
        joined = "\n".join(lines)
        if len(joined) <= max_chars:
            return joined
        # Preserve head + tail proportionally so both morning and evening stay intact
        half = max_chars // 2 - 40
        return joined[:half] + "\n...（中间常规闲聊略）...\n" + joined[-half:]

    def format_full_day_json_review(self, date_str: str, *, max_chars: int = 48000) -> str:
        """Loads the COMPLETE day's JSON records (raw JSONL + daily world_events JSON + inner_thoughts JSONL)."""
        try:
            dt = datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            return ""
        y, m, d = dt.strftime("%Y"), dt.strftime("%m"), dt.strftime("%d")
        sections: list[str] = []

        # 1. Full raw/YYYY/MM/DD.jsonl (every non-moments_read JSON entry in chronological order)
        raw_p = self.raw_dir / y / m / f"{d}.jsonl"
        raw_lines: list[str] = []
        if raw_p.exists():
            for raw_ln in raw_p.read_text(encoding="utf-8", errors="replace").splitlines():
                raw_ln = raw_ln.strip()
                if not raw_ln:
                    continue
                try:
                    rec = json.loads(raw_ln)
                except Exception:
                    continue
                if rec.get("event_type") == "moments_read":
                    continue
                t = str(rec.get("time") or "")[:5]
                et = str(rec.get("event_type") or "")
                txt = re.sub(r"\s+", " ", str(rec.get("text") or "")).strip()
                if not txt:
                    continue
                if et in ("chat", "message"):
                    cname = str(rec.get("chat_name") or rec.get("chat_id") or "")
                    who = "我" if rec.get("role") == "assistant" else str(rec.get("sender_name") or "对方")
                    scope = f"群:{cname}" if rec.get("is_group") else f"私聊:{cname}"
                    raw_lines.append(f"[{t}][{scope}] {who}: {txt}")
                else:
                    raw_lines.append(f"[{t}][{et}] {txt}")
        # 2. Daily world_events/YYYY/MM/DD.json (HIGHEST PRIORITY: never truncated out of the middle!)
        we_section = ""
        we_p = self.root.parent / "world_events" / y / m / f"{d}.json"
        if we_p.exists():
            try:
                we_data = json.loads(we_p.read_text(encoding="utf-8", errors="replace"))
                ev_lines: list[str] = []
                for ev in (we_data.get("events") or []):
                    if isinstance(ev, dict):
                        ev_txt = str(ev.get("summary") or ev.get("text") or "").strip()
                        if ev_txt:
                            line = f"- [{ev.get('time', '')}] ({ev.get('category') or ev.get('track') or ev.get('kind') or 'daily'}) {ev_txt}"
                            if ev.get("inner_thought"):
                                line += f" ｜当时心里({ev.get('inner_mood', '有感')})：{str(ev.get('inner_thought')).strip()}"
                            ev_lines.append(line)
                if ev_lines:
                    we_section = f"### 1. 当天发生的全部现实事件与当时心声（world_events/{y}/{m}/{d}.json，共 {len(ev_lines)} 条）\n" + "\n".join(ev_lines)
                    if len(we_section) > 15000:
                        we_section = we_section[:5000] + "\n...（部分较早小插曲略）...\n" + we_section[-9800:]
            except Exception:
                pass

        # 3. Same-day real-time inner monologues from inner_thoughts.jsonl (sampled evenly across whole day if long)
        it_section = ""
        if self.inner_thoughts_path.exists():
            it_lines: list[str] = []
            try:
                for ln in self.inner_thoughts_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    rec = json.loads(ln)
                    if isinstance(rec, dict) and str(rec.get("date") or "") == date_str and rec.get("kind") != "world_event":
                        t = str(rec.get("time") or "")[:5]
                        sp = str(rec.get("speaker_name") or "")
                        mood = str(rec.get("mood") or "")
                        warmth = rec.get("warmth", "")
                        th = str(rec.get("thought") or "").strip()
                        if th:
                            it_lines.append(f"- [{t}] (对{sp} · {mood} · 温度{warmth}/100) {th}")
            except Exception:
                pass
            if it_lines:
                # Keep full if short; otherwise sample evenly + always keep last 12 bedtime thoughts
                if len("\n".join(it_lines)) > 11000 and len(it_lines) > 45:
                    tail_keep = it_lines[-14:]
                    head_pool = it_lines[:-14]
                    step = max(1, len(head_pool) // 30)
                    sampled = head_pool[::step][:30] + tail_keep
                    it_section = f"### 2. 当天聊天时的实时内心独白（全天采样 {len(sampled)}/{len(it_lines)} 条）\n" + "\n".join(sampled)
                else:
                    it_section = "### 2. 当天聊天时的实时内心独白（inner_thoughts.jsonl）\n" + "\n".join(it_lines)

        # 1. Raw chat & life records get the remaining budget (preserving morning + afternoon/evening + bedtime!)
        raw_section = ""
        if raw_lines:
            raw_budget = max(12000, max_chars - len(we_section) - len(it_section) - 200)
            raw_body = "\n".join(raw_lines)
            if len(raw_body) > raw_budget:
                # 3-slice coverage: morning (22%), afternoon/evening climax (38%), late night/bedtime (40%)
                n = len(raw_lines)
                s1 = "\n".join(raw_lines[: max(1, int(n * 0.18))])[: int(raw_budget * 0.22)]
                mid_start = int(n * 0.45)
                mid_end = int(n * 0.78)
                s2 = "\n".join(raw_lines[mid_start:mid_end])[: int(raw_budget * 0.38)]
                s3 = "\n".join(raw_lines[mid_end:])[-int(raw_budget * 0.38) :]
                raw_body = f"{s1}\n...（上午部分日常略）...\n{s2}\n...（傍晚过渡略）...\n{s3}"
            raw_section = f"### 3. 全天原始消息与生活记录（raw/{y}/{m}/{d}.jsonl，共 {len(raw_lines)} 条）\n{raw_body}"

        for sec in (we_section, it_section, raw_section):
            if sec:
                sections.append(sec)

        if not sections:
            return ""
        return "\n\n".join(sections)[:max_chars]

    async def mark_date_compiled(self, date_str: str) -> None:
        self._meta.setdefault("daily_stats", {}).setdefault(date_str, {})["compiled"] = True
        await self.save_meta()

    def get_last_lint_date(self) -> str:
        return str(self._meta.get("last_lint_date") or "")

    async def mark_lint_done(self) -> None:
        self._meta["last_lint_date"] = today_str()
        await self.save_meta()

    # ── Hot-Read Context Assembly (Always fresh from local Markdown files!) ──

    @staticmethod
    def _read_text_trim(path: Path, max_chars: int = 1600) -> str:
        if not path.exists():
            return ""
        try:
            txt = path.read_text(encoding="utf-8").strip()
            return txt[:max_chars]
        except Exception:
            return ""

    # ── Per-Chat Append-Only Objective Episode Summaries (Facts Layer, Strictly Separated from Subjective Cards) ──

    def chat_summary_path(self, chat_id: str) -> Path:
        return self.chats_dir / f"{_safe_filename(chat_id)}.jsonl"

    def get_chat_summaries(self, chat_id: str, *, limit: int = 30) -> list[dict[str, Any]]:
        p = self.chat_summary_path(chat_id)
        if not p.exists():
            return []
        out: list[dict[str, Any]] = []
        try:
            for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                obj = json.loads(ln)
                if isinstance(obj, dict) and obj.get("summary"):
                    out.append(obj)
        except Exception:
            pass
        return out[-limit:] if limit > 0 else out

    def get_last_summarized_ts(self, chat_id: str) -> float:
        items = self.get_chat_summaries(chat_id, limit=5)
        if not items:
            return 0.0
        return max(float(it.get("last_msg_ts") or 0.0) for it in items)

    async def append_chat_summary(
        self,
        chat_id: str,
        *,
        chat_name: str,
        date_str: str,
        time_range: str,
        last_msg_ts: float,
        msg_count: int,
        summary: str,
    ) -> dict[str, Any]:
        rec = {
            "ts": time.time(),
            "date": date_str,
            "time_range": time_range,
            "chat_id": chat_id,
            "chat_name": chat_name,
            "last_msg_ts": float(last_msg_ts),
            "msg_count": int(msg_count),
            "summary": (summary or "").strip()[:300],
        }
        p = self.chat_summary_path(chat_id)
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        async with self._lock:
            p.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(self._append_line_sync, p, line)
        return rec

    def format_chat_summaries(
        self,
        chat_id: str,
        *,
        limit: int = 24,
        max_chars: int = 2600,
        before_ts: float = 0.0,
    ) -> str:
        items = self.get_chat_summaries(chat_id, limit=limit + 4 if before_ts > 0 else limit)
        if not items:
            return ""
        if before_ts > 0:
            items = [it for it in items if float(it.get("last_msg_ts") or 0.0) <= before_ts + 60.0]
            if limit > 0:
                items = items[-limit:]
        lines: list[str] = []
        for it in items:
            d_short = str(it.get("date") or "")[5:]  # MM-DD
            tr = str(it.get("time_range") or "")
            sm = str(it.get("summary") or "").strip()
            if sm:
                lines.append(f"- [{d_short} {tr}] {sm}")
        if not lines:
            return ""
        joined = "\n".join(lines)
        if len(joined) <= max_chars:
            return joined
        # Preserve earliest anchor summaries + most recent summaries so early facts (job, first meet) are never dropped!
        head_budget = max_chars // 3
        tail_budget = max_chars - head_budget - 40
        head_out, h_len = [], 0
        for ln in lines:
            if h_len + len(ln) + 1 > head_budget:
                break
            head_out.append(ln)
            h_len += len(ln) + 1
        tail_out, t_len = [], 0
        for ln in reversed(lines[len(head_out):]):
            if t_len + len(ln) + 1 > tail_budget:
                break
            tail_out.append(ln)
            t_len += len(ln) + 1
        tail_out.reverse()
        return "\n".join(head_out) + "\n...（中间段落已归档，可按需 recall_memory 细查）...\n" + "\n".join(tail_out)

    def get_unsummarized_messages(self, chat_id: str, *, limit: int = 80) -> list[dict[str, Any]]:
        """Returns chronological messages in `chat_id` newer than the last objective summary watermark."""
        last_ts = self.get_last_summarized_ts(chat_id)
        msgs = self.get_short_messages(chat_id, limit=limit)
        return [m for m in msgs if float(m.get("ts") or 0.0) > last_ts + 0.001]

    def resolve_person_wiki_path(self, speaker_name: str, speaker_id: str = "") -> Path:
        """Finds an existing person wiki path (matching trailing-dot variants) or returns a clean new path."""
        names = [n for n in (speaker_name, (self._meta.get("people_map") or {}).get(speaker_id), speaker_id) if n]
        if self.people_dir.exists():
            for nm in names:
                for stem in (str(nm).strip(), _safe_filename(str(nm))):
                    if not stem or "/" in stem or "\\" in stem or ".." in stem:
                        continue
                    p = self.people_dir / f"{stem}.md"
                    if p.exists():
                        return p
            norm_targets = {_safe_filename(str(nm)).lower() for nm in names if _safe_filename(str(nm))}
            for p in sorted(self.people_dir.glob("*.md")):
                if _safe_filename(p.stem).lower() in norm_targets:
                    return p
        base_nm = _safe_filename(speaker_name or speaker_id or "unknown")
        return self.people_dir / f"{base_nm}.md"

    def _match_wiki_in_dir(self, directory: Path, names: list[str], *, max_chars: int = 1200) -> str:
        if not directory.exists():
            return ""
        raw_names = [str(n or "").strip() for n in names if str(n or "").strip()]
        if not raw_names:
            return ""
        # 1. Fast exact path hits (both raw name and sanitized stem — handles nicknames with trailing dots like "xxx.")
        for nm in raw_names:
            for stem in (nm, _safe_filename(nm)):
                if not stem or "/" in stem or "\\" in stem or ".." in stem:
                    continue
                p = directory / f"{stem}.md"
                if p.exists():
                    return self._read_text_trim(p, max_chars)
        # 2. Normalized stem scan (handles files saved as "name..md" when _safe_filename stripped trailing dots)
        norm_targets = {_safe_filename(nm).lower() for nm in raw_names if _safe_filename(nm)}
        for p in sorted(directory.glob("*.md")):
            if _safe_filename(p.stem).lower() in norm_targets:
                return self._read_text_trim(p, max_chars)
        return ""

    def _find_person_wiki(self, speaker_name: str, speaker_id: str) -> str:
        names: list[str] = []
        if speaker_name:
            names.append(speaker_name)
        if speaker_id:
            mapped = (self._meta.get("people_map") or {}).get(speaker_id)
            if mapped:
                names.append(str(mapped))
            names.append(speaker_id)
        return self._match_wiki_in_dir(self.people_dir, names, max_chars=1400)

    def _find_group_wiki(self, chat_id: str, chat_name: str) -> str:
        return self._match_wiki_in_dir(self.groups_dir, [chat_name, chat_id], max_chars=1400)

    @staticmethod
    def normalize_embedded_md(text: str, *, base_level: int = 3, strip_leading_h1: bool = True) -> str:
        """Normalizes heading levels of an embedded Markdown file so it never breaks its parent heading tree."""
        raw = (text or "").strip()
        if not raw:
            return ""
        lines = raw.splitlines()
        # Drop stray empty list bullets (e.g. trailing "- ")
        lines = [ln for ln in lines if not re.match(r"^\s*[-*]\s*$", ln)]
        # Optionally strip duplicate document-level H1 (parent section already names the file)
        if strip_leading_h1:
            idx = 0
            while idx < len(lines) and not lines[idx].strip():
                idx += 1
            if idx < len(lines) and re.match(r"^#\s+\S", lines[idx]):
                lines.pop(idx)
                while idx < len(lines) and not lines[idx].strip():
                    lines.pop(idx)
        # Find shallowest ATX heading level outside fenced code blocks
        in_fence = False
        min_lvl = 7
        for ln in lines:
            if ln.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if not in_fence:
                m = re.match(r"^(#{1,6})\s+\S", ln)
                if m:
                    min_lvl = min(min_lvl, len(m.group(1)))
        if min_lvl <= 6:
            shift = base_level - min_lvl
            in_fence = False
            out_lines: list[str] = []
            for ln in lines:
                if ln.strip().startswith("```"):
                    in_fence = not in_fence
                    out_lines.append(ln)
                    continue
                if not in_fence:
                    m = re.match(r"^(#{1,6})(\s+\S.*)$", ln)
                    if m:
                        new_lvl = min(6, max(base_level, len(m.group(1)) + shift))
                        out_lines.append("#" * new_lvl + m.group(2))
                        continue
                out_lines.append(ln)
            lines = out_lines
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()

    @staticmethod
    def _format_now_bullets(now_txt: str) -> str:
        out: list[str] = []
        for ln in (now_txt or "").splitlines():
            s = ln.strip()
            if not s:
                continue
            if s.startswith("- "):
                out.append(s)
            elif "：" in s:
                k, v = s.split("：", 1)
                out.append(f"- **{k.strip()}**：{v.strip()}")
            else:
                out.append(f"- {s}")
        return "\n".join(out)

    def build_memory_context(
        self,
        *,
        chat_id: str = "",
        is_group: bool = False,
        speaker_id: str = "",
        speaker_name: str = "",
        include_today_summary: bool = True,
        compact_for_chat: bool = False,
    ) -> str:
        """Hot-reads local Markdown memory (now.md + self + global + relevant wiki + timeline INDEX) for Prompt.
        Uses strict `##` section headings (and `###`/`####` for embedded wiki subheadings) under `# 记忆与状态`."""
        dt = now_dt()
        parts: list[str] = []

        now_txt = self.read_now()
        if now_txt:
            parts.append(f"## 此刻状态（now.md）\n{self._format_now_bullets(now_txt)}")

        if include_today_summary:
            td_sum = self.read_today_summary()
            if td_sum:
                parts.append(f"## 今天稍早发生与聊过的事（today_summary.md）\n{self.normalize_embedded_md(td_sum, base_level=3)}")

        media_txt = self._format_recent_media(
            limit=2 if compact_for_chat else 8,
            skip_memes=True,
            today_only=compact_for_chat,
        )
        if media_txt:
            parts.append(f"## 今日照片记录\n{media_txt}")

        self_txt = self._read_text_trim(self.wiki_dir / "self.md", 280 if compact_for_chat else 900)
        self_norm = self.normalize_embedded_md(self_txt, base_level=3)
        if self_norm:
            parts.append(f"## 近期想法（self.md）\n{self_norm}")

        glob_txt = self._read_text_trim(self.wiki_dir / "global.md", 240 if compact_for_chat else 700)
        glob_norm = self.normalize_embedded_md(glob_txt, base_level=3)
        if glob_norm and "暂无特别约定" not in glob_norm:
            parts.append(f"## 备忘与约定（global.md）\n{glob_norm}")

        if not compact_for_chat:
            # Timeline awareness for idle/compiler/diary; active chat uses recall_memory + BM25 pre-recall on demand
            mo_idx = self._read_text_trim(self.timeline_dir / dt.strftime("%Y") / dt.strftime("%m") / "INDEX.md", 600)
            mo_norm = self.normalize_embedded_md(mo_idx, base_level=3)
            if mo_norm and "暂无历史归档" not in mo_norm:
                parts.append(f"## 近期记忆索引（可调 recall_memory 细查）\n{mo_norm}")

        # Relevant subjective person/group Wiki (current chat's objective summaries are bridged separately)
        if chat_id:
            if is_group:
                c = self.ensure_chat(chat_id, is_group=True)
                g_wiki = self._find_group_wiki(chat_id, str(c.get("name") or ""))
                g_norm = self.normalize_embedded_md(g_wiki, base_level=3)
                if g_norm:
                    parts.append(f"## 当前群聊印象档案\n{g_norm}")
                members = c.get("members") or {}
                m_profiles: list[str] = []
                for mwx, mnm in list(members.items())[:8]:
                    pw = self._find_person_wiki(str(mnm), str(mwx))
                    if pw:
                        p_norm = self.normalize_embedded_md(pw[:450], base_level=4)
                        if p_norm:
                            m_profiles.append(f"### {mnm}\n{p_norm}")
                if m_profiles:
                    parts.append("## 群里相关朋友的主观印象卡\n\n" + "\n\n".join(m_profiles))
            else:
                pw = self._find_person_wiki(speaker_name, speaker_id or chat_id)
                p_norm = self.normalize_embedded_md(pw, base_level=3)
                if p_norm:
                    parts.append(f"## 我对「{speaker_name or chat_id[:10]}」的印象档案\n{p_norm}")

        if not compact_for_chat:
            has_extra_wiki = any(self.people_dir.glob("*.md")) or any(self.groups_dir.glob("*.md"))
            if has_extra_wiki:
                w_idx = self._read_text_trim(self.wiki_dir / "index.md", 700)
                w_norm = self.normalize_embedded_md(w_idx, base_level=3)
                if w_norm:
                    parts.append(f"## 记忆目录（可调 recall_memory 查询）\n{w_norm}")

        cross = self.get_recent_cross_chat_awareness(exclude_chat_id=chat_id)
        if cross:
            parts.append(f"## 最近其他窗口聊过的事\n{cross}")

        return "\n\n".join(parts)

    def build_social_facts(self) -> str:
        """Pure objective facts for IdleAgent (zero hardcoded limits or nagging rules)."""
        now_ts = time.time()
        st = self._today_stats()
        lines = [
            f"- 今天已发朋友圈次数：{int(st.get('moments_posted') or 0)}（上次发朋友圈：{fmt_age(float(st.get('last_moment_ts') or 0.0), now_ts)}）",
            f"- 上次刷朋友圈：{fmt_age(float(st.get('last_moments_browse_ts') or 0.0), now_ts)}",
        ]
        chats = self._meta.get("chats") or {}
        if chats:
            lines.append("- 近期微信会话情况：")
            for cid, c in list(chats.items())[:12]:
                if not isinstance(c, dict):
                    continue
                tag = "群聊" if c.get("is_group") else "私聊"
                nm = str(c.get("name") or cid[:10])
                lu = fmt_age(float(c.get("last_user_ts") or 0.0), now_ts)
                lb = fmt_age(float(c.get("last_bot_ts") or 0.0), now_ts)
                lp = fmt_age(float(c.get("last_proactive_ts") or 0.0), now_ts)
                unans = int(c.get("unanswered_proactive") or 0)
                unans_note = f"，上次主动发后对方暂未回复（连续{unans}次）" if unans > 0 else ""
                lines.append(f"  - [{tag}] {nm} ({cid})：对方最后发={lu}，我最后发={lb}，上次主动发={lp}{unans_note}")
        else:
            lines.append("- 暂无近期微信会话记录")
        return "\n".join(lines)

    # ── Safe Sandboxed Recall & File Access (for Recall Tool + WikiCompilerAgent) ──

    def resolve_safe_path(self, rel_path: str) -> Path | None:
        rel = (rel_path or "").strip().lstrip("/\\")
        if not rel or ".." in Path(rel).parts:
            return None
        target = (self.root / rel).resolve()
        try:
            target.relative_to(self.root.resolve())
            return target
        except ValueError:
            return None

    def list_files(self, subdir: str = "") -> str:
        base = self.resolve_safe_path(subdir) if subdir else self.root
        if not base or not base.exists():
            return "目录不存在"
        files = sorted(str(p.relative_to(self.root)).replace("\\", "/") for p in base.rglob("*") if p.is_file())
        return "\n".join(files[:120]) if files else "（空目录）"

    def read_file(self, rel_path: str, max_chars: int = 4000) -> str:
        p = self.resolve_safe_path(rel_path)
        if not p or not p.exists() or not p.is_file():
            return f"找不到文件：{rel_path}"
        txt = p.read_text(encoding="utf-8", errors="replace")
        if len(txt) > max_chars:
            return txt[-max_chars:]
        return txt

    def write_file(self, rel_path: str, content: str) -> str:
        p = self.resolve_safe_path(rel_path)
        if not p:
            return f"非法路径：{rel_path}"
        # Protect immutable raw/ directory!
        try:
            p.relative_to(self.raw_dir.resolve())
            return "拒绝写入：raw/ 是不可变原始记录，禁止修改"
        except ValueError:
            pass
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"已写入 {rel_path} ({len(content)} 字符)"

    @staticmethod
    def _format_raw_record(rec: dict[str, Any]) -> str:
        t = str(rec.get("time") or "")[:5]
        et = str(rec.get("event_type") or "")
        txt = str(rec.get("text") or "").strip().replace("\n", " ")
        if et == "message":
            cname = str(rec.get("chat_name") or "")
            who = str(rec.get("sender_name") or ("我" if rec.get("role") == "assistant" else "对方"))
            scope = f"群:{cname}" if rec.get("is_group") else f"私聊:{cname}"
            return f"[{t}][{scope}][{who}]: {txt}"
        return f"[{t}][{et}]: {txt[:160]}"

    def _read_raw_compact(self, rp: Path, *, max_chars: int = 2800) -> str:
        if not rp.exists():
            return ""
        lines: list[str] = []
        for raw_ln in rp.read_text(encoding="utf-8", errors="replace").splitlines():
            raw_ln = raw_ln.strip()
            if not raw_ln:
                continue
            try:
                rec = json.loads(raw_ln)
            except Exception:
                continue
            if rec.get("event_type") == "moments_read":
                continue
            lines.append(self._format_raw_record(rec))
        if not lines:
            return "（当天无对话记录）"
        joined = "\n".join(lines)
        if len(joined) <= max_chars:
            return joined
        # Preserve both morning (head) and evening (tail) instead of blindly cutting off the morning
        head_budget = max_chars // 3
        tail_budget = max_chars - head_budget - 60
        head_out, h_len = [], 0
        for ln in lines:
            if h_len + len(ln) + 1 > head_budget:
                break
            head_out.append(ln)
            h_len += len(ln) + 1
        tail_out, t_len = [], 0
        for ln in reversed(lines[len(head_out):]):
            if t_len + len(ln) + 1 > tail_budget:
                break
            tail_out.append(ln)
            t_len += len(ln) + 1
        tail_out.reverse()
        omitted = max(0, len(lines) - len(head_out) - len(tail_out))
        return "\n".join(head_out) + f"\n...（中间省略 {omitted} 条，可传入关键词精确搜索）...\n" + "\n".join(tail_out)

    def _search_raw_jsonl(self, tokens: list[str], *, date_filter: str = "", max_hits: int = 10) -> list[str]:
        """Reverse-chronological full-text search across raw/YYYY/MM/DD.jsonl with ±1 turn context."""
        if not tokens or not self.raw_dir.exists():
            return []
        df = (date_filter or "").strip()
        raw_files = sorted(self.raw_dir.rglob("*.jsonl"), reverse=True)
        out: list[str] = []
        for rp in raw_files:
            rel = str(rp.relative_to(self.raw_dir)).replace("\\", "/")  # YYYY/MM/DD.jsonl
            date_str = rel.replace(".jsonl", "").replace("/", "-")
            if df and not date_str.startswith(df):
                continue
            recs: list[dict[str, Any]] = []
            for raw_ln in rp.read_text(encoding="utf-8", errors="replace").splitlines():
                raw_ln = raw_ln.strip()
                if not raw_ln:
                    continue
                try:
                    rec = json.loads(raw_ln)
                    if rec.get("event_type") != "moments_read":
                        recs.append(rec)
                except Exception:
                    continue
            if not recs:
                continue
            matched_indices: list[tuple[int, int]] = []  # (score, idx)
            for idx, rec in enumerate(recs):
                hay = f"{rec.get('chat_name', '')} {rec.get('sender_name', '')} {rec.get('text', '')}".lower()
                score = sum(1 for tok in tokens if tok in hay)
                if score > 0:
                    matched_indices.append((score, idx))
            if not matched_indices:
                continue
            # Prefer multi-token exact hits, then most recent within that day
            matched_indices.sort(key=lambda x: (x[0], x[1]), reverse=True)
            picked: list[int] = []
            for _, idx in matched_indices:
                if any(abs(idx - p) <= 2 for p in picked):
                    continue
                picked.append(idx)
                if len(picked) >= 4:
                    break
            for idx in sorted(picked):
                lo = max(0, idx - 1)
                hi = min(len(recs), idx + 2)
                snippet = "\n  ".join(self._format_raw_record(recs[i]) for i in range(lo, hi))
                out.append(f"[{date_str}]\n  {snippet}")
                if len(out) >= max_hits:
                    return out
        return out

    def auto_recall_for_turn(
        self,
        query_texts: list[str],
        *,
        chat_id: str = "",
        exclude_after_ts: float = 0.0,
        top_k: int = 5,
        max_chars: int = 1200,
    ) -> str:
        """Zero-LLM-cost (<5ms) automatic BM25 pre-recall of older memory relevant to the incoming message(s)."""
        cleaned_parts: list[str] = []
        for t in (query_texts or [])[-3:]:
            s = re.sub(r"^\[(?:语音|图片|表情包)[^\]]*\]\s*", "", str(t or "")).strip()
            if s:
                cleaned_parts.append(s)
        query = " ".join(cleaned_parts).strip()
        if len(query) < 3 or len(bm25_tokenize(query)) < 2:
            return ""
        hits = self.bm25.search(
            query,
            chat_id=chat_id,
            exclude_raw_after_ts=exclude_after_ts,
            sources={"raw", "chat_summary", "world_event", "diary", "timeline"},
            top_k=top_k,
            min_score=4.5,
        )
        if not hits:
            return ""
        lines: list[str] = []
        total = 0
        for _, doc in hits:
            ln = f"- {doc.text[:220]}"
            if total + len(ln) + 1 > max_chars:
                break
            lines.append(ln)
            total += len(ln) + 1
        return "\n".join(lines)

    def recall(self, target: str, date_filter: str = "", *, chat_id: str = "") -> str:
        """Human-style memory recall: exact path, date(YYYY-MM-DD/YYYY-MM), person/group wiki, or BM25 ranked search across all memory."""
        q = (target or "").strip()
        df = (date_filter or "").strip()
        if not q and not df:
            return self.list_files()
        if not q and df:
            q, df = df, ""

        # 1. Direct relative path (e.g., timeline/INDEX.md, wiki/people/xxx.md, raw/2026/12/13.jsonl)
        p = self.resolve_safe_path(q)
        if p and p.exists() and p.is_file():
            if p.suffix == ".jsonl":
                return f"=== {q} ===\n" + self._read_raw_compact(p, max_chars=3400)
            return self.read_file(q, max_chars=4000)

        # 2. Pure date query: YYYY-MM-DD / YYYY-MM / YYYY
        m_day = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", q)
        if m_day:
            y, mo, d = m_day.groups()
            tl = f"timeline/{y}/{mo}/{d}.md"
            raw_p = self.raw_dir / y / mo / f"{d}.jsonl"
            out = []
            if (self.root / tl).exists():
                out.append(f"=== {tl} ===\n" + self.read_file(tl, 2000))
            if raw_p.exists():
                out.append(f"=== {q} 原始对话记录 ===\n" + self._read_raw_compact(raw_p, max_chars=2600))
            return "\n\n".join(out) if out else f"没有找到 {q} 的记忆记录"

        m_mo = re.match(r"^(\d{4})-(\d{2})$", q)
        if m_mo:
            y, mo = m_mo.groups()
            mo_idx = f"timeline/{y}/{mo}/INDEX.md"
            if (self.root / mo_idx).exists():
                return f"=== {mo_idx} ===\n" + self.read_file(mo_idx, 3000)
            return f"没有找到 {q} 的月度记忆索引"

        m_yr = re.match(r"^(\d{4})$", q)
        if m_yr:
            yr_idx = f"timeline/{m_yr.group(1)}/INDEX.md"
            if (self.root / yr_idx).exists():
                return f"=== {yr_idx} ===\n" + self.read_file(yr_idx, 3000)
            return f"没有找到 {q} 的年度记忆索引"

        # 3. Person/group filename match + Okapi BM25 ranked search across raw/, chats/, timeline/, diary/, wiki/, world_events/
        q_low = q.lower()
        q_norm = _safe_filename(q).lower()
        sections: list[str] = []

        # 3a. Exact/partial Wiki filename match
        if not df:
            for f in sorted(self.wiki_dir.rglob("*.md")):
                if f.name.lower() in ("index.md", "log.md"):
                    continue
                stem_low = f.stem.lower()
                stem_norm = _safe_filename(f.stem).lower()
                if q_low in stem_low or (q_norm and q_norm in stem_norm):
                    rel = str(f.relative_to(self.root)).replace("\\", "/")
                    sections.append(f"=== 档案: {rel} ===\n" + self._read_text_trim(f, 1600))
                    if len(sections) >= 2:
                        break

        # 3b. Okapi BM25 ranked retrieval across entire white-box memory corpus
        bm25_hits = self.bm25.search(q, chat_id=chat_id, date_filter=df, top_k=10, min_score=1.8)
        if bm25_hits:
            hit_lines = [f"- (相关度 {sc:.1f}) {doc.text}" for sc, doc in bm25_hits]
            sections.append("=== BM25 全库记忆相关性命中（按相关度排序，含准确日期时间） ===\n" + "\n".join(hit_lines))
        else:
            # Fallback substring search for very short 1-char / rare literal queries
            tokens = [t.lower() for t in re.split(r"[\s,，、/]+", q) if t.strip()]
            raw_hits = self._search_raw_jsonl(tokens, date_filter=df, max_hits=6)
            if raw_hits:
                sections.append("=== 原始聊天记录命中 ===\n" + "\n".join(raw_hits))

        if sections:
            result = "\n\n".join(sections)
            return result[:4400]

        return f"没在记忆库里搜到关于「{q}」的记录。你可以换个更短的关键词，或查看目录：\n" + self.list_files("timeline")
