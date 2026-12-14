"""Always-on WeChat Moments Awareness Context + Lightweight New-Comment Watcher.

- WeChatMomentsContext: 0 LLM cost; refreshes local WCF gateway every 3 min so she always knows
  her own recent Moments (with sns_id, likes, comments) and friends' recent non-ad Moments.
- MomentNotificationWatcher: 0 LLM cost polling every 75s; when a friend leaves a new comment on
  one of her own Moments, wakes a lightweight MomentReplyAgent so she can naturally comment back
  via `interact_moment` (and/or follow up in DM via `reach_out`).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any

from agents import Agent, ModelSettings, Runner

logger = logging.getLogger("wechat_agent.context.moments")
_AD_KWS = ("广告", "三角洲行动", "免费领取", "限时福利", "点击查看", "立即下载", "手游")


def _fmt_row(r: dict[str, Any]) -> str:
    sid = str(r.get("sns_id") or r.get("id") or "").strip()
    who = "你自己" if r.get("is_self") else str(r.get("nickname") or r.get("author") or r.get("username") or "好友")
    ct = str(r.get("content") or r.get("text") or "").strip()[:90]
    mc = int(r.get("media_count") or 0) or (len(r.get("images") or []) if isinstance(r.get("images"), list) else 0)
    prefix = f"[sns_id={sid}] " if sid else ""
    s = f"{prefix}{who}: 「{ct}」" + (f"({mc}图)" if mc else "")
    likes = [
        str(lk.get("nickname") or lk.get("username") or lk).strip()
        for lk in (r.get("likes") or [])
        if (isinstance(lk, dict) and (lk.get("nickname") or lk.get("username"))) or isinstance(lk, str)
    ][:6]
    if likes:
        s += f" | 赞:{'、'.join(likes)}"
    cmts = []
    for cm in (r.get("comments") or [])[-5:]:
        if not isinstance(cm, dict):
            continue
        c_txt = str(cm.get("content") or cm.get("text") or "").strip()[:60]
        if c_txt:
            c_au = str(cm.get("nickname") or cm.get("username") or "好友").strip()
            cmts.append(f"{c_au}:「{c_txt}」")
    if cmts:
        s += " | 评论:" + "; ".join(cmts)
    return s


class WeChatMomentsContext:
    name = "wechat_moments"

    def __init__(self, channel: Any, *, refresh_sec: float = 180.0) -> None:
        self.channel = channel
        self.refresh_sec = refresh_sec
        self._last_ts: float = 0.0
        self._cached_text: str = ""

    def invalidate(self) -> None:
        self._last_ts = 0.0

    async def refresh(self) -> str:
        if not self.channel or not hasattr(self.channel, "get_moments"):
            return ""
        rows, err = await self.channel.get_moments(limit=15)
        self._last_ts = time.time()
        if err or not rows:
            return self._cached_text

        self_posts: list[str] = []
        friend_posts: list[str] = []
        for r in rows:
            au = str(r.get("nickname") or r.get("author") or "")
            ct = str(r.get("content") or r.get("text") or "").strip()
            if not ct or any(k in ct or k in au for k in _AD_KWS):
                continue
            formatted = _fmt_row(r)
            if r.get("is_self") or (self.channel.self_id and str(r.get("author") or r.get("username") or "") == self.channel.self_id):
                self_posts.append(formatted)
            else:
                friend_posts.append(formatted)

        blocks: list[str] = []
        if self_posts:
            blocks.append("你最近自己发过的朋友圈（含 sns_id、点赞与评论）：\n" + "\n".join(f"- {x}" for x in self_posts[:4]))
        if friend_posts:
            blocks.append("好友最近发的朋友圈（含 sns_id）：\n" + "\n".join(f"- {x}" for x in friend_posts[:5]))
        self._cached_text = "\n".join(blocks)
        if self_posts or friend_posts:
            logger.info("Moments context refreshed: %d self posts, %d friend posts", len(self_posts), len(friend_posts))
        return self._cached_text

    async def get_text(self, env: dict[str, Any]) -> str:
        if (time.time() - self._last_ts) > self.refresh_sec:
            await self.refresh()
        return self._cached_text


class MomentNotificationWatcher:
    """Watches for new friend comments on self Moments and lets her naturally reply."""

    def __init__(
        self,
        *,
        engine: Any,
        channel: Any,
        moments_ctx: WeChatMomentsContext | None,
        state_path: Path,
        poll_interval_sec: float = 75.0,
    ) -> None:
        self.engine = engine
        self.channel = channel
        self.moments_ctx = moments_ctx
        self.state_path = state_path
        self.poll_interval_sec = max(30.0, float(poll_interval_sec))
        self._stop = asyncio.Event()
        self._seen_keys: set[str] = set()
        self._initialized = False
        self._load_state()

    def _load_state(self) -> None:
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                self._seen_keys = set(data.get("seen_comments") or [])
                self._initialized = True
            except Exception:
                self._seen_keys = set()

    def _save_state(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            # Keep last 400 keys bounded
            items = list(self._seen_keys)[-400:]
            self.state_path.write_text(
                json.dumps({"seen_comments": items}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as e:
            logger.debug("Failed saving seen_moment_events.json: %r", e)

    @staticmethod
    def _comment_key(sns_id: str, cm: dict[str, Any]) -> str:
        u = str(cm.get("username") or cm.get("nickname") or "").strip()
        ts = str(cm.get("timestamp") or "")
        ct = str(cm.get("content") or cm.get("text") or "").strip()[:24]
        return f"{sns_id}|{u}|{ts}|{ct}"

    def stop(self) -> None:
        self._stop.set()

    async def run_forever(self) -> None:
        # Short initial delay so WS connects and self_id populates
        try:
            await asyncio.wait_for(self._stop.wait(), timeout=12.0)
            return
        except asyncio.TimeoutError:
            pass
        logger.info("MomentNotificationWatcher started (poll=%ds).", int(self.poll_interval_sec))
        while not self._stop.is_set():
            try:
                await self._poll_once()
            except Exception as e:
                logger.warning("MomentNotificationWatcher poll error: %r", e)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.poll_interval_sec)
            except asyncio.TimeoutError:
                pass

    async def _poll_once(self) -> None:
        if not self.channel or not hasattr(self.channel, "get_moments"):
            return
        rows, err = await self.channel.get_moments(limit=10)
        if err or not rows:
            return
        self_id = str(getattr(self.channel, "self_id", "") or "")
        now_ts = time.time()

        # First-boot baseline: seed comments older than 40 min as already seen so we never spam history,
        # while still catching any fresh comment left right before boot.
        if not self._initialized:
            for r in rows:
                sid = str(r.get("sns_id") or r.get("id") or "").strip()
                if not sid:
                    continue
                for cm in (r.get("comments") or []):
                    if not isinstance(cm, dict):
                        continue
                    cts = float(cm.get("timestamp") or 0)
                    if cts <= 0 or (now_ts - cts) > 2400.0:
                        self._seen_keys.add(self._comment_key(sid, cm))
            self._initialized = True
            self._save_state()

        pending: list[tuple[dict[str, Any], dict[str, Any], str]] = []
        for r in rows:
            sid = str(r.get("sns_id") or r.get("id") or "").strip()
            if not sid:
                continue
            is_self = bool(r.get("is_self")) or (self_id and str(r.get("author") or "") == self_id)
            if not is_self:
                continue
            for cm in (r.get("comments") or []):
                if not isinstance(cm, dict):
                    continue
                c_user = str(cm.get("username") or "").strip()
                c_txt = str(cm.get("content") or cm.get("text") or "").strip()
                if not c_txt:
                    continue
                if self_id and c_user == self_id:
                    continue
                key = self._comment_key(sid, cm)
                if key in self._seen_keys:
                    continue
                # Skip stale comments older than 4 hours
                cts = float(cm.get("timestamp") or 0)
                if cts > 0 and (now_ts - cts) > 14400.0:
                    self._seen_keys.add(key)
                    self._save_state()
                    continue
                pending.append((r, cm, key))

        # Group multiple unseen comments from the same (post, commenter) into ONE notification
        grouped: dict[tuple[str, str], tuple[dict[str, Any], list[dict[str, Any]], list[str]]] = {}
        for post_row, cm, key in pending:
            sid = str(post_row.get("sns_id") or post_row.get("id") or "").strip()
            c_user = str(cm.get("username") or "").strip()
            if c_user and self.engine.is_chat_busy(c_user, quiet_sec=25.0):
                continue
            gk = (sid, c_user or str(cm.get("nickname") or ""))
            if gk not in grouped:
                grouped[gk] = (post_row, [], [])
            grouped[gk][1].append(cm)
            grouped[gk][2].append(key)

        for post_row, cms, keys in grouped.values():
            for k in keys:
                self._seen_keys.add(k)
            self._save_state()
            await self._handle_new_comments(post_row, cms)

    async def _handle_new_comments(self, post_row: dict[str, Any], cms: list[dict[str, Any]]) -> None:
        if not cms:
            return
        cm0 = cms[-1]
        sid = str(post_row.get("sns_id") or post_row.get("id") or "").strip()
        post_txt = str(post_row.get("content") or "").strip()[:100]
        c_user = str(cm0.get("username") or "").strip()
        c_nick = str(cm0.get("nickname") or c_user or "好友").strip()
        new_lines = [str(c.get("content") or c.get("text") or "").strip() for c in cms if str(c.get("content") or c.get("text") or "").strip()]
        c_txt = "；".join(new_lines)

        # Build full recent comment thread so she can tell whether commenter is talking to her or another friend
        all_cms = [c for c in (post_row.get("comments") or []) if isinstance(c, dict)][-10:]
        thread_lines = []
        for c in all_cms:
            nm = str(c.get("nickname") or c.get("username") or "好友").strip()
            ct = str(c.get("content") or c.get("text") or "").strip()[:80]
            if ct:
                thread_lines.append(f"- {nm}：{ct}")
        thread_txt = "\n".join(thread_lines) if thread_lines else "（仅此一条评论）"

        # Recent DM context with this commenter to avoid repeating or colliding with just-sent messages
        dm_msgs = self.engine.mem.get_short_messages(c_user, limit=6) if c_user else []
        recent_dm = (
            "\n".join(f"[{m.get('time', '')}] {m.get('sender_name', '')}: {str(m.get('text', ''))[:80]}" for m in dm_msgs)
            if dm_msgs
            else "（近期无私聊）"
        )

        logger.info("Detected %d new Moment comment(s) on sns_id=%s from %s: %s", len(cms), sid, c_nick, c_txt[:60])
        await self.engine.mem.append_raw_note(
            "moment_comment_in",
            f"「{c_nick}」评论了我的朋友圈「{post_txt[:40]}」：「{c_txt}」",
        )

        env = {
            "scope": "idle",
            "engine": self.engine,
            "channel": self.channel,
            "memory": self.engine.mem,
            "llm": self.engine.llm,
            "voice_provider": self.engine.voice_provider,
            "chat_id": c_user,
            "is_group": False,
            "speaker_id": c_user,
            "speaker_name": c_nick,
        }
        live_ctx = await self.engine.gather_contexts(env)
        mem_ctx = self.engine.mem.build_memory_context(
            chat_id=c_user, is_group=False, speaker_id=c_user, speaker_name=c_nick
        )
        bg_txt = self.engine.build_static_prefix()

        all_tools = self.engine._build_kernel_tools(
            scope="idle", env=env, collected_attachments=[], flags={}
        )
        tools = [t for t in all_tools if t.name in ("interact_moment", "reach_out", "recall_memory")]

        instructions = self.engine.prompts.render(
            "moments_reply.instructions",
            bg_txt=bg_txt,
            live_ctx=live_ctx,
            mem_ctx=mem_ctx,
            c_nick=c_nick,
            sid=sid,
            post_txt=post_txt,
            c_txt=c_txt,
            thread_txt=thread_txt,
            recent_dm=recent_dm,
        )
        agent = Agent(
            name="MomentReplyAgent",
            instructions=instructions,
            model=self.engine.llm.chat_model(),
            model_settings=ModelSettings(temperature=0.78, top_p=0.88, max_tokens=800),
            tools=tools,
        )
        try:
            res = await Runner.run(agent, self.engine.prompts.render("moments_reply.user_prompt", c_nick=c_nick), max_turns=4)
            logger.info("[MomentReply] %s -> %s", c_nick, str(res.final_output or "").strip()[:100])
            if self.moments_ctx:
                self.moments_ctx.invalidate()
        except Exception as e:
            logger.warning("[MomentReply] failed: %r", e)
