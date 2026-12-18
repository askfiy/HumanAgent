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
            c_to = str(cm.get("reply_to_nickname") or cm.get("ref_nickname") or "").strip()
            c_id = str(cm.get("comment_id") or "").strip()
            cid_tag = f"[cid={c_id}]" if c_id and c_id != "0" else ""
            cmts.append(f"{cid_tag}{c_au}{('回复' + c_to) if c_to else ''}:「{c_txt}」")
    if cmts:
        s += " | 评论:" + "; ".join(cmts)
    return s


class WeChatMomentsContext:
    name = "wechat_moments"
    scopes = ("idle",)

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
            blocks.append("## 你最近自己发过的朋友圈（含 sns_id、点赞与评论）\n" + "\n".join(f"- {x}" for x in self_posts[:4]))
        if friend_posts:
            blocks.append("## 好友最近发的朋友圈（含 sns_id）\n" + "\n".join(f"- {x}" for x in friend_posts[:5]))
        self._cached_text = "\n\n".join(blocks)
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
        self._seen_friend_posts: set[str] = set()
        self._initialized = False
        self._friend_posts_initialized = False
        self._load_state()

    def _load_state(self) -> None:
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                self._seen_keys = set(data.get("seen_comments") or [])
                self._initialized = True
                if "seen_friend_posts" in data:
                    self._seen_friend_posts = set(data.get("seen_friend_posts") or [])
                    self._friend_posts_initialized = True
            except Exception:
                self._seen_keys = set()
                self._seen_friend_posts = set()

    def _save_state(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            # Keep last 400 keys bounded
            items = list(self._seen_keys)[-400:]
            fp_items = list(self._seen_friend_posts)[-400:]
            self.state_path.write_text(
                json.dumps(
                    {"seen_comments": items, "seen_friend_posts": fp_items},
                    ensure_ascii=False,
                    indent=2,
                ),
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

        # ── Watch friends' newly published Moments (like / comment naturally) ──
        if not self._friend_posts_initialized:
            for r in rows:
                sid = str(r.get("sns_id") or r.get("id") or "").strip()
                if not sid:
                    continue
                is_self = bool(r.get("is_self")) or (self_id and str(r.get("author") or "") == self_id)
                if not is_self:
                    self._seen_friend_posts.add(sid)
            self._friend_posts_initialized = True
            self._save_state()
            return

        for r in rows:
            sid = str(r.get("sns_id") or r.get("id") or "").strip()
            if not sid or sid in self._seen_friend_posts:
                continue
            is_self = bool(r.get("is_self")) or (self_id and str(r.get("author") or "") == self_id)
            if is_self:
                continue
            au_id = str(r.get("author") or r.get("username") or "").strip()
            au_nick = str(r.get("nickname") or au_id or "好友").strip()
            ct = str(r.get("content") or r.get("text") or "").strip()
            mc = int(r.get("media_count") or 0)
            if (not ct and mc <= 0) or any(k in ct or k in au_nick for k in _AD_KWS):
                self._seen_friend_posts.add(sid)
                self._save_state()
                continue
            pts = float(r.get("timestamp") or 0)
            if pts > 0 and (now_ts - pts) > 21600.0:
                self._seen_friend_posts.add(sid)
                self._save_state()
                continue
            already_liked = bool(r.get("raw_like_flag")) or any(
                self_id and str(lk.get("username") or "") == self_id
                for lk in (r.get("likes") or [])
                if isinstance(lk, dict)
            )
            already_commented = any(
                self_id and str(cm.get("username") or "") == self_id
                for cm in (r.get("comments") or [])
                if isinstance(cm, dict)
            )
            if already_liked or already_commented:
                self._seen_friend_posts.add(sid)
                self._save_state()
                continue
            if au_id and self.engine.is_chat_busy(au_id, quiet_sec=20.0):
                continue
            self._seen_friend_posts.add(sid)
            self._save_state()
            await self._handle_new_friend_post(r)
            break  # At most 1 new friend post per poll to keep pace natural

    async def _handle_new_comments(self, post_row: dict[str, Any], cms: list[dict[str, Any]]) -> None:
        if not cms:
            return
        cm0 = cms[-1]
        sid = str(post_row.get("sns_id") or post_row.get("id") or "").strip()
        post_txt = str(post_row.get("content") or "").strip()[:100]
        c_user = str(cm0.get("username") or "").strip()
        c_nick = str(cm0.get("nickname") or c_user or "好友").strip()
        reply_cid = str(cm0.get("comment_id") or "").strip()
        if reply_cid == "0":
            reply_cid = ""
        new_lines = [str(c.get("content") or c.get("text") or "").strip() for c in cms if str(c.get("content") or c.get("text") or "").strip()]
        c_txt = "；".join(new_lines)

        # Build full recent comment thread so she can tell whether commenter is talking to her or another friend
        all_cms = [c for c in (post_row.get("comments") or []) if isinstance(c, dict)][-10:]
        thread_lines = []
        for c in all_cms:
            nm = str(c.get("nickname") or c.get("username") or "好友").strip()
            r_to = str(c.get("reply_to_nickname") or "").strip()
            c_id = str(c.get("comment_id") or "").strip()
            cid_tag = f"[cid={c_id}] " if c_id and c_id != "0" else ""
            ct = str(c.get("content") or c.get("text") or "").strip()[:80]
            if ct:
                thread_lines.append(f"- {cid_tag}{nm}{(' 回复 ' + r_to) if r_to else ''}：{ct}")
        thread_txt = "\n".join(thread_lines) if thread_lines else "（仅此一条评论）"

        # Recent DM context with this commenter to avoid repeating or colliding with just-sent messages
        dm_msgs = self.engine.mem.get_short_messages(c_user, limit=6) if c_user else []
        recent_dm = (
            "\n".join(f"[{m.get('time', '')}] {m.get('sender_name', '')}: {str(m.get('text', ''))[:80]}" for m in dm_msgs)
            if dm_msgs
            else "（近期无私聊）"
        )

        logger.info("Detected %d new Moment comment(s) on sns_id=%s (cid=%s) from %s: %s", len(cms), sid, reply_cid or "-", c_nick, c_txt[:60])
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
            reply_cid=reply_cid,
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

    async def _handle_new_friend_post(self, post_row: dict[str, Any]) -> None:
        sid = str(post_row.get("sns_id") or post_row.get("id") or "").strip()
        au_id = str(post_row.get("author") or post_row.get("username") or "").strip()
        au_nick = str(post_row.get("nickname") or au_id or "好友").strip()
        post_txt = str(post_row.get("content") or post_row.get("text") or "").strip()[:160]
        mc = int(post_row.get("media_count") or 0)
        media_hint = f"（配了{mc}张图/视频）" if mc else ""

        likes = [
            str(lk.get("nickname") or lk.get("username") or "").strip()
            for lk in (post_row.get("likes") or [])
            if isinstance(lk, dict) and (lk.get("nickname") or lk.get("username"))
        ][:8]
        likes_txt = "、".join(likes) if likes else "暂无"

        all_cms = [c for c in (post_row.get("comments") or []) if isinstance(c, dict)][-8:]
        thread_lines = []
        for c in all_cms:
            nm = str(c.get("nickname") or c.get("username") or "好友").strip()
            r_to = str(c.get("reply_to_nickname") or "").strip()
            c_id = str(c.get("comment_id") or "").strip()
            cid_tag = f"[cid={c_id}] " if c_id and c_id != "0" else ""
            ct = str(c.get("content") or c.get("text") or "").strip()[:80]
            if ct:
                thread_lines.append(f"- {cid_tag}{nm}{(' 回复 ' + r_to) if r_to else ''}：{ct}")
        thread_txt = "\n".join(thread_lines) if thread_lines else "（暂无评论）"

        dm_msgs = self.engine.mem.get_short_messages(au_id, limit=6) if au_id else []
        recent_dm = (
            "\n".join(f"[{m.get('time', '')}] {m.get('sender_name', '')}: {str(m.get('text', ''))[:80]}" for m in dm_msgs)
            if dm_msgs
            else "（近期无私聊）"
        )

        logger.info("Detected new friend Moment sns_id=%s from %s: %s", sid, au_nick, (post_txt or media_hint)[:60])
        await self.engine.mem.append_raw_note(
            "friend_moment_seen",
            f"刷到「{au_nick}」刚发的朋友圈：「{post_txt[:60]}」{media_hint}",
        )

        env = {
            "scope": "idle",
            "engine": self.engine,
            "channel": self.channel,
            "memory": self.engine.mem,
            "llm": self.engine.llm,
            "voice_provider": self.engine.voice_provider,
            "chat_id": au_id,
            "is_group": False,
            "speaker_id": au_id,
            "speaker_name": au_nick,
        }
        live_ctx = await self.engine.gather_contexts(env)
        mem_ctx = self.engine.mem.build_memory_context(
            chat_id=au_id, is_group=False, speaker_id=au_id, speaker_name=au_nick
        )
        bg_txt = self.engine.build_static_prefix()

        all_tools = self.engine._build_kernel_tools(
            scope="idle", env=env, collected_attachments=[], flags={}
        )
        tools = [t for t in all_tools if t.name in ("interact_moment", "reach_out", "recall_memory")]

        instructions = self.engine.prompts.render(
            "moments_friend_post.instructions",
            bg_txt=bg_txt,
            live_ctx=live_ctx,
            mem_ctx=mem_ctx,
            au_nick=au_nick,
            sid=sid,
            post_txt=post_txt or "（无文字，纯配图）",
            media_hint=media_hint,
            likes_txt=likes_txt,
            thread_txt=thread_txt,
            recent_dm=recent_dm,
        )
        agent = Agent(
            name="FriendMomentAgent",
            instructions=instructions,
            model=self.engine.llm.chat_model(),
            model_settings=ModelSettings(temperature=0.78, top_p=0.88, max_tokens=700),
            tools=tools,
        )
        try:
            res = await Runner.run(
                agent,
                self.engine.prompts.render("moments_friend_post.user_prompt", au_nick=au_nick),
                max_turns=4,
            )
            logger.info("[FriendMoment] %s -> %s", au_nick, str(res.final_output or "").strip()[:100])
            if self.moments_ctx:
                self.moments_ctx.invalidate()
        except Exception as e:
            logger.warning("[FriendMoment] failed: %r", e)
