"""WeChat WCF V4 Channel Adapter implementing ChannelProtocol (connects to local port 18080)."""
from __future__ import annotations

import asyncio
import base64
import html
import json
import logging
import re
import time
from typing import Any, Awaitable, Callable

import httpx
import websockets

from core.protocols import InboundEvent

logger = logging.getLogger("wechat_agent.channel.wechat")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36"


async def _fetch_link_summary(url: str) -> str:
    u = (url or "").strip()
    if not u.startswith(("http://", "https://")):
        return ""
    try:
        async with httpx.AsyncClient(timeout=6.0, follow_redirects=True, headers={"User-Agent": UA}) as c:
            r = await c.get(u)
            if r.status_code != 200 or "text/html" not in str(r.headers.get("content-type", "")).lower():
                return ""
            page = r.text[:120000]
        m_og = re.search(
            r'<meta[^>]+(?:property|name)=["\'](?:og:description|description)["\'][^>]+content=["\']([^"\']+)["\']',
            page,
            flags=re.I,
        )
        desc = html.unescape(m_og.group(1)).strip() if m_og else ""
        m_body = re.search(r'id=["\']js_content["\'][^>]*>(.*?)</div>', page, flags=re.I | re.S)
        body = ""
        if m_body:
            body = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", m_body.group(1)))).strip()[:180]
        return (body or desc)[:180]
    except Exception:
        return ""


class WeChatV4Channel:
    name = "wechat_v4"

    def __init__(
        self,
        *,
        gateway_url: str = "http://127.0.0.1:18080",
        ws_url: str = "ws://127.0.0.1:18080/ws",
        group_watch_interval_sec: int = 12,
    ) -> None:
        self.gateway_url = gateway_url.rstrip("/")
        self.ws_url = ws_url
        self.group_watch_interval_sec = max(5, int(group_watch_interval_sec))
        self.self_id: str = ""
        self._stop = asyncio.Event()
        self._seen_groups: dict[str, set[str]] = {}
        self._on_event: Callable[[InboundEvent], Awaitable[None]] | None = None
        self._watch_task: asyncio.Task[Any] | None = None

    async def status(self) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=6.0) as c:
                r = await c.get(f"{self.gateway_url}/api/status")
                if r.status_code == 200:
                    j = r.json() or {}
                    if j.get("self_wxid"):
                        self.self_id = str(j["self_wxid"])
                    return j
        except Exception as e:
            logger.warning("WCF status check failed: %r", e)
        return {}

    async def stop(self) -> None:
        self._stop.set()
        if self._watch_task and not self._watch_task.done():
            self._watch_task.cancel()

    async def start(self, on_event: Callable[[InboundEvent], Awaitable[None]]) -> None:
        self._on_event = on_event
        st = await self.status()
        logger.info("WeChat V4 startup status: login=%s self=%s", st.get("is_login"), self.self_id)
        await self._enable_auto_accept_friends()
        self._watch_task = asyncio.create_task(self._group_member_watcher())

        while not self._stop.is_set():
            try:
                logger.info("Connecting to WeChat V4 WebSocket: %s", self.ws_url)
                async with websockets.connect(self.ws_url, ping_interval=25, ping_timeout=20, max_size=20_000_000) as ws:
                    logger.info("Connected to WeChat V4 WebSocket! WeChatAgent is live.")
                    async for raw_msg in ws:
                        if self._stop.is_set():
                            break
                        try:
                            data = json.loads(raw_msg)
                        except Exception:
                            continue
                        if isinstance(data, dict):
                            asyncio.create_task(self._dispatch_raw(data))
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("WeChat WS disconnected (%r), reconnecting in 3s...", e)
                await asyncio.sleep(3.0)

    async def _enable_auto_accept_friends(self) -> None:
        try:
            async with httpx.AsyncClient(timeout=8.0) as c:
                await c.post(f"{self.gateway_url}/api/friend_auto_accept", json={"enabled": True})
        except Exception:
            pass

    async def _group_member_watcher(self) -> None:
        """Polls active group rooms so brand-new joiners are welcomed even when WeChat suppresses type=10000."""
        while not self._stop.is_set():
            await asyncio.sleep(self.group_watch_interval_sec)
            for room_id in list(self._seen_groups.keys()):
                members = await self.get_room_members(room_id)
                if not members:
                    continue
                prev = self._seen_groups.get(room_id) or set()
                cur = set(members.keys())
                joined = [wx for wx in (cur - prev) if wx and wx != self.self_id]
                self._seen_groups[room_id] = cur
                if prev and joined and self._on_event:
                    for jwx in joined:
                        jname = str(members.get(jwx) or jwx[-6:])
                        ev = InboundEvent(
                            channel=self.name,
                            chat_id=room_id,
                            is_group=True,
                            sender_id=jwx,
                            sender_name=jname,
                            kind="group_join",
                            text=f"[群通知] 「{jname}」刚刚加入了群聊",
                            is_at_bot=True,
                            ts=time.time(),
                        )
                        await self._on_event(ev)

    async def _dispatch_raw(self, ev: dict[str, Any]) -> None:
        if not self._on_event:
            return
        if ev.get("event") not in (None, "message"):
            return
        if ev.get("from_self"):
            return
        sender = str(ev.get("sender") or "")
        if self.self_id and sender == self.self_id:
            return
        is_group = bool(ev.get("is_group"))
        chat_id = str(ev.get("roomid") if is_group else sender).strip()
        if not chat_id:
            return
        if is_group and chat_id not in self._seen_groups:
            members = await self.get_room_members(chat_id)
            self._seen_groups[chat_id] = set(members.keys()) if members else set()

        sname = str(ev.get("sender_name") or sender[-6:] or "朋友")
        mtype = int(ev.get("type") or 1)
        raw = str(ev.get("content") or "").strip()
        is_at = bool(ev.get("is_at"))

        kind: Any = "text"
        text_val = raw
        media_b64: str | None = None

        if mtype == 34:
            kind = "voice"
            m = re.search(r'audio_b64="([^"]+)"', raw)
            media_b64 = m.group(1) if m else None
            text_val = "[语音消息]"
        elif mtype == 3:
            kind = "image"
            m = re.search(r"<img_b64>(.*?)</img_b64>", raw, re.S)
            media_b64 = m.group(1).strip() if m else None
            text_val = "[图片]"
        elif mtype == 47:
            kind = "sticker"
            text_val = "[发来一个动画表情包]"
        elif mtype == 49:
            kind = "link"
            text_val = await self._parse_appmsg_xml(raw)
        elif mtype in (10000, 10002):
            kind = "group_join" if any(k in raw for k in ("加入群聊", "邀请", "扫码加入")) else "system"
            text_val = f"[群通知] {raw}"
        elif mtype != 1:
            return

        inbound = InboundEvent(
            channel=self.name,
            chat_id=chat_id,
            is_group=is_group,
            sender_id=sender,
            sender_name=sname,
            kind=kind,
            text=text_val,
            raw_media_b64=media_b64,
            is_at_bot=is_at,
            ts=time.time(),
        )
        await self._on_event(inbound)

    async def _parse_appmsg_xml(self, raw: str) -> str:
        if not raw.lstrip().startswith("<"):
            return raw

        def _tag(tag: str, src: str = raw) -> str:
            m = re.search(rf"<{tag}>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</{tag}>", src, re.S)
            return re.sub(r"<[^>]+>", "", m.group(1)).strip() if m else ""

        app_type = _tag("type")
        title = _tag("title")

        # 1. Quote / Reply (<refermsg> or <type>57</type>)
        m_ref_blk = re.search(r"<refermsg>(.*?)</refermsg>", raw, re.S)
        if title and m_ref_blk:
            ref_blk = m_ref_blk.group(1)
            ref_name = _tag("displayname", ref_blk)
            ref_type = _tag("type", ref_blk)
            q_txt = _tag("content", ref_blk)
            if not q_txt:
                if ref_type == "3":
                    q_txt = "[图片]"
                elif ref_type == "34":
                    q_txt = "[语音]"
                elif ref_type == "47":
                    q_txt = "[动画表情]"
            q_txt = q_txt[:160]
            who = f" {ref_name}" if ref_name else ""
            return f"（引用{who}：「{q_txt}」）{title}"

        # 2. Forwarded chat history (<type>19</type>) — preserve full conversation lines
        if app_type == "19" or "<recorditem>" in raw:
            des_full = _tag("des")[:1200]
            hdr = title or "聊天记录"
            return f"[转发{hdr}]\n{des_full}" if des_full else f"[转发{hdr}]"

        # 3. Shared link / card
        if title:
            des = _tag("des")[:160]
            url = _tag("url").replace("&amp;", "&")
            extra = ""
            if url and len(des) < 35:
                fetched = await _fetch_link_summary(url)
                if fetched and fetched not in des:
                    extra = fetched
            detail = "；".join(x for x in (des, extra) if x)[:240]
            return f"[分享卡片] 标题「{title[:90]}」" + (f"｜内容摘要：{detail}" if detail else "")
        return "[收到一条卡片/文件消息]"

    # ── Outbound ChannelProtocol Primitives ──

    async def send_text(self, chat_id: str, text: str, *, at_ids: list[str] | None = None) -> bool:
        txt = (text or "").strip()
        if not txt:
            return False
        aters = ",".join(x for x in (at_ids or []) if x)
        try:
            async with httpx.AsyncClient(timeout=15.0) as c:
                r = await c.post(f"{self.gateway_url}/api/send", json={"receiver": chat_id, "msg": txt, "aters": aters})
                ok = r.status_code == 200 and (r.json().get("status") == 0)
                logger.info("Sent text -> %s (ok=%s): %s", chat_id[:14], ok, txt[:70])
                return ok
        except Exception as e:
            logger.warning("send_text failed: %r", e)
            return False

    async def send_image(self, chat_id: str, image_b64: str) -> bool:
        if not image_b64:
            return False
        clean_b64 = image_b64.split(",", 1)[1] if image_b64.startswith("data:") and "," in image_b64 else image_b64
        try:
            async with httpx.AsyncClient(timeout=25.0) as c:
                r = await c.post(f"{self.gateway_url}/api/send_image", json={"receiver": chat_id, "base64": clean_b64})
                ok = r.status_code == 200 and (r.json().get("status") == 0)
                logger.info("Sent image -> %s (ok=%s)", chat_id[:14], ok)
                return ok
        except Exception as e:
            logger.warning("send_image failed: %r", e)
            return False

    async def send_voice(self, chat_id: str, audio_bytes: bytes, *, transcript: str = "") -> bool:
        if not audio_bytes:
            return False
        try:
            b64 = base64.b64encode(audio_bytes).decode("ascii")
            async with httpx.AsyncClient(timeout=25.0) as c:
                r = await c.post(
                    f"{self.gateway_url}/api/send_voice",
                    json={"receiver": chat_id, "base64": b64, "filename": "voice.wav"},
                )
                ok = r.status_code == 200 and (r.json().get("status") == 0)
                logger.info("Sent voice -> %s (ok=%s): %s", chat_id[:14], ok, transcript[:60])
                return ok
        except Exception as e:
            logger.warning("send_voice failed: %r", e)
            return False

    async def get_contacts(self) -> list[dict[str, Any]]:
        try:
            async with httpx.AsyncClient(timeout=10.0) as c:
                r = await c.get(f"{self.gateway_url}/api/contacts")
                if r.status_code == 200:
                    return list((r.json() or {}).get("contacts") or [])
        except Exception:
            pass
        return []

    async def get_room_members(self, room_id: str) -> dict[str, str]:
        try:
            async with httpx.AsyncClient(timeout=10.0) as c:
                r = await c.get(f"{self.gateway_url}/api/chatroom_members", params={"roomid": room_id})
                if r.status_code == 200:
                    m = (r.json() or {}).get("members")
                    if isinstance(m, dict):
                        return {str(k): str(v) for k, v in m.items()}
        except Exception:
            pass
        return {}

    # ── WeChat-specific helpers used by external Moments / Social actions ──

    async def get_moments(self, limit: int = 10) -> tuple[list[dict[str, Any]], str]:
        try:
            async with httpx.AsyncClient(timeout=10.0) as c:
                r = await c.get(f"{self.gateway_url}/api/moments", params={"limit": limit})
                j = r.json() if r.status_code == 200 else {}
                if j.get("code") == "moments_not_loaded" or j.get("status") == -1:
                    return [], str(j.get("code") or "unavailable")
                return list(j.get("rows") or j.get("moments") or []), ""
        except Exception as e:
            return [], repr(e)

    async def post_moment(self, content: str, images: list[str] | None = None) -> bool:
        try:
            async with httpx.AsyncClient(timeout=30.0) as c:
                r = await c.post(
                    f"{self.gateway_url}/api/send_moment",
                    json={"content": content.strip(), "images": images or [], "visibility": "public"},
                )
                j = r.json() if r.status_code == 200 else {}
                res_obj = j.get("result") if isinstance(j.get("result"), dict) else {}
                res_status = str(res_obj.get("status") or "").strip().lower()
                if res_status in ("unknown", "failed", "error"):
                    logger.warning("Post moment not confirmed (status=%s, reason=%s): %s", res_status, res_obj.get("reason", ""), content[:60])
                    return False
                ok = r.status_code == 200 and (j.get("status") == 0 or res_status == "published")
                logger.info("Post moment (ok=%s, status=%s): %s", ok, res_status or "ok", content[:60])
                return ok
        except Exception as e:
            logger.warning("post_moment failed: %r", e)
            return False

    async def interact_moment(
        self,
        sns_id: str,
        action: str = "like",
        content: str = "",
        reply_comment_id: str = "",
    ) -> tuple[bool, str]:
        sid = str(sns_id or "").strip()
        act = str(action or "like").strip().lower()
        rcid = str(reply_comment_id or "").strip()
        if not sid or act not in ("like", "comment"):
            return False, "invalid_params"
        payload: dict[str, Any] = {
            "sns_id": sid,
            "action": act,
            "content": (content or "").strip() if act == "comment" else "",
        }
        if act == "comment" and rcid and rcid != "0":
            payload["reply_comment_id"] = rcid
        try:
            async with httpx.AsyncClient(timeout=20.0) as c:
                r = await c.post(f"{self.gateway_url}/api/interact_moment", json=payload)
                j = r.json() if r.content else {}
                code = str(j.get("code") or "")
                ok = r.status_code == 200 and (j.get("status") == 0 or code in ("completed", "already_liked"))
                logger.info(
                    "Interact moment sns_id=%s action=%s reply_cid=%s ok=%s code=%s",
                    sid, act, rcid or "-", ok, code,
                )
                return ok, code or str(j.get("message") or f"HTTP {r.status_code}")
        except Exception as e:
            logger.warning("interact_moment failed: %r", e)
            return False, repr(e)

    async def add_friend(self, wxid: str, room: str = "", message: str = "哈喽，加个好友呀") -> tuple[bool, str]:
        try:
            async with httpx.AsyncClient(timeout=12.0) as c:
                r = await c.post(
                    f"{self.gateway_url}/api/add_friend",
                    json={"wxid": wxid, "room": room, "message": message[:48]},
                )
                j = r.json() if r.status_code == 200 else {}
                ok = r.status_code == 200 and j.get("status") == 0
                return ok, str(j.get("message") or ("ok" if ok else f"HTTP {r.status_code}"))
        except Exception as e:
            return False, repr(e)
