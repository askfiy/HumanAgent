"""Pluggable Social Actions: ReachOut (concurrency-safe proactive messaging), AddFriend, SendMeme."""
from __future__ import annotations

import asyncio
import base64
import html
import io
import logging
import random
import re
import urllib.parse
from typing import Any

import httpx
from PIL import Image

from core.engine import clean_speech
from core.protocols import ActionResult, Attachment

logger = logging.getLogger("wechat_agent.action.social")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36"


async def _resolve_target(target: str, ch: Any, mem: Any) -> tuple[str, str, str]:
    """Resolves nickname / chat_id -> (send_id, member_wxid, display_name)."""
    t = (target or "").strip()
    if not t:
        return "", "", ""
    t_low = t.lower()

    # 1. Exact or prefix chat_id in known chats
    chats = (mem._meta.get("chats") or {}) if mem else {}
    if t in chats:
        return t, "", str(chats[t].get("name") or t[:12])
    for cid, c in chats.items():
        if isinstance(c, dict) and (cid.lower().startswith(t_low) or t_low in cid.lower()):
            return cid, "", str(c.get("name") or cid[:12])

    # 2. Direct WeChat contacts
    if ch:
        contacts = await ch.get_contacts()
        for item in contacts:
            wx = str(item.get("wxid") or "").strip()
            nm = str(item.get("name") or "").strip()
            rm = str(item.get("remark") or "").strip()
            if wx and (t_low == wx.lower() or (nm and t_low in nm.lower()) or (rm and t_low in rm.lower())):
                return wx, wx, rm or nm or wx

    # 3. Known group chats & members
    for cid, c in chats.items():
        if not isinstance(c, dict) or not c.get("is_group"):
            continue
        if t_low in cid.lower() or (c.get("name") and t_low in str(c["name"]).lower()):
            return cid, "", str(c.get("name") or cid[:10])
        for mwx, mnm in (c.get("members") or {}).items():
            if ch and mwx == ch.self_id:
                continue
            if t_low == str(mwx).lower() or (mnm and t_low in str(mnm).lower()):
                return cid, str(mwx), str(mnm)
    return "", "", t


class ReachOutAction:
    name = "reach_out"
    description = "向另一个微信群或另一位好友真正发送消息（当你在私聊里答应去某个群回话、帮人传话，或想主动找好友/小群分享日常时调用；主动私聊熟人时很适合设 as_voice=true 发语音条、附带 photo_scene 拍生活照，或带 meme_keyword 甩张应景表情包）。"
    input_schema = {
        "type": "object",
        "properties": {
            "target": {"type": "string", "description": "好友昵称、wxid 或群聊 ID"},
            "text": {"type": "string", "description": "要发的一句自然短话（如果 as_voice=true，写成 10~35 字平实自然的微信口语，不要台词腔）"},
            "as_voice": {"type": "boolean", "description": "是否发成微信语音条（私聊熟人主动找人聊天、懒得打字或带语气逗人时很适合设 true，默认 false）"},
            "photo_scene": {"type": "string", "description": "可选：附带现场拍一张照片的画面描述（留空则不发图）"},
            "meme_keyword": {"type": "string", "description": "可选：附带发一张搞笑/可爱表情包的关键词（如 猫猫摸鱼 / 趴桌犯困 / 捂脸笑，留空则不发表情包）"},
        },
        "required": ["target", "text"],
    }
    scopes = ("chat", "idle")

    def __init__(self, photo_action: Any = None, meme_action: Any = None) -> None:
        self.photo_action = photo_action
        self.meme_action = meme_action

    def is_available(self) -> bool:
        return True

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        ch = env.get("channel")
        mem = env.get("memory")
        engine = env.get("engine")
        vp = env.get("voice_provider")
        if not ch:
            return ActionResult(ok=False, text="通道未就绪")

        send_id, m_wxid, label = await _resolve_target(str(args.get("target") or ""), ch, mem)
        if not send_id:
            return ActionResult(ok=False, text=f"通讯录和群里没找到「{args.get('target')}」")

        # Pre-check concurrency before generating any slow photo
        if engine and env.get("chat_id") != send_id and engine.is_chat_busy(send_id, quiet_sec=180.0):
            return ActionResult(ok=False, text=f"「{label}」刚刚还在热聊，先不主动打断")

        txt = clean_speech(str(args.get("text") or ""))
        as_voice = bool(args.get("as_voice", False))
        photo_scene = str(args.get("photo_scene") or "").strip()
        meme_kw = str(args.get("meme_keyword") or "").strip()

        # Prepare photo or meme FIRST so text & media arrive back-to-back within 1s
        jb64, caption = None, ""
        if photo_scene and self.photo_action:
            jb64, caption = await self.photo_action.generate_with_check(photo_scene, env.get("llm"))
        elif meme_kw and self.meme_action and hasattr(self.meme_action, "fetch_meme_b64"):
            jb64 = await self.meme_action.fetch_meme_b64(meme_kw)
            if jb64:
                caption = f"表情包:{meme_kw}"

        # Re-check concurrency after photo generation!
        if engine and env.get("chat_id") != send_id and engine.is_chat_busy(send_id, quiet_sec=180.0):
            return ActionResult(ok=False, text=f"准备照片期间「{label}」发新消息了，取消这次主动发送以免插嘴")

        is_group = send_id.endswith("@chatroom")
        sent_text = False
        if txt:
            if as_voice and vp:
                audio = await vp.tts(txt)
                if audio and await ch.send_voice(send_id, audio, transcript=txt):
                    sent_text = True
                    if mem:
                        await mem.append_message(
                            chat_id=send_id, is_group=is_group, role="assistant", sender_id="__self__",
                            sender_name=(engine.self_display_name if engine else "我"),
                            text=f"[语音] {txt}", kind="voice", proactive=True,
                        )
            if not sent_text:
                at_ids = [m_wxid] if (is_group and m_wxid) else None
                if await ch.send_text(send_id, txt, at_ids=at_ids):
                    sent_text = True
                    if mem:
                        await mem.append_message(
                            chat_id=send_id, is_group=is_group, role="assistant", sender_id="__self__",
                            sender_name=(engine.self_display_name if engine else "我"),
                            text=txt, kind="text", proactive=True,
                        )
        if jb64:
            if sent_text:
                await asyncio.sleep(random.uniform(0.6, 1.2))
            if await ch.send_image(send_id, jb64):
                if mem:
                    await mem.append_message(
                        chat_id=send_id, is_group=is_group, role="assistant", sender_id="__self__",
                        sender_name=(engine.self_display_name if engine else "我"),
                        text=f"[发了照片:{caption or photo_scene}]", kind="image", proactive=not sent_text,
                    )
        return ActionResult(ok=sent_text or bool(jb64), text=f"已给「{label}」发去消息：{txt}" + (f"（附带照片：{caption}）" if jb64 else ""))


class AddFriendAction:
    name = "add_friend"
    description = "向群里聊得来的新朋友发送微信好友申请。"
    input_schema = {
        "type": "object",
        "properties": {
            "target": {"type": "string", "description": "对方昵称或 wxid"},
            "message": {"type": "string", "description": "简短大方的验证语"},
        },
        "required": ["target"],
    }
    scopes = ("chat", "idle")

    def is_available(self) -> bool:
        return True

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        ch = env.get("channel")
        mem = env.get("memory")
        if not ch or not hasattr(ch, "add_friend"):
            return ActionResult(ok=False, text="当前通道不支持加好友")
        send_id, m_wxid, label = await _resolve_target(str(args.get("target") or ""), ch, mem)
        wxid = m_wxid or (send_id if send_id and not send_id.endswith("@chatroom") else "")
        room = send_id if send_id.endswith("@chatroom") else str(env.get("chat_id") or "")
        if not wxid:
            return ActionResult(ok=False, text=f"没找到「{args.get('target')}」的微信号")
        vmsg = str(args.get("message") or "哈喽，群里聊得挺开心的，加个好友呀").strip()
        ok, reason = await ch.add_friend(wxid, room=room, message=vmsg)
        return ActionResult(ok=ok, text=f"已向「{label}」发送好友申请" if ok else f"加好友未成功：{reason}")


class SendMemeAction:
    name = "send_meme"
    description = (
        "发一张应景的搞笑/可爱微信表情包（聊到好笑、无语、撒娇、摸鱼、斗图或对方刚发表情包时很适合顺手发一张增加活人感，"
        "别连续每轮刷屏即可）。"
    )
    input_schema = {
        "type": "object",
        "properties": {"keyword": {"type": "string", "description": "表情包关键词，如 猫猫无语 / 委屈巴巴 / 偷笑 / 趴桌摸鱼 / 狗头保命"}},
        "required": ["keyword"],
    }
    scopes = ("chat",)

    def __init__(self) -> None:
        self._recent_urls: list[str] = []

    def is_available(self) -> bool:
        return True

    async def fetch_meme_b64(self, keyword: str) -> str | None:
        kw = (keyword or "搞笑猫猫").strip()
        q = kw if "表情" in kw else f"{kw} 表情包"
        url = f"https://image.so.com/j?q={urllib.parse.quote(q)}&sn=0&pn=15"
        try:
            async with httpx.AsyncClient(timeout=8.0, follow_redirects=True, headers={"User-Agent": UA}) as c:
                r = await c.get(url)
                if r.status_code != 200:
                    return None
                items = list((r.json() or {}).get("list") or [])
                random.shuffle(items)
                for item in items[:12]:
                    if not isinstance(item, dict):
                        continue
                    # Prefer fast, reliable 360 CDN thumb first, then original img
                    for key in ("thumb", "img"):
                        u = str(item.get(key) or "").strip()
                        if not u or u in self._recent_urls:
                            continue
                        try:
                            ir = await c.get(u, timeout=4.5)
                            if ir.status_code != 200 or not (3000 < len(ir.content) < 2_500_000):
                                continue
                            raw = ir.content
                            im = Image.open(io.BytesIO(raw))
                            if im.format == "GIF" and getattr(im, "is_animated", False) and len(raw) <= 650_000:
                                b64 = base64.b64encode(raw).decode("ascii")
                            else:
                                im = im.convert("RGB")
                                im.thumbnail((420, 420))
                                buf = io.BytesIO()
                                im.save(buf, format="JPEG", quality=88)
                                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                            self._recent_urls = (self._recent_urls + [u])[-30:]
                            return b64
                        except Exception:
                            continue
        except Exception as e:
            logger.debug("SendMeme fetch failed: %r", e)
        return None

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        kw = str(args.get("keyword") or "搞笑猫猫").strip()
        b64 = await self.fetch_meme_b64(kw)
        if b64:
            return ActionResult(
                ok=True,
                text=f"已附带发出表情包（{kw}）",
                attachments=[Attachment(kind="image", data_b64=b64, caption=f"表情包:{kw}")],
            )
        return ActionResult(ok=False, text="暂时没搜到合适的表情包")
