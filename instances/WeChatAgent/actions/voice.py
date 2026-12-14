"""Pluggable Voice Message Action using VoiceProviderProtocol."""
from __future__ import annotations

import re
from typing import Any

from core.engine import clean_speech
from core.protocols import ActionResult, VoiceProviderProtocol


class SendVoiceAction:
    name = "send_voice"
    description = "用你自己的声音给当前聊天发一条自然的微信语音条（对方发语音或想直接开口说话时使用；发完语音就不用再重复打同样的文字，直接回复 [SILENT] 即可）。"
    input_schema = {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": (
                    "要说出口的 1~2 句平实自然微信口语（10~38字）：像真实普通人随口说话，简洁直白，适度用逗号留出呼吸停顿；"
                    "不要刻意撒娇演台词，不要每句都堆嘛/呀/呗，不要带表情名、颜文字或动作括号。"
                ),
            },
        },
        "required": ["text"],
    }
    scopes = ("chat",)

    def __init__(self, provider: VoiceProviderProtocol) -> None:
        self.provider = provider

    def is_available(self) -> bool:
        return True

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        raw = str(args.get("text") or "").strip()
        txt = clean_speech(raw)
        txt = re.sub(r"\[[^\]]{1,8}\]", "", txt).strip()
        txt = re.sub(r"(?:偷笑|捂脸|笑哭|狗头|呲牙|撇嘴|白眼|破涕为笑|旺柴|吃瓜)$", "", txt).strip()[:105]
        if not txt:
            return ActionResult(ok=False, text="语音内容为空")
        audio = await self.provider.tts(txt)
        channel = env.get("channel")
        chat_id = str(env.get("chat_id") or "")
        mem = env.get("memory")
        engine = env.get("engine")
        if channel and chat_id:
            if audio and await channel.send_voice(chat_id, audio, transcript=txt):
                if mem:
                    await mem.append_message(
                        chat_id=chat_id,
                        is_group=bool(env.get("is_group")),
                        role="assistant",
                        sender_id="__self__",
                        sender_name=(engine.self_display_name if engine else "我"),
                        text=f"[语音] {txt}",
                        kind="voice",
                    )
                return ActionResult(
                    ok=True,
                    text="[SILENT]",
                    side_effects={"voice_sent_directly": True},
                )
            # Graceful fallback to text bubble if voice synthesis/upload hiccups
            if await channel.send_text(chat_id, txt):
                if mem:
                    await mem.append_message(
                        chat_id=chat_id,
                        is_group=bool(env.get("is_group")),
                        role="assistant",
                        sender_id="__self__",
                        sender_name=(engine.self_display_name if engine else "我"),
                        text=txt,
                        kind="text",
                    )
                return ActionResult(
                    ok=True,
                    text="[SILENT]",
                    side_effects={"voice_sent_directly": True},
                )
        return ActionResult(ok=False, text="[SILENT]")
