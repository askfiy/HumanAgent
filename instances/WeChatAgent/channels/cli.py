"""Local interactive CLI Channel for instant offline testing without sending real WeChat messages."""
from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable

from core.protocols import InboundEvent


class CLIChannel:
    name = "cli_local"
    self_id = "self_cli"

    def __init__(self, *, speaker_name: str = "朋友", self_display_name: str = "我") -> None:
        self.speaker_name = speaker_name
        self.self_display_name = self_display_name
        self._stop = asyncio.Event()

    async def stop(self) -> None:
        self._stop.set()

    async def start(self, on_event: Callable[[InboundEvent], Awaitable[None]]) -> None:
        print(f"\n=== {self.self_display_name} 本地试聊模式（输入 /quit 退出）===\n")
        loop = asyncio.get_running_loop()
        while not self._stop.is_set():
            try:
                line = await loop.run_in_executor(None, input, f"[{self.speaker_name}]> ")
            except (EOFError, KeyboardInterrupt):
                break
            txt = line.strip()
            if not txt:
                continue
            if txt in ("/quit", "/exit"):
                break
            ev = InboundEvent(
                channel=self.name,
                chat_id="cli_dm_01",
                is_group=False,
                sender_id="cli_user_01",
                sender_name=self.speaker_name,
                kind="text",
                text=txt,
                ts=time.time(),
            )
            await on_event(ev)

    async def send_text(self, chat_id: str, text: str, *, at_ids: list[str] | None = None) -> bool:
        print(f"\n[{self.self_display_name}]> {text}")
        return True

    async def send_image(self, chat_id: str, image_b64: str) -> bool:
        print(f"\n[{self.self_display_name}]> [发送了一张图片, {len(image_b64) // 1024} KB base64]")
        return True

    async def send_voice(self, chat_id: str, audio_bytes: bytes, *, transcript: str = "") -> bool:
        print(f"\n[{self.self_display_name} 语音]> {transcript} ({len(audio_bytes) // 1024} KB)")
        return True

    async def get_contacts(self) -> list[dict[str, Any]]:
        return [{"wxid": "cli_user_01", "name": self.speaker_name}]

    async def get_room_members(self, room_id: str) -> dict[str, str]:
        return {}
