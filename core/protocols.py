"""Minimal, pluggable Protocols for the human-agent micro-kernel.

Core knows NOTHING about any specific persona, IM platform, image generator, or TTS service.
Everything concrete is implemented externally and registered via these protocols.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Protocol, runtime_checkable

EventKind = Literal["text", "voice", "image", "sticker", "link", "system", "group_join"]


@dataclass(slots=True)
class InboundEvent:
    channel: str
    chat_id: str
    is_group: bool
    sender_id: str
    sender_name: str
    kind: EventKind
    text: str = ""
    raw_media_b64: str | None = None
    is_at_bot: bool = False
    ts: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Attachment:
    kind: Literal["image", "voice"]
    data_b64: str = ""
    audio_bytes: bytes = b""
    caption: str = ""


@dataclass(slots=True)
class ActionResult:
    ok: bool = True
    text: str = ""
    attachments: list[Attachment] = field(default_factory=list)
    side_effects: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ChannelProtocol(Protocol):
    """External IM adapter (WeChat WCF V4, QQ, Telegram, CLI, etc.)."""

    name: str
    self_id: str

    async def start(self, on_event: Callable[[InboundEvent], Awaitable[None]]) -> None: ...
    async def stop(self) -> None: ...
    async def send_text(self, chat_id: str, text: str, *, at_ids: list[str] | None = None) -> bool: ...
    async def send_image(self, chat_id: str, image_b64: str) -> bool: ...
    async def send_voice(self, chat_id: str, audio_bytes: bytes, *, transcript: str = "") -> bool: ...
    async def get_contacts(self) -> list[dict[str, Any]]: ...
    async def get_room_members(self, room_id: str) -> dict[str, str]: ...


@runtime_checkable
class ContextProtocol(Protocol):
    """Always-on real-world awareness injected into every prompt (clock, weather/sun, etc.)."""

    name: str

    async def get_text(self, env: dict[str, Any]) -> str: ...


@runtime_checkable
class ActionProtocol(Protocol):
    """Externally defined behavior or tool (moments, photo, voice, search, recall, etc.)."""

    name: str
    description: str
    input_schema: dict[str, Any]
    scopes: tuple[str, ...]  # ("chat",), ("idle",), or ("chat", "idle")

    def is_available(self) -> bool: ...
    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult: ...


@runtime_checkable
class VoiceProviderProtocol(Protocol):
    """Pluggable TTS / ASR media engine."""

    name: str

    async def tts(self, text: str) -> bytes | None: ...
    async def asr(self, audio_b64: str) -> str: ...
    async def health(self) -> bool: ...


@runtime_checkable
class ImageProviderProtocol(Protocol):
    """Pluggable photo generator with first-class ref_images support."""

    name: str

    async def generate(
        self,
        *,
        prompt: str,
        ref_images: list[Path] | None = None,
        width: int = 768,
        height: int = 1024,
        subject: str = "scene",
    ) -> dict[str, Any] | None: ...

    async def health(self) -> bool: ...
