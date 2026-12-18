"""External media providers for WeChatAgent (Voice HTTP 18081 & Z-Image-Turbo HTTP 18082)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger("wechat_agent.providers")


class LocalHttpVoiceProvider:
    """Connects to local ChatTTS + SenseVoice server (port 18081) via VoiceProviderProtocol."""

    name = "local_http_voice"

    def __init__(self, base_url: str = "http://127.0.0.1:18081") -> None:
        self.base_url = base_url.rstrip("/")
        self._healthy = True

    async def health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=4.0) as c:
                r = await c.get(f"{self.base_url}/health")
                self._healthy = r.status_code == 200
                return self._healthy
        except Exception:
            self._healthy = False
            return False

    async def tts(self, text: str) -> bytes | None:
        txt = (text or "").strip()
        if not txt:
            return None
        try:
            async with httpx.AsyncClient(timeout=60.0) as c:
                r = await c.post(f"{self.base_url}/tts", json={"text": txt})
                if r.status_code == 200 and r.content:
                    self._healthy = True
                    return r.content
        except Exception as e:
            logger.warning("Local TTS failed: %r", e)
            self._healthy = False
        return None

    async def asr(self, audio_b64: str) -> str:
        if not audio_b64:
            return ""
        try:
            async with httpx.AsyncClient(timeout=30.0) as c:
                r = await c.post(f"{self.base_url}/asr", json={"audio_b64": audio_b64})
                if r.status_code == 200:
                    self._healthy = True
                    return str((r.json() or {}).get("text") or "").strip()
        except Exception as e:
            logger.warning("Local ASR failed: %r", e)
        return ""


class ZImageTurboProvider:
    """Connects to local Z-Image-Turbo server (port 18082) via ImageProviderProtocol.

    Accepts `ref_images` cleanly in the protocol signature so swapping to a ref-image / LoRA
    backend later requires ZERO changes to actions/photo.py!
    """

    name = "zimage_turbo_local"

    def __init__(self, base_url: str = "http://127.0.0.1:18082") -> None:
        self.base_url = base_url.rstrip("/")
        self._healthy = True

    async def health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=4.0) as c:
                r = await c.get(f"{self.base_url}/health")
                j = r.json() if r.status_code == 200 else {}
                self._healthy = bool(r.status_code == 200 and j.get("ready", True))
                return self._healthy
        except Exception:
            self._healthy = False
            return False

    async def generate(
        self,
        *,
        prompt: str,
        ref_images: list[Path] | None = None,
        width: int = 768,
        height: int = 1024,
        subject: str = "scene",
    ) -> dict[str, Any] | None:
        ref_paths: list[str] = []
        for rp in (ref_images or []):
            p = Path(rp)
            if p.exists():
                ref_paths.append(str(p.resolve()))
        payload: dict[str, Any] = {
            "prompt": prompt,
            "subject": subject,
            "ref_image_paths": ref_paths,
            "width": width,
            "height": height,
        }
        try:
            async with httpx.AsyncClient(timeout=240.0) as c:
                r = await c.post(f"{self.base_url}/generate", json=payload)
                if r.status_code == 200:
                    j = r.json() or {}
                    if j.get("jpeg_b64"):
                        self._healthy = True
                        return j
        except Exception as e:
            logger.warning("Z-Image-Turbo generate failed: %r", e)
            self._healthy = False
        return None
