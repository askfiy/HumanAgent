"""LLM client factory for openai-agents (supports OpenAI-compatible relays, Codex config, and fallback)."""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from agents import OpenAIChatCompletionsModel, set_tracing_disabled
from openai import AsyncOpenAI

logger = logging.getLogger("human_agent.llm")

# Never leak local private chats to OpenAI cloud tracing
set_tracing_disabled(True)


def _read_codex_toml(path_str: str) -> tuple[str, str]:
    p = Path(os.path.expanduser(path_str))
    if not p.exists():
        return "", ""
    txt = p.read_text(encoding="utf-8", errors="ignore")
    m_url = re.search(r'^\s*base_url\s*=\s*"([^"]+)"', txt, flags=re.M)
    m_tok = re.search(r'^\s*experimental_bearer_token\s*=\s*"([^"]+)"', txt, flags=re.M)
    return (m_url.group(1).strip().rstrip("/") if m_url else ""), (m_tok.group(1).strip() if m_tok else "")


class LLMRuntime:
    """Thin wrapper around AsyncOpenAI + OpenAIChatCompletionsModel with vision helper & fallback."""

    def __init__(self, cfg: dict[str, Any], *, base_dir: Path | None = None) -> None:
        base_url = str(cfg.get("base_url") or "").strip().rstrip("/")
        api_key = str(cfg.get("api_key") or "").strip()
        if cfg.get("api_key_env"):
            api_key = os.getenv(str(cfg["api_key_env"]), api_key).strip()
        if cfg.get("secrets_file") and not api_key:
            sp = Path(str(cfg["secrets_file"]))
            if not sp.is_absolute() and base_dir is not None:
                sp = base_dir / sp
            if sp.exists():
                try:
                    sec = json.loads(sp.read_text(encoding="utf-8"))
                    if isinstance(sec, dict):
                        api_key = str(sec.get("api_key") or "").strip()
                        base_url = base_url or str(sec.get("base_url") or "").strip().rstrip("/")
                except Exception as e:
                    logger.warning("Failed to read secrets_file %s: %r", sp, e)
        if cfg.get("codex_config") and (not base_url or not api_key):
            c_url, c_tok = _read_codex_toml(str(cfg["codex_config"]))
            base_url = base_url or c_url
            api_key = api_key or c_tok

        self.base_url = base_url or "https://api.openai.com/v1"
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.model_name = str(cfg.get("model") or "deepseek-v4.1-flash-1017")
        self.vision_model_name = str(cfg.get("vision_model") or self.model_name)
        self.compiler_model_name = str(cfg.get("compiler_model") or self.model_name)
        self.fallback_model_name = str(cfg.get("fallback_model") or "").strip()
        self.timeout_sec = float(cfg.get("timeout_sec") or 45.0)
        self.reasoning_effort = str(cfg.get("reasoning_effort") or "").strip()

        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout_sec,
            max_retries=1,
        )

    def extra_body(self, effort: str = "") -> dict[str, Any] | None:
        """Returns provider-appropriate extra_body (only sends reasoning_effort for OpenAI GPT reasoning models)."""
        if "gpt-" in self.model_name.lower():
            eff = effort or self.reasoning_effort or "medium"
            return {"reasoning_effort": eff}
        return None

    def chat_model(self, *, use_fallback: bool = False) -> OpenAIChatCompletionsModel:
        m = self.fallback_model_name if (use_fallback and self.fallback_model_name) else self.model_name
        return OpenAIChatCompletionsModel(model=m, openai_client=self.client)

    def compiler_model(self) -> OpenAIChatCompletionsModel:
        return OpenAIChatCompletionsModel(model=self.compiler_model_name, openai_client=self.client)

    async def vision_inspect(self, data_url: str, prompt: str, *, max_tokens: int = 800) -> str:
        """Direct multimodal vision call for inbound image reading & outbound photo quality check."""
        if not data_url:
            return ""
        url = data_url if data_url.startswith("data:") else f"data:image/jpeg;base64,{data_url}"
        try:
            resp = await self.client.chat.completions.create(
                model=self.vision_model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    }
                ],
                temperature=0.15,
                max_tokens=max_tokens,
            )
            return str((resp.choices[0].message.content or "") if resp.choices else "").strip()
        except Exception as e:
            logger.warning("vision_inspect failed: %r", e)
            return ""
