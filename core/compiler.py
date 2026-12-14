"""Background LLM Wiki & Timeline Compiler built on openai-agents SDK.

Uses 3 sandboxed file tools restricted strictly to `data/mem/` (raw/ is immutable).
All Chinese compiler prompt templates live cleanly in `core/prompts.yaml` (hot-reloaded).
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from typing import Any

from agents import Agent, FunctionTool, ModelSettings, Runner

from .llm_factory import LLMRuntime
from .memory import MemorySystem, now_dt, today_str
from .prompts import CORE_PROMPTS_PATH, PromptStore

logger = logging.getLogger("human_agent.compiler")


class WikiCompiler:
    def __init__(self, mem: MemorySystem, llm: LLMRuntime, prompts: PromptStore | None = None) -> None:
        self.mem = mem
        self.llm = llm
        self.prompts = prompts or PromptStore(CORE_PROMPTS_PATH)
        self._lock = asyncio.Lock()

    def _build_file_tools(self) -> list[FunctionTool]:
        async def _list(ctx: Any, args_json: str) -> str:
            args = json.loads(args_json or "{}")
            return self.mem.list_files(str(args.get("subdir") or ""))

        async def _read(ctx: Any, args_json: str) -> str:
            args = json.loads(args_json or "{}")
            return self.mem.read_file(str(args.get("path") or ""), max_chars=int(args.get("max_chars") or 5000))

        async def _write(ctx: Any, args_json: str) -> str:
            args = json.loads(args_json or "{}")
            return self.mem.write_file(str(args.get("path") or ""), str(args.get("content") or ""))

        return [
            FunctionTool(
                name="list_mem_files",
                description="列出记忆目录 data/mem 下的所有文件（可指定 subdir 如 wiki 或 timeline）",
                params_json_schema={
                    "type": "object",
                    "properties": {"subdir": {"type": "string", "description": "可选子目录，如 wiki / timeline / raw"}},
                },
                on_invoke_tool=_list,
                strict_json_schema=False,
            ),
            FunctionTool(
                name="read_mem_file",
                description="读取 data/mem 下的任意文本文件（相对路径如 wiki/index.md 或 raw/2026/12/13.jsonl）",
                params_json_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "max_chars": {"type": "integer"},
                    },
                    "required": ["path"],
                },
                on_invoke_tool=_read,
                strict_json_schema=False,
            ),
            FunctionTool(
                name="write_mem_file",
                description="创建或覆盖写入 data/mem 下的 Markdown 文件（禁止写 raw/）",
                params_json_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
                on_invoke_tool=_write,
                strict_json_schema=False,
            ),
        ]

    def _make_agent(self) -> Agent:
        return Agent(
            name="WikiCompiler",
            instructions=self.prompts.render("compiler.wiki_schema_rules"),
            model=self.llm.compiler_model(),
            model_settings=ModelSettings(temperature=0.25, max_tokens=4096),
            tools=self._build_file_tools(),
        )

    async def ingest_chat_delta(self, chat_id: str, *, chat_name: str, is_group: bool) -> None:
        """Lightweight post-conversation update: refreshes today_summary.md and guards person wikis."""
        msgs = self.mem.get_short_messages(chat_id, limit=30)
        if len(msgs) < 2:
            return
        async with self._lock:
            transcript = "\n".join(
                f"[{m.get('time', '')}] {m.get('sender_name', '')}: {m.get('text', '')}"
                for m in msgs
            )
            scope_lbl = f"群聊「{chat_name}」" if is_group else f"私聊「{chat_name}」"
            prompt = self.prompts.render(
                "compiler.ingest_chat_delta",
                now_hm=now_dt().strftime("%Y-%m-%d %H:%M"),
                scope_lbl=scope_lbl,
                existing_people=self.mem.list_files("wiki/people"),
                td=today_str(),
                transcript=transcript,
            )
            try:
                res = await Runner.run(self._make_agent(), prompt, max_turns=8)
                logger.info("[WikiDelta] %s -> %s", scope_lbl, str(res.final_output or "").strip()[:100])
            except Exception as e:
                logger.warning("[WikiDelta] failed: %r", e)

    async def daily_compile(self, date_str: str | None = None) -> None:
        """Compiles one full day's raw/YYYY/MM/DD.jsonl into timeline/ + rolling INDEX.md + wiki/."""
        ds = date_str or today_str()
        try:
            dt = datetime.strptime(ds, "%Y-%m-%d")
        except ValueError:
            return
        y, m, d = dt.strftime("%Y"), dt.strftime("%m"), dt.strftime("%d")
        raw_rel = f"raw/{y}/{m}/{d}.jsonl"
        if not (self.mem.root / raw_rel).exists():
            logger.info("[DailyCompile] No raw log for %s, skipping.", ds)
            await self.mem.mark_date_compiled(ds)
            return

        async with self._lock:
            prompt = self.prompts.render(
                "compiler.daily_compile",
                ds=ds,
                raw_rel=raw_rel,
                y=y,
                m=m,
                d=d,
            )
            try:
                res = await Runner.run(self._make_agent(), prompt, max_turns=16)
                await self.mem.mark_date_compiled(ds)
                logger.info("[DailyCompile] %s done: %s", ds, str(res.final_output or "").strip()[:120])
            except Exception as e:
                logger.warning("[DailyCompile] %s failed: %r", ds, e)

    async def lint_wiki(self) -> None:
        """Periodic LLM Wiki hygiene check: resolve contradictions, archive finished items, tidy links."""
        async with self._lock:
            prompt = self.prompts.render("compiler.lint_wiki", now_hm=now_dt().strftime("%Y-%m-%d %H:%M"))
            try:
                res = await Runner.run(self._make_agent(), prompt, max_turns=14)
                await self.mem.mark_lint_done()
                logger.info("[WikiLint] done: %s", str(res.final_output or "").strip()[:120])
            except Exception as e:
                logger.warning("[WikiLint] failed: %r", e)
