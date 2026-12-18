"""Background LLM Wiki & Timeline Compiler built on openai-agents SDK.

Uses 3 sandboxed file tools restricted strictly to `data/mem/` (raw/ is immutable).
All Chinese compiler prompt templates live cleanly in `core/prompts.yaml` (hot-reloaded).
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from agents import Agent, FunctionTool, ModelSettings, Runner

from .llm_factory import LLMRuntime
from .memory import MemorySystem, now_dt, today_str
from .prompts import CORE_PROMPTS_PATH, PromptStore

logger = logging.getLogger("human_agent.compiler")


class WikiCompiler:
    def __init__(
        self,
        mem: MemorySystem,
        llm: LLMRuntime,
        prompts: PromptStore | None = None,
        agents_path: Path | None = None,
    ) -> None:
        self.mem = mem
        self.llm = llm
        self.prompts = prompts or PromptStore(CORE_PROMPTS_PATH)
        self.agents_path = Path(agents_path) if agents_path else (self.mem.root.parent.parent / "AGENTS.md")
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

    def _make_agent(self, *, use_fallback: bool = False) -> Agent:
        model = self.llm.chat_model(use_fallback=True) if use_fallback else self.llm.compiler_model()
        return Agent(
            name="WikiCompilerFallback" if use_fallback else "WikiCompiler",
            instructions=self.prompts.render("compiler.wiki_schema_rules"),
            model=model,
            model_settings=ModelSettings(temperature=0.25, max_tokens=8192),
            tools=self._build_file_tools(),
        )

    async def _run_with_fallback(self, prompt: str, *, max_turns: int, tag: str) -> str | None:
        try:
            res = await Runner.run(self._make_agent(use_fallback=False), prompt, max_turns=max_turns)
            return str(res.final_output or "").strip()
        except Exception as e:
            logger.warning("[%s] primary compiler failed (%r), retrying with fallback model...", tag, e)
            if not self.llm.fallback_model_name or self.llm.fallback_model_name == self.llm.compiler_model_name:
                return None
            try:
                res = await Runner.run(self._make_agent(use_fallback=True), prompt, max_turns=max_turns)
                return str(res.final_output or "").strip()
            except Exception as e2:
                logger.warning("[%s] fallback compiler also failed: %r", tag, e2)
                return None

    async def _call_text_llm(self, prompt: str, *, temperature: float = 0.3, max_tokens: int = 1600, timeout: float = 45.0, tag: str = "Compiler") -> str:
        models: list[str] = []
        for m in (self.llm.compiler_model_name, self.llm.model_name, self.llm.fallback_model_name):
            if m and m not in models:
                models.append(m)
        for m_name in models:
            try:
                resp = await asyncio.wait_for(
                    self.llm.client.chat.completions.create(
                        model=m_name,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=temperature,
                        max_tokens=max_tokens,
                    ),
                    timeout=timeout,
                )
                txt = str((resp.choices[0].message.content or "") if resp.choices else "").strip()
                txt = re.sub(r"^```(?:markdown|md|text)?\s*|\s*```$", "", txt, flags=re.I).strip()
                if txt:
                    return txt
            except Exception as e:
                logger.warning("[%s] (model=%s) failed: %r", tag, m_name, e)
        return ""

    def _read_persona_context(self) -> str:
        if self.agents_path.exists():
            try:
                return self.agents_path.read_text(encoding="utf-8", errors="replace").strip()[:1200]
            except Exception:
                pass
        return "（普通26岁上班族女生）"

    async def summarize_chat_episode(
        self,
        chat_id: str,
        *,
        chat_name: str,
        is_group: bool,
        msgs: list[dict[str, Any]] | None = None,
        keep_recent: int = 12,
        flush_all: bool = False,
    ) -> dict[str, Any] | None:
        """Stage 1: Appends a strictly OBJECTIVE factual summary of FIFO-spilled turns to chats/<chat_id>.jsonl.

        - When `flush_all=False` (live FIFO sliding mode): only summarizes messages that have slid out
          past the `keep_recent` (12) active window once >= 6 spilled messages accumulate — zero overlap, zero gap!
        - When `flush_all=True` (quiet-time flush): summarizes all unsummarized messages (>= 6).
        """
        if msgs is not None:
            batch = msgs
        else:
            unsummarized = self.mem.get_unsummarized_messages(chat_id, limit=80)
            if flush_all or keep_recent <= 0:
                batch = unsummarized
            else:
                batch = unsummarized[:-keep_recent] if len(unsummarized) > keep_recent else []
        if len(batch) < 6:
            return None
        scope_lbl = f"群聊「{chat_name}」" if is_group else f"私聊「{chat_name}」"
        date_str = str(batch[-1].get("date") or today_str())
        t0 = str(batch[0].get("time") or "")[:5]
        t1 = str(batch[-1].get("time") or "")[:5]
        time_range = f"{t0}-{t1}" if (t0 and t1 and t0 != t1) else (t1 or t0 or "00:00")

        prev_items = self.mem.get_chat_summaries(chat_id, limit=2)
        prev_summaries = (
            "\n".join(f"- [{it.get('date','')[5:]} {it.get('time_range','')}] {it.get('summary','')}" for it in prev_items)
            if prev_items
            else "（无）"
        )
        transcript = "\n".join(
            f"[{str(m.get('time') or '')[:5]}] {m.get('sender_name') or ('我' if m.get('role') == 'assistant' else '对方')}: {str(m.get('text') or '').strip()}"
            for m in batch
        )
        prompt = self.prompts.render(
            "compiler.summarize_chat_objective",
            scope_lbl=scope_lbl,
            date_str=date_str,
            time_range=time_range,
            prev_summaries=prev_summaries,
            transcript=transcript[:6000],
        )
        summary = await self._call_text_llm(prompt, temperature=0.2, max_tokens=4096, timeout=60.0, tag="ObjSummary")
        if not summary or summary.upper().startswith("SKIP") or len(summary) < 12:
            return None
        rec = await self.mem.append_chat_summary(
            chat_id,
            chat_name=chat_name,
            date_str=date_str,
            time_range=time_range,
            last_msg_ts=float(batch[-1].get("ts") or 0.0),
            msg_count=len(batch),
            summary=summary,
        )
        logger.info("[ObjSummary] %s [%s %s] (%d msgs) -> %s", scope_lbl, date_str, time_range, len(batch), summary[:90])
        return rec

    async def evaluate_person_card(self, chat_id: str, *, person_name: str) -> str:
        """Stage 2: Re-evaluates the agent's person card (permanent fact sheet + subjective evaluation) from ALL objective summaries."""
        obj_text = self.mem.format_chat_summaries(chat_id, limit=200, max_chars=5600)
        if not obj_text:
            return ""
        card_path = self.mem.resolve_person_wiki_path(person_name, chat_id)
        old_card = card_path.read_text(encoding="utf-8", errors="replace").strip() if card_path.exists() else "（初次建档，暂无旧卡）"
        prompt = self.prompts.render(
            "compiler.evaluate_person_card",
            person_name=person_name,
            persona_context=self._read_persona_context(),
            objective_summaries=obj_text,
            old_card=old_card[:1400],
        )
        new_card = await self._call_text_llm(prompt, temperature=0.45, max_tokens=6144, timeout=90.0, tag="PersonEval")
        if not new_card or len(new_card) < 80 or "##" not in new_card:
            return ""
        card_path.parent.mkdir(parents=True, exist_ok=True)
        card_path.write_text(new_card.strip() + "\n", encoding="utf-8")
        # Append concise audit line to wiki/log.md
        try:
            log_p = self.mem.wiki_dir / "log.md"
            rel = str(card_path.relative_to(self.mem.root)).replace("\\", "/")
            line = f"- [{now_dt().strftime('%Y-%m-%d %H:%M')}] 更新 `{rel}`：基于客观聊天摘要重评主观印象\n"
            with log_p.open("a", encoding="utf-8") as f:
                f.write(line)
        except Exception:
            pass
        logger.info("[PersonEval] %s updated (%d chars)", card_path.name, len(new_card))
        return new_card

    def _refresh_today_summary_from_chats(self) -> None:
        """Rebuilds lightweight today_summary.md directly from today's objective chat summaries (zero extra LLM cost)."""
        td = today_str()
        entries: list[tuple[float, str]] = []
        if self.mem.chats_dir.exists():
            for fp in self.mem.chats_dir.glob("*.jsonl"):
                try:
                    for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                        ln = ln.strip()
                        if not ln:
                            continue
                        obj = json.loads(ln)
                        if isinstance(obj, dict) and obj.get("date") == td and obj.get("summary"):
                            ts = float(obj.get("last_msg_ts") or obj.get("ts") or 0.0)
                            cn = str(obj.get("chat_name") or "")
                            tr = str(obj.get("time_range") or "")
                            sm = str(obj.get("summary") or "").strip()
                            entries.append((ts, f"- [{tr}][{cn}] {sm}"))
                except Exception:
                    continue
        if not entries:
            return
        entries.sort(key=lambda x: x[0])
        body = f"日期：{td}\n" + "\n".join(x[1] for x in entries[-10:]) + "\n"
        self.mem.today_summary_path.write_text(body, encoding="utf-8")

    async def ingest_chat_delta(
        self,
        chat_id: str,
        *,
        chat_name: str,
        is_group: bool,
        keep_recent: int = 12,
        flush_all: bool = False,
    ) -> None:
        """Two-stage memory maintenance: (1) Objective per-chat FIFO summary append; (2) Subjective person card evaluation."""
        async with self._lock:
            rec = await self.summarize_chat_episode(
                chat_id,
                chat_name=chat_name,
                is_group=is_group,
                keep_recent=keep_recent,
                flush_all=flush_all,
            )
            if rec is None:
                return
            self._refresh_today_summary_from_chats()
            if not is_group and chat_name:
                await self.evaluate_person_card(chat_id, person_name=chat_name)

    async def daily_compile(self, date_str: str | None = None) -> bool:
        """Compiles one full day's raw/YYYY/MM/DD.jsonl into timeline/ + rolling INDEX.md + wiki/."""
        ds = date_str or today_str()
        try:
            dt = datetime.strptime(ds, "%Y-%m-%d")
        except ValueError:
            return False
        y, m, d = dt.strftime("%Y"), dt.strftime("%m"), dt.strftime("%d")
        raw_rel = f"raw/{y}/{m}/{d}.jsonl"
        if not (self.mem.root / raw_rel).exists():
            logger.info("[DailyCompile] No raw log for %s, skipping.", ds)
            await self.mem.mark_date_compiled(ds)
            return True

        async with self._lock:
            day_digest = self.mem.format_day_digest(ds, max_chars=10000)
            prompt = self.prompts.render(
                "compiler.daily_compile",
                ds=ds,
                raw_rel=raw_rel,
                y=y,
                m=m,
                d=d,
                day_digest=day_digest,
            )
            out = await self._run_with_fallback(prompt, max_turns=16, tag=f"DailyCompile {ds}")
            if out is not None:
                await self.mem.mark_date_compiled(ds)
                logger.info("[DailyCompile] %s done: %s", ds, out[:120])
                # Follow up with an intimate first-person bedtime diary reviewing the full day's JSON files
                await self._write_diary_unlocked(ds)
                return True
            return False

    async def write_daily_diary(self, date_str: str | None = None, *, force: bool = False) -> str:
        """Generates a personal first-person bedtime diary entry after reviewing the full day's JSON files."""
        ds = date_str or today_str()
        async with self._lock:
            return await self._write_diary_unlocked(ds, force=force)

    async def _write_diary_unlocked(self, ds: str, *, force: bool = False) -> str:
        dp = self.mem.diary_path(ds)
        if dp.exists() and not force:
            return dp.read_text(encoding="utf-8", errors="replace").strip()
        try:
            datetime.strptime(ds, "%Y-%m-%d")
        except ValueError:
            return ""

        full_day_json = self.mem.format_full_day_json_review(ds, max_chars=48000)
        if not full_day_json:
            return ""

        persona_context = "（普通26岁上班族女生）"
        if self.agents_path.exists():
            try:
                persona_context = self.agents_path.read_text(encoding="utf-8", errors="replace").strip()[:1200]
            except Exception:
                pass

        people_snips: list[str] = []
        if ds == today_str() and self.mem.people_dir.exists():
            for pf in sorted(self.mem.people_dir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)[:4]:
                people_snips.append(pf.read_text(encoding="utf-8", errors="replace")[:350])
        people_context = "\n---\n".join(people_snips) if people_snips else "（仅依据当天完整原始记录回顾，不引入其他日期信息）"

        prompt = self.prompts.render(
            "compiler.write_diary",
            ds=ds,
            persona_context=persona_context,
            full_day_json=full_day_json,
            people_context=people_context,
        )
        models: list[str] = []
        for m in (self.llm.compiler_model_name, self.llm.model_name, self.llm.fallback_model_name):
            if m and m not in models:
                models.append(m)
        for m_name in models:
            try:
                resp = await asyncio.wait_for(
                    self.llm.client.chat.completions.create(
                        model=m_name,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.82,
                        max_tokens=3072,
                    ),
                    timeout=75.0,
                )
                txt = str((resp.choices[0].message.content or "") if resp.choices else "").strip()
                txt = re.sub(r"^```(?:markdown|md)?\s*|\s*```$", "", txt, flags=re.I).strip()
                if txt and len(txt) >= 60:
                    self.mem.save_diary(ds, txt)
                    logger.info("[Diary] %s written (%d chars, model=%s)", ds, len(txt), m_name)
                    return txt
            except Exception as e:
                logger.warning("[Diary] %s (model=%s) failed: %r", ds, m_name, e)
        return ""

    async def lint_wiki(self) -> None:
        """Periodic LLM Wiki hygiene check: resolve contradictions, archive finished items, tidy links."""
        async with self._lock:
            prompt = self.prompts.render("compiler.lint_wiki", now_hm=now_dt().strftime("%Y-%m-%d %H:%M"))
            out = await self._run_with_fallback(prompt, max_turns=14, tag="WikiLint")
            if out is not None:
                await self.mem.mark_lint_done()
                logger.info("[WikiLint] done: %s", out[:120])
