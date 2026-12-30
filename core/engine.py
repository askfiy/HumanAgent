"""Generic Human-Agent Micro-Kernel powered by openai-agents SDK.

Zero hardcoded persona, zero hardcoded IM logic, zero bot self-awareness.
All Channels, Contexts, Actions, Tools, and MCP servers are registered externally.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any, Literal

from agents import Agent, FunctionTool, ModelSettings, Runner
from PIL import Image
from pydantic import BaseModel, Field
from agents.mcp import MCPServerStdio, MCPServerStreamableHttp

from .compiler import WikiCompiler
from .llm_factory import LLMRuntime
from .memory import MemorySystem, now_dt, today_str
from .prompts import CORE_PROMPTS_PATH, PromptStore
from .sanitizer import clean_speech, split_bubbles
from .protocols import (
    ActionProtocol,
    ActionResult,
    Attachment,
    ChannelProtocol,
    ContextProtocol,
    InboundEvent,
    VoiceProviderProtocol,
)

logger = logging.getLogger("human_agent.engine")

_IMAGE_REF_CUE_RE = re.compile(
    r"(?:这张图|那张图|图里|图上|图片|照片里|照片上|原图|拍得|拍的|上面写着|字写着|右下角|左下角|背景里|放大看|看清)",
    flags=re.I,
)


class ChatTurnOutput(BaseModel):
    """Structured per-turn output: emits live first-person feeling/mood/warmth before the reply in one single LLM pass."""

    inner_feeling: str = Field(
        description="角色第一人称的当下心境与私密小想法（25~80字，展示在情绪面板里；紧扣此刻对话真实闪过的心情、心动、吐槽或纠结，不复述旧背景）"
    )
    mood: str = Field(description="2~4字此刻情绪，如 开心、嘴硬心软、有点委屈、松弛")
    warmth: int = Field(ge=0, le=100, description="0~100 此刻对对方的真实温度")
    reply: str = Field(
        description="真正要发出去的微信口语（多条短气泡用换行隔开；若本轮已调用 send_voice 发语音或不想接话，严格填 [SILENT]）"
    )


def _unpack_turn_output(final_output: Any) -> tuple[str, str, str, int | None]:
    """Extracts (reply, inner_feeling, mood, warmth) from ChatTurnOutput or raw fallback text."""
    if isinstance(final_output, ChatTurnOutput):
        feeling = (final_output.inner_feeling or "").strip()
        if feeling.startswith(("[不提供", "（不提供", "无法提供")):
            feeling = ""
        return (
            str(final_output.reply or "").strip(),
            feeling,
            str(final_output.mood or "平静").strip()[:16],
            max(0, min(100, int(final_output.warmth))),
        )
    if isinstance(final_output, dict):
        feeling = str(final_output.get("inner_feeling") or final_output.get("thought") or "").strip()
        if feeling.startswith(("[不提供", "（不提供", "无法提供")):
            feeling = ""
        w_raw = final_output.get("warmth")
        w_val = max(0, min(100, int(w_raw))) if w_raw is not None else None
        return (
            str(final_output.get("reply") or "").strip(),
            feeling,
            str(final_output.get("mood") or "平静").strip()[:16],
            w_val,
        )
    return str(final_output or "").strip(), "", "", None


def _shrink_data_url(raw_b64: str, max_side: int = 768, quality: int = 80) -> str:
    """Compresses large inbound WeChat images to <=768px JPEG (~50KB) so vision & chat APIs stay fast."""
    s = (raw_b64 or "").strip()
    if not s:
        return ""
    b64_part = s.split(",", 1)[1] if s.startswith("data:") and "," in s else s
    try:
        raw = base64.b64decode(b64_part)
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return s if s.startswith("data:") else f"data:image/jpeg;base64,{s}"


class HumanAgentEngine:
    def __init__(
        self,
        *,
        agents_path: Path | None = None,
        background_path: Path | None = None,
        system_path: Path | None = None,
        prompts_path: Path | None = None,
        memory: MemorySystem,
        llm: LLMRuntime,
        self_display_name: str = "我",
        bot_aliases: list[str] | None = None,
        speech_check: bool = True,
    ) -> None:
        self.agents_path = Path(agents_path or background_path or "AGENTS.md")
        self.background_path = self.agents_path  # backwards-compatible alias
        self.system_path = Path(system_path) if system_path else None
        self.prompts = PromptStore(CORE_PROMPTS_PATH, prompts_path)
        self.mem = memory
        self.llm = llm
        self.compiler = WikiCompiler(memory, llm, prompts=self.prompts, agents_path=self.agents_path)
        self.self_display_name = self_display_name
        self.bot_aliases = [a for a in (bot_aliases or []) if a]
        self.speech_check = bool(speech_check)

        self.channel: ChannelProtocol | None = None
        self.voice_provider: VoiceProviderProtocol | None = None
        self.contexts: list[ContextProtocol] = []
        self.actions: dict[str, ActionProtocol] = {}
        self._mcp_configs: list[dict[str, Any]] = []
        self._mcp_servers: list[Any] = []

        # Per-chat concurrency, debounce, and non-swallowing queue
        self._ingest_locks: dict[str, asyncio.Lock] = {}
        self._chat_locks: dict[str, asyncio.Lock] = {}
        self._chat_versions: dict[str, int] = {}
        self._unreplied: dict[str, list[dict[str, Any]]] = {}
        self._batch_first_ts: dict[str, float] = {}
        self._pending_tasks: dict[str, asyncio.Task[Any]] = {}
        self._delta_tasks: dict[str, asyncio.Task[Any]] = {}
        self._bg_tasks: dict[str, asyncio.Task[Any]] = {}
        self._turns_since_delta: dict[str, int] = {}
        self._retry_counts: dict[str, int] = {}
        self._now_listeners: list[Any] = []

    # ── External Registration APIs ──

    def register_now_listener(self, fn: Any) -> None:
        """Registers an async callback invoked in the background whenever update_now commits a new state."""
        self._now_listeners.append(fn)

    def register_channel(self, channel: ChannelProtocol) -> None:
        self.channel = channel

    def set_voice_provider(self, provider: VoiceProviderProtocol) -> None:
        self.voice_provider = provider

    def register_context(self, ctx: ContextProtocol) -> None:
        self.contexts.append(ctx)

    def register_action(self, action: ActionProtocol) -> None:
        self.actions[action.name] = action

    def register_mcp(self, cfg: dict[str, Any]) -> None:
        self._mcp_configs.append(cfg)

    async def start_mcp_servers(self) -> None:
        for cfg in self._mcp_configs:
            kind = str(cfg.get("type") or "stdio").lower()
            name = str(cfg.get("name") or "mcp")
            try:
                if kind == "stdio":
                    srv = MCPServerStdio(
                        name=name,
                        params={
                            "command": str(cfg["command"]),
                            "args": list(cfg.get("args") or []),
                            "env": dict(cfg.get("env") or {}) or None,
                        },
                    )
                else:
                    srv = MCPServerStreamableHttp(
                        name=name,
                        params={"url": str(cfg["url"]), "headers": dict(cfg.get("headers") or {}) or None},
                    )
                await srv.connect()
                self._mcp_servers.append(srv)
                logger.info("Connected external MCP server: %s (%s)", name, kind)
            except Exception as e:
                logger.warning("Failed to connect MCP server %s: %r", name, e)

    async def stop_mcp_servers(self) -> None:
        for srv in self._mcp_servers:
            try:
                await srv.cleanup()
            except Exception:
                pass
        self._mcp_servers.clear()

    # ── Helpers for live hot-read awareness ──

    def read_agents(self) -> str:
        if self.agents_path.exists():
            return self.agents_path.read_text(encoding="utf-8").strip()
        return ""

    def read_background(self) -> str:
        """Backwards-compatible alias for read_agents()."""
        return self.read_agents()

    def build_static_prefix(self) -> str:
        """Static top-of-prompt prefix (AGENTS.md + optional SYSTEM.md) kept stable for LLM Prompt Prefix Caching."""
        blocks = [self.read_agents()]
        if self.system_path and self.system_path.exists():
            sys_txt = self.system_path.read_text(encoding="utf-8").strip()
            if sys_txt:
                blocks.append(sys_txt)
        return "\n\n".join(b for b in blocks if b)

    async def gather_contexts(self, env: dict[str, Any]) -> str:
        scope = str(env.get("scope") or "").strip()
        basic_lines: list[str] = []
        sections: list[str] = []
        for ctx in self.contexts:
            ctx_scopes = getattr(ctx, "scopes", None)
            if scope and ctx_scopes and scope not in ctx_scopes:
                continue
            try:
                txt = await ctx.get_text(env)
                if not txt or not txt.strip():
                    continue
                s = txt.strip()
                if "\n" not in s and not s.startswith("#"):
                    basic_lines.append(s if s.startswith("- ") else f"- {s}")
                elif s.startswith("## "):
                    sections.append(s)
                else:
                    # Promote leading "标题：" label of a multi-line block into a clean `## 标题` subheading
                    first, rest = s.split("\n", 1)
                    first_s = first.strip()
                    if first_s.startswith("#"):
                        sections.append(self.mem.normalize_embedded_md(s, base_level=2, strip_leading_h1=False))
                    elif first_s.endswith(("：", ":")):
                        sections.append(f"## {first_s.rstrip('：:')}\n{rest.strip()}")
                    else:
                        sections.append(s)
            except Exception as e:
                logger.debug("Context %s failed: %r", ctx.name, e)
        out: list[str] = []
        if basic_lines:
            out.append("## 基础实况\n" + "\n".join(basic_lines))
        out.extend(sections)
        return "\n\n".join(out)

    # Core high-frequency tools always exposed on turn 1 in active chat; all other tools are
    # dynamically loaded on-demand via `search_tools` (universal client-side deferred loading
    # using openai-agents' per-turn `FunctionTool.is_enabled`, works on ALL ChatCompletions models!).
    _CORE_CHAT_TOOLS: frozenset[str] = frozenset({
        "recall_memory",
        "web_search",
        "moltbook",
        "my_workspace",
        "vm_shell",
        "send_voice",
        "send_meme",
        "check_life_info",
        "update_personal_notes",
        "start_background_task",
    })
    _BG_EXCLUDED_ACTIONS: frozenset[str] = frozenset({
        "send_voice",
        "send_meme",
        "contact_person",
        "post_moment",
        "comment_moment",
        "add_friend",
    })

    def _build_kernel_tools(
        self,
        *,
        scope: str,
        env: dict[str, Any],
        collected_attachments: list[Attachment],
        flags: dict[str, Any],
    ) -> list[FunctionTool]:
        raw_tools: list[FunctionTool] = []
        is_group = bool(env.get("is_group", False))

        # 1. Built-in recall_memory (powered by Okapi BM25 index across all white-box memory)
        async def _recall(ctx: Any, args_json: str) -> str:
            args = json.loads(args_json or "{}")
            return self.mem.recall(
                str(args.get("target") or ""),
                date_filter=str(args.get("date") or ""),
                chat_id=str(env.get("chat_id") or ""),
            )

        raw_tools.append(
            FunctionTool(
                name="recall_memory",
                description="用 BM25 检索过往记忆（聊天原话/摘要/日记/人物卡/旧事），查日期(YYYY-MM-DD)、人名或关键词。",
                params_json_schema={
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "description": "关键词、日期(YYYY-MM-DD/YYYY-MM)、人名/群名或路径"},
                        "date": {"type": "string", "description": "可选：限定某天(YYYY-MM-DD)或某月(YYYY-MM)"},
                    },
                    "required": ["target"],
                },
                on_invoke_tool=_recall,
                strict_json_schema=False,
            )
        )

        # 2. Built-in update_now (LLM maintains her own live awareness, structured in_scene flag & wake clock)
        if scope != "background":
            async def _update_now(ctx: Any, args_json: str) -> str:
                args = json.loads(args_json or "{}")
                flags["updated_now"] = True
                in_sc = args.get("in_scene")
                cur_txt = str(args.get("current") or "发会儿呆")
                done_txt = str(args.get("done_append") or "")
                res = await self.mem.update_now(
                    current=cur_txt,
                    done_append=done_txt,
                    next_plan=str(args.get("next_plan") or ""),
                    next_check_minutes=int(args.get("next_check_minutes") or 40),
                    going_to_sleep=bool(args.get("going_to_sleep", False)),
                    in_scene=(bool(in_sc) if in_sc is not None else None),
                    scene_name=str(args.get("scene_name") or ""),
                )
                for fn in self._now_listeners:
                    try:
                        asyncio.create_task(fn(current=cur_txt, done_append=done_txt, env=env))
                    except Exception:
                        pass
                return res

            raw_tools.append(
                FunctionTool(
                    name="update_now",
                    description="更新此刻状态 now.md（正在做什么、是否外出活动、刚做完的事、待会儿打算及下次看手机时间）",
                    params_json_schema={
                        "type": "object",
                        "properties": {
                            "current": {"type": "string", "description": "此刻在哪、正在做什么（简短一句白话）"},
                            "done_append": {"type": "string", "description": "可选：刚完成翻篇的事"},
                            "next_plan": {"type": "string", "description": "待会儿想做什么"},
                            "next_check_minutes": {"type": "integer", "description": "多少分钟后再看手机（15~120）"},
                            "going_to_sleep": {"type": "boolean", "description": "仅 22:30 后真准备关灯睡觉设 true"},
                            "in_scene": {"type": "boolean", "description": "正身处进行中的外出/现场互动活动时设 true，否则 false"},
                            "scene_name": {"type": "string", "description": "in_scene=true 时的极简现场名"},
                        },
                        "required": ["current"],
                    },
                    on_invoke_tool=_update_now,
                    strict_json_schema=False,
                )
            )

            async def _update_personal_notes(ctx: Any, args_json: str) -> str:
                """Safely updates the active personal plans/decisions section inside wiki/self.md without touching background."""
                args = json.loads(args_json or "{}")
                action = str(args.get("action") or "add").strip().lower()
                item = clean_speech(str(args.get("item") or "")).strip(" -•")
                detail = clean_speech(str(args.get("detail") or "")).strip()
                if not item:
                    return "请提供具体事项 item。"

                sec_hdr = "## 正在推进的个人主线与待做决定"
                self_path = self.mem.wiki_dir / "self.md"
                raw_md = self_path.read_text(encoding="utf-8") if self_path.exists() else "# 关于我自己\n"
                lines = raw_md.splitlines()

                start_idx = -1
                end_idx = len(lines)
                for i, ln in enumerate(lines):
                    if ln.strip() == sec_hdr:
                        start_idx = i
                        for j in range(i + 1, len(lines)):
                            if lines[j].startswith("## "):
                                end_idx = j
                                break
                        break

                if start_idx == -1:
                    # Insert right after H1 title so it sits prominently at the top of self.md
                    ins = 1 if (lines and lines[0].startswith("# ")) else 0
                    prefix = lines[:ins]
                    suffix = lines[ins:]
                    bullets: list[str] = []
                else:
                    prefix = lines[:start_idx]
                    suffix = lines[end_idx:]
                    bullets = [ln for ln in lines[start_idx + 1 : end_idx] if ln.strip().startswith("- ")]

                md_date = now_dt().strftime("%m-%d")
                item_key = item[:14]
                if action == "done":
                    new_bullets = [b for b in bullets if item_key not in b and item not in b]
                    note_msg = f"完成个人主线「{item}」" + (f"：{detail}" if detail else "")
                    await self.mem.append_raw_note("personal_decision", note_msg)
                else:
                    entry = f"- {item}" + (f"：{detail}" if detail else "") + f"（{md_date}更新）"
                    replaced = False
                    new_bullets = []
                    for b in bullets:
                        if item_key in b or item in b:
                            new_bullets.append(entry)
                            replaced = True
                        else:
                            new_bullets.append(b)
                    if not replaced:
                        new_bullets.append(entry)
                    new_bullets = new_bullets[-8:]
                    await self.mem.append_raw_note("personal_decision", f"推进/更新个人决定：{entry[2:]}")

                body_block = [sec_hdr] + (new_bullets or ["- （暂无进行中的个人待办）"])
                rebuilt_parts = []
                if prefix:
                    rebuilt_parts.append("\n".join(prefix).rstrip())
                rebuilt_parts.append("\n".join(body_block))
                if suffix and any(s.strip() for s in suffix):
                    rebuilt_parts.append("\n".join(suffix).lstrip())
                self.mem.write_file("wiki/self.md", "\n\n".join(rebuilt_parts).strip() + "\n")
                return "已记进自己的个人主线档案（wiki/self.md）：" + (f"已划掉「{item}」" if action == "done" else f"「{item}」")

            raw_tools.append(
                FunctionTool(
                    name="update_personal_notes",
                    description=(
                        "记录、推进或完成你自己正在折腾的个人主线、新点子、做出的决定或查完资料的结论（写入 wiki/self.md），"
                        "让自己的生活和选择有连续性和后果，绝不光说不做。"
                    ),
                    params_json_schema={
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": ["add", "update", "done"],
                                "description": "add=记下新计划/新决定；update=更新已有主线的新进展或拍板结果；done=已完成划掉",
                            },
                            "item": {"type": "string", "description": "事项短标题（4~20字，如 2027-03续租与看房对比 / 照片小站第一版）"},
                            "detail": {"type": "string", "description": "具体进展、查到的关键数字、做出的决定或下一步动作（10~60字）"},
                        },
                        "required": ["action", "item"],
                    },
                    on_invoke_tool=_update_personal_notes,
                    strict_json_schema=False,
                )
            )

        # 2.5 Optional spontaneous "回马枪" afterthought & async background task callback (chat scope only)
        if scope == "chat":
            async def _afterthought(ctx: Any, args_json: str) -> str:
                args = json.loads(args_json or "{}")
                txt = clean_speech(str(args.get("text") or ""))
                delay = max(12.0, min(40.0, float(args.get("delay_seconds") or 18.0)))
                if txt:
                    flags["afterthought"] = (txt, delay)
                return "好的，如果对方没先回话，过一会儿会顺手补发这句"

            raw_tools.append(
                FunctionTool(
                    name="send_afterthought",
                    description="极偶尔使用：发完主回复后十几秒补发半句小补充（对方先回话则自动取消）。",
                    params_json_schema={
                        "type": "object",
                        "properties": {
                            "text": {"type": "string", "description": "过十几秒补发的短句（4~16字）"},
                            "delay_seconds": {"type": "integer", "description": "延迟秒数（15~35）"},
                        },
                        "required": ["text"],
                    },
                    on_invoke_tool=_afterthought,
                    strict_json_schema=False,
                )
            )

        if scope in ("chat", "idle"):

            async def _start_bg_task(ctx: Any, args_json: str) -> str:
                args = json.loads(args_json or "{}")
                goal = str(args.get("goal") or "").strip()
                if not goal:
                    return "请提供具体要在后台执行的目标 goal（写清要做什么、路径/链接和完成标准）"
                cid = str(env.get("chat_id") or "") or "__idle__"
                existing = self._bg_tasks.get(cid)
                if existing and not existing.done():
                    return "后台已经在跑上一个长任务了，完成后会自动回调汇报，不用重复派发。"
                flags["background_task"] = goal
                return (
                    "已挂起后台长任务（支持分段接力持续运行，不限任务类型）。"
                    + (
                        "你现在先自然简短回对方一句，后台跑完后会自动发新消息汇报结果。"
                        if scope == "chat"
                        else "后台跑完后会自动记录结果。"
                    )
                )

            raw_tools.append(
                FunctionTool(
                    name="start_background_task",
                    description=(
                        "派发通用异步后台长任务（不限任务类型：写代码/跑测试/部署、多步调研、翻看仓库或长网页、整理内容等）："
                        "挂到后台分段持续运行，完成后自动 callback 汇报结果，不阻塞当前聊天。"
                    ),
                    params_json_schema={
                        "type": "object",
                        "properties": {
                            "goal": {
                                "type": "string",
                                "description": "后台长任务目标，写清要做什么、相关路径/链接及完成标准",
                            },
                        },
                        "required": ["goal"],
                    },
                    on_invoke_tool=_start_bg_task,
                    strict_json_schema=False,
                )
            )

        # 3. All externally registered Actions matching this scope
        for act in self.actions.values():
            if scope == "background":
                if act.name in self._BG_EXCLUDED_ACTIONS:
                    continue
                if "chat" not in act.scopes and "idle" not in act.scopes:
                    continue
            else:
                if scope not in act.scopes:
                    continue
            if scope == "chat" and not is_group and act.name == "add_friend":
                continue
            if not act.is_available():
                continue

            def _make_handler(a: ActionProtocol):
                async def _invoke(ctx: Any, args_json: str) -> str:
                    try:
                        parsed = {} if args_json == "" else json.loads(args_json)
                    except (ValueError, TypeError):
                        return "参数解析失败，未执行动作"
                    if not isinstance(parsed, dict):
                        return "参数必须是 JSON 对象，未执行动作"
                    required = (a.input_schema or {}).get("required", [])
                    if any(key not in parsed for key in required):
                        return "缺少必填参数，未执行动作"
                    res: ActionResult = await a.run(parsed, env)
                    if res.attachments:
                        collected_attachments.extend(res.attachments)
                    if res.side_effects:
                        flags.update(res.side_effects)
                    return res.text or ("完成" if res.ok else "暂时没成")
                return _invoke

            raw_tools.append(
                FunctionTool(
                    name=act.name,
                    description=act.description,
                    params_json_schema=act.input_schema or {"type": "object", "properties": {}},
                    on_invoke_tool=_make_handler(act),
                    strict_json_schema=False,
                )
            )

        # 4. In active chat scope, enable universal client-side deferred tool loading via `search_tools`!
        if scope != "chat":
            return raw_tools

        core_tools: list[FunctionTool] = []
        deferred_tools: list[FunctionTool] = []
        unlocked: set[str] = set()
        catalog_lines: list[str] = []

        for t in raw_tools:
            if t.name in self._CORE_CHAT_TOOLS:
                core_tools.append(t)
            else:
                brief = re.split(r"[。！？\n；(（]", (t.description or "").strip())[0][:26]
                catalog_lines.append(f"- {t.name}: {brief}")
                t_name = t.name
                t.is_enabled = lambda _ctx, _ag, _n=t_name: _n in unlocked
                deferred_tools.append(t)

        if not deferred_tools:
            return core_tools

        deferred_by_name = {t.name: t for t in deferred_tools}

        async def _search_tools(ctx: Any, args_json: str) -> str:
            try:
                args = json.loads(args_json or "{}")
            except Exception:
                args = {}
            req_names = args.get("names") or []
            if isinstance(req_names, str):
                req_names = [x.strip() for x in re.split(r"[,，\s]+", req_names) if x.strip()]
            query = str(args.get("query") or "").strip().lower()

            matched: list[str] = []
            for nm in req_names:
                n_low = str(nm).strip().lower()
                if not n_low:
                    continue
                for k in deferred_by_name:
                    if k.lower() == n_low or n_low in k.lower():
                        if k not in matched:
                            matched.append(k)
            if query:
                tokens = [tok for tok in re.split(r"[\s,，/、]+", query) if tok]
                for k, tool_obj in deferred_by_name.items():
                    hay = f"{k} {tool_obj.description or ''}".lower()
                    if any(tok in hay for tok in tokens) and k not in matched:
                        matched.append(k)

            if not matched:
                return "未匹配到工具。可加载列表：\n" + "\n".join(catalog_lines)

            unlocked.update(matched)
            logger.info("[search_tools] Unlocked deferred tools for current turn: %s", matched)
            return f"已按需加载工具：{', '.join(matched)}，现在可以直接调用。"

        search_tool = FunctionTool(
            name="search_tools",
            description=(
                "按需加载以下扩展工具（加载后下一轮立即可调用）：\n"
                + "\n".join(catalog_lines)
            ),
            params_json_schema={
                "type": "object",
                "properties": {
                    "names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "要加载的精确工具名列表（如 ['take_photo'] 或 ['check_wallet']）",
                    },
                    "query": {
                        "type": "string",
                        "description": "可选：按功能关键词搜索并加载（如 '拍照' / '钱包' / '朋友圈'）",
                    },
                },
            },
            on_invoke_tool=_search_tools,
            strict_json_schema=False,
        )
        return [*core_tools, search_tool, *deferred_tools]

    # ── Queue & Concurrency Management (Zero Message Swallowing!) ──

    def _ingest_lock(self, chat_id: str) -> asyncio.Lock:
        return self._ingest_locks.setdefault(chat_id, asyncio.Lock())

    def _chat_lock(self, chat_id: str) -> asyncio.Lock:
        return self._chat_locks.setdefault(chat_id, asyncio.Lock())

    def is_chat_busy(self, chat_id: str, *, quiet_sec: float = 180.0) -> bool:
        if chat_id in self._unreplied or self._chat_lock(chat_id).locked():
            return True
        c = (self.mem._meta.get("chats") or {}).get(chat_id) or {}
        last_live = max(float(c.get("last_user_ts") or 0.0), float(c.get("last_bot_ts") or 0.0))
        return (time.time() - last_live) < quiet_sec

    def _consume_snapshot(self, chat_id: str, count: int) -> bool:
        """Consumes ONLY the exact `count` messages already processed; preserves newer arrivals."""
        buf = self._unreplied.get(chat_id)
        if not buf:
            self._unreplied.pop(chat_id, None)
            self._batch_first_ts.pop(chat_id, None)
            return False
        rem = buf[max(0, count):]
        if rem:
            self._unreplied[chat_id] = rem
            self._batch_first_ts[chat_id] = time.time()
            return True
        self._unreplied.pop(chat_id, None)
        self._batch_first_ts.pop(chat_id, None)
        return False

    # ── Inbound Message Entrypoint ──

    async def on_inbound_event(self, ev: InboundEvent) -> None:
        chat_id = ev.chat_id
        if not chat_id:
            return
        ver = self._chat_versions.get(chat_id, 0) + 1
        self._chat_versions[chat_id] = ver

        # Immediately ingest & persist raw media/text so nothing is ever lost
        await self._ingest_event(ev)

        # Cancel ONLY the pending debounce sleep timer (NEVER cancel an already-running LLM turn!)
        old = self._pending_tasks.get(chat_id)
        if old and not old.done():
            old.cancel()

        wait_sec = random.uniform(1.6, 2.4) if ev.is_group else random.uniform(0.9, 1.4)
        if ev.kind == "group_join":
            wait_sec = 1.0

        async def _debounce_timer() -> None:
            try:
                await asyncio.sleep(wait_sec)
            except asyncio.CancelledError:
                return
            self._pending_tasks.pop(chat_id, None)
            asyncio.create_task(self._process_chat_turn(chat_id, is_group=ev.is_group, target_version=ver))

        self._pending_tasks[chat_id] = asyncio.create_task(_debounce_timer())

    async def _ingest_event(self, ev: InboundEvent) -> None:
        async with self._ingest_lock(ev.chat_id):
            if ev.is_group and self.channel:
                c = self.mem.ensure_chat(ev.chat_id, is_group=True)
                if not c.get("members") or ev.kind == "group_join":
                    members = await self.channel.get_room_members(ev.chat_id)
                    if members:
                        self.mem.update_chat_members(ev.chat_id, members)

            text_val = (ev.text or "").strip()
            vision_url: str | None = None

            if ev.kind == "voice" and ev.raw_media_b64 and self.voice_provider:
                trans = await self.voice_provider.asr(ev.raw_media_b64)
                text_val = f"[语音] {trans}" if trans else "[发来一条没听清的语音]"
            elif ev.kind == "image" and ev.raw_media_b64:
                vision_url = _shrink_data_url(ev.raw_media_b64, max_side=768, quality=80)
                self.mem.cache_image(ev.chat_id, vision_url)
                desc = await self.llm.vision_inspect(
                    vision_url,
                    self.prompts.render("vision.describe_inbound", today=today_str()),
                )
                desc = clean_speech(re.sub(r"\s+", " ", desc))[:220]
                text_val = f"[图片：{desc}]" if desc else "[发来一张图片]"
                logger.info("[%s] Vision read inbound image: %s", ev.chat_id[:12], desc[:110])

            if not text_val:
                return

            is_at = ev.is_at_bot or any(a.lower() in text_val.lower() for a in self.bot_aliases)
            await self.mem.append_message(
                chat_id=ev.chat_id,
                is_group=ev.is_group,
                role="user",
                sender_id=ev.sender_id,
                sender_name=ev.sender_name,
                text=text_val,
                kind=ev.kind,
            )

            buf = self._unreplied.setdefault(ev.chat_id, [])
            if not buf:
                self._batch_first_ts[ev.chat_id] = time.time()
            buf.append(
                {
                    "sender_id": ev.sender_id,
                    "sender_name": ev.sender_name,
                    "text": text_val,
                    "kind": ev.kind,
                    "is_at": is_at or (ev.kind == "group_join"),
                    "vision_url": vision_url,
                }
            )
            if len(buf) > 15:
                self._unreplied[ev.chat_id] = buf[-15:]

    async def _process_chat_turn(self, chat_id: str, *, is_group: bool, target_version: int) -> None:
        if self._chat_versions.get(chat_id, 0) != target_version:
            return
        async with self._chat_lock(chat_id):
            async with self._ingest_lock(chat_id):
                if self._chat_versions.get(chat_id, 0) != target_version:
                    return
                snapshot = list(self._unreplied.get(chat_id) or [])
            if not snapshot:
                return

            latest = snapshot[-1]
            speaker_id = str(latest.get("sender_id") or "")
            speaker_name = str(latest.get("sender_name") or "朋友")
            any_at = any(bool(x.get("is_at")) for x in snapshot)
            any_voice = any(x.get("kind") == "voice" for x in snapshot)
            any_join = any(x.get("kind") == "group_join" for x in snapshot)
            batch_texts = [str(x.get("text") or "") for x in snapshot]

            # Active inbound image: attach fresh images from this turn; only re-attach a recent cached image (<5m)
            # when the user explicitly references the photo itself, and clearly label it as a previous photo!
            active_img: str | None = None
            is_fresh_img = False
            for item in snapshot:
                if item.get("vision_url"):
                    active_img = item["vision_url"]
                    is_fresh_img = True
            if not active_img:
                cached, age = self.mem.get_active_image(chat_id, max_age_sec=300.0)
                if cached and (age <= 180.0 or _IMAGE_REF_CUE_RE.search(" ".join(batch_texts))):
                    active_img = cached

            env = {
                "scope": "chat",
                "engine": self,
                "channel": self.channel,
                "memory": self.mem,
                "llm": self.llm,
                "voice_provider": self.voice_provider,
                "chat_id": chat_id,
                "is_group": is_group,
                "speaker_id": speaker_id,
                "speaker_name": speaker_name,
            }
            live_ctx = await self.gather_contexts(env)
            # Gapless 12-turn FIFO sliding window formatted as NATIVE multi-turn user/assistant messages!
            short_msgs = self.mem.get_fifo_window(chat_id, base_size=12, max_spill_buffer=5)
            oldest_short_ts = float(short_msgs[0].get("ts") or 0.0) if short_msgs else 0.0
            # In DM chat, `prior_sum` already bridges older per-chat summaries strictly BEFORE the live window
            prior_sum = self.mem.format_chat_summaries(chat_id, limit=8, before_ts=oldest_short_ts)
            mem_ctx = self.mem.build_memory_context(
                chat_id=chat_id,
                is_group=is_group,
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                include_today_summary=not bool(prior_sum and not is_group),
                compact_for_chat=True,
            )
            bg_txt = self.build_static_prefix()

            # Group vs DM situational framing (loaded from prompts.yaml)
            if is_group:
                c_meta = self.mem.ensure_chat(chat_id, is_group=True)
                m_names = [v for k, v in (c_meta.get("members") or {}).items() if k != (self.channel.self_id if self.channel else "")]
                size_note = (
                    self.prompts.render("chat.group_size_named", count=len(m_names) + 1, members="、".join(m_names[:10]))
                    if m_names
                    else self.prompts.render("chat.group_size_default")
                )
                if any_join:
                    scene_note = self.prompts.render("chat.scene_group_join", size_note=size_note)
                elif any_at:
                    scene_note = self.prompts.render("chat.scene_group_at", size_note=size_note)
                else:
                    scene_note = self.prompts.render("chat.scene_group_ambient", size_note=size_note)
            else:
                has_wiki = bool(self.mem._find_person_wiki(speaker_name, speaker_id or chat_id))
                msg_cnt = len(self.mem.get_short_messages(chat_id, limit=24))
                scene_key = "chat.scene_dm_stranger" if (not has_wiki or msg_cnt <= 8) else "chat.scene_dm_familiar"
                scene_note = self.prompts.render(scene_key, speaker_name=speaker_name)

            if any_voice:
                voice_hint = self.prompts.render("chat.voice_reply_hint")
            elif not is_group:
                voice_hint = self.prompts.render("chat.voice_dm_hint")
            else:
                voice_hint = ""

            # Only attach raw pixels directly to ChatAgent when chat model itself supports vision;
            # otherwise ChatAgent reads the rich `[图片：...]` description already produced by vision_model.
            attach_pixels = bool(active_img and self.llm.model_name == self.llm.vision_model_name)
            if attach_pixels and is_fresh_img:
                img_hint = self.prompts.render("chat.img_fresh_hint")
            elif attach_pixels:
                img_hint = self.prompts.render("chat.img_cached_hint")
            else:
                img_hint = ""

            joined_q = re.sub(r"[\s\W_]+", "", "".join(batch_texts or ""))
            has_recall_cue = bool(re.search(r"(姓|谁|哪|几|钱|啥时候|什么时候|记得|以前|之前|上次|昨天|前天|欠|账|卡|买过)", "".join(batch_texts or "")))
            auto_hits = (
                self.mem.auto_recall_for_turn(
                    batch_texts,
                    chat_id=chat_id,
                    exclude_after_ts=oldest_short_ts,
                    top_k=4,
                    max_chars=2400,
                )
                if (len(joined_q) >= 5 or has_recall_cue)
                else ""
            )
            prior_parts: list[str] = []
            if prior_sum:
                prior_parts.append(f"## 稍早聊过的前情摘要（仅作背景，若与下方最新对话有变化一律以最新对话为准）\n{prior_sum}")
            if auto_hits:
                prior_parts.append(f"## 相关历史原话（按需核实，已翻篇的事无需重提）\n{auto_hits}")
            prior_context = "\n\n".join(prior_parts)

            rhythm_hint, target_max_lines = self._sample_reply_rhythm(batch_texts, is_group=is_group)
            warmth_hint = ""
            if not is_group and hasattr(self.mem, "get_recent_inner_thoughts"):
                for it in reversed(self.mem.get_recent_inner_thoughts(limit=20)):
                    if str(it.get("chat_id") or "") == str(chat_id) and it.get("warmth") is not None:
                        warmth_hint = (
                            f"上一轮你对「{speaker_name}」的实时温度是 {int(it['warmth'])}/100，"
                            "本轮 `warmth` 请在此基础上随当下对话平滑自然微调（平时一般浮动 ±1~8，除非真有明显惊喜或踩雷，不要剧烈跳变）。"
                        )
                        break
            scene_bullets = "\n".join(
                f"- {s.strip()}" for s in (scene_note, voice_hint, img_hint, warmth_hint) if s and s.strip()
            )

            instructions = self.prompts.render(
                "chat.instructions",
                bg_txt=bg_txt,
                live_ctx=live_ctx,
                mem_ctx=mem_ctx,
                prior_context=prior_context,
                scene_bullets=scene_bullets,
                rhythm_hint=rhythm_hint,
            )
            instructions = re.sub(r"\n{3,}", "\n\n", instructions).strip()

            # Build true multi-turn [{"role": "user"|"assistant", "content": ...}] list with exact timestamps
            mt_items: list[dict[str, Any]] = []
            prev_ts = 0.0
            for m in short_msgs:
                role = "assistant" if m.get("role") == "assistant" else "user"
                mts = float(m.get("ts") or 0.0)
                gap_prefix = ""
                if prev_ts and mts - prev_ts >= 180:
                    gap_min = max(3, int((mts - prev_ts) // 60))
                    gap_lbl = f"约 {gap_min // 60} 小时 {gap_min % 60} 分钟" if gap_min >= 60 else f"约 {gap_min} 分钟"
                    gap_prefix = f"── 隔了{gap_lbl} ──\n"
                prev_ts = mts
                t_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(mts)) if mts > 0 else ""
                raw_txt = str(m.get("text") or "").strip()
                if not raw_txt:
                    continue
                if role == "assistant":
                    line = raw_txt
                else:
                    who = str(m.get("sender_name") or "对方")
                    line = f"{gap_prefix}[{t_str}] {who}: {raw_txt}" if t_str else f"{gap_prefix}{who}: {raw_txt}"
                if mt_items and mt_items[-1]["role"] == role:
                    mt_items[-1]["content"] = str(mt_items[-1]["content"]) + "\n" + line
                else:
                    mt_items.append({"role": role, "content": line})

            if not mt_items:
                mt_items = [{"role": "user", "content": f"[{time.strftime('%Y-%m-%d %H:%M')}] {speaker_name}: " + "\n".join(batch_texts)}]
            elif mt_items[0]["role"] == "assistant":
                mt_items.insert(0, {"role": "user", "content": "（接上文对话）"})
            if mt_items[-1]["role"] != "user":
                mt_items.append({"role": "user", "content": f"[{time.strftime('%Y-%m-%d %H:%M')}] {speaker_name}: " + "\n".join(batch_texts)})

            if attach_pixels and active_img:
                last_txt = str(mt_items[-1]["content"])
                mt_items[-1]["content"] = [
                    {"type": "input_text", "text": last_txt},
                    {"type": "input_image", "image_url": active_img},
                ]
            run_input: Any = mt_items

            collected_attachments: list[Attachment] = []
            flags: dict[str, Any] = {}
            tools = self._build_kernel_tools(scope="chat", env=env, collected_attachments=collected_attachments, flags=flags)

            chat_settings = ModelSettings(
                temperature=0.76,
                top_p=0.90,
                max_tokens=4096,
                extra_body=self.llm.extra_body("high"),
            )
            agent = Agent(
                name="ChatAgent",
                instructions=instructions,
                model=self.llm.chat_model(),
                model_settings=chat_settings,
                tools=tools,
                output_type=ChatTurnOutput,
                mcp_servers=self._mcp_servers,
            )

            raw_out = ""
            turn_feeling = ""
            turn_mood = ""
            turn_warmth: int | None = None
            try:
                res = await Runner.run(agent, run_input)
                raw_out, turn_feeling, turn_mood, turn_warmth = _unpack_turn_output(res.final_output)
            except Exception as e:
                logger.warning("[%s] Primary ChatAgent failed (%r), retrying/fallback...", chat_id[:12], e)
                try:
                    fb_agent = Agent(
                        name="ChatAgentFallback",
                        instructions=instructions,
                        model=self.llm.chat_model(use_fallback=True),
                        model_settings=chat_settings,
                        tools=tools,
                        output_type=ChatTurnOutput,
                        mcp_servers=self._mcp_servers,
                    )
                    res = await Runner.run(fb_agent, run_input)
                    raw_out, turn_feeling, turn_mood, turn_warmth = _unpack_turn_output(res.final_output)
                except Exception as e2:
                    logger.error("[%s] ChatAgent retry/fallback also failed: %r", chat_id[:12], e2)
                    # Schedule one clean delayed recovery retry if no newer message supersedes this turn
                    retries = self._retry_counts.get(chat_id, 0)
                    if retries < 2:
                        self._retry_counts[chat_id] = retries + 1
                        async def _recover(cid: str = chat_id, ig: bool = is_group, tv: int = target_version) -> None:
                            await asyncio.sleep(15.0)
                            if self._chat_versions.get(cid, 0) == tv and cid in self._unreplied:
                                logger.info("[%s] Retrying previously timed-out turn (attempt %d)...", cid[:12], retries + 1)
                                asyncio.create_task(self._process_chat_turn(cid, is_group=ig, target_version=tv))
                        asyncio.create_task(_recover())
                    return
            self._retry_counts.pop(chat_id, None)

            # If a newer message arrived while thinking (and we didn't just render an expensive photo/voice),
            # re-think cleanly with the newest message so we NEVER send a stale/half-cut reply!
            starvation_cap = 15.0 if is_group else 75.0
            batch_age = time.time() - float(self._batch_first_ts.get(chat_id) or time.time())
            if (
                self._chat_versions.get(chat_id, 0) != target_version
                and batch_age < starvation_cap
                and not collected_attachments
                and not flags.get("voice_sent_directly")
            ):
                logger.info("[%s] Newer message arrived while thinking (age=%.1fs), re-thinking cleanly!", chat_id[:12], batch_age)
                return

            # Consume ONLY the processed snapshot messages (never swallow newer arrivals!)
            has_more = self._consume_snapshot(chat_id, len(snapshot))

            if self.speech_check and raw_out and "[SILENT]" not in raw_out.upper():
                recent_bot_msgs = [
                    str(m.get("text") or "")
                    for m in short_msgs
                    if m.get("role") == "assistant" and str(m.get("text") or "").strip()
                ][-6:]
                raw_out = await self._polish_speech_if_needed(
                    raw_out,
                    batch_texts,
                    recent_bot_msgs,
                    rhythm_hint=rhythm_hint,
                    max_lines=target_max_lines,
                )

            bubbles = split_bubbles(raw_out)
            if self.channel:
                for idx, b in enumerate(bubbles):
                    if idx > 0 and self._chat_versions.get(chat_id, 0) != target_version:
                        logger.info("[%s] Interrupted mid-bubbles, pausing remaining bubbles.", chat_id[:12])
                        break
                    if idx > 0:
                        await asyncio.sleep(random.uniform(0.9, 2.0))
                    # Guard against LLM mimicking "[语音] ..." from chat history instead of invoking send_voice
                    m_voice_tag = re.match(r"^\s*[\[【]语音[\]】]\s*(.+)$", b, flags=re.S)
                    if m_voice_tag:
                        clean_vtxt = m_voice_tag.group(1).strip()
                        if clean_vtxt and self.voice_provider and not flags.get("voice_sent_directly"):
                            audio_bytes = await self.voice_provider.tts(clean_vtxt[:105])
                            if audio_bytes and await self.channel.send_voice(chat_id, audio_bytes, transcript=clean_vtxt):
                                flags["voice_sent_directly"] = True
                                await self.mem.append_message(
                                    chat_id=chat_id,
                                    is_group=is_group,
                                    role="assistant",
                                    sender_id="__self__",
                                    sender_name=self.self_display_name,
                                    text=f"[语音] {clean_vtxt}",
                                    kind="voice",
                                )
                                continue
                        b = clean_vtxt
                        if not b:
                            continue
                    ok = await self.channel.send_text(chat_id, b)
                    if ok:
                        await self.mem.append_message(
                            chat_id=chat_id,
                            is_group=is_group,
                            role="assistant",
                            sender_id="__self__",
                            sender_name=self.self_display_name,
                            text=b,
                            kind="text",
                        )

                # Deliver any image/voice attachments produced by external Actions/MCP tools
                for att in collected_attachments:
                    await asyncio.sleep(random.uniform(0.5, 1.1))
                    if att.kind == "image" and att.data_b64:
                        if await self.channel.send_image(chat_id, att.data_b64):
                            self.mem.cache_image(chat_id, _shrink_data_url(att.data_b64))
                            await self.mem.append_message(
                                chat_id=chat_id,
                                is_group=is_group,
                                role="assistant",
                                sender_id="__self__",
                                sender_name=self.self_display_name,
                                text=f"[发了照片:{att.caption or '日常照片'}]",
                                kind="image",
                            )
                    elif att.kind == "voice" and att.audio_bytes:
                        if await self.channel.send_voice(chat_id, att.audio_bytes, transcript=att.caption):
                            await self.mem.append_message(
                                chat_id=chat_id,
                                is_group=is_group,
                                role="assistant",
                                sender_id="__self__",
                                sender_name=self.self_display_name,
                                text=f"[语音] {att.caption}",
                                kind="voice",
                            )

            # Optional delayed "回马枪" afterthought (auto-cancelled if newer message arrives first!)
            aft = flags.get("afterthought")
            if isinstance(aft, tuple) and len(aft) == 2 and self.channel:
                aft_txt, aft_delay = aft
                asyncio.create_task(
                    self._send_afterthought_later(
                        chat_id=chat_id,
                        is_group=is_group,
                        target_version=target_version,
                        delay_sec=float(aft_delay),
                        content=str(aft_txt),
                    )
                )

            # Optional async background task + proactive callback when finished
            bg_goal = str(flags.get("background_task") or "").strip()
            if bg_goal and self.channel:
                existing_bg = self._bg_tasks.get(chat_id)
                if not existing_bg or existing_bg.done():
                    bg_task = asyncio.create_task(
                        self._run_background_task_and_callback(
                            chat_id=chat_id,
                            is_group=is_group,
                            speaker_id=speaker_id,
                            speaker_name=speaker_name,
                            goal=bg_goal,
                        )
                    )
                    self._bg_tasks[chat_id] = bg_task

            # Persist same-turn structured inner feeling directly (works for both text & voice turns, 0 extra LLM call!)
            c_name = speaker_name if not is_group else str(self.mem.ensure_chat(chat_id, True).get("name") or chat_id[:12])
            if not is_group and turn_feeling:
                bot_said_parts: list[str] = []
                v_tr = str(flags.get("voice_transcript") or "").strip()
                if v_tr:
                    bot_said_parts.append(f"[语音] {v_tr}")
                if bubbles:
                    bot_said_parts.extend(bubbles)
                if not bot_said_parts and collected_attachments:
                    bot_said_parts.append(f"[照片:{collected_attachments[0].caption or '照片'}]")
                if bot_said_parts:
                    await self.mem.append_inner_thought(
                        chat_id=chat_id,
                        speaker_name=speaker_name,
                        mood=turn_mood or "平静",
                        warmth=turn_warmth if turn_warmth is not None else 70,
                        thought=turn_feeling,
                        user_said="；".join(t for t in batch_texts[-3:] if t.strip()),
                        bot_said=" / ".join(bot_said_parts),
                        kind="chat",
                    )
            # Trigger FIFO spillover summary immediately once >= 6 messages slide out past the 12-turn active window!
            unsum_cnt = len(self.mem.get_unsummarized_messages(chat_id, limit=80))
            if unsum_cnt >= 18:
                self._turns_since_delta[chat_id] = 0
                asyncio.create_task(
                    self.compiler.ingest_chat_delta(
                        chat_id, chat_name=c_name, is_group=is_group, keep_recent=12, flush_all=False
                    )
                )
            else:
                self._schedule_delta_ingest(chat_id, chat_name=c_name, is_group=is_group)

            # If newer unread messages remained after snapshot slicing and no newer pending task exists, process them!
            if has_more:
                cur_v = self._chat_versions.get(chat_id, 0)
                asyncio.create_task(self._process_chat_turn(chat_id, is_group=is_group, target_version=cur_v))

    async def record_event_thought(
        self,
        *,
        event_summary: str,
        event_time: str = "",
        category: str = "life",
    ) -> dict[str, Any] | None:
        """Records the agent's authentic first-person inner reaction to an objective world event."""
        summary = (event_summary or "").strip()
        if not summary:
            return None
        try:
            parts: list[str] = []
            bg = (self.read_background() or "").strip()
            if bg:
                parts.append(bg)
            now_md = self.mem.read_now().strip() if hasattr(self.mem, "read_now") else ""
            if now_md:
                parts.append(now_md)
            self_context = "\n\n".join(parts) or "（普通日常）"

            # Only compare against recent world_event thoughts (never bleed old chat drama into ambient world events!)
            recent_items = self.mem.get_recent_inner_thoughts(limit=15) if hasattr(self.mem, "get_recent_inner_thoughts") else []
            recent_lines = [
                f"- ({it.get('time', '')}) {str(it.get('thought', '')).strip()}"
                for it in recent_items
                if str(it.get("kind") or "") == "world_event" and str(it.get("thought") or "").strip()
            ][-4:]
            prompt = self.prompts.render(
                "chat.event_inner_thought",
                self_context=self_context,
                recent_thoughts="\n".join(recent_lines) if recent_lines else "（暂无）",
                event_time=event_time or time.strftime("%H:%M"),
                event_summary=summary[:420],
            )
            if not prompt:
                return None
            model_name = str(getattr(self.llm, "compiler_model_name", "") or self.llm.model_name).strip()
            extra = {"reasoning_effort": "low"} if "gpt-" in model_name.lower() else None
            kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.78,
                "max_tokens": 1200,
            }
            if extra:
                kwargs["extra_body"] = extra
            resp = await asyncio.wait_for(
                self.llm.client.chat.completions.create(**kwargs),
                timeout=25.0,
            )
            raw = str((resp.choices[0].message.content or "") if resp.choices else "").strip()
            if not raw:
                return None
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I).strip()
            obj = json.loads(cleaned)
            if isinstance(obj, dict) and obj.get("thought"):
                mood = str(obj.get("mood") or "有感")
                thought = str(obj.get("thought") or "").strip()
                await self.mem.append_inner_thought(
                    chat_id="__world_event__",
                    speaker_name="现实见闻",
                    mood=mood,
                    warmth=None,
                    thought=thought,
                    user_said=summary,
                    bot_said="",
                    kind="world_event",
                )
                logger.info("[EventInnerThought][%s] (%s) %s", event_time or category, mood, thought)
                return {"mood": mood, "thought": thought}
        except Exception as e:
            logger.debug("[EventInnerThought] skipped: %r", e)
        return None

    _SUBSTANTIVE_CUE_RE = re.compile(
        r"(怎么看|怎么办|选哪个|选什么|决定|商量|方案|价格|对比|为什么|觉得呢|靠谱|建议|打算|规划|认真|查一下|搜一下|算一下|模型|房租|工作|跳槽|主意|意见|想法|分析)"
    )

    @classmethod
    def _sample_reply_rhythm(cls, batch_texts: list[str], *, is_group: bool = False) -> tuple[str, int]:
        """Samples a natural human IM reply cadence while giving full room for substantive opinions/decisions."""
        joined = " ".join(t.strip() for t in (batch_texts or []) if t.strip())
        ulen = len(joined)
        r = random.random()
        if is_group:
            if r < 0.55:
                return "只回 1 句很短的碎话（4~14 字），说完就停，不解释不铺垫", 1
            if r < 0.90:
                return "随手回 1~2 句简短大白话，不写比喻点评和收尾交代", 2
            return "轻快回 2 句自然口语，绝不凑三段论", 2
        if cls._SUBSTANTIVE_CUE_RE.search(joined) or ulen >= 60:
            return "正在聊正事、做决定或交换观点：自然用 2~3 条口语把你的真实立场、依据和具体方案说透，有态度不敷衍，绝不敷衍甩回给对方", 3
        if ulen >= 38:
            if r < 0.65:
                return "随手回 1~2 句有内容的大白话，直接亮出自己的想法，不写空洞套话", 2
            return "自然聊 2~3 句口语，把想法说清楚，松弛但有主见", 3
        if r < 0.35:
            return "只回 1 句很短的碎话（4~14 字），随手敲完就停，绝不补第二句或收尾交代", 1
        if r < 0.78:
            return "随手回 1~2 句短话（每句 6~18 字），有话直说，不写比喻点评和售后交代", 2
        return "自然展开说 2~3 句口语，松弛鲜活，可以顺口带出自己的小主意或新话题", 3

    async def _polish_speech_if_needed(
        self,
        draft: str,
        batch_texts: list[str],
        recent_bot_msgs: list[str] | None = None,
        *,
        rhythm_hint: str = "",
        max_lines: int = 2,
    ) -> str:
        """Stage-2 Think->Speak WeChat Realizer: compresses AI essays into natural short human IM bubbles."""
        draft_lines = [clean_speech(ln) for ln in (draft or "").splitlines() if clean_speech(ln)]
        cleaned_draft = "\n".join(draft_lines)
        # Preserve fresh 1-3 line replies (<160 chars) verbatim so opinions, trade-offs & backbone are never sanded flat!
        if len(draft_lines) <= 3 and len(cleaned_draft) < 160:
            return draft
        recent_user = "\n".join(f"- {t[:120]}" for t in (batch_texts or [])[-3:] if t.strip()) or "（无）"
        recent_bot = "\n".join(f"- {t[:100]}" for t in (recent_bot_msgs or [])[-6:] if t.strip()) or "（无）"
        prompt = self.prompts.render(
            "chat.speech_check",
            recent_bot=recent_bot,
            recent_user=recent_user,
            rhythm_hint=rhythm_hint or "随手回 1~2 句短话，简短直接",
            draft=cleaned_draft,
        )
        if not prompt:
            return draft
        model_name = str(getattr(self.llm, "compiler_model_name", "") or self.llm.model_name).strip()
        try:
            extra = {"reasoning_effort": "low"} if "gpt-" in model_name.lower() else None
            kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.45,
                "max_tokens": 900,
            }
            if extra:
                kwargs["extra_body"] = extra
            resp = await asyncio.wait_for(
                self.llm.client.chat.completions.create(**kwargs),
                timeout=15.0,
            )
            out = str((resp.choices[0].message.content or "") if resp.choices else "").strip()
            if not out or out.upper().startswith("PASS"):
                return draft
            if out.upper().startswith("FIX|"):
                fixed = out.split("|", 1)[1].strip()
                # Allow trimming redundant caretaking closers down to a crisp 1-liner while guarding against empty/meta leaks
                if (
                    fixed
                    and len(fixed) >= 2
                    and 0.22 * len(cleaned_draft) <= len(fixed) <= 1.5 * len(cleaned_draft) + 10
                    and not any(bad in fixed.lower() for bad in ("ai", "大模型", "提示词", "机器人", "草稿"))
                ):
                    logger.info("[SpeechCheck] Fixed reply: %r -> %r", cleaned_draft[:60], fixed[:60])
                    return fixed
        except Exception as e:
            logger.debug("[SpeechCheck] Skipped due to %r", e)
        return draft

    async def _send_afterthought_later(
        self,
        *,
        chat_id: str,
        is_group: bool,
        target_version: int,
        delay_sec: float,
        content: str,
    ) -> None:
        try:
            await asyncio.sleep(max(12.0, min(40.0, delay_sec)))
        except asyncio.CancelledError:
            return
        if self._chat_versions.get(chat_id, 0) != target_version or not self.channel:
            return
        txt = clean_speech(content)
        if not txt:
            return
        if await self.channel.send_text(chat_id, txt):
            await self.mem.append_message(
                chat_id=chat_id,
                is_group=is_group,
                role="assistant",
                sender_id="__self__",
                sender_name=self.self_display_name,
                text=txt,
                kind="text",
            )
            logger.info("[%s] Sent delayed afterthought: %s", chat_id[:12], txt[:60])

    async def _run_background_task_and_callback(
        self,
        *,
        chat_id: str,
        is_group: bool,
        speaker_id: str,
        speaker_name: str,
        goal: str,
    ) -> None:
        """Runs a multi-step research/browse task off the chat lock, then proactively reports back."""
        cur_task = asyncio.current_task()
        logger.info("[%s] Starting async background task: %s", chat_id[:12], goal[:100])
        try:
            env = {
                "scope": "background",
                "engine": self,
                "channel": self.channel,
                "memory": self.mem,
                "llm": self.llm,
                "voice_provider": self.voice_provider,
                "chat_id": chat_id,
                "is_group": is_group,
                "speaker_id": speaker_id,
                "speaker_name": speaker_name,
            }
            collected_attachments: list[Attachment] = []
            flags: dict[str, Any] = {}
            worker_tools = self._build_kernel_tools(
                scope="background",
                env=env,
                collected_attachments=collected_attachments,
                flags=flags,
            )
            worker_instr = self.prompts.render(
                "background_task.worker_instructions",
                self_name=self.self_display_name,
                speaker_name=speaker_name,
            )

            # Give BackgroundWorker recent chat context + recently mentioned/browsed URLs
            recent_bg_txt = ""
            url_set: list[str] = []
            if chat_id and chat_id != "__idle__":
                recent_for_bg = self.mem.get_short_messages(chat_id, limit=12)
                recent_bg_txt = "\n".join(
                    f"[{m.get('time', '')}] {m.get('sender_name') or m.get('role', '')}: {m.get('text', '')}"
                    for m in recent_for_bg
                )
                for m in reversed(self.mem.get_short_messages(chat_id, limit=40)):
                    for u in re.findall(r"https?://[^\s<>\"'（）()，。]+", str(m.get("text") or "")):
                        if u not in url_set:
                            url_set.append(u)
            try:
                raw_path = self.mem._raw_path_for(today_str())
                if raw_path.exists():
                    for raw_ln in reversed(raw_path.read_text(encoding="utf-8", errors="replace").splitlines()[-200:]):
                        for u in re.findall(r"https?://[^\s<>\"'（）()，。\\]+", raw_ln):
                            if "127.0.0.1" in u or "localhost" in u:
                                continue
                            if u not in url_set:
                                url_set.append(u)
                        if len(url_set) >= 8:
                            break
            except Exception:
                pass
            url_block = ("\n\n【近期相关链接】\n" + "\n".join(f"- {u}" for u in url_set[:8])) if url_set else ""

            # Codex-style continuous single while-loop with token-threshold in-place compaction & stall guard
            tool_map: dict[str, FunctionTool] = {}
            openai_tools: list[dict[str, Any]] = []
            for t in worker_tools:
                if isinstance(t, FunctionTool) and t.name != "search_tools":
                    tool_map[t.name] = t
                    openai_tools.append(
                        {
                            "type": "function",
                            "function": {
                                "name": t.name,
                                "description": t.description,
                                "parameters": t.params_json_schema,
                            },
                        }
                    )

            initial_user_msg = (
                f"【后台长任务目标】\n{goal}"
                f"{url_block}"
                + (f"\n\n【最近聊天上下文】\n{recent_bg_txt}" if recent_bg_txt else "")
            )
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": worker_instr},
                {"role": "user", "content": initial_user_msg},
            ]

            def _estimate_chars(msgs: list[dict[str, Any]]) -> int:
                total = 0
                for m in msgs:
                    total += len(str(m.get("content") or ""))
                    for tc in (m.get("tool_calls") or []):
                        fn = tc.get("function") or {}
                        total += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or ""))
                return total

            async def _compact_in_place(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
                if len(msgs) <= 10:
                    return msgs
                # Find a clean boundary near the tail so we never split assistant(tool_calls) from its tool responses
                keep_start = max(2, len(msgs) - 8)
                while keep_start > 2 and msgs[keep_start].get("role") == "tool":
                    keep_start -= 1
                if keep_start <= 3:
                    return msgs
                middle = msgs[2:keep_start]
                digest_lines: list[str] = []
                for m in middle:
                    role = m.get("role")
                    if role == "assistant" and m.get("tool_calls"):
                        calls = ", ".join(
                            f"{(tc.get('function') or {}).get('name')}({str((tc.get('function') or {}).get('arguments') or '')[:120]})"
                            for tc in m["tool_calls"]
                        )
                        digest_lines.append(f"[assistant调用工具] {calls}")
                    elif role == "tool":
                        digest_lines.append(f"[tool返回] {str(m.get('content') or '')[:500]}")
                    else:
                        digest_lines.append(f"[{role}] {str(m.get('content') or '')[:400]}")
                raw_digest = "\n".join(digest_lines)[-18000:]
                compact_prompt = (
                    "请把下面这段正在进行中的长任务历史工具调用压缩成一段极简客观的交接摘要（300~700字）：\n"
                    "保留：已完成哪些步骤、修改/创建了哪些文件、已跑过哪些命令及真实输出、当前卡点与剩余待办；严禁编造。\n\n"
                    f"{raw_digest}"
                )
                summary_txt = ""
                try:
                    c_resp = await self.llm.client.chat.completions.create(
                        model=self.llm.compiler_model_name or self.llm.model_name,
                        messages=[{"role": "user", "content": compact_prompt}],
                        temperature=0.1,
                        max_tokens=900,
                    )
                    summary_txt = str((c_resp.choices[0].message.content or "") if c_resp.choices else "").strip()
                except Exception as ce:
                    logger.warning("[%s] Background compaction failed (%r), using deterministic tail.", chat_id[:12], ce)
                if not summary_txt:
                    summary_txt = raw_digest[-2500:]
                compacted_msg = {
                    "role": "user",
                    "content": f"【前序长任务过程已自动压缩交接（上下文清理完成，请接着往下做）】\n{summary_txt}",
                }
                logger.info("[%s] Background compacted %d middle msgs -> %d chars", chat_id[:12], len(middle), len(summary_txt))
                return [msgs[0], msgs[1], compacted_msg] + msgs[keep_start:]

            COMPACT_CHAR_THRESHOLD = 120_000
            MAX_WALL_SEC = 4 * 3600  # 4 hours safety ceiling
            start_ts = time.time()
            turn_idx = 0
            last_call_sig = ""
            repeat_sig_count = 0
            findings = ""

            while True:
                if time.time() - start_ts > MAX_WALL_SEC:
                    findings = f"后台长任务已连续运行超过 4 小时（共 {turn_idx} 轮），已自动暂停并汇报当前进度。"
                    break

                if _estimate_chars(messages) > COMPACT_CHAR_THRESHOLD:
                    messages = await _compact_in_place(messages)

                turn_idx += 1
                resp = None
                last_err: Exception | None = None
                models_to_try = [self.llm.model_name]
                if self.llm.fallback_model_name and self.llm.fallback_model_name not in models_to_try:
                    models_to_try.append(self.llm.fallback_model_name)

                for m_name in models_to_try:
                    try:
                        kwargs: dict[str, Any] = {
                            "model": m_name,
                            "messages": messages,
                            "temperature": 0.3,
                            "max_tokens": 1800,
                        }
                        if openai_tools:
                            kwargs["tools"] = openai_tools
                        eb = self.llm.extra_body("low") if m_name == self.llm.model_name else None
                        if eb:
                            kwargs["extra_body"] = eb
                        resp = await self.llm.client.chat.completions.create(**kwargs)
                        break
                    except Exception as e:
                        last_err = e
                        logger.warning("[%s] Background turn %d (%s) failed: %r", chat_id[:12], turn_idx, m_name, e)

                if resp is None or not resp.choices:
                    findings = f"后台长任务在第 {turn_idx} 轮请求模型失败（{type(last_err).__name__ if last_err else 'Empty'}），已中止。"
                    break

                msg = resp.choices[0].message
                tool_calls = list(msg.tool_calls or [])
                if not tool_calls:
                    findings = str(msg.content or "").strip()
                    logger.info("[%s] Background task naturally completed in %d turns.", chat_id[:12], turn_idx)
                    break

                assistant_entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments or "{}",
                            },
                        }
                        for tc in tool_calls
                    ],
                }
                messages.append(assistant_entry)

                call_sigs: list[str] = []
                for tc in tool_calls:
                    t_name = tc.function.name
                    t_args = tc.function.arguments or "{}"
                    call_sigs.append(f"{t_name}:{t_args}")
                    fn_tool = tool_map.get(t_name)
                    if fn_tool is None:
                        t_out = f"未知工具: {t_name}"
                    else:
                        try:
                            t_out = str(await fn_tool.on_invoke_tool(None, t_args))
                        except Exception as te:
                            t_out = f"工具 {t_name} 执行异常: {te}"
                    if len(t_out) > 8000:
                        t_out = t_out[:2500] + "\n...[中间输出过长已截断]...\n" + t_out[-5000:]
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": t_out,
                        }
                    )

                cur_sig = "|".join(call_sigs)
                if cur_sig == last_call_sig:
                    repeat_sig_count += 1
                else:
                    last_call_sig = cur_sig
                    repeat_sig_count = 0
                if repeat_sig_count >= 4:
                    logger.warning("[%s] Background stall guard triggered at turn %d", chat_id[:12], turn_idx)
                    findings = f"后台长任务连续 5 轮重复相同调用（{call_sigs[0][:80]}），已触发防死循环熔断并汇报当前状态。"
                    break

            if not findings:
                findings = "后台长任务已执行完毕，但未产生文本输出。"

            logger.info("[%s] Background task finished (%d chars), firing proactive callback...", chat_id[:12], len(findings))
            await self.mem.append_raw_note("background_task", f"后台任务({goal[:60]})：{findings[:360]}")

            if not self.channel or chat_id == "__idle__":
                return

            # Acquire chat lock only for the final proactive callback so we never collide with live replies
            async with self._chat_lock(chat_id):
                cb_env = dict(env, scope="chat")
                live_ctx = await self.gather_contexts(cb_env)
                mem_ctx = self.mem.build_memory_context(
                    speaker_id=speaker_id,
                    speaker_name=speaker_name,
                    chat_id=chat_id,
                    is_group=is_group,
                    compact_for_chat=True,
                )
                bg_txt = self.build_static_prefix()
                cb_short = self.mem.get_short_messages(chat_id, limit=12)
                recent_lines = "\n".join(
                    f"[{m.get('time', '')}] {m.get('sender_name') or m.get('role', '')}: {m.get('text', '')}"
                    for m in cb_short
                )
                cb_instr = self.prompts.render(
                    "background_task.callback_instructions",
                    bg_txt=bg_txt,
                    live_ctx=live_ctx,
                    mem_ctx=mem_ctx,
                    goal=goal,
                    findings=findings[:2000],
                    speaker_name=speaker_name,
                )
                cb_input = f"【最近聊天记录】\n{recent_lines}\n\n现在后台长任务已经跑完了，请主动发 1~3 条自然微信消息把真实结果跟「{speaker_name}」说一下："
                cb_settings = ModelSettings(temperature=0.72, top_p=0.86, max_tokens=900)
                cb_agent = Agent(
                    name="BackgroundCallbackResponder",
                    instructions=cb_instr,
                    model=self.llm.chat_model(),
                    model_settings=cb_settings,
                    tools=[],
                    output_type=ChatTurnOutput,
                )
                cb_feeling, cb_mood, cb_warmth = "", "", None
                try:
                    cb_res = await Runner.run(cb_agent, cb_input, max_turns=2)
                    raw_cb, cb_feeling, cb_mood, cb_warmth = _unpack_turn_output(cb_res.final_output)
                except Exception as e:
                    logger.warning("[%s] BackgroundCallback primary failed (%r), retrying fallback...", chat_id[:12], e)
                    fb_cb = Agent(
                        name="BackgroundCallbackFallback",
                        instructions=cb_instr,
                        model=self.llm.chat_model(use_fallback=True),
                        model_settings=cb_settings,
                        tools=[],
                        output_type=ChatTurnOutput,
                    )
                    cb_res = await Runner.run(fb_cb, cb_input, max_turns=2)
                    raw_cb, cb_feeling, cb_mood, cb_warmth = _unpack_turn_output(cb_res.final_output)

                reply = clean_speech(raw_cb)
                if not reply or "[SILENT]" in reply.upper():
                    return
                if self.speech_check:
                    recent_bot_msgs = [
                        str(m.get("text") or "")
                        for m in cb_short
                        if m.get("role") == "assistant" and str(m.get("text") or "").strip()
                    ][-6:]
                    reply = await self._polish_speech_if_needed(
                        reply,
                        [f"[后台看完回调] {goal[:80]}"],
                        recent_bot_msgs,
                        rhythm_hint="刚看完来主动跟对方聊，自然拆成 1~3 条松弛口语短句",
                        max_lines=3,
                    )
                bubbles = split_bubbles(reply)[:3]
                sent_bubbles: list[str] = []
                for idx, b in enumerate(bubbles):
                    if idx > 0:
                        await asyncio.sleep(random.uniform(0.6, 1.5))
                    if await self.channel.send_text(chat_id, b):
                        sent_bubbles.append(b)
                        await self.mem.append_message(
                            chat_id=chat_id,
                            is_group=is_group,
                            role="assistant",
                            sender_id="__self__",
                            sender_name=self.self_display_name,
                            text=b,
                            kind="text",
                            proactive=True,
                        )
                for att in collected_attachments:
                    if att.kind == "image" and att.data_b64:
                        await asyncio.sleep(random.uniform(0.5, 1.0))
                        if await self.channel.send_image(chat_id, att.data_b64):
                            self.mem.cache_image(chat_id, _shrink_data_url(att.data_b64))
                            await self.mem.append_message(
                                chat_id=chat_id,
                                is_group=is_group,
                                role="assistant",
                                sender_id="__self__",
                                sender_name=self.self_display_name,
                                text=f"[发了照片:{att.caption or '网页截图'}]",
                                kind="image",
                                proactive=True,
                            )

                if not is_group and sent_bubbles and cb_feeling:
                    await self.mem.append_inner_thought(
                        chat_id=chat_id,
                        speaker_name=speaker_name,
                        mood=cb_mood or "平静",
                        warmth=cb_warmth if cb_warmth is not None else 75,
                        thought=cb_feeling,
                        user_said=f"[后台看完主动汇报] {goal[:60]}",
                        bot_said=" / ".join(sent_bubbles),
                        kind="chat",
                    )
                c_name = speaker_name if not is_group else str(self.mem.ensure_chat(chat_id, True).get("name") or chat_id[:12])
                self._schedule_delta_ingest(chat_id, chat_name=c_name, is_group=is_group)
                logger.info("[%s] Proactive background callback sent (%d bubbles).", chat_id[:12], len(sent_bubbles))
        except asyncio.CancelledError:
            logger.info("[%s] Background task cancelled.", chat_id[:12])
        except Exception as e:
            logger.error("[%s] Background task callback failed: %r", chat_id[:12], e, exc_info=True)
        finally:
            if self._bg_tasks.get(chat_id) is cur_task:
                self._bg_tasks.pop(chat_id, None)

    def _schedule_delta_ingest(self, chat_id: str, *, chat_name: str, is_group: bool) -> None:
        old = self._delta_tasks.get(chat_id)
        if old and not old.done():
            old.cancel()

        async def _later() -> None:
            try:
                await asyncio.sleep(180.0)  # 3 min of quiet
            except asyncio.CancelledError:
                return
            self._turns_since_delta[chat_id] = 0
            await self.compiler.ingest_chat_delta(
                chat_id, chat_name=chat_name, is_group=is_group, keep_recent=12, flush_all=True
            )

        self._delta_tasks[chat_id] = asyncio.create_task(_later())

    # ── Idle / Self-Driven Wake Turn (called by LifeScheduler) ──

    async def bootstrap_now_if_blank(self) -> None:
        """If now.md still holds the blank starter placeholder, quietly infer a grounded initial activity without messaging anyone."""
        if "刚拿起手机看一眼，挺放松的" not in self.mem.read_now():
            return
        env = {"engine": self, "channel": self.channel, "memory": self.mem, "llm": self.llm}
        live_ctx = await self.gather_contexts(env)
        bg_txt = self.build_static_prefix()
        flags: dict[str, Any] = {}
        tools = [t for t in self._build_kernel_tools(scope="idle", env=env, collected_attachments=[], flags=flags) if t.name == "update_now"]
        agent = Agent(
            name="NowBootstrap",
            instructions=self.prompts.render("bootstrap_now.instructions", bg_txt=bg_txt, live_ctx=live_ctx),
            model=self.llm.chat_model(),
            model_settings=ModelSettings(temperature=0.70, top_p=0.84, max_tokens=600),
            tools=tools,
        )
        try:
            await Runner.run(agent, self.prompts.render("bootstrap_now.user_prompt"), max_turns=3)
            logger.info("[NowBootstrap] Initialized live now.md cleanly.")
        except Exception as e:
            logger.debug("[NowBootstrap] skipped: %r", e)

    async def run_idle_wake(self) -> str:
        """Runs one self-driven wake cycle via openai-agents: update now.md + self-schedule next check + optional idle actions."""
        env = {
            "scope": "idle",
            "engine": self,
            "channel": self.channel,
            "memory": self.mem,
            "llm": self.llm,
            "voice_provider": self.voice_provider,
            "chat_id": "",
            "is_group": False,
            "speaker_id": "",
            "speaker_name": "",
        }
        live_ctx = await self.gather_contexts(env)
        mem_ctx = self.mem.build_memory_context()
        social_facts = self.mem.build_social_facts()
        bg_txt = self.build_static_prefix()

        instructions = self.prompts.render(
            "idle_wake.instructions",
            bg_txt=bg_txt,
            live_ctx=live_ctx,
            mem_ctx=mem_ctx,
            social_facts=social_facts,
        )

        collected_attachments: list[Attachment] = []
        flags: dict[str, Any] = {}
        tools = self._build_kernel_tools(scope="idle", env=env, collected_attachments=collected_attachments, flags=flags)

        agent = Agent(
            name="IdleAgent",
            instructions=instructions,
            model=self.llm.chat_model(),
            model_settings=ModelSettings(temperature=0.72, top_p=0.84, max_tokens=1500),
            tools=tools,
            mcp_servers=self._mcp_servers,
        )

        try:
            res = await Runner.run(agent, self.prompts.render("idle_wake.user_prompt"), max_turns=16)
            summary = str(res.final_output or "").strip()
        except Exception as e:
            logger.warning("[IdleWake] failed: %r", e)
            # Push next check back 30 min on transient error
            await self.mem.postpone_wake_after_chat(min_minutes=30)
            return ""

        # Optional async background task launched from idle_wake
        bg_goal = str(flags.get("background_task") or "").strip()
        if bg_goal:
            existing_bg = self._bg_tasks.get("__idle__")
            if not existing_bg or existing_bg.done():
                bg_task = asyncio.create_task(
                    self._run_background_task_and_callback(
                        chat_id="__idle__",
                        is_group=False,
                        speaker_id="",
                        speaker_name=self.self_display_name,
                        goal=bg_goal,
                    )
                )
                self._bg_tasks["__idle__"] = bg_task

        # If model forgot to call update_now, still advance wake clock gracefully (35-55 min)
        if not flags.get("updated_now"):
            await self.mem.postpone_wake_after_chat(min_minutes=random.randint(35, 55))

        logger.info("[IdleWake] done: %s", summary[:120])
        return summary
