"""On-demand Perception Skill Self-Loader (`check_life_info`).

Keeps the active chat system prompt razor-lean by loading non-core perception layers
(today's outfit, daily meal plan, trending hot topics, full today's world events/arcs)
only when the agent actually needs them during a conversation.
"""
from __future__ import annotations

from typing import Any

from core.protocols import ActionResult


class PerceptionSkillAction:
    name = "check_life_info"
    description = (
        "按需自加载今日生活感知信息（零延迟）：查自己今天穿了什么（outfit）、今日三餐/饮品安排（meals）、"
        "今天刷到的热搜/B站热议（hot_topics）、今天全天经历的小插曲与生活支线（today_events），或一次全查（all）。"
        "聊到穿搭、吃什么、热搜八卦或今天稍早的事时再调，平时闲聊不用调。"
    )
    input_schema = {
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "enum": ["outfit", "meals", "hot_topics", "today_events", "all"],
                "description": "要加载的感知模块：outfit(穿搭) / meals(今日吃食) / hot_topics(今日热搜) / today_events(全天见闻与支线) / all(全部)",
            }
        },
        "required": ["topic"],
    }
    scopes = ("chat", "idle")

    def __init__(
        self,
        *,
        outfit_ctx: Any = None,
        meal_ctx: Any = None,
        signals_ctx: Any = None,
        world_events_ctx: Any = None,
    ) -> None:
        self.outfit_ctx = outfit_ctx
        self.meal_ctx = meal_ctx
        self.signals_ctx = signals_ctx
        self.world_events_ctx = world_events_ctx

    def is_available(self) -> bool:
        return True

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        topic = str(args.get("topic") or "all").strip().lower()
        idle_env = dict(env or {})
        idle_env["scope"] = "idle"
        parts: list[str] = []

        if topic in ("outfit", "all") and self.outfit_ctx:
            txt = await self.outfit_ctx.get_text(idle_env)
            if txt:
                parts.append(txt.strip())

        if topic in ("meals", "all") and self.meal_ctx:
            txt = await self.meal_ctx.get_text(idle_env)
            if txt:
                parts.append(txt.strip())

        if topic in ("hot_topics", "all") and self.signals_ctx:
            txt = await self.signals_ctx.get_text(idle_env)
            if txt:
                parts.append(txt.strip())

        if topic in ("today_events", "all") and self.world_events_ctx:
            # Read full today's events & active arcs without rolling a new event
            we = self.world_events_ctx
            today_evts = we._today_events() if hasattr(we, "_today_events") else []
            if today_evts:
                lines = [f"- [{e.get('time', '')}] {e.get('summary', '')}" for e in today_evts[-10:]]
                parts.append("今天全天发生的小插曲：\n" + "\n".join(lines))
            arcs = list((getattr(we, "_state", {}) or {}).get("active_arcs") or [])
            if arcs:
                alines = [f"- 「{a.get('title', '')}」：{(a.get('steps') or [''])[-1]}" for a in arcs[:3]]
                parts.append("进行中的生活小支线：\n" + "\n".join(alines))

        if not parts:
            return ActionResult(ok=True, text="暂无对应感知信息")
        return ActionResult(ok=True, text="\n\n".join(parts))
