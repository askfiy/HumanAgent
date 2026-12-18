"""Pluggable AI Weather- & Routine-Aware Daily Meal Plan Context.

Mirrors `DailyOutfitStore` / `DailyOutfitContext`:
- Generates one varied, realistic daily meal plan (breakfast / lunch / dinner / drink & snack) per day via LLM.
- Tracks a 7-day rolling meal history in `data/today_meals.json` so the persona stops repeating noodles/same dishes every day.
- Zero hardcoded food menus — prompt template lives cleanly in `prompts.yaml` (`meals.generate_prompt`).
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any

from core.memory import today_str
from core.prompts import PromptStore
from core.engine import clean_speech

logger = logging.getLogger("wechat_agent.context.daily_meals")


class DailyMealStore:
    """Locks one AI-generated, weather- and variety-aware meal plan per day (7-day anti-repetition history)."""

    def __init__(self, path: Path, *, prompts: PromptStore) -> None:
        self.path = Path(path)
        self.prompts = prompts
        self._lock = asyncio.Lock()

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            obj = json.loads(self.path.read_text(encoding="utf-8"))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    def _save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    @staticmethod
    def _format_summary(breakfast: str, lunch: str, dinner: str, drink_snack: str) -> str:
        parts: list[str] = []
        if breakfast:
            parts.append(f"早：{breakfast}")
        if lunch:
            parts.append(f"午：{lunch}")
        if dinner:
            parts.append(f"晚：{dinner}")
        if drink_snack:
            parts.append(f"饮品/加餐：{drink_snack}")
        return "｜".join(parts)

    def get_today_meals_summary(self) -> str:
        data = self._load()
        if data.get("date") == today_str() and data.get("summary"):
            return str(data["summary"])
        return str(data.get("summary") or "")

    async def ensure_today_meals(
        self,
        *,
        llm: Any,
        weather_ctx: Any = None,
        clock_ctx: Any = None,
        persona_text: str = "",
        force: bool = False,
    ) -> str:
        td = today_str()
        data = self._load()
        if not force and data.get("date") == td and data.get("summary"):
            return str(data["summary"])

        async with self._lock:
            data = self._load()
            if not force and data.get("date") == td and data.get("summary"):
                return str(data["summary"])
            if llm is None:
                return self.get_today_meals_summary()

            history: list[dict[str, str]] = list(data.get("history") or [])
            prev_date = str(data.get("date") or "")
            prev_sum = str(data.get("summary") or "")
            if prev_date and prev_date != td and prev_sum and not any(h.get("date") == prev_date for h in history):
                history.append({"date": prev_date, "summary": prev_sum})
            hist_lines = "\n".join(f"- {h.get('date')}: {h.get('summary')}" for h in history[-7:]) or "（暂无）"

            weather_line = await weather_ctx.get_text({}) if weather_ctx else ""
            clock_line = await clock_ctx.get_text({}) if clock_ctx else f"今天日期：{td}"

            prompt = self.prompts.render(
                "meals.generate_prompt",
                persona=(persona_text or "")[:450],
                clock_line=clock_line,
                weather_line=weather_line,
                recent_history=hist_lines,
            )

            breakfast = lunch = dinner = drink_snack = ""
            try:
                model_name = str(getattr(llm, "compiler_model_name", "") or llm.model_name).strip()
                extra = {"reasoning_effort": "low"} if "gpt-" in model_name.lower() else None
                kwargs: dict[str, Any] = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.9,
                    "max_tokens": 1024,
                }
                if extra:
                    kwargs["extra_body"] = extra
                resp = await asyncio.wait_for(
                    llm.client.chat.completions.create(**kwargs),
                    timeout=30.0,
                )
                raw = str((resp.choices[0].message.content or "") if resp.choices else "").strip()
                raw_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I).strip()
                if raw_clean:
                    try:
                        obj = json.loads(raw_clean)
                    except Exception:
                        m = re.search(r"\{.*\}", raw_clean, flags=re.S)
                        obj = json.loads(m.group(0)) if m else {}
                    if isinstance(obj, dict):
                        breakfast = clean_speech(str(obj.get("breakfast") or "")).strip("。.")[:28]
                        lunch = clean_speech(str(obj.get("lunch") or "")).strip("。.")[:32]
                        dinner = clean_speech(str(obj.get("dinner") or "")).strip("。.")[:32]
                        drink_snack = clean_speech(str(obj.get("drink_snack") or "")).strip("。.")[:28]
            except Exception as e:
                logger.warning("Dynamic AI daily meal plan generation failed: %r", e)

            summary = self._format_summary(breakfast, lunch, dinner, drink_snack)
            if not summary or len(summary) < 8:
                return self.get_today_meals_summary()

            if not any(h.get("date") == td for h in history):
                history.append({"date": td, "summary": summary})
            else:
                for h in history:
                    if h.get("date") == td:
                        h["summary"] = summary

            self._save(
                {
                    "date": td,
                    "breakfast": breakfast,
                    "lunch": lunch,
                    "dinner": dinner,
                    "drink_snack": drink_snack,
                    "summary": summary,
                    "weather": weather_line[:90],
                    "history": history[-7:],
                }
            )
            logger.info("Generated daily meal plan (%s): %s", td, summary)
            return summary


class DailyMealContext:
    """Single-source-of-truth daily meal plan context (auto-injected in idle; self-loaded in chat via check_life_info)."""

    name = "daily_meals"
    scopes = ("idle",)

    def __init__(self, store: DailyMealStore, weather_ctx: Any = None, clock_ctx: Any = None) -> None:
        self.store = store
        self.weather_ctx = weather_ctx
        self.clock_ctx = clock_ctx

    async def get_text(self, env: dict[str, Any]) -> str:
        meals = await self.store.ensure_today_meals(
            llm=env.get("llm"),
            weather_ctx=self.weather_ctx,
            clock_ctx=self.clock_ctx,
            persona_text=str(env.get("persona_text") or ""),
        )
        if not meals:
            return ""
        return f"今日吃食意向（独处日常参考，若临时约饭或家人做饭则顺着实际来，别天天只提面条）：{meals}"
