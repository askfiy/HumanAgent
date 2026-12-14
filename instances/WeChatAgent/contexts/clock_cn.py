"""Always-on Chinese Clock & Holiday Awareness Context (holiday table loaded from prompts.yaml)."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from core.memory import now_dt
from core.prompts import PromptStore


class ClockCnContext:
    name = "clock_cn"

    def __init__(self, prompts: PromptStore | None = None) -> None:
        self.prompts = prompts

    async def get_text(self, env: dict[str, Any]) -> str:
        dt = now_dt()
        wk = "一二三四五六日"[dt.weekday()]
        day_kind = "周末" if dt.weekday() >= 5 else "工作日"
        tmr = dt + timedelta(days=1)
        tmr_wk = "一二三四五六日"[tmr.weekday()]
        tmr_kind = "周末" if tmr.weekday() >= 5 else "工作日"
        cur_d = dt.date()
        holidays = list(self.prompts.get("clock.holidays", [])) if self.prompts else []
        upcoming: list[str] = []
        for item in holidays:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            ds, name, vibe = str(item[0]), str(item[1]), str(item[2])
            try:
                delta = (date.fromisoformat(ds) - cur_d).days
            except ValueError:
                continue
            if delta == 0:
                upcoming.append(f"今天就是{name}（{vibe}）")
            elif 1 <= delta <= 25:
                upcoming.append(f"还有{delta}天{name}")
            elif name in ("春节", "国庆长假") and 26 <= delta <= 55:
                upcoming.append(f"离{name}还有约{delta}天")
            if len(upcoming) >= 3:
                break
        line = f"现在时间：{dt.strftime('%Y年%m月%d日 %H:%M')}（今天周{wk}/{day_kind}，明天周{tmr_wk}/{tmr_kind}）"
        if upcoming:
            line += "；近期节令：" + "、".join(upcoming)
        return line
