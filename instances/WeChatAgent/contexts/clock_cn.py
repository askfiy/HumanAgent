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
        hm = dt.hour * 60 + dt.minute
        if day_kind == "工作日":
            if 7 * 60 + 30 <= hm < 8 * 60 + 30:
                slot = "洗漱早餐"

            elif 8 * 60 + 30 <= hm < 9 * 60 + 30:
                slot = "自主安排今天的事"
            elif 9 * 60 + 30 <= hm < 12 * 60:
                slot = "上午自由安排，可专注开发"
            elif 12 * 60 <= hm < 13 * 60 + 30:
                slot = "午饭午休时段"
            elif 13 * 60 + 30 <= hm < 18 * 60 + 30:
                slot = "下午自主安排"
            elif 18 * 60 + 30 <= hm < 23 * 60 + 30:
                slot = "晚间自由生活时段"
            else:
                slot = "深夜休息时段"
        else:
            slot = "周末自由作息时段" if 8 * 60 <= hm < 23 * 60 + 30 else "深夜休息时段"
        line += f"；当下节奏：{slot}"
        if upcoming:
            line += "；近期节令：" + "、".join(upcoming)
        return line
