"""Pluggable Web Search Action (Bing CN HTML)."""
from __future__ import annotations

import html
import re
import urllib.parse
from typing import Any

import httpx

from core.protocols import ActionResult

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36"


class WebSearchAction:
    name = "web_search"
    description = "联网查一下真实信息、新闻、餐厅、电影或某个不确定的知识点。"
    input_schema = {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "搜索关键词"}},
        "required": ["query"],
    }
    scopes = ("chat", "idle")

    def is_available(self) -> bool:
        return True

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        q = str(args.get("query") or "").strip()
        if not q:
            return ActionResult(ok=False, text="搜索词为空")
        url = f"https://cn.bing.com/search?q={urllib.parse.quote(q)}"
        try:
            async with httpx.AsyncClient(timeout=10.0, follow_redirects=True, headers={"User-Agent": UA}) as c:
                r = await c.get(url)
                if r.status_code != 200:
                    return ActionResult(ok=False, text=f"搜索失败(HTTP {r.status_code})")
                blocks = re.findall(r'<li class="b_algo"[^>]*>(.*?)</li>', r.text, flags=re.S)
                results: list[str] = []
                for blk in blocks[:5]:
                    mt = re.search(r"<h2[^>]*>(.*?)</h2>", blk, flags=re.S)
                    ms = re.search(r"<p[^>]*>(.*?)</p>", blk, flags=re.S)
                    title = html.unescape(re.sub(r"<[^>]+>", "", mt.group(1))).strip() if mt else ""
                    snip = html.unescape(re.sub(r"<[^>]+>", "", ms.group(1))).strip() if ms else ""
                    if title or snip:
                        results.append(f"- {title}: {snip[:140]}")
                if results:
                    return ActionResult(ok=True, text="\n".join(results))
        except Exception as e:
            return ActionResult(ok=False, text=f"搜索出错：{e}")
        return ActionResult(ok=True, text="暂时没搜到明确结果")
