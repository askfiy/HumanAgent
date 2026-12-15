"""Pluggable Web Search & Page Reader Action (360 Search primary + Sogou fallback + URL reader)."""
from __future__ import annotations

import html
import re
import urllib.parse
from typing import Any

import httpx

from core.protocols import ActionResult

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"


def _strip_html(raw: str) -> str:
    txt = re.sub(r"<(?:script|style|noscript)[^>]*>.*?</(?:script|style|noscript)>", " ", raw, flags=re.S | re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    return re.sub(r"\s+", " ", txt).strip()


class WebSearchAction:
    name = "web_search"
    description = (
        "上网刷一下热搜详情、新闻八卦、吃喝攻略、电影剧评、数码科技或某个感兴趣的话题；"
        "也可以直接传入网页链接（url）大致看一眼网页正文。看完后可以按自己的真实性格吐槽或发表看法。"
    )
    input_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "想搜的关键词或热搜话题（如：金价大跌 买金饰 / 最近好看的电影）"},
            "url": {"type": "string", "description": "可选：直接打开浏览的网页链接（http/https）"},
        },
    }
    scopes = ("chat", "idle")

    def is_available(self) -> bool:
        return True

    async def _search_so360(self, c: httpx.AsyncClient, q: str) -> list[str]:
        url = f"https://www.so.com/s?q={urllib.parse.quote(q)}"
        r = await c.get(url)
        if r.status_code != 200:
            return []
        blocks = re.findall(r'<li[^>]*class="res-list"[^>]*>(.*?)</li>', r.text, flags=re.S)
        out: list[str] = []
        for blk in blocks[:6]:
            mt = re.search(r"<h3[^>]*>(.*?)</h3>", blk, flags=re.S)
            ms = re.search(
                r'<p[^>]*class="res-desc"[^>]*>(.*?)</p>|<div[^>]*class="res-rich[^"]*"[^>]*>(.*?)</div>|<p[^>]*>(.*?)</p>',
                blk,
                flags=re.S,
            )
            title = _strip_html(mt.group(1)) if mt else ""
            snip = _strip_html(next((g for g in ms.groups() if g), "")) if ms else ""
            if title or snip:
                out.append(f"- {title[:70]}：{snip[:160]}")
        return out

    async def _search_sogou(self, c: httpx.AsyncClient, q: str) -> list[str]:
        url = f"https://www.sogou.com/web?query={urllib.parse.quote(q)}"
        r = await c.get(url)
        if r.status_code != 200:
            return []
        h3s = re.findall(r"<h3[^>]*>(.*?)</h3>(.*?)(?=<h3|\Z)", r.text, flags=re.S)
        out: list[str] = []
        for h_raw, tail in h3s[:6]:
            title = _strip_html(h_raw)
            if not title or len(title) < 4:
                continue
            mp = re.search(r"<p[^>]*>(.*?)</p>", tail[:1500], flags=re.S)
            snip = _strip_html(mp.group(1)) if mp else ""
            out.append(f"- {title[:70]}" + (f"：{snip[:140]}" if snip else ""))
        return out

    async def _fetch_url(self, c: httpx.AsyncClient, url: str) -> str:
        r = await c.get(url)
        if r.status_code != 200:
            return ""
        mt = re.search(r"<title[^>]*>(.*?)</title>", r.text, flags=re.S | re.I)
        title = _strip_html(mt.group(1)) if mt else ""
        ps = [_strip_html(p) for p in re.findall(r"<p[^>]*>(.*?)</p>", r.text, flags=re.S | re.I)]
        body = "\n".join(p for p in ps if len(p) >= 16)[:1200]
        if not body:
            body = _strip_html(r.text)[:1000]
        return (f"标题：{title}\n" if title else "") + body

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        q = str(args.get("query") or "").strip()
        target_url = str(args.get("url") or "").strip()
        if not q and not target_url:
            return ActionResult(ok=False, text="搜索词和链接都为空")

        mem = env.get("memory")
        headers = {"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9"}
        try:
            async with httpx.AsyncClient(timeout=9.0, follow_redirects=True, headers=headers) as c:
                if target_url and target_url.startswith(("http://", "https://")):
                    page_txt = await self._fetch_url(c, target_url)
                    if page_txt:
                        if mem and hasattr(mem, "append_raw_note"):
                            await mem.append_raw_note("web_browse", f"刷了网页({target_url[:60]})：{page_txt[:120]}")
                        return ActionResult(ok=True, text=page_txt[:1300])
                    return ActionResult(ok=False, text="这个网页暂时打不开或没抓到正文")

                results = await self._search_so360(c, q)
                if not results:
                    results = await self._search_sogou(c, q)
                if results:
                    summary = "\n".join(results[:5])
                    if mem and hasattr(mem, "append_raw_note"):
                        await mem.append_raw_note("web_browse", f"网上搜了「{q}」：{results[0][:100]}")
                    return ActionResult(ok=True, text=f"刚在网上刷到关于「{q}」的内容：\n{summary}")
        except Exception as e:
            return ActionResult(ok=False, text=f"网络搜了一下没刷出来：{e}")
        return ActionResult(ok=True, text=f"网上搜了「{q}」，暂时没刷出什么有用的结果")
