"""Generic Read-Only Local Mind Dashboard (zero external dependencies, localhost-only).

Serves a sleek auto-refreshing local web UI on `127.0.0.1:<port>` displaying:
- Real-time first-person inner monologue stream (`inner_thoughts.jsonl`) + warmth gauge
- Four-layer Person Impression Cards (`wiki/people/*.md`) with dynamic curiosity queues
- Current live status (`now.md`), today's rolling summary, weather & daily outfit
- Per-day open-world event timeline (`world_events/YYYY/MM/DD.json`) & active Story Arcs
"""
from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from .memory import MemorySystem, now_dt, today_str

logger = logging.getLogger("human_agent.dashboard")

_HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Human-Agent · 实时内心看板</title>
<style>
  :root {
    --bg: #f6f4f0; --card: #ffffff; --ink: #22201d; --muted: #767067;
    --line: #e7e2d9; --accent: #c96a4b; --accent-soft: #faeae3; --teal: #2f7d6e;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--ink); line-height: 1.55; }
  header { position: sticky; top: 0; z-index: 10; background: rgba(246,244,240,.92); backdrop-filter: blur(8px); border-bottom: 1px solid var(--line); padding: 14px 24px; display: flex; align-items: center; justify-content: space-between; gap: 16px; }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 17px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--teal); box-shadow: 0 0 0 4px rgba(47,125,110,.16); }
  .meta-bar { font-size: 13px; color: var(--muted); display: flex; gap: 14px; flex-wrap: wrap; }
  main { max-width: 1280px; margin: 20px auto; padding: 0 20px 40px; display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; }
  @media (max-width: 920px) { main { grid-template-columns: 1fr; } }
  .col { display: flex; flex-direction: column; gap: 18px; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 18px 20px; box-shadow: 0 2px 10px rgba(34,32,29,.03); }
  .card h2 { margin: 0 0 12px; font-size: 15px; display: flex; align-items: center; justify-content: space-between; color: var(--ink); }
  .badge { font-size: 12px; font-weight: 500; padding: 2px 9px; border-radius: 999px; background: var(--accent-soft); color: var(--accent); }
  .thought-item { border-left: 3px solid var(--accent); background: #fcfaf7; border-radius: 0 10px 10px 0; padding: 11px 14px; margin-bottom: 10px; }
  .thought-head { display: flex; align-items: center; justify-content: space-between; font-size: 12px; color: var(--muted); margin-bottom: 6px; gap: 8px; }
  .thought-os { font-size: 14.5px; color: var(--ink); font-weight: 500; margin: 4px 0 8px; }
  .thought-ctx { font-size: 12.5px; color: var(--muted); border-top: 1px dashed var(--line); padding-top: 6px; }
  .warmth-bar { height: 7px; background: #eee8df; border-radius: 999px; overflow: hidden; margin: 6px 0 2px; }
  .warmth-fill { height: 100%; background: linear-gradient(90deg, #e29578, #c96a4b); border-radius: 999px; transition: width .4s ease; }
  .tabs { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
  .tab { border: 1px solid var(--line); background: #faf8f4; color: var(--muted); border-radius: 999px; padding: 4px 12px; font-size: 13px; cursor: pointer; }
  .tab.active { background: var(--ink); color: #fff; border-color: var(--ink); }
  pre.md { margin: 0; white-space: pre-wrap; word-break: break-word; font-family: inherit; font-size: 13.5px; color: #33302c; }
  .evt { padding: 8px 0; border-bottom: 1px dashed var(--line); font-size: 13.5px; }
  .evt:last-child { border-bottom: none; }
  .evt-time { font-weight: 600; color: var(--accent); margin-right: 6px; font-size: 12.5px; }
  .arc { background: #f4f8f7; border: 1px solid #d9eae5; border-radius: 10px; padding: 10px 12px; margin-bottom: 8px; font-size: 13px; }
  .empty { color: var(--muted); font-size: 13px; }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span><span id="title">实时内心看板</span></div>
  <div class="meta-bar">
    <span id="outfit">穿搭加载中...</span>
    <span id="clock">同步中...</span>
  </div>
</header>
<main>
  <div class="col">
    <section class="card">
      <h2>实时内心独白（嘴上说的 vs 心里想的）<span class="badge" id="mood-badge">待更新</span></h2>
      <div class="tabs" id="thought-tabs"></div>
      <div id="warmth-box"></div>
      <div id="thoughts-list"><div class="empty">聊一轮后这里会实时浮现她的第一人称心里话...</div></div>
    </section>
    <section class="card">
      <h2>今日世界时间轴 & 多日支线 <span class="badge" id="evt-count">0 条</span></h2>
      <div id="arcs-list"></div>
      <div id="events-list"><div class="empty">今日暂无世界事件</div></div>
    </section>
  </div>
  <div class="col">
    <section class="card">
      <h2>四层人物印象卡（含实时好奇心）</h2>
      <div class="tabs" id="people-tabs"></div>
      <pre class="md" id="person-md">暂无人物档案</pre>
    </section>
    <section class="card">
      <h2>此刻状态（now.md）</h2>
      <pre class="md" id="now-md">加载中...</pre>
    </section>
    <section class="card">
      <h2>今日前情摘要（today_summary.md）</h2>
      <pre class="md" id="today-md">暂无</pre>
    </section>
  </div>
</main>
<script>
let selectedPerson = null;
let thoughtFilter = '__ALL__';
function esc(s){return (s||'').replace(/[&<>"]/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[m]));}
async function refresh(){
  try{
    const r = await fetch('/api/state', {cache:'no-store'});
    const d = await r.json();
    document.getElementById('title').textContent = (d.self_name || 'Agent') + ' · 实时内心看板';
    document.getElementById('outfit').textContent = d.outfit ? ('今日穿搭：' + d.outfit) : '';
    document.getElementById('clock').textContent = '更新于 ' + (d.updated_at || '');
    document.getElementById('now-md').textContent = d.now_md || '暂无';
    document.getElementById('today-md').textContent = d.today_summary || '暂无';

    const people = d.people || {};
    const allThs = (d.inner_thoughts || []).slice().reverse();
    const nameSet = new Set(Object.keys(people));
    allThs.forEach(t => { if (t.speaker_name) nameSet.add(t.speaker_name); });
    const allNames = Array.from(nameSet);

    if (thoughtFilter !== '__ALL__' && !nameSet.has(thoughtFilter)) thoughtFilter = '__ALL__';
    document.getElementById('thought-tabs').innerHTML =
      `<button class="tab ${thoughtFilter==='__ALL__'?'active':''}" onclick="pickFilter('__ALL__')">全部</button>` +
      allNames.map(n =>
        `<button class="tab ${n===thoughtFilter?'active':''}" onclick="pickFilter('${esc(n)}')">${esc(n)}</button>`
      ).join('');

    const ths = thoughtFilter === '__ALL__' ? allThs : allThs.filter(t => t.speaker_name === thoughtFilter);
    if(ths.length){
      const top = ths[0];
      document.getElementById('mood-badge').textContent = (top.mood || '平静') + ' · 温度 ' + (top.warmth ?? '-') + '/100';
      document.getElementById('warmth-box').innerHTML =
        `<div style="font-size:12px;color:var(--muted);margin-bottom:10px;">对「${esc(top.speaker_name)}」实时心动/亲近温度：<b>${top.warmth ?? '-'}</b> / 100<div class="warmth-bar"><div class="warmth-fill" style="width:${Math.max(0,Math.min(100,top.warmth||0))}%"></div></div></div>`;
      document.getElementById('thoughts-list').innerHTML = ths.slice(0,15).map(t=>`
        <div class="thought-item">
          <div class="thought-head">
            <span><b style="cursor:pointer" onclick="pickFilter('${esc(t.speaker_name)}')">${esc(t.speaker_name)}</b> · ${esc(t.date)} ${esc(t.time)}</span>
            <span class="badge">${esc(t.mood || '平静')} · ${t.warmth ?? '-'}</span>
          </div>
          <div class="thought-os">「${esc(t.thought)}」</div>
          <div class="thought-ctx">TA说：${esc(t.user_said)}<br/>她回：${esc(t.bot_said)}</div>
        </div>`).join('');
    } else {
      document.getElementById('mood-badge').textContent = '暂无记录';
      document.getElementById('warmth-box').innerHTML = '';
      document.getElementById('thoughts-list').innerHTML =
        `<div class="empty">${thoughtFilter==='__ALL__' ? '聊一轮后这里会实时浮现她的第一人称心里话...' : '暂时还没有关于「' + esc(thoughtFilter) + '」的实时内心独白'}</div>`;
    }

    const pNames = Object.keys(people);
    if(pNames.length){
      if(!selectedPerson || !people[selectedPerson]) selectedPerson = pNames[0];
      document.getElementById('people-tabs').innerHTML = pNames.map(n=>
        `<button class="tab ${n===selectedPerson?'active':''}" onclick="pickPerson('${esc(n)}')">${esc(n)}</button>`
      ).join('');
      document.getElementById('person-md').textContent = people[selectedPerson] || '';
    }

    const arcs = d.active_arcs || [];
    document.getElementById('arcs-list').innerHTML = arcs.map(a=>
      `<div class="arc"><b>支线「${esc(a.title)}」</b><div style="margin-top:4px;color:var(--muted)">${esc((a.steps||[]).slice(-1)[0] || '')}</div></div>`
    ).join('');

    const evts = (d.world_events || []).slice().reverse();
    document.getElementById('evt-count').textContent = evts.length + ' 条';
    document.getElementById('events-list').innerHTML = evts.length
      ? evts.map(e=>`<div class="evt"><span class="evt-time">[${esc(e.time)}]</span>${esc(e.summary)}</div>`).join('')
      : '<div class="empty">今日暂无世界事件</div>';
  }catch(e){}
}
function pickFilter(n){ thoughtFilter = n; if (n !== '__ALL__') selectedPerson = n; refresh(); }
function pickPerson(n){ selectedPerson = n; thoughtFilter = n; refresh(); }
refresh();
setInterval(refresh, 4000);
</script>
</body>
</html>
"""


class MindDashboardServer:
    """Lightweight localhost-only HTTP dashboard for real-time transparent mind inspection."""

    def __init__(
        self,
        *,
        memory: MemorySystem,
        self_name: str = "Agent",
        host: str = "127.0.0.1",
        port: int = 18088,
        world_events_dir: Path | None = None,
        outfit_getter: Callable[[], str] | None = None,
    ) -> None:
        self.mem = memory
        self.self_name = self_name
        self.host = host
        self.port = int(port)
        self.world_events_dir = Path(world_events_dir) if world_events_dir else None
        self.outfit_getter = outfit_getter
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _build_state(self) -> dict[str, Any]:
        people: dict[str, str] = {}
        if self.mem.people_dir.exists():
            # Sort by most recently modified so active friends appear first
            files = sorted(self.mem.people_dir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
            for p in files:
                try:
                    people[p.stem] = p.read_text(encoding="utf-8", errors="replace").strip()
                except Exception:
                    pass

        world_events: list[dict[str, Any]] = []
        active_arcs: list[dict[str, Any]] = []
        if self.world_events_dir and self.world_events_dir.exists():
            parts = today_str().split("-")
            if len(parts) == 3:
                day_fp = self.world_events_dir / parts[0] / parts[1] / f"{parts[2]}.json"
                if day_fp.exists():
                    try:
                        world_events = list(json.loads(day_fp.read_text(encoding="utf-8")).get("events") or [])
                    except Exception:
                        pass
            st_fp = self.world_events_dir / "state.json"
            if st_fp.exists():
                try:
                    active_arcs = list(json.loads(st_fp.read_text(encoding="utf-8")).get("active_arcs") or [])
                except Exception:
                    pass

        return {
            "self_name": self.self_name,
            "updated_at": now_dt().strftime("%Y-%m-%d %H:%M:%S"),
            "outfit": self.outfit_getter() if self.outfit_getter else "",
            "now_md": self.mem.read_now(),
            "today_summary": self.mem.read_today_summary(),
            "inner_thoughts": self.mem.get_recent_inner_thoughts(limit=25),
            "people": people,
            "world_events": world_events,
            "active_arcs": active_arcs,
        }

    def start(self) -> bool:
        if self.port <= 0:
            return False
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return  # Keep console clean

            def do_GET(self) -> None:  # noqa: N802
                path = (self.path or "/").split("?", 1)[0]
                if path == "/api/state":
                    body = json.dumps(parent._build_state(), ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path in ("/", "/index.html"):
                    body = _HTML_PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        try:
            self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True, name="mind-dashboard")
            self._thread.start()
            logger.info("MindDashboard live at http://%s:%d", self.host, self.port)
            return True
        except OSError as e:
            logger.warning("MindDashboard failed to bind %s:%d (%r), continuing without dashboard.", self.host, self.port, e)
            return False

    def stop(self) -> None:
        if self._httpd:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
