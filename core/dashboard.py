"""Generic Read-Only Local Mind Dashboard (zero external dependencies, localhost-only).

Serves a sleek auto-refreshing local web UI on `127.0.0.1:<port>` displaying:
- Real-time first-person inner monologue stream (`inner_thoughts.jsonl`) + warmth gauge
- Four-layer Person Impression Cards (`wiki/people/*.md`) with dynamic curiosity queues
- Current live status (`now.md`), today's rolling summary, weather & daily outfit
- Per-day open-world event timeline (`world_events/YYYY/MM/DD.json`) & active Story Arcs
"""
from __future__ import annotations

import hmac
import json
import logging
import threading
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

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
    --bg: #f5f3ef; --card: #ffffff; --ink: #22201d; --muted: #787268;
    --line: #e6e0d6; --accent: #c96a4b; --accent-soft: #faeae3; --teal: #2f7d6e;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--ink); line-height: 1.5; }
  body { display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
  header { flex: 0 0 auto; background: rgba(255,255,255,.9); backdrop-filter: blur(8px); border-bottom: 1px solid var(--line); padding: 8px 18px; display: flex; align-items: center; justify-content: space-between; gap: 12px; min-height: 48px; }
  .brand { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 15px; white-space: nowrap; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--teal); box-shadow: 0 0 0 3px rgba(47,125,110,.18); }
  .filter-bar { display: flex; align-items: center; gap: 6px; overflow-x: auto; max-width: 46vw; padding: 2px 0; }
  .meta-bar { font-size: 12px; color: var(--muted); display: flex; gap: 12px; align-items: center; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  main { flex: 1 1 auto; min-height: 0; padding: 12px 16px; display: grid; grid-template-columns: 1.15fr 1fr 0.95fr; gap: 12px; }
  .col { display: flex; flex-direction: column; gap: 12px; min-height: 0; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px; box-shadow: 0 1px 6px rgba(34,32,29,.03); display: flex; flex-direction: column; min-height: 0; }
  .card.grow { flex: 1 1 0; }
  .card.ratio-6 { flex: 1.35 1 0; }
  .card.ratio-4 { flex: 0.95 1 0; }
  .card h2 { flex: 0 0 auto; margin: 0 0 8px; font-size: 13.5px; display: flex; align-items: center; justify-content: space-between; gap: 8px; color: var(--ink); }
  .scroll { flex: 1 1 auto; min-height: 0; overflow-y: auto; padding-right: 4px; }
  .scroll::-webkit-scrollbar, .filter-bar::-webkit-scrollbar { width: 5px; height: 5px; }
  .scroll::-webkit-scrollbar-thumb, .filter-bar::-webkit-scrollbar-thumb { background: #d9d2c7; border-radius: 999px; }
  .badge { font-size: 11px; font-weight: 500; padding: 2px 8px; border-radius: 999px; background: var(--accent-soft); color: var(--accent); white-space: nowrap; }
  .tab { border: 1px solid var(--line); background: #faf8f4; color: var(--muted); border-radius: 999px; padding: 3px 10px; font-size: 12px; cursor: pointer; white-space: nowrap; transition: all .15s; }
  .tab:hover { border-color: #c8bfb2; color: var(--ink); }
  .tab.active { background: var(--ink); color: #fff; border-color: var(--ink); }
  .thought-item { border-left: 3px solid var(--accent); background: #fcfaf7; border-radius: 0 8px 8px 0; padding: 9px 11px; margin-bottom: 8px; }
  .thought-head { display: flex; align-items: center; justify-content: space-between; font-size: 11.5px; color: var(--muted); margin-bottom: 4px; gap: 6px; }
  .thought-os { font-size: 13.5px; color: var(--ink); font-weight: 500; margin: 3px 0 6px; }
  .thought-ctx { font-size: 11.5px; color: var(--muted); border-top: 1px dashed var(--line); padding-top: 5px; }
  .warmth-wrap { flex: 0 0 auto; margin-bottom: 8px; padding-bottom: 6px; border-bottom: 1px solid #f0ece5; font-size: 12px; color: var(--muted); }
  .warmth-bar { height: 6px; background: #eee8df; border-radius: 999px; overflow: hidden; margin-top: 5px; }
  .warmth-fill { height: 100%; background: linear-gradient(90deg, #e29578, #c96a4b); border-radius: 999px; transition: width .35s ease; }
  pre.md { margin: 0; white-space: pre-wrap; word-break: break-word; font-family: inherit; font-size: 12.5px; color: #33302c; line-height: 1.55; }
  .sub-label { font-size: 11.5px; font-weight: 600; color: var(--muted); margin: 0 0 4px; }
  .divider { border: 0; border-top: 1px dashed var(--line); margin: 9px 0; }
  .evt { padding: 7px 0; border-bottom: 1px dashed var(--line); font-size: 12.5px; }
  .evt:last-child { border-bottom: none; }
  .evt-time { font-weight: 600; color: var(--accent); margin-right: 5px; font-size: 11.5px; }
  .arc { background: #f4f8f7; border: 1px solid #d9eae5; border-radius: 8px; padding: 7px 10px; margin-bottom: 7px; font-size: 12px; }
  .empty { color: var(--muted); font-size: 12.5px; padding: 6px 0; }
  .mobile-nav { display: none; }
  @media (max-width: 1024px) {
    html, body { height: auto; min-height: 100dvh; overflow-x: hidden; overflow-y: auto; -webkit-overflow-scrolling: touch; }
    body { display: block; padding-bottom: 66px; }
    header { position: sticky; top: 0; z-index: 20; flex-wrap: wrap; padding: 8px 12px; gap: 6px; min-height: auto; }
    .brand { font-size: 14px; }
    .filter-bar { max-width: 100%; width: 100%; order: 3; -webkit-overflow-scrolling: touch; }
    .meta-bar { flex-wrap: wrap; white-space: normal; font-size: 11px; gap: 5px; max-width: 100%; width: 100%; order: 2; }
    main { display: block; padding: 10px; }
    .col { display: block; }
    .card, .card.grow, .card.ratio-6, .card.ratio-4 { display: none; flex: none; height: auto; max-height: none; margin-bottom: 10px; padding: 12px; }
    .card.m-active { display: flex; }
    .card h2 { flex-wrap: wrap; gap: 6px; }
    .scroll { flex: none; max-height: none; overflow-y: visible; padding-right: 0; }
    .mobile-nav {
      display: flex; position: fixed; left: 0; right: 0; bottom: 0; z-index: 30;
      background: rgba(255,255,255,.96); backdrop-filter: blur(10px);
      border-top: 1px solid var(--line); padding: 6px 8px calc(6px + env(safe-area-inset-bottom));
      gap: 6px; justify-content: space-around;
    }
    .m-btn {
      flex: 1 1 0; border: 0; background: transparent; color: var(--muted);
      font-size: 12px; font-weight: 500; padding: 6px 4px; border-radius: 10px;
      cursor: pointer; display: flex; flex-direction: column; align-items: center; gap: 2px;
    }
    .m-btn.active { background: var(--accent-soft); color: var(--accent); font-weight: 700; }
  }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span><span id="title">实时内心看板</span></div>
  <div class="filter-bar" id="global-tabs"></div>
  <div class="meta-bar">
    <span id="wallet-pill" style="display:none;background:#fdf6ec;border:1px solid #f0dfc4;color:#9a5b13;padding:2px 8px;border-radius:999px;font-weight:500;"></span>
    <span id="outfit"></span>
    <span id="clock">同步中...</span>
  </div>
</header>
<main>
  <div class="col">
    <section class="card grow m-active" id="sec-thoughts">
      <h2>实时内心独白（嘴上 vs 心里）<span class="badge" id="mood-badge">待更新</span></h2>
      <div id="warmth-box"></div>
      <div class="scroll" id="thoughts-list"><div class="empty">聊一轮后这里会实时浮现她的第一人称心里话...</div></div>
    </section>
  </div>
  <div class="col">
    <section class="card ratio-6" id="sec-person">
      <h2>
        <span style="display:flex;gap:6px;align-items:center;">
          <button class="tab active" id="tab-card" onclick="switchPersonView('card')">主观印象卡</button>
          <button class="tab" id="tab-obj" onclick="switchPersonView('obj')">客观摘要</button>
        </span>
        <span class="badge" id="person-badge">-</span>
      </h2>
      <div class="scroll" id="person-card-box"><pre class="md" id="person-md">暂无人物档案</pre></div>
      <div class="scroll" id="person-obj-box" style="display:none;"><pre class="md" id="person-obj-md">暂无该会话客观摘要</pre></div>
    </section>
    <section class="card ratio-4" id="sec-diary">
      <h2>
        <span style="display:flex;gap:6px;align-items:center;">
          <button class="tab active" id="tab-diary" onclick="switchMid('diary')">睡前私密日记</button>
          <button class="tab" id="tab-now" onclick="switchMid('now')">此刻 & 前情</button>
        </span>
        <span id="diary-dates" style="display:flex;gap:4px;align-items:center;"></span>
      </h2>
      <div class="scroll" id="mid-diary">
        <pre class="md" id="diary-md" style="line-height:1.75;color:#2c2925;">今晚 23:35 自动写下第一篇睡前日记...</pre>
      </div>
      <div class="scroll" id="mid-now" style="display:none;">
        <div id="meals-wrap" style="display:none;margin-bottom:8px;padding:6px 9px;border-radius:8px;background:#faf7f1;border:1px solid var(--line);font-size:12px;color:var(--ink);">
          <b style="color:var(--teal);">🍱 今日吃食计划：</b><span id="meals-txt"></span>
        </div>
        <div id="wallet-wrap" style="display:none;margin-bottom:8px;padding:7px 10px;border-radius:8px;background:#fdf9f2;border:1px solid #ecdcc4;font-size:12px;color:var(--ink);line-height:1.55;">
          <div style="font-weight:600;color:#9a5b13;margin-bottom:3px;" id="wallet-head">💰 我的钱包</div>
          <div id="wallet-ledger" style="font-size:11.5px;color:var(--muted);"></div>
        </div>
        <div class="sub-label">now.md</div>
        <pre class="md" id="now-md">加载中...</pre>
        <hr class="divider" />
        <div class="sub-label">today_summary.md</div>
        <pre class="md" id="today-md">暂无</pre>
      </div>
    </section>
  </div>
  <div class="col">
    <section class="card grow" id="sec-world">
      <h2>今日世界时间轴 & 支线 <span class="badge" id="evt-count">0 条</span></h2>
      <div class="scroll">
        <div id="arcs-list"></div>
        <div id="events-list"><div class="empty">今日暂无世界事件</div></div>
      </div>
    </section>
  </div>
</main>
<nav class="mobile-nav">
  <button class="m-btn active" id="mbtn-thoughts" onclick="switchMobileTab('thoughts')"><span>💭</span><span>内心</span></button>
  <button class="m-btn" id="mbtn-world" onclick="switchMobileTab('world')"><span>🌍</span><span>世界轴</span></button>
  <button class="m-btn" id="mbtn-person" onclick="switchMobileTab('person')"><span>👤</span><span>印象卡</span></button>
  <button class="m-btn" id="mbtn-diary" onclick="switchMobileTab('diary')"><span>📖</span><span>日记/钱包</span></button>
</nav>
<script>
let selectedPerson = null;
let thoughtFilter = '__ALL__';
let personView = 'card';
let midMode = 'diary';
let selectedDiary = null;
function esc(s){return (s||'').replace(/[&<>"]/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[m]));}
function switchPersonView(v){
  personView = v;
  document.getElementById('tab-card').classList.toggle('active', v==='card');
  document.getElementById('tab-obj').classList.toggle('active', v==='obj');
  document.getElementById('person-card-box').style.display = v==='card' ? '' : 'none';
  document.getElementById('person-obj-box').style.display = v==='obj' ? '' : 'none';
}
function switchMid(m){
  midMode = m;
  document.getElementById('tab-diary').classList.toggle('active', m==='diary');
  document.getElementById('tab-now').classList.toggle('active', m==='now');
  document.getElementById('mid-diary').style.display = m==='diary' ? '' : 'none';
  document.getElementById('mid-now').style.display = m==='now' ? '' : 'none';
  document.getElementById('diary-dates').style.display = m==='diary' ? 'flex' : 'none';
}
function pickDiary(d){ selectedDiary = d; refresh(); }
async function refresh(){
  try{
    const r = await fetch('/api/state', {cache:'no-store'});
    const d = await r.json();
    document.getElementById('title').textContent = (d.self_name || 'Agent') + ' · 实时内心看板';
    document.getElementById('outfit').textContent = d.outfit ? ('穿搭：' + d.outfit) : '';
    const mealsWrap = document.getElementById('meals-wrap');
    if (d.meals) {
      mealsWrap.style.display = '';
      document.getElementById('meals-txt').textContent = d.meals;
    } else {
      mealsWrap.style.display = 'none';
    }
    const wPill = document.getElementById('wallet-pill');
    const wWrap = document.getElementById('wallet-wrap');
    const w = d.wallet || null;
    if (w && w.wechat_balance != null) {
      const fmt = n => Number(n || 0).toLocaleString('zh-CN', {minimumFractionDigits:2, maximumFractionDigits:2});
      wPill.style.display = '';
      wPill.textContent = (w.bank_reserve > 0)
        ? `💰 零钱 ¥${fmt(w.wechat_balance)} · 银行卡 ¥${fmt(w.card_8421_total)}（含备用金 ¥${fmt(w.bank_reserve)}）`
        : `💰 零钱 ¥${fmt(w.wechat_balance)} · 存款 ¥${fmt(w.bank_personal)}`;
      wWrap.style.display = '';
      const resTxt = (w.bank_reserve > 0) ? ` ｜ 未动备用金 ¥${fmt(w.bank_reserve)}` : '';
      document.getElementById('wallet-head').textContent =
        `💰 零钱 ¥${fmt(w.wechat_balance)} ｜ 招行自存 ¥${fmt(w.bank_personal)}${resTxt} ｜ 今日花销 ¥${fmt(w.today_spent)}`;
      const rows = (w.ledger || []).slice().reverse().slice(0, 5);
      document.getElementById('wallet-ledger').innerHTML = rows.length
        ? rows.map(r => {
            const sign = (r.delta >= 0) ? '+' : '-';
            const col = (r.delta >= 0) ? 'var(--teal)' : 'var(--accent)';
            return `<div>[${esc((r.date||'').slice(5))} ${esc(r.time||'')}] <b style="color:${col}">${sign}¥${fmt(Math.abs(r.delta))}</b> ${esc(r.title||'')}</div>`;
          }).join('')
        : '暂无流水';
    } else {
      wPill.style.display = 'none';
      wWrap.style.display = 'none';
    }
    document.getElementById('clock').textContent = (d.updated_at || '').slice(11);
    document.getElementById('now-md').textContent = d.now_md || '暂无';
    document.getElementById('today-md').textContent = d.today_summary || '暂无';

    const people = d.people || {};
    const pNames = Object.keys(people);
    const allThs = (d.inner_thoughts || []).slice().reverse();
    const isEvtThought = t => t.kind === 'world_event' || t.chat_id === '__world_event__';
    const chatThs = allThs.filter(t => !isEvtThought(t));
    const evtThoughts = allThs.filter(isEvtThought);
    const nameSet = new Set(pNames);
    chatThs.forEach(t => { if (t.speaker_name) nameSet.add(t.speaker_name); });
    const allNames = Array.from(nameSet);

    if (thoughtFilter !== '__ALL__' && !nameSet.has(thoughtFilter)) thoughtFilter = '__ALL__';
    if (!selectedPerson || !people[selectedPerson]) selectedPerson = pNames[0] || null;

    document.getElementById('global-tabs').innerHTML =
      `<button class="tab ${thoughtFilter==='__ALL__'?'active':''}" onclick="pickFilter('__ALL__')">全部</button>` +
      allNames.map(n =>
        `<button class="tab ${n===thoughtFilter?'active':''}" onclick="pickFilter('${esc(n)}')">${esc(n)}</button>`
      ).join('');

    const ths = thoughtFilter === '__ALL__' ? chatThs : chatThs.filter(t => t.speaker_name === thoughtFilter);
    if(ths.length){
      const top = ths[0];
      document.getElementById('mood-badge').textContent = (top.mood || '平静') + ' · ' + (top.warmth ?? '-') + '/100';
      document.getElementById('warmth-box').innerHTML =
        `<div class="warmth-wrap">对「${esc(top.speaker_name)}」实时温度：<b>${top.warmth ?? '-'}</b> / 100<div class="warmth-bar"><div class="warmth-fill" style="width:${Math.max(0,Math.min(100,top.warmth||0))}%"></div></div></div>`;
      document.getElementById('thoughts-list').innerHTML = ths.slice(0,25).map(t=>`
        <div class="thought-item">
          <div class="thought-head">
            <span><b style="cursor:pointer" onclick="pickFilter('${esc(t.speaker_name)}')">${esc(t.speaker_name)}</b> · ${esc((t.time||'').slice(0,5))}</span>
            <span class="badge">${esc(t.mood || '平静')} · ${t.warmth ?? '-'}</span>
          </div>
          <div class="thought-os">「${esc(t.thought)}」</div>
          <div class="thought-ctx">TA：${esc(t.user_said)}<br/>她：${esc(t.bot_said)}</div>
        </div>`).join('');
    } else {
      document.getElementById('mood-badge').textContent = '待更新';
      document.getElementById('warmth-box').innerHTML = '';
      document.getElementById('thoughts-list').innerHTML =
        `<div class="empty">${thoughtFilter==='__ALL__' ? '聊一轮后这里会实时浮现她的第一人称心里话...' : '暂时还没有关于「' + esc(thoughtFilter) + '」的实时内心独白'}</div>`;
    }

    const activeP = (thoughtFilter !== '__ALL__' && people[thoughtFilter]) ? thoughtFilter : selectedPerson;
    document.getElementById('person-badge').textContent = activeP || '暂无';
    document.getElementById('person-md').textContent = (activeP && people[activeP]) ? people[activeP] : '暂无该好友档案';
    const cSums = d.chat_summaries || {};
    const objLines = (activeP && cSums[activeP]) ? cSums[activeP] : '';
    document.getElementById('person-obj-md').textContent = objLines || '暂无该好友的客观聊天摘要';

    const diaries = d.diaries || [];
    if(diaries.length){
      if(!selectedDiary || !diaries.some(x=>x.date===selectedDiary)) selectedDiary = diaries[0].date;
      document.getElementById('diary-dates').innerHTML = diaries.slice(0,5).map(x=>
        `<button class="tab ${x.date===selectedDiary?'active':''}" style="padding:2px 7px;font-size:11px;" onclick="pickDiary('${esc(x.date)}')">${esc(x.date.slice(5))}</button>`
      ).join('');
      const cur = diaries.find(x=>x.date===selectedDiary) || diaries[0];
      document.getElementById('diary-md').textContent = cur.content || '';
    } else {
      document.getElementById('diary-dates').innerHTML = '';
      document.getElementById('diary-md').textContent = '今晚 23:35 会自动写下第一篇睡前私密日记...';
    }

    const arcs = d.active_arcs || [];
    document.getElementById('arcs-list').innerHTML = arcs.map(a=>
      `<div class="arc"><b>支线「${esc(a.title)}」</b><div style="margin-top:3px;color:var(--muted)">${esc((a.steps||[]).slice(-1)[0] || '')}</div></div>`
    ).join('');

    const evts = (d.world_events || []).slice().reverse();
    document.getElementById('evt-count').textContent = evts.length + ' 条';
    document.getElementById('events-list').innerHTML = evts.length
      ? evts.map(e=>{
          const sum = String(e.summary || '');
          let mood = e.inner_mood || '';
          let thought = e.inner_thought || '';
          if (!thought) {
            const head = sum.slice(0, 22);
            const mt = head ? evtThoughts.find(t => String(t.user_said || '').startsWith(head)) : null;
            if (mt) { mood = mt.mood || '有感'; thought = mt.thought || ''; }
          }
          const txHtml = e.wallet_tx
            ? `<div style="margin-top:4px;"><span style="display:inline-block;padding:1px 7px;border-radius:999px;background:#fdf6ec;border:1px solid #efd9b8;color:#9a5b13;font-size:11.5px;font-weight:500;">💳 ${esc(e.wallet_tx)}</span></div>`
            : '';
          const osHtml = thought
            ? `<div style="margin-top:6px;padding:6px 9px;border-radius:6px;background:#eef6f4;border-left:3px solid var(--teal);font-size:12.5px;color:var(--ink);line-height:1.55"><b style="color:var(--teal)">💭 ${esc(mood || '有感')}</b>：「${esc(thought)}」</div>`
            : '';
          return `<div class="evt"><span class="evt-time">[${esc(e.time)}]</span>${esc(sum)}${txHtml}${osHtml}</div>`;
        }).join('')
      : '<div class="empty">今日暂无世界事件</div>';
  }catch(e){}
}
function pickFilter(n){ thoughtFilter = n; if (n !== '__ALL__') selectedPerson = n; refresh(); }
function switchMobileTab(k){
  ['thoughts','world','person','diary'].forEach(id => {
    const sec = document.getElementById('sec-' + id);
    const btn = document.getElementById('mbtn-' + id);
    if (sec) sec.classList.toggle('m-active', id === k);
    if (btn) btn.classList.toggle('active', id === k);
  });
  window.scrollTo({top: 0, behavior: 'smooth'});
}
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
        meals_getter: Callable[[], str] | None = None,
        wallet_getter: Callable[[], dict[str, Any]] | None = None,
        access_token: str = "",
    ) -> None:
        self.mem = memory
        self.self_name = self_name
        self.host = host
        self.port = int(port)
        self.world_events_dir = Path(world_events_dir) if world_events_dir else None
        self.outfit_getter = outfit_getter
        self.meals_getter = meals_getter
        self.wallet_getter = wallet_getter
        self.access_token = (access_token or "").strip()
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

        chat_summaries: dict[str, str] = {}
        if self.mem.chats_dir.exists():
            for fp in sorted(self.mem.chats_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
                try:
                    lines: list[str] = []
                    cname = ""
                    for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                        ln = ln.strip()
                        if not ln:
                            continue
                        obj = json.loads(ln)
                        if isinstance(obj, dict) and obj.get("summary"):
                            cname = str(obj.get("chat_name") or cname or fp.stem)
                            lines.append(f"[{str(obj.get('date',''))[5:]} {obj.get('time_range','')}] {obj.get('summary')}")
                    if cname and lines:
                        chat_summaries[cname] = "\n\n".join(lines[-25:])
                except Exception:
                    continue

        return {
            "self_name": self.self_name,
            "updated_at": now_dt().strftime("%Y-%m-%d %H:%M:%S"),
            "outfit": self.outfit_getter() if self.outfit_getter else "",
            "meals": self.meals_getter() if self.meals_getter else "",
            "wallet": self.wallet_getter() if self.wallet_getter else None,
            "now_md": self.mem.read_now(),
            "today_summary": self.mem.read_today_summary(),
            "inner_thoughts": self.mem.get_recent_inner_thoughts(limit=40),
            "diaries": self.mem.list_diaries(limit=30),
            "people": people,
            "chat_summaries": chat_summaries,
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

            def _is_authorized(self, query_token: str) -> bool:
                if not parent.access_token:
                    return True
                client_ip = str((self.client_address or ("", 0))[0] or "")
                is_local_direct = (
                    client_ip in ("127.0.0.1", "::1")
                    and not self.headers.get("Cf-Connecting-Ip")
                    and not self.headers.get("X-Forwarded-For")
                )
                if is_local_direct:
                    return True
                if query_token and hmac.compare_digest(query_token, parent.access_token):
                    return True
                hdr_tok = str(self.headers.get("X-Dashboard-Token") or "").strip()
                if hdr_tok and hmac.compare_digest(hdr_tok, parent.access_token):
                    return True
                raw_cookie = self.headers.get("Cookie") or ""
                if raw_cookie:
                    c = SimpleCookie()
                    try:
                        c.load(raw_cookie)
                        m = c.get("ha_dash_token")
                        if m and hmac.compare_digest(str(m.value), parent.access_token):
                            return True
                    except Exception:
                        pass
                return False

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlsplit(self.path or "/")
                path = parsed.path or "/"
                qs = parse_qs(parsed.query or "")
                q_tok = str((qs.get("token") or [""])[0]).strip()

                # If remote caller passes valid ?token=..., persist HttpOnly cookie (30 days) and clean redirect
                if parent.access_token and q_tok and hmac.compare_digest(q_tok, parent.access_token) and path in ("/", "/index.html"):
                    self.send_response(302)
                    self.send_header("Set-Cookie", f"ha_dash_token={parent.access_token}; Path=/; HttpOnly; SameSite=Lax; Max-Age=2592000")
                    self.send_header("Location", "/")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    return

                if not self._is_authorized(q_tok):
                    if path == "/api/state":
                        self.send_response(401)
                        self.send_header("Content-Type", "application/json; charset=utf-8")
                        self.end_headers()
                        self.wfile.write(b'{"error":"unauthorized"}')
                        return
                    auth_html = (
                        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"/>'
                        '<meta name="viewport" content="width=device-width,initial-scale=1"/>'
                        '<title>实时内心看板 · 验证</title>'
                        '<style>body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#f5f3ef;font-family:-apple-system,"PingFang SC",sans-serif;color:#22201d}'
                        '.box{background:#fff;border:1px solid #e6e0d6;border-radius:14px;padding:24px 22px;width:min(340px,90vw);box-shadow:0 4px 18px rgba(0,0,0,.05)}'
                        'h3{margin:0 0 12px;font-size:16px}input{width:100%;box-sizing:border-box;padding:10px 12px;border:1px solid #d9d2c7;border-radius:9px;font-size:14px;margin-bottom:12px}'
                        'button{width:100%;padding:10px;border:0;border-radius:9px;background:#22201d;color:#fff;font-size:14px;cursor:pointer}</style></head>'
                        '<body><form class="box" method="GET" action="/"><h3>🔒 请输入看板访问口令</h3>'
                        '<input type="password" name="token" placeholder="访问口令" autofocus required/>'
                        '<button type="submit">进入实时内心看板</button></form></body></html>'
                    ).encode("utf-8")
                    self.send_response(401)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(auth_html)))
                    self.end_headers()
                    self.wfile.write(auth_html)
                    return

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
                    self.send_header("Cache-Control", "no-store")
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
