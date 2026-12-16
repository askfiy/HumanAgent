"""Zero-dependency pure-Python Okapi BM25 search engine over white-box Markdown & JSONL memory.

Supports mixed Chinese (CJK unigram/bigram/trigram sliding windows) + English/numeric tokenization,
incremental mtime-based index caching, per-chat affinity boosting, and timestamp cutoff filtering
so automatic pre-recall never duplicates messages already inside the active short chat window.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_STOP_TOKENS: frozenset[str] = frozenset({
    "什么", "怎么", "这个", "那个", "就是", "一个", "不是", "可以", "还是", "没有", "已经",
    "真的", "哈哈", "哈哈哈", "好的", "行吧", "嗯呐", "知道", "觉得", "现在", "刚才", "自己",
    "我们", "你们", "他们", "因为", "所以", "但是", "不过", "然后", "如果", "虽然", "一下",
    "一点", "这么", "那么", "这里", "那里", "时候", "东西", "事情", "说话", "聊天", "消息",
    "回复", "今天", "昨天", "明天", "晚上", "早上", "中午", "下午", "小时", "分钟", "问题",
    "意思", "感觉", "应该", "可能", "大概", "或者", "而且", "其实", "本来", "一直", "还是",
    "记得", "以为", "以前", "之前", "之后", "上面", "下面", "里面", "外面", "多少", "怎么",
    "那个", "这个", "什么", "哪里", "哪儿", "这么", "那么", "一下", "一会", "一会儿", "刚才",
    "的", "了", "呢", "吧", "啊", "呀", "嘛", "哦", "嗯", "哈", "喔", "额", "呃", "就", "都",
    "也", "还", "在", "是", "我", "你", "他", "她", "它", "有", "不", "没", "要", "会", "去",
    "来", "到", "说", "看", "想", "好", "行", "这", "那", "吗", "么", "很", "太", "真", "挺",
    "什", "怎", "哪", "个", "一", "下", "上", "里", "外", "人", "事", "着", "过", "得", "地",
    "给", "把", "被", "跟", "和", "与", "对", "向", "从", "比", "让", "叫", "问", "答", "回",
    "刚", "才", "再", "又", "先", "后", "别", "只", "能", "可", "以", "为", "因", "但", "而",
    "知", "道", "觉", "得", "样", "点", "些", "多", "少", "大", "小", "老", "新", "早", "晚",
})

_WORD_RE = re.compile(r"[a-z0-9_+#.-]{2,}", re.I)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """Hybrid tokenizer: lowercase alphanumerics + CJK bigrams/trigrams + high-info CJK content chars."""
    if not text:
        return []
    low = text.lower()
    tokens: list[str] = []
    for m in _WORD_RE.finditer(low):
        w = m.group(0).strip(".-_")
        if len(w) >= 2 and w not in _STOP_TOKENS:
            tokens.append(w)
    for m in _CJK_RUN_RE.finditer(low):
        run = m.group(0)
        n = len(run)
        # High-information CJK content chars (e.g. '姓', '伞', '猫', '钱') bridge queries like "我姓什么" <-> "均姓崔"
        for ch in run:
            if ch not in _STOP_TOKENS:
                tokens.append(f"c:{ch}")
        if n >= 2:
            for i in range(n - 1):
                bi = run[i : i + 2]
                if bi not in _STOP_TOKENS:
                    tokens.append(bi)
        if n >= 3:
            for i in range(n - 2):
                tri = run[i : i + 3]
                if tri not in _STOP_TOKENS:
                    tokens.append(tri)
    return tokens


@dataclass(slots=True)
class IndexedDoc:
    doc_id: str
    source: str          # "raw" | "chat_summary" | "timeline" | "diary" | "wiki" | "world_event"
    date: str            # YYYY-MM-DD
    time_label: str      # HH:MM or HH:MM-HH:MM
    chat_id: str
    ts: float            # max timestamp in this chunk (0.0 for static wiki/diary)
    text: str            # compact human-readable snippet
    tf: Counter[str]
    dl: int


class MemoryBM25Index:
    """Fast in-memory Okapi BM25 index with automatic mtime-based invalidation."""

    def __init__(self, mem_root: Path, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.root = Path(mem_root)
        self.k1 = k1
        self.b = b
        self._sig: tuple[int, float] = (0, 0.0)
        self._docs: list[IndexedDoc] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 1.0

    def _collect_source_files(self) -> list[Path]:
        files: list[Path] = []
        for sub, pat in (
            (self.root / "raw", "*.jsonl"),
            (self.root / "chats", "*.jsonl"),
            (self.root / "timeline", "*.md"),
            (self.root / "diary", "*.md"),
            (self.root / "wiki", "*.md"),
            (self.root.parent / "world_events", "*.json"),
        ):
            if not sub.exists():
                continue
            for p in sub.rglob(pat):
                if p.is_file() and p.name.lower() not in ("index.md", "log.md", "state.json"):
                    files.append(p)
        return files

    def _compute_signature(self, files: list[Path]) -> tuple[int, float]:
        max_mt = 0.0
        total_sz = 0
        for p in files:
            try:
                st = p.stat()
                total_sz += st.st_size
                if st.st_mtime > max_mt:
                    max_mt = st.st_mtime
            except OSError:
                continue
        return (len(files) * 1_000_000 + (total_sz % 1_000_000), max_mt)

    def _add_doc(
        self,
        docs: list[IndexedDoc],
        *,
        doc_id: str,
        source: str,
        date: str,
        time_label: str,
        chat_id: str,
        ts: float,
        text: str,
    ) -> None:
        toks = tokenize(text)
        if len(toks) < 2:
            return
        tf = Counter(toks)
        docs.append(
            IndexedDoc(
                doc_id=doc_id,
                source=source,
                date=date,
                time_label=time_label,
                chat_id=chat_id,
                ts=ts,
                text=text.strip(),
                tf=tf,
                dl=len(toks),
            )
        )

    def _rebuild(self, files: list[Path]) -> None:
        docs: list[IndexedDoc] = []
        raw_root = self.root / "raw"
        chats_root = self.root / "chats"
        tl_root = self.root / "timeline"
        diary_root = self.root / "diary"
        wiki_root = self.root / "wiki"
        we_root = self.root.parent / "world_events"

        for p in sorted(files):
            try:
                # 1. Immutable raw JSONL -> overlapping 3-message conversational chunks per chat
                if p.is_relative_to(raw_root):
                    rel = str(p.relative_to(raw_root)).replace("\\", "/")
                    date_str = rel.replace(".jsonl", "").replace("/", "-")
                    per_chat: dict[str, list[dict[str, Any]]] = {}
                    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            rec = json.loads(ln)
                        except Exception:
                            continue
                        et = str(rec.get("event_type") or "")
                        if et == "moments_read":
                            continue
                        if et == "message":
                            cid = str(rec.get("chat_id") or "")
                            per_chat.setdefault(cid, []).append(rec)
                        elif et in ("world_event", "moment_posted", "web_browse"):
                            txt = re.sub(r"\s+", " ", str(rec.get("text") or "")).strip()
                            if txt:
                                t = str(rec.get("time") or "")[:5]
                                self._add_doc(
                                    docs,
                                    doc_id=f"raw_ev:{date_str}:{t}:{len(docs)}",
                                    source="raw",
                                    date=date_str,
                                    time_label=t,
                                    chat_id="",
                                    ts=float(rec.get("ts") or 0.0),
                                    text=f"[{date_str} {t}][{et}] {txt[:220]}",
                                )
                    for cid, msgs in per_chat.items():
                        step = 2
                        win = 3
                        for i in range(0, len(msgs), step):
                            chunk = msgs[i : i + win]
                            if not chunk:
                                continue
                            t0 = str(chunk[0].get("time") or "")[:5]
                            t1 = str(chunk[-1].get("time") or "")[:5]
                            tr = t0 if t0 == t1 else f"{t0}-{t1}"
                            cname = str(chunk[-1].get("chat_name") or cid[:10])
                            scope = f"群:{cname}" if chunk[-1].get("is_group") else f"私聊:{cname}"
                            lines = []
                            for m in chunk:
                                who = "我" if m.get("role") == "assistant" else str(m.get("sender_name") or "对方")
                                mt = re.sub(r"\s+", " ", str(m.get("text") or "")).strip()
                                if mt:
                                    lines.append(f"{who}: {mt[:160]}")
                            if not lines:
                                continue
                            body = f"[{date_str} {tr}][{scope}] " + " | ".join(lines)
                            self._add_doc(
                                docs,
                                doc_id=f"raw:{date_str}:{cid}:{i}",
                                source="raw",
                                date=date_str,
                                time_label=tr,
                                chat_id=cid,
                                ts=float(chunk[-1].get("ts") or 0.0),
                                text=body,
                            )

                # 2. Per-chat objective episode summaries
                elif p.is_relative_to(chats_root):
                    for idx, ln in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines()):
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            obj = json.loads(ln)
                        except Exception:
                            continue
                        sm = str(obj.get("summary") or "").strip()
                        if not sm:
                            continue
                        ds = str(obj.get("date") or "")
                        tr = str(obj.get("time_range") or "")
                        cid = str(obj.get("chat_id") or p.stem)
                        cn = str(obj.get("chat_name") or cid[:10])
                        self._add_doc(
                            docs,
                            doc_id=f"chat_sum:{cid}:{idx}",
                            source="chat_summary",
                            date=ds,
                            time_label=tr,
                            chat_id=cid,
                            ts=float(obj.get("last_msg_ts") or obj.get("ts") or 0.0),
                            text=f"[{ds} {tr}][客观摘要:{cn}] {sm}",
                        )

                # 3. Daily world events JSON
                elif we_root.exists() and p.is_relative_to(we_root):
                    we_data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                    ds = str(we_data.get("date") or "")
                    for idx, ev in enumerate(we_data.get("events") or []):
                        if not isinstance(ev, dict):
                            continue
                        sm = str(ev.get("summary") or ev.get("text") or "").strip()
                        if not sm:
                            continue
                        tm = str(ev.get("time") or "")
                        self._add_doc(
                            docs,
                            doc_id=f"we:{ds}:{idx}",
                            source="world_event",
                            date=ds,
                            time_label=tm,
                            chat_id="",
                            ts=float(ev.get("ts") or 0.0),
                            text=f"[{ds} {tm}][身边事件] {sm[:220]}",
                        )

                # 4. Markdown files (timeline, diary, wiki)
                elif p.suffix == ".md":
                    txt = p.read_text(encoding="utf-8", errors="replace").strip()
                    if not txt:
                        continue
                    rel = str(p.relative_to(self.root)).replace("\\", "/")
                    src = "wiki"
                    ds = ""
                    if p.is_relative_to(tl_root):
                        src = "timeline"
                        ds = str(p.relative_to(tl_root)).replace("\\", "/").replace(".md", "").replace("/", "-")
                    elif p.is_relative_to(diary_root):
                        src = "diary"
                        ds = str(p.relative_to(diary_root)).replace("\\", "/").replace(".md", "").replace("/", "-")
                    # Split into clean paragraph/section chunks
                    paras = [seg.strip() for seg in re.split(r"\n\s*\n", txt) if seg.strip()]
                    for idx, para in enumerate(paras):
                        flat = re.sub(r"\s+", " ", para)
                        self._add_doc(
                            docs,
                            doc_id=f"md:{rel}:{idx}",
                            source=src,
                            date=ds,
                            time_label="",
                            chat_id="",
                            ts=0.0,
                            text=f"[{rel}] {flat[:260]}",
                        )
            except Exception:
                continue

        df: Counter[str] = Counter()
        total_dl = 0
        for d in docs:
            total_dl += d.dl
            for tok in d.tf:
                df[tok] += 1
        self._docs = docs
        self._df = df
        self._avgdl = (total_dl / len(docs)) if docs else 1.0

    def ensure_fresh(self) -> None:
        files = self._collect_source_files()
        sig = self._compute_signature(files)
        if sig != self._sig:
            self._rebuild(files)
            self._sig = sig

    def search(
        self,
        query: str,
        *,
        chat_id: str = "",
        date_filter: str = "",
        exclude_raw_after_ts: float = 0.0,
        sources: set[str] | None = None,
        top_k: int = 6,
        min_score: float = 2.0,
    ) -> list[tuple[float, IndexedDoc]]:
        """Runs Okapi BM25 ranking with chat affinity boost and deduplication."""
        q_toks = tokenize(query)
        if not q_toks:
            return []
        self.ensure_fresh()
        if not self._docs:
            return []

        n_docs = len(self._docs)
        q_counts = Counter(q_toks)
        idf_map: dict[str, float] = {}
        for tok in q_counts:
            df = self._df.get(tok, 0)
            if df > 0:
                idf_map[tok] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        if not idf_map:
            return []

        df_str = (date_filter or "").strip()
        scored: list[tuple[float, IndexedDoc]] = []
        k1, b, avgdl = self.k1, self.b, self._avgdl

        for doc in self._docs:
            if sources and doc.source not in sources:
                continue
            if df_str and doc.date and not doc.date.startswith(df_str):
                continue
            if exclude_raw_after_ts > 0.0 and doc.source == "raw" and doc.chat_id == chat_id and doc.ts >= exclude_raw_after_ts:
                continue

            score = 0.0
            matched_terms = 0
            for tok, qf in q_counts.items():
                tf = doc.tf.get(tok, 0)
                if tf <= 0:
                    continue
                idf = idf_map.get(tok, 0.0)
                if idf <= 0.0:
                    continue
                matched_terms += 1
                denom = tf + k1 * (1.0 - b + b * (doc.dl / avgdl))
                w = 0.55 if tok.startswith("c:") else 1.0
                score += w * idf * ((tf * (k1 + 1.0)) / denom) * (1.0 + 0.15 * min(qf - 1, 3))

            if score <= 0.0:
                continue
            # Require at least 2 distinct matched terms for longer queries so random single-word collisions don't surface noise
            if len(idf_map) >= 3 and matched_terms < 2 and score < min_score * 1.6:
                continue
            # Chat affinity & source weighting: prefer current chat's verbatim raw turns and objective summaries
            if chat_id and doc.chat_id == chat_id:
                score *= 1.35
            elif doc.source == "chat_summary":
                score *= 1.15
            elif doc.source == "world_event":
                score *= 1.05
            if score >= min_score:
                scored.append((score, doc))

        scored.sort(key=lambda x: (x[0], x[1].ts), reverse=True)

        # Deduplicate overlapping raw chunks / near-identical timestamps
        picked: list[tuple[float, IndexedDoc]] = []
        seen_sig: list[tuple[str, float]] = []
        for sc, doc in scored:
            if doc.source == "raw" and doc.ts > 0:
                if any(c == doc.chat_id and abs(t - doc.ts) <= 25.0 for c, t in seen_sig):
                    continue
                seen_sig.append((doc.chat_id, doc.ts))
            picked.append((sc, doc))
            if len(picked) >= top_k:
                break
        return picked
