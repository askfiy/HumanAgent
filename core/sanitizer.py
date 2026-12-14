"""Text sanitization & chat bubble splitting helpers for human-agent.

Keeps BPE glitch-token regex tables isolated from core engine orchestration logic.
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger("human_agent.sanitizer")

# Strips stray o200k_base Chinese SEO/porn/gambling merged BPE glitch tokens that can leak in sampling tails
_BPE_GLITCH_RE = re.compile(
    r"[\s,_＿￣+]*(?:"
    r"色综合网|色综合|综合色啪|综合色|综合网|第四色|色情网|色视频|"
    r"亚洲国产|亚洲无码|亚洲精品|亚洲视频|亚洲欧美|亚洲综合|亚洲色|亚洲人成|亚洲成|亚洲日韩|亚洲区|亚洲男人天堂|无码亚洲|"
    r"国产精品|精品国产|国产自拍|国产综合|国产成人|在线国产|欧美日韩|日韩欧美|日韩在线|中文日韩|"
    r"久久综合久久爱|久久综合久久|久久综合网|久久综合|久久精品国产|久久精品|久久国产视频|久久国产|久久免费热在线精品|久久免费|久久热|久久爱|久久久久久?|综合久久|久在线|"
    r"婷婷五月天?|五月婷婷|丁香五月天?|五月丁香|青青草(?!原)|青青青|草榴|麻豆传媒|"
    r"一本道高清无码|日本一本道|一本道|大香蕉伊人|大香蕉网|在线大香蕉|大香蕉|"
    r"精品一区二区三区|无码一区二区三区|一区二区三区|一区二区|精品一区|热这里只有精品|这里只有精品|这里只精品|只有精品|热在线精品|热久久精品|在线精品视频|在线精品|在线视频精品|视频精品|精品视频|"
    r"最新高清无码专区|最新高清无码|无码不卡高清免费v?|无码不卡|无码专区|无码中文字幕|中文无码|无码高清|无码视频|高清无码|免费无码|不卡无码|"
    r"中文字幕无码|中文字幕在线|在线观看中文字幕|中文字幕|"
    r"免费视频在线观看|免费视频观看|免费观看视频|免费在线观看|免费视频|免费观看|免费播放|免费高清|av不卡免费播放|不卡免费播放|"
    r"在线观看视频|电影在线观看|视频在线观看|手机在线观看|高清在线观看|人片在线观看|片在线观看|网站免费观看|在线观看|视频在线播放|片在线播放|在线播放|在线视频观看|在线视频|视频在线|在线看片|在线影院|在线电影|在线不卡|手机在线|高清在线|综合在线|超碰在线|"
    r"日本毛片免费视频观看|毛片高清免费视频|毛片免费视频观看|毛片免费观看|高清毛片在线看|高清毛片|一级毛片|A级毛片|级毛片|黄色录像影片|黄色录像|成人电影|成人视频|成人网|伦理电影|伦理片|午夜福利|福利视频|高清免费视频|高清视频免费|高清免费|自拍偷拍|偷拍自拍|偷拍视频|自拍视频|人人爽人人|人人爽|啪啪啪|"
    r"(?:微信公众号|公众号|微信里的|微信上的|微信的|微信|手机版|手机上|手机|qq的|qq|腾讯|全民|中国福利|福利|体育|海南|新|玩|买|在|和|的)?"
    r"(?:天天中彩票|天天爱彩票|天天买彩票|天天赢彩票|天天乐彩票|天天送钱彩票|天天送彩票|天天好彩票|天天购彩票|天天乐购彩票|天天大奖彩票站|天天种彩票|天天中奖彩票|天天彩票网?|大发彩票网?|大发快三|大发时时彩|大发分分彩|彩神争霸(?:大发)?快三|重庆时时彩|腾讯分分彩|老时时彩|分时时彩|时时彩|分分彩|北京赛车pk?|极速赛车|香港六合彩|六合彩|彩经彩票|人人中彩票|天空彩票|申博太阳城|开元棋牌|大发棋牌|澳门新葡京)(?:[a-zA-Z0-9\u4e00-\u9fff]{0,6})?|"
    r"彩票(?:平台招商|平台注册|平台开户|平台|官网|网站|注册|开户|招商|总代理|总代|直属|主管|开号|计划|代理|论坛|软件|网址|登录|下载|娱乐注册|娱乐|开奖)|购彩(?:平台|官网)|博彩公司|娱乐城|棋牌(?:游戏官网|官网)|开奖(?:结果查询|现场直播|结果|号码|记录|直播|现场)"
    r")",
    flags=re.I,
)
_STRAY_SCRIPT_RE = re.compile(r"[\u0370-\u10FF\u1200-\u1DFF\u2C00-\u2DFF]+")


def clean_speech(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"<(?:img|br)\b[^>]*?/?>", "", t, flags=re.I)
    t = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", t)
    if _BPE_GLITCH_RE.search(t):
        logger.warning("Stripped o200k_base BPE glitch token from output: %r", t[:120])
        t = _BPE_GLITCH_RE.sub("", t)
    t = _STRAY_SCRIPT_RE.sub("", t)
    t = re.sub(r"[ \t]{2,}", " ", t).strip()
    if len(t) <= 35 and t.endswith("。") and not t.endswith("。。"):
        t = t[:-1].strip()
    return t


def split_bubbles(raw: str) -> list[str]:
    s = (raw or "").strip()
    if not s:
        return []
    s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s).strip()
    if s in ("[SILENT]", "SILENT", "NO_REPLY", "[不回]"):
        return []
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    out: list[str] = []
    for ln in lines:
        if ln in ("[SILENT]", "SILENT", "NO_REPLY", "[不回]"):
            return []
        ln = re.sub(r"^(?:\[?(?:我|你)\]?\s*[:：]\s*)+", "", ln).strip()
        if len(ln) >= 2 and ((ln[0] == '"' and ln[-1] == '"') or (ln[0] == "“" and ln[-1] == "”")):
            ln = ln[1:-1].strip()
        ln = clean_speech(ln)
        if ln:
            out.append(ln)
    if len(out) > 3:
        out = out[:2] + ["，".join(out[2:])]
    return out
