"""Pluggable WeChat Moments Actions (browse_moments with likes/comments, post_moment with optional photo)."""
from __future__ import annotations

from typing import Any

from core.engine import clean_speech
from core.protocols import ActionResult

_AD_KWS = ("广告", "三角洲行动", "免费领取", "限时福利", "点击查看", "立即下载", "手游")


def _format_moment(r: dict[str, Any]) -> str:
    sid = str(r.get("sns_id") or r.get("id") or "").strip()
    who = "你自己" if r.get("is_self") else str(r.get("nickname") or r.get("author") or r.get("username") or "好友")
    ct = str(r.get("content") or r.get("text") or "").strip()[:100]
    mc = int(r.get("media_count") or 0) or (len(r.get("images") or []) if isinstance(r.get("images"), list) else 0)
    prefix = f"[sns_id={sid}] " if sid else ""
    s = f"{prefix}{who}: 「{ct}」" + (f"({mc}图)" if mc else "")
    likes = [
        str(lk.get("nickname") or lk.get("username") or lk).strip()
        for lk in (r.get("likes") or [])
        if (isinstance(lk, dict) and (lk.get("nickname") or lk.get("username"))) or isinstance(lk, str)
    ][:8]
    if likes:
        s += f" | 点赞: {'、'.join(likes)}"
    c_parts = []
    for cm in (r.get("comments") or [])[-6:]:
        if not isinstance(cm, dict):
            continue
        c_txt = str(cm.get("content") or cm.get("text") or "").strip()[:75]
        if c_txt:
            c_au = str(cm.get("nickname") or cm.get("username") or "好友").strip()
            c_to = str(cm.get("reply_to_nickname") or cm.get("ref_nickname") or "").strip()
            c_id = str(cm.get("comment_id") or "").strip()
            cid_tag = f"[cid={c_id}]" if c_id and c_id != "0" else ""
            c_parts.append(f"{cid_tag}{c_au}{('回复' + c_to) if c_to else ''}:「{c_txt}」")
    if c_parts:
        s += " | 评论区: " + " ; ".join(c_parts)
    return s


class BrowseMomentsAction:
    name = "browse_moments"
    description = "刷一下微信朋友圈，查看好友最近发了什么动态，以及朋友圈里的点赞和评论区留言。"
    input_schema = {
        "type": "object",
        "properties": {"limit": {"type": "integer", "description": "看最近几条（默认 10）"}},
    }
    scopes = ("chat", "idle")

    def is_available(self) -> bool:
        return True

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        ch = env.get("channel")
        mem = env.get("memory")
        if not ch or not hasattr(ch, "get_moments"):
            return ActionResult(ok=False, text="当前聊天软件不支持刷朋友圈")
        limit = max(3, min(15, int(args.get("limit") or 10)))
        rows, err = await ch.get_moments(limit=limit)
        if mem:
            await mem.record_moments_browsed()
        if err == "moments_not_loaded":
            return ActionResult(ok=False, text="朋友圈页面还没点开加载，暂时刷不到")
        clean_rows = []
        for r in rows:
            au = str(r.get("nickname") or r.get("author") or "")
            ct = str(r.get("content") or r.get("text") or "").strip()
            if ct and not any(k in ct or k in au for k in _AD_KWS):
                clean_rows.append(_format_moment(r))
        if not clean_rows:
            return ActionResult(ok=True, text="朋友圈暂时没刷到什么新动态")
        summary = "\n".join(f"- {x}" for x in clean_rows[:10])
        if mem:
            await mem.append_raw_note("moments_read", summary[:600])
        return ActionResult(ok=True, text="刚刷到的朋友圈动态（含点赞与评论区）：\n" + summary)


class PostMomentAction:
    name = "post_moment"
    description = (
        "发一条真实有活人感、记录生活与心情的朋友圈（支持 1~3 张明亮温馨好看的生活配图）。"
        "像真 26 岁女生发朋友圈：记录开心瞬间、美食/新物件/穿搭/猫咪/小情绪，自然有温度，绝不写阴郁天气播报或发灰暗惊悚配图。"
    )
    input_schema = {
        "type": "object",
        "properties": {
            "content": {
                "type": "string",
                "description": "自然有温度的朋友圈文案（15~80字，记录今天的生活碎片、小开心和真实心情，像真女生发朋友圈，可带1~2个自然表情或换行，不写成干巴巴汇报，不泄对方隐私）",
            },
            "reuse_recent_photos": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "强烈推荐！如果要把你刚才拍过发给别人（或手机相册里已有）的原图直接拿去发朋友圈，直接传 ['latest']（或具体相册ID/画面关键词，如 ['烤红薯']）"
                    "即可复用完全相同的原图，绝不要重新拍一张长得不一样的！可与 photo_scenes 混搭（总计最多 3 张）。"
                ),
            },
            "photo_scenes": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "可选：需要新拍的 1~3 张明亮温馨好看的生活照画面描述（如果已经用 reuse_recent_photos 复用了刚拍的原图，这里只填需要额外补拍的图或直接留空）。"
                    "发朋友圈请优先以自己为主角多用自然自拍或定时延迟拍摄（摆自然生动的动作，不呆板）；"
                    "多图时可搭配 1~2 张干净的纯风景、纯美食或纯拍汤圆萌照（纯静物/风景/单拍猫时不要单独露一只手入镜）。"
                ),
            },
            "photo_scene": {
                "type": "string",
                "description": "单张配图时的画面描述（优先写以自己为主角的生动自拍/iPhone定时延迟拍摄姿势，或干净的纯风景/纯拍猫，不要单独露一只手；若已填 photo_scenes 可留空）",
            },
        },
        "required": ["content"],
    }
    scopes = ("chat", "idle")

    def __init__(self, photo_action: Any = None) -> None:
        self.photo_action = photo_action

    def is_available(self) -> bool:
        return True

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        ch = env.get("channel")
        mem = env.get("memory")
        if not ch or not hasattr(ch, "post_moment"):
            return ActionResult(ok=False, text="当前通道不支持发朋友圈")
        txt = clean_speech(str(args.get("content") or ""))
        if not txt:
            return ActionResult(ok=False, text="朋友圈内容为空")

        raw_reuse = args.get("reuse_recent_photos")
        reuse_keys: list[str] = []
        if isinstance(raw_reuse, list):
            reuse_keys = [str(x).strip() for x in raw_reuse if str(x).strip()][:3]
        elif isinstance(raw_reuse, str) and raw_reuse.strip():
            reuse_keys = [raw_reuse.strip()]

        raw_scenes = args.get("photo_scenes")
        scenes: list[str] = []
        if isinstance(raw_scenes, list):
            scenes = [str(s).strip() for s in raw_scenes if str(s).strip()][:3]
        single = str(args.get("photo_scene") or "").strip()
        if not scenes and single:
            scenes = [single]

        imgs: list[str] = []
        captions: list[str] = []
        if reuse_keys and self.photo_action and hasattr(self.photo_action, "get_camera_roll_photo"):
            for rk in reuse_keys:
                if len(imgs) >= 3:
                    break
                jb64, cap = self.photo_action.get_camera_roll_photo(rk)
                if jb64:
                    imgs.append(jb64)
                    captions.append(cap or f"原图:{rk}")
        if scenes and self.photo_action:
            for sc in scenes:
                if len(imgs) >= 3:
                    break
                jb64, cap = await self.photo_action.generate_with_check(sc, env.get("llm"))
                if jb64:
                    imgs.append(jb64)
                    captions.append(cap or sc)
        ok = await ch.post_moment(txt, images=imgs)
        if ok:
            cap_str = "；".join(captions)
            if mem:
                await mem.record_moment_posted()
                await mem.append_raw_note("moment_posted", f"发了朋友圈：「{txt}」" + (f" (配图：{cap_str})" if cap_str else ""))
            return ActionResult(ok=True, text=f"朋友圈已发出：「{txt}」" + (f"（带{len(imgs)}张配图：{cap_str}）" if imgs else ""))
        return ActionResult(ok=False, text="刚才朋友圈一直转圈没确认发出去（先别连续重发，如实跟对方说刚卡住没发上去即可）")


class InteractMomentAction:
    name = "interact_moment"
    description = (
        "给某条朋友圈点赞或发评论（也可以在自己朋友圈评论区回复好友的留言）。"
        "需要传入朋友圈列表里显示的 sns_id。"
    )
    input_schema = {
        "type": "object",
        "properties": {
            "sns_id": {"type": "string", "description": "朋友圈的 sns_id（从朋友圈列表的 [sns_id=...] 获取）"},
            "action": {
                "type": "string",
                "enum": ["like", "comment"],
                "description": "'like' 为点赞，'comment' 为发评论/回复评论",
            },
            "content": {
                "type": "string",
                "description": "当 action='comment' 时必填：自然简短的一句评论（4~35字，口语化，不端着）",
            },
            "reply_comment_id": {
                "type": "string",
                "description": (
                    "可选：仅当 action='comment' 且你要单独点着某条评论回复对方（微信里显示『回复 某人: ...』）时，"
                    "填入目标评论的 comment_id（来自评论区 [cid=...]）；直接评论整条朋友圈时留空。"
                ),
            },
        },
        "required": ["sns_id", "action"],
    }
    scopes = ("chat", "idle")

    def __init__(self, moments_ctx: Any = None) -> None:
        self.moments_ctx = moments_ctx

    def is_available(self) -> bool:
        return True

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        ch = env.get("channel")
        mem = env.get("memory")
        if not ch or not hasattr(ch, "interact_moment"):
            return ActionResult(ok=False, text="当前通道不支持朋友圈点赞或评论")
        sid = str(args.get("sns_id") or "").strip()
        act = str(args.get("action") or "like").strip().lower()
        if not sid:
            return ActionResult(ok=False, text="缺少朋友圈 sns_id")
        if act not in ("like", "comment"):
            return ActionResult(ok=False, text="action 只能是 like 或 comment")

        txt = ""
        rcid = ""
        if act == "comment":
            txt = clean_speech(str(args.get("content") or ""))
            if not txt:
                return ActionResult(ok=False, text="评论内容为空")
            rcid = str(args.get("reply_comment_id") or "").strip()
            if rcid == "0":
                rcid = ""

        ok, detail = await ch.interact_moment(sid, action=act, content=txt, reply_comment_id=rcid)
        if ok:
            if mem:
                if act == "like":
                    await mem.append_raw_note("moment_like", f"给朋友圈(sns_id={sid})点了赞")
                elif rcid:
                    await mem.append_raw_note("moment_comment", f"在朋友圈(sns_id={sid})回复评论(cid={rcid})：「{txt}」")
                else:
                    await mem.append_raw_note("moment_comment", f"在朋友圈(sns_id={sid})评论：「{txt}」")
            if self.moments_ctx and hasattr(self.moments_ctx, "invalidate"):
                self.moments_ctx.invalidate()
            if act == "like":
                return ActionResult(ok=True, text="已经点过赞了" if detail == "already_liked" else "点赞成功")
            return ActionResult(ok=True, text=f"朋友圈{'回复' if rcid else '评论'}已发出：「{txt}」")
        if detail in ("failed", "preflight"):
            return ActionResult(
                ok=False,
                text="当前微信版本的底层暂未开放朋友圈直接点赞/评论（不要重复重试）；如果想回应熟人的评论，可以直接用 reach_out 在私聊里顺嘴说一句。",
            )
        return ActionResult(ok=False, text=f"朋友圈操作暂未成功（{detail}）")
