"""Pluggable Photo & Album Actions: direct prompt-to-image + single read-only visual caption."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import random
import re
from pathlib import Path
from typing import Any

from PIL import Image

from core.engine import clean_speech
from core.memory import today_str
from core.prompts import PromptStore
from core.protocols import ActionResult, Attachment, ImageProviderProtocol

logger = logging.getLogger("wechat_agent.action.photo")


def _infer_with_self(scene: str) -> bool:
    """Explicit trigger check (zero fragile keyword guessing): LoRA loads iff `xiaoxiao_girl` is present."""
    return "xiaoxiao_girl" in (scene or "")


class DailyOutfitStore:
    """Locks one AI-generated weather-aware outfit per day (zero hardcoded clothing list)."""

    def __init__(self, path: Path, prompts: PromptStore) -> None:
        self.path = Path(path)
        self.prompts = prompts
        self._lock = asyncio.Lock()

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {}

    def _save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def get_today_outfit(self) -> str:
        data = self._load()
        if data.get("date") == today_str() and data.get("outfit_cn"):
            return str(data["outfit_cn"])
        return str(data.get("outfit_cn") or "舒适日常休闲穿搭")

    async def ensure_today_outfit(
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
        if not force and data.get("date") == td and data.get("outfit_cn"):
            return str(data["outfit_cn"])

        async with self._lock:
            data = self._load()
            if not force and data.get("date") == td and data.get("outfit_cn"):
                return str(data["outfit_cn"])
            if not llm:
                return self.get_today_outfit()

            history = list(data.get("history") or [])
            prev_date = str(data.get("date") or "")
            prev_cn = str(data.get("outfit_cn") or "")
            if prev_date and prev_cn and not any(h.get("date") == prev_date for h in history):
                history.append({"date": prev_date, "outfit_cn": prev_cn})
            history = history[-7:]
            hist_lines = "\n".join(f"- {h.get('date')}: {h.get('outfit_cn')}" for h in history[-5:]) or "（暂无）"

            clock_line = await clock_ctx.get_text({}) if clock_ctx else f"今天日期：{td}"
            weather_line = await weather_ctx.get_text({}) if weather_ctx else "天气未知"

            prompt = self.prompts.render(
                "outfit.generate_prompt",
                persona=(persona_text or "")[:320],
                clock_line=clock_line,
                weather_line=weather_line,
                recent_history=hist_lines,
            )
            outfit_cn = ""
            try:
                extra = llm.extra_body("low") if hasattr(llm, "extra_body") else None
                kwargs: dict[str, Any] = {
                    "model": llm.model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.85,
                    "top_p": 0.88,
                    "max_tokens": 800,
                }
                if extra:
                    kwargs["extra_body"] = extra
                resp = await asyncio.wait_for(llm.client.chat.completions.create(**kwargs), timeout=25.0)
                raw = str((resp.choices[0].message.content or "") if resp.choices else "").strip()
                raw_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I).strip()
                try:
                    obj = json.loads(raw_clean)
                    if isinstance(obj, dict):
                        outfit_cn = clean_speech(str(obj.get("outfit_cn") or ""))
                except Exception:
                    m = re.search(r'"outfit_cn"\s*:\s*"([^"]+)"', raw_clean)
                    outfit_cn = clean_speech(m.group(1) if m else raw_clean)
            except Exception as e:
                logger.warning("Dynamic AI outfit generation failed: %r", e)

            outfit_cn = outfit_cn.strip("。.")[:48]
            if not outfit_cn or len(outfit_cn) < 4:
                return self.get_today_outfit()

            if not any(h.get("date") == td for h in history):
                history.append({"date": td, "outfit_cn": outfit_cn})
            else:
                for h in history:
                    if h.get("date") == td:
                        h["outfit_cn"] = outfit_cn
            self._save({"date": td, "outfit_cn": outfit_cn, "weather": weather_line[:90], "history": history[-7:]})
            logger.info("Generated weather-aware daily outfit (%s): %s", td, outfit_cn)
            return outfit_cn


class DailyOutfitContext:
    """Single-source-of-truth outfit context (auto-injected in idle; self-loaded in chat via check_life_info)."""

    name = "daily_outfit"
    scopes = ("idle",)

    def __init__(self, store: DailyOutfitStore, weather_ctx: Any = None, clock_ctx: Any = None) -> None:
        self.store = store
        self.weather_ctx = weather_ctx
        self.clock_ctx = clock_ctx

    async def get_text(self, env: dict[str, Any]) -> str:
        engine = env.get("engine")
        persona = engine.read_background() if engine and hasattr(engine, "read_background") else ""
        outfit = await self.store.ensure_today_outfit(
            llm=env.get("llm"),
            weather_ctx=self.weather_ctx,
            clock_ctx=self.clock_ctx,
            persona_text=persona,
        )
        return f"今日穿搭：{outfit}"


class TakePhotoAction:
    name = "take_photo"
    description = (
        "现场拍一张真实自然的生活照或自拍：根据当下上下文直接写一句你想拍的画面描述即可出图发出（拍自己/和猫同框把 with_self 设为 true，纯风景/美食/单拍猫设为 false）。"
    )
    input_schema = {
        "type": "object",
        "properties": {
            "scene": {
                "type": "string",
                "description": (
                    "写给生图模型的简洁**英文**画面描述（与本地 LoRA 训练集完全同分布，画质和人脸最稳！）："
                    "① **凡是你本人出镜（自拍/抓拍/和猫合照），必须以 `xiaoxiao_girl, a 26-year-old Chinese woman, ` 开头**，并设 `with_self=true`；纯风景/美食/单拍猫（写 `a chubby orange-and-white tabby cat`）绝不写 `xiaoxiao_girl`，并设 `with_self=false`。"
                    "② **镜头构图（人脸最稳，完全禁止对镜拍！）**：优先拍**胸上/半身自然抓拍**（`chest-up candid portrait`、`medium waist-up candid shot`、`relaxed 3/4 angle handheld selfie`，画面里带点环境、杯子或猫咪，**少拍极端正脸怼脸大头照**以免畸变跑脸）；展示全身穿搭时一律用手机支架定时抓拍（`full-body candid shot taken on tripod timer`），**严禁出现 `mirror` / `mirror selfie` / 对镜拍**。"
                    "③ **表情自然对称（严防大小眼/五官畸变！）**：每张图只写**一个**干净自然的单一神态，严禁把多种矛盾表情混在一起、严禁写 `wink / squinting / one eye closed / puffed cheeks + smile`！优先轮换：`calm off-camera gaze`、`relaxed 3/4 side profile daydreaming`、`soft natural smile`、`bright candid laugh`、`gentle downward gaze looking at cat/coffee`、`subtle cute pout looking slightly aside`、`cool relaxed neutral expression`。"
                    "④ **防穿帮**：程序员看代码/接口文档都在电脑里，绝不画纸质文件或乱码文字屏幕；若重发相册原图则改填 `reuse_photo_id`。"
                ),
            },
            "with_self": {
                "type": "boolean",
                "description": "画面里是否包含你自己出镜：true=自拍/本人出镜/和猫同框；false=只拍猫/风景/美食/物件",
            },
            "reuse_photo_id": {
                "type": "string",
                "description": "可选：从手机最近拍过的相册原图里直接重发，填 'latest'、相册ID 或画面关键词",
            },
        },
        "required": [],
    }
    scopes = ("chat",)

    def __init__(
        self,
        *,
        provider: ImageProviderProtocol,
        instance_dir: Path,
        weather_ctx: Any = None,
        outfit_store: DailyOutfitStore | None = None,
        prompts: PromptStore | None = None,
    ) -> None:
        self.provider = provider
        self.instance_dir = Path(instance_dir)
        self.camera_roll_dir = self.instance_dir / "data" / "camera_roll"
        self.camera_roll_index = self.camera_roll_dir / "index.json"
        self.weather_ctx = weather_ctx
        self.outfit_store = outfit_store
        self.prompts = prompts
        self._available = True

    def _load_camera_roll(self) -> list[dict[str, Any]]:
        if self.camera_roll_index.exists():
            try:
                data = json.loads(self.camera_roll_index.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return [x for x in data if isinstance(x, dict)]
            except Exception:
                pass
        return []

    def _save_to_camera_roll(self, jb64: str, caption: str) -> str:
        """Persists every generated photo into the agent's phone camera roll so DM & Moments can reuse the EXACT same photo."""
        try:
            self.camera_roll_dir.mkdir(parents=True, exist_ok=True)
            from core.memory import now_dt
            dt = now_dt()
            pid = f"p_{dt.strftime('%H%M%S')}_{random.randint(100, 999)}"
            fname = f"{pid}.jpg"
            raw = base64.b64decode(jb64.split(",", 1)[-1])
            (self.camera_roll_dir / fname).write_bytes(raw)
            items = self._load_camera_roll()
            items.append({
                "id": pid,
                "date": dt.strftime("%Y-%m-%d"),
                "time": dt.strftime("%H:%M:%S"),
                "file": fname,
                "caption": (caption or "")[:120],
            })
            # Prune oldest files beyond 24 entries
            if len(items) > 24:
                for old in items[:-24]:
                    try:
                        (self.camera_roll_dir / str(old.get("file") or "")).unlink(missing_ok=True)
                    except Exception:
                        pass
                items = items[-24:]
            tmp = self.camera_roll_index.with_suffix(".tmp")
            tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.camera_roll_index)
            return pid
        except Exception as e:
            logger.debug("Camera roll save skipped: %r", e)
            return ""

    def get_camera_roll_photo(self, selector: str = "latest") -> tuple[str | None, str]:
        """Retrieves an exact original photo from phone camera roll by 'latest', exact id, or caption keyword."""
        items = self._load_camera_roll()
        if not items:
            return None, ""
        sel = (selector or "latest").strip()
        picked: dict[str, Any] | None = None
        if sel.lower() in ("latest", "last", "recent", "最新", "刚才", "刚才那张", "上一张"):
            picked = items[-1]
        else:
            for it in reversed(items):
                if str(it.get("id") or "") == sel:
                    picked = it
                    break
            if picked is None:
                for it in reversed(items):
                    if sel in str(it.get("caption") or ""):
                        picked = it
                        break
        if not picked:
            return None, ""
        fp = self.camera_roll_dir / str(picked.get("file") or "")
        if not fp.exists():
            return None, ""
        try:
            jb64 = base64.b64encode(fp.read_bytes()).decode("ascii")
            return jb64, str(picked.get("caption") or "")
        except Exception:
            return None, ""

    def is_available(self) -> bool:
        return self._available

    def build_prompt(self, scene: str, *, with_self: bool) -> tuple[str, str]:
        """Builds a clean prompt matching the exact LoRA training caption distribution."""
        q = (scene or "candid everyday photo").strip()
        # Only translate proper noun 汤圆 -> cat when NOT referring to food (e.g. 芝麻汤圆)
        q = re.sub(
            r"(?<![芝麻咸甜煮颗碗吃买])(?:一只)?(?:胖乎乎的)?(?:橘白(?:花纹)?(?:中华田园)?)?猫?汤圆(?!馅)",
            "a chubby orange-and-white tabby cat",
            q,
        )
        if with_self:
            # Always anchor `xiaoxiao_girl, ` cleanly at the VERY START (never glued to adjacent words!)
            q = re.sub(r"\bxiaoxiao_girl\b[，,\s]*", "", q).strip("，, ")
            q = re.sub(r"崔晓晓|晓晓", "", q).strip("，, ")
            # Never leave negative smile words in CFG=1.0 prompts
            q = re.sub(r"(?:故意|刻意)?(?:没|不|没有)笑", "calm relaxed neutral expression", q)
            # Completely ban mirror selfies at prompt-sanitization level too
            q = re.sub(r"\bfull[-\s]*body\s+mirror\s+selfie\b", "full-body candid shot taken on tripod timer", q, flags=re.I)
            q = re.sub(r"\bmirror\s+selfie\b", "candid 3/4 angle handheld smartphone portrait", q, flags=re.I)
            q = re.sub(r"\b(?:in\s+front\s+of\s+(?:a\s+|the\s+)?|facing\s+(?:a\s+|the\s+)?)?mirrors?\b", "", q, flags=re.I)
            q = re.sub(r"(?:对着|站在)?镜子(?:前|里)?(?:自)?拍|对镜(?:自)?拍", "手机自然抓拍", q)
            q = re.sub(r"(?:单手|双手)?(?:举着|拿着|手持|端着|对着)(?:iPhone|手机)(?:前置(?:摄像头)?)?", "", q)
            q = re.sub(r"[，,]{2,}", ", ", q).strip("，, ")
            if not re.match(r"^a\s+26-year-old\s+Chinese\s+woman", q, flags=re.I):
                q = f"a 26-year-old Chinese woman, {q}"
            if not re.search(r"\b(hair|ponytail|bun|braid)\b|头发|长发|马尾|丸子头", q, flags=re.I):
                q = f"{q}, shoulder-length dark brown layered hair"
            prompt = f"xiaoxiao_girl, {q}, light natural daily makeup, soft natural daylight, candid smartphone photo"
            return prompt, "selfie"
        prompt = f"{q}, authentic iPhone candid photo, natural lighting"
        return prompt, "scene"

    async def generate_with_check(
        self,
        scene: str,
        llm: Any = None,
        *,
        with_self: bool | None = None,
    ) -> tuple[str | None, str]:
        """Direct single-shot photo generation + single read-only visual caption (0 retries, 0 rejections)."""
        if not await self.provider.health():
            return None, ""
        use_self = _infer_with_self(scene) if with_self is None else bool(with_self)
        prompt, subject = self.build_prompt(scene, with_self=use_self)
        res = await self.provider.generate(prompt=prompt, ref_images=[], width=768, height=1024, subject=subject)
        if not res or not res.get("jpeg_b64"):
            return None, ""
        jb64 = str(res["jpeg_b64"])

        # Read-only 1-sentence factual description of the generated image itself (so chat logs & persona stay grounded)
        caption = (scene or "日常随手拍").strip()[:90]
        if llm and hasattr(llm, "vision_inspect"):
            try:
                vis = await llm.vision_inspect(
                    jb64,
                    "用1~2句简洁客观的大白话直接描述这张照片实际拍到的画面内容（人物动作、表情、穿着或道具、环境光线；有什么说什么，没有的绝不编造）。",
                    max_tokens=260,
                )
                vis_clean = clean_speech(vis)
                if vis_clean:
                    caption = vis_clean[:120]
            except Exception as e:
                logger.debug("Read-only photo caption skipped: %r", e)

        self._save_to_camera_roll(jb64, caption)
        return jb64, caption

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        reuse_id = str(args.get("reuse_photo_id") or "").strip()
        if reuse_id:
            jb64, caption = self.get_camera_roll_photo(reuse_id)
            if jb64:
                return ActionResult(
                    ok=True,
                    text=f"已从手机相册直接发出原图（照片实际画面：{caption}），顺口配一句短话即可。",
                    attachments=[Attachment(kind="image", data_b64=jb64, caption=caption)],
                )
        city = str(getattr(self.weather_ctx, "city", "") or "日常")
        scene = str(args.get("scene") or f"{city}随手拍").strip()
        raw_ws = args.get("with_self")
        with_self = None if raw_ws is None else bool(raw_ws)
        jb64, caption = await self.generate_with_check(scene, env.get("llm"), with_self=with_self)
        if not jb64:
            return ActionResult(ok=False, text="刚刚手机相机卡了一下没拍成，直接用文字聊吧")
        items = self._load_camera_roll()
        pid = str(items[-1].get("id") or "") if items else ""
        pid_note = f"，已存进手机相册 id={pid}" if pid else ""
        return ActionResult(
            ok=True,
            text=f"已经拍好并附带发出照片（照片实际拍到的画面：{caption}{pid_note}），顺口自然配一句短话即可，聊天里提到的画面细节请以实际拍到的画面为准。",
            attachments=[Attachment(kind="image", data_b64=jb64, caption=caption)],
        )


class PickAlbumPhotoAction:
    name = "pick_album_photo"
    description = "从你自己的手机相册存货里挑一张以前拍好存着的照片发出去（先看相册清单或按关键词挑选，自动记录发给过谁防重）。"
    input_schema = {
        "type": "object",
        "properties": {
            "keyword": {"type": "string", "description": "想找的相册照片关键词，如 自拍 / 猫 / 雨天；留空则先查看相册里有哪些图"},
        },
    }
    scopes = ("chat",)

    def __init__(self, instance_dir: Path) -> None:
        self.instance_dir = Path(instance_dir)
        self.album_dir = self.instance_dir / "assets" / "album"
        self.index_path = self.album_dir / "index.md"
        self.sent_state_path = self.instance_dir / "data" / "album_sent.json"

    def _load_sent(self) -> dict[str, list[str]]:
        if self.sent_state_path.exists():
            try:
                d = json.loads(self.sent_state_path.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    return {str(k): [str(x) for x in v] for k, v in d.items() if isinstance(v, list)}
            except Exception:
                pass
        return {}

    def _save_sent(self, state: dict[str, list[str]]) -> None:
        self.sent_state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.sent_state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.sent_state_path)

    def is_available(self) -> bool:
        return self.index_path.exists()

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        if not self.index_path.exists():
            return ActionResult(ok=False, text="相册里暂时还没存照片")
        kw = str(args.get("keyword") or "").strip().lower()
        lines = self.index_path.read_text(encoding="utf-8").splitlines()
        sent_map = self._load_sent()
        if not kw:
            out_lines = []
            for ln in lines[:20]:
                m = re.match(r"^\s*-\s*`([^`]+)`\s*\|\s*([^|]+)", ln)
                if m:
                    rel, desc = m.group(1).strip(), m.group(2).strip()
                    who = "、".join(sent_map.get(rel) or []) or "无"
                    out_lines.append(f"- `{rel}` | {desc} | 已发过: {who}")
                elif ln.strip():
                    out_lines.append(ln)
            return ActionResult(ok=True, text="当前相册清单：\n" + "\n".join(out_lines))

        chat_label = str(env.get("speaker_name") or env.get("chat_id") or "")
        for ln in lines:
            m = re.match(r"^\s*-\s*`([^`]+)`\s*\|\s*([^|]+)", ln)
            if not m:
                continue
            rel, desc = m.group(1).strip(), m.group(2).strip()
            sent_list = sent_map.get(rel) or []
            if kw in desc.lower() or kw in rel.lower():
                if chat_label and chat_label in sent_list:
                    continue
                img_path = (self.album_dir / rel).resolve()
                if not img_path.exists():
                    continue
                im = Image.open(img_path).convert("RGB")
                im.thumbnail((1080, 1080))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=90)
                jb64 = base64.b64encode(buf.getvalue()).decode("ascii")
                if chat_label and chat_label not in sent_list:
                    sent_map[rel] = sent_list + [chat_label]
                    self._save_sent(sent_map)
                return ActionResult(
                    ok=True,
                    text=f"从手机相册挑出了这张照片并附带发出（画面：{desc}）",
                    attachments=[Attachment(kind="image", data_b64=jb64, caption=desc)],
                )
        return ActionResult(ok=False, text=f"相册里没有找到还没发给过对方的「{kw}」照片，可以改用 take_photo 现拍一张")
