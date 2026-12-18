"""Pluggable Photo & Album Actions with AI weather-driven daily outfit, visual entity locking, and Vision check.

Zero hardcoded outfit pools or prompt walls — all templates live in `prompts.yaml`.
"""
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

import yaml
from PIL import Image

from core.engine import clean_speech
from core.memory import today_str
from core.prompts import PromptStore
from core.protocols import ActionResult, Attachment, ImageProviderProtocol

logger = logging.getLogger("wechat_agent.action.photo")


def _detect_subject(query: str, entities: dict[str, Any] | None = None) -> str:
    q = (query or "").strip()
    ent = entities or {}
    self_cfg = ent.get("self") or {}
    cat_cfg = ent.get("cat") or {}
    self_kws = list(self_cfg.get("subject_keywords") or ["自拍", "本人", "我自己", "露脸", "对镜", "穿搭", "合照", "人像"]) + list(self_cfg.get("aliases") or [])
    cat_kws = list(cat_cfg.get("subject_keywords") or ["猫", "小猫", "猫咪", "宠物"])
    is_pure_non_person = bool(re.match(r"^(?:纯美食|纯风景|纯景|纯拍|静物)", q))
    is_selfie = (not is_pure_non_person) and (
        any(str(k) in q for k in self_kws if k)
        or bool(re.search(r"看[向着]?镜头|对[着向]?镜头|直视镜头|女生|女孩|女子|姑娘|少女|人物|人像|半身|正脸|侧脸|露脸", q))
    )
    is_cat = any(str(k) in q for k in cat_kws if k)
    if is_selfie and is_cat:
        return "selfie_with_cat"
    if is_selfie:
        return "selfie"
    if is_cat:
        return "cat"
    return "scene"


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
        "现场拍一张真实自然的生活照（多以自己为主角用 iPhone 前置自拍或定时延迟拍摄，自然做比心/比耶/托腮/wink/捧杯微笑等生动动作；"
        "也可单独拍可爱的橘白猫汤圆、人猫合照、纯风景或美食静物——拍风景/美食/单拍猫时不要单独伸一只手入镜），会自动结合此刻杭州真实天气和天色出图。"
    )
    input_schema = {
        "type": "object",
        "properties": {
            "scene": {
                "type": "string",
                "description": "想新拍的具体画面描述（若要直接重发刚拍过或刚发朋友圈的原图，改填 reuse_photo_id 即可）",
            },
            "reuse_photo_id": {
                "type": "string",
                "description": "可选：从手机最近拍过的相册原图里直接重发，填 'latest'、相册ID 或画面关键词（如 '烤红薯'），确保与朋友圈/私聊是完全同一张图",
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
        weather_ctx: Any,
        outfit_store: DailyOutfitStore,
        prompts: PromptStore,
        recent_poses_path: Path | None = None,
    ) -> None:
        self.provider = provider
        self.instance_dir = Path(instance_dir)
        self.entities_path = self.instance_dir / "assets" / "refs" / "entities.yaml"
        self.recent_poses_path = Path(recent_poses_path) if recent_poses_path else (self.instance_dir / "data" / "recent_poses.json")
        self.camera_roll_dir = self.instance_dir / "data" / "camera_roll"
        self.camera_roll_index = self.camera_roll_dir / "index.json"
        self.weather_ctx = weather_ctx
        self.outfit_store = outfit_store
        self.prompts = prompts
        self._pose_lock = asyncio.Lock()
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

    def _load_recent_poses(self) -> list[dict[str, str]]:
        if self.recent_poses_path.exists():
            try:
                data = json.loads(self.recent_poses_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return [x for x in data if isinstance(x, dict)][-10:]
            except Exception:
                pass
        return []

    def _save_recent_pose(self, tag: str, pose_cn: str) -> None:
        try:
            items = self._load_recent_poses()
            items.append({"date": today_str(), "tag": tag[:16], "pose_cn": pose_cn[:120]})
            self.recent_poses_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.recent_poses_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(items[-10:], ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.recent_poses_path)
        except Exception as e:
            logger.debug("Failed saving recent_poses.json: %r", e)

    async def _plan_dynamic_pose(self, *, scene: str, subject: str, outfit: str, llm: Any) -> str:
        """Uses LLM to invent a fresh, non-repeating iPhone selfie/timer pose per shot."""
        if any(k in scene for k in ("对镜", "镜子")):
            return "自然对镜自拍半身构图，姿态灵动舒展、神态明媚自然"

        async with self._pose_lock:
            recent = self._load_recent_poses()
            recent_lines = (
                "\n".join(f"- [{r.get('tag', '')}] {r.get('pose_cn', '')}" for r in recent[-8:])
                if recent
                else "（暂无历史记录，可自由发挥）"
            )
            if llm is not None:
                subject_label = "女生与橘白猫合照自拍" if subject == "selfie_with_cat" else "女生个人自拍/定时延迟拍"
                prompt = self.prompts.render(
                    "photo.pose_generate_prompt",
                    scene=scene,
                    subject_label=subject_label,
                    outfit=outfit,
                    recent_poses=recent_lines,
                )
                models_to_try: list[str] = []
                for m in (
                    getattr(llm, "compiler_model_name", ""),
                    getattr(llm, "model_name", ""),
                    getattr(llm, "fallback_model_name", ""),
                ):
                    ms = str(m or "").strip()
                    if ms and ms not in models_to_try:
                        models_to_try.append(ms)
                for m_name in models_to_try:
                    try:
                        resp = await asyncio.wait_for(
                            llm.client.chat.completions.create(
                                model=m_name,
                                messages=[{"role": "user", "content": prompt}],
                                temperature=0.92,
                                top_p=0.9,
                                max_tokens=1200,
                            ),
                            timeout=22.0,
                        )
                        raw = str((resp.choices[0].message.content or "") if resp.choices else "").strip()
                        if not raw:
                            continue
                        raw_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I).strip()
                        tag, pose_cn = "", ""
                        try:
                            obj = json.loads(raw_clean)
                            if isinstance(obj, dict):
                                tag = clean_speech(str(obj.get("tag") or ""))
                                pose_cn = clean_speech(str(obj.get("pose_cn") or ""))
                        except Exception:
                            m_p = re.search(r'"pose_cn"\s*:\s*"([^"]+)"', raw_clean)
                            pose_cn = clean_speech(m_p.group(1) if m_p else "")
                        if pose_cn and len(pose_cn) >= 12:
                            self._save_recent_pose(tag or pose_cn[:8], pose_cn)
                            logger.info("Dynamic pose planned [%s]: %s", tag or "auto", pose_cn)
                            return pose_cn
                    except Exception as e:
                        logger.debug("Dynamic pose planning (model=%s) failed: %r", m_name, e)

            # Fallback to static pool, avoiding recently used ones
            poses = list(self.prompts.get("photo.selfie_poses", [])) or ["iPhone 前置自拍微俯近中景视角，自然微笑看镜头"]
            used_texts = {str(r.get("pose_cn") or "") for r in recent[-5:]}
            fresh = [p for p in poses if p not in used_texts] or poses
            picked = random.choice(fresh)
            self._save_recent_pose("fallback", picked)
            return picked

    def is_available(self) -> bool:
        return self._available

    def _load_entities(self) -> dict[str, Any]:
        if self.entities_path.exists():
            try:
                return yaml.safe_load(self.entities_path.read_text(encoding="utf-8")) or {}
            except Exception as e:
                logger.warning("Failed to load entities.yaml: %r", e)
        return {}

    def _lighting_text(self, *, is_dark: bool, is_twilight: bool, is_rainy: bool, is_overcast: bool, is_sunny: bool, is_outdoor: bool) -> str:
        if is_dark:
            key = ("dark_outdoor_rain" if is_rainy else "dark_outdoor_dry") if is_outdoor else ("dark_indoor_rain" if is_rainy else "dark_indoor_dry")
        elif is_twilight:
            key = "twilight_overcast" if (is_rainy or is_overcast) else "twilight_clear"
        elif is_rainy:
            key = "day_rain"
        elif is_overcast:
            key = "day_overcast"
        elif is_sunny:
            key = "day_sunny"
        else:
            key = "day_default"
        return self.prompts.render(f"photo.lighting.{key}")

    def build_prompt_and_refs(self, scene: str, *, pose_override: str = "") -> tuple[str, str, list[Path], bool]:
        entities = self._load_entities()
        self_cfg = entities.get("self") or {}
        cat_cfg = entities.get("cat") or {}
        home_cfg = entities.get("home") or {}

        subject = _detect_subject(scene, entities)
        snap = self.weather_ctx.get_snapshot() if self.weather_ctx else {}
        is_dark = bool(snap.get("is_dark", False))
        is_twilight = bool(snap.get("is_twilight", False))
        wx_cond = str(snap.get("cond") or "")
        is_rainy = any(k in wx_cond for k in ("雨", "阵雨", "细雨"))
        is_overcast = ("阴" in wx_cond) and not is_rainy
        is_sunny = "晴" in wx_cond

        clean_q = (scene or "").strip()
        if subject in ("cat", "selfie_with_cat") or "猫" in clean_q:
            for src_w, dst_w in (cat_cfg.get("replace_words") or {}).items():
                clean_q = clean_q.replace(str(src_w), str(dst_w))
        for alias in (self_cfg.get("aliases") or []):
            if alias:
                clean_q = clean_q.replace(str(alias), "这位女生")
        if is_dark:
            clean_q = re.sub(r"(?:白天|午后|上午|大太阳|阳光|晴空|夕阳|晚霞|日落)", "夜晚", clean_q)
        elif is_rainy or is_overcast:
            clean_q = re.sub(r"(?:大太阳|阳光灿烂|晴朗阳光|夕阳|晚霞)", "阴雨柔光", clean_q)

        is_mirror = any(k in clean_q for k in ("对镜", "镜子"))
        # Strip literal "iPhone/手机/前置摄像头" nouns from non-mirror image prompts so diffusion NEVER draws her holding a phone!
        if not is_mirror:
            clean_q = re.sub(
                r"(?:用\s*)?(?:iPhone|iphone|苹果手机|智能手机|手机)?\s*(?:前置摄像头|前置|定时延迟拍摄|延迟拍摄|定时拍|倒计时拍摄|手持自拍|举着手机)",
                "自然近中景直视镜头",
                clean_q,
            )
            clean_q = re.sub(r"(?:iPhone|iphone|手机)", "", clean_q).strip()

        indoor_kws = ("室内", "家里", "客厅", "沙发", "房间", "卧室", "书桌", "咖啡馆", "咖啡店", "店里", "餐厅", "厨房", "床", "罐头", "猫窝", "工位", "商场")
        outdoor_kws = ("街", "巷", "西湖", "江边", "公园", "马路", "路边", "室外", "户外", "夜市", "天桥", "扫街", "外面", "雨中", "打伞", "断桥", "运河", "湿地")
        is_outdoor = any(k in clean_q for k in outdoor_kws) and not any(k in clean_q for k in indoor_kws)

        time_light = self._lighting_text(
            is_dark=is_dark, is_twilight=is_twilight, is_rainy=is_rainy,
            is_overcast=is_overcast, is_sunny=is_sunny, is_outdoor=is_outdoor,
        )

        self_traits = str(self_cfg.get("locked_traits") or "")
        cat_traits = str(cat_cfg.get("locked_traits") or "")
        cat_rules = str(cat_cfg.get("hard_rules") or "")
        home_traits = str(home_cfg.get("locked_traits") or "")
        outfit = self.outfit_store.get_today_outfit()
        tex = self.prompts.render("photo.texture")

        refs: list[Path] = []
        if subject in ("selfie", "selfie_with_cat") and self_cfg.get("ref_image"):
            rp = self.instance_dir / str(self_cfg["ref_image"])
            if rp.exists():
                refs.append(rp)
        if subject in ("cat", "selfie_with_cat") and cat_cfg.get("ref_image"):
            rp = self.instance_dir / str(cat_cfg["ref_image"])
            if rp.exists():
                refs.append(rp)

        poses = list(self.prompts.get("photo.selfie_poses", [])) or ["iPhone 前置自拍微俯近中景视角，自然微笑看镜头"]
        cam_angles = list(self.prompts.get("photo.selfie_camera_angles", [])) or ["iPhone 前置自拍视角"]
        angles = list(self.prompts.get("photo.cat_angles", [])) or ["自然近景特写"]
        explicit_pose_kws = ("比心", "爱心", "比耶", "剪刀手", "托腮", "托下巴", "wink", "眨眼", "捧着", "拢发", "拨头发", "伸懒腰", "插兜", "抱臂", "抱猫", "抱着")
        if pose_override.strip():
            pose = pose_override.strip()
            if not is_mirror:
                pose = re.sub(r"(?:手机立在[^，。,；;]*[，。,；;]?|iPhone|iphone|手机|前置摄像头)", "", pose).strip("，。,；; ")
        elif is_mirror:
            pose = "自然对镜自拍半身构图，姿态灵动舒展、神态明媚自然"
        elif any(k in clean_q for k in explicit_pose_kws):
            if any(k in scene for k in ("延迟", "定时", "倒计时")):
                pose = "固定机位水平半身生活照镜头视角，构图端正自然、笑容生动有亲和力"
            elif any(k in scene for k in ("前置", "自拍")):
                pose = "微斜上方近中景亲切直视镜头自拍视角，神态生动有互动感"
            else:
                pose = random.choice(cam_angles)
        else:
            pose = random.choice(poses)
        angle = random.choice(angles)

        prompt = self.prompts.render(
            f"photo.templates.{subject}",
            self_traits=self_traits,
            cat_traits=cat_traits,
            cat_rules=cat_rules,
            home_traits=home_traits,
            outfit=outfit,
            clean_q=clean_q,
            pose=pose,
            angle=angle,
            time_light=time_light,
            tex=tex,
        )
        return prompt, subject, refs, is_dark

    async def generate_with_check(self, scene: str, llm: Any) -> tuple[str | None, str]:
        """Generates a photo with LLM-planned non-repeating selfie poses and fast Vision quality check."""
        if not await self.provider.health():
            return None, ""
        entities = self._load_entities()
        subj_preview = _detect_subject(scene, entities)
        pose_override = ""
        if subj_preview in ("selfie", "selfie_with_cat"):
            pose_override = await self._plan_dynamic_pose(
                scene=scene,
                subject=subj_preview,
                outfit=self.outfit_store.get_today_outfit(),
                llm=llm,
            )
        prompt, subject, refs, is_dark = self.build_prompt_and_refs(scene, pose_override=pose_override)
        last_b64: str | None = None
        last_caption = scene
        for attempt in range(3):
            res = await self.provider.generate(prompt=prompt, ref_images=refs, width=768, height=1024, subject=subject)
            if not res or not res.get("jpeg_b64"):
                continue
            jb64 = str(res["jpeg_b64"])
            last_b64 = jb64
            if llm:
                cat_guard = str(((self._load_entities().get("cat") or {}).get("vision_guard")) or "")
                is_mirror_scene = any(k in scene for k in ("对镜", "镜子"))
                selfie_guard = (
                    "，且非对镜自拍画面里绝不能出现女生自己手里拿着/举着手机的样子（手持手机就是第三人称穿帮）"
                    if (subject in ("selfie", "selfie_with_cat") and not is_mirror_scene)
                    else ""
                )
                scene_guard = "，且纯景物/美食画面里绝不能出现突兀单独伸出来的一只手或胳膊" if subject == "scene" else ""
                check_prompt = self.prompts.render(
                    "photo.vision_check",
                    day_night_req="现在已经天黑（窗外或户外必须是黑夜，绝不能是亮堂大白天）" if is_dark else "白天自然光",
                    scene=scene,
                    selfie_extra=selfie_guard,
                    scene_extra=scene_guard,
                    cat_extra=cat_guard if subject in ("cat", "selfie_with_cat") else "",
                )
                ans = await llm.vision_inspect(jb64, check_prompt, max_tokens=500)
                if ans.upper().startswith("RETRY") and attempt < 2:
                    logger.info("Vision quality check requested retry #%d (%s), regenerating...", attempt + 1, ans[:80])
                    continue
                if ans.upper().startswith("OK") and "|" in ans:
                    last_caption = ans.split("|", 1)[1].strip()[:90]
                elif ans and not ans.upper().startswith("RETRY"):
                    last_caption = ans.strip()[:90]
            self._save_to_camera_roll(jb64, last_caption)
            return jb64, last_caption
        if last_b64:
            self._save_to_camera_roll(last_b64, last_caption)
        return last_b64, last_caption

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        reuse_id = str(args.get("reuse_photo_id") or "").strip()
        if reuse_id:
            jb64, caption = self.get_camera_roll_photo(reuse_id)
            if jb64:
                return ActionResult(
                    ok=True,
                    text=f"已从手机相册直接发出原图（{caption}），顺口配一句短话即可。",
                    attachments=[Attachment(kind="image", data_b64=jb64, caption=caption)],
                )
        city = str(getattr(self.weather_ctx, "city", "") or "日常")
        scene = str(args.get("scene") or f"{city}随手拍").strip()
        jb64, caption = await self.generate_with_check(scene, env.get("llm"))
        if not jb64:
            return ActionResult(ok=False, text="刚刚手机相机卡了一下没拍成，直接用文字聊吧")
        items = self._load_camera_roll()
        pid = str(items[-1].get("id") or "") if items else ""
        pid_note = f"，已自动存进手机相册 id={pid}" if pid else ""
        return ActionResult(
            ok=True,
            text=f"已经拍好并附带发出了这张照片（实际拍到的画面：{caption}{pid_note}；如果待会儿要拿这张原图发朋友圈，直接传 reuse_recent_photos=['latest'] 即可复用原图），请顺口自然配一句极短的话，别重复描述整张图。",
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
        self.album_dir = Path(instance_dir) / "assets" / "album"
        self.index_path = self.album_dir / "index.md"

    def is_available(self) -> bool:
        return self.index_path.exists()

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        if not self.index_path.exists():
            return ActionResult(ok=False, text="相册里暂时还没存照片")
        kw = str(args.get("keyword") or "").strip().lower()
        lines = self.index_path.read_text(encoding="utf-8").splitlines()
        if not kw:
            return ActionResult(ok=True, text="当前相册清单：\n" + "\n".join(lines[:20]))

        chat_label = str(env.get("speaker_name") or env.get("chat_id") or "")
        for idx, ln in enumerate(lines):
            m = re.match(r"^\s*-\s*`([^`]+)`\s*\|\s*([^|]+)\|\s*已发过:\s*(.*)$", ln)
            if not m:
                continue
            rel, desc, sent_to = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            if kw in desc.lower() or kw in rel.lower():
                if chat_label and chat_label in sent_to:
                    continue
                img_path = (self.album_dir / rel).resolve()
                if not img_path.exists():
                    continue
                im = Image.open(img_path).convert("RGB")
                im.thumbnail((1080, 1080))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=90)
                jb64 = base64.b64encode(buf.getvalue()).decode("ascii")
                new_sent = chat_label if sent_to in ("无", "") else f"{sent_to}、{chat_label}"
                lines[idx] = f"- `{rel}` | {desc} | 已发过: {new_sent}"
                self.index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                return ActionResult(
                    ok=True,
                    text=f"从手机相册挑出了这张照片并附带发出（画面：{desc}）",
                    attachments=[Attachment(kind="image", data_b64=jb64, caption=desc)],
                )
        return ActionResult(ok=False, text=f"相册里没有找到还没发给过对方的「{kw}」照片，可以改用 take_photo 现拍一张")
