"""WeChatAgent Instance Entrypoint — wires external plugins into the generic human-agent core."""
from __future__ import annotations

import argparse
import asyncio
import logging
import secrets
import sys
from pathlib import Path

import yaml

INSTANCE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = INSTANCE_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(INSTANCE_DIR) not in sys.path:
    sys.path.insert(0, str(INSTANCE_DIR))

from core.dashboard import MindDashboardServer
from core.engine import HumanAgentEngine
from core.llm_factory import LLMRuntime
from core.memory import MemorySystem
from core.prompts import CORE_PROMPTS_PATH, PromptStore
from core.scheduler import LifeScheduler

from actions.moments import BrowseMomentsAction, InteractMomentAction, PostMomentAction
from actions.perception import PerceptionSkillAction
from actions.photo import DailyOutfitContext, DailyOutfitStore, PickAlbumPhotoAction, TakePhotoAction
from actions.social import AddFriendAction, ReachOutAction, SendMemeAction
from actions.voice import SendVoiceAction
from actions.web_search import WebSearchAction
from channels.cli import CLIChannel
from channels.wechat_v4 import WeChatV4Channel
from contexts.clock_cn import ClockCnContext
from contexts.daily_meals import DailyMealContext, DailyMealStore
from contexts.moments_ctx import MomentNotificationWatcher, WeChatMomentsContext
from contexts.real_world_signals import RealWorldSignalsContext
from contexts.wallet import WalletAction, WalletContext, WalletStore
from contexts.weather_hz import HangzhouWeatherContext
from contexts.world_events import WorldEventsContext
from providers import LocalHttpVoiceProvider, ZImageTurboProvider

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("wechat_agent.run")


def build_runtime(
    cfg_path: Path, *, cli_mode: bool = False
) -> tuple[HumanAgentEngine, LifeScheduler, HangzhouWeatherContext, MomentNotificationWatcher | None, DailyOutfitStore, ClockCnContext]:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    prompts_path = INSTANCE_DIR / str(cfg.get("prompts_file") or "prompts.yaml")
    prompts = PromptStore(CORE_PROMPTS_PATH, prompts_path)

    mem = MemorySystem(INSTANCE_DIR / "data" / "mem")
    mem.ensure_initialized(
        initial_self_md=prompts.render("init.self_md"),
        initial_global_md=prompts.render("init.global_md"),
    )

    llm = LLMRuntime(cfg.get("llm") or {}, base_dir=INSTANCE_DIR)
    agents_file = str(cfg.get("agents_file") or "AGENTS.md").strip()
    agents_path = INSTANCE_DIR / agents_file
    if not agents_path.exists() and (INSTANCE_DIR / "background.md").exists():
        agents_path = INSTANCE_DIR / "background.md"
    system_file = str(cfg.get("system_file") or "").strip()
    system_path = (INSTANCE_DIR / system_file) if system_file else None

    engine = HumanAgentEngine(
        agents_path=agents_path,
        system_path=system_path,
        prompts_path=prompts_path,
        memory=mem,
        llm=llm,
        self_display_name=str(cfg.get("self_name") or "晓晓"),
        bot_aliases=list(cfg.get("aliases") or ["晓晓", "鹓"]),
        speech_check=bool(cfg.get("speech_check", True)),
    )

    # 1. Channel
    ch_cfg = cfg.get("channel") or {}
    self_name = str(cfg.get("self_name") or "我")
    if cli_mode:
        channel = CLIChannel(self_display_name=self_name)
    else:
        channel = WeChatV4Channel(
            gateway_url=str(ch_cfg.get("gateway_url") or "http://127.0.0.1:18080"),
            ws_url=str(ch_cfg.get("ws_url") or "ws://127.0.0.1:18080/ws"),
            group_watch_interval_sec=int(ch_cfg.get("group_watch_interval_sec") or 12),
        )
    engine.register_channel(channel)

    # 2. Media Providers
    prov_cfg = cfg.get("providers") or {}
    voice_provider = LocalHttpVoiceProvider(str((prov_cfg.get("voice") or {}).get("url") or "http://127.0.0.1:18081"))
    image_provider = ZImageTurboProvider(str((prov_cfg.get("image") or {}).get("url") or "http://127.0.0.1:18082"))
    engine.set_voice_provider(voice_provider)

    # 3. Always-on Contexts
    enabled_ctx = set(cfg.get("contexts") or [])
    loc_cfg = cfg.get("location") or {}
    clock_ctx = ClockCnContext(prompts=prompts)
    weather_ctx = HangzhouWeatherContext(
        city=str(loc_cfg.get("city") or "杭州"),
        lat=float(loc_cfg.get("lat") or 30.2741),
        lon=float(loc_cfg.get("lon") or 120.1551),
        timezone=str(loc_cfg.get("timezone") or "Asia/Shanghai"),
    )
    moments_ctx: WeChatMomentsContext | None = None
    signals_ctx: RealWorldSignalsContext | None = None
    if "clock_cn" in enabled_ctx:
        engine.register_context(clock_ctx)
    if "weather_hangzhou" in enabled_ctx:
        engine.register_context(weather_ctx)
    if "wechat_moments" in enabled_ctx and not cli_mode:
        moments_ctx = WeChatMomentsContext(channel)
        engine.register_context(moments_ctx)
    if "real_world_signals" in enabled_ctx:
        signals_ctx = RealWorldSignalsContext(prompts=prompts)
        engine.register_context(signals_ctx)
    wallet_store = WalletStore(INSTANCE_DIR / "data" / "wallet.json", prompts=prompts)
    engine.register_context(WalletContext(wallet_store))

    world_events_ctx = None
    if "world_events" in enabled_ctx:
        world_events_ctx = WorldEventsContext(
            store_dir=INSTANCE_DIR / "data" / "world_events",
            legacy_store_path=INSTANCE_DIR / "data" / "world_events.json",
            prompts=prompts,
            clock_ctx=clock_ctx,
            weather_ctx=weather_ctx,
            signals_ctx=signals_ctx,
            wallet_store=wallet_store,
        )
        engine.register_context(world_events_ctx)

    # 4. External Pluggable Actions + Dynamic Weather-Aware Daily Outfit & Daily Meals Context
    enabled_act = set(cfg.get("actions") or [])
    outfit_store = DailyOutfitStore(INSTANCE_DIR / "data" / "today_outfit.json", prompts=prompts)
    outfit_ctx = DailyOutfitContext(outfit_store, weather_ctx=weather_ctx, clock_ctx=clock_ctx)
    engine.register_context(outfit_ctx)
    meal_store = DailyMealStore(INSTANCE_DIR / "data" / "today_meals.json", prompts=prompts)
    meal_ctx = DailyMealContext(meal_store, weather_ctx=weather_ctx, clock_ctx=clock_ctx)
    engine.register_context(meal_ctx)

    photo_action = TakePhotoAction(
        provider=image_provider,
        instance_dir=INSTANCE_DIR,
        weather_ctx=weather_ctx,
        outfit_store=outfit_store,
        prompts=prompts,
    )
    meme_action = SendMemeAction()
    action_pool = {
        "take_photo": photo_action,
        "pick_album_photo": PickAlbumPhotoAction(INSTANCE_DIR),
        "send_voice": SendVoiceAction(voice_provider),
        "browse_moments": BrowseMomentsAction(),
        "post_moment": PostMomentAction(photo_action=photo_action),
        "interact_moment": InteractMomentAction(moments_ctx=moments_ctx),
        "reach_out": ReachOutAction(photo_action=photo_action, meme_action=meme_action),
        "add_friend": AddFriendAction(),
        "send_meme": meme_action,
        "web_search": WebSearchAction(),
        "check_wallet": WalletAction(wallet_store),
        "check_life_info": PerceptionSkillAction(
            outfit_ctx=outfit_ctx,
            meal_ctx=meal_ctx,
            signals_ctx=signals_ctx,
            world_events_ctx=world_events_ctx,
        ),
    }
    for name, act in action_pool.items():
        if name in enabled_act:
            engine.register_action(act)

    # 5. External MCP Servers (declarative from config.yaml)
    for mcp_cfg in (cfg.get("mcp_servers") or []):
        if isinstance(mcp_cfg, dict):
            engine.register_mcp(mcp_cfg)

    scheduler = LifeScheduler(engine)
    moment_watcher = (
        MomentNotificationWatcher(
            engine=engine,
            channel=channel,
            moments_ctx=moments_ctx,
            state_path=INSTANCE_DIR / "data" / "seen_moment_events.json",
            poll_interval_sec=75.0,
        )
        if not cli_mode
        else None
    )
    dash_host = str(cfg.get("dashboard_host") or "127.0.0.1").strip()
    dash_port = int(cfg.get("dashboard_port") or 0)
    return engine, scheduler, weather_ctx, moment_watcher, outfit_store, meal_store, wallet_store, clock_ctx, dash_host, dash_port


def _load_or_create_dashboard_token(path: Path) -> str:
    if path.exists():
        tok = path.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    tok = secrets.token_urlsafe(9)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tok + "\n", encoding="utf-8")
    return tok


async def amain(args: argparse.Namespace) -> None:
    engine, scheduler, weather_ctx, moment_watcher, outfit_store, meal_store, wallet_store, clock_ctx, dash_host, dash_port = build_runtime(
        INSTANCE_DIR / "config.yaml", cli_mode=args.cli
    )

    # Warm up live Hangzhou weather + dynamic weather-aware daily outfit, meal plan & recurring wallet items
    await wallet_store.check_monthly_recurring()
    logger.info("Wallet status: %s", wallet_store.format_brief())
    await weather_ctx.refresh()
    wx_line = await weather_ctx.get_text({})
    logger.info("Startup weather: %s", wx_line)
    outfit_line = await outfit_store.ensure_today_outfit(
        llm=engine.llm,
        weather_ctx=weather_ctx,
        clock_ctx=clock_ctx,
        persona_text=engine.read_background(),
    )
    logger.info("Today's outfit: %s", outfit_line)
    meals_line = await meal_store.ensure_today_meals(
        llm=engine.llm,
        weather_ctx=weather_ctx,
        clock_ctx=clock_ctx,
        persona_text=engine.read_background(),
    )
    logger.info("Today's meals: %s", meals_line)

    await engine.start_mcp_servers()
    if not args.compile_now and not args.idle_once:
        asyncio.create_task(engine.bootstrap_now_if_blank())

    try:
        if args.compile_now:
            await engine.compiler.daily_compile()
            return
        if args.idle_once:
            out = await engine.run_idle_wake()
            print("IDLE RESULT:", out)
            return

        if args.cli:
            assert engine.channel is not None
            await engine.channel.start(engine.on_inbound_event)
        else:
            assert engine.channel is not None
            dash_token = _load_or_create_dashboard_token(INSTANCE_DIR / "data" / "dashboard_token.txt")
            dashboard = (
                MindDashboardServer(
                    memory=engine.mem,
                    self_name=engine.self_display_name,
                    host=dash_host,
                    port=dash_port,
                    world_events_dir=INSTANCE_DIR / "data" / "world_events",
                    outfit_getter=outfit_store.get_today_outfit,
                    meals_getter=meal_store.get_today_meals_summary,
                    wallet_getter=wallet_store.get_snapshot,
                    access_token=dash_token,
                )
                if dash_port > 0
                else None
            )
            if dashboard:
                dashboard.start()
            sched_task = asyncio.create_task(scheduler.run_forever())
            watcher_task = asyncio.create_task(moment_watcher.run_forever()) if moment_watcher else None
            try:
                await engine.channel.start(engine.on_inbound_event)
            finally:
                if dashboard:
                    dashboard.stop()
                scheduler.stop()
                sched_task.cancel()
                if moment_watcher:
                    moment_watcher.stop()
                if watcher_task:
                    watcher_task.cancel()
    finally:
        await engine.stop_mcp_servers()


def main() -> None:
    parser = argparse.ArgumentParser(description="WeChatAgent Instance Runner")
    parser.add_argument("--cli", action="store_true", help="Run in local interactive CLI test mode")
    parser.add_argument("--idle-once", action="store_true", help="Trigger one self-driven idle wake cycle and exit")
    parser.add_argument("--compile-now", action="store_true", help="Run today's Wiki & Timeline compilation and exit")
    args = parser.parse_args()
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
