# Human-Agent

一个**像真实人类一样活在社交软件里的自主 AI Agent 微内核框架**，内置完整可运行的 **`WeChatAgent`（崔晓晓）** 参考实例。

基于 [`openai-agents`](https://github.com/openai/openai-agents-python) SDK 构建：内核对人设、聊天平台、语音和生图完全解耦；所有通道（WeChat / CLI）、现实感知（时钟/节令/实时天气/双轨随机世界事件/动态每日穿搭/朋友圈）、动作插件（拍照/语音/朋友圈/主动找人/联网搜索）和外部 MCP 服务均可即插即用。

---

## 核心特性

- **微内核 + 全外挂插件架构**：`core/` 不含任何具体人设、城市或 IM 硬编码，通过 `ChannelProtocol` / `ContextProtocol` / `ActionProtocol` / `VoiceProviderProtocol` / `ImageProviderProtocol` 灵活扩展，同时原生支持标准 **MCP Server**（`stdio` / `streamable-http`）。
- **透明白盒 Markdown 记忆系统（无黑盒向量库）**：
  - `raw/YYYY/MM/DD.jsonl` + **零依赖中文 BM25 全库检索引擎（`core/bm25.py`）**：不可变原始聊天与事件底稿，内置 Okapi BM25 混合中英文分词索引（< 5ms 延迟），支持**每轮来信自动预检索历史相关原话**防失忆，以及角色发问前主动调用 `recall_memory` 相关性排序反查；
  - `chats/<chat_id>.jsonl`：按会话只增不覆写的**客观聊天摘要层**（每段新对话自动提炼第三人称纯客观事实并直接注入该会话上下文，彻底防止高频长聊滚动失忆）；
  - `today_summary.md` + `recent_media.json`：由客观摘要零成本派生的当日总览与最近 20 条收发图片队列；
  - `timeline/YYYY/MM/DD.md` + 逐级 `INDEX.md`：每晚自动将全天压缩摘要归档为三层日期时间线（支持多模型自动降级重试与失败退避）；
  - `diary/YYYY/MM/DD.md`：每晚睡前通读全天完整 JSON 原始记录（聊天/生活/世界事件/内心独白）后，以第一人称写下私密日记，并在本地看板中支持按日期切换翻阅；
  - `wiki/people/<人名>.md`：**主观四层印象卡**（`此刻温度` + `心里好奇想了解 TA 的事` + `关系脉络` + `我对 TA 的主观评价与底色`），严格基于该会话的**全部客观聊天摘要**全局重评，彻底告别“单次拌嘴毒化人物卡”的恶性循环。
- **自主生物钟与动态生活节拍**：`LifeScheduler` 根据 `now.md` 里的自主唤醒时间运行，睡眠时段零 Token 消耗；日常可自主推进作息、发朋友圈（支持 1~3 图）、刷朋友圈与主动私聊熟人。
- **结构化场景感知 + 多日连续剧世界导演（`WorldEventsContext`）**：
  - **结构化 `in_scene` 门控**：由 `update_now(in_scene=True/False, scene_name=...)` 显式维护当前是否身处外出/活动现场（入睡或 3 小时自动过期），彻底避免“嘴上聊到下周末火锅/昨晚脱口秀”就误触发 `scene` 轨；
  - **轻量多日连续剧（Story Arcs）**：在 `world_events.json` 中维护最多 2 条并行 `active_arcs`，每次 roll 以概率自然推进旧支线（如买猫爬架 → 少寄螺丝找客服 → 补发拼完 → 猫只钻纸箱），跨 2~4 天自然完结；
  - **轻量现实世界信号共振（`RealWorldSignalsContext`）**：0 Token 成本每 3 小时拉取 4~5 条经关键词过滤的科技/影视/生活轻松热议，注入导演与对话上下文，让虚构日常与真实世界同频共振。
- **实时天气驱动每日穿搭（`DailyOutfitStore`）**：跨天自动根据所在城市实时温度、体感与降水，由 LLM 动态生成当天穿搭并锁定全天（聊天与拍照单一真源，7 天防撞衫）。
- **热重载 YAML Prompt 体系**：所有内核与实例 Prompt 模板全部抽离到 `core/prompts.yaml` 与 `instances/WeChatAgent/prompts.yaml`，保存即生效，无需改 Python 代码。
- **实时内心独白 + 本地透明看板（`core/dashboard.py`）**：每轮私聊结束后零延迟异步记录第一人称内心 OS、实时情绪与好感温度（`inner_thoughts.jsonl`），内置零依赖本地只读看板（默认 `http://127.0.0.1:18088`），浏览器打开即可实时查看她的内心想法、四层人物卡、此刻状态、今日世界时间轴与穿搭。
- **全拟人聊天细节**：多条连发智能防抖、新消息打断重思考、自然分气泡（1~3 条）、可选延时「回马枪」补句、群聊静默判定（`[SILENT]`）、生熟分明的真实边界感。

---

## 目录结构

```text
human-agent/
├── core/                           # 通用微内核（零人设 / 零 IM 硬编码）
│   ├── engine.py                   # 对话引擎、并发防抖、工具装配、自主唤醒
│   ├── memory.py                   # 白盒 Markdown 记忆库 + 全文 recall_memory
│   ├── compiler.py                 # 后台 WikiDelta / 夜间 DailyCompile / WikiLint
│   ├── scheduler.py                # 自主生物钟调度器（零无效轮询）
│   ├── llm_factory.py              # OpenAI 兼容模型工厂（支持多模型分工与降级）
│   ├── prompts.py                  # 热重载 YAML PromptStore
│   ├── prompts.yaml                # 内核级 Prompt 模板
│   ├── sanitizer.py                # 输出清洗与气泡拆分
│   └── protocols.py                # Channel / Context / Action / Provider 协议定义
│
├── instances/
│   └── WeChatAgent/                # 参考实例：26 岁杭州前端女生「崔晓晓」
│       ├── run.py                  # 实例装配与启动入口
│       ├── AGENTS.md               # 极简人设卡片（可直接替换为你自己的角色）
│       ├── config.yaml             # 模型、城市经纬度、插件开关与 MCP 配置
│       ├── prompts.yaml            # 实例级 Prompt 与节令/拍照模板（支持覆盖内核）
│       ├── channels/               # wechat_v4.py (微信网关) / cli.py (离线试聊)
│       ├── contexts/               # 时钟节令 / 实时天气 / 现实信号 / 朋友圈监听 / 世界导演(含Story Arcs)
│       ├── actions/                # 拍照+AI穿搭 / 朋友圈发赞评 / 主动找人 / 语音 / 搜索
│       ├── providers/              # 本地语音 (ASR/TTS) 与本地生图 HTTP Provider
│       ├── assets/refs/            # entities.yaml 视觉设定与示例参考图
│       └── data/                   # 运行时数据目录（已被 .gitignore 保护，不入库）
│           └── llm_secrets.example.json
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 快速开始

### 1. 安装依赖（推荐 Python 3.11+）

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 配置模型与 API Key

复制密钥模板并填入你的 OpenAI 兼容接口 Key：

```bash
cp instances/WeChatAgent/data/llm_secrets.example.json instances/WeChatAgent/data/llm_secrets.json
```

编辑 `instances/WeChatAgent/data/llm_secrets.json`：

```json
{
  "api_key": "sk-your-api-key"
}
```

按需调整 `instances/WeChatAgent/config.yaml` 中的 `base_url`、`model`、`vision_model`、`compiler_model` 以及 `location`（城市名与经纬度）。

### 3. 本地命令行试聊（零外部服务依赖，1 分钟跑通）

无需微信、语音或生图服务，直接体验完整记忆、动态天气、穿搭与人格：

```bash
python instances/WeChatAgent/run.py --cli
```

其他实用命令：

```bash
# 手动触发一次自主闲置唤醒（更新 now.md / 世界事件 / 决定是否发朋友圈或找人）
python instances/WeChatAgent/run.py --idle-once

# 手动运行当日记忆归档与三层时间线编译
python instances/WeChatAgent/run.py --compile-now
```

### 4. 完整微信模式（可选接入本地网关 / 语音 / 生图）

完整模式通过标准 HTTP / WebSocket 协议与外部服务解耦（端口可在 `config.yaml` 修改）。**三项服务均完全可选**——未启动语音或生图时，Agent 仍可正常以纯文字 + 完整记忆运行。

| 服务 | 默认地址 | 适配版本 / 推荐实现 | 核心接口 |
| --- | --- | --- | --- |
| **WeChat V4 网关** | `http://127.0.0.1:18080`<br>`ws://127.0.0.1:18080/ws` | **PC 微信 V4（实测 `4.2.0.12` / `4.1.15.56`）**<br>可替换为任意实现 `ChannelProtocol` 的通道（QQ / Telegram / 飞书等） | `/ws` 实时消息推送、`/api/status`、`/api/send`、`/api/send_image`、`/api/send_voice`、`/api/contacts`、`/api/chatroom_members`、`/api/add_friend`、`/api/moments`、`/api/send_moment`、`/api/interact_moment` |
| **本地语音服务** | `http://127.0.0.1:18081` | 推荐 `SenseVoiceSmall`（ASR）+ `ChatTTS`（TTS） | `GET /health`、`POST /asr`、`POST /tts` |
| **本地生图服务** | `http://127.0.0.1:18082` | 推荐 `Z-Image-Turbo`（`stable-diffusion.cpp` / 8GB 显存可跑，闲时 0 显存）或云端图生图 API | `GET /health`、`POST /generate` |

> **WeChat 4.2.0.12 实测能力说明**
> - **已完整支持**：私聊/群聊文本、收发图片、收发语音条、引用与链接卡片解析、新成员入群欢迎、群聊加好友与自动通过好友申请、实时读朋友圈（含点赞与评论区）、发朋友圈（支持 1~3 图，底层最高 9 图）。
> - **朋友圈直接赞评**：依赖网关对具体微信版本的原生互动适配（如 `4.1.15.56`）；若在 `4.2.0.12` 等未开放原生回评的版本上监听到熟人新评论，会自动优雅降级为私聊自然回应，不会报错卡死。

服务就绪后直接运行：

```bash
python instances/WeChatAgent/run.py
```

Windows 用户也可直接使用 `instances/WeChatAgent/start.ps1` / `stop.ps1` 一键启停（加 `-Cli` 进入离线试聊模式）。

---

## 定制你自己的角色 / 实例

1. **换人设**：修改 `instances/WeChatAgent/AGENTS.md`（建议保持在 10 行以内，清晰自然效果最好）；
2. **换城市与作息**：修改 `config.yaml` 的 `location`（`city`、`lat`、`lon`、`timezone`）和 `self_name` / `aliases`；
3. **调对话与记忆风格**：直接编辑 `core/prompts.yaml` 或 `instances/WeChatAgent/prompts.yaml`（支持热重载，无需重启即可生效）；
4. **挂载 MCP 工具**：在 `config.yaml` 的 `mcp_servers:` 下添加任意标准 `stdio` 或 `http` MCP Server 即可自动注入给 Agent 调用。

---

## 隐私与安全说明

- `.gitignore` 已默认屏蔽 `instances/*/data/*`（仅保留 `llm_secrets.example.json`），确保你的 **API Key、私人聊天记录（`raw/`）、好友 wxid、个人 Wiki 日记与运行时状态绝不会误传到仓库**；
- 内核默认调用 `set_tracing_disabled(True)`，不会将本地私聊上报至云端 Tracing。

## License

MIT
