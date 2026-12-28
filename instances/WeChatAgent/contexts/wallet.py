"""Pluggable Personal Wallet System (Context + Action + World-Event Auto-Settlement).

Gives the agent a real, persistent financial state (`data/wallet.json`) with:
- Separate accounts (daily e-wallet balance, personal bank savings, optional earmarked reserve)
- Append-only itemized ledger (recent 100 transactions)
- Live context injection (`WalletContext`) so she always knows her real balance & today's spend
- Callable tool (`WalletAction` -> `check_wallet`) so she can inspect full bills or log a payment anytime
- Automatic world-event settlement (`settle_world_event`) so buying coffee, groceries, subway rides, etc.
  in world events automatically deducts from or credits her real wallet.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

from core.memory import now_dt, today_str
from core.prompts import PromptStore
from core.protocols import ActionResult

logger = logging.getLogger("wechat_agent.context.wallet")

# Fast pre-filter: only invoke LLM settlement check when an event (or reaction) mentions spending/dining/commute/income cues
_FINANCE_CUES_RE = re.compile(
    r"(买|付|花|刷卡|扫码|结账|转账|转入|到账|发工资|报销|红包|退款|充值|交房租|房租|"
    r"外卖|拿铁|咖啡|奶茶|果茶|热饮|姜枣茶|挂面|菜店|超市|便利店|早点|包子|生煎|豆花|打车|滴滴|地铁|出站|进站|公交|单车|高铁|车票|通勤|到公司|下班|离开公司|"
    r"猫粮|罐头|猫砂|体检|烤红薯|栗子|面馆|饭馆|小馆|馆子|餐馆|盖浇饭|烧鸭饭|炒饭|拉面|米粉|饺子|馄饨|火锅|烧烤|盒饭|便当|上桌|堂食|午饭|早饭|早餐|午餐|"
    r"点单|拼单|下单|满减|聚餐|门票|电影票|药店|理发|快递费|话费|水电|水果|零食|面包|蛋糕|元|块|￥|¥)"
)

_DEFAULT_WALLET: dict[str, Any] = {
    "accounts": {
        "wechat_balance": {"label": "微信零钱", "balance": 1800.00},
        "bank_personal": {"label": "储蓄卡(自存)", "balance": 38000.00},
        "bank_reserve": {"label": "储蓄卡(专项暂存)", "balance": 0.00},
    },
    "recurring": {
        "salary_day": 15,
        "salary_gross": 15000.00,
        "salary_net": 11850.00,
        "rent_day": 20,
        "rent_amount": 2500.00,
    },
    "settled_monthly": [],
    "ledger": [],
}


class WalletStore:
    """Thread- and async-safe persistent wallet with itemized ledger and LLM world-event settlement."""

    def __init__(self, path: Path, *, prompts: PromptStore | None = None) -> None:
        self.path = Path(path)
        self.prompts = prompts
        self._lock = asyncio.Lock()
        self._ensure_initialized()

    def _ensure_initialized(self) -> None:
        if not self.path.exists():
            self._save(json.loads(json.dumps(_DEFAULT_WALLET, ensure_ascii=False)))

    def _load(self) -> dict[str, Any]:
        self._ensure_initialized()
        try:
            obj = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and isinstance(obj.get("accounts"), dict):
                return obj
        except Exception as e:
            logger.warning("Failed to load wallet.json: %r", e)
        return json.loads(json.dumps(_DEFAULT_WALLET, ensure_ascii=False))

    def _save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def _today_spend_and_income(self, data: dict[str, Any], ds: str | None = None) -> tuple[float, float]:
        td = ds or today_str()
        spent = 0.0
        earned = 0.0
        for row in data.get("ledger") or []:
            if str(row.get("date") or "") == td:
                d = float(row.get("delta") or 0.0)
                if d < 0:
                    spent += -d
                elif d > 0:
                    earned += d
        return round(spent, 2), round(earned, 2)

    def get_snapshot(self) -> dict[str, Any]:
        """Structured snapshot for MindDashboard and tools."""
        data = self._load()
        accs = data.get("accounts") or {}
        wc = float((accs.get("wechat_balance") or {}).get("balance") or 0.0)
        bp = float((accs.get("bank_personal") or {}).get("balance") or 0.0)
        br = float((accs.get("bank_reserve") or {}).get("balance") or 0.0)
        spent, earned = self._today_spend_and_income(data)
        return {
            "wechat_balance": round(wc, 2),
            "bank_personal": round(bp, 2),
            "bank_reserve": round(br, 2),
            "personal_total": round(wc + bp, 2),
            "card_8421_total": round(bp + br, 2),
            "today_spent": spent,
            "today_income": earned,
            "ledger": list(data.get("ledger") or [])[-12:],
        }

    def format_brief(self) -> str:
        snap = self.get_snapshot()
        data = self._load()
        accs = data.get("accounts") or {}
        wc_lbl = str((accs.get("wechat_balance") or {}).get("label") or "微信零钱")
        bp_lbl = str((accs.get("bank_personal") or {}).get("label") or "储蓄卡自存")
        br_lbl = str((accs.get("bank_reserve") or {}).get("label") or "专项暂存")
        parts = [
            f"{wc_lbl} ¥{snap['wechat_balance']:,.2f}",
            f"{bp_lbl} ¥{snap['bank_personal']:,.2f}",
        ]
        if snap["bank_reserve"] > 0:
            parts.append(f"{br_lbl} ¥{snap['bank_reserve']:,.2f}（卡总余额 ¥{snap['card_8421_total']:,.2f}）")
        tail = f"今日已花 ¥{snap['today_spent']:,.2f}"
        if snap["today_income"] > 0:
            tail += f"、入账 ¥{snap['today_income']:,.2f}"
        return f"我的钱包（收入不固定，每月20号交房租2500）：{'｜'.join(parts)}；{tail}"

    async def check_monthly_recurring(self) -> list[dict[str, Any]]:
        """Auto-settles monthly salary (15th, gross 15000 / net ~11850) and rent (20th, -2500) once per month."""
        dt = now_dt()
        ym = dt.strftime("%Y-%m")
        day = dt.day
        created: list[dict[str, Any]] = []
        data = self._load()
        rec_cfg = data.get("recurring") or _DEFAULT_WALLET["recurring"]
        settled = set(data.get("settled_monthly") or [])

        sal_day = int(rec_cfg.get("salary_day", 15))
        sal_key = f"salary:{ym}"
        if rec_cfg.get("salary_enabled", False) and day == sal_day and dt.hour >= 9 and sal_key not in settled:
            net = float(rec_cfg.get("salary_net", 11850.00))
            gross = float(rec_cfg.get("salary_gross", 15000.00))
            tx = await self.record_transaction(
                delta=net,
                title=f"{dt.month}月工资到账（税前{int(gross)}，扣五险一金个税后实发）",
                category="工资",
                account="bank_personal",
            )
            if tx:
                async with self._lock:
                    d2 = self._load()
                    s2 = list(d2.get("settled_monthly") or [])
                    if sal_key not in s2:
                        s2.append(sal_key)
                        d2["settled_monthly"] = s2[-24:]
                        self._save(d2)
                created.append(tx)

        rent_day = int(rec_cfg.get("rent_day", 20))
        rent_key = f"rent:{ym}"
        if day == rent_day and dt.hour >= 9 and rent_key not in settled:
            rent_amt = abs(float(rec_cfg.get("rent_amount", 2500.00)))
            tx = await self.record_transaction(
                delta=-rent_amt,
                title=f"{dt.month}月翠绿苑房租自动交租",
                category="房租",
                account="bank_personal",
            )
            if tx:
                async with self._lock:
                    d2 = self._load()
                    s2 = list(d2.get("settled_monthly") or [])
                    if rent_key not in s2:
                        s2.append(rent_key)
                        d2["settled_monthly"] = s2[-24:]
                        self._save(d2)
                created.append(tx)

        return created

    def format_detail(self, limit: int = 10) -> str:
        snap = self.get_snapshot()
        data = self._load()
        accs = data.get("accounts") or {}
        bp_lbl = str((accs.get("bank_personal") or {}).get("label") or "储蓄卡个人自存")
        br_lbl = str((accs.get("bank_reserve") or {}).get("label") or "专项暂存")
        lines = [
            "【我的实时钱包余额】",
            f"- 微信零钱（日常花销）：¥{snap['wechat_balance']:,.2f}",
            f"- {bp_lbl}：¥{snap['bank_personal']:,.2f}",
        ]
        if snap["bank_reserve"] > 0:
            lines.append(f"- {br_lbl}：¥{snap['bank_reserve']:,.2f}")
            lines.append(f"- 个人可自由支配小计：¥{snap['personal_total']:,.2f} ｜ 卡面总余额：¥{snap['card_8421_total']:,.2f}")
        else:
            lines.append(f"- 个人可自由支配总计：¥{snap['personal_total']:,.2f}")
        lines.extend([
            f"- 固定收支：收入不固定，每月20号交房租（-2500）",
            f"- 今日支出：¥{snap['today_spent']:,.2f} ｜ 今日入账：¥{snap['today_income']:,.2f}",
            "",
            f"【最近 {min(limit, len(snap['ledger']))} 笔账单流水】",
        ])
        for row in reversed(snap["ledger"][-limit:]):
            d = float(row.get("delta") or 0.0)
            sign = "+" if d >= 0 else "-"
            lines.append(
                f"- [{str(row.get('date',''))[5:]} {row.get('time','')}] {sign}¥{abs(d):,.2f} "
                f"({row.get('category','生活')}) {row.get('title','')}"
            )
        return "\n".join(lines)

    async def record_transaction(
        self,
        *,
        delta: float,
        title: str,
        category: str = "生活",
        account: str = "wechat_balance",
        date_str: str = "",
        time_str: str = "",
    ) -> dict[str, Any]:
        """Atomically updates account balance and appends to ledger. Auto-falls back to bank_personal if wechat_balance insufficient."""
        delta = round(float(delta), 2)
        if abs(delta) < 0.01:
            return {}
        async with self._lock:
            data = self._load()
            accs = data.setdefault("accounts", {})
            if account not in accs:
                account = "wechat_balance"
            cur = float((accs.get(account) or {}).get("balance") or 0.0)
            # If everyday WeChat balance isn't enough for a larger personal expense, charge bank_personal
            if delta < 0 and account == "wechat_balance" and cur + delta < 0 and "bank_personal" in accs:
                account = "bank_personal"
                cur = float(accs[account].get("balance") or 0.0)
            new_bal = round(max(0.0, cur + delta), 2)
            accs[account]["balance"] = new_bal

            dt = now_dt()
            rec = {
                "ts": time.time(),
                "date": date_str or dt.strftime("%Y-%m-%d"),
                "time": time_str or dt.strftime("%H:%M"),
                "account": account,
                "delta": delta,
                "category": (category or "生活")[:12],
                "title": (title or "日常消费")[:48],
                "balance_after": new_bal,
            }
            ledger = list(data.get("ledger") or [])
            ledger.append(rec)
            data["ledger"] = ledger[-100:]
            self._save(data)
            sign = "+" if delta >= 0 else "-"
            logger.info("[Wallet][%s] %s¥%.2f (%s) %s -> ¥%.2f", account, sign, abs(delta), rec["category"], rec["title"], new_bal)
            return rec

    def _format_today_ledger(self, ds: str | None = None) -> str:
        td = ds or today_str()
        data = self._load()
        rows = [r for r in (data.get("ledger") or []) if str(r.get("date") or "") == td]
        if not rows:
            return "（今日尚无记账记录）"
        out = []
        for r in rows:
            d = float(r.get("delta") or 0.0)
            sign = "+" if d >= 0 else "-"
            out.append(f"- [{r.get('time', '')}] {sign}¥{abs(d):.2f} ({r.get('category', '')}) {r.get('title', '')}")
        return "\n".join(out)

    async def settle_world_event(
        self,
        *,
        event_summary: str,
        inner_thought: str = "",
        event_date: str = "",
        event_time: str = "",
        llm: Any = None,
    ) -> dict[str, Any] | None:
        """Checks a world event or life-state update (+ reaction) for real personal spending/income with same-day dedup."""
        txt = (event_summary or "").strip()
        thought = (inner_thought or "").strip()
        if not txt or llm is None or self.prompts is None:
            return None

        combined = txt[:460] + (f"\n【主角当时的决定/反应】\n{thought[:220]}" if thought else "")
        if not _FINANCE_CUES_RE.search(combined):
            return None

        td = event_date or today_str()
        today_ledger = self._format_today_ledger(td)
        prompt = self.prompts.render(
            "wallet.extract_tx_prompt",
            event_summary=combined,
            today_ledger=today_ledger,
        )
        if not prompt:
            return None
        try:
            model_name = str(getattr(llm, "compiler_model_name", "") or llm.model_name).strip()
            extra = {"reasoning_effort": "low"} if "gpt-" in model_name.lower() else None
            kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 512,
            }
            if extra:
                kwargs["extra_body"] = extra
            resp = await asyncio.wait_for(
                llm.client.chat.completions.create(**kwargs),
                timeout=20.0,
            )
            raw = str((resp.choices[0].message.content or "") if resp.choices else "").strip()
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I).strip()
            if not cleaned:
                return None
            obj = json.loads(cleaned)
            if not isinstance(obj, dict) or not obj.get("has_tx"):
                return None
            amt = round(abs(float(obj.get("amount") or 0.0)), 2)
            if amt <= 0 or amt > 5000000:
                return None
            direction = str(obj.get("direction") or "expense").strip().lower()
            delta = amt if direction == "income" else -amt
            account = str(obj.get("account") or ("wechat_balance" if amt <= 500 else "bank_personal")).strip()
            if account not in ("wechat_balance", "bank_personal", "bank_reserve"):
                account = "wechat_balance" if amt <= 500 else "bank_personal"
            title = str(obj.get("title") or "日常收支").strip()[:40]
            category = str(obj.get("category") or "生活").strip()[:10]
            rec = await self.record_transaction(
                delta=delta,
                title=title,
                category=category,
                account=account,
                date_str=td,
                time_str=event_time or now_dt().strftime("%H:%M"),
            )
            return rec or None
        except Exception as e:
            logger.warning("[Wallet] settle_world_event failed: %r", e)
            return None

    async def settle_life_update(self, *, current: str = "", done_append: str = "", env: dict[str, Any] | None = None) -> None:
        """Async hook invoked after idle update_now so daily meals, coffee, takeout, and commute auto-settle without duplicates."""
        parts = []
        if current:
            parts.append(f"此刻：{current}")
        if done_append:
            parts.append(f"刚完成：{done_append}")
        summary = "｜".join(parts).strip()
        if not summary or not _FINANCE_CUES_RE.search(summary):
            return
        llm = (env or {}).get("llm")
        if llm is None:
            return
        await self.settle_world_event(
            event_summary=summary,
            event_date=today_str(),
            event_time=now_dt().strftime("%H:%M"),
            llm=llm,
        )


class WalletContext:
    """Injects concise live wallet balance in idle; self-loaded in chat via check_wallet."""

    name = "wallet"
    scopes = ("idle",)

    def __init__(self, store: WalletStore) -> None:
        self.store = store

    async def get_text(self, env: dict[str, Any]) -> str:
        return self.store.format_brief()


class WalletAction:
    """Callable tool allowing the agent to check her wallet/ledger or record a payment/income."""

    name = "check_wallet"
    description = (
        "查看自己的实时钱包余额和近期账单流水，或在自己决定花钱/转账/收款时记一笔账。"
        "想核对零钱、银行卡余额、今天花了多少钱，或自己买咖啡/外卖/送东西付完款后调用。"
    )
    scopes: tuple[str, ...] = ("chat", "idle")
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "mode": {
                "type": "string",
                "enum": ["view", "spend", "income"],
                "description": "view=查看余额与最近流水；spend=记录一笔自己花掉的支出；income=记录一笔自己收到的入账",
            },
            "amount": {
                "type": "number",
                "description": "金额（人民币元，仅 mode 为 spend 或 income 时必填，正数）",
            },
            "title": {
                "type": "string",
                "description": "简短说明买了什么或收到什么钱（如：买热拿铁、买猫粮、收报销）",
            },
            "category": {
                "type": "string",
                "description": "分类（餐饮/咖啡/交通/猫猫/日用/购物/收入/其他）",
            },
            "account": {
                "type": "string",
                "enum": ["wechat_balance", "bank_personal"],
                "description": "动用哪个账户：日常小额选 wechat_balance，大额选 bank_personal（默认不碰备用金）",
            },
        },
        "required": ["mode"],
    }

    def __init__(self, store: WalletStore) -> None:
        self.store = store

    def is_available(self) -> bool:
        return True

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        mode = str(args.get("mode") or "view").strip().lower()
        if mode in ("spend", "income"):
            amt = round(abs(float(args.get("amount") or 0.0)), 2)
            if amt <= 0:
                return ActionResult(ok=False, text="金额必须大于 0。")
            title = str(args.get("title") or ("日常支出" if mode == "spend" else "收到款项")).strip()
            category = str(args.get("category") or ("生活" if mode == "spend" else "收入")).strip()
            account = str(args.get("account") or ("wechat_balance" if amt <= 500 else "bank_personal")).strip()
            delta = -amt if mode == "spend" else amt
            rec = await self.store.record_transaction(
                delta=delta,
                title=title,
                category=category,
                account=account,
            )
            sign = "+" if delta >= 0 else "-"
            return ActionResult(
                ok=True,
                text=f"已记账：{sign}¥{amt:,.2f}（{rec.get('title','')}），当前最新钱包：\n{self.store.format_detail(limit=6)}",
            )
        return ActionResult(ok=True, text=self.store.format_detail(limit=10))
