"""Risk-first emergency brake and position sizing helpers for trading_lab.

This module enforces 6 mandatory pre-order checks before any order can be
submitted to a broker:
1. Total drawdown strictly below 10.0% from peak equity (requires manual reset).
2. Daily loss strictly below 2.0% of start-of-day equity.
3. Per-trade risk at or below 0.50% of current equity (with valid stop/shares).
4. Broker-side stop/bracket order attached (`stop_attached == True`).
5. Market data freshness (< 15 minutes old).
6. Paper trading mode AND official Alpaca paper endpoint only.

If any check fails, the brake cancels open entry orders (leaving existing
protective stops untouched), persists a `PAUSED` state to `DATA_DIR/brake_state.json`,
and sends an alert via Telegram (if configured).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timezone
import json
import math
import os
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import requests

PAPER_ALPACA_ENDPOINT = "https://paper-api.alpaca.markets"
US_EASTERN = ZoneInfo("America/New_York")
MARKET_OPEN_ET = time(9, 30)
MARKET_CLOSE_ET = time(16, 0)


@dataclass(frozen=True)
class OrderRiskRequest:
    """Inputs evaluated by `RiskBrake.check_order` before submitting an order."""

    symbol: str
    shares: int
    entry_price: float
    stop_price: float
    stop_attached: bool
    current_equity: float
    peak_equity: float
    start_of_day_equity: float
    today_pnl: float
    latest_data_timestamp: datetime | None
    mode: str
    broker_endpoint: str
    now_utc: datetime | None = None
    enforce_market_hours_freshness: bool = False
    data_fresh: bool | None = None


@dataclass(frozen=True)
class BrakeCheckResult:
    """Structured result returned after running the 6 pre-order risk checks."""

    allowed: bool
    checks: dict[str, bool]
    failed_checks: list[str]
    reasons: list[str]
    paused: bool
    manual_reset_required: bool
    cancelled_entry_orders: bool
    telegram_sent: bool


def _to_utc(dt: datetime) -> datetime:
    """Normalize a naive or timezone-aware datetime to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def is_us_market_hours(dt_utc: datetime) -> bool:
    """Return True if `dt_utc` falls within regular US equity market hours (ET)."""
    utc_dt = _to_utc(dt_utc)
    eastern_dt = utc_dt.astimezone(US_EASTERN)
    if eastern_dt.weekday() >= 5:
        return False
    current_time = eastern_dt.time()
    return MARKET_OPEN_ET <= current_time < MARKET_CLOSE_ET


def calculate_position_size(
    equity: float,
    entry_price: float,
    stop_price: float,
    max_risk_pct: float = 0.005,
    risk_multiplier: float = 1.0,
) -> int:
    """Calculate whole-share position size from fixed-fractional risk.

    Returns the floor of ``(equity * max_risk_pct * risk_multiplier) / (entry_price - stop_price)``,
    or ``0`` when any input is invalid or ``risk_multiplier <= 0``.
    """
    values = (equity, entry_price, stop_price, max_risk_pct, risk_multiplier)
    if any(not math.isfinite(v) for v in values):
        return 0
    if equity <= 0 or entry_price <= 0 or stop_price < 0:
        return 0
    if stop_price >= entry_price:
        return 0
    if max_risk_pct <= 0 or risk_multiplier <= 0:
        return 0

    max_risk_dollars = equity * max_risk_pct * risk_multiplier
    risk_per_share = entry_price - stop_price
    if risk_per_share <= 0:
        return 0

    # Add a tiny epsilon to guard against IEEE-754 float representation noise
    # (e.g. 50.0 / (100.10 - 99.10) == 49.99999999999929).
    raw_shares = max_risk_dollars / risk_per_share
    return max(0, math.floor(raw_shares + 1e-11))


class RiskBrake:
    """Persistent risk-first emergency brake that gates every order."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        max_risk_per_trade_pct: float = 0.005,
        max_daily_loss_pct: float = 0.02,
        max_total_drawdown_pct: float = 0.10,
        max_data_age_minutes: int = 15,
        cancel_entries_fn: Callable[[], int] | None = None,
        telegram_sender: Callable[[str], bool] | None = None,
    ) -> None:
        resolved_dir = data_dir if data_dir is not None else os.getenv("DATA_DIR", "./data")
        self.data_dir = Path(resolved_dir)
        self.state_path = self.data_dir / "brake_state.json"
        self.max_risk_per_trade_pct = max_risk_per_trade_pct
        self.max_daily_loss_pct = max_daily_loss_pct
        self.max_total_drawdown_pct = max_total_drawdown_pct
        self.max_data_age_minutes = max_data_age_minutes
        self.cancel_entries_fn = cancel_entries_fn
        self.telegram_sender = telegram_sender

        # Load persisted state on startup if a brake file already exists.
        self._state: dict[str, Any] = self.load_state()

    def load_state(self) -> dict[str, Any]:
        """Load persisted brake state from `brake_state.json`, or return active defaults."""
        if not self.state_path.exists():
            return {
                "status": "ACTIVE",
                "paused": False,
                "manual_reset_required": False,
                "failed_checks": [],
                "reasons": [],
            }

        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass

        # Fail closed if the brake file exists but cannot be parsed cleanly.
        return {
            "status": "PAUSED",
            "paused": True,
            "manual_reset_required": True,
            "failed_checks": ["state_corrupted"],
            "reasons": ["brake_state.json could not be parsed; failing closed."],
        }

    def save_state(self, state: dict[str, Any]) -> None:
        """Persist brake state JSON to `DATA_DIR/brake_state.json`."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        self._state = dict(state)

    def is_paused(self) -> bool:
        """Return True if the brake is currently in a persisted PAUSED state."""
        state = self.load_state()
        self._state = state
        return bool(state.get("paused", False)) or state.get("status") == "PAUSED"

    def reset_pause(self, manual_confirmation: bool = False) -> None:
        """Clear a PAUSED state; requires `manual_confirmation=True` after 10% drawdown."""
        state = self.load_state()
        if state.get("manual_reset_required", False) and not manual_confirmation:
            raise PermissionError(
                "Manual confirmation is required to reset a total-drawdown pause."
            )

        updated_state: dict[str, Any] = {
            "status": "ACTIVE",
            "paused": False,
            "manual_reset_required": False,
            "failed_checks": [],
            "reasons": [],
            "reset_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.save_state(updated_state)

    def send_telegram_alert(self, message: str) -> bool:
        """Send an alert via injected sender or Telegram Bot API; never raises."""
        if self.telegram_sender is not None:
            try:
                return bool(self.telegram_sender(message))
            except Exception:
                return False

        token = os.getenv("TELEGRAM_TOKEN", "").strip()
        chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
        if not token or not chat_id:
            return False

        url = f"https://api.telegram.org/bot{token}/sendMessage"
        try:
            response = requests.post(
                url,
                json={"chat_id": chat_id, "text": message},
                timeout=10,
            )
            response.raise_for_status()
            return True
        except Exception:
            return False

    def check_order(self, request: OrderRiskRequest) -> BrakeCheckResult:
        """Evaluate all 6 mandatory risk checks before allowing an order."""
        current_state = self.load_state()
        if bool(current_state.get("paused", False)) or current_state.get("status") == "PAUSED":
            return BrakeCheckResult(
                allowed=False,
                checks={},
                failed_checks=list(current_state.get("failed_checks", [])),
                reasons=["Bot is already PAUSED in brake_state.json"],
                paused=True,
                manual_reset_required=bool(current_state.get("manual_reset_required", False)),
                cancelled_entry_orders=False,
                telegram_sent=False,
            )

        checks: dict[str, bool] = {}
        failed_checks: list[str] = []
        reasons: list[str] = []

        # 1. Total drawdown strictly < 10.0%
        total_dd_ok, total_dd_reason = self._check_total_drawdown(request)
        checks["total_drawdown"] = total_dd_ok
        if not total_dd_ok:
            failed_checks.append("total_drawdown")
            reasons.append(total_dd_reason)

        # 2. Daily loss strictly < 2.0%
        today_loss_ok, today_loss_reason = self._check_today_loss(request)
        checks["today_loss"] = today_loss_ok
        if not today_loss_ok:
            failed_checks.append("today_loss")
            reasons.append(today_loss_reason)

        # 3. Per-trade risk <= 0.50% and valid positive risk geometry
        trade_risk_ok, trade_risk_reason = self._check_trade_risk(request)
        checks["trade_risk"] = trade_risk_ok
        if not trade_risk_ok:
            failed_checks.append("trade_risk")
            reasons.append(trade_risk_reason)

        # 4. Broker-side stop order attached
        stop_ok = request.stop_attached is True
        checks["stop_attached"] = stop_ok
        if not stop_ok:
            failed_checks.append("stop_attached")
            reasons.append("Broker-side protective stop order is not attached (stop_attached=False).")

        # 5. Market data freshness (< max_data_age_minutes)
        fresh_ok, fresh_reason = self._check_data_fresh(request)
        checks["data_fresh"] = fresh_ok
        if not fresh_ok:
            failed_checks.append("data_fresh")
            reasons.append(fresh_reason)

        # 6. Paper mode & official Alpaca paper endpoint
        paper_ok, paper_reason = self._check_paper_mode(request)
        checks["paper_mode"] = paper_ok
        if not paper_ok:
            failed_checks.append("paper_mode")
            reasons.append(paper_reason)

        if failed_checks:
            cancelled_entry_orders = False
            if self.cancel_entries_fn is not None:
                try:
                    self.cancel_entries_fn()
                    cancelled_entry_orders = True
                except Exception as exc:
                    reasons.append(f"Error cancelling open entry orders: {exc}")

            manual_reset_required = "total_drawdown" in failed_checks
            paused_state: dict[str, Any] = {
                "status": "PAUSED",
                "paused": True,
                "manual_reset_required": manual_reset_required,
                "failed_checks": failed_checks,
                "reasons": reasons,
                "symbol": request.symbol,
                "paused_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            self.save_state(paused_state)

            reset_note = (
                "Manual reset confirmation REQUIRED."
                if manual_reset_required
                else "Automatic/standard reset allowed after review."
            )
            alert_message = (
                f"RISK BRAKE TRIGGERED ({request.symbol}) - Status: PAUSED\n"
                f"Failed checks: {', '.join(failed_checks)}\n"
                f"Reasons: {'; '.join(reasons)}\n"
                f"{reset_note}"
            )
            telegram_sent = self.send_telegram_alert(alert_message)

            return BrakeCheckResult(
                allowed=False,
                checks=checks,
                failed_checks=failed_checks,
                reasons=reasons,
                paused=True,
                manual_reset_required=manual_reset_required,
                cancelled_entry_orders=cancelled_entry_orders,
                telegram_sent=telegram_sent,
            )

        return BrakeCheckResult(
            allowed=True,
            checks=checks,
            failed_checks=[],
            reasons=[],
            paused=False,
            manual_reset_required=False,
            cancelled_entry_orders=False,
            telegram_sent=False,
        )

    def _check_total_drawdown(self, request: OrderRiskRequest) -> tuple[bool, str]:
        if request.peak_equity <= 0 or request.current_equity <= 0:
            return False, (
                f"Invalid equity values for drawdown check "
                f"(peak={request.peak_equity}, current={request.current_equity})."
            )
        drawdown_pct = (request.peak_equity - request.current_equity) / request.peak_equity
        if drawdown_pct < self.max_total_drawdown_pct:
            return True, ""
        return False, (
            f"Total drawdown {drawdown_pct:.2%} reached/exceeded limit "
            f"<{self.max_total_drawdown_pct:.2%}."
        )

    def _check_today_loss(self, request: OrderRiskRequest) -> tuple[bool, str]:
        if request.start_of_day_equity <= 0:
            return False, f"Invalid start_of_day_equity ({request.start_of_day_equity})."
        daily_return_pct = request.today_pnl / request.start_of_day_equity
        if daily_return_pct > -self.max_daily_loss_pct:
            return True, ""
        return False, (
            f"Daily loss {-daily_return_pct:.2%} reached/exceeded strict limit "
            f"<{self.max_daily_loss_pct:.2%}."
        )

    def _check_trade_risk(self, request: OrderRiskRequest) -> tuple[bool, str]:
        if request.shares <= 0:
            return False, f"Shares must be positive (got {request.shares})."
        if request.entry_price <= 0:
            return False, f"Entry price must be positive (got {request.entry_price})."
        if request.stop_price < 0 or request.stop_price >= request.entry_price:
            return False, (
                f"Stop price ({request.stop_price}) must be >= 0 and strictly below "
                f"entry price ({request.entry_price})."
            )
        if request.current_equity <= 0:
            return False, f"Current equity must be positive (got {request.current_equity})."

        trade_risk_dollars = request.shares * (request.entry_price - request.stop_price)
        max_risk_dollars = request.current_equity * self.max_risk_per_trade_pct
        if trade_risk_dollars <= max_risk_dollars + 1e-9:
            return True, ""
        return False, (
            f"Trade risk ${trade_risk_dollars:.2f} exceeds max allowed "
            f"${max_risk_dollars:.2f} ({self.max_risk_per_trade_pct:.2%} of equity)."
        )

    def _check_data_fresh(self, request: OrderRiskRequest) -> tuple[bool, str]:
        now_utc = _to_utc(request.now_utc) if request.now_utc is not None else datetime.now(timezone.utc)

        if request.enforce_market_hours_freshness and not is_us_market_hours(now_utc):
            if request.data_fresh is False:
                return False, "Market data explicitly marked stale (data_fresh=False)."
            return True, ""

        if request.data_fresh is False:
            return False, "Market data explicitly marked stale (data_fresh=False)."

        if request.latest_data_timestamp is not None:
            latest_utc = _to_utc(request.latest_data_timestamp)
            age_minutes = (now_utc - latest_utc).total_seconds() / 60.0
            if age_minutes < self.max_data_age_minutes:
                return True, ""
            return False, (
                f"Latest market data is {age_minutes:.1f} minutes old "
                f"(limit < {self.max_data_age_minutes} minutes)."
            )

        if request.data_fresh is True:
            return True, ""

        return False, "Missing latest_data_timestamp; cannot verify data freshness."

    def _check_paper_mode(self, request: OrderRiskRequest) -> tuple[bool, str]:
        normalized_endpoint = (request.broker_endpoint or "").strip().rstrip("/")
        if request.mode != "paper":
            return False, f"Trading mode must be 'paper' (got {request.mode!r})."
        if normalized_endpoint != PAPER_ALPACA_ENDPOINT:
            return False, (
                f"Broker endpoint must be '{PAPER_ALPACA_ENDPOINT}' "
                f"(got {request.broker_endpoint!r})."
            )
        return True, ""
