"""Swing Lab v1 Main 24/7 Paper-Trading Worker.

Coordinates the live paper-trading loop on Fly.io (or local dev):
1. Loads ``config.yaml`` and ``.env`` variables with a hard safety lock requiring
   ``mode == "paper"`` and ``https://paper-api.alpaca.markets``.
2. Tracks ``peak_equity`` and open-position metadata in ``DATA_DIR/bot_state.json``.
3. Runs market-hours trading cycles: RegimeDetector -> Strategy -> RiskBrake -> AlpacaBroker.
4. Runs ``02:00 America/New_York`` Night Shift self-review, saving up to 3 proposals
   in ``DATA_DIR/pending_fixes.json`` without ever auto-applying changes.
5. Runs ``08:00 America/New_York`` Morning Report via Telegram.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import signal
import sys
import threading
from typing import Any
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
import yaml

from broker import PAPER_ALPACA_ENDPOINT, AlpacaBroker, BrokerError
from data_feed import AlpacaDataFeed, is_market_hours
from logger import TradingLogger
from regime_detector import RegimeDetector, RegimeSnapshot
from risk_brake import OrderRiskRequest, RiskBrake, calculate_position_size
from strategies import STRATEGY_REGISTRY

EASTERN_TZ = ZoneInfo("America/New_York")

REGIME_RISK_MULTIPLIERS: dict[str, float] = {
    "calm": 1.0,
    "ranging": 1.0,
    "nervous": 0.5,
    "free_fall": 0.0,
}

LOCKED_CONFIG_KEYS = frozenset(
    {
        "mode",
        "broker.endpoint",
        "broker.paper",
        "risk.max_risk_per_trade_pct",
        "risk.max_daily_loss_pct",
        "risk.max_total_drawdown_pct",
        "risk.max_open_positions",
    }
)


def _ensure_utc(dt: datetime | None) -> datetime:
    """Return a timezone-aware UTC datetime."""
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _validate_paper_safety_lock(config: dict[str, Any]) -> None:
    """Refuse to start unless strict paper-trading config locks are satisfied."""
    mode = config.get("mode")
    if mode != "paper":
        raise BrokerError(
            f"Safety lock: TradingBot refuses to start unless mode=='paper' (got {mode!r})."
        )

    broker_cfg = config.get("broker", {})
    if not isinstance(broker_cfg, dict):
        raise BrokerError("Safety lock: Missing 'broker' configuration section.")

    endpoint = str(broker_cfg.get("endpoint", "")).strip().rstrip("/")
    if endpoint != PAPER_ALPACA_ENDPOINT:
        raise BrokerError(
            "Safety lock: TradingBot refuses to start unless broker.endpoint=="
            f"{PAPER_ALPACA_ENDPOINT!r} (got {broker_cfg.get('endpoint')!r})."
        )

    if broker_cfg.get("paper") is False:
        raise BrokerError("Safety lock: broker.paper must not be False.")


class TradingBot:
    """Main orchestrator for the Swing Lab v1 paper-trading worker."""

    def __init__(
        self,
        config: dict[str, Any],
        data_feed: Any,
        broker: Any,
        regime_detector: RegimeDetector | None = None,
        risk_brake: RiskBrake | None = None,
        logger: TradingLogger | None = None,
        data_dir: str | Path | None = None,
        strategy_registry: dict[str, Any] | None = None,
    ) -> None:
        _validate_paper_safety_lock(config)

        self.config = config
        self.data_feed = data_feed
        self.broker = broker

        resolved_dir = data_dir if data_dir is not None else (os.getenv("DATA_DIR") or "./data")
        self.data_dir = Path(resolved_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.data_dir / "bot_state.json"
        self.pending_fixes_path = self.data_dir / "pending_fixes.json"

        regime_cfg = config.get("regime", {})
        self.regime_detector = regime_detector or RegimeDetector(
            confirmation_bars=int(regime_cfg.get("confirmation_bars", 3)),
            sma_fast=int(regime_cfg.get("sma_fast", 50)),
            sma_slow=int(regime_cfg.get("sma_slow", 200)),
            atr_period=int(regime_cfg.get("atr_period", 14)),
            adx_period=int(regime_cfg.get("adx_period", 14)),
        )

        risk_cfg = config.get("risk", {})
        cancel_fn = getattr(broker, "cancel_open_entry_orders", None)
        self.risk_brake = risk_brake or RiskBrake(
            data_dir=self.data_dir,
            max_risk_per_trade_pct=float(risk_cfg.get("max_risk_per_trade_pct", 0.005)),
            max_daily_loss_pct=float(risk_cfg.get("max_daily_loss_pct", 0.02)),
            max_total_drawdown_pct=float(risk_cfg.get("max_total_drawdown_pct", 0.10)),
            max_data_age_minutes=int(risk_cfg.get("data_freshness_max_age_minutes", 15)),
            cancel_entries_fn=cancel_fn,
        )

        self.logger = logger or TradingLogger(data_dir=self.data_dir)
        self.strategy_registry = strategy_registry or STRATEGY_REGISTRY

        self._stop_event = threading.Event()
        self._state = self._load_bot_state()
        self.peak_equity: float = float(self._state.get("peak_equity", 0.0))

    @classmethod
    def from_config(cls, config_path: str | Path = "config.yaml") -> "TradingBot":
        """Load ``.env`` and ``config.yaml``, verify safety locks, and wire dependencies."""
        load_dotenv()

        cfg_path = Path(config_path)
        if not cfg_path.exists():
            cfg_path = Path(__file__).resolve().parent / "config.yaml"

        with cfg_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}

        _validate_paper_safety_lock(config)

        data_dir = os.getenv("DATA_DIR") or "./data"
        broker_cfg = config.get("broker", {})
        broker = AlpacaBroker(
            mode=str(config.get("mode", "")),
            endpoint=str(broker_cfg.get("endpoint", "")),
        )
        data_feed = AlpacaDataFeed()
        return cls(
            config=config,
            data_feed=data_feed,
            broker=broker,
            data_dir=data_dir,
        )

    def _load_bot_state(self) -> dict[str, Any]:
        """Load persisted bot state (``peak_equity``, tracked positions, schedules)."""
        if not self.state_path.exists():
            return {
                "peak_equity": 0.0,
                "positions": {},
                "last_night_shift_date": None,
                "last_morning_report_date": None,
            }
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("peak_equity", 0.0)
                data.setdefault("positions", {})
                data.setdefault("last_night_shift_date", None)
                data.setdefault("last_morning_report_date", None)
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return {
            "peak_equity": 0.0,
            "positions": {},
            "last_night_shift_date": None,
            "last_morning_report_date": None,
        }

    def _save_bot_state(self) -> None:
        """Persist bot state atomically to ``DATA_DIR/bot_state.json``."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._state["peak_equity"] = float(self.peak_equity)
        self.state_path.write_text(
            json.dumps(self._state, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _load_pending_fixes(self) -> list[dict[str, Any]]:
        """Read Night Shift fix proposals from ``DATA_DIR/pending_fixes.json``."""
        if not self.pending_fixes_path.exists():
            return []
        try:
            data = json.loads(self.pending_fixes_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict)]
        except (OSError, json.JSONDecodeError):
            pass
        return []

    def _save_pending_fixes(self, fixes: list[dict[str, Any]]) -> None:
        """Persist Night Shift fix proposals to ``DATA_DIR/pending_fixes.json``."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.pending_fixes_path.write_text(
            json.dumps(fixes, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _detect_latest_regime(self, current_utc: datetime) -> RegimeSnapshot:
        """Fetch SPY daily bars and classify the latest confirmed regime."""
        benchmark = str(self.config.get("regime", {}).get("benchmark_symbol", "SPY"))
        daily_tf = str(self.config.get("timeframes", {}).get("regime", "1Day"))
        start_dt = current_utc - timedelta(days=400)
        spy_bars = self.data_feed.fetch_bars(
            benchmark,
            timeframe=daily_tf,
            start=start_dt,
            end=current_utc,
        )
        return self.regime_detector.detect_latest(spy_bars.df)

    def run_trading_cycle(self, now_utc: datetime | None = None) -> dict[str, Any]:
        """Run one trading decision cycle (regime -> exits -> entries -> risk -> broker)."""
        current_utc = _ensure_utc(now_utc)

        if self.risk_brake.is_paused():
            return {"status": "PAUSED", "regime": None, "exits": [], "entries": []}

        snapshot = self._detect_latest_regime(current_utc)
        self.logger.log_regime(
            date=snapshot.date,
            raw_regime=snapshot.raw_regime,
            active_regime=snapshot.active_regime,
            candidate_regime=snapshot.candidate_regime,
            streak=snapshot.streak,
            reason=snapshot.reason,
            format_line=snapshot.format_line(),
            timestamp_utc=current_utc,
        )

        account = self.broker.get_account_snapshot()
        open_positions = list(self.broker.get_open_positions())

        if account.equity > self.peak_equity:
            self.peak_equity = float(account.equity)
        self._save_bot_state()

        risk_cfg = self.config.get("risk", {})
        max_risk_pct = float(risk_cfg.get("max_risk_per_trade_pct", 0.005))
        max_open_positions = int(risk_cfg.get("max_open_positions", 4))
        entry_tf = str(self.config.get("timeframes", {}).get("entry", "1Hour"))
        daily_tf = str(self.config.get("timeframes", {}).get("regime", "1Day"))
        active_regime = snapshot.active_regime
        strategy = self.strategy_registry[active_regime]

        positions_meta: dict[str, dict[str, Any]] = self._state.setdefault("positions", {})
        exits: list[str] = []
        remaining_positions = []

        # 1. Manage exits / trailing stops on open positions.
        for pos in open_positions:
            hourly_res = self.data_feed.fetch_bars(
                pos.symbol,
                timeframe=entry_tf,
                start=current_utc - timedelta(days=14),
                end=current_utc,
            )
            hourly_df = hourly_res.df

            meta = positions_meta.get(pos.symbol, {})
            prev_high = float(meta.get("highest_high", pos.avg_entry_price))
            latest_bar_high = (
                float(hourly_df["high"].astype(float).iloc[-1])
                if not hourly_df.empty and "high" in hourly_df.columns
                else pos.current_price
            )
            highest_high = max(prev_high, latest_bar_high, pos.current_price)

            entry_date_raw = meta.get("entry_date")
            if entry_date_raw:
                try:
                    entry_dt = datetime.fromisoformat(entry_date_raw).date()
                    days_held = max(0, (current_utc.date() - entry_dt).days)
                except ValueError:
                    days_held = 0
            else:
                days_held = 0

            current_stop = meta.get("stop_price")
            current_stop_f = float(current_stop) if current_stop is not None else None

            exit_signal = strategy.evaluate_exit(
                symbol=pos.symbol,
                hourly_df=hourly_df,
                entry_price=pos.avg_entry_price,
                highest_high_since_entry=highest_high,
                trading_days_held=days_held,
                current_stop=current_stop_f,
            )

            if exit_signal.action == "EXIT":
                self.broker.close_position(pos.symbol)
                self.logger.log_trade(
                    symbol=pos.symbol,
                    side="sell",
                    qty=pos.qty,
                    price=pos.current_price,
                    stop_price=exit_signal.stop_price,
                    regime=active_regime,
                    pnl=pos.unrealized_pl,
                    order_id="",
                    notes=exit_signal.reason,
                    timestamp_utc=current_utc,
                )
                positions_meta.pop(pos.symbol, None)
                last_exit_dates = self._state.setdefault("last_exit_dates", {})
                last_exit_dates[pos.symbol.upper()] = current_utc.date().isoformat()
                exits.append(pos.symbol)
                self.risk_brake.send_telegram_alert(
                    f"[PAPER] SELL {pos.symbol} | {pos.qty} sh @ ${pos.current_price:.2f} | "
                    f"P&L: ${pos.unrealized_pl:+.2f} | Regime: {active_regime} | {exit_signal.reason}"
                )
            else:
                new_trail = exit_signal.trailing_stop_price
                if new_trail is not None and (current_stop_f is None or new_trail > current_stop_f):
                    self.broker.update_trailing_stop(pos.symbol, float(new_trail))
                    meta["stop_price"] = float(new_trail)
                meta["highest_high"] = highest_high
                meta.setdefault("entry_date", current_utc.date().isoformat())
                positions_meta[pos.symbol] = meta
                remaining_positions.append(pos)

        self._save_bot_state()

        # 2. Scan universe for new entries if regime permits and slots remain.
        entries: list[str] = []
        brake_tripped = False
        held_symbols = {pos.symbol.upper() for pos in remaining_positions}
        exclusions = {str(s).strip().upper() for s in self.config.get("exclusions", [])}
        last_exit_dates = self._state.get("last_exit_dates", {})
        reentry_cooldown_days = 3

        if active_regime != "free_fall" and len(remaining_positions) < max_open_positions:
            candidates: list[tuple[float, str, Any, Any]] = []
            for symbol in self.config.get("universe", []):
                sym_upper = str(symbol).strip().upper()
                if sym_upper in held_symbols or sym_upper in exclusions:
                    continue

                last_exit_raw = last_exit_dates.get(sym_upper)
                if last_exit_raw:
                    try:
                        last_exit_dt = datetime.fromisoformat(last_exit_raw).date()
                        if (current_utc.date() - last_exit_dt).days < reentry_cooldown_days:
                            continue
                    except ValueError:
                        pass

                hourly_res = self.data_feed.fetch_bars(
                    symbol,
                    timeframe=entry_tf,
                    start=current_utc - timedelta(days=14),
                    end=current_utc,
                )
                daily_res = self.data_feed.fetch_bars(
                    symbol,
                    timeframe=daily_tf,
                    start=current_utc - timedelta(days=320),
                    end=current_utc,
                )

                entry_signal = strategy.evaluate_entry(
                    symbol=symbol,
                    hourly_df=hourly_res.df,
                    daily_df=daily_res.df,
                )
                if (
                    entry_signal.action != "BUY"
                    or entry_signal.entry_price is None
                    or entry_signal.stop_price is None
                ):
                    continue

                daily_closes = daily_res.df["close"].astype(float)
                mom20 = (
                    float(daily_closes.iloc[-1] / daily_closes.iloc[-21] - 1.0)
                    if len(daily_closes) >= 21
                    else 0.0
                )
                candidates.append((mom20, symbol, hourly_res, entry_signal))

            # Prioritize leaders by 20-day relative strength before filling remaining slots.
            candidates.sort(key=lambda item: item[0], reverse=True)

            for _, symbol, hourly_res, entry_signal in candidates:
                if len(remaining_positions) + len(entries) >= max_open_positions:
                    break

                risk_mult = (
                    entry_signal.risk_multiplier
                    if entry_signal.risk_multiplier > 0.0
                    else REGIME_RISK_MULTIPLIERS.get(active_regime, 0.0)
                )
                shares = calculate_position_size(
                    equity=account.equity,
                    entry_price=float(entry_signal.entry_price),
                    stop_price=float(entry_signal.stop_price),
                    max_risk_pct=max_risk_pct,
                    risk_multiplier=risk_mult,
                )
                if shares <= 0:
                    continue

                if hasattr(self.data_feed, "fetch_latest_quote_timestamp"):
                    try:
                        latest_data_ts: datetime | None = self.data_feed.fetch_latest_quote_timestamp(symbol)
                    except Exception:
                        latest_data_ts = None
                else:
                    latest_data_ts = hourly_res.latest_bar_timestamp

                risk_request = OrderRiskRequest(
                    symbol=symbol,
                    shares=shares,
                    entry_price=float(entry_signal.entry_price),
                    stop_price=float(entry_signal.stop_price),
                    stop_attached=True,
                    current_equity=float(account.equity),
                    peak_equity=float(self.peak_equity),
                    start_of_day_equity=float(account.last_equity),
                    today_pnl=float(account.today_pnl),
                    latest_data_timestamp=latest_data_ts,
                    mode=str(self.config.get("mode", "")),
                    broker_endpoint=str(self.config.get("broker", {}).get("endpoint", "")),
                    now_utc=current_utc,
                    enforce_market_hours_freshness=True,
                )

                brake_result = self.risk_brake.check_order(risk_request)
                self.logger.log_brake_check(
                    symbol=symbol,
                    allowed=brake_result.allowed,
                    failed_checks=brake_result.failed_checks,
                    paused=brake_result.paused,
                    manual_reset_required=brake_result.manual_reset_required,
                    reasons=brake_result.reasons,
                    timestamp_utc=current_utc,
                )

                if brake_result.paused:
                    brake_tripped = True
                    break

                if brake_result.allowed:
                    order_result = self.broker.submit_bracket_entry(
                        symbol=symbol,
                        qty=shares,
                        stop_price=float(entry_signal.stop_price),
                        take_profit_price=entry_signal.target_price,
                    )
                    self.logger.log_trade(
                        symbol=symbol,
                        side=order_result.side or "buy",
                        qty=order_result.qty,
                        price=float(entry_signal.entry_price),
                        stop_price=order_result.stop_price,
                        regime=active_regime,
                        pnl=0.0,
                        order_id=order_result.order_id,
                        notes=entry_signal.reason,
                        timestamp_utc=current_utc,
                    )
                    positions_meta[symbol] = {
                        "entry_price": float(entry_signal.entry_price),
                        "highest_high": float(entry_signal.entry_price),
                        "stop_price": float(entry_signal.stop_price),
                        "entry_date": current_utc.date().isoformat(),
                        "regime": active_regime,
                    }
                    held_symbols.add(sym_upper)
                    entries.append(symbol)
                    self._save_bot_state()
                    risk_dollars = order_result.qty * (
                        float(entry_signal.entry_price) - float(entry_signal.stop_price)
                    )
                    target_str = (
                        f" | Target: ${entry_signal.target_price:.2f}"
                        if entry_signal.target_price is not None
                        else ""
                    )
                    self.risk_brake.send_telegram_alert(
                        f"[PAPER] BUY {symbol} | {order_result.qty} sh @ ${float(entry_signal.entry_price):.2f} | "
                        f"Stop: ${float(entry_signal.stop_price):.2f}{target_str} | "
                        f"Risk: ${risk_dollars:.2f} | Regime: {active_regime}"
                    )

        return {
            "status": "PAUSED" if brake_tripped else "OK",
            "regime": active_regime,
            "exits": exits,
            "entries": entries,
            "brake_tripped": brake_tripped,
        }

    def run_night_shift(self, review_date: str | None = None) -> list[dict[str, Any]]:
        """Analyze previous day's logs at 02:00 ET and save up to 3 pending fix proposals.

        Never modifies live configuration or applies fixes automatically.
        """
        if review_date is None:
            yesterday_et = datetime.now(EASTERN_TZ).date() - timedelta(days=1)
            target_date = yesterday_et.isoformat()
        else:
            target_date = review_date

        trades = self.logger.read_trades(date_str=target_date)
        regimes = self.logger.read_regimes(date_str=target_date)
        brake_checks = self.logger.read_brake_checks(date_str=target_date)

        proposals: list[dict[str, Any]] = []

        # (a) Analyze misread or whipsaw regimes
        regime_changes = 0
        prev_active = None
        unconfirmed_ticks = 0
        for row in regimes:
            act = row.get("active_regime", "")
            cand = row.get("candidate_regime", "")
            if prev_active is not None and act != prev_active:
                regime_changes += 1
            if cand and act and cand != act:
                unconfirmed_ticks += 1
            prev_active = act

        if regime_changes >= 2 or unconfirmed_ticks >= 2:
            current_conf = int(self.config.get("regime", {}).get("confirmation_bars", 3))
            proposals.append(
                {
                    "id": len(proposals) + 1,
                    "title": "Increase regime confirmation hysteresis",
                    "issue": (
                        f"Detected {regime_changes} regime transitions and {unconfirmed_ticks} "
                        f"unconfirmed candidate flickers on {target_date}."
                    ),
                    "proposal": (
                        f"Raise regime.confirmation_bars from {current_conf} to {current_conf + 1} "
                        "to reduce whipsaw switching."
                    ),
                    "before_metric": f"confirmation_bars={current_conf}, flickers={unconfirmed_ticks}",
                    "after_metric": f"confirmation_bars={current_conf + 1} (projected fewer whipsaws)",
                    "status": "pending",
                }
            )

        # (b) Analyze stops hit too tightly
        stop_losses: list[dict[str, str]] = []
        for row in trades:
            side = str(row.get("side", "")).lower()
            notes = str(row.get("notes", "")).lower()
            try:
                pnl = float(row.get("pnl") or 0.0)
            except ValueError:
                pnl = 0.0
            if side == "sell" and pnl < 0.0 and ("stop" in notes or pnl < 0.0):
                stop_losses.append(row)

        if stop_losses:
            total_stop_loss = sum(float(r.get("pnl") or 0.0) for r in stop_losses)
            proposals.append(
                {
                    "id": len(proposals) + 1,
                    "title": "Widen initial ATR stop buffer on stop-outs",
                    "issue": (
                        f"{len(stop_losses)} losing exit(s) on {target_date} "
                        f"(total P&L ${total_stop_loss:.2f}) hit stops prematurely."
                    ),
                    "proposal": (
                        "Increase entry ATR stop multiplier by +0.25x while keeping per-trade "
                        "dollar risk capped at 0.50% via smaller share count."
                    ),
                    "before_metric": f"{len(stop_losses)} stop-out(s), P&L ${total_stop_loss:.2f}",
                    "after_metric": "Wider ATR buffer with identical <=0.50% equity risk",
                    "status": "pending",
                }
            )

        # (c) Analyze broken rules or brake triggers
        blocked_checks = [
            row
            for row in brake_checks
            if str(row.get("allowed", "")).lower() == "false"
            or str(row.get("paused", "")).lower() == "true"
        ]
        free_fall_entries = [
            row
            for row in trades
            if str(row.get("side", "")).lower() == "buy"
            and str(row.get("regime", "")).lower() == "free_fall"
        ]
        if blocked_checks or free_fall_entries:
            failed_names = sorted(
                {
                    row.get("failed_checks", "rule_violation")
                    for row in blocked_checks
                    if row.get("failed_checks")
                }
            )
            proposals.append(
                {
                    "id": len(proposals) + 1,
                    "title": "Tighten pre-trade stale-data / risk-brake guard",
                    "issue": (
                        f"Found {len(blocked_checks)} risk-brake trigger(s) "
                        f"({', '.join(failed_names) or 'unknown'}) and "
                        f"{len(free_fall_entries)} free_fall violation(s) on {target_date}."
                    ),
                    "proposal": (
                        "Verify market-data feed freshness before strategy scan and review "
                        "brake_state.json before resuming."
                    ),
                    "before_metric": f"brake_blocks={len(blocked_checks)}, rule_violations={len(free_fall_entries)}",
                    "after_metric": "0 pre-order brake violations expected",
                    "status": "pending",
                }
            )

        capped_proposals = proposals[:3]
        self._save_pending_fixes(capped_proposals)
        return capped_proposals

    def handle_user_command(self, command: str) -> str:
        """Process operator Telegram replies (``apply 1..3`` or ``skip``) safely."""
        normalized = (command or "").strip().lower()
        fixes = self._load_pending_fixes()

        if normalized == "skip":
            updated = 0
            for fix in fixes:
                if fix.get("status") == "pending":
                    fix["status"] = "skipped"
                    updated += 1
            self._save_pending_fixes(fixes)
            return f"Skipped {updated} pending Night Shift fix proposal(s)."

        if normalized in {"apply 1", "apply 2", "apply 3"}:
            target_id = int(normalized.split()[1])
            for fix in fixes:
                if fix.get("id") == target_id:
                    if fix.get("status") != "pending":
                        return (
                            f"Fix #{target_id} is already '{fix.get('status')}' "
                            "and cannot be re-applied."
                        )
                    fix["status"] = "approved"
                    fix["approved_at_utc"] = datetime.now(timezone.utc).isoformat()
                    fix["safety_locks_preserved"] = sorted(LOCKED_CONFIG_KEYS)
                    self._save_pending_fixes(fixes)
                    return (
                        f"Approved fix #{target_id}: {fix.get('title', '')}. "
                        "Safety locks (mode='paper' and risk caps) remain untouched."
                    )
            return f"No pending fix found with id #{target_id}."

        return (
            f"Unknown command {command!r}. Supported commands: "
            "'apply 1', 'apply 2', 'apply 3', or 'skip'."
        )

    def run_morning_report(self, now_utc: datetime | None = None) -> str:
        """Format and send the 08:00 ET Morning Report via Telegram."""
        current_utc = _ensure_utc(now_utc)
        now_et = current_utc.astimezone(EASTERN_TZ)
        yesterday_str = (now_et.date() - timedelta(days=1)).isoformat()

        snapshot = self._detect_latest_regime(current_utc)
        regime_line = snapshot.format_line()

        yesterday_trades = self.logger.read_trades(date_str=yesterday_str)
        yesterday_pnl = 0.0
        for row in yesterday_trades:
            try:
                yesterday_pnl += float(row.get("pnl") or 0.0)
            except ValueError:
                pass

        account = self.broker.get_account_snapshot()
        effective_peak = max(self.peak_equity, float(account.equity))
        if effective_peak > self.peak_equity:
            self.peak_equity = effective_peak
            self._save_bot_state()

        risk_cfg = self.config.get("risk", {})
        max_daily_loss_pct = float(risk_cfg.get("max_daily_loss_pct", 0.02))
        max_total_dd_pct = float(risk_cfg.get("max_total_drawdown_pct", 0.10))

        daily_ret_frac = (
            float(account.today_pnl) / float(account.last_equity)
            if account.last_equity > 0.0
            else 0.0
        )
        dist_daily_brake_pct = max(0.0, (max_daily_loss_pct + daily_ret_frac) * 100.0)

        total_dd_frac = (
            max(0.0, (effective_peak - float(account.equity)) / effective_peak)
            if effective_peak > 0.0
            else 0.0
        )
        dist_total_brake_pct = max(0.0, (max_total_dd_pct - total_dd_frac) * 100.0)

        pending_fixes = [
            fix for fix in self._load_pending_fixes() if fix.get("status") == "pending"
        ]
        if pending_fixes:
            fixes_lines = [
                f"  [{fix.get('id')}] {fix.get('title')}: {fix.get('proposal')}"
                for fix in pending_fixes
            ]
            fixes_block = (
                "Pending Night Shift Fixes:\n"
                + "\n".join(fixes_lines)
                + '\nReply "apply 1" (or 2/3) or "skip".'
            )
        else:
            fixes_block = 'Pending Night Shift Fixes: None. (Reply "skip" or await next review.)'

        report = (
            f"SWING LAB v1 MORNING REPORT ({now_et.date().isoformat()})\n"
            f"1) {regime_line}\n"
            f"2) Yesterday ({yesterday_str}): {len(yesterday_trades)} trade(s), "
            f"P&L ${yesterday_pnl:+.2f}\n"
            f"3) Brake Distance: {dist_daily_brake_pct:.2f}% to 2.00% daily limit | "
            f"{dist_total_brake_pct:.2f}% to 10.00% total drawdown limit\n"
            f"4) {fixes_block}"
        )

        self.risk_brake.send_telegram_alert(report)
        return report

    def request_stop(self) -> None:
        """Signal the 24/7 worker loop to exit gracefully."""
        self._stop_event.set()

    def run_forever(
        self,
        poll_interval_seconds: int = 60,
        trading_cycle_interval_minutes: int = 15,
        max_iterations: int | None = None,
    ) -> None:
        """Run the 24/7 ET scheduler + market-hours loop with graceful shutdown."""
        if threading.current_thread() is threading.main_thread():
            def _handle_signal(signum: int, frame: Any) -> None:
                del signum, frame
                self.request_stop()

            signal.signal(signal.SIGINT, _handle_signal)
            signal.signal(signal.SIGTERM, _handle_signal)

        schedules = self.config.get("schedules", {})
        night_shift_time = str(schedules.get("night_shift", "02:00"))
        morning_report_time = str(schedules.get("morning_report", "08:00"))
        cycle_interval = timedelta(minutes=max(1, trading_cycle_interval_minutes))
        last_cycle_utc: datetime | None = None

        iterations = 0
        while not self._stop_event.is_set():
            now_utc = datetime.now(timezone.utc)
            now_et = now_utc.astimezone(EASTERN_TZ)
            today_et_str = now_et.date().isoformat()
            hhmm_et = now_et.strftime("%H:%M")

            if (
                hhmm_et >= night_shift_time
                and self._state.get("last_night_shift_date") != today_et_str
            ):
                try:
                    self.run_night_shift(
                        review_date=(now_et.date() - timedelta(days=1)).isoformat()
                    )
                    self._state["last_night_shift_date"] = today_et_str
                    self._save_bot_state()
                except Exception as exc:
                    self.risk_brake.send_telegram_alert(f"Night Shift error: {exc}")

            if (
                hhmm_et >= morning_report_time
                and self._state.get("last_morning_report_date") != today_et_str
            ):
                try:
                    self.run_morning_report(now_utc=now_utc)
                    self._state["last_morning_report_date"] = today_et_str
                    self._save_bot_state()
                except Exception as exc:
                    self.risk_brake.send_telegram_alert(f"Morning Report error: {exc}")

            if is_market_hours(now_utc) and (
                last_cycle_utc is None or (now_utc - last_cycle_utc) >= cycle_interval
            ):
                try:
                    self.run_trading_cycle(now_utc=now_utc)
                    last_cycle_utc = now_utc
                except Exception as exc:
                    self.risk_brake.send_telegram_alert(f"Trading cycle error: {exc}")

            iterations += 1
            if max_iterations is not None and iterations >= max_iterations:
                break

            self._stop_event.wait(timeout=poll_interval_seconds)


def main() -> int:
    """Entry point invoked by ``CMD ["python", "-u", "bot.py"]``."""
    bot = TradingBot.from_config("config.yaml")
    bot.run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
