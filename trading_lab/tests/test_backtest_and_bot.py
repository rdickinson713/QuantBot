"""Comprehensive pytest suite for backtest_exam.py and bot.py."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

TRADING_LAB_DIR = Path(__file__).resolve().parents[1]
if str(TRADING_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(TRADING_LAB_DIR))

import backtest_exam  # noqa: E402
from backtest_exam import (  # noqa: E402
    DEFAULT_WINDOWS,
    ExamReport,
    WindowMetrics,
    format_exam_table,
    run_walk_forward_exam,
    simulate_window,
)
from bot import TradingBot  # noqa: E402
from broker import AccountSnapshot, BrokerError, OrderResult, PositionSnapshot  # noqa: E402
from data_feed import BarFeedResult  # noqa: E402
from logger import TradingLogger  # noqa: E402
from risk_brake import PAPER_ALPACA_ENDPOINT, RiskBrake  # noqa: E402


def _build_ohlcv_from_closes(
    dates: pd.DatetimeIndex,
    closes: np.ndarray,
    spread_pct: np.ndarray,
) -> pd.DataFrame:
    """Construct a deterministic OHLCV DataFrame from closes and daily spread %."""
    opens = np.roll(closes, 1)
    opens[0] = closes[0] * 0.999
    highs = np.maximum(opens, closes) * (1.0 + spread_pct * 0.6)
    lows = np.minimum(opens, closes) * (1.0 - spread_pct * 0.6)
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(len(closes), 2_000_000.0),
        },
        index=dates,
    )


def _make_multiyear_market_data() -> dict[str, pd.DataFrame]:
    """Create 2019-2026 deterministic daily OHLCV bars incl. a 2022 bear market crash."""
    dates = pd.bdate_range("2019-01-02", "2026-12-31", tz="UTC")
    n = len(dates)

    spy_closes = np.empty(n, dtype=float)
    spy_spreads = np.empty(n, dtype=float)
    aapl_closes = np.empty(n, dtype=float)
    aapl_spreads = np.empty(n, dtype=float)

    spy_price = 250.0
    aapl_price = 100.0

    for i, ts in enumerate(dates):
        year = ts.year
        if year == 2019:
            # Warmup uptrend
            spy_price *= 1.0007
            spy_spreads[i] = 0.006
            aapl_price *= 1.0009 + (0.004 if i % 15 == 0 else 0.0)
            aapl_spreads[i] = 0.008
        elif year in (2020, 2021):
            # Calm bull trend with periodic pullbacks and 20-bar breakouts
            cycle = 0.005 if (i % 25 < 18) else -0.008
            spy_price *= 1.0006
            spy_spreads[i] = 0.006
            aapl_price *= 1.0 + cycle
            aapl_spreads[i] = 0.009
        elif year == 2022:
            # Sharp bear market crash (>25% drawdown, high ATR -> free_fall)
            spy_price *= 0.9985
            spy_spreads[i] = 0.032
            aapl_price *= 0.9982
            aapl_spreads[i] = 0.035
        else:
            # 2023-2026 recovery & steady uptrend with breakouts
            cycle = 0.0045 if (i % 25 < 18) else -0.006
            spy_price *= 1.0005
            spy_spreads[i] = 0.007
            aapl_price *= 1.0 + cycle
            aapl_spreads[i] = 0.009

        spy_closes[i] = spy_price
        aapl_closes[i] = aapl_price

    return {
        "SPY": _build_ohlcv_from_closes(dates, spy_closes, spy_spreads),
        "AAPL": _build_ohlcv_from_closes(dates, aapl_closes, aapl_spreads),
    }


def _make_hourly_calm_breakout_df(
    end_utc: datetime,
    bars: int = 40,
    base_price: float = 100.0,
    breakout: bool = True,
) -> pd.DataFrame:
    """Create 1H bars where the final bar breaks above the prior 20-bar high."""
    index = pd.date_range(
        end=end_utc,
        periods=bars,
        freq="1h",
        tz="UTC",
    )
    rows = []
    for i in range(bars):
        if i < bars - 1:
            close = base_price + (i % 5) * 0.1
            high = close + 0.4
            low = close - 0.4
            open_p = close - 0.1
        else:
            close = base_price + (3.5 if breakout else 0.0)
            high = close + 0.3
            low = close - 0.3
            open_p = close - 0.5
        rows.append(
            {
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "volume": 500_000.0,
            }
        )
    return pd.DataFrame(rows, index=index)


def _make_daily_calm_spy_df(end_utc: datetime, bars: int = 240) -> pd.DataFrame:
    """Create 240 daily SPY bars that firmly classify into CALM regime."""
    index = pd.bdate_range(end=end_utc, periods=bars, tz="UTC")
    closes = np.array([400.0 + i * 0.35 for i in range(bars)], dtype=float)
    opens = closes - 0.15
    highs = closes + 0.35
    lows = closes - 0.35
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(bars, 10_000_000.0),
        },
        index=index,
    )


class FakeDataFeed:
    """In-memory data feed returning BarFeedResult for tests."""

    def __init__(self, bars_map: dict[tuple[str, str], pd.DataFrame]) -> None:
        self.bars_map = bars_map
        self.calls: list[tuple[str, str]] = []

    def fetch_bars(
        self,
        symbol: str,
        timeframe: str = "1Day",
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> BarFeedResult:
        del start, end, limit
        self.calls.append((symbol, timeframe))
        df = self.bars_map[(symbol, timeframe)]
        return BarFeedResult(
            symbol=symbol,
            timeframe=timeframe,
            df=df,
            fetched_at=df.index[-1].to_pydatetime(),
            latest_bar_timestamp=df.index[-1].to_pydatetime(),
            source="mock",
        )


class FakeBroker:
    """In-memory mock broker tracking orders, positions, and trailing stop updates."""

    def __init__(
        self,
        account: AccountSnapshot | None = None,
        positions: list[PositionSnapshot] | None = None,
    ) -> None:
        self.account = account or AccountSnapshot(
            equity=10000.0,
            cash=10000.0,
            last_equity=10000.0,
            today_pnl=0.0,
            buying_power=20000.0,
        )
        self.positions = list(positions or [])
        self.submitted_orders: list[dict] = []
        self.closed_symbols: list[str] = []
        self.updated_stops: list[tuple[str, float]] = []
        self.cancelled_entries = 0

    def get_account_snapshot(self) -> AccountSnapshot:
        return self.account

    def get_open_positions(self) -> list[PositionSnapshot]:
        return list(self.positions)

    def submit_bracket_entry(
        self,
        symbol: str,
        qty: int,
        stop_price: float,
        take_profit_price: float | None = None,
    ) -> OrderResult:
        order_id = f"ord-{len(self.submitted_orders) + 1}"
        self.submitted_orders.append(
            {
                "order_id": order_id,
                "symbol": symbol,
                "qty": qty,
                "stop_price": stop_price,
                "take_profit_price": take_profit_price,
            }
        )
        return OrderResult(
            order_id=order_id,
            symbol=symbol,
            qty=qty,
            side="buy",
            status="accepted",
            stop_attached=True,
            stop_price=stop_price,
        )

    def close_position(self, symbol: str) -> bool:
        self.closed_symbols.append(symbol)
        self.positions = [p for p in self.positions if p.symbol != symbol]
        return True

    def update_trailing_stop(self, symbol: str, new_stop_price: float) -> bool:
        self.updated_stops.append((symbol, new_stop_price))
        return True

    def cancel_open_entry_orders(self) -> int:
        self.cancelled_entries += 1
        return 0


def _base_config() -> dict:
    return {
        "mode": "paper",
        "universe": ["AAPL", "MSFT"],
        "exclusions": [],
        "timeframes": {"regime": "1Day", "entry": "1Hour"},
        "holding_period": {"min_trading_days": 2, "max_trading_days": 14},
        "broker": {
            "name": "alpaca",
            "endpoint": PAPER_ALPACA_ENDPOINT,
            "paper": True,
        },
        "capital": {"starting_usd": 10000.0},
        "risk": {
            "max_risk_per_trade_pct": 0.005,
            "max_daily_loss_pct": 0.02,
            "max_total_drawdown_pct": 0.10,
            "max_open_positions": 4,
            "data_freshness_max_age_minutes": 15,
        },
        "regime": {
            "benchmark_symbol": "SPY",
            "confirmation_bars": 3,
            "sma_fast": 50,
            "sma_slow": 200,
            "atr_period": 14,
            "adx_period": 14,
        },
        "schedules": {
            "night_shift": "02:00",
            "morning_report": "08:00",
            "timezone": "America/New_York",
        },
    }


# ==============================================================================
# 1. Tests for backtest_exam.py
# ==============================================================================


def test_walk_forward_exam_passes_and_renders_comparison_table() -> None:
    """Multi-year fixture including 2022 bear market produces Pass/Fail table & metrics."""
    market_data = _make_multiyear_market_data()
    config = _base_config()
    config["universe"] = ["SPY", "AAPL"]

    report = run_walk_forward_exam(
        daily_bars=market_data,
        windows=DEFAULT_WINDOWS,
        config=config,
    )

    assert isinstance(report, ExamReport)
    assert len(report.windows) == 4
    assert report.passed is True, f"Expected exam pass, got failures: {report.failure_reasons}"
    assert report.failure_reasons == []

    bear_window = next(w for w in report.windows if "2022" in w.window_name)
    assert bear_window.passed is True
    assert bear_window.bot_max_dd_pct <= 10.0
    assert bear_window.bot_max_dd_pct < bear_window.bh_max_dd_pct
    assert bear_window.bot_return_pct > bear_window.bh_return_pct

    # Verify table formatting includes all expected metrics and windows
    assert "2020-2021 (Tune)" in report.table_text
    assert "2022 (Bear - Required)" in report.table_text
    assert "Bot Ret" in report.table_text
    assert "B&H Ret" in report.table_text
    assert "Bot DD" in report.table_text
    assert "Bot Shrp" in report.table_text
    assert "Bot Calm" in report.table_text
    assert "PASS" in report.table_text

    # Confirm actual trading occurred in bull windows
    tune_window = report.windows[0]
    assert tune_window.num_trades > 0


def test_slippage_and_fees_reduce_net_return() -> None:
    """$0.02/share slippage + fees strictly reduce net return vs. zero-cost runs."""
    market_data = _make_multiyear_market_data()

    zero_cost = simulate_window(
        window_name="2020-2021 (Tune)",
        start_date="2020-01-01",
        end_date="2021-12-31",
        daily_bars=market_data,
        slippage_per_share=0.0,
        fee_per_share=0.0,
    )
    with_costs = simulate_window(
        window_name="2020-2021 (Tune)",
        start_date="2020-01-01",
        end_date="2021-12-31",
        daily_bars=market_data,
        slippage_per_share=0.02,
        fee_per_share=0.0005,
    )

    assert with_costs.num_trades > 0
    assert with_costs.bot_return_pct < zero_cost.bot_return_pct


def test_failing_exam_sets_passed_false_and_failure_reasons(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Failing 2022 bear market or >10% drawdown fails exam and CLI exits 1."""
    # Construct a market where 2022 is actually a gentle uptrend for SPY while bot sits idle or loses
    dates = pd.bdate_range("2021-01-04", "2022-12-30", tz="UTC")
    n = len(dates)
    spy_closes = np.array([300.0 + i * 0.4 for i in range(n)], dtype=float)
    spy_spreads = np.full(n, 0.005)
    # Asset drops steadily so any entry loses money while SPY climbs
    loser_closes = np.array([200.0 - i * 0.2 for i in range(n)], dtype=float)
    loser_spreads = np.full(n, 0.01)

    bars = {
        "SPY": _build_ohlcv_from_closes(dates, spy_closes, spy_spreads),
        "BAD": _build_ohlcv_from_closes(dates, loser_closes, loser_spreads),
    }

    report = run_walk_forward_exam(
        daily_bars=bars,
        windows=[("2022 (Bear - Required)", "2022-01-01", "2022-12-31")],
        config=_base_config(),
    )

    assert report.passed is False
    assert len(report.failure_reasons) >= 1
    assert any("2022" in reason for reason in report.failure_reasons)
    assert "FAIL" in report.table_text

    # Verify CLI refuses to trade and returns exit code 1
    monkeypatch.setattr(backtest_exam, "load_exam_data", lambda **kwargs: bars)
    monkeypatch.setattr(backtest_exam, "DEFAULT_WINDOWS", [("2022 (Bear - Required)", "2022-01-01", "2022-12-31")])
    exit_code = backtest_exam.main(TRADING_LAB_DIR / "config.yaml")
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "REFUSING TO TRADE" in captured.out


def test_format_exam_table_standalone() -> None:
    """format_exam_table renders both PASS and FAIL rows cleanly."""
    table = format_exam_table(
        [
            WindowMetrics(
                window_name="2022 (Bear - Required)",
                bot_return_pct=2.5,
                bh_return_pct=-18.0,
                bot_max_dd_pct=4.0,
                bh_max_dd_pct=24.0,
                bot_sharpe=0.8,
                bh_sharpe=-0.9,
                bot_calmar=0.625,
                bh_calmar=-0.75,
                num_trades=12,
                passed=True,
                failure_reason="",
            )
        ]
    )
    assert "2022 (Bear - Required)" in table
    assert "+2.50%" in table
    assert "-18.00%" in table
    assert "PASS" in table


# ==============================================================================
# 2. Tests for bot.py
# ==============================================================================


def test_bot_refuses_non_paper_mode_or_endpoint(tmp_path: Path) -> None:
    """Hard safety lock blocks live mode or non-paper broker endpoints."""
    feed = FakeDataFeed({})
    broker = FakeBroker()

    live_cfg = _base_config()
    live_cfg["mode"] = "live"
    with pytest.raises(BrokerError, match="mode=='paper'"):
        TradingBot(config=live_cfg, data_feed=feed, broker=broker, data_dir=tmp_path)

    bad_endpoint_cfg = _base_config()
    bad_endpoint_cfg["broker"]["endpoint"] = "https://api.alpaca.markets"
    with pytest.raises(BrokerError, match="paper-api.alpaca.markets"):
        TradingBot(config=bad_endpoint_cfg, data_feed=feed, broker=broker, data_dir=tmp_path)

    # Also verify from_config rejects a tampered YAML before touching Alpaca API
    bad_yaml = tmp_path / "bad_config.yaml"
    bad_yaml.write_text("mode: live\nbroker:\n  endpoint: https://api.alpaca.markets\n", encoding="utf-8")
    with pytest.raises(BrokerError):
        TradingBot.from_config(bad_yaml)


def test_run_trading_cycle_full_flow_submits_and_logs(tmp_path: Path) -> None:
    """Full cycle detects CALM, passes RiskBrake, submits bracket order, and logs CSVs."""
    now_utc = datetime(2026, 6, 15, 15, 0, tzinfo=timezone.utc)  # 11:00 ET (market hours)

    spy_daily = _make_daily_calm_spy_df(now_utc, bars=240)
    aapl_daily = _make_daily_calm_spy_df(now_utc, bars=240)
    aapl_hourly = _make_hourly_calm_breakout_df(now_utc - timedelta(minutes=2), bars=40, breakout=True)
    msft_daily = _make_daily_calm_spy_df(now_utc, bars=240)
    msft_hourly = _make_hourly_calm_breakout_df(now_utc - timedelta(minutes=2), bars=40, breakout=False)

    feed = FakeDataFeed(
        {
            ("SPY", "1Day"): spy_daily,
            ("AAPL", "1Day"): aapl_daily,
            ("AAPL", "1Hour"): aapl_hourly,
            ("MSFT", "1Day"): msft_daily,
            ("MSFT", "1Hour"): msft_hourly,
        }
    )
    broker = FakeBroker(
        account=AccountSnapshot(
            equity=10500.0,
            cash=10500.0,
            last_equity=10000.0,
            today_pnl=500.0,
            buying_power=21000.0,
        )
    )
    logger = TradingLogger(data_dir=tmp_path)
    sent_alerts: list[str] = []
    brake = RiskBrake(
        data_dir=tmp_path,
        cancel_entries_fn=broker.cancel_open_entry_orders,
        telegram_sender=lambda msg: sent_alerts.append(msg) or True,
    )

    bot = TradingBot(
        config=_base_config(),
        data_feed=feed,
        broker=broker,
        risk_brake=brake,
        logger=logger,
        data_dir=tmp_path,
    )

    result = bot.run_trading_cycle(now_utc=now_utc)

    assert result["status"] == "OK"
    assert result["regime"] == "calm"
    assert result["entries"] == ["AAPL"]
    assert len(broker.submitted_orders) == 1
    assert broker.submitted_orders[0]["symbol"] == "AAPL"
    assert broker.submitted_orders[0]["qty"] > 0

    # Verify audit CSVs written
    assert len(logger.read_regimes()) == 1
    assert logger.read_regimes()[0]["active_regime"] == "calm"
    assert len(logger.read_brake_checks()) == 1
    assert logger.read_brake_checks()[0]["allowed"] == "True"
    assert len(logger.read_trades()) == 1
    assert logger.read_trades()[0]["symbol"] == "AAPL"
    assert logger.read_trades()[0]["side"] == "buy"

    # Verify peak_equity persisted to bot_state.json
    saved_state = json.loads((tmp_path / "bot_state.json").read_text(encoding="utf-8"))
    assert saved_state["peak_equity"] == 10500.0

    # Verify instant BUY Telegram notification was dispatched
    assert len(sent_alerts) == 1
    assert "[PAPER] BUY AAPL" in sent_alerts[0]
    assert "Stop:" in sent_alerts[0]
    assert "Risk:" in sent_alerts[0]


def test_run_trading_cycle_sends_sell_telegram_notification(tmp_path: Path) -> None:
    """Closing a position sends an instant [PAPER] SELL Telegram notification."""
    from broker import PositionSnapshot

    now_utc = datetime(2026, 6, 15, 15, 0, tzinfo=timezone.utc)
    spy_daily = _make_daily_calm_spy_df(now_utc, bars=240)
    # Hourly bar dropping below the existing trailing stop to trigger EXIT
    aapl_hourly = _make_hourly_calm_breakout_df(now_utc - timedelta(minutes=2), bars=40, breakout=False)
    aapl_hourly.iloc[-1, aapl_hourly.columns.get_loc("low")] = 90.0
    aapl_hourly.iloc[-1, aapl_hourly.columns.get_loc("close")] = 91.0

    feed = FakeDataFeed(
        {
            ("SPY", "1Day"): spy_daily,
            ("AAPL", "1Hour"): aapl_hourly,
            ("AAPL", "1Day"): spy_daily,
            ("MSFT", "1Hour"): _make_hourly_calm_breakout_df(now_utc - timedelta(minutes=2), bars=40, breakout=False),
            ("MSFT", "1Day"): spy_daily,
        }
    )
    broker = FakeBroker(
        positions=[
            PositionSnapshot(
                symbol="AAPL",
                qty=10,
                avg_entry_price=100.0,
                current_price=91.0,
                unrealized_pl=-90.0,
            )
        ]
    )
    logger = TradingLogger(data_dir=tmp_path)
    sent_alerts: list[str] = []
    brake = RiskBrake(
        data_dir=tmp_path,
        cancel_entries_fn=broker.cancel_open_entry_orders,
        telegram_sender=lambda msg: sent_alerts.append(msg) or True,
    )
    bot = TradingBot(
        config=_base_config(),
        data_feed=feed,
        broker=broker,
        risk_brake=brake,
        logger=logger,
        data_dir=tmp_path,
    )
    bot._state["positions"]["AAPL"] = {
        "entry_price": 100.0,
        "highest_high": 105.0,
        "stop_price": 95.0,
        "entry_date": "2026-06-10",
        "regime": "calm",
    }

    result = bot.run_trading_cycle(now_utc=now_utc)

    assert result["exits"] == ["AAPL"]
    assert any("[PAPER] SELL AAPL" in msg and "P&L: $-90.00" in msg for msg in sent_alerts)


def test_run_trading_cycle_halts_cleanly_when_brake_paused(tmp_path: Path) -> None:
    """When RiskBrake is PAUSED, run_trading_cycle skips fetching and returns PAUSED."""
    feed = FakeDataFeed({})
    broker = FakeBroker()
    brake = RiskBrake(data_dir=tmp_path)
    brake.save_state(
        {
            "status": "PAUSED",
            "paused": True,
            "manual_reset_required": True,
            "failed_checks": ["total_drawdown"],
            "reasons": ["Drawdown >= 10%"],
        }
    )

    bot = TradingBot(
        config=_base_config(),
        data_feed=feed,
        broker=broker,
        risk_brake=brake,
        data_dir=tmp_path,
    )

    result = bot.run_trading_cycle(now_utc=datetime(2026, 6, 15, 15, 0, tzinfo=timezone.utc))
    assert result["status"] == "PAUSED"
    assert feed.calls == []
    assert broker.submitted_orders == []


def test_night_shift_proposes_fixes_without_auto_applying_and_handles_commands(tmp_path: Path) -> None:
    """Night shift generates up to 3 pending fixes; apply/skip update status safely."""
    logger = TradingLogger(data_dir=tmp_path)
    review_date = "2026-06-14"
    ts1 = f"{review_date}T14:00:00+00:00"
    ts2 = f"{review_date}T15:00:00+00:00"
    ts3 = f"{review_date}T16:00:00+00:00"

    # (a) Whipsaw regimes
    logger.log_regime(review_date, "calm", "nervous", "calm", 1, "flicker 1", "REGIME: nervous", timestamp_utc=ts1)
    logger.log_regime(review_date, "ranging", "calm", "ranging", 1, "flicker 2", "REGIME: calm", timestamp_utc=ts2)
    logger.log_regime(review_date, "calm", "ranging", "calm", 1, "flicker 3", "REGIME: ranging", timestamp_utc=ts3)

    # (b) Stop-out loss
    logger.log_trade("AAPL", "sell", 10, 98.0, stop_price=98.0, regime="calm", pnl=-45.0, notes="CALM trailing stop triggered", timestamp_utc=ts2)

    # (c) Risk brake trigger
    logger.log_brake_check("MSFT", allowed=False, failed_checks=["data_fresh"], paused=True, manual_reset_required=False, reasons=["Stale data"], timestamp_utc=ts3)

    cfg = _base_config()
    original_conf = cfg["regime"]["confirmation_bars"]

    bot = TradingBot(
        config=cfg,
        data_feed=FakeDataFeed({}),
        broker=FakeBroker(),
        logger=logger,
        data_dir=tmp_path,
    )

    proposals = bot.run_night_shift(review_date=review_date)
    assert 1 <= len(proposals) <= 3
    assert len(proposals) == 3
    assert all(p["status"] == "pending" for p in proposals)
    assert [p["id"] for p in proposals] == [1, 2, 3]

    # Never auto-applied: live config remains unchanged
    assert bot.config["regime"]["confirmation_bars"] == original_conf
    assert bot.config["mode"] == "paper"

    # Persisted to pending_fixes.json
    pending_file = tmp_path / "pending_fixes.json"
    assert pending_file.exists()
    persisted = json.loads(pending_file.read_text(encoding="utf-8"))
    assert len(persisted) == 3
    assert all(p["status"] == "pending" for p in persisted)

    # apply 1 approves #1 without unlocking safety parameters
    apply_resp = bot.handle_user_command("apply 1")
    assert "Approved fix #1" in apply_resp
    assert bot.config["mode"] == "paper"
    assert bot.config["risk"]["max_risk_per_trade_pct"] == 0.005

    after_apply = json.loads(pending_file.read_text(encoding="utf-8"))
    assert after_apply[0]["status"] == "approved"
    assert after_apply[1]["status"] == "pending"
    assert after_apply[2]["status"] == "pending"

    # skip marks remaining pending fixes as skipped
    skip_resp = bot.handle_user_command("skip")
    assert "Skipped 2" in skip_resp
    after_skip = json.loads(pending_file.read_text(encoding="utf-8"))
    assert after_skip[0]["status"] == "approved"
    assert after_skip[1]["status"] == "skipped"
    assert after_skip[2]["status"] == "skipped"

    # Unknown command rejected cleanly
    unknown_resp = bot.handle_user_command("go live now")
    assert "Unknown command" in unknown_resp


def test_morning_report_formats_and_dispatches_via_telegram(tmp_path: Path) -> None:
    """Morning report includes regime, yesterday P&L, brake distances, and pending fixes."""
    now_utc = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)  # 08:00 ET
    yesterday_str = "2026-06-14"

    spy_daily = _make_daily_calm_spy_df(now_utc, bars=240)
    feed = FakeDataFeed({("SPY", "1Day"): spy_daily})

    # Equity 9700 vs peak 10000 -> 3.00% total drawdown (7.00% left to 10.00% limit)
    # Today pnl -50 vs last_equity 9750 -> ~0.51% daily loss (~1.49% left to 2.00% limit)
    broker = FakeBroker(
        account=AccountSnapshot(
            equity=9700.0,
            cash=9700.0,
            last_equity=9750.0,
            today_pnl=-50.0,
            buying_power=19400.0,
        )
    )
    logger = TradingLogger(data_dir=tmp_path)
    logger.log_trade(
        symbol="AAPL",
        side="sell",
        qty=5,
        price=150.0,
        stop_price=145.0,
        regime="calm",
        pnl=75.50,
        notes="Trailing stop exit",
        timestamp_utc=f"{yesterday_str}T18:00:00+00:00",
    )

    telegram_messages: list[str] = []
    brake = RiskBrake(
        data_dir=tmp_path,
        telegram_sender=lambda msg: telegram_messages.append(msg) or True,
    )

    bot = TradingBot(
        config=_base_config(),
        data_feed=feed,
        broker=broker,
        risk_brake=brake,
        logger=logger,
        data_dir=tmp_path,
    )
    bot.peak_equity = 10000.0
    bot._save_pending_fixes(
        [
            {
                "id": 1,
                "title": "Widen stop buffer",
                "issue": "Tight stop",
                "proposal": "Raise ATR stop by 0.25x",
                "before_metric": "1 stop-out",
                "after_metric": "Fewer stop-outs",
                "status": "pending",
            }
        ]
    )

    report = bot.run_morning_report(now_utc=now_utc)

    assert len(telegram_messages) == 1
    assert telegram_messages[0] == report
    assert "REGIME: calm | WHY:" in report
    assert "STREAK:" in report
    assert "1 trade(s), P&L $+75.50" in report
    assert "1.49% to 2.00% daily limit" in report
    assert "7.00% to 10.00% total drawdown limit" in report
    assert "[1] Widen stop buffer" in report
    assert 'Reply "apply 1"' in report
