"""Pytest suite for RiskBrake, pre-order safety checks, brake drills, and sizing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import sys

import pytest

TRADING_LAB_DIR = Path(__file__).resolve().parent.parent
if str(TRADING_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(TRADING_LAB_DIR))

from risk_brake import (  # noqa: E402
    PAPER_ALPACA_ENDPOINT,
    BrakeCheckResult,
    OrderRiskRequest,
    RiskBrake,
    calculate_position_size,
)


def _make_valid_request(**overrides: object) -> OrderRiskRequest:
    """Build a valid baseline paper-order risk request for tests."""
    now = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)  # 10:00 AM ET (market hours)
    defaults: dict[str, object] = {
        "symbol": "SPY",
        "shares": 50,
        "entry_price": 100.0,
        "stop_price": 99.0,
        "stop_attached": True,
        "current_equity": 10000.0,
        "peak_equity": 10000.0,
        "start_of_day_equity": 10000.0,
        "today_pnl": 0.0,
        "latest_data_timestamp": now - timedelta(minutes=5),
        "mode": "paper",
        "broker_endpoint": PAPER_ALPACA_ENDPOINT,
        "now_utc": now,
        "enforce_market_hours_freshness": False,
    }
    defaults.update(overrides)
    return OrderRiskRequest(**defaults)  # type: ignore[arg-type]


def test_happy_path_all_six_checks_pass(tmp_path: Path) -> None:
    cancel_calls = 0
    sent_alerts: list[str] = []

    def cancel_fn() -> int:
        nonlocal cancel_calls
        cancel_calls += 1
        return 0

    def alert_fn(msg: str) -> bool:
        sent_alerts.append(msg)
        return True

    brake = RiskBrake(
        data_dir=tmp_path,
        cancel_entries_fn=cancel_fn,
        telegram_sender=alert_fn,
    )
    request = _make_valid_request(broker_endpoint=f"{PAPER_ALPACA_ENDPOINT}/")
    result: BrakeCheckResult = brake.check_order(request)

    assert result.allowed is True
    assert result.paused is False
    assert result.manual_reset_required is False
    assert result.failed_checks == []
    assert result.reasons == []
    assert all(result.checks.values())
    assert len(result.checks) == 6
    assert result.cancelled_entry_orders is False
    assert result.telegram_sent is False
    assert cancel_calls == 0
    assert sent_alerts == []
    assert not (tmp_path / "brake_state.json").exists()
    assert brake.is_paused() is False


def test_brake_drill_1_daily_loss_2_1_percent_pauses_and_blocks(tmp_path: Path) -> None:
    cancel_calls = 0
    sent_alerts: list[str] = []

    def cancel_fn() -> int:
        nonlocal cancel_calls
        cancel_calls += 1
        return 2

    def alert_fn(msg: str) -> bool:
        sent_alerts.append(msg)
        return True

    brake = RiskBrake(
        data_dir=tmp_path,
        cancel_entries_fn=cancel_fn,
        telegram_sender=alert_fn,
    )

    # 2.1% daily loss (-$210 on $10,000 start-of-day equity)
    bad_request = _make_valid_request(start_of_day_equity=10000.0, today_pnl=-210.0)
    result = brake.check_order(bad_request)

    assert result.allowed is False
    assert result.paused is True
    assert result.checks["today_loss"] is False
    assert "today_loss" in result.failed_checks
    assert result.manual_reset_required is False
    assert result.cancelled_entry_orders is True
    assert result.telegram_sent is True
    assert cancel_calls == 1
    assert len(sent_alerts) == 1
    assert "today_loss" in sent_alerts[0]

    state_file = tmp_path / "brake_state.json"
    assert state_file.exists()
    persisted = json.loads(state_file.read_text(encoding="utf-8"))
    assert persisted["status"] == "PAUSED"
    assert persisted["paused"] is True

    # Reloaded RiskBrake instance must stay paused and block subsequent valid orders.
    reloaded_brake = RiskBrake(
        data_dir=tmp_path,
        cancel_entries_fn=cancel_fn,
        telegram_sender=alert_fn,
    )
    assert reloaded_brake.is_paused() is True
    followup = reloaded_brake.check_order(_make_valid_request())
    assert followup.allowed is False
    assert followup.paused is True
    assert followup.reasons == ["Bot is already PAUSED in brake_state.json"]
    assert cancel_calls == 1  # Not re-called when already paused
    assert len(sent_alerts) == 1


def test_exact_2_0_percent_daily_loss_fails_strict_check(tmp_path: Path) -> None:
    brake = RiskBrake(data_dir=tmp_path)
    result = brake.check_order(_make_valid_request(start_of_day_equity=10000.0, today_pnl=-200.0))

    assert result.allowed is False
    assert result.checks["today_loss"] is False
    assert brake.is_paused() is True


def test_brake_drill_2_stale_timestamp_20_min_old_pauses_and_alerts(tmp_path: Path) -> None:
    cancel_calls = 0
    sent_alerts: list[str] = []

    def cancel_fn() -> int:
        nonlocal cancel_calls
        cancel_calls += 1
        return 1

    def alert_fn(msg: str) -> bool:
        sent_alerts.append(msg)
        return True

    brake = RiskBrake(
        data_dir=tmp_path,
        cancel_entries_fn=cancel_fn,
        telegram_sender=alert_fn,
    )
    now = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)
    stale_request = _make_valid_request(
        now_utc=now,
        latest_data_timestamp=now - timedelta(minutes=20),
    )
    result = brake.check_order(stale_request)

    assert result.allowed is False
    assert result.paused is True
    assert result.checks["data_fresh"] is False
    assert "data_fresh" in result.failed_checks
    assert result.cancelled_entry_orders is True
    assert result.telegram_sent is True
    assert cancel_calls == 1
    assert len(sent_alerts) == 1
    assert "data_fresh" in sent_alerts[0]

    persisted = json.loads((tmp_path / "brake_state.json").read_text(encoding="utf-8"))
    assert persisted["status"] == "PAUSED"
    assert persisted["paused"] is True


def test_data_freshness_market_hours_toggle(tmp_path: Path) -> None:
    brake = RiskBrake(data_dir=tmp_path)
    # 22:00 UTC on Monday = 17:00 ET (outside regular US market hours)
    after_hours = datetime(2026, 12, 21, 22, 0, tzinfo=timezone.utc)
    req_after_hours = _make_valid_request(
        now_utc=after_hours,
        latest_data_timestamp=after_hours - timedelta(minutes=45),
        enforce_market_hours_freshness=True,
    )
    assert brake.check_order(req_after_hours).allowed is True

    # 15:00 UTC on Monday = 10:00 ET (inside regular US market hours) -> 15 min old fails (< 15)
    market_hours = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)
    req_boundary = _make_valid_request(
        now_utc=market_hours,
        latest_data_timestamp=market_hours - timedelta(minutes=15),
        enforce_market_hours_freshness=True,
    )
    result = brake.check_order(req_boundary)
    assert result.allowed is False
    assert result.checks["data_fresh"] is False


def test_total_drawdown_10_percent_requires_manual_reset(tmp_path: Path) -> None:
    brake = RiskBrake(data_dir=tmp_path)
    drawdown_req = _make_valid_request(peak_equity=10000.0, current_equity=9000.0)
    result = brake.check_order(drawdown_req)

    assert result.allowed is False
    assert result.paused is True
    assert result.checks["total_drawdown"] is False
    assert result.manual_reset_required is True

    with pytest.raises(PermissionError):
        brake.reset_pause(manual_confirmation=False)
    assert brake.is_paused() is True

    brake.reset_pause(manual_confirmation=True)
    assert brake.is_paused() is False

    # Valid order succeeds once manually reset.
    recovered_req = _make_valid_request(peak_equity=10000.0, current_equity=9500.0, shares=45)
    assert brake.check_order(recovered_req).allowed is True


def test_trade_risk_over_half_percent_and_invalid_geometry_fail(tmp_path: Path) -> None:
    brake = RiskBrake(data_dir=tmp_path)
    # 60 shares * $1.00 stop distance = $60 > $50 (0.50% of $10,000)
    over_risk = _make_valid_request(shares=60, entry_price=100.0, stop_price=99.0)
    result = brake.check_order(over_risk)
    assert result.allowed is False
    assert result.checks["trade_risk"] is False

    brake.reset_pause(manual_confirmation=True)
    # Exact $50 boundary with decimal prices passes
    exact_boundary = _make_valid_request(shares=50, entry_price=100.10, stop_price=99.10)
    assert brake.check_order(exact_boundary).allowed is True

    # Invalid stop >= entry fails
    bad_stop = _make_valid_request(shares=10, entry_price=100.0, stop_price=100.0)
    assert brake.check_order(bad_stop).checks["trade_risk"] is False

    brake.reset_pause(manual_confirmation=True)
    # Invalid shares <= 0 fails
    bad_shares = _make_valid_request(shares=0, entry_price=100.0, stop_price=99.0)
    assert brake.check_order(bad_shares).checks["trade_risk"] is False


def test_stop_not_attached_fails(tmp_path: Path) -> None:
    brake = RiskBrake(data_dir=tmp_path)
    result = brake.check_order(_make_valid_request(stop_attached=False))

    assert result.allowed is False
    assert result.checks["stop_attached"] is False
    assert "stop_attached" in result.failed_checks


def test_live_mode_and_wrong_endpoint_fail(tmp_path: Path) -> None:
    brake_live_mode = RiskBrake(data_dir=tmp_path / "live_mode")
    res_mode = brake_live_mode.check_order(_make_valid_request(mode="live"))
    assert res_mode.allowed is False
    assert res_mode.checks["paper_mode"] is False

    brake_live_url = RiskBrake(data_dir=tmp_path / "live_url")
    res_url = brake_live_url.check_order(
        _make_valid_request(broker_endpoint="https://api.alpaca.markets")
    )
    assert res_url.allowed is False
    assert res_url.checks["paper_mode"] is False


def test_calculate_position_size_regime_multipliers() -> None:
    # $10,000 equity, 0.50% max risk = $50 max risk, $1.00 stop distance
    assert calculate_position_size(10000.0, 100.0, 99.0, risk_multiplier=1.0) == 50  # calm/ranging
    assert calculate_position_size(10000.0, 100.0, 99.0, risk_multiplier=0.5) == 25  # nervous
    assert calculate_position_size(10000.0, 100.0, 99.0, risk_multiplier=0.0) == 0   # free_fall

    # Flooring and decimal precision check
    assert calculate_position_size(10000.0, 100.10, 99.10, risk_multiplier=1.0) == 50
    assert calculate_position_size(10000.0, 103.0, 100.0, risk_multiplier=1.0) == 16  # floor(50/3)

    # Invalid inputs safely return 0
    assert calculate_position_size(0.0, 100.0, 99.0) == 0
    assert calculate_position_size(10000.0, 0.0, 0.0) == 0
    assert calculate_position_size(10000.0, 100.0, 100.0) == 0
    assert calculate_position_size(10000.0, 100.0, 101.0) == 0
    assert calculate_position_size(10000.0, 100.0, 99.0, risk_multiplier=-0.5) == 0


def test_telegram_sender_returns_false_when_unconfigured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TELEGRAM_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    brake = RiskBrake(data_dir=tmp_path)
    assert brake.send_telegram_alert("test alert") is False
