"""Unit tests for trading_lab.strategies playbooks and causal indicators."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import sys
from pathlib import Path

import pandas as pd
import pytest

TRADING_LAB_DIR = Path(__file__).resolve().parents[1]
if str(TRADING_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(TRADING_LAB_DIR))

from strategies import (  # noqa: E402
    STRATEGY_REGISTRY,
    TradeSignal,
    calm,
    compute_atr,
    compute_bollinger_bands,
    compute_rsi,
    free_fall,
    nervous,
    ranging,
)


def _make_daily_df(closes: list[float], start: str = "2025-01-02") -> pd.DataFrame:
    """Create a synthetic daily OHLCV DataFrame with a UTC DatetimeIndex."""
    dates = pd.bdate_range(start=start, periods=len(closes), tz="UTC")
    rows = [
        {
            "open": c * 0.998,
            "high": c * 1.005,
            "low": c * 0.995,
            "close": c,
            "volume": 1_000_000.0,
        }
        for c in closes
    ]
    return pd.DataFrame(rows, index=dates)


def _make_hourly_df(
    closes: list[float],
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    start: str = "2025-06-02 13:30:00",
) -> pd.DataFrame:
    """Create a synthetic 1H OHLCV DataFrame with a UTC DatetimeIndex."""
    dates = pd.date_range(start=start, periods=len(closes), freq="1h", tz="UTC")
    if highs is None:
        highs = [c + 0.5 for c in closes]
    if lows is None:
        lows = [c - 0.5 for c in closes]

    rows = [
        {
            "open": c,
            "high": h,
            "low": lo,
            "close": c,
            "volume": 100_000.0,
        }
        for c, h, lo in zip(closes, highs, lows, strict=True)
    ]
    return pd.DataFrame(rows, index=dates)


def test_registry_and_trade_signal_contract() -> None:
    assert set(STRATEGY_REGISTRY.keys()) == {"calm", "ranging", "nervous", "free_fall"}
    expected_multipliers = {
        "calm": 1.0,
        "ranging": 1.0,
        "nervous": 0.5,
        "free_fall": 0.0,
    }
    for name, module in STRATEGY_REGISTRY.items():
        assert module.REGIME == name
        assert module.RISK_MULTIPLIER == expected_multipliers[name]
        assert callable(module.evaluate_entry)
        assert callable(module.evaluate_exit)

    sig = TradeSignal(symbol="SPY", regime="calm", action="HOLD")
    with pytest.raises(FrozenInstanceError):
        sig.action = "BUY"  # type: ignore[misc]


def test_causal_indicators_zero_lookahead() -> None:
    closes = [100.0 + (i % 5) - 2.0 + 0.3 * i for i in range(50)]
    df = _make_hourly_df(closes)

    atr_full = compute_atr(df, period=14)
    rsi_full = compute_rsi(df["close"], period=14)
    mid_full, up_full, lo_full = compute_bollinger_bands(df["close"], period=20, num_std=2.0)

    # Perturb future bars after index 30 and verify indices 0..30 are completely unchanged.
    df_perturbed = df.copy()
    df_perturbed.iloc[31:, df_perturbed.columns.get_loc("close")] = 999.0
    df_perturbed.iloc[31:, df_perturbed.columns.get_loc("high")] = 1200.0
    df_perturbed.iloc[31:, df_perturbed.columns.get_loc("low")] = 10.0

    atr_part = compute_atr(df_perturbed, period=14)
    rsi_part = compute_rsi(df_perturbed["close"], period=14)
    mid_part, up_part, lo_part = compute_bollinger_bands(
        df_perturbed["close"], period=20, num_std=2.0
    )

    pd.testing.assert_series_equal(atr_full.iloc[:31], atr_part.iloc[:31])
    pd.testing.assert_series_equal(rsi_full.iloc[:31], rsi_part.iloc[:31])
    pd.testing.assert_series_equal(mid_full.iloc[:31], mid_part.iloc[:31])
    pd.testing.assert_series_equal(up_full.iloc[:31], up_part.iloc[:31])
    pd.testing.assert_series_equal(lo_full.iloc[:31], lo_part.iloc[:31])
    assert (rsi_full.dropna() >= 0.0).all() and (rsi_full.dropna() <= 100.0).all()


def test_calm_breakout_entry_stop_and_trailing_ratchet_exit() -> None:
    daily_df = _make_daily_df([100.0 + 0.5 * i for i in range(60)])

    # 20 consolidation bars around 110 (high <= 111.0), then breakout close at 113.0
    hourly_closes = [110.0] * 20 + [113.0]
    hourly_highs = [111.0] * 20 + [113.5]
    hourly_lows = [109.0] * 20 + [109.8]
    hourly_df = _make_hourly_df(hourly_closes, highs=hourly_highs, lows=hourly_lows)

    entry_sig = calm.evaluate_entry("SPY", hourly_df, daily_df)
    expected_atr = float(compute_atr(hourly_df, period=14).iloc[-1])

    assert entry_sig.action == "BUY"
    assert entry_sig.regime == "calm"
    assert entry_sig.risk_multiplier == 1.0
    assert entry_sig.entry_price == pytest.approx(113.0)
    assert entry_sig.stop_price == pytest.approx(113.0 - 2.0 * expected_atr)

    # Hold while price is above trailing stop; verify trailing stop ratchets UP only.
    hold_df = _make_hourly_df([110.0] * 19 + [114.0, 115.0], highs=[111.0] * 19 + [114.5, 115.5], lows=[109.0] * 19 + [113.0, 114.0])
    hold_atr = float(compute_atr(hold_df, period=14).iloc[-1])
    high_watermark = 115.5
    expected_trail = high_watermark - 2.5 * hold_atr

    hold_sig = calm.evaluate_exit(
        symbol="SPY",
        hourly_df=hold_df,
        entry_price=113.0,
        highest_high_since_entry=high_watermark,
        current_stop=105.0,
    )
    assert hold_sig.action == "HOLD"
    assert hold_sig.trailing_stop_price == pytest.approx(expected_trail)
    assert hold_sig.trailing_stop_price > 105.0

    # When current_stop is already higher than new_trail, it must NOT move down.
    ratchet_sig = calm.evaluate_exit(
        symbol="SPY",
        hourly_df=hold_df,
        entry_price=113.0,
        highest_high_since_entry=high_watermark,
        current_stop=113.0,
    )
    assert ratchet_sig.action == "HOLD"
    assert ratchet_sig.trailing_stop_price == pytest.approx(113.0)

    # Exit when latest bar low breaches effective trailing stop.
    exit_df = _make_hourly_df(
        [110.0] * 19 + [114.0, 113.2],
        highs=[111.0] * 19 + [114.5, 114.0],
        lows=[109.0] * 19 + [113.0, 112.5],
    )
    exit_sig = calm.evaluate_exit(
        symbol="SPY",
        hourly_df=exit_df,
        entry_price=113.0,
        highest_high_since_entry=115.5,
        current_stop=113.0,
    )
    assert exit_sig.action == "EXIT"
    assert exit_sig.trailing_stop_price == pytest.approx(113.0)


def test_calm_blocks_entry_when_below_daily_sma_or_no_breakout() -> None:
    # Downtrend daily DF (close < SMA50)
    down_daily = _make_daily_df([150.0 - 0.5 * i for i in range(60)])
    breakout_hourly = _make_hourly_df([110.0] * 20 + [113.0], highs=[111.0] * 20 + [113.5])
    assert calm.evaluate_entry("SPY", breakout_hourly, down_daily).action == "HOLD"

    # Uptrend daily DF, but no 1H breakout
    up_daily = _make_daily_df([100.0 + 0.5 * i for i in range(60)])
    no_breakout_hourly = _make_hourly_df([110.0] * 21, highs=[112.0] * 20 + [111.5])
    assert calm.evaluate_entry("SPY", no_breakout_hourly, up_daily).action == "HOLD"


def test_ranging_lower_bb_entry_stop_and_bb_exits() -> None:
    # 19 steady bars around 100.0, then bar 20 pierces lower BB (low=96.0) and closes inside (99.4).
    closes = [100.0 + (0.4 if i % 2 == 0 else -0.4) for i in range(19)] + [99.4]
    highs = [c + 0.6 for c in closes[:-1]] + [99.8]
    lows = [c - 0.6 for c in closes[:-1]] + [96.0]
    hourly_df = _make_hourly_df(closes, highs=highs, lows=lows)

    middle, _, lower = compute_bollinger_bands(hourly_df["close"], period=20, num_std=2.0)
    lower_bb = float(lower.iloc[-1])
    middle_bb = float(middle.iloc[-1])
    atr14 = float(compute_atr(hourly_df, period=14).iloc[-1])
    swing_low = float(hourly_df["low"].iloc[-5:].min())

    assert lows[-1] <= lower_bb < closes[-1]

    sig = ranging.evaluate_entry("QQQ", hourly_df)
    assert sig.action == "BUY"
    assert sig.regime == "ranging"
    assert sig.risk_multiplier == 1.0
    assert sig.entry_price == pytest.approx(99.4)
    assert sig.stop_price == pytest.approx(swing_low - 1.5 * atr14)
    assert sig.target_price == pytest.approx(middle_bb)

    # Should NOT enter if close remains below lower BB.
    failed_close_df = _make_hourly_df(closes[:-1] + [95.0], highs=highs[:-1] + [96.0], lows=lows[:-1] + [94.5])
    assert ranging.evaluate_entry("QQQ", failed_close_df).action == "HOLD"

    # Exit at middle BB when close >= middle_bb
    mid_exit_closes = [100.0] * 19 + [100.2]
    mid_exit_df = _make_hourly_df(mid_exit_closes, highs=[100.4] * 20, lows=[99.6] * 20)
    mid_sig = ranging.evaluate_exit("QQQ", mid_exit_df, entry_price=99.4, highest_high_since_entry=100.4, current_stop=94.0)
    assert mid_sig.action == "EXIT"

    # Exit at upper BB when high >= upper_bb even if close < middle_bb (spike wick)
    wick_closes = [100.0 + (0.3 if i % 2 == 0 else -0.3) for i in range(19)] + [99.5]
    wick_highs = [c + 0.4 for c in wick_closes[:-1]] + [103.0]
    wick_lows = [c - 0.4 for c in wick_closes[:-1]] + [99.0]
    wick_df = _make_hourly_df(wick_closes, highs=wick_highs, lows=wick_lows)
    wick_sig = ranging.evaluate_exit("QQQ", wick_df, entry_price=99.4, highest_high_since_entry=103.0, current_stop=94.0)
    assert wick_sig.action == "EXIT"

    # Exit on protective stop breach
    stop_closes = [100.0] * 19 + [98.0]
    stop_df = _make_hourly_df(stop_closes, highs=[100.5] * 19 + [99.0], lows=[99.5] * 19 + [93.5])
    stop_sig = ranging.evaluate_exit("QQQ", stop_df, entry_price=99.4, highest_high_since_entry=100.0, current_stop=94.0)
    assert stop_sig.action == "EXIT"

    # Hold when between stop and middle BB and high < upper BB
    hold_closes = [100.0 + (0.8 if i % 2 == 0 else -0.8) for i in range(19)] + [99.2]
    hold_df = _make_hourly_df(hold_closes, highs=[c + 0.3 for c in hold_closes], lows=[c - 0.3 for c in hold_closes])
    hold_sig = ranging.evaluate_exit("QQQ", hold_df, entry_price=98.5, highest_high_since_entry=99.5, current_stop=94.0)
    assert hold_sig.action == "HOLD"


def test_nervous_rsi_filter_half_size_wide_stop_and_time_exit() -> None:
    daily_df = _make_daily_df([100.0 + 0.5 * i for i in range(60)])

    # Construct 35 1H bars: index 14 (-21) sets the 20-bar high at 104.5; bars 15..33 chop
    # lower with sharp pullbacks (keeping average losses > average gains), then bar 34 (-1)
    # breaks out modestly from 103.5 to 105.0 (> 104.5) while Wilder RSI(14) stays < 60.0.
    low_rsi_closes = (
        [104.0] * 15
        + [
            100.0, 102.0, 97.0, 100.0, 95.0,
            98.0, 93.0, 97.0, 92.0, 96.0,
            91.0, 96.0, 91.0, 97.0, 92.0,
            98.0, 94.0, 100.0, 103.5,
        ]
        + [105.0]
    )
    low_rsi_highs = [c + 0.5 for c in low_rsi_closes]
    low_rsi_lows = [c - 0.5 for c in low_rsi_closes]
    low_rsi_df = _make_hourly_df(low_rsi_closes, highs=low_rsi_highs, lows=low_rsi_lows)

    rsi_val = float(compute_rsi(low_rsi_df["close"], period=14).iloc[-1])
    atr_val = float(compute_atr(low_rsi_df, period=14).iloc[-1])
    assert rsi_val < 60.0

    allowed_sig = nervous.evaluate_entry("NVDA", low_rsi_df, daily_df)
    assert allowed_sig.action == "BUY"
    assert allowed_sig.regime == "nervous"
    assert allowed_sig.risk_multiplier == 0.5
    assert allowed_sig.entry_price == pytest.approx(105.0)
    assert allowed_sig.stop_price == pytest.approx(105.0 - 3.0 * atr_val)

    # Strong steady uptrend breakout -> RSI(14) >= 60.0 -> blocked in nervous
    high_rsi_closes = [100.0 + 0.8 * i for i in range(30)]
    high_rsi_df = _make_hourly_df(high_rsi_closes)
    high_rsi_val = float(compute_rsi(high_rsi_df["close"], period=14).iloc[-1])
    assert high_rsi_val >= 60.0

    blocked_sig = nervous.evaluate_entry("NVDA", high_rsi_df, daily_df)
    assert blocked_sig.action == "HOLD"
    assert blocked_sig.risk_multiplier == 0.0

    # Exit: day 6 holds above 3.0x ATR stop; day 7 triggers time-exit
    hold_sig = nervous.evaluate_exit(
        symbol="NVDA",
        hourly_df=low_rsi_df,
        entry_price=100.0,
        highest_high_since_entry=105.5,
        trading_days_held=6,
        current_stop=90.0,
    )
    assert hold_sig.action == "HOLD"
    assert hold_sig.trailing_stop_price == pytest.approx(max(90.0, 105.5 - 3.0 * atr_val))

    time_exit_sig = nervous.evaluate_exit(
        symbol="NVDA",
        hourly_df=low_rsi_df,
        entry_price=100.0,
        highest_high_since_entry=105.5,
        trading_days_held=7,
        current_stop=90.0,
    )
    assert time_exit_sig.action == "EXIT"


def test_free_fall_blocks_entries_and_honors_protective_stops() -> None:
    daily_df = _make_daily_df([100.0 + 0.5 * i for i in range(60)])
    breakout_hourly = _make_hourly_df([110.0] * 20 + [120.0], highs=[111.0] * 20 + [121.0])

    entry_sig = free_fall.evaluate_entry("AAPL", breakout_hourly, daily_df)
    assert entry_sig == TradeSignal(
        symbol="AAPL",
        regime="free_fall",
        action="HOLD",
        risk_multiplier=0.0,
        reason="Free-fall regime: no new entries allowed.",
    )

    # Above protective stop -> HOLD and preserve current_stop
    hold_sig = free_fall.evaluate_exit(
        symbol="AAPL",
        hourly_df=breakout_hourly,
        entry_price=115.0,
        highest_high_since_entry=121.0,
        trading_days_held=2,
        current_stop=112.0,
    )
    assert hold_sig.action == "HOLD"
    assert hold_sig.trailing_stop_price == pytest.approx(112.0)

    # Low pierces protective stop -> EXIT
    stopped_df = _make_hourly_df([115.0] * 20 + [112.5], highs=[116.0] * 20 + [113.0], lows=[114.0] * 20 + [111.8])
    exit_sig = free_fall.evaluate_exit(
        symbol="AAPL",
        hourly_df=stopped_df,
        entry_price=115.0,
        highest_high_since_entry=116.0,
        trading_days_held=2,
        current_stop=112.0,
    )
    assert exit_sig.action == "EXIT"
    assert exit_sig.trailing_stop_price == pytest.approx(112.0)
