"""Unit tests for trading_lab.regime_detector."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

TRADING_LAB_DIR = Path(__file__).resolve().parents[1]
if str(TRADING_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(TRADING_LAB_DIR))

from regime_detector import RegimeDetector, RegimeSnapshot  # noqa: E402


def _make_ohlcv_df(
    closes: list[float],
    half_spread_pct: list[float] | None = None,
    start: str = "2025-01-02",
) -> pd.DataFrame:
    """Build a synthetic daily OHLCV DataFrame with a UTC DatetimeIndex."""
    dates = pd.bdate_range(start=start, periods=len(closes), tz="UTC")
    if half_spread_pct is None:
        half_spread_pct = [0.003] * len(closes)

    rows = []
    for close, spread in zip(closes, half_spread_pct, strict=True):
        rows.append(
            {
                "open": close * (1.0 - spread * 0.25),
                "high": close * (1.0 + spread),
                "low": close * (1.0 - spread),
                "close": close,
                "volume": 1_000_000.0,
            }
        )
    return pd.DataFrame(rows, index=dates)


def test_detects_calm_regime() -> None:
    # Steady uptrend with tight daily range (ATR% ~ 0.6% < 1.2%)
    closes = [400.0 + 0.5 * i for i in range(230)]
    df = _make_ohlcv_df(closes, half_spread_pct=[0.003] * len(closes))

    detector = RegimeDetector(confirmation_bars=3, initial_regime="nervous")
    snap = detector.detect_latest(df)

    assert snap.raw_regime == "calm"
    assert snap.active_regime == "calm"
    assert snap.streak == 3


def test_detects_ranging_regime() -> None:
    # Flat sideways oscillation around 450 with ~1.4% ATR (above calm threshold, low ADX)
    closes = [450.0 + 1.5 * math.sin(i * 0.8) for i in range(240)]
    df = _make_ohlcv_df(closes, half_spread_pct=[0.007] * len(closes))

    detector = RegimeDetector(confirmation_bars=3, initial_regime="nervous")
    snap = detector.detect_latest(df)

    assert snap.raw_regime == "ranging"
    assert snap.active_regime == "ranging"
    assert snap.metrics["adx14"] < 20.0


def test_detects_nervous_regime() -> None:
    # Long uptrend so close stays above SMA200, followed by a volatile pullback below SMA50
    closes = [400.0 + 0.6 * i for i in range(215)]
    spreads = [0.004] * 215
    for k in range(12):
        # Drop below SMA50 (~522) while remaining well above SMA200 (~468)
        closes.append(closes[-1] * 0.996)
        spreads.append(0.009)  # ATR% ~ 1.8% (in [1.2%, 2.5%])

    df = _make_ohlcv_df(closes, half_spread_pct=spreads)
    detector = RegimeDetector(confirmation_bars=3, initial_regime="calm")
    snap = detector.detect_latest(df)

    assert snap.raw_regime == "nervous"
    assert snap.active_regime == "nervous"


def test_detects_free_fall_regime() -> None:
    # Flat baseline followed by a sharp multi-day selloff below both SMA50 and SMA200
    closes = [450.0] * 210
    spreads = [0.004] * 210
    for _ in range(12):
        closes.append(closes[-1] * 0.965)
        spreads.append(0.022)

    df = _make_ohlcv_df(closes, half_spread_pct=spreads)
    detector = RegimeDetector(confirmation_bars=3, initial_regime="calm")
    snap = detector.detect_latest(df)

    assert snap.raw_regime == "free_fall"
    assert snap.active_regime == "free_fall"
    assert snap.metrics["close"] < snap.metrics["sma50"]
    assert snap.metrics["close"] < snap.metrics["sma200"]


def test_three_bar_confirmation_and_flicker_reset() -> None:
    # Start in calm uptrend so active_regime becomes "calm" (atr_pct ~ 0.004)
    closes = [400.0 + 0.25 * i for i in range(215)]
    spreads = [0.002] * 215
    pre_dip_close = closes[-1]

    # Bar +1, +2: dip below SMA50 while staying well above SMA200 -> raw_regime is "nervous"
    # Only 2 bars, so active_regime must remain "calm"
    dip_close = pre_dip_close - 15.0
    closes.extend([dip_close, dip_close])
    spreads.extend([0.002, 0.002])

    # Bar +3: flicker back above rising SMA50 -> raw_regime returns to "calm", resetting streak
    closes.append(pre_dip_close + 1.0)
    spreads.append(0.002)

    df_flicker = _make_ohlcv_df(closes, half_spread_pct=spreads)
    detector = RegimeDetector(confirmation_bars=3, initial_regime="calm")
    snaps = detector.classify_history(df_flicker)

    bar1, bar2, bar3 = snaps[-3], snaps[-2], snaps[-1]
    assert bar1.raw_regime == "nervous"
    assert bar1.active_regime == "calm"
    assert bar1.streak == 1

    assert bar2.raw_regime == "nervous"
    assert bar2.active_regime == "calm"
    assert bar2.streak == 2

    # Flicker back to calm resets active confirmation streak
    assert bar3.raw_regime == "calm"
    assert bar3.active_regime == "calm"
    assert bar3.streak == 3

    # Now append 3 consecutive bars below SMA50 -> should flip active_regime on the 3rd bar
    closes_confirm = closes + [dip_close, dip_close, dip_close]
    spreads_confirm = spreads + [0.002, 0.002, 0.002]
    df_confirm = _make_ohlcv_df(closes_confirm, half_spread_pct=spreads_confirm)

    snaps_confirm = detector.classify_history(df_confirm)
    c1, c2, c3 = snaps_confirm[-3], snaps_confirm[-2], snaps_confirm[-1]

    assert c1.raw_regime == "nervous"
    assert c1.active_regime == "calm"
    assert c1.streak == 1

    assert c2.raw_regime == "nervous"
    assert c2.active_regime == "calm"
    assert c2.streak == 2

    assert c3.raw_regime == "nervous"
    assert c3.active_regime == "nervous"
    assert c3.streak == 3


def test_zero_lookahead_invariant() -> None:
    # Build 230 calm/ranging bars, then append a dramatic 20-bar market crash
    base_closes = [400.0 + 0.4 * i for i in range(230)]
    base_spreads = [0.004] * 230

    crash_closes = list(base_closes)
    crash_spreads = list(base_spreads)
    for _ in range(20):
        crash_closes.append(crash_closes[-1] * 0.94)
        crash_spreads.append(0.03)

    df_prefix = _make_ohlcv_df(base_closes, half_spread_pct=base_spreads)
    df_full = _make_ohlcv_df(crash_closes, half_spread_pct=crash_spreads)

    detector = RegimeDetector(confirmation_bars=3, initial_regime="nervous")
    prefix_snaps = detector.classify_history(df_prefix)
    full_snaps = detector.classify_history(df_full)

    assert len(prefix_snaps) > 0
    assert len(full_snaps) == len(prefix_snaps) + 20

    # Every snapshot up to index N-1 must be 100% identical despite the future crash
    for snap_before, snap_after in zip(prefix_snaps, full_snaps[: len(prefix_snaps)], strict=True):
        assert snap_before == snap_after


def test_format_line_contract() -> None:
    closes = [400.0 + 0.5 * i for i in range(220)]
    df = _make_ohlcv_df(closes, half_spread_pct=[0.003] * len(closes))
    detector = RegimeDetector(confirmation_bars=3, initial_regime="nervous")

    snap: RegimeSnapshot = detector.detect_latest(df)
    line = snap.format_line()

    pattern = r"^REGIME: (calm|ranging|nervous|free_fall) \| WHY: [^|\n]+\. \| STREAK: [1-3]/3 bars$"
    assert re.match(pattern, line), f"Unexpected format_line output: {line}"


def test_detect_latest_insufficient_bars_raises_value_error() -> None:
    df_short = _make_ohlcv_df([450.0] * 150)
    detector = RegimeDetector()

    with pytest.raises(ValueError, match="Insufficient bars"):
        detector.detect_latest(df_short)
