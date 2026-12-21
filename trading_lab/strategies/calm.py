"""Playbook 1: CALM Regime Strategy (Trend Following).

Active when SPY daily volatility is low and price is in a healthy uptrend.
- Risk allocation: 100% of base per-trade budget (``RISK_MULTIPLIER = 1.0``, $50 max).
- Entry: Daily close > daily 50-day SMA AND 1H close > prior 20-bar highest high.
- Initial stop: ``entry_price - 2.0 * atr14``.
- Exit: Ratcheting trailing stop at ``highest_high_since_entry - 2.5 * atr14``.
"""

from __future__ import annotations

import pandas as pd

from . import (
    TradeSignal,
    compute_atr,
    extract_latest_timestamp,
    normalize_ohlcv,
)

REGIME = "calm"
RISK_MULTIPLIER = 1.0


def evaluate_entry(
    symbol: str,
    hourly_df: pd.DataFrame,
    daily_df: pd.DataFrame | None = None,
) -> TradeSignal:
    """Evaluate a strictly causal CALM trend-following breakout entry."""
    ts = extract_latest_timestamp(hourly_df)

    if hourly_df is None or len(hourly_df) < 21:
        count = 0 if hourly_df is None else len(hourly_df)
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="HOLD",
            risk_multiplier=0.0,
            reason=f"Insufficient 1H bars ({count}/21 required).",
            timestamp=ts,
        )

    if daily_df is None or len(daily_df) < 50:
        count = 0 if daily_df is None else len(daily_df)
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="HOLD",
            risk_multiplier=0.0,
            reason=f"Insufficient 1D bars ({count}/50 required).",
            timestamp=ts,
        )

    hourly = normalize_ohlcv(hourly_df, required_cols={"high", "low", "close"})
    daily = normalize_ohlcv(daily_df, required_cols={"close"})
    ts = extract_latest_timestamp(hourly)

    daily_close_series = daily["close"].astype(float)
    daily_sma50 = float(daily_close_series.rolling(window=50, min_periods=50).mean().iloc[-1])
    latest_daily_close = float(daily_close_series.iloc[-1])

    if pd.isna(daily_sma50) or pd.isna(latest_daily_close):
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="HOLD",
            risk_multiplier=0.0,
            reason="Daily close or 50-day SMA is NaN.",
            timestamp=ts,
        )

    if latest_daily_close <= daily_sma50:
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="HOLD",
            risk_multiplier=0.0,
            reason=(
                f"Daily trend filter not met: close {latest_daily_close:.2f} "
                f"<= 50-SMA {daily_sma50:.2f}."
            ),
            timestamp=ts,
        )

    prior_20_high = float(hourly["high"].astype(float).iloc[-21:-1].max())
    latest_close = float(hourly["close"].astype(float).iloc[-1])
    atr14 = float(compute_atr(hourly, period=14).iloc[-1])

    if pd.isna(prior_20_high) or pd.isna(latest_close) or pd.isna(atr14) or atr14 <= 0.0:
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="HOLD",
            risk_multiplier=0.0,
            reason="Hourly breakout or ATR(14) values are unavailable or non-positive.",
            timestamp=ts,
        )

    if latest_close <= prior_20_high:
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="HOLD",
            risk_multiplier=0.0,
            reason=(
                f"No 1H breakout: close {latest_close:.2f} "
                f"<= prior 20-bar high {prior_20_high:.2f}."
            ),
            timestamp=ts,
        )

    stop_price = latest_close - 2.0 * atr14
    return TradeSignal(
        symbol=symbol,
        regime=REGIME,
        action="BUY",
        entry_price=latest_close,
        stop_price=stop_price,
        risk_multiplier=RISK_MULTIPLIER,
        reason=(
            f"CALM breakout: 1H close {latest_close:.2f} > prior 20-bar high "
            f"{prior_20_high:.2f} and 1D close {latest_daily_close:.2f} > 50-SMA "
            f"{daily_sma50:.2f} (ATR14={atr14:.2f})."
        ),
        timestamp=ts,
    )


def evaluate_exit(
    symbol: str,
    hourly_df: pd.DataFrame,
    entry_price: float,
    highest_high_since_entry: float,
    trading_days_held: int = 0,
    current_stop: float | None = None,
) -> TradeSignal:
    """Evaluate ratcheting ATR trailing stop for an open CALM position."""
    del entry_price, trading_days_held  # Unused in CALM exit rules; kept for shared interface.

    if hourly_df is None or hourly_df.empty:
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="HOLD",
            trailing_stop_price=current_stop,
            risk_multiplier=0.0,
            reason="No 1H bars available to evaluate exit.",
            timestamp=None,
        )

    hourly = normalize_ohlcv(hourly_df, required_cols={"high", "low", "close"})
    ts = extract_latest_timestamp(hourly)
    latest_close = float(hourly["close"].astype(float).iloc[-1])
    latest_low = float(hourly["low"].astype(float).iloc[-1])
    atr14 = float(compute_atr(hourly, period=14).iloc[-1])

    if pd.isna(atr14):
        effective_stop = current_stop
    else:
        new_trail = float(highest_high_since_entry) - 2.5 * atr14
        effective_stop = (
            max(float(current_stop), new_trail) if current_stop is not None else new_trail
        )

    if effective_stop is not None and (latest_close <= effective_stop or latest_low <= effective_stop):
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="EXIT",
            stop_price=effective_stop,
            trailing_stop_price=effective_stop,
            risk_multiplier=0.0,
            reason=(
                f"CALM trailing stop triggered: close {latest_close:.2f}, "
                f"low {latest_low:.2f} <= stop {effective_stop:.2f}."
            ),
            timestamp=ts,
        )

    return TradeSignal(
        symbol=symbol,
        regime=REGIME,
        action="HOLD",
        trailing_stop_price=effective_stop,
        risk_multiplier=0.0,
        reason=(
            f"Holding CALM position; trailing stop at {effective_stop:.2f}."
            if effective_stop is not None
            else "Holding CALM position; awaiting sufficient bars for ATR trailing stop."
        ),
        timestamp=ts,
    )
