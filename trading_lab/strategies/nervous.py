"""Playbook 3: NERVOUS Regime Strategy (Defensive Pullback / Selective Breakout).

Active when SPY daily volatility is elevated or price action is choppy.
- Risk allocation: 50% of base per-trade budget (``RISK_MULTIPLIER = 0.5``, $25 max).
- Entry: Daily close > daily 50-day SMA, 1H close > prior 20-bar highest high,
  AND 1H ``RSI(14) < 60.0`` (avoids chasing overbought breakouts).
- Initial stop: Wider ``entry_price - 3.0 * atr14``.
- Exit: Ratcheting trailing stop at ``highest_high_since_entry - 3.0 * atr14``
  OR time-exit when ``trading_days_held >= 7``.
"""

from __future__ import annotations

import pandas as pd

from . import (
    TradeSignal,
    compute_atr,
    compute_rsi,
    extract_latest_timestamp,
    normalize_ohlcv,
)

REGIME = "nervous"
RISK_MULTIPLIER = 0.5


def evaluate_entry(
    symbol: str,
    hourly_df: pd.DataFrame,
    daily_df: pd.DataFrame | None = None,
) -> TradeSignal:
    """Evaluate a strictly causal NERVOUS selective breakout entry with RSI filter."""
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

    hourly_close_series = hourly["close"].astype(float)
    prior_20_high = float(hourly["high"].astype(float).iloc[-21:-1].max())
    latest_close = float(hourly_close_series.iloc[-1])
    atr14 = float(compute_atr(hourly, period=14).iloc[-1])
    rsi14 = float(compute_rsi(hourly_close_series, period=14).iloc[-1])

    if (
        pd.isna(prior_20_high)
        or pd.isna(latest_close)
        or pd.isna(atr14)
        or atr14 <= 0.0
        or pd.isna(rsi14)
    ):
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="HOLD",
            risk_multiplier=0.0,
            reason="Hourly breakout, ATR(14), or RSI(14) values are unavailable or invalid.",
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

    if rsi14 >= 60.0:
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="HOLD",
            risk_multiplier=0.0,
            reason=(
                f"NERVOUS RSI filter blocked overextended breakout: "
                f"RSI(14) {rsi14:.2f} >= 60.0."
            ),
            timestamp=ts,
        )

    stop_price = latest_close - 3.0 * atr14
    return TradeSignal(
        symbol=symbol,
        regime=REGIME,
        action="BUY",
        entry_price=latest_close,
        stop_price=stop_price,
        risk_multiplier=RISK_MULTIPLIER,
        reason=(
            f"NERVOUS selective breakout: 1H close {latest_close:.2f} > prior 20-bar high "
            f"{prior_20_high:.2f}, 1D close {latest_daily_close:.2f} > 50-SMA "
            f"{daily_sma50:.2f}, RSI(14) {rsi14:.2f} < 60.0 (half size)."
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
    """Evaluate 3.0x ATR trailing stop and 7-day time exit for NERVOUS positions."""
    del entry_price

    if hourly_df is None or hourly_df.empty:
        if trading_days_held >= 7:
            return TradeSignal(
                symbol=symbol,
                regime=REGIME,
                action="EXIT",
                stop_price=current_stop,
                trailing_stop_price=current_stop,
                risk_multiplier=0.0,
                reason=f"NERVOUS time-exit triggered after {trading_days_held} trading days.",
                timestamp=None,
            )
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
        new_trail = float(highest_high_since_entry) - 3.0 * atr14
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
                f"NERVOUS trailing stop triggered: close {latest_close:.2f}, "
                f"low {latest_low:.2f} <= stop {effective_stop:.2f}."
            ),
            timestamp=ts,
        )

    if trading_days_held >= 7:
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="EXIT",
            stop_price=effective_stop,
            trailing_stop_price=effective_stop,
            risk_multiplier=0.0,
            reason=(
                f"NERVOUS time-exit triggered: held {trading_days_held} trading days (>= 7)."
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
            f"Holding NERVOUS position (day {trading_days_held}/7); "
            f"trailing stop at {effective_stop:.2f}."
            if effective_stop is not None
            else f"Holding NERVOUS position (day {trading_days_held}/7)."
        ),
        timestamp=ts,
    )
