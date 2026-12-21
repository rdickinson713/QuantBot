"""Playbook 2: RANGING Regime Strategy (Mean Reversion).

Active when SPY trades sideways near a flat SMA50 with low trend strength.
- Risk allocation: 100% of base per-trade budget (``RISK_MULTIPLIER = 1.0``, $50 max).
- Entry: 1H bar touches/pierces lower Bollinger Band (20, 2.0) and closes back inside.
- Initial stop: ``swing_low - 1.5 * atr14`` where ``swing_low`` is lowest low of last 5 1H bars.
- Target: ``middle_bb`` (20-bar 1H SMA).
- Exit: Close >= middle BB, high >= upper BB, or low <= current_stop.
"""

from __future__ import annotations

import pandas as pd

from . import (
    TradeSignal,
    compute_atr,
    compute_bollinger_bands,
    extract_latest_timestamp,
    normalize_ohlcv,
)

REGIME = "ranging"
RISK_MULTIPLIER = 1.0


def evaluate_entry(
    symbol: str,
    hourly_df: pd.DataFrame,
    daily_df: pd.DataFrame | None = None,
) -> TradeSignal:
    """Evaluate a strictly causal RANGING lower-Bollinger-Band mean-reversion entry.

    Includes a falling-knife guard: when ``daily_df`` provides at least 200 completed
    daily bars, entries are only allowed while daily close is above the 200-day SMA.
    """
    ts = extract_latest_timestamp(hourly_df)

    if hourly_df is None or len(hourly_df) < 20:
        count = 0 if hourly_df is None else len(hourly_df)
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="HOLD",
            risk_multiplier=0.0,
            reason=f"Insufficient 1H bars ({count}/20 required).",
            timestamp=ts,
        )

    if daily_df is not None and len(daily_df) >= 200:
        daily = normalize_ohlcv(daily_df, required_cols={"close"})
        daily_close_series = daily["close"].astype(float)
        latest_daily_close = float(daily_close_series.iloc[-1])
        sma200 = float(daily_close_series.rolling(200, min_periods=200).mean().iloc[-1])
        if not pd.isna(sma200) and latest_daily_close <= sma200:
            return TradeSignal(
                symbol=symbol,
                regime=REGIME,
                action="HOLD",
                risk_multiplier=0.0,
                reason=(
                    f"RANGING falling-knife guard: daily close {latest_daily_close:.2f} "
                    f"<= 200-day SMA {sma200:.2f}."
                ),
                timestamp=ts,
            )

    hourly = normalize_ohlcv(hourly_df, required_cols={"high", "low", "close"})
    ts = extract_latest_timestamp(hourly)

    close_series = hourly["close"].astype(float)
    low_series = hourly["low"].astype(float)

    middle_band, _, lower_band = compute_bollinger_bands(close_series, period=20, num_std=2.0)
    atr14 = float(compute_atr(hourly, period=14).iloc[-1])

    latest_low = float(low_series.iloc[-1])
    latest_close = float(close_series.iloc[-1])
    middle_bb = float(middle_band.iloc[-1])
    lower_bb = float(lower_band.iloc[-1])
    swing_low = float(low_series.iloc[-5:].min())

    if (
        pd.isna(latest_low)
        or pd.isna(latest_close)
        or pd.isna(middle_bb)
        or pd.isna(lower_bb)
        or pd.isna(swing_low)
        or pd.isna(atr14)
        or atr14 <= 0.0
    ):
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="HOLD",
            risk_multiplier=0.0,
            reason="Bollinger Bands or ATR(14) values are unavailable or non-positive.",
            timestamp=ts,
        )

    pierced_lower_bb = latest_low <= lower_bb
    closed_back_inside = latest_close > lower_bb

    if not (pierced_lower_bb and closed_back_inside):
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="HOLD",
            risk_multiplier=0.0,
            reason=(
                f"No RANGING reversal setup: low {latest_low:.2f}, close {latest_close:.2f} "
                f"vs lower BB {lower_bb:.2f}."
            ),
            timestamp=ts,
        )

    stop_price = swing_low - 1.5 * atr14
    return TradeSignal(
        symbol=symbol,
        regime=REGIME,
        action="BUY",
        entry_price=latest_close,
        stop_price=stop_price,
        target_price=middle_bb,
        risk_multiplier=RISK_MULTIPLIER,
        reason=(
            f"RANGING mean reversion: 1H low {latest_low:.2f} <= lower BB {lower_bb:.2f} "
            f"and close {latest_close:.2f} reclaimed inside band; target middle BB {middle_bb:.2f}."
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
    """Evaluate Bollinger Band mean-reversion targets and stop loss for RANGING."""
    del entry_price, highest_high_since_entry, trading_days_held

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

    latest_high = float(hourly["high"].astype(float).iloc[-1])
    latest_low = float(hourly["low"].astype(float).iloc[-1])
    latest_close = float(hourly["close"].astype(float).iloc[-1])

    if current_stop is not None and (latest_low <= current_stop or latest_close <= current_stop):
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="EXIT",
            stop_price=current_stop,
            trailing_stop_price=current_stop,
            risk_multiplier=0.0,
            reason=(
                f"RANGING stop-loss hit: low {latest_low:.2f}, close {latest_close:.2f} "
                f"<= stop {current_stop:.2f}."
            ),
            timestamp=ts,
        )

    if len(hourly) < 20:
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="HOLD",
            trailing_stop_price=current_stop,
            risk_multiplier=0.0,
            reason=f"Insufficient 1H bars ({len(hourly)}/20) for Bollinger Band exit check.",
            timestamp=ts,
        )

    middle_band, upper_band, _ = compute_bollinger_bands(
        hourly["close"].astype(float), period=20, num_std=2.0
    )
    middle_bb = float(middle_band.iloc[-1])
    upper_bb = float(upper_band.iloc[-1])

    if not pd.isna(middle_bb) and latest_close >= middle_bb:
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="EXIT",
            target_price=middle_bb,
            trailing_stop_price=current_stop,
            risk_multiplier=0.0,
            reason=(
                f"RANGING target reached: 1H close {latest_close:.2f} "
                f">= middle BB {middle_bb:.2f}."
            ),
            timestamp=ts,
        )

    if not pd.isna(upper_bb) and latest_high >= upper_bb:
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="EXIT",
            target_price=upper_bb,
            trailing_stop_price=current_stop,
            risk_multiplier=0.0,
            reason=(
                f"RANGING upper band reached: 1H high {latest_high:.2f} "
                f">= upper BB {upper_bb:.2f}."
            ),
            timestamp=ts,
        )

    return TradeSignal(
        symbol=symbol,
        regime=REGIME,
        action="HOLD",
        target_price=middle_bb if not pd.isna(middle_bb) else None,
        trailing_stop_price=current_stop,
        risk_multiplier=0.0,
        reason=(
            f"Holding RANGING position; close {latest_close:.2f} below middle BB {middle_bb:.2f}."
        ),
        timestamp=ts,
    )
