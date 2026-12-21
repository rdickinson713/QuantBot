"""Playbook 4: FREE_FALL Regime Strategy (Capital Preservation).

Active during acute market stress or crash conditions.
- Risk allocation: 0% (``RISK_MULTIPLIER = 0.0``, no new entries allowed).
- Entry: Always returns ``HOLD`` with ``risk_multiplier=0.0``.
- Exit: Honors existing protective stops on inherited open positions only.
"""

from __future__ import annotations

import pandas as pd

from . import TradeSignal, extract_latest_timestamp, normalize_ohlcv

REGIME = "free_fall"
RISK_MULTIPLIER = 0.0


def evaluate_entry(
    symbol: str,
    hourly_df: pd.DataFrame,
    daily_df: pd.DataFrame | None = None,
) -> TradeSignal:
    """Block all new entries during the FREE_FALL regime."""
    del hourly_df, daily_df
    return TradeSignal(
        symbol=symbol,
        regime="free_fall",
        action="HOLD",
        risk_multiplier=0.0,
        reason="Free-fall regime: no new entries allowed.",
    )


def evaluate_exit(
    symbol: str,
    hourly_df: pd.DataFrame,
    entry_price: float,
    highest_high_since_entry: float,
    trading_days_held: int = 0,
    current_stop: float | None = None,
) -> TradeSignal:
    """Manage existing protective stop only during FREE_FALL."""
    del entry_price, highest_high_since_entry, trading_days_held

    if hourly_df is None or hourly_df.empty:
        return TradeSignal(
            symbol=symbol,
            regime=REGIME,
            action="HOLD",
            trailing_stop_price=current_stop,
            risk_multiplier=0.0,
            reason="Free-fall regime: no 1H bars available; preserving current stop.",
            timestamp=None,
        )

    hourly = normalize_ohlcv(hourly_df, required_cols={"low", "close"})
    ts = extract_latest_timestamp(hourly)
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
                f"Free-fall protective stop triggered: low {latest_low:.2f}, "
                f"close {latest_close:.2f} <= stop {current_stop:.2f}."
            ),
            timestamp=ts,
        )

    return TradeSignal(
        symbol=symbol,
        regime=REGIME,
        action="HOLD",
        trailing_stop_price=current_stop,
        risk_multiplier=0.0,
        reason=(
            f"Free-fall regime: holding existing position above protective stop {current_stop:.2f}."
            if current_stop is not None
            else "Free-fall regime: no protective stop set; holding existing position."
        ),
        timestamp=ts,
    )
