"""Regime-specific swing trading strategy playbooks and causal indicator helpers.

Each module corresponds to one of the four market regimes classified by
``regime_detector.py``:
- ``calm``: Trend following breakout (100% risk = $50 max)
- ``ranging``: Mean reversion from lower Bollinger Band (100% risk = $50 max)
- ``nervous``: Defensive breakout with RSI filter and half size (50% risk = $25 max)
- ``free_fall``: Capital preservation / cash mode (0% risk = $0, no new entries)

All indicator helpers and strategy rules are strictly causal (zero lookahead).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TradeSignal:
    """Standardized entry, exit, or hold decision produced by a regime playbook."""

    symbol: str
    regime: str
    action: str  # "BUY", "EXIT", or "HOLD"
    entry_price: float | None = None
    stop_price: float | None = None
    target_price: float | None = None
    trailing_stop_price: float | None = None
    risk_multiplier: float = 0.0
    reason: str = ""
    timestamp: pd.Timestamp | None = None


def normalize_ohlcv(df: pd.DataFrame, required_cols: set[str] | None = None) -> pd.DataFrame:
    """Return a chronologically sorted copy of ``df`` with lowercase OHLCV column names."""
    if df is None or df.empty:
        raise ValueError("Input DataFrame is empty.")

    out = df.copy()
    out.columns = [str(col).lower() for col in out.columns]

    if required_cols is not None:
        missing = required_cols - set(out.columns)
        if missing:
            raise ValueError(f"Input DataFrame is missing required columns: {sorted(missing)}.")

    if not out.index.is_monotonic_increasing:
        out = out.sort_index()

    return out


def extract_latest_timestamp(df: pd.DataFrame | None) -> pd.Timestamp | None:
    """Extract the latest timestamp if ``df`` has a datetime-like index."""
    if df is None or df.empty:
        return None
    idx = df.index[-1]
    if isinstance(idx, pd.Timestamp):
        return idx
    if isinstance(df.index, pd.DatetimeIndex):
        return pd.Timestamp(idx)
    return None


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute strictly causal Wilder-smoothed Average True Range (ATR).

    Every value at bar ``t`` depends only on bars ``0..t`` (no future shifts).
    """
    if period < 1:
        raise ValueError("period must be at least 1.")

    norm = normalize_ohlcv(df, required_cols={"high", "low", "close"})
    high = norm["high"].astype(float)
    low = norm["low"].astype(float)
    close = norm["close"].astype(float)
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return atr.reindex(df.index)


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute strictly causal Wilder-smoothed Relative Strength Index (RSI).

    Returns values in ``[0.0, 100.0]`` with leading ``NaN`` until ``period`` changes
    have elapsed.
    """
    if period < 1:
        raise ValueError("period must be at least 1.")
    if close is None or close.empty:
        return pd.Series(dtype=float)

    close_f = close.astype(float)
    delta = close_f.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rsi = pd.Series(np.nan, index=close_f.index, dtype=float)
    valid = avg_gain.notna() & avg_loss.notna()
    both_zero = valid & (avg_gain == 0.0) & (avg_loss == 0.0)
    only_gain = valid & (avg_loss == 0.0) & (avg_gain > 0.0)
    normal = valid & (avg_loss > 0.0)

    rsi.loc[both_zero] = 50.0
    rsi.loc[only_gain] = 100.0
    rs = avg_gain.loc[normal] / avg_loss.loc[normal]
    rsi.loc[normal] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def compute_bollinger_bands(
    close: pd.Series,
    period: int = 20,
    num_std: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute strictly causal Bollinger Bands ``(middle, upper, lower)``.

    Uses a rolling ``period`` simple moving average and population standard deviation
    (``ddof=0``), with no future lookahead.
    """
    if period < 1:
        raise ValueError("period must be at least 1.")
    if num_std <= 0.0:
        raise ValueError("num_std must be positive.")
    if close is None or close.empty:
        empty = pd.Series(dtype=float)
        return empty, empty, empty

    close_f = close.astype(float)
    middle = close_f.rolling(window=period, min_periods=period).mean()
    std = close_f.rolling(window=period, min_periods=period).std(ddof=0)
    upper = middle + num_std * std
    lower = middle - num_std * std
    return middle, upper, lower


from . import calm, free_fall, nervous, ranging  # noqa: E402

STRATEGY_REGISTRY = {
    "calm": calm,
    "ranging": ranging,
    "nervous": nervous,
    "free_fall": free_fall,
}

__all__ = [
    "TradeSignal",
    "compute_atr",
    "compute_rsi",
    "compute_bollinger_bands",
    "calm",
    "ranging",
    "nervous",
    "free_fall",
    "STRATEGY_REGISTRY",
]
