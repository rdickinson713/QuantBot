"""Zero-lookahead market regime detector evaluated on completed daily SPY bars."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

VALID_REGIMES: tuple[str, ...] = ("calm", "ranging", "nervous", "free_fall")


@dataclass
class RegimeSnapshot:
    """Point-in-time regime classification and confirmation state for one daily bar."""

    date: pd.Timestamp
    raw_regime: str
    active_regime: str
    candidate_regime: str
    streak: int
    confirmation_bars: int = 3
    reason: str = ""
    metrics: dict[str, float] = field(default_factory=dict)

    def format_line(self) -> str:
        """Format the regime state as a concise single-line status summary."""
        return (
            f"REGIME: {self.active_regime} | "
            f"WHY: {self.reason} | "
            f"STREAK: {self.streak}/{self.confirmation_bars} bars"
        )


def compute_indicators(
    df: pd.DataFrame,
    sma_fast: int = 50,
    sma_slow: int = 200,
    atr_period: int = 14,
    adx_period: int = 14,
) -> pd.DataFrame:
    """Compute strictly causal trend and volatility indicators on daily OHLCV bars.

    Every indicator at row `t` depends exclusively on bars `0..t` (no future shifts,
    no centered rolling windows, and no full-sample normalization).
    """
    required_cols = {"high", "low", "close"}
    normalized_cols = {str(col).lower(): col for col in df.columns}
    missing = required_cols - set(normalized_cols.keys())
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {sorted(missing)}.")

    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    out = df.copy()
    out.columns = [str(col).lower() for col in out.columns]

    if not out.index.is_monotonic_increasing:
        out = out.sort_index()

    high = out["high"].astype(float)
    low = out["low"].astype(float)
    close = out["close"].astype(float)
    prev_close = close.shift(1)

    # Moving averages and 5-bar causal SMA50 slope.
    sma50 = close.rolling(window=sma_fast, min_periods=sma_fast).mean()
    sma50_lag5 = sma50.shift(5).replace(0.0, np.nan)
    sma50_slope = (sma50 - sma50_lag5) / sma50_lag5
    sma200 = close.rolling(window=sma_slow, min_periods=sma_slow).mean()

    # True Range and Wilder-smoothed ATR(14) using causal recursive EMA (adjust=False).
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / atr_period, adjust=False, min_periods=atr_period).mean()
    atr_pct = atr14 / close.replace(0.0, np.nan)

    # Wilder-smoothed ADX(14) using strictly causal directional movement.
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0),
        index=out.index,
        dtype=float,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0),
        index=out.index,
        dtype=float,
    )

    tr_adx = tr.ewm(alpha=1.0 / adx_period, adjust=False, min_periods=adx_period).mean()
    tr_adx_safe = tr_adx.replace(0.0, np.nan)

    plus_dm_smooth = plus_dm.ewm(
        alpha=1.0 / adx_period, adjust=False, min_periods=adx_period
    ).mean()
    minus_dm_smooth = minus_dm.ewm(
        alpha=1.0 / adx_period, adjust=False, min_periods=adx_period
    ).mean()

    plus_di = 100.0 * (plus_dm_smooth / tr_adx_safe)
    minus_di = 100.0 * (minus_dm_smooth / tr_adx_safe)

    di_sum = plus_di + minus_di
    dx = pd.Series(np.nan, index=out.index, dtype=float)
    valid_di = di_sum.notna()
    zero_di = valid_di & (di_sum == 0.0)
    nonzero_di = valid_di & (di_sum > 0.0)
    dx.loc[zero_di] = 0.0
    dx.loc[nonzero_di] = (
        100.0
        * (plus_di.loc[nonzero_di] - minus_di.loc[nonzero_di]).abs()
        / di_sum.loc[nonzero_di]
    )
    adx14 = dx.ewm(alpha=1.0 / adx_period, adjust=False, min_periods=adx_period).mean()

    # 3-day trailing return.
    three_day_return = (close / close.shift(3).replace(0.0, np.nan)) - 1.0

    out["sma50"] = sma50
    out["sma50_slope"] = sma50_slope
    out["sma200"] = sma200
    out["atr14"] = atr14
    out["atr_pct"] = atr_pct
    out["adx14"] = adx14
    out["three_day_return"] = three_day_return
    return out


def _classify_raw_bar(
    close: float,
    sma50: float,
    sma50_slope: float,
    sma200: float,
    atr_pct: float,
    adx14: float,
    three_day_return: float,
) -> tuple[str, str]:
    """Evaluate raw regime rules in risk-first priority order on one completed bar."""
    # 1. free_fall (highest priority: acute downtrend + volatility/crash)
    if close < sma50 and close < sma200 and (atr_pct > 0.025 or three_day_return < -0.05):
        return (
            "free_fall",
            f"Close ({close:.2f}) is below SMA50 ({sma50:.2f}) and SMA200 ({sma200:.2f}) "
            f"with acute stress (ATR {atr_pct:.2%}, 3-day return {three_day_return:+.2%}).",
        )

    # 2. calm (uptrend with compressed volatility)
    if close > sma50 and sma50_slope > 0.0 and atr_pct < 0.012:
        return (
            "calm",
            f"Close ({close:.2f}) is above a rising SMA50 ({sma50:.2f}) "
            f"with low volatility (ATR {atr_pct:.2%}).",
        )

    # 3. ranging (sideways chop near flat SMA50 and low ADX)
    dist_from_sma50 = abs(close - sma50) / sma50 if sma50 != 0.0 else float("inf")
    if dist_from_sma50 <= 0.025 and abs(sma50_slope) <= 0.005 and adx14 < 20.0:
        return (
            "ranging",
            f"Close ({close:.2f}) is within 2.5% of a flat SMA50 ({sma50:.2f}) "
            f"with low trend strength (ADX {adx14:.1f}).",
        )

    # 4. nervous (explicit elevated volatility / below SMA50, plus defensive fallback)
    if (0.012 <= atr_pct <= 0.025) or (close < sma50):
        return (
            "nervous",
            f"Market shows elevated caution with ATR at {atr_pct:.2%} "
            f"and close ({close:.2f}) vs SMA50 ({sma50:.2f}).",
        )

    return (
        "nervous",
        f"Defaulting to defensive nervous regime with ATR at {atr_pct:.2%} "
        f"and ADX at {adx14:.1f}.",
    )


class RegimeDetector:
    """Stateful 4-regime classifier with N-bar confirmation hysteresis."""

    def __init__(
        self,
        confirmation_bars: int = 3,
        initial_regime: str = "nervous",
        sma_fast: int = 50,
        sma_slow: int = 200,
        atr_period: int = 14,
        adx_period: int = 14,
    ) -> None:
        if confirmation_bars < 1:
            raise ValueError("confirmation_bars must be at least 1.")
        if initial_regime not in VALID_REGIMES:
            raise ValueError(
                f"Invalid initial_regime '{initial_regime}'. Expected one of {VALID_REGIMES}."
            )
        self.confirmation_bars = confirmation_bars
        self.initial_regime = initial_regime
        self.sma_fast = sma_fast
        self.sma_slow = sma_slow
        self.atr_period = atr_period
        self.adx_period = adx_period

    def classify_history(self, daily_df: pd.DataFrame) -> list[RegimeSnapshot]:
        """Classify all bars with complete indicators in strictly chronological order."""
        ind_df = compute_indicators(
            daily_df,
            sma_fast=self.sma_fast,
            sma_slow=self.sma_slow,
            atr_period=self.atr_period,
            adx_period=self.adx_period,
        )

        required_metrics = [
            "close",
            "sma50",
            "sma50_slope",
            "sma200",
            "atr_pct",
            "adx14",
            "three_day_return",
        ]

        active_regime = self.initial_regime
        candidate_regime = self.initial_regime
        streak = self.confirmation_bars
        snapshots: list[RegimeSnapshot] = []

        for idx, row in ind_df.iterrows():
            if any(pd.isna(row[col]) for col in required_metrics):
                continue

            close = float(row["close"])
            sma50 = float(row["sma50"])
            sma50_slope = float(row["sma50_slope"])
            sma200 = float(row["sma200"])
            atr_pct = float(row["atr_pct"])
            adx14 = float(row["adx14"])
            three_day_return = float(row["three_day_return"])

            raw_regime, raw_reason = _classify_raw_bar(
                close=close,
                sma50=sma50,
                sma50_slope=sma50_slope,
                sma200=sma200,
                atr_pct=atr_pct,
                adx14=adx14,
                three_day_return=three_day_return,
            )

            if raw_regime == active_regime:
                candidate_regime = active_regime
                streak = self.confirmation_bars
                reason = raw_reason
            else:
                if raw_regime == candidate_regime:
                    streak += 1
                else:
                    candidate_regime = raw_regime
                    streak = 1

                if streak >= self.confirmation_bars:
                    active_regime = candidate_regime
                    reason = raw_reason
                else:
                    reason = (
                        f"Holding {active_regime} while {candidate_regime} confirms "
                        f"({streak}/{self.confirmation_bars} bars, ATR {atr_pct:.2%})."
                    )

            bar_ts = idx if isinstance(idx, pd.Timestamp) else pd.Timestamp(idx)
            snapshots.append(
                RegimeSnapshot(
                    date=bar_ts,
                    raw_regime=raw_regime,
                    active_regime=active_regime,
                    candidate_regime=candidate_regime,
                    streak=streak,
                    confirmation_bars=self.confirmation_bars,
                    reason=reason,
                    metrics={
                        "close": close,
                        "sma50": sma50,
                        "sma200": sma200,
                        "atr_pct": atr_pct,
                        "adx14": adx14,
                        "three_day_return": three_day_return,
                    },
                )
            )

        return snapshots

    def detect_latest(self, daily_df: pd.DataFrame) -> RegimeSnapshot:
        """Return the latest RegimeSnapshot, raising ValueError if <200 bars are ready."""
        if len(daily_df) < self.sma_slow:
            raise ValueError(
                f"Insufficient bars ({len(daily_df)}) to compute {self.sma_slow}-day SMA."
            )

        snapshots = self.classify_history(daily_df)
        if not snapshots:
            raise ValueError(
                f"Insufficient valid bars to compute {self.sma_slow}-day SMA and regime metrics."
            )
        return snapshots[-1]
