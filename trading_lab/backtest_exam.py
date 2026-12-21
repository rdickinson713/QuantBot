"""5+ Year Walk-Forward Historical Backtest & Regime-Switching Exam Runner.

Simulates the full 4-regime trading system on real historical market data
(fetched via ``AlpacaDataFeed`` or supplied as verified historical DataFrames)
with strict zero-lookahead enforcement, realistic transaction costs ($0.02/share
slippage on entry and exit plus per-share regulatory fees), and risk limits.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import yaml

from data_feed import AlpacaDataFeed
from regime_detector import RegimeDetector, RegimeSnapshot
from risk_brake import calculate_position_size
from strategies import STRATEGY_REGISTRY, normalize_ohlcv

DEFAULT_WINDOWS: list[tuple[str, str, str]] = [
    ("2020-2021 (Tune)", "2020-01-01", "2021-12-31"),
    ("2022 (Bear - Required)", "2022-01-01", "2022-12-31"),
    ("2023-2024 (Unseen)", "2023-01-01", "2024-12-31"),
    ("2025-2026 (Unseen)", "2025-01-01", "2026-12-31"),
]

REGIME_RISK_MULTIPLIERS: dict[str, float] = {
    "calm": 1.0,
    "ranging": 1.0,
    "nervous": 0.5,
    "free_fall": 0.0,
}


@dataclass(frozen=True)
class WindowMetrics:
    """Performance and pass/fail metrics for one walk-forward exam window."""

    window_name: str
    bot_return_pct: float
    bh_return_pct: float
    bot_max_dd_pct: float
    bh_max_dd_pct: float
    bot_sharpe: float
    bh_sharpe: float
    bot_calmar: float
    bh_calmar: float
    num_trades: int
    passed: bool
    failure_reason: str


@dataclass(frozen=True)
class ExamReport:
    """Aggregate pass/fail report across all walk-forward exam windows."""

    passed: bool
    windows: list[WindowMetrics]
    failure_reasons: list[str]
    table_text: str


@dataclass
class _SimPosition:
    """In-memory open position tracked during historical window simulation."""

    symbol: str
    shares: int
    entry_price: float
    stop_price: float
    highest_high: float
    trading_days_held: int
    entry_regime: str


def _compute_curve_metrics(equity_values: list[float]) -> tuple[float, float, float, float]:
    """Compute (net_return_pct, max_dd_pct, annualized_sharpe, calmar) from an equity curve."""
    if len(equity_values) < 2:
        return 0.0, 0.0, 0.0, 0.0

    series = pd.Series(equity_values, dtype=float)
    initial = float(series.iloc[0])
    final = float(series.iloc[-1])
    if initial <= 0.0:
        return 0.0, 0.0, 0.0, 0.0

    net_return_pct = ((final / initial) - 1.0) * 100.0

    running_peak = series.cummax()
    drawdown_pct = ((running_peak - series) / running_peak.replace(0.0, np.nan)) * 100.0
    max_dd_pct = float(drawdown_pct.fillna(0.0).max())
    if max_dd_pct < 0.0:
        max_dd_pct = 0.0

    daily_returns = series.pct_change().dropna()
    if len(daily_returns) < 2:
        sharpe = 0.0
    else:
        std = float(daily_returns.std(ddof=1))
        if not math.isfinite(std) or std <= 1e-12:
            sharpe = 0.0
        else:
            sharpe = float((daily_returns.mean() / std) * math.sqrt(252.0))

    if max_dd_pct <= 1e-9:
        calmar = 0.0
    else:
        calmar = float(net_return_pct / max_dd_pct)

    return net_return_pct, max_dd_pct, sharpe, calmar


def _normalize_utc_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize OHLCV DataFrame with lowercase columns and UTC DatetimeIndex."""
    out = normalize_ohlcv(df, required_cols={"open", "high", "low", "close", "volume"})
    idx = pd.to_datetime(out.index, utc=True)
    out.index = idx
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


def _evaluate_window_pass_fail(
    window_name: str,
    bot_return_pct: float,
    bh_return_pct: float,
    bot_max_dd_pct: float,
    bh_max_dd_pct: float,
    max_total_drawdown_pct: float,
) -> tuple[bool, str]:
    """Apply hard drawdown cap and 2022 bear-market outperformance rules."""
    reasons: list[str] = []
    max_dd_cap_pct = max_total_drawdown_pct * 100.0

    if bot_max_dd_pct > max_dd_cap_pct + 1e-9:
        reasons.append(
            f"{window_name}: Bot max drawdown {bot_max_dd_pct:.2f}% exceeds "
            f"{max_dd_cap_pct:.2f}% hard cap."
        )

    lower_name = window_name.lower()
    is_bear_2022 = ("2022" in lower_name) or ("bear" in lower_name)
    if is_bear_2022:
        if not (bot_max_dd_pct < bh_max_dd_pct):
            reasons.append(
                f"{window_name}: Bot max drawdown {bot_max_dd_pct:.2f}% must be "
                f"strictly less than Buy-and-Hold {bh_max_dd_pct:.2f}%."
            )
        if not (bot_return_pct > bh_return_pct):
            reasons.append(
                f"{window_name}: Bot net return {bot_return_pct:+.2f}% must beat "
                f"Buy-and-Hold {bh_return_pct:+.2f}%."
            )

    if reasons:
        return False, " | ".join(reasons)
    return True, ""


def simulate_window(
    window_name: str,
    start_date: str,
    end_date: str,
    daily_bars: dict[str, pd.DataFrame],
    hourly_bars: dict[str, pd.DataFrame] | None = None,
    benchmark_symbol: str = "SPY",
    initial_capital: float = 10000.0,
    max_risk_per_trade_pct: float = 0.005,
    max_daily_loss_pct: float = 0.02,
    max_total_drawdown_pct: float = 0.10,
    max_open_positions: int = 4,
    slippage_per_share: float = 0.02,
    fee_per_share: float = 0.0005,
    confirmation_bars: int = 3,
    exclusions: list[str] | set[str] | None = None,
    max_trading_days: int = 14,
    regime_detector: RegimeDetector | None = None,
) -> WindowMetrics:
    """Run a strictly causal walk-forward simulation over ``[start_date, end_date]``."""
    if benchmark_symbol not in daily_bars or daily_bars[benchmark_symbol].empty:
        raise ValueError(f"Benchmark symbol '{benchmark_symbol}' daily bars are required.")

    start_ts = pd.Timestamp(start_date, tz="UTC")
    end_ts = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)

    normalized_daily: dict[str, pd.DataFrame] = {
        sym: _normalize_utc_ohlcv(df)
        for sym, df in daily_bars.items()
        if df is not None and not df.empty
    }
    normalized_hourly: dict[str, pd.DataFrame] = {}
    if hourly_bars:
        normalized_hourly = {
            sym: _normalize_utc_ohlcv(df)
            for sym, df in hourly_bars.items()
            if df is not None and not df.empty
        }

    spy_df = normalized_daily[benchmark_symbol]
    spy_up_to_end = spy_df.loc[spy_df.index <= end_ts]
    spy_window = spy_up_to_end.loc[spy_up_to_end.index >= start_ts]
    if spy_window.empty:
        raise ValueError(
            f"No benchmark '{benchmark_symbol}' bars found in window {start_date}..{end_date}."
        )

    detector = regime_detector or RegimeDetector(confirmation_bars=confirmation_bars)
    # Classify strictly up to end_ts; RegimeDetector uses causal rolling/EWM indicators only.
    regime_snapshots = detector.classify_history(spy_up_to_end)
    regime_by_date: dict[pd.Timestamp, RegimeSnapshot] = {
        pd.Timestamp(snap.date).normalize(): snap for snap in regime_snapshots
    }

    # Pre-compute fast lookup tables per symbol for O(1) causal slicing.
    daily_date_to_pos: dict[str, dict[pd.Timestamp, int]] = {}
    for sym, df in normalized_daily.items():
        norm_dates = df.index.normalize()
        daily_date_to_pos[sym] = {d: i for i, d in enumerate(norm_dates)}

    hourly_date_to_end_pos: dict[str, dict[pd.Timestamp, int]] = {}
    for sym, df in normalized_hourly.items():
        norm_dates = df.index.normalize()
        end_map: dict[pd.Timestamp, int] = {}
        for i, d in enumerate(norm_dates):
            end_map[d] = i
        hourly_date_to_end_pos[sym] = end_map

    exclusion_set = {s.strip().upper() for s in (exclusions or [])}
    universe_symbols = [sym for sym in normalized_daily.keys() if sym.upper() not in exclusion_set]

    cash = float(initial_capital)
    peak_equity = float(initial_capital)
    start_of_day_equity = float(initial_capital)
    open_positions: dict[str, _SimPosition] = {}
    last_exit_day_idx: dict[str, int] = {}
    reentry_cooldown_days = 3
    num_trades = 0
    brake_tripped = False

    bot_equity_curve: list[float] = [float(initial_capital)]

    prev_spy = spy_df.loc[spy_df.index < start_ts]
    bh_base_price = (
        float(prev_spy["close"].iloc[-1])
        if not prev_spy.empty
        else float(spy_window["open"].iloc[0])
    )
    bh_equity_curve: list[float] = [float(initial_capital)]

    lookback_bars = 250

    for day_i, bar_ts in enumerate(spy_window.index):
        day_key = pd.Timestamp(bar_ts).normalize()
        spy_close = float(spy_window.loc[bar_ts, "close"])
        bh_equity_curve.append(float(initial_capital) * (spy_close / bh_base_price))

        snapshot = regime_by_date.get(day_key)
        active_regime = snapshot.active_regime if snapshot is not None else "nervous"
        strategy = STRATEGY_REGISTRY[active_regime]

        # 1. Manage exits and trailing stops on open positions.
        for sym in list(open_positions.keys()):
            pos = open_positions[sym]
            sym_daily = normalized_daily.get(sym)
            pos_idx = daily_date_to_pos.get(sym, {}).get(day_key)
            if sym_daily is None or pos_idx is None:
                continue

            row = sym_daily.iloc[pos_idx]
            bar_open = float(row["open"])
            bar_high = float(row["high"])
            bar_low = float(row["low"])
            bar_close = float(row["close"])

            pos.trading_days_held += 1
            pos.highest_high = max(pos.highest_high, bar_high)

            if sym in normalized_hourly and day_key in hourly_date_to_end_pos[sym]:
                h_end = hourly_date_to_end_pos[sym][day_key]
                entry_slice = normalized_hourly[sym].iloc[max(0, h_end - lookback_bars + 1) : h_end + 1]
            else:
                entry_slice = sym_daily.iloc[max(0, pos_idx - lookback_bars + 1) : pos_idx + 1]

            exit_signal = strategy.evaluate_exit(
                symbol=sym,
                hourly_df=entry_slice,
                entry_price=pos.entry_price,
                highest_high_since_entry=pos.highest_high,
                trading_days_held=pos.trading_days_held,
                current_stop=pos.stop_price,
            )

            if exit_signal.action == "EXIT":
                if exit_signal.stop_price is not None and exit_signal.target_price is None:
                    stop_level = float(exit_signal.stop_price)
                    if bar_low <= stop_level:
                        raw_exit = min(bar_open, stop_level) if bar_open < stop_level else stop_level
                    else:
                        raw_exit = bar_close
                elif exit_signal.target_price is not None:
                    target_level = float(exit_signal.target_price)
                    if bar_close >= target_level:
                        raw_exit = bar_close
                    elif bar_high >= target_level:
                        raw_exit = max(bar_open, target_level) if bar_open > target_level else target_level
                    else:
                        raw_exit = bar_close
                else:
                    raw_exit = bar_close

                fill_exit = max(0.01, raw_exit - slippage_per_share)
                fee = pos.shares * fee_per_share
                cash += (pos.shares * fill_exit) - fee
                num_trades += 1
                last_exit_day_idx[sym] = day_i
                del open_positions[sym]
            elif exit_signal.trailing_stop_price is not None:
                pos.stop_price = max(pos.stop_price, float(exit_signal.trailing_stop_price))

        # Helper for current mark-to-market price of held symbols.
        def _latest_close(symbol: str) -> float:
            idx = daily_date_to_pos.get(symbol, {}).get(day_key)
            df_sym = normalized_daily[symbol]
            if idx is not None:
                return float(df_sym.iloc[idx]["close"])
            prior = df_sym.loc[df_sym.index <= bar_ts]
            if not prior.empty:
                return float(prior["close"].iloc[-1])
            return open_positions[symbol].entry_price

        pre_entry_equity = cash + sum(
            pos.shares * _latest_close(sym) for sym, pos in open_positions.items()
        )
        peak_equity = max(peak_equity, pre_entry_equity)

        total_dd_frac = (peak_equity - pre_entry_equity) / peak_equity if peak_equity > 0 else 0.0
        if total_dd_frac >= max_total_drawdown_pct:
            brake_tripped = True

        daily_loss_hit = (
            start_of_day_equity > 0.0
            and ((pre_entry_equity - start_of_day_equity) / start_of_day_equity) <= -max_daily_loss_pct
        )

        # 2. Evaluate new entries if regime and risk brakes permit.
        if (
            snapshot is not None
            and not brake_tripped
            and not daily_loss_hit
            and active_regime != "free_fall"
            and len(open_positions) < max_open_positions
        ):
            candidates: list[tuple[float, str, int, Any]] = []
            for sym in universe_symbols:
                if sym in open_positions:
                    continue
                if sym in last_exit_day_idx and (day_i - last_exit_day_idx[sym]) < reentry_cooldown_days:
                    continue

                sym_daily = normalized_daily[sym]
                pos_idx = daily_date_to_pos.get(sym, {}).get(day_key)
                if pos_idx is None:
                    continue

                daily_slice = sym_daily.iloc[max(0, pos_idx - lookback_bars + 1) : pos_idx + 1]
                if sym in normalized_hourly and day_key in hourly_date_to_end_pos[sym]:
                    h_end = hourly_date_to_end_pos[sym][day_key]
                    entry_slice = normalized_hourly[sym].iloc[max(0, h_end - lookback_bars + 1) : h_end + 1]
                else:
                    entry_slice = daily_slice

                entry_signal = strategy.evaluate_entry(
                    symbol=sym,
                    hourly_df=entry_slice,
                    daily_df=daily_slice,
                )
                if (
                    entry_signal.action != "BUY"
                    or entry_signal.entry_price is None
                    or entry_signal.stop_price is None
                ):
                    continue

                mom20 = (
                    float(daily_slice["close"].iloc[-1] / daily_slice["close"].iloc[-21] - 1.0)
                    if len(daily_slice) >= 21
                    else 0.0
                )
                candidates.append((mom20, sym, pos_idx, entry_signal))

            # Rank simultaneous candidates by 20-day relative strength (strongest first).
            candidates.sort(key=lambda item: item[0], reverse=True)

            for _, sym, pos_idx, entry_signal in candidates:
                if len(open_positions) >= max_open_positions:
                    break

                risk_mult = REGIME_RISK_MULTIPLIERS.get(active_regime, entry_signal.risk_multiplier)
                effective_entry = float(entry_signal.entry_price) + slippage_per_share
                stop_p = float(entry_signal.stop_price)
                if risk_mult <= 0.0 or effective_entry <= stop_p or stop_p <= 0.0:
                    continue

                shares = calculate_position_size(
                    equity=pre_entry_equity,
                    entry_price=effective_entry,
                    stop_price=stop_p,
                    max_risk_pct=max_risk_per_trade_pct,
                    risk_multiplier=risk_mult,
                )
                per_share_cash_needed = effective_entry + fee_per_share
                affordable_shares = int(cash // per_share_cash_needed) if per_share_cash_needed > 0 else 0
                shares = min(shares, affordable_shares)
                if shares <= 0:
                    continue

                cash -= shares * effective_entry + shares * fee_per_share
                num_trades += 1
                bar_high = float(normalized_daily[sym].iloc[pos_idx]["high"])
                open_positions[sym] = _SimPosition(
                    symbol=sym,
                    shares=shares,
                    entry_price=effective_entry,
                    stop_price=stop_p,
                    highest_high=max(effective_entry, bar_high),
                    trading_days_held=0,
                    entry_regime=active_regime,
                )

        # 3. End-of-day mark-to-market equity update.
        eod_equity = cash + sum(
            pos.shares * _latest_close(sym) for sym, pos in open_positions.items()
        )
        peak_equity = max(peak_equity, eod_equity)
        if peak_equity > 0.0 and ((peak_equity - eod_equity) / peak_equity) >= max_total_drawdown_pct:
            brake_tripped = True

        bot_equity_curve.append(eod_equity)
        start_of_day_equity = eod_equity

    bot_ret, bot_dd, bot_sharpe, bot_calmar = _compute_curve_metrics(bot_equity_curve)
    bh_ret, bh_dd, bh_sharpe, bh_calmar = _compute_curve_metrics(bh_equity_curve)

    passed, failure_reason = _evaluate_window_pass_fail(
        window_name=window_name,
        bot_return_pct=bot_ret,
        bh_return_pct=bh_ret,
        bot_max_dd_pct=bot_dd,
        bh_max_dd_pct=bh_dd,
        max_total_drawdown_pct=max_total_drawdown_pct,
    )

    return WindowMetrics(
        window_name=window_name,
        bot_return_pct=bot_ret,
        bh_return_pct=bh_ret,
        bot_max_dd_pct=bot_dd,
        bh_max_dd_pct=bh_dd,
        bot_sharpe=bot_sharpe,
        bh_sharpe=bh_sharpe,
        bot_calmar=bot_calmar,
        bh_calmar=bh_calmar,
        num_trades=num_trades,
        passed=passed,
        failure_reason=failure_reason,
    )


def format_exam_table(windows: list[WindowMetrics]) -> str:
    """Render a clean Pass/Fail comparison table for Bot vs. Buy-and-Hold."""
    headers = (
        f"{'Window':<24} | {'Bot Ret':>8} | {'B&H Ret':>8} | "
        f"{'Bot DD':>7} | {'B&H DD':>7} | {'Bot Shrp':>8} | {'B&H Shrp':>8} | "
        f"{'Bot Calm':>8} | {'B&H Calm':>8} | {'Trades':>6} | {'Result':<6}"
    )
    divider = "-" * len(headers)
    lines = [divider, headers, divider]
    for w in windows:
        status = "PASS" if w.passed else "FAIL"
        lines.append(
            f"{w.window_name:<24} | "
            f"{w.bot_return_pct:>+7.2f}% | "
            f"{w.bh_return_pct:>+7.2f}% | "
            f"{w.bot_max_dd_pct:>6.2f}% | "
            f"{w.bh_max_dd_pct:>6.2f}% | "
            f"{w.bot_sharpe:>8.2f} | "
            f"{w.bh_sharpe:>8.2f} | "
            f"{w.bot_calmar:>8.2f} | "
            f"{w.bh_calmar:>8.2f} | "
            f"{w.num_trades:>6d} | "
            f"{status:<6}"
        )
    lines.append(divider)
    return "\n".join(lines)


def run_walk_forward_exam(
    daily_bars: dict[str, pd.DataFrame],
    hourly_bars: dict[str, pd.DataFrame] | None = None,
    windows: list[tuple[str, str, str]] | None = None,
    config: dict[str, Any] | None = None,
    slippage_per_share: float = 0.02,
    fee_per_share: float = 0.0005,
) -> ExamReport:
    """Execute the multi-window walk-forward exam and aggregate Pass/Fail verdict."""
    cfg = config or {}
    risk_cfg = cfg.get("risk", {})
    regime_cfg = cfg.get("regime", {})
    capital_cfg = cfg.get("capital", {})
    holding_cfg = cfg.get("holding_period", {})

    benchmark_symbol = str(regime_cfg.get("benchmark_symbol", "SPY"))
    initial_capital = float(capital_cfg.get("starting_usd", 10000.0))
    max_risk_per_trade_pct = float(risk_cfg.get("max_risk_per_trade_pct", 0.005))
    max_daily_loss_pct = float(risk_cfg.get("max_daily_loss_pct", 0.02))
    max_total_drawdown_pct = float(risk_cfg.get("max_total_drawdown_pct", 0.10))
    max_open_positions = int(risk_cfg.get("max_open_positions", 4))
    confirmation_bars = int(regime_cfg.get("confirmation_bars", 3))
    exclusions = list(cfg.get("exclusions", []))
    max_trading_days = int(holding_cfg.get("max_trading_days", 14))

    detector = RegimeDetector(
        confirmation_bars=confirmation_bars,
        sma_fast=int(regime_cfg.get("sma_fast", 50)),
        sma_slow=int(regime_cfg.get("sma_slow", 200)),
        atr_period=int(regime_cfg.get("atr_period", 14)),
        adx_period=int(regime_cfg.get("adx_period", 14)),
    )

    active_windows = windows if windows is not None else DEFAULT_WINDOWS
    results: list[WindowMetrics] = []
    failure_reasons: list[str] = []

    for window_name, start_date, end_date in active_windows:
        metrics = simulate_window(
            window_name=window_name,
            start_date=start_date,
            end_date=end_date,
            daily_bars=daily_bars,
            hourly_bars=hourly_bars,
            benchmark_symbol=benchmark_symbol,
            initial_capital=initial_capital,
            max_risk_per_trade_pct=max_risk_per_trade_pct,
            max_daily_loss_pct=max_daily_loss_pct,
            max_total_drawdown_pct=max_total_drawdown_pct,
            max_open_positions=max_open_positions,
            slippage_per_share=slippage_per_share,
            fee_per_share=fee_per_share,
            confirmation_bars=confirmation_bars,
            exclusions=exclusions,
            max_trading_days=max_trading_days,
            regime_detector=detector,
        )
        results.append(metrics)
        if not metrics.passed and metrics.failure_reason:
            failure_reasons.append(metrics.failure_reason)

    table_text = format_exam_table(results)
    passed = bool(results) and all(w.passed for w in results)
    return ExamReport(
        passed=passed,
        windows=results,
        failure_reasons=failure_reasons,
        table_text=table_text,
    )


def load_exam_data(
    config: dict[str, Any],
    data_feed: AlpacaDataFeed | None = None,
    start_date: str = "2019-01-01",
    end_date: str = "2026-12-31",
) -> dict[str, pd.DataFrame]:
    """Fetch real historical 1D bars for the configured universe via ``AlpacaDataFeed``."""
    feed = data_feed or AlpacaDataFeed()
    benchmark = str(config.get("regime", {}).get("benchmark_symbol", "SPY"))
    exclusions = {str(s).strip().upper() for s in config.get("exclusions", [])}

    symbols = [benchmark]
    for sym in config.get("universe", []):
        if sym not in symbols and sym.strip().upper() not in exclusions:
            symbols.append(sym)

    start_dt = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
    now_utc = datetime.now(timezone.utc) - timedelta(minutes=20)
    end_dt = min(
        datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc),
        now_utc,
    )

    daily_bars: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        res = feed.fetch_bars(sym, timeframe="1Day", start=start_dt, end=end_dt)
        daily_bars[sym] = res.df
    return daily_bars


def main(config_path: str | Path = "config.yaml") -> int:
    """CLI entry point for the 5+ year walk-forward backtest exam."""
    cfg_path = Path(config_path)
    if not cfg_path.exists():
        cfg_path = Path(__file__).resolve().parent / "config.yaml"

    with cfg_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    daily_bars = load_exam_data(config=config, start_date="2019-01-01", end_date="2026-12-31")
    report = run_walk_forward_exam(daily_bars=daily_bars, config=config)

    print(report.table_text)
    if not report.passed:
        print("\nREFUSING TO TRADE: Backtest exam failed.")
        for reason in report.failure_reasons:
            print(f" - {reason}")
        return 1

    print("\nEXAM PASSED: Bot cleared all walk-forward & 2022 bear market requirements.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
