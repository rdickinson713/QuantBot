"""Playbook 1: CALM Regime Strategy (Phase 2 Scaffold).

Market Context
--------------
Active when SPY daily volatility is low (`ATR% <= 1.2%`) and price shows a
healthy, orderly uptrend.

Playbook Specification
----------------------
- **Risk Allocation**: 100% of base per-trade budget (`$50.00` on `$10,000`
  account, i.e. `0.5%` equity risk).
- **Entry (1H bars)**: Pullback into the rising short-term moving average /
  support zone followed by a bullish 1H momentum trigger (e.g., close back
  above the prior 1H high or EMA with confirming volume).
- **Initial Stop**: Below the recent 1H swing low minus a small ATR buffer
  (`1.0 * ATR_1H` or structural swing low), guaranteeing positive risk distance.
- **Exit**:
  - Target take-profit at `2.0R` to `3.0R` reward-to-risk, OR
  - Trailing stop beneath higher swing lows / fast EMA break, OR
  - Time stop at `max_trading_days = 14` (minimum hold `2` trading days unless
    stopped out).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

REGIME_NAME = "calm"
RISK_ALLOCATION_PCT = 1.00  # 100% of base trade risk ($50 on $10k)
BASE_RISK_USD = 50.0


def evaluate_entry(
    symbol: str,
    bars_1h: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Check if ``symbol`` has a valid CALM regime entry signal on 1H bars.

    Returns a signal dict (`symbol`, `side`, `entry_price`, `stop_price`,
    `take_profit`, `reason`) or ``None`` if no setup is present.
    """
    raise NotImplementedError("Phase 2: Implement calm regime entry logic.")


def calculate_initial_stop(
    bars_1h: pd.DataFrame,
    entry_price: float,
) -> float:
    """Compute the initial protective stop-loss price for a CALM setup."""
    raise NotImplementedError("Phase 2: Implement calm initial stop calculation.")


def evaluate_exit(
    symbol: str,
    bars_1h: pd.DataFrame,
    position: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Evaluate whether an open CALM position should be exited or trailed."""
    raise NotImplementedError("Phase 2: Implement calm regime exit logic.")
