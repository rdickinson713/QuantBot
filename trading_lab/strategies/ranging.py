"""Playbook 2: RANGING Regime Strategy (Phase 2 Scaffold).

Market Context
--------------
Active when SPY trades within `+/- 2.5%` of its benchmark SMA band with weak
trend strength (`ADX <= 20.0`), indicating sideways consolidation.

Playbook Specification
----------------------
- **Risk Allocation**: 100% of base per-trade budget (`$50.00` on `$10,000`
  account, i.e. `0.5%` equity risk).
- **Entry (1H bars)**: Mean-reversion setup near the lower boundary of the
  established range (e.g., oversold RSI / lower Bollinger or range support
  rejection candle on 1H bars).
- **Initial Stop**: Just below the range support floor (`support - 0.5 * ATR`
  or recent 1H swing low) to invalidate the range thesis cleanly if broken.
- **Exit**:
  - Take profit near the range midpoint or upper resistance band (typically
    `1.5R` to `2.0R`), OR
  - Stop-loss hit if range breaks down, OR
  - Time stop at `max_trading_days = 14` (respecting `min_trading_days = 2`
    for normal signal exits).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

REGIME_NAME = "ranging"
RISK_ALLOCATION_PCT = 1.00  # 100% of base trade risk ($50 on $10k)
BASE_RISK_USD = 50.0


def evaluate_entry(
    symbol: str,
    bars_1h: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Check if ``symbol`` has a valid RANGING mean-reversion entry on 1H bars."""
    raise NotImplementedError("Phase 2: Implement ranging regime entry logic.")


def calculate_initial_stop(
    bars_1h: pd.DataFrame,
    entry_price: float,
) -> float:
    """Compute the initial protective stop-loss price below range support."""
    raise NotImplementedError("Phase 2: Implement ranging initial stop calculation.")


def evaluate_exit(
    symbol: str,
    bars_1h: pd.DataFrame,
    position: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Evaluate whether an open RANGING position reached target or exit rules."""
    raise NotImplementedError("Phase 2: Implement ranging regime exit logic.")
