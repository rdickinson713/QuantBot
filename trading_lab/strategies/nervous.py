"""Playbook 3: NERVOUS Regime Strategy (Phase 2 Scaffold).

Market Context
--------------
Active when SPY daily volatility is elevated (`1.2% < ATR% <= 2.5%`), signaling
choppy price action and heightened macro sensitivity.

Playbook Specification
----------------------
- **Risk Allocation**: 50% of base per-trade budget (`$25.00` on `$10,000`
  account, i.e. `0.25%` equity risk — half size to protect capital).
- **Entry (1H bars)**: Higher-conviction selective setups only (e.g., strong
  relative-strength leaders reclaiming key 1H support/VWAP after a shakeout,
  avoiding weak laggards).
- **Initial Stop**: Wider volatility-adjusted stop (`1.5 * ATR_1H` below swing
  low) paired with half dollar risk so share count scales down automatically.
- **Exit**:
  - Faster profit-taking at `1.5R` (or scaling out at `1.5R` with breakeven
    stop on remainder), OR
  - Immediate exit if regime transitions to `free_fall`, OR
  - Time stop tightened within the `2` to `14` trading day window.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

REGIME_NAME = "nervous"
RISK_ALLOCATION_PCT = 0.50  # 50% of base trade risk ($25 on $10k)
BASE_RISK_USD = 25.0


def evaluate_entry(
    symbol: str,
    bars_1h: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Check if ``symbol`` has a high-conviction NERVOUS entry on 1H bars."""
    raise NotImplementedError("Phase 2: Implement nervous regime entry logic.")


def calculate_initial_stop(
    bars_1h: pd.DataFrame,
    entry_price: float,
) -> float:
    """Compute the volatility-adjusted initial stop-loss for a NERVOUS setup."""
    raise NotImplementedError("Phase 2: Implement nervous initial stop calculation.")


def evaluate_exit(
    symbol: str,
    bars_1h: pd.DataFrame,
    position: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Evaluate defensive exits or profit-taking for an open NERVOUS position."""
    raise NotImplementedError("Phase 2: Implement nervous regime exit logic.")
