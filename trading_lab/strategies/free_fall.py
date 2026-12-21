"""Playbook 4: FREE_FALL Regime Strategy (Phase 2 Scaffold).

Market Context
--------------
Active when SPY daily volatility spikes (`ATR% >= 2.5%`) or experiences a sharp
selloff (`3-day drop >= 5.0%`), indicating market stress or crash conditions.

Playbook Specification
----------------------
- **Risk Allocation**: 0% (`$0.00` — NO new long entries permitted; stay in
  cash to preserve capital).
- **Entry (1H bars)**: Disabled. Always returns ``None`` (no new positions).
- **Initial Stop**: Not applicable for new entries; existing open positions
  from prior regimes must tighten protective stops or flatten immediately.
- **Exit**:
  - Defensive de-risking of any inherited open positions (tighten trailing
    stop or exit on 1H breakdown / failed bounce) until regime stabilizes.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

REGIME_NAME = "free_fall"
RISK_ALLOCATION_PCT = 0.00  # 0% risk ($0 — capital preservation / cash mode)
BASE_RISK_USD = 0.0


def evaluate_entry(
    symbol: str,
    bars_1h: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Evaluate entry during FREE_FALL (Phase 2: always blocks new entries)."""
    raise NotImplementedError("Phase 2: Implement free_fall entry block (returns None).")


def calculate_initial_stop(
    bars_1h: pd.DataFrame,
    entry_price: float,
) -> float:
    """Compute defensive stop tightening for inherited positions if applicable."""
    raise NotImplementedError("Phase 2: Implement free_fall defensive stop logic.")


def evaluate_exit(
    symbol: str,
    bars_1h: pd.DataFrame,
    position: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Evaluate protective flattening/tightening for existing positions in FREE_FALL."""
    raise NotImplementedError("Phase 2: Implement free_fall defensive exit logic.")
