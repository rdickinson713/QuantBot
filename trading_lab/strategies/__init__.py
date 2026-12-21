"""Regime-specific swing trading strategy playbooks (Phase 2 scaffolds).

Each module corresponds to one of the four market regimes classified by
``regime_detector.py``:
- ``calm``: Trend pullback / breakout continuation (100% risk = $50 max)
- ``ranging``: Mean-reversion near support/range floor (100% risk = $50 max)
- ``nervous``: Selective defensive rebound with half size (50% risk = $25 max)
- ``free_fall``: Capital preservation / cash mode (0% risk = $0, no new entries)
"""

from strategies import calm, free_fall, nervous, ranging

STRATEGY_REGISTRY = {
    "calm": calm,
    "ranging": ranging,
    "nervous": nervous,
    "free_fall": free_fall,
}

__all__ = [
    "calm",
    "ranging",
    "nervous",
    "free_fall",
    "STRATEGY_REGISTRY",
]
