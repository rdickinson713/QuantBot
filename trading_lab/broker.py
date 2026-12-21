"""Alpaca Paper Broker Adapter (Phase 2 Scaffold).

Wraps ``alpaca-py`` trading endpoints for account inspection, open-position
queries, bracket order submission (with mandatory stop-loss), and order
cancellation. Enforces paper-trading safety locks from ``config.yaml``.
"""

from __future__ import annotations

import os
from typing import Any


class AlpacaBroker:
    """Thin safety-locked wrapper around Alpaca's paper trading API."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Store configuration and validate that paper mode is locked."""
        self.config = config
        self.api_key = os.getenv("ALPACA_API_KEY", "")
        self.secret_key = os.getenv("ALPACA_SECRET_KEY", "")
        self.paper: bool = bool(config.get("broker", {}).get("paper", True))
        self.endpoint: str = config.get("broker", {}).get(
            "endpoint", "https://paper-api.alpaca.markets"
        )
        raise NotImplementedError("Phase 2: Initialize Alpaca TradingClient.")

    def get_account(self) -> dict[str, Any]:
        """Return account equity, cash, buying power, and daily P&L summary."""
        raise NotImplementedError("Phase 2: Fetch Alpaca paper account details.")

    def get_open_positions(self) -> list[dict[str, Any]]:
        """Return all currently open positions from Alpaca."""
        raise NotImplementedError("Phase 2: Fetch open positions from Alpaca.")

    def submit_bracket_order(
        self,
        symbol: str,
        qty: int,
        side: str,
        stop_loss_price: float,
        take_profit_price: float | None = None,
    ) -> dict[str, Any]:
        """Submit an order with a mandatory protective stop-loss."""
        raise NotImplementedError("Phase 2: Submit bracket order via Alpaca.")

    def close_position(self, symbol: str) -> dict[str, Any]:
        """Close an existing open position for ``symbol``."""
        raise NotImplementedError("Phase 2: Close open position via Alpaca.")

    def cancel_all_orders(self) -> None:
        """Cancel all open/pending orders as part of an emergency halt."""
        raise NotImplementedError("Phase 2: Cancel all pending orders via Alpaca.")
