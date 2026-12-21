"""Alpaca Paper-API Bracket and Stop Order Wrapper.

Provides a beginner-friendly, safety-locked wrapper around ``alpaca-py``'s
``TradingClient`` that strictly enforces paper trading against
``https://paper-api.alpaca.markets`` and attaches broker-side protective
stops to every entry order.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (
    GetOrdersRequest,
    MarketOrderRequest,
    ReplaceOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)
from dotenv import load_dotenv

PAPER_ALPACA_ENDPOINT = "https://paper-api.alpaca.markets"


class BrokerError(RuntimeError):
    """Raised when paper safety locks fail or broker operations encounter errors."""


@dataclass(frozen=True)
class AccountSnapshot:
    """Point-in-time summary of paper account equity and buying power."""

    equity: float
    cash: float
    last_equity: float
    today_pnl: float
    buying_power: float


@dataclass(frozen=True)
class PositionSnapshot:
    """Snapshot of a single currently open position."""

    symbol: str
    qty: int
    avg_entry_price: float
    current_price: float
    unrealized_pl: float


@dataclass(frozen=True)
class OrderResult:
    """Normalized confirmation returned after submitting an entry order."""

    order_id: str
    symbol: str
    qty: int
    side: str
    status: str
    stop_attached: bool
    stop_price: float | None


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    """Read an attribute or dictionary key from an Alpaca response or mock object."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _enum_to_str(value: Any) -> str:
    """Convert an Alpaca enum or string into a lowercase plain string."""
    if value is None:
        return ""
    raw = value.value if hasattr(value, "value") else str(value)
    return str(raw).lower()


def _is_stop_order(order: Any) -> bool:
    """Return True if the order represents a protective stop order."""
    order_type = _enum_to_str(
        _get_field(order, "order_type") or _get_field(order, "type")
    )
    if order_type in {"stop", "stop_limit", "trailing_stop"}:
        return True
    return _get_field(order, "stop_price") is not None


class AlpacaBroker:
    """Safety-locked wrapper around Alpaca's paper trading REST API."""

    def __init__(
        self,
        mode: str = "paper",
        endpoint: str = PAPER_ALPACA_ENDPOINT,
        api_key: str | None = None,
        secret_key: str | None = None,
        client: Any = None,
    ) -> None:
        """Initialize the broker after verifying strict paper-trading locks.

        Args:
            mode: Must be ``"paper"``. Any other value raises ``BrokerError``.
            endpoint: Must match ``PAPER_ALPACA_ENDPOINT`` after trimming
                whitespace and trailing slashes.
            api_key: Optional explicit Alpaca API key (falls back to ``ALPACA_API_KEY``).
            secret_key: Optional explicit Alpaca secret key (falls back to ``ALPACA_SECRET_KEY``).
            client: Optional pre-built or mock client for unit testing.
        """
        if mode != "paper":
            raise BrokerError(
                f"Safety lock: AlpacaBroker only permits mode='paper' (got {mode!r})."
            )

        normalized_endpoint = endpoint.strip().rstrip("/") if isinstance(endpoint, str) else ""
        if normalized_endpoint != PAPER_ALPACA_ENDPOINT:
            raise BrokerError(
                "Safety lock: AlpacaBroker only permits paper endpoint "
                f"{PAPER_ALPACA_ENDPOINT!r} (got {endpoint!r})."
            )

        self.mode = mode
        self.endpoint = normalized_endpoint

        if client is not None:
            self.client = client
            return

        load_dotenv()
        resolved_api_key = (api_key if api_key is not None else os.getenv("ALPACA_API_KEY", "")).strip()
        resolved_secret_key = (
            secret_key if secret_key is not None else os.getenv("ALPACA_SECRET_KEY", "")
        ).strip()

        if not resolved_api_key or not resolved_secret_key:
            raise BrokerError(
                "Missing Alpaca paper credentials: set ALPACA_API_KEY and ALPACA_SECRET_KEY."
            )

        self.client = TradingClient(resolved_api_key, resolved_secret_key, paper=True)

    def get_account_snapshot(self) -> AccountSnapshot:
        """Fetch current account balances and compute today's P&L."""
        try:
            account = self.client.get_account()
            equity = float(_get_field(account, "equity"))
            cash = float(_get_field(account, "cash"))
            last_equity = float(_get_field(account, "last_equity"))
            buying_power = float(_get_field(account, "buying_power"))
        except BrokerError:
            raise
        except Exception as exc:
            raise BrokerError(f"Failed to fetch Alpaca account snapshot: {exc}") from exc

        return AccountSnapshot(
            equity=equity,
            cash=cash,
            last_equity=last_equity,
            today_pnl=equity - last_equity,
            buying_power=buying_power,
        )

    def get_open_positions(self) -> list[PositionSnapshot]:
        """Fetch all currently open positions from the paper account."""
        try:
            raw_positions = self.client.get_all_positions()
            snapshots: list[PositionSnapshot] = []
            for pos in raw_positions:
                snapshots.append(
                    PositionSnapshot(
                        symbol=str(_get_field(pos, "symbol")),
                        qty=int(float(_get_field(pos, "qty"))),
                        avg_entry_price=float(_get_field(pos, "avg_entry_price")),
                        current_price=float(_get_field(pos, "current_price")),
                        unrealized_pl=float(_get_field(pos, "unrealized_pl")),
                    )
                )
            return snapshots
        except BrokerError:
            raise
        except Exception as exc:
            raise BrokerError(f"Failed to fetch open positions: {exc}") from exc

    def submit_bracket_entry(
        self,
        symbol: str,
        qty: int,
        stop_price: float,
        take_profit_price: float | None = None,
    ) -> OrderResult:
        """Submit a market BUY entry with a mandatory broker-side stop-loss leg.

        Uses ``OrderClass.BRACKET`` when ``take_profit_price`` is provided, or
        ``OrderClass.OTO`` (One-Triggers-Other) when only a stop-loss is attached.
        """
        clean_symbol = symbol.strip().upper() if isinstance(symbol, str) else ""
        if not clean_symbol:
            raise ValueError("symbol must be a non-empty ticker string.")

        if isinstance(qty, bool) or not isinstance(qty, int) or qty <= 0:
            raise ValueError(f"qty must be a positive integer (got {qty!r}).")

        if not math.isfinite(stop_price) or stop_price <= 0:
            raise ValueError(f"stop_price must be a positive finite number (got {stop_price!r}).")

        rounded_stop = round(float(stop_price), 2)
        if rounded_stop <= 0:
            raise ValueError(f"stop_price rounds to non-positive value ({rounded_stop!r}).")

        stop_loss = StopLossRequest(stop_price=rounded_stop)

        if take_profit_price is not None:
            if not math.isfinite(take_profit_price) or take_profit_price <= 0:
                raise ValueError(
                    f"take_profit_price must be a positive finite number (got {take_profit_price!r})."
                )
            rounded_tp = round(float(take_profit_price), 2)
            order_request = MarketOrderRequest(
                symbol=clean_symbol,
                qty=qty,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
                order_class=OrderClass.BRACKET,
                take_profit=TakeProfitRequest(limit_price=rounded_tp),
                stop_loss=stop_loss,
            )
        else:
            order_request = MarketOrderRequest(
                symbol=clean_symbol,
                qty=qty,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
                order_class=OrderClass.OTO,
                stop_loss=stop_loss,
            )

        try:
            submitted = self.client.submit_order(order_request)
        except BrokerError:
            raise
        except Exception as exc:
            raise BrokerError(f"Failed to submit bracket entry for {clean_symbol}: {exc}") from exc

        return OrderResult(
            order_id=str(_get_field(submitted, "id")),
            symbol=str(_get_field(submitted, "symbol", clean_symbol)),
            qty=int(float(_get_field(submitted, "qty", qty) or qty)),
            side=_enum_to_str(_get_field(submitted, "side", OrderSide.BUY)),
            status=_enum_to_str(_get_field(submitted, "status", "accepted")),
            stop_attached=True,
            stop_price=rounded_stop,
        )

    def update_trailing_stop(self, symbol: str, new_stop_price: float) -> bool:
        """Ratchet an open SELL protective stop upward for ``symbol``.

        Never widens (lowers) an existing stop. Returns ``True`` only when an
        open SELL stop order is found and replaced with a strictly higher stop price.
        """
        clean_symbol = symbol.strip().upper() if isinstance(symbol, str) else ""
        if not clean_symbol:
            raise ValueError("symbol must be a non-empty ticker string.")

        if not math.isfinite(new_stop_price) or new_stop_price <= 0:
            raise ValueError(
                f"new_stop_price must be a positive finite number (got {new_stop_price!r})."
            )

        rounded_new = round(float(new_stop_price), 2)

        try:
            open_orders = self.client.get_orders(
                GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[clean_symbol])
            )
        except BrokerError:
            raise
        except Exception as exc:
            raise BrokerError(f"Failed to fetch open orders for {clean_symbol}: {exc}") from exc

        for order in open_orders:
            order_symbol = str(_get_field(order, "symbol", "")).strip().upper()
            if order_symbol != clean_symbol:
                continue

            if _enum_to_str(_get_field(order, "side")) != "sell":
                continue

            if not _is_stop_order(order):
                continue

            raw_current_stop = _get_field(order, "stop_price")
            if raw_current_stop is None:
                continue

            current_stop = float(raw_current_stop)
            if rounded_new <= current_stop:
                return False

            order_id = _get_field(order, "id")
            try:
                self.client.replace_order_by_id(
                    order_id,
                    ReplaceOrderRequest(stop_price=rounded_new),
                )
            except BrokerError:
                raise
            except Exception as exc:
                raise BrokerError(
                    f"Failed to replace stop order {order_id} for {clean_symbol}: {exc}"
                ) from exc

            return True

        return False

    def close_position(self, symbol: str) -> bool:
        """Close the open position for ``symbol`` via Alpaca."""
        clean_symbol = symbol.strip().upper() if isinstance(symbol, str) else ""
        if not clean_symbol:
            raise ValueError("symbol must be a non-empty ticker string.")

        try:
            self.client.close_position(clean_symbol)
            return True
        except BrokerError:
            raise
        except Exception as exc:
            raise BrokerError(f"Failed to close position for {clean_symbol}: {exc}") from exc

    def cancel_open_entry_orders(self) -> int:
        """Cancel all open BUY entry orders while preserving SELL protective stops.

        Returns:
            Number of open BUY entry orders cancelled.
        """
        try:
            open_orders = self.client.get_orders(
                GetOrdersRequest(status=QueryOrderStatus.OPEN)
            )
        except BrokerError:
            raise
        except Exception as exc:
            raise BrokerError(f"Failed to fetch open orders for cancellation: {exc}") from exc

        cancelled_count = 0
        for order in open_orders:
            if _enum_to_str(_get_field(order, "side")) != "buy":
                continue

            order_id = _get_field(order, "id")
            try:
                self.client.cancel_order_by_id(order_id)
            except BrokerError:
                raise
            except Exception as exc:
                raise BrokerError(f"Failed to cancel open entry order {order_id}: {exc}") from exc

            cancelled_count += 1

        return cancelled_count
