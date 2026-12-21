"""Pytest suite for AlpacaBroker safety locks/orders and TradingLogger CSV auditing."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
from types import SimpleNamespace

from alpaca.trading.enums import OrderClass, OrderSide, QueryOrderStatus
import pytest

TRADING_LAB_DIR = Path(__file__).resolve().parent.parent
if str(TRADING_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(TRADING_LAB_DIR))

from broker import (  # noqa: E402
    PAPER_ALPACA_ENDPOINT,
    AccountSnapshot,
    AlpacaBroker,
    BrokerError,
    OrderResult,
    PositionSnapshot,
)
from logger import (  # noqa: E402
    BRAKE_CHECKS_COLUMNS,
    REGIMES_COLUMNS,
    TRADES_COLUMNS,
    TradingLogger,
)


class FakeTradingClient:
    """In-memory mock of alpaca.trading.client.TradingClient for unit tests."""

    def __init__(self) -> None:
        self.account = SimpleNamespace(
            equity="10250.00",
            cash="5250.00",
            last_equity="10000.00",
            buying_power="15500.00",
        )
        self.positions: list[SimpleNamespace] = [
            SimpleNamespace(
                symbol="SPY",
                qty="10",
                avg_entry_price="500.00",
                current_price="505.00",
                unrealized_pl="50.00",
            )
        ]
        self.orders: list[SimpleNamespace] = []
        self.submitted_requests: list[object] = []
        self.replaced_calls: list[tuple[str, object]] = []
        self.cancelled_ids: list[str] = []
        self.closed_symbols: list[str] = []
        self.last_get_orders_filter: object = None

    def get_account(self) -> SimpleNamespace:
        return self.account

    def get_all_positions(self) -> list[SimpleNamespace]:
        return list(self.positions)

    def submit_order(self, order_data: object) -> SimpleNamespace:
        self.submitted_requests.append(order_data)
        return SimpleNamespace(
            id=f"ord-{len(self.submitted_requests)}",
            symbol=getattr(order_data, "symbol"),
            qty=str(getattr(order_data, "qty")),
            side=getattr(order_data, "side"),
            status="accepted",
        )

    def get_orders(self, filter: object = None) -> list[SimpleNamespace]:
        self.last_get_orders_filter = filter
        symbols = getattr(filter, "symbols", None)
        if symbols:
            allowed = {s.upper() for s in symbols}
            return [o for o in self.orders if o.symbol.upper() in allowed]
        return list(self.orders)

    def replace_order_by_id(self, order_id: str, order_data: object) -> SimpleNamespace:
        self.replaced_calls.append((order_id, order_data))
        for order in self.orders:
            if order.id == order_id:
                order.stop_price = str(getattr(order_data, "stop_price"))
                return order
        raise AssertionError(f"Unknown order_id {order_id}")

    def cancel_order_by_id(self, order_id: str) -> None:
        self.cancelled_ids.append(order_id)

    def close_position(self, symbol: str) -> SimpleNamespace:
        self.closed_symbols.append(symbol)
        return SimpleNamespace(id="close-1", symbol=symbol)


def test_broker_rejects_live_mode_and_non_paper_endpoints() -> None:
    fake_client = FakeTradingClient()

    with pytest.raises(BrokerError, match="mode='paper'"):
        AlpacaBroker(mode="live", endpoint=PAPER_ALPACA_ENDPOINT, client=fake_client)

    with pytest.raises(BrokerError, match="paper endpoint"):
        AlpacaBroker(
            mode="paper",
            endpoint="https://api.alpaca.markets",
            client=fake_client,
        )

    with pytest.raises(BrokerError, match="paper endpoint"):
        AlpacaBroker(
            mode="paper",
            endpoint="https://paper-api.alpaca.markets/v2",
            client=fake_client,
        )

    # Trailing slash and surrounding whitespace on the paper endpoint are allowed.
    broker = AlpacaBroker(
        mode="paper",
        endpoint=f"  {PAPER_ALPACA_ENDPOINT}/  ",
        client=fake_client,
    )
    assert broker.endpoint == PAPER_ALPACA_ENDPOINT


def test_broker_requires_env_keys_when_client_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("broker.load_dotenv", lambda: False)
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)

    with pytest.raises(BrokerError, match="ALPACA_API_KEY"):
        AlpacaBroker(mode="paper", endpoint=PAPER_ALPACA_ENDPOINT)


def test_account_snapshot_positions_and_close_position() -> None:
    fake_client = FakeTradingClient()
    broker = AlpacaBroker(client=fake_client)

    snap = broker.get_account_snapshot()
    assert snap == AccountSnapshot(
        equity=10250.0,
        cash=5250.0,
        last_equity=10000.0,
        today_pnl=250.0,
        buying_power=15500.0,
    )

    positions = broker.get_open_positions()
    assert positions == [
        PositionSnapshot(
            symbol="SPY",
            qty=10,
            avg_entry_price=500.0,
            current_price=505.0,
            unrealized_pl=50.0,
        )
    ]

    assert broker.close_position("spy") is True
    assert fake_client.closed_symbols == ["SPY"]


def test_submit_bracket_entry_submits_oto_and_bracket_with_stop_attached() -> None:
    fake_client = FakeTradingClient()
    broker = AlpacaBroker(client=fake_client)

    # Without take_profit_price -> OTO with StopLossRequest.
    oto_result = broker.submit_bracket_entry("spy", qty=15, stop_price=492.345)
    assert oto_result == OrderResult(
        order_id="ord-1",
        symbol="SPY",
        qty=15,
        side="buy",
        status="accepted",
        stop_attached=True,
        stop_price=492.35,
    )
    oto_req = fake_client.submitted_requests[0]
    assert oto_req.order_class == OrderClass.OTO
    assert oto_req.side == OrderSide.BUY
    assert oto_req.stop_loss.stop_price == 492.35
    assert oto_req.take_profit is None

    # With take_profit_price -> BRACKET with TakeProfitRequest + StopLossRequest.
    bracket_result = broker.submit_bracket_entry(
        "QQQ", qty=8, stop_price=440.124, take_profit_price=475.678
    )
    assert bracket_result == OrderResult(
        order_id="ord-2",
        symbol="QQQ",
        qty=8,
        side="buy",
        status="accepted",
        stop_attached=True,
        stop_price=440.12,
    )
    bracket_req = fake_client.submitted_requests[1]
    assert bracket_req.order_class == OrderClass.BRACKET
    assert bracket_req.stop_loss.stop_price == 440.12
    assert bracket_req.take_profit.limit_price == 475.68


def test_submit_bracket_entry_validates_qty_and_stop_price() -> None:
    broker = AlpacaBroker(client=FakeTradingClient())

    with pytest.raises(ValueError, match="qty"):
        broker.submit_bracket_entry("SPY", qty=0, stop_price=100.0)

    with pytest.raises(ValueError, match="qty"):
        broker.submit_bracket_entry("SPY", qty=-5, stop_price=100.0)

    with pytest.raises(ValueError, match="stop_price"):
        broker.submit_bracket_entry("SPY", qty=5, stop_price=0.0)

    with pytest.raises(ValueError, match="stop_price"):
        broker.submit_bracket_entry("SPY", qty=5, stop_price=-10.0)


def test_cancel_open_entry_orders_cancels_buy_only_and_preserves_sell_stops() -> None:
    fake_client = FakeTradingClient()
    fake_client.orders = [
        SimpleNamespace(
            id="buy-entry-1",
            symbol="SPY",
            side=OrderSide.BUY,
            order_type="market",
            stop_price=None,
        ),
        SimpleNamespace(
            id="sell-stop-1",
            symbol="QQQ",
            side=OrderSide.SELL,
            order_type="stop",
            stop_price="450.00",
        ),
        SimpleNamespace(
            id="buy-entry-2",
            symbol="AAPL",
            side=OrderSide.BUY,
            order_type="limit",
            stop_price=None,
        ),
        SimpleNamespace(
            id="sell-stop-2",
            symbol="MSFT",
            side=OrderSide.SELL,
            order_type="stop_limit",
            stop_price="410.00",
        ),
    ]
    broker = AlpacaBroker(client=fake_client)

    cancelled = broker.cancel_open_entry_orders()

    assert cancelled == 2
    assert fake_client.last_get_orders_filter.status == QueryOrderStatus.OPEN
    assert fake_client.cancelled_ids == ["buy-entry-1", "buy-entry-2"]
    assert "sell-stop-1" not in fake_client.cancelled_ids
    assert "sell-stop-2" not in fake_client.cancelled_ids


def test_update_trailing_stop_ratchets_up_only_and_refuses_to_lower() -> None:
    fake_client = FakeTradingClient()
    fake_client.orders = [
        SimpleNamespace(
            id="buy-1",
            symbol="SPY",
            side=OrderSide.BUY,
            order_type="market",
            stop_price=None,
        ),
        SimpleNamespace(
            id="stop-1",
            symbol="SPY",
            side=OrderSide.SELL,
            order_type="stop",
            stop_price="495.00",
        ),
    ]
    broker = AlpacaBroker(client=fake_client)

    # Lower or equal stop must be rejected (never widen a stop).
    assert broker.update_trailing_stop("SPY", 494.50) is False
    assert broker.update_trailing_stop("SPY", 495.00) is False
    assert fake_client.replaced_calls == []

    # Strictly higher stop ratchets upward.
    assert broker.update_trailing_stop("spy", 498.256) is True
    assert len(fake_client.replaced_calls) == 1
    replaced_id, replace_req = fake_client.replaced_calls[0]
    assert replaced_id == "stop-1"
    assert replace_req.stop_price == 498.26

    # Subsequent lower stop relative to new 498.26 is also rejected.
    assert broker.update_trailing_stop("SPY", 497.00) is False
    assert len(fake_client.replaced_calls) == 1

    # Symbol with no open SELL stop order returns False.
    assert broker.update_trailing_stop("NVDA", 120.00) is False


def test_trading_logger_creates_headers_once_and_filters_by_date(tmp_path: Path) -> None:
    nested_dir = tmp_path / "nested_logs"
    logger = TradingLogger(data_dir=nested_dir)

    # Directory and files are created lazily on write; reading empty returns [].
    assert not nested_dir.exists()
    assert logger.read_trades() == []
    assert logger.read_regimes() == []
    assert logger.read_brake_checks() == []

    # Log two trades on different dates.
    logger.log_trade(
        symbol="SPY",
        side="buy",
        qty=10,
        price=500.0,
        stop_price=495.0,
        regime="calm",
        pnl=0.0,
        order_id="ord-1",
        notes="entry",
        timestamp_utc="2026-12-20T14:35:00+00:00",
    )
    logger.log_trade(
        symbol="QQQ",
        side="sell",
        qty=5,
        price=460.0,
        stop_price=None,
        regime="nervous",
        pnl=125.5,
        order_id="ord-2",
        notes="exit",
        timestamp_utc="2026-12-21T15:00:00+00:00",
    )

    with logger.trades_path.open("r", newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.reader(handle))
    assert raw_rows[0] == TRADES_COLUMNS
    assert len(raw_rows) == 3  # 1 header + 2 data rows (no duplicate headers)

    all_trades = logger.read_trades()
    assert len(all_trades) == 2
    assert all_trades[1]["stop_price"] == ""

    dec20_trades = logger.read_trades(date_str="2026-12-20")
    assert len(dec20_trades) == 1
    assert dec20_trades[0]["symbol"] == "SPY"

    # Log regimes on two dates.
    logger.log_regime(
        date="2026-12-20",
        raw_regime="calm",
        active_regime="calm",
        candidate_regime="calm",
        streak=3,
        reason="SMA50 rising and low ATR",
        format_line="REGIME: calm | WHY: SMA50 rising and low ATR | STREAK: 3/3 bars",
        timestamp_utc="2026-12-20T21:05:00+00:00",
    )
    logger.log_regime(
        date="2026-12-21",
        raw_regime="nervous",
        active_regime="calm",
        candidate_regime="nervous",
        streak=1,
        reason="ATR elevated",
        format_line="REGIME: calm | WHY: ATR elevated | STREAK: 1/3 bars",
        timestamp_utc="2026-12-21T21:05:00+00:00",
    )

    with logger.regimes_path.open("r", newline="", encoding="utf-8") as handle:
        regime_raw = list(csv.reader(handle))
    assert regime_raw[0] == REGIMES_COLUMNS
    assert len(regime_raw) == 3
    assert len(logger.read_regimes()) == 2
    dec21_regimes = logger.read_regimes(date_str="2026-12-21")
    assert len(dec21_regimes) == 1
    assert dec21_regimes[0]["candidate_regime"] == "nervous"

    # Log brake checks on two dates.
    logger.log_brake_check(
        symbol="SPY",
        allowed=True,
        failed_checks=[],
        paused=False,
        manual_reset_required=False,
        reasons=[],
        timestamp_utc="2026-12-20T14:30:00+00:00",
    )
    logger.log_brake_check(
        symbol="NVDA",
        allowed=False,
        failed_checks=["daily_loss", "data_freshness"],
        paused=True,
        manual_reset_required=False,
        reasons=["Daily loss >= 2.0%", "Data older than 15m"],
        timestamp_utc="2026-12-21T15:10:00+00:00",
    )

    with logger.brake_checks_path.open("r", newline="", encoding="utf-8") as handle:
        brake_raw = list(csv.reader(handle))
    assert brake_raw[0] == BRAKE_CHECKS_COLUMNS
    assert len(brake_raw) == 3
    assert len(logger.read_brake_checks()) == 2
    dec21_checks = logger.read_brake_checks(date_str="2026-12-21")
    assert len(dec21_checks) == 1
    assert dec21_checks[0]["symbol"] == "NVDA"
    assert dec21_checks[0]["allowed"] == "False"
    assert "daily_loss" in dec21_checks[0]["failed_checks"]


def test_trading_logger_defaults_to_data_dir_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_dir = tmp_path / "env_data"
    monkeypatch.setenv("DATA_DIR", str(env_dir))

    logger = TradingLogger()
    logger.log_trade(symbol="AAPL", side="buy", qty=2, price=200.0)

    assert (env_dir / "trades.csv").exists()
    assert len(logger.read_trades()) == 1
