"""Unit tests for trading_lab.data_feed."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

TRADING_LAB_DIR = Path(__file__).resolve().parents[1]
if str(TRADING_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(TRADING_LAB_DIR))

from data_feed import (  # noqa: E402
    AlpacaDataFeed,
    BarFeedResult,
    DataFeedError,
    is_data_fresh,
    is_market_hours,
)

ET = ZoneInfo("America/New_York")


class FakeBarSet:
    """Minimal mock mimicking alpaca-py's BarSet `.df` MultiIndex output."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df


class FakeStockHistoricalDataClient:
    """Mock Alpaca historical client for deterministic unit tests."""

    def __init__(
        self,
        bars_response: object = None,
        quote_response: object = None,
        bars_error: Exception | None = None,
        quote_error: Exception | None = None,
    ) -> None:
        self._bars_response = bars_response
        self._quote_response = quote_response
        self._bars_error = bars_error
        self._quote_error = quote_error
        self.last_bars_request = None
        self.last_quote_request = None

    def get_stock_bars(self, request_params):  # type: ignore[no-untyped-def]
        self.last_bars_request = request_params
        if self._bars_error is not None:
            raise self._bars_error
        return self._bars_response

    def get_stock_latest_quote(self, request_params):  # type: ignore[no-untyped-def]
        self.last_quote_request = request_params
        if self._quote_error is not None:
            raise self._quote_error
        return self._quote_response


def test_is_market_hours_weekday_inside() -> None:
    # Wednesday 2026-01-14 at 10:30 AM ET -> open
    dt_open = datetime(2026, 1, 14, 10, 30, tzinfo=ET).astimezone(timezone.utc)
    assert is_market_hours(dt_open) is True

    # Exact market open (09:30 ET) -> open
    dt_exact_open = datetime(2026, 1, 14, 9, 30, tzinfo=ET).astimezone(timezone.utc)
    assert is_market_hours(dt_exact_open) is True


def test_is_market_hours_weekday_outside() -> None:
    # Pre-market 09:29 ET -> closed
    dt_pre = datetime(2026, 1, 14, 9, 29, tzinfo=ET).astimezone(timezone.utc)
    assert is_market_hours(dt_pre) is False

    # Exact market close 16:00 ET -> closed
    dt_close = datetime(2026, 1, 14, 16, 0, tzinfo=ET).astimezone(timezone.utc)
    assert is_market_hours(dt_close) is False

    # After hours 19:00 ET -> closed
    dt_after = datetime(2026, 1, 14, 19, 0, tzinfo=ET).astimezone(timezone.utc)
    assert is_market_hours(dt_after) is False


def test_is_market_hours_weekend() -> None:
    # Saturday 11:00 ET -> closed
    sat = datetime(2026, 1, 17, 11, 0, tzinfo=ET).astimezone(timezone.utc)
    assert is_market_hours(sat) is False

    # Sunday 11:00 ET -> closed
    sun = datetime(2026, 1, 18, 11, 0, tzinfo=ET).astimezone(timezone.utc)
    assert is_market_hours(sun) is False


def test_is_data_fresh_during_market_hours() -> None:
    now = datetime(2026, 1, 14, 11, 0, tzinfo=ET).astimezone(timezone.utc)

    # 10 minutes old (< 15m) -> fresh
    fresh_ts = now - timedelta(minutes=10)
    assert is_data_fresh(fresh_ts, now_utc=now, max_age_minutes=15) is True

    # 20 minutes old (> 15m) -> stale
    stale_ts = now - timedelta(minutes=20)
    assert is_data_fresh(stale_ts, now_utc=now, max_age_minutes=15) is False


def test_is_data_fresh_closed_market_behavior() -> None:
    # Saturday morning; last session bar is Friday 15:59 ET
    now_weekend = datetime(2026, 1, 17, 10, 0, tzinfo=ET).astimezone(timezone.utc)
    friday_close = datetime(2026, 1, 16, 15, 59, tzinfo=ET).astimezone(timezone.utc)

    assert is_data_fresh(friday_close, now_utc=now_weekend, only_during_market_hours=True) is True
    assert is_data_fresh(friday_close, now_utc=now_weekend, only_during_market_hours=False) is False


def test_is_data_fresh_none_and_future_timestamps() -> None:
    now = datetime(2026, 1, 14, 11, 0, tzinfo=ET).astimezone(timezone.utc)

    assert is_data_fresh(None, now_utc=now) is False

    # Future by 2 minutes (> 60s clock skew) -> rejected even outside market hours
    far_future = now + timedelta(minutes=2)
    assert is_data_fresh(far_future, now_utc=now, only_during_market_hours=True) is False
    assert is_data_fresh(far_future, now_utc=now, only_during_market_hours=False) is False

    # Future by 30 seconds (<= 60s skew tolerance) -> accepted
    minor_skew = now + timedelta(seconds=30)
    assert is_data_fresh(minor_skew, now_utc=now, only_during_market_hours=False) is True


def test_fetch_bars_returns_clean_sorted_utc_dataframe() -> None:
    # Intentionally supply out-of-order timestamps with mixed-case column names
    ts1 = pd.Timestamp("2026-01-13 14:30:00+00:00")
    ts2 = pd.Timestamp("2026-01-12 14:30:00+00:00")
    ts3 = pd.Timestamp("2026-01-14 14:30:00+00:00")

    index = pd.MultiIndex.from_tuples(
        [("SPY", ts1), ("SPY", ts2), ("SPY", ts3)],
        names=["symbol", "timestamp"],
    )
    raw_df = pd.DataFrame(
        {
            "Open": [501.0, 500.0, 502.0],
            "High": [503.0, 501.5, 504.0],
            "Low": [500.5, 499.0, 501.5],
            "Close": [502.0, 501.0, 503.5],
            "Volume": [1200000, 1000000, 1100000],
            "vwap": [501.8, 500.6, 503.0],
        },
        index=index,
    )

    client = FakeStockHistoricalDataClient(bars_response=FakeBarSet(raw_df))
    feed = AlpacaDataFeed(client=client)

    result = feed.fetch_bars("SPY", timeframe="1Day", limit=3)

    assert isinstance(result, BarFeedResult)
    assert result.symbol == "SPY"
    assert result.timeframe == "1Day"
    assert result.source == "alpaca"
    assert list(result.df.columns) == ["open", "high", "low", "close", "volume"]
    assert result.df.index.is_monotonic_increasing
    assert str(result.df.index.tz) == "UTC"
    assert result.latest_bar_timestamp == ts3.to_pydatetime()
    assert result.df.loc[ts2, "close"] == 501.0


def test_fetch_bars_empty_response_raises_data_feed_error() -> None:
    empty_df = pd.DataFrame()
    client = FakeStockHistoricalDataClient(bars_response=FakeBarSet(empty_df))
    feed = AlpacaDataFeed(client=client)

    with pytest.raises(DataFeedError):
        feed.fetch_bars("SPY", timeframe="1Hour")


def test_fetch_bars_api_exception_raises_data_feed_error() -> None:
    client = FakeStockHistoricalDataClient(bars_error=RuntimeError("API timeout"))
    feed = AlpacaDataFeed(client=client)

    with pytest.raises(DataFeedError):
        feed.fetch_bars("SPY", timeframe="1Day")


def test_fetch_bars_unsupported_timeframe_raises_value_error() -> None:
    client = FakeStockHistoricalDataClient()
    feed = AlpacaDataFeed(client=client)

    with pytest.raises(ValueError, match="Unsupported timeframe"):
        feed.fetch_bars("SPY", timeframe="5Min")


def test_missing_env_keys_raises_data_feed_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("data_feed.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)

    with pytest.raises(DataFeedError, match="Missing Alpaca credentials"):
        AlpacaDataFeed()


def test_fetch_latest_quote_timestamp_success_and_missing() -> None:
    quote_ts = datetime(2026, 1, 14, 15, 45, tzinfo=timezone.utc)
    client_ok = FakeStockHistoricalDataClient(
        quote_response={"SPY": SimpleNamespace(timestamp=quote_ts)}
    )
    feed_ok = AlpacaDataFeed(client=client_ok)
    assert feed_ok.fetch_latest_quote_timestamp("SPY") == quote_ts

    client_empty = FakeStockHistoricalDataClient(quote_response={})
    feed_empty = AlpacaDataFeed(client=client_empty)
    with pytest.raises(DataFeedError):
        feed_empty.fetch_latest_quote_timestamp("SPY")
