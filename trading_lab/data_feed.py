"""Market data feed module backed by Alpaca historical market data API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame
from dotenv import load_dotenv

EASTERN_TZ = ZoneInfo("America/New_York")
MARKET_OPEN_TIME = time(9, 30)
MARKET_CLOSE_TIME = time(16, 0)
REQUIRED_BAR_COLUMNS = ["open", "high", "low", "close", "volume"]
SUPPORTED_TIMEFRAMES: dict[str, TimeFrame] = {
    "1Day": TimeFrame.Day,
    "1Hour": TimeFrame.Hour,
}


class DataFeedError(RuntimeError):
    """Raised when fetching, authenticating, or validating market data fails."""


@dataclass
class BarFeedResult:
    """Container for fetched OHLCV bars and freshness metadata."""

    symbol: str
    timeframe: str
    df: pd.DataFrame
    fetched_at: datetime
    latest_bar_timestamp: datetime
    source: str = "alpaca"


def _ensure_utc(dt: datetime) -> datetime:
    """Return a timezone-aware UTC datetime, treating naive datetimes as UTC."""
    if isinstance(dt, pd.Timestamp):
        dt = dt.to_pydatetime()
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def is_market_hours(now_utc: datetime | None = None) -> bool:
    """Return True during US equity regular market hours (Mon-Fri, 09:30-16:00 ET)."""
    current_utc = _ensure_utc(now_utc) if now_utc is not None else datetime.now(timezone.utc)
    now_et = current_utc.astimezone(EASTERN_TZ)

    # Monday is 0, Friday is 4; Saturday (5) and Sunday (6) are closed.
    if now_et.weekday() >= 5:
        return False

    current_time = now_et.time()
    return MARKET_OPEN_TIME <= current_time < MARKET_CLOSE_TIME


def is_data_fresh(
    latest_timestamp: datetime | None,
    now_utc: datetime | None = None,
    max_age_minutes: int = 15,
    only_during_market_hours: bool = True,
) -> bool:
    """Validate whether market data is recent enough to trade safely.

    Args:
        latest_timestamp: Timestamp of the newest bar or quote.
        now_utc: Reference current time (defaults to current UTC time).
        max_age_minutes: Maximum allowed age in minutes before data is stale.
        only_during_market_hours: If True, return True when the US market is closed
            (unless the timestamp is missing or implausibly far in the future).

    Returns:
        True if data passes freshness and clock-skew checks, False otherwise.
    """
    if latest_timestamp is None or pd.isna(latest_timestamp):
        return False

    current_utc = _ensure_utc(now_utc) if now_utc is not None else datetime.now(timezone.utc)
    latest_utc = _ensure_utc(latest_timestamp)

    age = current_utc - latest_utc

    # Reject future timestamps beyond 60 seconds of acceptable clock skew.
    if age < timedelta(seconds=-60):
        return False

    if only_during_market_hours and not is_market_hours(current_utc):
        return True

    return age <= timedelta(minutes=max_age_minutes)


class AlpacaDataFeed:
    """Wrapper around Alpaca's StockHistoricalDataClient for clean OHLCV and quote data."""

    def __init__(
        self,
        api_key: str | None = None,
        secret_key: str | None = None,
        client: StockHistoricalDataClient | None = None,
    ) -> None:
        """Initialize the Alpaca data feed.

        Allows injecting a mock `client` for unit tests without real API credentials.
        When `client` is None, reads ALPACA_API_KEY and ALPACA_SECRET_KEY from the
        environment (loading `.env` via python-dotenv).
        """
        if client is not None:
            self._client = client
            return

        load_dotenv()
        resolved_key = (api_key if api_key is not None else os.getenv("ALPACA_API_KEY", "")).strip()
        resolved_secret = (
            secret_key if secret_key is not None else os.getenv("ALPACA_SECRET_KEY", "")
        ).strip()

        if not resolved_key or not resolved_secret:
            raise DataFeedError(
                "Missing Alpaca credentials: set ALPACA_API_KEY and ALPACA_SECRET_KEY "
                "in your environment or .env file."
            )

        self._client = StockHistoricalDataClient(
            api_key=resolved_key,
            secret_key=resolved_secret,
        )

    def fetch_bars(
        self,
        symbol: str,
        timeframe: str = "1Day",
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> BarFeedResult:
        """Fetch historical OHLCV bars for a single symbol.

        Args:
            symbol: Ticker symbol (e.g. "SPY").
            timeframe: Bar timeframe ("1Day" or "1Hour").
            start: Optional inclusive start timestamp.
            end: Optional inclusive end timestamp.
            limit: Optional maximum number of bars to return.

        Returns:
            BarFeedResult containing a sorted, UTC-indexed DataFrame with columns
            ["open", "high", "low", "close", "volume"].

        Raises:
            ValueError: If `timeframe` is unsupported.
            DataFeedError: If the API call fails or returns no usable bars.
        """
        if timeframe not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{timeframe}'. Supported values: "
                f"{sorted(SUPPORTED_TIMEFRAMES.keys())}."
            )

        request_kwargs: dict[str, Any] = {
            "symbol_or_symbols": symbol,
            "timeframe": SUPPORTED_TIMEFRAMES[timeframe],
        }
        if start is not None:
            request_kwargs["start"] = _ensure_utc(start)
        if end is not None:
            request_kwargs["end"] = _ensure_utc(end)
        if limit is not None:
            request_kwargs["limit"] = limit

        request = StockBarsRequest(**request_kwargs)

        try:
            response = self._client.get_stock_bars(request)
        except Exception as exc:
            if "recent SIP" in str(exc):
                try:
                    request_kwargs["feed"] = DataFeed.IEX
                    response = self._client.get_stock_bars(StockBarsRequest(**request_kwargs))
                except Exception as iex_exc:
                    raise DataFeedError(
                        f"Failed to fetch {timeframe} bars for '{symbol}' from Alpaca (IEX fallback): {iex_exc}"
                    ) from iex_exc
            else:
                raise DataFeedError(
                    f"Failed to fetch {timeframe} bars for '{symbol}' from Alpaca: {exc}"
                ) from exc

        df = self._normalize_bars_response(response, symbol=symbol)
        if df.empty:
            raise DataFeedError(f"No {timeframe} bars returned for symbol '{symbol}'.")

        fetched_at = datetime.now(timezone.utc)
        latest_bar_timestamp = _ensure_utc(df.index[-1])

        return BarFeedResult(
            symbol=symbol,
            timeframe=timeframe,
            df=df,
            fetched_at=fetched_at,
            latest_bar_timestamp=latest_bar_timestamp,
            source="alpaca",
        )

    def fetch_latest_quote_timestamp(self, symbol: str) -> datetime:
        """Fetch the UTC timestamp of the latest quote for a symbol."""
        request = StockLatestQuoteRequest(symbol_or_symbols=symbol)

        try:
            response = self._client.get_stock_latest_quote(request)
        except Exception as exc:
            if "recent SIP" in str(exc):
                try:
                    response = self._client.get_stock_latest_quote(
                        StockLatestQuoteRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX)
                    )
                except Exception as iex_exc:
                    raise DataFeedError(
                        f"Failed to fetch latest quote for '{symbol}' from Alpaca (IEX fallback): {iex_exc}"
                    ) from iex_exc
            else:
                raise DataFeedError(
                    f"Failed to fetch latest quote for '{symbol}' from Alpaca: {exc}"
                ) from exc

        if not response or symbol not in response:
            raise DataFeedError(f"No latest quote returned for symbol '{symbol}'.")

        quote = response[symbol]
        if quote is None:
            raise DataFeedError(f"Empty latest quote object returned for symbol '{symbol}'.")

        raw_ts = quote["timestamp"] if isinstance(quote, dict) else getattr(quote, "timestamp", None)
        if raw_ts is None:
            raise DataFeedError(f"Latest quote for '{symbol}' is missing a timestamp.")

        if isinstance(raw_ts, str):
            raw_ts = pd.Timestamp(raw_ts).to_pydatetime()

        return _ensure_utc(raw_ts)

    @staticmethod
    def _normalize_bars_response(response: Any, symbol: str) -> pd.DataFrame:
        """Convert an Alpaca BarSet or mock bar payload into a clean UTC OHLCV DataFrame."""
        if response is None:
            raise DataFeedError(f"Empty bar response received for '{symbol}'.")

        df: pd.DataFrame | None = None

        # Standard alpaca-py BarSet provides a `.df` property.
        if hasattr(response, "df") and isinstance(response.df, pd.DataFrame):
            raw_df = response.df.copy()
            if not raw_df.empty:
                if isinstance(raw_df.index, pd.MultiIndex):
                    if "symbol" in raw_df.index.names:
                        if symbol not in raw_df.index.get_level_values("symbol"):
                            raise DataFeedError(f"No bars returned for symbol '{symbol}'.")
                        raw_df = raw_df.xs(symbol, level="symbol")
                    else:
                        raw_df = raw_df.droplevel(0)
                df = raw_df

        # Fallback if a mock returns `.data` dict or a plain dict {symbol: [bars...]}.
        if df is None:
            container: Any = getattr(response, "data", response)
            if isinstance(container, dict):
                bars = container.get(symbol, [])
                if not bars:
                    raise DataFeedError(f"No bars returned for symbol '{symbol}'.")
                rows: list[dict[str, Any]] = []
                for bar in bars:
                    if isinstance(bar, dict):
                        rows.append(dict(bar))
                    elif hasattr(bar, "model_dump"):
                        rows.append(bar.model_dump())
                    elif hasattr(bar, "dict"):
                        rows.append(bar.dict())
                    else:
                        rows.append(
                            {
                                "timestamp": getattr(bar, "timestamp", None),
                                "open": getattr(bar, "open", None),
                                "high": getattr(bar, "high", None),
                                "low": getattr(bar, "low", None),
                                "close": getattr(bar, "close", None),
                                "volume": getattr(bar, "volume", None),
                            }
                        )
                df = pd.DataFrame(rows)

        if df is None or df.empty:
            raise DataFeedError(f"No bars returned for symbol '{symbol}'.")

        df.columns = [str(col).lower() for col in df.columns]

        if "timestamp" in df.columns:
            df = df.set_index("timestamp")

        missing_cols = [col for col in REQUIRED_BAR_COLUMNS if col not in df.columns]
        if missing_cols:
            raise DataFeedError(
                f"Bar data for '{symbol}' is missing required columns: {missing_cols}."
            )

        clean_df = df[REQUIRED_BAR_COLUMNS].copy()

        # Normalize index to timezone-aware UTC timestamps and sort chronologically.
        idx = pd.to_datetime(clean_df.index, utc=True)
        clean_df.index = idx
        clean_df.index.name = "timestamp"
        clean_df = clean_df.sort_index()
        clean_df = clean_df[~clean_df.index.duplicated(keep="last")]

        for col in REQUIRED_BAR_COLUMNS:
            clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")

        clean_df = clean_df.dropna(subset=["open", "high", "low", "close"])
        return clean_df
