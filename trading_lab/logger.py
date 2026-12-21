"""CSV Audit Logger for trades, regimes, and pre-order risk brake checks.

Writes structured CSV audit logs into ``DATA_DIR`` (defaulting to ``./data``),
automatically creating the target directory and file headers on first write.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any, Iterable

TRADES_COLUMNS = [
    "timestamp_utc",
    "symbol",
    "side",
    "qty",
    "price",
    "stop_price",
    "regime",
    "pnl",
    "order_id",
    "notes",
]

REGIMES_COLUMNS = [
    "timestamp_utc",
    "date",
    "raw_regime",
    "active_regime",
    "candidate_regime",
    "streak",
    "reason",
    "format_line",
]

BRAKE_CHECKS_COLUMNS = [
    "timestamp_utc",
    "symbol",
    "allowed",
    "failed_checks",
    "paused",
    "manual_reset_required",
    "reasons",
]


def _normalize_timestamp(timestamp_utc: str | datetime | None) -> str:
    """Return an ISO-8601 UTC timestamp string."""
    if timestamp_utc is None:
        return datetime.now(timezone.utc).isoformat()
    if isinstance(timestamp_utc, datetime):
        dt = (
            timestamp_utc.replace(tzinfo=timezone.utc)
            if timestamp_utc.tzinfo is None
            else timestamp_utc.astimezone(timezone.utc)
        )
        return dt.isoformat()
    return str(timestamp_utc)


def _format_list_or_str(value: str | Iterable[Any]) -> str:
    """Serialize a list/iterable of items into a readable semicolon-delimited string."""
    if isinstance(value, str):
        return value
    return "; ".join(str(item) for item in value)


class TradingLogger:
    """Appends and queries structured CSV audit records in ``DATA_DIR``."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        """Configure CSV log paths under ``data_dir`` or ``DATA_DIR`` env var."""
        resolved = data_dir if data_dir is not None else (os.getenv("DATA_DIR") or "./data")
        self.data_dir = Path(resolved)
        self.trades_path = self.data_dir / "trades.csv"
        self.regimes_path = self.data_dir / "regimes.csv"
        self.brake_checks_path = self.data_dir / "brake_checks.csv"

    def _append_row(
        self,
        path: Path,
        columns: list[str],
        row: dict[str, Any],
    ) -> None:
        """Ensure directory exists, write header if file is new/empty, and append row."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists() or path.stat().st_size == 0

        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    @staticmethod
    def _read_rows(path: Path, date_str: str | None = None) -> list[dict[str, str]]:
        """Read CSV rows as dictionaries, optionally filtering by timestamp date prefix."""
        if not path.exists():
            return []

        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = [dict(row) for row in reader]

        if date_str is not None:
            return [
                row
                for row in rows
                if row.get("timestamp_utc", "").startswith(date_str)
            ]
        return rows

    def log_trade(
        self,
        symbol: str,
        side: str,
        qty: int,
        price: float,
        stop_price: float | None = None,
        regime: str = "",
        pnl: float = 0.0,
        order_id: str = "",
        notes: str = "",
        timestamp_utc: str | datetime | None = None,
    ) -> None:
        """Append a trade record to ``trades.csv``."""
        row = {
            "timestamp_utc": _normalize_timestamp(timestamp_utc),
            "symbol": symbol,
            "side": side,
            "qty": qty,
            "price": price,
            "stop_price": "" if stop_price is None else stop_price,
            "regime": regime,
            "pnl": pnl,
            "order_id": order_id,
            "notes": notes,
        }
        self._append_row(self.trades_path, TRADES_COLUMNS, row)

    def log_regime(
        self,
        date: Any,
        raw_regime: str,
        active_regime: str,
        candidate_regime: str,
        streak: int,
        reason: str,
        format_line: str,
        timestamp_utc: str | datetime | None = None,
    ) -> None:
        """Append a daily regime evaluation record to ``regimes.csv``."""
        formatted_date = date.isoformat() if hasattr(date, "isoformat") else str(date)
        row = {
            "timestamp_utc": _normalize_timestamp(timestamp_utc),
            "date": formatted_date,
            "raw_regime": raw_regime,
            "active_regime": active_regime,
            "candidate_regime": candidate_regime,
            "streak": streak,
            "reason": reason,
            "format_line": format_line,
        }
        self._append_row(self.regimes_path, REGIMES_COLUMNS, row)

    def log_brake_check(
        self,
        symbol: str,
        allowed: bool,
        failed_checks: str | Iterable[str],
        paused: bool,
        manual_reset_required: bool,
        reasons: str | Iterable[str],
        timestamp_utc: str | datetime | None = None,
    ) -> None:
        """Append a pre-order risk brake audit record to ``brake_checks.csv``."""
        row = {
            "timestamp_utc": _normalize_timestamp(timestamp_utc),
            "symbol": symbol,
            "allowed": allowed,
            "failed_checks": _format_list_or_str(failed_checks),
            "paused": paused,
            "manual_reset_required": manual_reset_required,
            "reasons": _format_list_or_str(reasons),
        }
        self._append_row(self.brake_checks_path, BRAKE_CHECKS_COLUMNS, row)

    def read_trades(self, date_str: str | None = None) -> list[dict[str, str]]:
        """Read logged trades, optionally filtered by ``timestamp_utc`` prefix."""
        return self._read_rows(self.trades_path, date_str=date_str)

    def read_regimes(self, date_str: str | None = None) -> list[dict[str, str]]:
        """Read logged regime snapshots, optionally filtered by ``timestamp_utc`` prefix."""
        return self._read_rows(self.regimes_path, date_str=date_str)

    def read_brake_checks(self, date_str: str | None = None) -> list[dict[str, str]]:
        """Read logged risk brake checks, optionally filtered by ``timestamp_utc`` prefix."""
        return self._read_rows(self.brake_checks_path, date_str=date_str)
