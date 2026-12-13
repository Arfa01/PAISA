from __future__ import annotations

import os
import time
from datetime import date
from typing import Any, Callable

import pandas as pd
import requests

from paisa.exceptions import DataSourceError
from paisa.providers.base import StockDataProvider


class PyPsxApiProvider(StockDataProvider):
    """Fetch daily PSX history from the pypsx.com REST API.

    pypsx.com publishes a documented market-data API for programmatic use; its
    data is sourced from PSX and its data vendors.  A free key pair is read from
    ``PYPSX_API_KEY_ID`` and ``PYPSX_API_SECRET_KEY`` and is never logged.
    Prices are requested as traded (``adjust_splits=false``) so they match the
    session open/close values a backtest would actually execute against.
    """

    source_name = "pypsx_api"
    base_url = "https://paper-api.pypsx.com"
    page_limit = 10_000
    max_pages = 20
    max_retries = 3
    max_retry_wait_seconds = 60.0

    def __init__(
        self,
        *,
        key_id: str | None = None,
        secret_key: str | None = None,
        timeout_seconds: float = 30.0,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._key_id = key_id if key_id is not None else os.getenv("PYPSX_API_KEY_ID", "")
        self._secret_key = (
            secret_key if secret_key is not None else os.getenv("PYPSX_API_SECRET_KEY", "")
        )
        self.timeout_seconds = timeout_seconds
        self._session = session or requests.Session()
        self._sleep = sleep

    def _headers(self) -> dict[str, str]:
        if not self._key_id.strip() or not self._secret_key.strip():
            raise DataSourceError(
                "pypsx API credentials are missing; set PYPSX_API_KEY_ID and "
                "PYPSX_API_SECRET_KEY (free key from markets.pypsx.com)."
            )
        return {
            "PYPSX-API-KEY-ID": self._key_id.strip(),
            "PYPSX-API-SECRET-KEY": self._secret_key.strip(),
            "Accept": "application/json",
        }

    def _get_page(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        headers = self._headers()
        for attempt in range(self.max_retries + 1):
            try:
                response = self._session.get(
                    url, params=params, headers=headers, timeout=self.timeout_seconds
                )
            except requests.RequestException as exc:
                raise DataSourceError(f"pypsx API request failed: {type(exc).__name__}") from exc
            if response.status_code in {429, 503} and attempt < self.max_retries:
                try:
                    wait = float(response.headers.get("Retry-After", "5"))
                except ValueError:
                    wait = 5.0
                self._sleep(min(max(wait, 1.0), self.max_retry_wait_seconds))
                continue
            if response.status_code != 200:
                detail = ""
                try:
                    body = response.json()
                    detail = str(body.get("detail") or body.get("error") or "")[:300]
                except ValueError:
                    pass
                raise DataSourceError(
                    f"pypsx API returned HTTP {response.status_code}"
                    + (f": {detail}" if detail else "")
                )
            try:
                payload = response.json()
            except ValueError as exc:
                raise DataSourceError("pypsx API returned a non-JSON response") from exc
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                raise DataSourceError("pypsx API response has no 'data' list")
            return payload
        raise DataSourceError("pypsx API is rate limiting or busy; retries exhausted")

    def fetch_history(
        self, symbol: str, start: date | None = None, end: date | None = None
    ) -> pd.DataFrame:
        symbol = symbol.upper().strip()
        url = f"{self.base_url}/v1/historical/{symbol}"
        params: dict[str, Any] = {"adjust_splits": "false", "limit": self.page_limit}
        if start:
            params["start"] = start.isoformat()
        if end:
            params["end"] = end.isoformat()

        rows: list[dict[str, Any]] = []
        for _ in range(self.max_pages):
            payload = self._get_page(url, params)
            for entry in payload["data"]:
                if not isinstance(entry, dict):
                    continue
                rows.append(
                    {
                        "date": entry.get("date"),
                        "open": entry.get("open"),
                        "high": entry.get("high"),
                        "low": entry.get("low"),
                        "close": entry.get("close"),
                        "volume": entry.get("volume"),
                    }
                )
            cursor = payload.get("next_cursor")
            if not cursor:
                break
            params = {**params, "cursor": cursor}
        else:
            raise DataSourceError(f"pypsx API pagination exceeded {self.max_pages} pages")

        frame = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
        if frame.empty:
            raise DataSourceError(f"pypsx API returned no daily rows for {symbol}")
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.date
        frame = frame.dropna(subset=["date"]).sort_values("date")
        if start:
            frame = frame[frame["date"] >= start]
        if end:
            frame = frame[frame["date"] <= end]
        if frame.empty:
            raise DataSourceError(f"pypsx API rows for {symbol} did not contain parseable dates")
        return frame.reset_index(drop=True)
