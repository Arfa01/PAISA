from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from paisa.exceptions import DataSourceError
from paisa.providers import get_provider
from paisa.providers.pypsx_api_provider import PyPsxApiProvider
from paisa.vertical_slice import (
    LIVE_PRICE_PROVIDERS,
    LiveAcquisitionError,
    acquire_live_ogdc_prices,
)


class _Response:
    def __init__(self, status: int, payload: Any, headers: dict[str, str] | None = None):
        self.status_code = status
        self._payload = payload
        self.headers = headers or {}

    def json(self) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _Session:
    def __init__(self, responses: list[_Response]):
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, *, params: dict[str, Any], headers: dict[str, str], timeout: float):
        self.calls.append({"url": url, "params": dict(params), "headers": dict(headers)})
        return self.responses.pop(0)


def _row(day: str, close: float) -> dict[str, Any]:
    return {
        "date": day,
        "open": close - 1,
        "high": close + 1,
        "low": close - 2,
        "close": close,
        "volume": 1000,
        "adj_factor": 1.0,
        "tr_close": None,
        "dividend": None,
    }


def _provider(session: _Session, **kwargs: Any) -> PyPsxApiProvider:
    return PyPsxApiProvider(
        key_id="PK_TEST", secret_key="test-secret", session=session, sleep=lambda _: None, **kwargs
    )


def test_fetches_as_traded_pages_with_key_headers() -> None:
    session = _Session(
        [
            _Response(200, {"data": [_row("2024-01-03", 101.0)], "next_cursor": "c1"}),
            _Response(200, {"data": [_row("2024-01-02", 100.0)], "next_cursor": None}),
        ]
    )
    frame = _provider(session).fetch_history("ogdc", start=date(2024, 1, 1), end=date(2024, 1, 31))

    assert list(frame["date"]) == [date(2024, 1, 2), date(2024, 1, 3)]
    assert list(frame.columns) == ["date", "open", "high", "low", "close", "volume"]
    first = session.calls[0]
    assert first["url"] == "https://paper-api.pypsx.com/v1/historical/OGDC"
    assert first["params"]["adjust_splits"] == "false"
    assert first["params"]["start"] == "2024-01-01"
    assert first["headers"]["PYPSX-API-KEY-ID"] == "PK_TEST"
    assert "cursor" not in first["params"]
    assert session.calls[1]["params"]["cursor"] == "c1"


def test_retries_rate_limit_then_succeeds() -> None:
    waits: list[float] = []
    session = _Session(
        [
            _Response(429, {"detail": "slow down"}, {"Retry-After": "7"}),
            _Response(200, {"data": [_row("2024-01-02", 100.0)], "next_cursor": None}),
        ]
    )
    provider = PyPsxApiProvider(
        key_id="PK_TEST", secret_key="s", session=session, sleep=waits.append
    )
    assert len(provider.fetch_history("OGDC")) == 1
    assert waits == [7.0]


def test_missing_credentials_fail_without_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYPSX_API_KEY_ID", raising=False)
    monkeypatch.delenv("PYPSX_API_SECRET_KEY", raising=False)
    session = _Session([])
    provider = PyPsxApiProvider(session=session)
    with pytest.raises(DataSourceError, match="credentials are missing"):
        provider.fetch_history("OGDC")
    assert session.calls == []


def test_http_error_reports_detail_but_not_secret() -> None:
    session = _Session([_Response(401, {"detail": "bad key"})])
    with pytest.raises(DataSourceError) as info:
        _provider(session).fetch_history("OGDC")
    assert "401" in str(info.value) and "bad key" in str(info.value)
    assert "test-secret" not in str(info.value)


def test_registry_and_live_provider_mapping() -> None:
    assert get_provider("pypsx-api").source_name == "pypsx_api"
    assert LIVE_PRICE_PROVIDERS["pypsx-api"] == "pypsx_api"


def test_live_acquisition_without_key_opens_cache_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.delenv("PYPSX_API_KEY_ID", raising=False)
    monkeypatch.delenv("PYPSX_API_SECRET_KEY", raising=False)
    with pytest.raises(LiveAcquisitionError, match="pypsx-api"):
        acquire_live_ogdc_prices(
            symbol="OGDC",
            start="2024-01-01",
            work_dir=tmp_path / "acq",
            provider_name="pypsx-api",
        )


def test_unknown_live_provider_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="Unknown live price provider"):
        acquire_live_ogdc_prices(
            symbol="OGDC", start="2024-01-01", work_dir=tmp_path / "acq", provider_name="sample"
        )
