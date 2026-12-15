from __future__ import annotations

import sqlite3

from fastapi.testclient import TestClient

from paisa.api.main import app

_SCHEMA = """
CREATE TABLE normalized_articles (
    article_id TEXT PRIMARY KEY, source_name TEXT, source_url TEXT,
    canonical_url TEXT, title TEXT, published_at TEXT, available_at TEXT,
    duplicate_of TEXT
);
CREATE TABLE article_company_links (canonical_article_id TEXT, ticker TEXT);
CREATE TABLE article_sentiment_outputs (
    article_id TEXT, predicted_label TEXT, predicted_probability REAL,
    negative_probability REAL, neutral_probability REAL,
    positive_probability REAL, inference_timestamp TEXT, error_code TEXT,
    inference_run_id TEXT
);
CREATE TABLE sentiment_inference_runs (run_id TEXT PRIMARY KEY, status TEXT);
"""


def _make_db(path):
    with sqlite3.connect(path) as db:
        db.executescript(_SCHEMA)
        db.executemany(
            "INSERT INTO normalized_articles VALUES (?,?,?,?,?,?,?,?)",
            [
                ("A1", "Dawn", None, "https://example.com/a1", "OGDC finds gas",
                 "2026-12-01T05:00:00Z", "2026-12-01T05:00:00Z", None),
                ("A2", "Dawn", "https://example.com/a2", None, "Rupee steady",
                 None, "2026-12-03T05:00:00Z", None),
                ("A3", "Dawn", None, "file:///etc/passwd", "Duplicate",
                 "2026-12-04T05:00:00Z", "2026-12-04T05:00:00Z", "A2"),
            ],
        )
        db.execute("INSERT INTO article_company_links VALUES ('A1', 'OGDC')")
        db.executemany(
            "INSERT INTO article_sentiment_outputs VALUES (?,?,?,?,?,?,?,?,?)",
            [
                ("A1", "negative", 0.6, 0.6, 0.3, 0.1, "2026-12-01T06:00:00Z", None, "S1"),
                ("A1", "positive", 0.8, 0.1, 0.1, 0.8, "2026-12-02T06:00:00Z", None, "S1"),
                ("A2", "neutral", 0.9, 0.05, 0.9, 0.05, "2026-12-03T06:00:00Z", None, "S2"),
            ],
        )
        db.executemany(
            "INSERT INTO sentiment_inference_runs VALUES (?,?)",
            [("S1", "PASS"), ("S2", "FAIL")],
        )


def test_news_lists_linked_first_with_latest_sentiment(tmp_path, monkeypatch):
    db_path = tmp_path / "news.sqlite3"
    _make_db(db_path)
    monkeypatch.setenv("PAISA_NEWS_DB", str(db_path))

    response = TestClient(app).get("/news/ogdc")

    assert response.status_code == 200
    body = response.json()
    assert body["ticker"] == "OGDC"
    assert [a["article_id"] for a in body["articles"]] == ["A1", "A2"]
    first, second = body["articles"]
    assert first["published_at"] == "2026-12-01T05:00:00Z"
    assert second["published_at"] is None
    assert second["available_at"] == "2026-12-03T05:00:00Z"
    assert first["linked_to_ticker"] is True
    assert first["sentiment"]["label"] == "positive"
    assert first["url"] == "https://example.com/a1"
    assert second["sentiment"] is None and second["url"] == "https://example.com/a2"
    assert body["linked_count"] == 1
    assert body["sentiment_counts"] == {"negative": 0, "neutral": 0, "positive": 1, "unscored": 1}
    assert "not yet an input" in body["note"]


def test_news_missing_database_is_404_without_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("PAISA_NEWS_DB", str(tmp_path / "missing.sqlite3"))

    response = TestClient(app).get("/news/OGDC")

    assert response.status_code == 404
    assert str(tmp_path) not in response.text


def test_news_rejects_unsafe_ticker(tmp_path, monkeypatch):
    monkeypatch.setenv("PAISA_NEWS_DB", str(tmp_path / "missing.sqlite3"))

    assert TestClient(app).get("/news/..%2Fetc").status_code in (404, 422)


def test_news_reads_a_wal_database_from_a_read_only_mount(tmp_path, monkeypatch):
    """The prod API mounts /news read-only; WAL files need -shm unless opened immutable."""
    import sqlite3

    db_path = tmp_path / "news.sqlite3"
    _make_db(db_path)
    with sqlite3.connect(db_path) as db:
        db.execute("PRAGMA journal_mode=WAL")
    monkeypatch.setenv("PAISA_NEWS_DB", str(db_path))
    opened: list[str] = []
    real_connect = sqlite3.connect

    def spy(target, *args, **kwargs):
        opened.append(str(target))
        return real_connect(target, *args, **kwargs)

    monkeypatch.setattr("paisa.api.news.sqlite3.connect", spy)
    assert TestClient(app).get("/news/ogdc").status_code == 200
    assert any("immutable=1" in uri for uri in opened)
