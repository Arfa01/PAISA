"""Read-only recent-news endpoint for the dashboard's news panel.

Reads canonical articles and their latest FinBERT sentiment from the local
SQLite news database. Sentiment is shown as context only; it is not a model
input in the current system.
"""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query

router = APIRouter()

_SAFE_TICKER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,15}$")
NEWS_NOTE = (
    "News sentiment is shown for context only. It is not yet an input to the "
    "prediction model."
)

_QUERY = """
WITH latest_sentiment AS (
    SELECT o.article_id, o.predicted_label, o.predicted_probability,
           o.negative_probability, o.neutral_probability, o.positive_probability,
           ROW_NUMBER() OVER (
               PARTITION BY o.article_id ORDER BY o.inference_timestamp DESC
           ) AS rn
    FROM article_sentiment_outputs o
    JOIN sentiment_inference_runs r ON r.run_id = o.inference_run_id
    WHERE o.error_code IS NULL AND r.status = 'PASS'
),
linked AS (
    SELECT DISTINCT canonical_article_id AS article_id
    FROM article_company_links
    WHERE UPPER(ticker) = ?
)
SELECT a.article_id, a.title, a.source_name,
       COALESCE(a.canonical_url, a.source_url) AS url,
       a.published_at, a.available_at,
       CASE WHEN l.article_id IS NULL THEN 0 ELSE 1 END AS linked,
       s.predicted_label, s.predicted_probability,
       s.negative_probability, s.neutral_probability, s.positive_probability
FROM normalized_articles a
LEFT JOIN linked l ON l.article_id = a.article_id
LEFT JOIN latest_sentiment s ON s.article_id = a.article_id AND s.rn = 1
WHERE a.duplicate_of IS NULL AND a.title IS NOT NULL AND a.title <> ''
ORDER BY linked DESC, COALESCE(a.published_at, a.available_at) DESC
LIMIT ?
"""


def news_database_path() -> Path:
    configured = os.getenv("PAISA_NEWS_DB")
    if configured:
        return Path(configured)
    data_dir = Path(os.getenv("PAISA_DATA_DIR") or "data")
    return data_dir / "news" / "paisa_news.sqlite3"


def _web_url(value: Any) -> str | None:
    if isinstance(value, str) and value.startswith(("https://", "http://")):
        return value
    return None


@router.get("/news/{ticker}")
def recent_news(ticker: str, limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    if not _SAFE_TICKER.fullmatch(ticker):
        raise HTTPException(status_code=422, detail="Invalid ticker.")
    symbol = ticker.upper()
    path = news_database_path()
    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="News database not found. Run scripts/run_news_pipeline.py first.",
        )
    try:
        with sqlite3.connect(f"file:{path.as_posix()}?mode=ro&immutable=1", uri=True) as connection:
            rows = connection.execute(_QUERY, (symbol, limit)).fetchall()
    except sqlite3.Error as error:
        raise HTTPException(status_code=409, detail="News database could not be read.") from error

    articles = []
    counts = {"negative": 0, "neutral": 0, "positive": 0, "unscored": 0}
    for row in rows:
        (article_id, title, source, url, published_at, available_at, linked, label, prob, neg, neu, pos) = row
        sentiment = None
        if label in ("negative", "neutral", "positive"):
            counts[label] += 1
            sentiment = {
                "label": label,
                "probability": float(prob),
                "negative": float(neg),
                "neutral": float(neu),
                "positive": float(pos),
            }
        else:
            counts["unscored"] += 1
        articles.append(
            {
                "article_id": str(article_id),
                "title": str(title),
                "source_name": str(source),
                "url": _web_url(url),
                "published_at": published_at,
                "available_at": available_at,
                "linked_to_ticker": bool(linked),
                "sentiment": sentiment,
            }
        )

    return {
        "ticker": symbol,
        "count": len(articles),
        "linked_count": sum(1 for article in articles if article["linked_to_ticker"]),
        "sentiment_counts": counts,
        "articles": articles,
        "note": NEWS_NOTE,
    }
