import { useEffect, useState } from "react";

import { apiErrorMessage, type PaisaApiClient } from "../api/client";
import type { NewsResponse, SentimentLabel } from "../api/types";
import { formatDate, formatPercent } from "../utils/format";

const NEWS_LIMIT = 15;

const LABEL_TEXT: Record<SentimentLabel, string> = {
  negative: "Negative",
  neutral: "Neutral",
  positive: "Positive",
};

interface NewsPanelProps {
  client: PaisaApiClient;
  ticker: string;
}

interface NewsState {
  data: NewsResponse | null;
  loading: boolean;
  error: string | null;
}

export function NewsPanel({ client, ticker }: NewsPanelProps) {
  const [state, setState] = useState<NewsState>({ data: null, loading: true, error: null });

  useEffect(() => {
    const controller = new AbortController();
    setState({ data: null, loading: true, error: null });
    client
      .getNews(ticker, NEWS_LIMIT, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setState({ data, loading: false, error: null });
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setState({ data: null, loading: false, error: apiErrorMessage(error) });
        }
      });
    return () => controller.abort();
  }, [client, ticker]);

  return (
    <section className="panel news-panel" aria-labelledby="news-title">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Context · FinBERT sentiment</p>
          <h2 id="news-title">Recent news</h2>
        </div>
      </div>

      {state.loading ? (
        <p role="status">Loading recent news…</p>
      ) : state.error ? (
        <p className="notice warning" role="alert">
          News is unavailable: {state.error}
        </p>
      ) : state.data && state.data.count > 0 ? (
        <NewsList data={state.data} />
      ) : (
        <p role="status">No collected news articles yet.</p>
      )}
    </section>
  );
}

function NewsList({ data }: { data: NewsResponse }) {
  const counts = data.sentiment_counts;
  return (
    <>
      <p className="view-description">{data.note}</p>
      <p className="news-summary" aria-label="Sentiment summary">
        <span>{data.linked_count} about {data.ticker}</span>
        <span className="sentiment-tag sentiment-positive">{counts.positive} positive</span>
        <span className="sentiment-tag sentiment-neutral">{counts.neutral} neutral</span>
        <span className="sentiment-tag sentiment-negative">{counts.negative} negative</span>
        {counts.unscored > 0 ? <span>{counts.unscored} not scored</span> : null}
      </p>
      <ul className="news-list">
        {data.articles.map((article) => (
          <li key={article.article_id} className="news-item">
            <div className="news-meta">
              {article.linked_to_ticker ? (
                <span className="status-tag">{data.ticker}</span>
              ) : null}
              <span>{article.source_name}</span>
              {article.published_at ? (
                <time dateTime={article.published_at}>Published {formatDate(article.published_at)}</time>
              ) : (
                <span>Publication date unavailable{article.available_at && " · Available " + formatDate(article.available_at)}</span>
              )}
            </div>
            {article.url ? (
              <a href={article.url} target="_blank" rel="noopener noreferrer">
                {article.title}
              </a>
            ) : (
              <span>{article.title}</span>
            )}
            {article.sentiment ? (
              <span className={`sentiment-tag sentiment-${article.sentiment.label}`}>
                {LABEL_TEXT[article.sentiment.label]} {formatPercent(article.sentiment.probability, 0)}
              </span>
            ) : (
              <span className="sentiment-tag">Not scored</span>
            )}
          </li>
        ))}
      </ul>
    </>
  );
}
