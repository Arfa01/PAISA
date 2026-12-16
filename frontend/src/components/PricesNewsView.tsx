import { useEffect, useState } from "react";

import { apiErrorMessage, type PaisaApiClient } from "../api/client";
import type {
  NewsResponse,
  VerticalSliceDetailResponse,
  VerticalSliceSummaryResponse,
} from "../api/types";
import { formatDate } from "../utils/format";
import { HistoricalView } from "./HistoricalView";

export interface PricesNewsViewProps {
  client: PaisaApiClient;
  detail: VerticalSliceDetailResponse;
  summary: VerticalSliceSummaryResponse;
}

interface NewsState {
  data: NewsResponse | null;
  loading: boolean;
  error: string | null;
}

export function PricesNewsView({ client, detail, summary }: PricesNewsViewProps) {
  const hasNewsApi = typeof client.getNews === "function";
  const [newsState, setNewsState] = useState<NewsState>({
    data: null,
    loading: hasNewsApi,
    error: null,
  });
  const [reloadNonce, setReloadNonce] = useState(0);

  useEffect(() => {
    if (!hasNewsApi) {
      setNewsState({ data: null, loading: false, error: null });
      return;
    }
    const controller = new AbortController();
    setNewsState({ data: null, loading: true, error: null });
    client
      .getNews(detail.symbol, 50, controller.signal)
      .then((response) => {
        if (!controller.signal.aborted) {
          setNewsState({ data: response, loading: false, error: null });
        }
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setNewsState({
            data: null,
            loading: false,
            error: apiErrorMessage(error),
          });
        }
      });
    return () => controller.abort();
  }, [client, detail.symbol, hasNewsApi, reloadNonce]);

  return (
    <div className="pipeline-stage">
      <HistoricalView client={client} detail={detail} summary={summary} />

      <div className="pipeline-section">
        <h2 className="pipeline-section-heading">News archive</h2>
        {!hasNewsApi ? (
          <section className="panel" role="status">
            <p className="subtitle">
              News archive is not configured on this API client. News sentiment
              is shown for research context only and is not a model input.
            </p>
          </section>
        ) : newsState.loading ? (
          <section className="state-panel loading-state" role="status" aria-live="polite">
            <p className="eyebrow">News archive</p>
            <h3>Loading {detail.symbol} news archive…</h3>
          </section>
        ) : newsState.error ? (
          <section className="state-panel error-state" role="alert">
            <p className="eyebrow">API error</p>
            <h3>News archive could not be loaded</h3>
            <p>{newsState.error}</p>
            <button
              type="button"
              className="button button-primary"
              onClick={() => setReloadNonce((n) => n + 1)}
            >
              Retry request
            </button>
          </section>
        ) : !newsState.data || newsState.data.articles.length === 0 ? (
          <section className="state-panel empty-state" role="status">
            <p className="eyebrow">News archive</p>
            <h3>No stored news articles found for {detail.symbol}.</h3>
            <p>
              News sentiment is shown for research context only and is not a
              model input.
            </p>
          </section>
        ) : (
          <section className="panel table-card" aria-label="News archive">
            <div className="panel-header">
              <div>
                <p className="eyebrow">News archive · {detail.symbol}</p>
                <h3>
                  {newsState.data.count} stored articles (
                  {newsState.data.linked_count} ticker-linked)
                </h3>
                <p className="subtitle">{newsState.data.note}</p>
              </div>
              <div className="badge-row">
                <span className="pill">
                  Positive: {newsState.data.sentiment_counts.positive}
                </span>
                <span className="pill">
                  Neutral: {newsState.data.sentiment_counts.neutral}
                </span>
                <span className="pill">
                  Negative: {newsState.data.sentiment_counts.negative}
                </span>
                <span className="pill">
                  Unscored: {newsState.data.sentiment_counts.unscored}
                </span>
              </div>
            </div>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Date</th>
                    <th>Headline</th>
                    <th>Source</th>
                    <th>Sentiment</th>
                  </tr>
                </thead>
                <tbody>
                  {newsState.data.articles.map((article) => (
                    <tr key={article.article_id}>
                      <td>
                        {article.published_at
                          ? formatDate(article.published_at)
                          : article.available_at
                            ? formatDate(article.available_at)
                            : "N/A"}
                      </td>
                      <td>
                        {article.url ? (
                          <a
                            href={article.url}
                            target="_blank"
                            rel="noreferrer"
                          >
                            {article.title}
                          </a>
                        ) : (
                          article.title
                        )}
                      </td>
                      <td>{article.source_name || "Unknown"}</td>
                      <td>{article.sentiment?.label ?? "Unscored"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </div>
    </div>
  );
}
