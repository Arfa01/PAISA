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

type PricesNewsSubView = "prices" | "news";

interface NewsState {
  data: NewsResponse | null;
  loading: boolean;
  error: string | null;
}

export function PricesNewsView({ client, detail, summary }: PricesNewsViewProps) {
  const [subView, setSubView] = useState<PricesNewsSubView>("prices");
  const [newsState, setNewsState] = useState<NewsState>({
    data: null,
    loading: false,
    error: null,
  });
  const [reloadNonce, setReloadNonce] = useState(0);

  useEffect(() => {
    if (subView !== "news") return;
    if (typeof client.getNews !== "function") {
      setNewsState({
        data: null,
        loading: false,
        error: "News endpoint is not available on this API client.",
      });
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
  }, [client, detail.symbol, reloadNonce, subView]);

  return (
    <div className="pipeline-stage">
      <div
        className="experiments-subnav"
        role="group"
        aria-label="Prices and news view"
      >
        <button
          type="button"
          className={`button ${subView === "prices" ? "button-primary" : "button-secondary"}`}
          aria-pressed={subView === "prices"}
          onClick={() => setSubView("prices")}
        >
          Historical prices
        </button>
        <button
          type="button"
          className={`button ${subView === "news" ? "button-primary" : "button-secondary"}`}
          aria-pressed={subView === "news"}
          onClick={() => setSubView("news")}
        >
          News archive
        </button>
      </div>

      {subView === "prices" ? (
        <HistoricalView client={client} detail={detail} summary={summary} />
      ) : newsState.loading ? (
        <section className="state-panel loading-state" role="status" aria-live="polite">
          <p className="eyebrow">News archive</p>
          <h2>Loading {detail.symbol} news archive…</h2>
        </section>
      ) : newsState.error ? (
        <section className="state-panel error-state" role="alert">
          <p className="eyebrow">API error</p>
          <h2>News archive could not be loaded</h2>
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
          <h2>No stored news articles found for {detail.symbol}.</h2>
          <p>
            News sentiment is shown for research context only and is not a model
            input.
          </p>
        </section>
      ) : (
        <section className="panel table-card" aria-label="News archive">
          <div className="panel-header">
            <div>
              <p className="eyebrow">News archive · {detail.symbol}</p>
              <h2>
                {newsState.data.count} stored articles ({newsState.data.linked_count}{" "}
                ticker-linked)
              </h2>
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
  );
}
