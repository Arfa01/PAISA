import { useEffect, useState } from "react";

import { apiErrorMessage, type PaisaApiClient } from "../api/client";
import type { PredictionResponse } from "../api/types";
import { formatDate, formatNumber, formatPercent, humanize } from "../utils/format";
import { NewsPanel } from "./NewsPanel";

const DEFAULT_TICKER = "OGDC";
const SYNTHETIC_PROVIDERS = new Set(["sample"]);

interface PredictViewProps {
  client: PaisaApiClient;
}

interface PredictionState {
  data: PredictionResponse | null;
  loading: boolean;
  error: string | null;
}

export function PredictView({ client }: PredictViewProps) {
  const [tickerInput, setTickerInput] = useState(DEFAULT_TICKER);
  const [ticker, setTicker] = useState(DEFAULT_TICKER);
  const [reload, setReload] = useState(0);
  const [state, setState] = useState<PredictionState>({
    data: null,
    loading: true,
    error: null,
  });

  useEffect(() => {
    const controller = new AbortController();
    setState({ data: null, loading: true, error: null });
    client
      .getPrediction(ticker, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setState({ data, loading: false, error: null });
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setState({ data: null, loading: false, error: apiErrorMessage(error) });
        }
      });
    return () => controller.abort();
  }, [client, ticker, reload]);

  return (
    <section className="view predict-view" aria-labelledby="predict-title">
      <header className="view-header view-header--with-control">
        <div>
          <p className="eyebrow">Next-session direction</p>
          <h1 id="predict-title">Prediction</h1>
          <p className="view-description">
            The baseline Random Forest's forecast for the next trading session,
            made from the latest complete row of technical features.
          </p>
        </div>
        <form
          className="field-control"
          onSubmit={(event) => {
            event.preventDefault();
            const next = tickerInput.trim().toUpperCase();
            if (!next) return;
            if (next === ticker) setReload((value) => value + 1);
            else setTicker(next);
          }}
        >
          <label htmlFor="predict-ticker">Ticker</label>
          <input
            id="predict-ticker"
            value={tickerInput}
            maxLength={16}
            pattern="[A-Za-z0-9.\-]+"
            onChange={(event) => setTickerInput(event.target.value)}
          />
          <button className="button button-primary" type="submit">
            Predict
          </button>
        </form>
      </header>

      {state.loading ? (
        <section className="state-panel loading-state" role="status" aria-live="polite">
          <p className="eyebrow">PAISA prediction API</p>
          <h1>Predicting {ticker}…</h1>
        </section>
      ) : state.error ? (
        <section className="state-panel error-state" role="alert">
          <span className="state-icon" aria-hidden="true">!</span>
          <p className="eyebrow">API error</p>
          <h1>No prediction for {ticker}</h1>
          <p>{state.error}</p>
          <p className="state-help">
            Run the data pipeline with --train for this ticker, then retry.
          </p>
          <button
            className="button button-primary"
            type="button"
            onClick={() => setReload((value) => value + 1)}
          >
            Retry request
          </button>
        </section>
      ) : state.data ? (
        <PredictionResult data={state.data} />
      ) : null}

      <NewsPanel client={client} ticker={ticker} />
    </section>
  );
}

function PredictionResult({ data }: { data: PredictionResponse }) {
  const { prediction, explanation } = data;
  const isUp = prediction.predicted_direction === "up";
  const provider = data.data_provider ?? null;
  const synthetic = provider !== null && SYNTHETIC_PROVIDERS.has(provider);

  return (
    <>
      {synthetic ? (
        <p className="notice warning" role="alert">
          Built from synthetic sample prices, not real market data. Use only to
          check that the system works.
        </p>
      ) : null}

      <div className="card-grid count-grid" aria-label="Prediction summary">
        <article className={`metric-card ${isUp ? "accent" : "amber"}`}>
          <p>Next session ({data.ticker})</p>
          <strong data-testid="predicted-direction">
            {isUp ? "▲ Up" : "▼ Down"}
          </strong>
        </article>
        <article className="metric-card blue">
          <p>Model confidence</p>
          <strong>{formatPercent(prediction.confidence)}</strong>
        </article>
        <article className="metric-card teal">
          <p>Probability up / down</p>
          <strong>
            {formatPercent(prediction.class_probabilities.up)} /{" "}
            {formatPercent(prediction.class_probabilities.down)}
          </strong>
        </article>
      </div>

      <section className="panel" aria-labelledby="predict-context-title">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Context</p>
            <h2 id="predict-context-title">What this prediction is based on</h2>
          </div>
        </div>
        <dl className="metadata-grid">
          <div>
            <dt>Features as of</dt>
            <dd>
              <time dateTime={data.as_of_date}>{formatDate(data.as_of_date)}</time>
            </dd>
          </div>
          <div>
            <dt>Model</dt>
            <dd>{humanize(data.model)}</dd>
          </div>
          <div>
            <dt>Price data source</dt>
            <dd>{provider ? humanize(provider) : "Not recorded"}</dd>
          </div>
          <div>
            <dt>Target</dt>
            <dd>{humanize(prediction.target)}</dd>
          </div>
        </dl>
      </section>

      <section className="panel" aria-labelledby="predict-factors-title">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Explanation</p>
            <h2 id="predict-factors-title">Top factors</h2>
          </div>
        </div>
        <p className="view-description">{explanation.method}</p>
        <div className="table-wrap">
          <table>
            <caption className="sr-only">
              Most important model features and their latest values
            </caption>
            <thead>
              <tr>
                <th scope="col">Feature</th>
                <th scope="col">Global importance</th>
                <th scope="col">Latest value</th>
              </tr>
            </thead>
            <tbody>
              {explanation.top_factors.map((factor) => (
                <tr key={factor.feature}>
                  <th scope="row">{factor.feature}</th>
                  <td>{formatPercent(factor.importance)}</td>
                  <td>
                    {formatNumber(
                      factor.latest_value,
                      factor.latest_value !== null && Math.abs(factor.latest_value) < 1 ? 4 : 2,
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <aside className="disclaimer" aria-label="Academic simulation disclaimer">
        {data.disclaimer}
      </aside>
    </>
  );
}
