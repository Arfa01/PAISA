import { useEffect, useMemo, useState } from "react";

import { ApiError, apiErrorMessage, type PaisaApiClient } from "../api/client";
import type {
  SelectedLocalExplanation,
  SelectedModelEvalSplit,
  SelectedPredictionResponse,
} from "../api/types";
import { formatDate, formatNumber, formatPercent, humanize } from "../utils/format";
import { useForecastStatus } from "../utils/forecastTime";
import { NewsPanel } from "./NewsPanel";
import type { PredictionHistory } from "../api/controlSchemas";

const DEFAULT_TICKER = "OGDC";
const SYNTHETIC_PROVIDERS = new Set(["sample"]);
const UP_COLOR = "#0f766e";
const DOWN_COLOR = "#c2410c";

interface PredictViewProps {
  client: PaisaApiClient;
  symbol?: string;
  comparisonId?: string | null;
  matching?: boolean;
}

interface PredictionState {
  data: SelectedPredictionResponse | null;
  loading: boolean;
  error: string | null;
}

function formatTrainedAt(iso: string | null): string {
  if (!iso) return "Not recorded";
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return iso;
  return `${parsed.toISOString().slice(0, 16).replace("T", " ")} UTC`;
}

function formatPoints(value: number): string {
  const pts = value * 100;
  return `${pts >= 0 ? "+" : ""}${pts.toFixed(2)} pts`;
}

export function PredictView({ client, symbol, comparisonId, matching }: PredictViewProps) {
  const [tickerInput, setTickerInput] = useState(symbol ?? DEFAULT_TICKER);
  const [ticker, setTicker] = useState(symbol ?? DEFAULT_TICKER);
  const [pastDate, setPastDate] = useState<string | undefined>(undefined);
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
      .getSelectedPrediction(ticker, pastDate, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) {
          if (data.ticker !== ticker) throw new ApiError("Forecast ticker mismatch", "malformed");
          setState({ data, loading: false, error: null });
        }
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setState({ data: null, loading: false, error: apiErrorMessage(error) });
        }
      });
    return () => controller.abort();
  }, [client, ticker, pastDate, reload]);

  return (
    <section className="view predict-view" aria-labelledby="predict-title">
      <header className="view-header view-header--with-control">
        <div>
          <p className="eyebrow">Validation-selected model</p>
          <h1 id="predict-title">Predictions &amp; backtests</h1>
          <p className="view-description">
            Review the saved forecast and its date, then compare past predictions with actual closes and simulated portfolio results.
          </p>
        </div>
        {symbol ? <strong>{symbol}</strong> : <form
          className="field-control"
          onSubmit={(event) => {
            event.preventDefault();
            const next = tickerInput.trim().toUpperCase();
            if (!next) return;
            setPastDate(undefined);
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
        </form>}
      </header>

      {!matching && symbol && state.data && comparisonId !== state.data.comparison_id && (
        <p className="scope-note">Separate forecast for {symbol} · {state.data.comparison_id}. Its model may differ from the selected historical run.</p>
      )}
      {state.loading ? (
        <section className="state-panel loading-state" role="status" aria-live="polite">
          <p className="eyebrow">PAISA verified prediction API</p>
          <h1>Loading {ticker} prediction…</h1>
        </section>
      ) : state.error ? (
        <section className="state-panel error-state" role="alert">
          <span className="state-icon" aria-hidden="true">!</span>
          <p className="eyebrow">Selected model unavailable</p>
          <h1>No verified prediction for {ticker}</h1>
          <p>{state.error}</p>
          <p className="state-help">
            Fail-closed policy: this view only serves checksum-verified forecasts
            from the validation-selected model and will not silently fall back to the
            legacy v0 baseline.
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
        <SelectedPredictionResult
          data={state.data}
          selectedPastDate={pastDate ?? ""}
          onSelectPastDate={(next) => setPastDate(next || undefined)}
        />
      ) : null}

      <LivePredictionHistory key={`${ticker}-${reload}`} client={client} ticker={ticker} />
      {!symbol && <NewsPanel client={client} ticker={ticker} />}
    </section>
  );
}

function LivePredictionHistory({ client, ticker }: PredictViewProps & { ticker: string }) {
  const [history, setHistory] = useState<PredictionHistory | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const result = await client.getPredictionHistory(ticker, controller.signal);
        if (!controller.signal.aborted) setHistory(result);
      } catch {
        if (!controller.signal.aborted) setFailed(true);
      }
    }
    void load();
    return () => controller.abort();
  }, [client, ticker]);

  return (
    <section className="panel" aria-labelledby="prediction-history-title">
      <h2 id="prediction-history-title">Live Prediction History</h2>
      {failed ? <p role="alert">Prediction history is unavailable.</p> : !history ? (
        <p role="status">Loading prediction history…</p>
      ) : history.rows.length === 0 ? (
        <p>No live forecasts have been recorded yet. Past forecasts are never backfilled.</p>
      ) : (
        <>
          {history.hit_rate === null || history.previous_day_hit_rate === null ? (
            <p>Waiting for enough closing prices to compare the live forecasts with the baseline.</p>
          ) : (
            <p>
              Running hit rate {formatPercent(history.hit_rate)} · Previous-day direction{" "}
              {formatPercent(history.previous_day_hit_rate)} · {history.scored_sessions} scored sessions
            </p>
          )}
          <table>
            <thead><tr><th>Session</th><th>Model</th><th>Forecast</th><th>Up probability</th><th>Outcome</th></tr></thead>
            <tbody>
              {history.rows.map((row) => (
                <tr key={row.forecast_id}>
                  <td>{formatDate(row.target_session_date)}</td>
                  <td>{row.model_variant_id}</td>
                  <td>{humanize(row.predicted_direction)}</td>
                  <td>{formatPercent(row.probability_up)}</td>
                  <td>{row.actual_direction ? humanize(row.actual_direction) : "Unscored"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
      {history && <p className="criteria-note">{history.disclaimer}</p>}
    </section>
  );
}

function SelectedPredictionResult({
  data,
  selectedPastDate,
  onSelectPastDate,
}: {
  data: SelectedPredictionResponse;
  selectedPastDate: string;
  onSelectPastDate: (targetDate: string) => void;
}) {
  const { prediction, selected_model: model, evaluation } = data;
  const isUp = prediction.predicted_direction === "up";
  const timing = useForecastStatus(data);
  const isForecast = data.mode === "forecast";
  const provider = data.data_provider ?? null;
  const synthetic = provider !== null && SYNTHETIC_PROVIDERS.has(provider);
  const staleWarning = data.staleness?.is_data_stale
    ? data.staleness.stale_data_warning
    : null;

  return (
    <>
      {synthetic ? (
        <p className="notice warning" role="alert">
          Built from synthetic sample prices, not real market data. Use only to
          check that the system works.
        </p>
      ) : null}

      {staleWarning ? (
        <p className="notice warning" role="alert" data-testid="stale-data-warning">
          {staleWarning}
        </p>
      ) : null}

      <p className="criteria-note" data-testid="forecast-horizon-banner">
        {isForecast ? (
          <>
            <strong>{timing}</strong> · Generated {formatTrainedAt(data.generated_at)}.{" "}
            Data up to <strong>{formatDate(data.latest_data_date)}</strong>, forecast
            for next session after it (est.{" "}
            <strong>{formatDate(data.estimated_next_session_date ?? data.target_date)}</strong>
            ). Weekday estimate only. Exchange holidays and hours are unconfirmed.
          </>
        ) : (
          <>
            Evaluated past session: data up to{" "}
            <strong>{formatDate(data.feature_date)}</strong>, evaluated on{" "}
            <strong>{formatDate(data.target_date)}</strong> (outcome already known).
          </>
        )}
      </p>

      <div className="card-grid count-grid" aria-label="Prediction summary">
        <article className={`metric-card ${isUp ? "accent" : "amber"}`}>
          <p>
            {isForecast
              ? `Next session after ${formatDate(data.latest_data_date)} (${data.ticker})`
              : `Past prediction (${data.ticker} · ${formatDate(data.target_date)})`}
          </p>
          <strong data-testid="predicted-direction">
            {isUp ? "▲ Up" : "Flat or lower"}
          </strong>
        </article>
        <article className="metric-card blue">
          <p>Model confidence</p>
          <strong>{formatPercent(prediction.confidence)}</strong>
        </article>
        <article className="metric-card teal">
          <p>Probability up / flat or lower</p>
          <strong>
            {formatPercent(prediction.class_probabilities.up)} /{" "}
            {formatPercent(prediction.class_probabilities.down)}
          </strong>
        </article>
        {!isForecast && data.actual_outcome ? (
          <article
            className={`metric-card ${data.actual_outcome.prediction_correct ? "accent" : "amber"}`}
            data-testid="actual-outcome-card"
          >
            <p>Actual outcome ({formatDate(data.target_date)})</p>
            <strong>
              {data.actual_outcome.actual_direction === "up" ? "▲ Up" : "Flat or lower"} ·{" "}
              {data.actual_outcome.prediction_correct ? "Correct" : "Incorrect"}
            </strong>
          </article>
        ) : null}
      </div>

      <section className="panel" aria-labelledby="predict-context-title">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Selected model · Verified SHA-256</p>
            <h2 id="predict-context-title">
              {model.variant_id} · {humanize(model.algorithm)} ({model.label})
            </h2>
          </div>
          {data.available_target_dates.length > 0 ? (
            <label className="field-control" htmlFor="predict-past-session">
              <span>Evaluated past sessions</span>
              <select
                id="predict-past-session"
                value={selectedPastDate}
                onChange={(event) => onSelectPastDate(event.target.value)}
              >
                <option value="">
                  Verified forecast
                </option>
                {[...data.available_target_dates].reverse().map((date) => (
                  <option key={date} value={date}>
                    Evaluated: {date}
                  </option>
                ))}
              </select>
            </label>
          ) : null}
        </div>
        <details className="research-evidence"><summary>Model, dates and verification</summary>
        <dl className="metadata-grid">
          <div>
            <dt>Selected model</dt>
            <dd data-testid="selected-model-id">
              {model.variant_id} ({humanize(model.algorithm)})
            </dd>
          </div>
          <div>
            <dt>Selection basis</dt>
            <dd>
              {humanize(model.selection_scope)} only ({model.selection_criterion})
            </dd>
          </div>
          <div>
            <dt>Trained at</dt>
            <dd data-testid="model-trained-at">{formatTrainedAt(model.trained_at)}</dd>
          </div>
          <div>
            <dt>Latest data date</dt>
            <dd>
              <time dateTime={data.latest_data_date}>
                {formatDate(data.latest_data_date)}
              </time>
            </dd>
          </div>
          <div>
            <dt>{isForecast ? "Forecast target" : "Evaluated session"}</dt>
            <dd>
              {isForecast
                ? `Next session after ${formatDate(data.latest_data_date)} (est. ${formatDate(data.target_date)})`
                : formatDate(data.target_date)}
            </dd>
          </div>
          <div>
            <dt>Price data source</dt>
            <dd>{provider ? humanize(provider) : "Not recorded"}</dd>
          </div>
          <div>
            <dt>Comparison pack</dt>
            <dd>{data.comparison_id}</dd>
          </div>
          <div>
            <dt>{isForecast ? "Verified forecast pack" : "Training run"}</dt>
            <dd>
              {isForecast
                ? (data.forecast_id ?? "Not recorded")
                : (model.training_run_id ?? "Not recorded")}
            </dd>
          </div>
        </dl>
        </details>
      </section>

      <details className="research-evidence"><summary>Forecast accuracy against simple rules</summary>
      <section className="panel" aria-labelledby="predict-baselines-title">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Model quality</p>
            <h2 id="predict-baselines-title">Accuracy vs. simple baselines</h2>
          </div>
          <p>
            Model selection uses validation scores only; shared holdout scores are
            reported for out-of-sample evaluation.
          </p>
        </div>
        <BaselineComparisonTable
          modelLabel={`${model.variant_id} (${humanize(model.algorithm)})`}
          validation={evaluation.validation}
          holdout={evaluation.shared_holdout}
        />
      </section>

      </details>
      <section className="panel" aria-labelledby="predict-local-explanation-title">
        <div className="section-heading">
          <div>
            <p className="eyebrow">
              {isForecast ? "Forecast local explanation" : "Past session local explanation"}
              {data.local_explanation
                ? ` · ${data.local_explanation.explainer_method}`
                : ""}
            </p>
            <h2 id="predict-local-explanation-title">
              Why {model.variant_id} predicted {isUp ? "Up" : "Flat or lower"}{" "}
              {isForecast
                ? `for the next session after ${formatDate(data.latest_data_date)}`
                : `for ${formatDate(data.target_date)}`}
            </h2>
          </div>
          {data.local_explanation ? (
            <p className="criteria-note">
              Verified pack: {data.local_explanation.source_pack_run_id}
            </p>
          ) : null}
        </div>
        {data.local_explanation ? (
          <SelectedLocalExplanationPanel
            explanation={data.local_explanation}
            variantId={model.variant_id}
            targetDate={data.target_date}
            featureDate={data.feature_date}
            isForecast={isForecast}
          />
        ) : (
          <p className="notice" role="status">
            {data.explanation_unavailable_reason ??
              "No verified local explanation is available for this date."}
          </p>
        )}
      </section>

      <aside className="disclaimer" aria-label="Academic simulation disclaimer">
        {data.disclaimer}
      </aside>
    </>
  );
}

function BaselineComparisonTable({
  modelLabel,
  validation,
  holdout,
}: {
  modelLabel: string;
  validation: SelectedModelEvalSplit;
  holdout: SelectedModelEvalSplit;
}) {
  const baselineKeys = Array.from(
    new Set([...Object.keys(validation.baselines), ...Object.keys(holdout.baselines)]),
  );

  return (
    <div className="table-wrap">
      <table aria-label="Selected model accuracy compared with reference baselines">
        <thead>
          <tr>
            <th scope="col">Model / baseline</th>
            <th scope="col">Validation accuracy</th>
            <th scope="col">Validation bal. acc.</th>
            <th scope="col">Holdout accuracy</th>
            <th scope="col">Holdout bal. acc.</th>
          </tr>
        </thead>
        <tbody>
          <tr data-testid="selected-model-eval-row">
            <th scope="row" className="table-primary">
              {modelLabel} (selected)
            </th>
            <td>{formatPercent(validation.accuracy)}</td>
            <td>{formatPercent(validation.balanced_accuracy)}</td>
            <td>{formatPercent(holdout.accuracy)}</td>
            <td>{formatPercent(holdout.balanced_accuracy)}</td>
          </tr>
          {baselineKeys.map((key) => {
            const valBase = validation.baselines[key];
            const holdBase = holdout.baselines[key];
            const label = valBase?.label ?? holdBase?.label ?? humanize(key);
            return (
              <tr key={key}>
                <th scope="row">{label}</th>
                <td>{formatPercent(valBase?.accuracy ?? null)}</td>
                <td>{formatPercent(valBase?.balanced_accuracy ?? null)}</td>
                <td>{formatPercent(holdBase?.accuracy ?? null)}</td>
                <td>{formatPercent(holdBase?.balanced_accuracy ?? null)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function SelectedLocalExplanationPanel({
  explanation,
  variantId,
  targetDate,
  featureDate,
  isForecast,
}: {
  explanation: SelectedLocalExplanation;
  variantId: string;
  targetDate: string;
  featureDate: string;
  isForecast: boolean;
}) {
  const rows = useMemo(() => {
    const top = explanation.top_contributions.slice(0, 8);
    const topNames = new Set(top.map((item) => item.feature_name));
    const rest = explanation.contributions.filter(
      (item) => !topNames.has(item.feature_name),
    );
    let running = explanation.expected_value;
    const steps = top.map((item) => {
      const start = running;
      running += item.shap_value;
      return {
        label: item.feature_name,
        detail: `value ${formatNumber(item.feature_value, 2)}`,
        start,
        end: running,
        value: item.shap_value,
      };
    });
    if (rest.length) {
      const total = rest.reduce((sum, item) => sum + item.shap_value, 0);
      steps.push({
        label: `${rest.length} other inputs`,
        detail: "combined",
        start: running,
        end: running + total,
        value: total,
      });
    }
    return steps;
  }, [explanation]);

  const rowHeight = 30;
  const labelWidth = 230;
  const plotWidth = 460;
  const all = [
    explanation.expected_value,
    explanation.probability_up,
    ...rows.map((row) => row.end),
  ];
  const pad = (Math.max(...all) - Math.min(...all)) * 0.15 || 0.01;
  const lo = Math.min(...all) - pad;
  const hi = Math.max(...all) + pad;
  const x = (value: number) => labelWidth + ((value - lo) / (hi - lo)) * plotWidth;
  const height = (rows.length + 2) * rowHeight;

  return (
    <>
      <p className="criteria-note">
        {isForecast
          ? `Using data up to ${formatDate(featureDate)} for the next session after it:`
          : `Using data up to ${formatDate(featureDate)} for ${formatDate(targetDate)}:`}{" "}
        starts from model average{" "}
        <strong>{formatPercent(explanation.expected_value)}</strong> and reconstructs within numerical tolerance the{" "}
        <strong>{formatPercent(explanation.probability_up)}</strong> model probability of an up
        day (additivity error {explanation.additivity_error.toExponential(1)}).
      </p>
      <figure className="shap-chart">
        <svg
          viewBox={`0 0 ${labelWidth + plotWidth + 90} ${height}`}
          role="img"
          aria-label={`${explanation.explainer_method} waterfall for ${variantId} on ${targetDate}`}
        >
          <line
            x1={x(explanation.expected_value)}
            x2={x(explanation.expected_value)}
            y1={0}
            y2={height}
            className="shap-guide"
          />
          <g>
            <text
              x={labelWidth - 10}
              y={19}
              textAnchor="end"
              className="shap-label shap-strong"
            >
              Model average
            </text>
            <circle cx={x(explanation.expected_value)} cy={15} r={5} className="shap-marker" />
            <text
              x={x(explanation.expected_value) + 10}
              y={19}
              className="shap-value shap-strong"
            >
              {formatPercent(explanation.expected_value)}
            </text>
          </g>
          {rows.map((row, index) => {
            const y = (index + 1) * rowHeight;
            const left = x(Math.min(row.start, row.end));
            const width = Math.max(2, Math.abs(x(row.end) - x(row.start)));
            const valueX = row.value >= 0 ? left + width + 6 : left - 6;
            return (
              <g key={row.label}>
                <title>{`${row.label} (${row.detail}): ${formatPoints(row.value)}`}</title>
                <rect
                  x={0}
                  y={y}
                  width={labelWidth + plotWidth + 90}
                  height={rowHeight}
                  fill="transparent"
                />
                <text x={labelWidth - 10} y={y + 19} textAnchor="end" className="shap-label">
                  {row.label} <tspan className="shap-detail">{row.detail}</tspan>
                </text>
                <rect
                  x={left}
                  y={y + 7}
                  width={width}
                  height={16}
                  rx={4}
                  fill={row.value >= 0 ? UP_COLOR : DOWN_COLOR}
                />
                <text
                  x={valueX}
                  y={y + 19}
                  textAnchor={row.value >= 0 ? "start" : "end"}
                  className="shap-value"
                >
                  {formatPoints(row.value)}
                </text>
              </g>
            );
          })}
          <g>
            <text
              x={labelWidth - 10}
              y={(rows.length + 1) * rowHeight + 19}
              textAnchor="end"
              className="shap-label shap-strong"
            >
              {isForecast ? "Forecast up-probability" : "This day's up-probability"}
            </text>
            <circle
              cx={x(explanation.probability_up)}
              cy={(rows.length + 1) * rowHeight + 15}
              r={5}
              className="shap-marker"
            />
            <text
              x={x(explanation.probability_up) + 10}
              y={(rows.length + 1) * rowHeight + 19}
              className="shap-value shap-strong"
            >
              {formatPercent(explanation.probability_up)}
            </text>
          </g>
        </svg>
        <figcaption>
          <span className="shap-key" style={{ background: UP_COLOR }} /> pushed the
          up-probability higher{" "}
          <span className="shap-key" style={{ background: DOWN_COLOR }} /> pushed it
          lower.
          {explanation.interpretation_policy
            ? ` ${explanation.interpretation_policy}`
            : ""}
        </figcaption>
      </figure>
      <div className="table-wrap">
        <table aria-label="Top local feature contributions">
          <thead>
            <tr>
              <th scope="col">Feature</th>
              <th scope="col">Feature value</th>
              <th scope="col">Contribution to up-prob</th>
            </tr>
          </thead>
          <tbody>
            {explanation.top_contributions.map((item) => (
              <tr key={item.feature_name}>
                <th scope="row">{item.feature_name}</th>
                <td>
                  {formatNumber(
                    item.feature_value,
                    Math.abs(item.feature_value) < 1 ? 4 : 2,
                  )}
                </td>
                <td>{formatPoints(item.shap_value)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
