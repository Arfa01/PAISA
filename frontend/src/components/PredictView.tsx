import { useEffect, useMemo, useState } from "react";

import { apiErrorMessage, type PaisaApiClient } from "../api/client";
import type {
  SelectedLocalExplanation,
  SelectedModelEvalSplit,
  SelectedPredictionResponse,
} from "../api/types";
import { formatDate, formatNumber, formatPercent, humanize } from "../utils/format";
import { NewsPanel } from "./NewsPanel";

const DEFAULT_TICKER = "OGDC";
const SYNTHETIC_PROVIDERS = new Set(["sample"]);
const UP_COLOR = "#0f766e";
const DOWN_COLOR = "#c2410c";

interface PredictViewProps {
  client: PaisaApiClient;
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

export function PredictView({ client }: PredictViewProps) {
  const [tickerInput, setTickerInput] = useState(DEFAULT_TICKER);
  const [ticker, setTicker] = useState(DEFAULT_TICKER);
  const [selectedDate, setSelectedDate] = useState<string | undefined>(undefined);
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
      .getSelectedPrediction(ticker, selectedDate, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) {
          setState({ data, loading: false, error: null });
        }
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setState({ data: null, loading: false, error: apiErrorMessage(error) });
        }
      });
    return () => controller.abort();
  }, [client, ticker, selectedDate, reload]);

  return (
    <section className="view predict-view" aria-labelledby="predict-title">
      <header className="view-header view-header--with-control">
        <div>
          <p className="eyebrow">Validation-selected model</p>
          <h1 id="predict-title">Prediction</h1>
          <p className="view-description">
            Next-session direction forecast served from the validation-selected model
            in the verified unified comparison pack, with its verified local explanation.
          </p>
        </div>
        <form
          className="field-control"
          onSubmit={(event) => {
            event.preventDefault();
            const next = tickerInput.trim().toUpperCase();
            if (!next) return;
            setSelectedDate(undefined);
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
            Fail-closed policy: this view only serves checksum-verified predictions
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
          onSelectDate={(nextDate) => setSelectedDate(nextDate)}
        />
      ) : null}

      <NewsPanel client={client} ticker={ticker} />
    </section>
  );
}

function SelectedPredictionResult({
  data,
  onSelectDate,
}: {
  data: SelectedPredictionResponse;
  onSelectDate: (targetDate: string) => void;
}) {
  const { prediction, selected_model: model, evaluation } = data;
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
          <p>
            Next session ({data.ticker} · {formatDate(data.target_date)})
          </p>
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
            <p className="eyebrow">Selected model · Verified SHA-256</p>
            <h2 id="predict-context-title">
              {model.variant_id} · {humanize(model.algorithm)} ({model.label})
            </h2>
          </div>
          {data.available_target_dates.length > 1 ? (
            <label className="field-control" htmlFor="predict-target-date">
              <span>Target date</span>
              <select
                id="predict-target-date"
                value={data.target_date}
                onChange={(event) => onSelectDate(event.target.value)}
              >
                {[...data.available_target_dates].reverse().map((date) => (
                  <option key={date} value={date}>
                    {date}
                  </option>
                ))}
              </select>
            </label>
          ) : null}
        </div>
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
            <dt>Target session</dt>
            <dd>
              <time dateTime={data.target_date}>{formatDate(data.target_date)}</time>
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
            <dt>Training run</dt>
            <dd>{model.training_run_id ?? "Not recorded"}</dd>
          </div>
        </dl>
      </section>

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

      <section className="panel" aria-labelledby="predict-local-explanation-title">
        <div className="section-heading">
          <div>
            <p className="eyebrow">
              Today&apos;s local explanation
              {data.local_explanation
                ? ` · ${data.local_explanation.explainer_method}`
                : ""}
            </p>
            <h2 id="predict-local-explanation-title">
              Why {model.variant_id} predicted {isUp ? "Up" : "Down"} for{" "}
              {formatDate(data.target_date)}
            </h2>
          </div>
          {data.local_explanation ? (
            <p className="criteria-note">
              Verified run: {data.local_explanation.source_pack_run_id}
            </p>
          ) : null}
        </div>
        {data.local_explanation ? (
          <SelectedLocalExplanationPanel
            explanation={data.local_explanation}
            variantId={model.variant_id}
            targetDate={data.target_date}
            featureDate={data.feature_date}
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
}: {
  explanation: SelectedLocalExplanation;
  variantId: string;
  targetDate: string;
  featureDate: string;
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
        Using data up to {formatDate(featureDate)} for {formatDate(targetDate)}:
        starts from model average{" "}
        <strong>{formatPercent(explanation.expected_value)}</strong> and adds up to{" "}
        <strong>{formatPercent(explanation.probability_up)}</strong> chance of an up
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
              This day&apos;s up-probability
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
