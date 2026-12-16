import { featureLabel } from "../utils/featureLabel";
import { useEffect, useMemo, useState } from "react";

import { ApiError, apiErrorMessage, type PaisaApiClient } from "../api/client";
import type { ExplanationDetail, LocalExplanation } from "../api/schemas";
import { formatInteger, formatNumber } from "../utils/format";

const UP = "#3975d4"; // pushed the up-probability higher
const DOWN = "#d59128"; // pushed the up-probability lower
const TOP_FEATURES = 10;

interface AsyncState<T> {
  data: T | null;
  loading: boolean;
  error: string | null;
}

const idle = <T,>(): AsyncState<T> => ({ data: null, loading: false, error: null });

const points = (value: number) =>
  `${value >= 0 ? "+" : "−"}${formatNumber(Math.abs(value * 100), 2)} pts`;
const percent = (value: number) => `${formatNumber(value * 100, 1)}%`;

function formatAlgorithmLabel(algorithm: string): string {
  if (algorithm === "xgboost") return "XGBoost";
  if (algorithm === "lstm") return "LSTM";
  if (algorithm === "random_forest") return "Random forest";
  return algorithm;
}

export function ExplanationsView({ client, comparisonId, initialModel }: { client: PaisaApiClient; comparisonId?: string; initialModel?: string }) {
  const [detail, setDetail] = useState<AsyncState<ExplanationDetail>>({
    ...idle(),
    loading: true,
  });
  const [reload, setReload] = useState(0);
  const [modelId, setModelId] = useState(initialModel ?? "M-001");
  const [targetDate, setTargetDate] = useState("");
  const [local, setLocal] = useState<AsyncState<LocalExplanation>>(idle);

  useEffect(() => {
    const controller = new AbortController();
    setDetail({ data: null, loading: true, error: null });
    client
      .listExplanationRuns(controller.signal)
      .then(async (list) => {
        const runId = list.default_run_id ?? list.runs[0]?.run_id;
        if (!runId) throw new ApiError("No verified SHAP explanation run is available yet.", "http", 404);
        const ids = new Set([runId, ...list.runs.map(run => run.run_id)]);
        for (const id of ids) {
          if (controller.signal.aborted) return;
          const result = await client.getExplanations(id, controller.signal);
          if (!comparisonId || result.sources.unified_comparison === comparisonId) return result;
        }
        throw new ApiError("No verified explanation matches the selected comparison.", "http", 404);
      })
      .then((data) => {
        if (!data || controller.signal.aborted) return;
        setDetail({ data, loading: false, error: null });
        setModelId((current) =>
          data.models.some((item) => item.model_id === current)
            ? current
            : (data.models[0]?.model_id ?? "M-001"),
        );
        setTargetDate(data.target_dates[data.target_dates.length - 1] ?? "");
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setDetail({ data: null, loading: false, error: apiErrorMessage(error) });
        }
      });
    return () => controller.abort();
  }, [client, reload, comparisonId]);

  const runId = detail.data?.run_id;
  useEffect(() => {
    if (!runId || !targetDate) return;
    const controller = new AbortController();
    setLocal({ data: null, loading: true, error: null });
    client
      .getLocalExplanation(runId, modelId, targetDate, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setLocal({ data, loading: false, error: null });
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setLocal({ data: null, loading: false, error: apiErrorMessage(error) });
        }
      });
    return () => controller.abort();
  }, [client, runId, modelId, targetDate]);

  if (detail.loading) {
    return (
      <section className="state-panel loading-state" role="status" aria-live="polite">
        <div className="loading-orbit" aria-hidden="true"><span /></div>
        <p className="eyebrow">Explanations API</p>
        <h1>Verifying the SHAP explanation pack…</h1>
        <p>The first load re-checks every file and can take about 15 seconds.</p>
      </section>
    );
  }
  if (detail.error || !detail.data) {
    return (
      <section className="state-panel error-state" role="alert">
        <span className="state-icon" aria-hidden="true">!</span>
        <p className="eyebrow">Explanations API error</p>
        <h1>SHAP explanations could not be loaded</h1>
        <p>{detail.error}</p>
        <button
          className="button button-primary"
          type="button"
          onClick={() => setReload((value) => value + 1)}
        >
          Retry request
        </button>
      </section>
    );
  }

  const data = detail.data;
  const model = data.models.find((item) => item.model_id === modelId) ?? data.models[0];
  if (!model) return null;
  const firstModelId = data.models[0]?.model_id ?? "";
  const lastModelId = data.models[data.models.length - 1]?.model_id ?? "";
  const hasLstm = data.models.some((item) => item.algorithm === "lstm");
  const modelMethodLabel =
    model.explainer_method ??
    (model.algorithm === "lstm" ? "Expected Gradients (LSTM)" : "Tree SHAP");

  return (
    <section className="view explanations-view" aria-labelledby="explanations-title">
      <header className="view-header view-header--with-control">
        <div>
          <p className="eyebrow">
            {hasLstm ? "Tree SHAP & LSTM Expected Gradients" : "Tree SHAP"} ·{" "}
            {firstModelId === lastModelId
              ? firstModelId
              : `${firstModelId} to ${lastModelId}`}
          </p>
          <h1 id="explanations-title">What influenced {model.model_id}?</h1>
          <p className="view-description">
            Start with the inputs that mattered most across the test period. Choose a date below to see what pushed that day’s prediction up or down.
          </p>
        </div>
        <label className="field-control" htmlFor="explanation-model-select">
          <span>Model</span>
          <select
            id="explanation-model-select"
            value={model.model_id}
            onChange={(event) => setModelId(event.target.value)}
          >
            {data.models.map((item) => (
              <option key={item.model_id} value={item.model_id}>
                {item.model_id} · {formatAlgorithmLabel(item.algorithm)}
              </option>
            ))}
          </select>
        </label>
      </header>

      <aside className="disclaimer" aria-label="Academic simulation disclaimer">
        {data.disclaimer}
      </aside>

      <details className="research-evidence"><summary>Explanation method and source runs</summary>
      <section className="panel" aria-labelledby="explanation-context-title">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Evidence</p>
            <h2 id="explanation-context-title">Explained run</h2>
          </div>
          <p>{data.interpretation_policy}</p>
        </div>
        <dl className="metadata-grid">
          <div><dt>Explanation run</dt><dd className="identifier">{data.run_id}</dd></div>
          {data.companion_lstm_run_id ? (
            <div>
              <dt>LSTM explanation run</dt>
              <dd className="identifier">{data.companion_lstm_run_id}</dd>
            </div>
          ) : null}
          <div><dt>Selected model method</dt><dd>{modelMethodLabel}</dd></div>
          <div><dt>Verification</dt><dd>{data.integrity_status} · re-checked on load</dd></div>
          <div><dt>Comparison run</dt><dd className="identifier">{data.sources.unified_comparison}</dd></div>
          <div><dt>Training run</dt><dd className="identifier">{data.sources.model_training}</dd></div>
          {data.sources.lstm_experiment ? (
            <div>
              <dt>LSTM run</dt>
              <dd className="identifier">{data.sources.lstm_experiment}</dd>
            </div>
          ) : null}
          <div>
            <dt>Days explained</dt>
            <dd>
              {formatInteger(data.row_count)} ({data.target_dates[0]} to{" "}
              {data.target_dates[data.target_dates.length - 1]})
            </dd>
          </div>
          <div><dt>SHAP version</dt><dd>{data.shap_version}</dd></div>
        </dl>
      </section>

      </details>
      <section className="panel" aria-labelledby="global-importance-title">
        <div className="section-heading">
          <div>
            <p className="eyebrow">
              Across all {formatInteger(data.row_count)} days · {modelMethodLabel}
            </p>
            <h2 id="global-importance-title">What {model.model_id} relies on most</h2>
          </div>
          <p>
            Share of the model&apos;s total attribution, averaged over every explained
            day. A large share means the input moved this model&apos;s output a lot,
            in either direction.
          </p>
        </div>
        <ImportanceBars features={model.features.slice(0, TOP_FEATURES)} />
      </section>

      <section className="panel" aria-labelledby="local-explanation-title">
        <div className="section-heading">
          <div>
            <p className="eyebrow">One prediction · {modelMethodLabel}</p>
            <h2 id="local-explanation-title">How {model.model_id} reached one day&apos;s answer</h2>
          </div>
          <label className="field-control" htmlFor="explanation-date-select">
            <span>Target date</span>
            <select
              id="explanation-date-select"
              value={targetDate}
              onChange={(event) => setTargetDate(event.target.value)}
            >
              {[...data.target_dates].reverse().map((date) => (
                <option key={date} value={date}>{date}</option>
              ))}
            </select>
          </label>
        </div>
        {local.loading ? (
          <p role="status">Loading {targetDate}…</p>
        ) : local.error ? (
          <p role="alert">{local.error}</p>
        ) : local.data ? (
          <LocalWaterfall explanation={local.data} />
        ) : null}
      </section>

      <section className="panel" aria-labelledby="cross-model-title">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Agreement</p>
            <h2 id="cross-model-title">
              Do all {data.models.length} models rely on the same inputs?
            </h2>
          </div>
          <p>Rank 1 is the input with the largest average attribution for that model.</p>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Input</th>
                {data.models.map((item) => (
                  <th scope="col" key={item.model_id}>{item.model_id}</th>
                ))}
                <th scope="col">Rank spread</th>
              </tr>
            </thead>
            <tbody>
              {data.cross_model.map((row) => (
                <tr key={row.feature_name}>
                  <th scope="row" className="table-primary" title={row.feature_name}>{featureLabel(row.feature_name)}</th>
                  {data.models.map((item) => {
                    const rank = row.ranks[item.model_id];
                    return (
                      <td key={item.model_id} className={rank !== undefined && rank <= 3 ? "shap-top-rank" : undefined}>
                        {rank ?? "—"}
                      </td>
                    );
                  })}
                  <td>{row.rank_range}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel notice-panel" aria-labelledby="explanation-limits-title">
        <p className="eyebrow">Read with care</p>
        <h2 id="explanation-limits-title">Limitations</h2>
        <ul className="notice-list">
          {data.limitations.map((item) => <li key={item}>{item}</li>)}
        </ul>
      </section>
    </section>
  );
}

function ImportanceBars({ features }: { features: ExplanationDetail["models"][number]["features"] }) {
  const rowHeight = 30;
  const labelWidth = 295;
  const plotWidth = 520;
  const max = Math.max(Number.EPSILON, ...features.map((item) => item.share_of_total_absolute_attribution));
  return (
    <figure className="shap-chart">
      <svg
        viewBox={`0 0 ${labelWidth + plotWidth + 70} ${features.length * rowHeight}`}
        role="img"
        aria-label="Average share of attribution per input"
      >
        {features.map((item, index) => {
          const width = Math.max(2, (item.share_of_total_absolute_attribution / max) * plotWidth);
          const y = index * rowHeight;
          return (
            <g key={item.feature_name}>
              <title>
                {`${item.feature_name}: ${percent(item.share_of_total_absolute_attribution)} of attribution; pushed up on ${item.positive_contribution_count} days, down on ${item.negative_contribution_count} days`}
              </title>
              <rect x={0} y={y} width={labelWidth + plotWidth + 70} height={rowHeight} fill="transparent" />
              <text x={labelWidth - 10} y={y + 19} textAnchor="end" className="shap-label">
                {featureLabel(item.feature_name)}
              </text>
              <rect x={labelWidth} y={y + 7} width={width} height={16} rx={4} fill={UP} />
              <text x={labelWidth + width + 8} y={y + 19} className="shap-value">
                {percent(item.share_of_total_absolute_attribution)}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption>Top {features.length} inputs. Hover a bar for up and down day counts.</figcaption>
    </figure>
  );
}

function LocalWaterfall({ explanation }: { explanation: LocalExplanation }) {
  const rows = useMemo(() => {
    const shown = explanation.contributions.slice(0, TOP_FEATURES);
    const rest = explanation.contributions.slice(TOP_FEATURES);
    let running = explanation.expected_value;
    const steps = shown.map((item) => {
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
      running += total;
    }
    return steps;
  }, [explanation]);

  const rowHeight = 30;
  const labelWidth = 230;
  const plotWidth = 460;
  const all = [explanation.expected_value, explanation.probability_up, ...rows.map((row) => row.end)];
  const pad = (Math.max(...all) - Math.min(...all)) * 0.15 || 0.01;
  const lo = Math.min(...all) - pad;
  const hi = Math.max(...all) + pad;
  const x = (value: number) => labelWidth + ((value - lo) / (hi - lo)) * plotWidth;
  const height = (rows.length + 2) * rowHeight;
  const outcome = explanation.actual_class === 1 ? "up" : "flat or lower";
  const predicted = explanation.predicted_class === 1 ? "up" : "flat or lower";

  return (
    <>
      <p className="criteria-note">
        Prediction for {explanation.target_date} (using data up to {explanation.feature_date}):{" "}
        <strong>{percent(explanation.probability_up)}</strong> model-estimated probability of a higher close, so the
        model said <strong>{predicted}</strong>. The actual day was <strong>{outcome}</strong>.
      </p>
      <figure className="shap-chart">
        <svg
          viewBox={`0 0 ${labelWidth + plotWidth + 90} ${height}`}
          role="img"
          aria-label={`${explanation.explainer_method} waterfall for ${explanation.model_id} on ${explanation.target_date}`}
        >
          <line x1={x(explanation.expected_value)} x2={x(explanation.expected_value)} y1={0} y2={height} className="shap-guide" />
          <WaterfallMarker y={0} x={x(explanation.expected_value)} label="Model average" value={percent(explanation.expected_value)} labelWidth={labelWidth} />
          {rows.map((row, index) => {
            const y = (index + 1) * rowHeight;
            const left = x(Math.min(row.start, row.end));
            const width = Math.max(2, Math.abs(x(row.end) - x(row.start)));
            const valueX = row.value >= 0 ? left + width + 6 : left - 6;
            return (
              <g key={row.label}>
                <title>{`${row.label} (${row.detail}): ${points(row.value)}`}</title>
                <rect x={0} y={y} width={labelWidth + plotWidth + 90} height={rowHeight} fill="transparent" />
                <text x={labelWidth - 10} y={y + 19} textAnchor="end" className="shap-label">
                  {row.label} <tspan className="shap-detail">{row.detail}</tspan>
                </text>
                <rect x={left} y={y + 7} width={width} height={16} rx={4} fill={row.value >= 0 ? UP : DOWN} />
                <text x={valueX} y={y + 19} textAnchor={row.value >= 0 ? "start" : "end"} className="shap-value">
                  {points(row.value)}
                </text>
              </g>
            );
          })}
          <WaterfallMarker y={(rows.length + 1) * rowHeight} x={x(explanation.probability_up)} label="This day's up-probability" value={percent(explanation.probability_up)} labelWidth={labelWidth} />
        </svg>
        <figcaption>
          <span className="shap-key" style={{ background: UP }} /> pushed the up-probability higher{" "}
          <span className="shap-key" style={{ background: DOWN }} /> pushed it lower. Steps add up
          from the model average to this day&apos;s probability within numerical tolerance.
        </figcaption>
      </figure>
    </>
  );
}

function WaterfallMarker({
  x,
  y,
  label,
  value,
  labelWidth,
}: {
  x: number;
  y: number;
  label: string;
  value: string;
  labelWidth: number;
}) {
  return (
    <g>
      <text x={labelWidth - 10} y={y + 19} textAnchor="end" className="shap-label shap-strong">
        {label}
      </text>
      <circle cx={x} cy={y + 15} r={5} className="shap-marker" />
      <text x={x + 10} y={y + 19} className="shap-value shap-strong">{value}</text>
    </g>
  );
}
