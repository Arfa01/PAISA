import { useCallback, useState } from "react";
import type { PaisaApiClient } from "../api/client";
import type { SelectedPredictionResponse } from "../api/types";
import { formatDate, formatInteger, formatPercent, humanize } from "../utils/format";
import { forecast, names } from "./data";
import { useResource } from "./useResource";
import { State, type Resource } from "./resource";

type Props = { result: Resource<SelectedPredictionResponse> };
const features: Record<string, string> = {
  open: "Opening price", close: "Closing price", volume: "Trading volume",
  daily_return: "Daily price change", volume_change: "Change in trading volume",
  log_return: "Logarithmic daily return",
  close_lag_1: "Previous closing price", volume_lag_1: "Previous trading volume",
  rsi_14: "Relative strength index (14 sessions)", macd_line: "MACD trend line",
  macd_signal: "MACD signal line", macd_hist: "MACD histogram",
};
function label(key: string) {
  if (Object.hasOwn(features, key)) return features[key];
  return humanize(key).replace(/^Close Lag (\d+)$/, "Closing price $1 sessions ago")
    .replace(/^Ma (\d+)$/, "$1-session moving average")
    .replace(/^Return Volatility (\d+)$/, "$1-session return volatility");
}

function featureValue(name: string, value: number) {
  if (/^(close|open|ma_)/.test(name)) return "PKR " + value.toFixed(2);
  if (/^(daily_return|volume_change|return_volatility_)/.test(name)) return formatPercent(value);
  return value.toLocaleString("en-US", { maximumSignificantDigits: 9 });
}

function Explanation({ result, client }: Props & { client: PaisaApiClient }) {
  const data = result.data;
  const [requested, setRequested] = useState(false);
  // A retry shares the API endpoint but must never replace the displayed prediction.
  const refresh = useResource(useCallback(async (signal: AbortSignal) => {
    const next = await forecast(client, signal);
    return next.forecast_id === data?.forecast_id && next.comparison_id === data.comparison_id &&
      next.selected_model.registered_model_id === data.selected_model.registered_model_id &&
      next.feature_date === data.feature_date && next.target_date === data.target_date &&
      next.selected_model.variant_id === data.selected_model.variant_id ? next.local_explanation : null;
  }, [client, data]), requested && !!data);
  const local = requested ? refresh.data : data?.local_explanation;
  const valid = data && local && local.source_pack_run_id === data.forecast_id &&
    local.explanation_run_id === data.forecast_id && local.explainer_method.trim() &&
    Math.abs(local.probability_up - data.prediction.class_probabilities.up) <= 0.0001;
  const rows = valid ? [...local.top_contributions].sort((a,b) => Math.abs(b.shap_value) - Math.abs(a.shap_value)).slice(0,3) : [];
  return <section className="iv-card">
    <h2>What shaped this forecast?</h2>
    {rows.length ? <>
      <p>{local?.explainer_method} · Influence on the model’s estimate of a higher close, in percentage points.</p>
      {data?.selected_model.algorithm === "lstm" && <small>Values are from the latest session. Each contribution spans the full input window.</small>}
      <dl>{rows.map(item => <div key={item.rank}>
        <dt>{label(item.feature_name)}<small>Value · {featureValue(item.feature_name, item.feature_value)}</small></dt>
        <dd className={item.shap_value > 0 ? "gain" : item.shap_value < 0 ? "loss" : ""}>
          {item.shap_value > 0 ? "Raised" : item.shap_value < 0 ? "Lowered" : "No change"} {Math.abs(item.shap_value * 100).toLocaleString("en-US", {maximumSignificantDigits: 4})} pp
        </dd>
      </div>)}</dl>
      <p>These contributions explain the model’s output. They cannot establish what causes prices to move.</p>
    </> : <State name="Forecast explanation" resource={!data ? result : requested ? refresh :
      {status: "unavailable", data: null, retry: () => setRequested(true)}} />}
    <a href="/research#explanations">Explore historical explanations ↗</a>
  </section>;
}

function Reliability({ data }: { data: SelectedPredictionResponse }) {
  const history = data.evaluation.shared_holdout;
  const baselines = history.baselines;
  const majority = baselines["majority-class-baseline"]?.accuracy;
  const previous = baselines["previous-direction-baseline"]?.accuracy;
  const matched = [majority, previous].some(score =>
    score != null && history.accuracy !== null && score >= history.accuracy);
  return <section className="iv-card">
    <h2>Historical accuracy</h2>
    <p>Share of correct directions across {formatInteger(history.row_count)} evaluated sessions · {formatDate(history.target_start)} – {formatDate(history.target_end)}</p>
    <dl>
      <div><dt>Selected model</dt><dd>{formatPercent(history.accuracy)}</dd></div>
      <div><dt>Most common direction</dt><dd>{formatPercent(majority)}</dd></div>
      <div><dt>Repeat previous direction</dt><dd>{formatPercent(previous)}</dd></div>
    </dl>
    <p>{matched && "At least one simple rule matched or beat this model. "}This period alone cannot establish a dependable advantage.</p>
    <small>Comparison · {data.comparison_id}</small>
  </section>;
}

export function Prediction({ result, brief = false, client }: Props & { brief?: boolean; client: PaisaApiClient }) {
  const data = result.data;
  const up = data?.prediction.predicted_class === 1;
  const stale = data?.staleness?.is_data_stale;
  const lag = data?.staleness?.data_age_trading_days;
  const generated = Date.parse(data?.generated_at ?? "");
  return <>
    <section className="iv-card iv-prediction">
      <h2><svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="currentColor"><path d="M10 1Q11 10 20 11Q11 12 10 22Q9 12 0 11Q9 10 10 1M20 0Q20 4 24 5Q20 5 20 9Q19 5 15 5Q19 4 20 0"/></svg> Next-session forecast</h2>
      {data ? <>
        <p className="iv-kicker">{names[data.selected_model.variant_id as keyof typeof names]} · Selected on validation data</p>
        <h3>OGDC · {up ? "Higher close" : "Flat or lower close"}</h3>
        <p>{formatPercent(up ? data.prediction.class_probabilities.up : data.prediction.class_probabilities.down)} model probability · {formatDate(data.target_date)} (estimated)</p>
        <small>Data through {formatDate(data.feature_date)} · {data.staleness
          ? (stale ? "Out of date" : "Current at API check") : "Freshness unavailable"}</small>
        {stale && <p className="iv-warning">Stale forecast · {lag} trading {lag === 1 ? "day" : "days"} behind. Treat as historical only.</p>}
        {!brief && <>
          <p>The model {stale ? "predicted that OGDC would" : "predicts that OGDC will"} close {up ? "above" : "at or below"} its {formatDate(data.feature_date)} close in the next trading session.</p>
          <p>The model score may be uncalibrated. It does not measure historical accuracy, guarantee success or imply a return.</p>
          <small>Generated {Number.isFinite(generated) ? new Date(generated).toLocaleString("en-GB", {timeZone:"Asia/Karachi"}) + " PKT" : "time unavailable"} · {humanize(data.data_provider)}</small>
        </>}
      </> : <State resource={result} name="Next-session forecast" />}
      {brief && <a href="#predictions">View AI Predictions →</a>}
    </section>
    {!brief && <div className="iv-pair"><Explanation key={data?.forecast_id} client={client} result={result} />
      {data ? <Reliability data={data} /> : <section className="iv-card"><h2>Historical accuracy</h2>
        <p>Compare model accuracy and simple reference rules independently of forecast availability.</p><a href="#performance">View AI Performance →</a></section>}
    </div>}
  </>;
}
