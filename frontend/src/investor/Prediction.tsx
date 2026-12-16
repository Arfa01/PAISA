import { useCallback, useState } from "react";
import type { PaisaApiClient } from "../api/client";
import type { SelectedPredictionResponse } from "../api/types";
import { formatDate, formatInteger, formatPercent, humanize } from "../utils/format";
import { useForecastStatus } from "../utils/forecastTime";
import { forecast, names } from "./data";
import { PredictionHistory } from "./PredictionHistory";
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

function Gauge({ up, down }: { up: number; down: number }) {
  // Each point on the upper semicircle represents the probability of class 1.
  const point = (p: number, radius: number) => [
    140 - radius * Math.cos(Math.PI * p), 124 - radius * Math.sin(Math.PI * p),
  ];
  return <div className="iv-gauge">
    <svg viewBox="0 0 280 152" role="meter" aria-label="Higher-close probability"
      aria-valuemin={0} aria-valuemax={100} aria-valuenow={Number((up * 100).toFixed(4))}>
      {["#c9475a", "#e77976", "#eca78a", "#d6c292", "#c3ced0",
        "#c3ced0", "#93c6ac", "#58b79b", "#21977a", "#007359"].map((color, i) =>
        <path key={i} d={"M" + point(i / 10 + 0.004, 103) + " A103 103 0 0 1 " + point((i + 1) / 10 - 0.004, 103)}
          fill="none" stroke={color} strokeWidth="15" />)}
      <g transform={`rotate(${up * 180} 140 124)`}>
        <rect x="22" y="120" width="31" height="8" rx="4" fill="#112e38" stroke="white" strokeWidth="2"/>
      </g>
      <g textAnchor="middle" fill="#526570" fontSize="11">
        <text x="37" y="143">0%</text><text x="140" y="46">50%</text><text x="243" y="143">100%</text>
        <text x="140" y="95" fontSize="34" fontWeight="700" letterSpacing="-1.6" fill="#102e35">{formatPercent(up)}</text>
        <text x="140" y="116" fontSize="12">Higher close</text>
      </g>
    </svg>
    <div className="iv-odds"><span>Higher <b>{formatPercent(up)}</b></span>
      <span>Flat or lower <b>{formatPercent(down)}</b></span></div>
  </div>;
}

function Explanation({ result, client }: Props & { client: PaisaApiClient }) {
  const data = result.data;
  const [requested, setRequested] = useState(false);
  // A retry shares the API endpoint but must never replace the displayed prediction.
  const refresh = useResource(useCallback(async (signal: AbortSignal) => {
    if (!data) return null;
    const next = await forecast(client, signal, data.ticker);
    return next.forecast_id === data.forecast_id && next.comparison_id === data.comparison_id &&
      next.selected_model.registered_model_id === data.selected_model.registered_model_id &&
      next.prediction.class_probabilities.up === data.prediction.class_probabilities.up &&
      next.feature_date === data.feature_date && next.target_date === data.target_date &&
      next.selected_model.variant_id === data.selected_model.variant_id ? next.local_explanation : null;
  }, [client, data]), requested && !!data);
  const local = requested ? refresh.data : data?.local_explanation;
  const rows = local?.top_contributions.slice(0, 3) ?? [];
  return <section className="iv-card iv-factors">
    <h2>Standout factors</h2>
    {rows.length ? <>
      <p>Largest effects on the higher-close probability, in percentage points (pp). Values as of {formatDate(data?.feature_date)}.</p>
      <dl>{rows.map(item => <div key={item.rank}>
        <dt>{label(item.feature_name)}<small>{featureValue(item.feature_name, item.feature_value)} · {item.feature_name.startsWith("ma_")
          ? "Average closing price" : item.feature_name.startsWith("close_lag_") ? "Earlier session close" : "Model input"}</small></dt>
        <dd className={item.shap_value > 0 ? "gain" : item.shap_value < 0 ? "loss" : ""}>
          {item.shap_value > 0 ? "Raised +" : item.shap_value < 0 ? "Lowered −" : "No change "}{Math.abs(item.shap_value * 100).toLocaleString("en-US", {maximumSignificantDigits: 4})} pp
        </dd>
      </div>)}</dl>
      <small>{local?.explainer_method} · {data?.selected_model.algorithm === "lstm" && "Each effect spans the full input window. "}These effects describe the model. They cannot establish why prices moved.</small>
    </> : <State name="Forecast explanation" resource={!data ? result : requested ? refresh :
      {status: "unavailable", data: null, retry: () => setRequested(true)}} />}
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
    <p className="iv-reliability">{matched && "At least one simple rule matched or beat this model. "}This period alone cannot establish a dependable advantage.</p>
    <details><summary>Evaluation source</summary><small>{data.comparison_id}</small></details>
  </section>;
}

export function Prediction({ result, brief = false, client, symbol }: Props & { brief?: boolean; client: PaisaApiClient; symbol?: string }) {
  const data = result.data;
  const up = data?.prediction.predicted_class === 1;
  const stale = data?.staleness?.is_data_stale;
  const lag = data?.staleness?.data_age_trading_days;
  const timing = useForecastStatus(data);
  const generated = Date.parse(data?.generated_at ?? "");
  const scores = data?.prediction.class_probabilities;
  const provider = data?.data_provider === "pypsx_api" ? "pypsx API" : humanize(data?.data_provider);
  const summary = <section className="iv-card iv-prediction">
      <div className="iv-row">
        <h2>{data ? "AI Outlook" : "Next-session forecast"}</h2>
        {data && <span className="iv-chip">{data.selected_model.variant_id} · {names[data.selected_model.variant_id as keyof typeof names]}</span>}
      </div>
      {data && scores ? <>
        <small>{timing}</small>
        <div className="iv-signal">
          <Gauge up={scores.up} down={scores.down} />
          <div className="iv-estimate">
            <small>Estimated session · {formatDate(data.target_date)}</small>
            <h3>{up ? "Higher close" : "Flat or lower close"}</h3>
            <p>{formatPercent(data.prediction.confidence)} model probability{Math.abs(scores.up - 0.5) <= 0.05 && " · Near 50%"}</p>
            <small>Data through {formatDate(data.feature_date)} · {data.staleness
              ? (stale ? "Out of date" : "No weekday lag") : "Freshness unavailable"}</small>
            {!brief && <small>Generated {Number.isFinite(generated) ? new Date(generated).toLocaleString("en-GB", {timeZone:"Asia/Karachi"}) + " PKT" : "time unavailable"} · {provider}</small>}
          </div>
        </div>
        {stale && <p className="iv-warning">Stale forecast · {lag} trading {lag === 1 ? "day" : "days"} behind. Treat as historical only.</p>}
        {brief ? <p className="iv-reliability">Historical accuracy <strong>{formatPercent(data.evaluation.shared_holdout.accuracy)}</strong> · No dependable advantage established.</p> :
          <p>The validation-selected model predicted that {data.ticker} would close {up ? "above" : "at or below"} its {formatDate(data.feature_date)} close the following session. Weekday estimates may miss exchange holidays. Model probabilities may be uncalibrated and do not predict returns.</p>}
      </> : <State resource={result} name="Next-session forecast" />}
      {brief && <a href="#predictions">Explore AI Outlook →</a>}
    </section>;
  if (brief) return summary;
  return <>
    <div className="iv-grid iv-outlook">{summary}
      {data ? <Reliability data={data} /> : <section className="iv-card"><h2>Historical accuracy</h2>
        <p>Explore historical results even when a forecast is unavailable.</p><a href="#performance">View performance →</a></section>}
    </div>
    <Explanation key={data?.forecast_id} client={client} result={result} />
    <PredictionHistory client={client} symbol={symbol ?? data?.ticker ?? "OGDC"} />
  </>;
}
