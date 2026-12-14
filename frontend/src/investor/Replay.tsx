import { useCallback, useState } from "react";
import { ApiError, type PaisaApiClient } from "../api/client";
import { formatDate, formatPercent } from "../utils/format";
import { names, validateDirection, type Comparison } from "./data";
import { State } from "./resource";
import { useResource, type Resource } from "./useResource";

function SessionResult({ client, pack, date }: { client: PaisaApiClient; pack: Comparison; date: string }) {
  const replay = useResource(useCallback(async (signal: AbortSignal) => {
    const row = await client.getSelectedPrediction(pack.detail.symbol, date, signal);
    const selected = pack.summary.reported_outcomes.validation_selected_model;
    const key = pack.commonDateContract.shared_project_holdout.common_keys.find(k => k.target_date === date);
    validateDirection(row, pack.detail.symbol);
    const outcome = row.actual_outcome;
    if (!key || row.mode !== "evaluated_past_session" || row.target_date !== date ||
      row.feature_date !== key.feature_date || row.comparison_id !== pack.detail.comparison_id ||
      row.selected_model.variant_id !== selected.variant_id ||
      row.selected_model.registered_model_id !== selected.registered_model_id ||
      !outcome || outcome.actual_class !== key.actual_class ||
      outcome.actual_direction !== (key.actual_class ? "up" : "down") ||
      outcome.prediction_correct !== (outcome.actual_class === row.prediction.predicted_class)) {
      throw new ApiError("Incompatible replay", "malformed");
    }
    return row;
  }, [client, pack, date]));
  const row = replay.data;
  if (!row) return <State name="Historical prediction" resource={replay} />;
  const p = row.prediction;
  return <dl>
    <div><dt>Predicted close</dt><dd>{p.predicted_class ? "Higher" : "Flat or lower"}</dd></div>
    <div><dt>Model probability</dt><dd>{formatPercent(p.class_probabilities[p.predicted_direction])}</dd></div>
    <div><dt>Actual close vs {formatDate(row.feature_date)}</dt><dd>{row.actual_outcome?.actual_class ? "Higher" : "Flat or lower"}</dd></div>
    <div><dt>Result</dt><dd>{row.actual_outcome?.prediction_correct ? "Correct" : "Incorrect"}</dd></div>
  </dl>;
}

export function Replay({ client, comparison, onRequest }: {
  client: PaisaApiClient; comparison: Resource<Comparison>; onRequest: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [date, setDate] = useState("");
  const pack = comparison.data;
  const dates = pack?.commonDateContract.shared_project_holdout.common_keys.map(k => k.target_date).reverse() ?? [];
  const selected = dates.includes(date) ? date : dates[0];
  return <section className="iv-card">
    <button aria-expanded={open} onClick={() => { if (!open) onRequest(); setOpen(!open); }}>{open ? "Hide" : "Replay"} a historical prediction {open ? "−" : "+"}</button>
    {open && (pack && selected ? <>
      <p>Evaluated sessions · {names[pack.summary.reported_outcomes.validation_selected_model.variant_id]} · Outcomes already known</p>
      <label>Evaluated date <select value={selected} onChange={e => setDate(e.target.value)}>
        {dates.map(day => <option value={day} key={day}>{formatDate(day)}</option>)}
      </select></label>
      <SessionResult client={client} pack={pack} date={selected} />
      <small>Historical comparison · {pack.detail.comparison_id}</small>
    </> : <State resource={comparison} name="Historical predictions" />)}
  </section>;
}
