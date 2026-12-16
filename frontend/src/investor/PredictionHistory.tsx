import { useCallback } from "react";
import type { PaisaApiClient } from "../api/client";
import type { PredictionHistory as PredictionHistoryData } from "../api/controlSchemas";
import { formatDate, formatInteger, formatPercent } from "../utils/format";
import { State } from "./resource";
import { useResource } from "./useResource";

interface PredictionHistoryProps {
  client: PaisaApiClient;
  symbol: string;
}

function directionLabel(direction: "up" | "down"): string {
  return direction === "up" ? "Higher close" : "Flat or lower";
}

function HistoryTable({ data }: { data: PredictionHistoryData }) {
  if (!data.rows.length) {
    return <p>No live forecasts have been recorded yet for {data.ticker}.</p>;
  }
  return (
    <div className="iv-history-table-wrap">
      <table aria-label={`Live prediction history for ${data.ticker}`}>
        <thead>
          <tr>
            <th scope="col">Session</th>
            <th scope="col">Model</th>
            <th scope="col">Predicted</th>
            <th scope="col">Up probability</th>
            <th scope="col">Actual</th>
            <th scope="col">Result</th>
          </tr>
        </thead>
        <tbody>
          {data.rows.map((row) => {
            const known = row.actual_direction !== null;
            const correct = known && row.actual_direction === row.predicted_direction;
            return (
              <tr key={row.forecast_id} data-testid="live-history-row">
                <th scope="row" data-label="Session">
                  {formatDate(row.target_session_date)}
                </th>
                <td data-label="Model">{row.model_variant_id}</td>
                <td data-label="Predicted">{directionLabel(row.predicted_direction)}</td>
                <td data-label="Up probability">{formatPercent(row.probability_up)}</td>
                <td data-label="Actual">
                  {row.actual_direction ? directionLabel(row.actual_direction) : "Pending"}
                </td>
                <td
                  data-label="Result"
                  className={known ? (correct ? "gain" : "loss") : undefined}
                >
                  {known ? (correct ? "Correct" : "Incorrect") : "Pending"}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function PredictionHistory({ client, symbol }: PredictionHistoryProps) {
  const history = useResource(
    useCallback(
      async (signal: AbortSignal) => {
        if (typeof client.getPredictionHistory !== "function") return null;
        return client.getPredictionHistory(symbol, signal);
      },
      [client, symbol],
    ),
  );

  const data = history.data;
  const scored = data?.scored_sessions ?? 0;

  return (
    <section className="iv-card iv-live-history" aria-labelledby="iv-live-history-title">
      <h2 id="iv-live-history-title">Live prediction history</h2>
      {data ? (
        <>
          <p data-testid="live-history-summary">
            {scored > 0 ? (
              <>
                {formatInteger(scored)} scored live {scored === 1 ? "session" : "sessions"}
                {" · "}Model hit rate <strong>{formatPercent(data.hit_rate)}</strong>
                {data.previous_day_hit_rate !== null && (
                  <>
                    {" · "}Repeat previous direction{" "}
                    <strong>{formatPercent(data.previous_day_hit_rate)}</strong>
                  </>
                )}
              </>
            ) : (
              "Live forecasts recorded before each session appear here with their outcome once closing prices arrive."
            )}
          </p>
          <HistoryTable data={data} />
          <small>
            Records the first verified forecast per session made before market open.
            Unscored sessions remain pending until verified closing prices arrive.
            Academic simulation; not financial advice.
          </small>
        </>
      ) : history.status === "error" ? (
        <State name="Live prediction history" resource={history} />
      ) : history.status === "loading" ? (
        <p role="status">Loading live prediction history…</p>
      ) : (
        <p>Live prediction history is not yet available for {symbol}.</p>
      )}
    </section>
  );
}
