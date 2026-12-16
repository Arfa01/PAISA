import { useCallback } from "react";
import type { PaisaApiClient } from "../api/client";
import type { SystemFreshness } from "../api/controlSchemas";
import { formatDate } from "../utils/format";
import { useResource } from "./useResource";

const JOB_LABELS: Record<string, string> = {
  refresh_prices_and_forecast: "Prices & forecast",
  refresh_news: "News refresh",
  rebuild_forecast: "Forecast rebuild",
  run_comparison_and_shap: "Model comparison",
  run_experiment_pack: "Experiment pack",
};

function formatPktTimestamp(iso: string | null | undefined): string | null {
  if (!iso) return null;
  const ms = Date.parse(iso);
  if (!Number.isFinite(ms)) return null;
  return (
    new Date(ms).toLocaleString("en-GB", {
      timeZone: "Asia/Karachi",
      day: "2-digit",
      month: "short",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
    }) + " PKT"
  );
}

function formatJobType(jobType: string): string {
  return JOB_LABELS[jobType] ?? jobType.replaceAll("_", " ");
}

export interface FreshnessStripProps {
  client: PaisaApiClient;
}

export function FreshnessStrip({ client }: FreshnessStripProps) {
  const hasFreshnessApi = typeof client.getSystemFreshness === "function";

  const resource = useResource<SystemFreshness | null>(
    useCallback(
      async (signal: AbortSignal) =>
        hasFreshnessApi ? client.getSystemFreshness(signal) : null,
      [client, hasFreshnessApi],
    ),
    hasFreshnessApi,
  );

  if (!hasFreshnessApi) {
    return null;
  }

  if (resource.status === "loading") {
    return (
      <section className="iv-freshness" aria-label="Data freshness">
        <div className="iv-freshness-head">
          <h2>Data freshness</h2>
          <span className="iv-freshness-status" role="status">
            Checking data freshness…
          </span>
        </div>
      </section>
    );
  }

  if (resource.status === "error" || resource.status === "unavailable" || !resource.data) {
    return (
      <section className="iv-freshness" aria-label="Data freshness">
        <div className="iv-freshness-head">
          <h2>Data freshness</h2>
          <div className="iv-freshness-error" role="status">
            <span>Data freshness unavailable.</span>
            <button type="button" onClick={resource.retry}>
              Retry
            </button>
          </div>
        </div>
      </section>
    );
  }

  const data = resource.data;
  const priceDisplay = data.last_price_date ? formatDate(data.last_price_date) : "Unavailable";
  const forecastDisplay = formatPktTimestamp(data.last_forecast_time) ?? "Unavailable";
  const newsDisplay = formatPktTimestamp(data.last_news_refresh) ?? "Unavailable";
  const lastJob = data.last_successful_job ?? null;
  const lastJobTime = formatPktTimestamp(lastJob?.finished_at_utc);
  const lastJobDisplay = lastJob
    ? `${formatJobType(lastJob.job_type)}${lastJobTime ? ` · ${lastJobTime}` : ""}`
    : "Unavailable";

  const scheduleLabel = data.schedule_enabled
    ? `Daily ${data.daily_time_pkt} PKT`
    : "Schedule paused";

  return (
    <section className="iv-freshness" aria-label="Data freshness">
      <div className="iv-freshness-head">
        <h2>Data freshness</h2>
        <span className="iv-chip">{scheduleLabel}</span>
      </div>
      <dl>
        <div>
          <dt>Last price date</dt>
          <dd>{priceDisplay}</dd>
        </div>
        <div>
          <dt>Last forecast time</dt>
          <dd>{forecastDisplay}</dd>
        </div>
        <div>
          <dt>Last news refresh</dt>
          <dd>{newsDisplay}</dd>
        </div>
        <div>
          <dt>Last successful job</dt>
          <dd>{lastJobDisplay}</dd>
        </div>
      </dl>
    </section>
  );
}
