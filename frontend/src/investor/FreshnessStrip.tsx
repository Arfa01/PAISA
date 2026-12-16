import { useCallback } from "react";
import type { PaisaApiClient } from "../api/client";
import type { AdminJob, SystemFreshness } from "../api/controlSchemas";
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
  return new Date(ms).toLocaleString("en-GB", {
    timeZone: "Asia/Karachi",
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }) + " PKT";
}

function formatJobType(jobType: string): string {
  return JOB_LABELS[jobType] ?? jobType.replaceAll("_", " ");
}

function snapshotDateFromJob(job: AdminJob | undefined): string | null {
  const snapshots = job?.summary?.snapshots;
  if (!Array.isArray(snapshots) || snapshots.length === 0) return null;
  const first = snapshots[0];
  if (first && typeof first === "object" && "latest_data_date" in first) {
    const val = (first as { latest_data_date?: unknown }).latest_data_date;
    if (typeof val === "string" && val.trim()) return val.trim();
  }
  return null;
}

export interface FreshnessStripProps {
  client: PaisaApiClient;
  lastPriceDate?: string | null;
  lastForecastTime?: string | null;
  lastNewsRefresh?: string | null;
}

interface FreshnessBundle {
  system: SystemFreshness | null;
  jobs: AdminJob[];
}

export function FreshnessStrip({
  client,
  lastPriceDate = null,
  lastForecastTime = null,
  lastNewsRefresh = null,
}: FreshnessStripProps) {
  const hasFreshnessApi = typeof client.getSystemFreshness === "function";
  const hasJobsApi = typeof client.listAdminJobs === "function";

  const resource = useResource<FreshnessBundle>(
    useCallback(
      async (signal: AbortSignal) => {
        const system = hasFreshnessApi ? await client.getSystemFreshness(signal) : null;
        let jobs: AdminJob[] = [];
        if (hasJobsApi) {
          try {
            const resp = await client.listAdminJobs(20, signal);
            jobs = resp.jobs;
          } catch {
            jobs = [];
          }
        }
        return { system, jobs };
      },
      [client, hasFreshnessApi, hasJobsApi],
    ),
    hasFreshnessApi || hasJobsApi,
  );

  if (!hasFreshnessApi && !hasJobsApi) {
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

  if (resource.status === "error" || resource.status === "unavailable") {
    return (
      <section className="iv-freshness" aria-label="Data freshness">
        <div className="iv-freshness-head">
          <h2>Data freshness</h2>
          <div className="iv-freshness-error" role="status">
            <span>Data freshness status could not be loaded.</span>
            <button type="button" onClick={resource.retry}>
              Retry
            </button>
          </div>
        </div>
      </section>
    );
  }

  const system = resource.data?.system ?? null;
  const jobs = resource.data?.jobs ?? [];
  const succeededJobs = jobs.filter((job) => job.status === "succeeded");
  const lastSucceededJob = succeededJobs[0];
  const lastPriceJob = succeededJobs.find(
    (job) => job.job_type === "refresh_prices_and_forecast",
  );
  const lastForecastJob = succeededJobs.find(
    (job) =>
      job.job_type === "refresh_prices_and_forecast" ||
      job.job_type === "rebuild_forecast",
  );
  const lastNewsJob = succeededJobs.find((job) => job.job_type === "refresh_news");

  const resolvedPriceDate = lastPriceDate ?? snapshotDateFromJob(lastPriceJob);
  const priceDisplay = resolvedPriceDate ? formatDate(resolvedPriceDate) : "Not recorded";

  const forecastDisplay =
    formatPktTimestamp(lastForecastTime) ??
    formatPktTimestamp(lastForecastJob?.finished_at_utc) ??
    system?.latest_forecast_pack_id ??
    "Not recorded";

  const newsDisplay =
    formatPktTimestamp(lastNewsJob?.finished_at_utc) ??
    formatPktTimestamp(lastNewsRefresh) ??
    "Not recorded";

  const lastJobTime = formatPktTimestamp(
    lastSucceededJob?.finished_at_utc ?? lastSucceededJob?.created_at_utc,
  );
  const lastJobDisplay = lastSucceededJob
    ? `${formatJobType(lastSucceededJob.job_type)}${lastJobTime ? ` · ${lastJobTime}` : ""}`
    : "Not recorded";

  const scheduleLabel = system
    ? system.schedule_enabled
      ? `Daily ${system.daily_time_pkt} PKT`
      : "Schedule paused"
    : null;

  return (
    <section className="iv-freshness" aria-label="Data freshness">
      <div className="iv-freshness-head">
        <h2>Data freshness</h2>
        {scheduleLabel && <span className="iv-chip">{scheduleLabel}</span>}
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
