import { useCallback, useEffect, useState, type FormEvent } from "react";

import { apiErrorMessage, type PaisaApiClient } from "../api/client";
import type {
  AdminJob,
  AdminJobLogs,
  AdminRunsList,
  AdminSchedule,
  AdminSecretsStatus,
  AdminSettings,
  AuthSession,
  SystemFreshness,
} from "../api/controlSchemas";
import { LoginView } from "./LoginView";

interface OperationsViewProps {
  client: PaisaApiClient;
  authSession: AuthSession | null;
  onSessionChange: (next: AuthSession | null) => void;
}

const JOB_BUTTONS: ReadonlyArray<{
  jobType: string;
  label: string;
  description: string;
}> = [
  {
    jobType: "refresh_prices_and_forecast",
    label: "Refresh Prices & Forecast",
    description: "Fetch dated PSX snapshot & rebuild verified FCT-* forecast pack.",
  },
  {
    jobType: "refresh_news",
    label: "Refresh News",
    description: "Fetch allowed news sources & atomically update news SQLite DB.",
  },
  {
    jobType: "rebuild_forecast_only",
    label: "Rebuild Forecast Only",
    description: "Rebuild FCT-* forecast from latest verified snapshot & active model.",
  },
  {
    jobType: "run_comparison_and_shap",
    label: "Run Candidate Retrain & SHAP",
    description: "Creates unpromoted candidate CMP-* (never auto-swaps active model).",
  },
  {
    jobType: "rebuild_experiment_pack",
    label: "Rebuild Experiment Pack",
    description: "Offline rebuild & SHA-256 verification of EXP-* pack.",
  },
];

function OperationsAccess({ client, authSession, onSessionChange }: OperationsViewProps) {
  const [checking, setChecking] = useState(true);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    async function recover() {
      try {
        const session = await client.getAuthSession(signal);
        if (!signal.aborted) onSessionChange(session);
      } catch {
        // A missing session must still allow an administrator to sign in here.
      } finally {
        if (!signal.aborted) setChecking(false);
      }
    }
    void recover();
    return () => controller.abort();
  }, [client, onSessionChange]);

  if (checking) return <p role="status">Checking your session…</p>;
  if (authSession?.auth_configured === false) {
    return <p role="alert">Set up the administrator account on the PAISA server to use Operations.</p>;
  }
  return (
    <LoginView
      client={client}
      onAuthenticated={session => onSessionChange({
        ...session,
        auth_enabled: authSession?.auth_enabled ?? true,
        auth_configured: true,
      })}
    />
  );
}

export function OperationsView({
  client,
  authSession,
  onSessionChange,
}: OperationsViewProps) {
  const [freshness, setFreshness] = useState<SystemFreshness | null>(null);
  const [jobs, setJobs] = useState<AdminJob[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string>("");
  const [jobLogs, setJobLogs] = useState<AdminJobLogs | null>(null);
  const [runsList, setRunsList] = useState<AdminRunsList | null>(null);
  const [settings, setSettings] = useState<AdminSettings | null>(null);
  const [schedule, setSchedule] = useState<AdminSchedule | null>(null);
  const [secretsStatus, setSecretsStatus] = useState<AdminSecretsStatus | null>(null);

  const [stocksInput, setStocksInput] = useState("");
  const [gdeltEnabled, setGdeltEnabled] = useState(true);
  const [dawnEnabled, setDawnEnabled] = useState(false);
  const [staleDays, setStaleDays] = useState(2);

  const [schedEnabled, setSchedEnabled] = useState(true);
  const [dailyTime, setDailyTime] = useState("16:30");
  const [retryTime, setRetryTime] = useState("08:00");
  const [runPrices, setRunPrices] = useState(true);
  const [runNews, setRunNews] = useState(true);
  const [quarterlyRetrain, setQuarterlyRetrain] = useState(false);

  const [secretDrafts, setSecretDrafts] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [banner, setBanner] = useState<{ kind: "ok" | "error"; text: string } | null>(null);

  const csrfToken = authSession?.csrf_token ?? "";
  const isAuthed = Boolean(authSession?.authenticated && csrfToken);

  const loadAll = useCallback(
    async (signal?: AbortSignal) => {
      try {
        const fresh = await client.getSystemFreshness(signal);
        if (!signal?.aborted) setFreshness(fresh);
      } catch {
        // Freshness is optional if control router is not configured
      }
      if (!isAuthed) return;
      try {
        const [jobsResp, runsResp, setResp, schedResp, secResp] = await Promise.all([
          client.listAdminJobs(20, signal),
          client.listAdminRuns(signal),
          client.getAdminSettings(signal),
          client.getAdminSchedule(signal),
          client.getAdminSecretsStatus(signal),
        ]);
        if (signal?.aborted) return;
        setJobs(jobsResp.jobs);
        setSelectedJobId((cur) => cur || jobsResp.jobs[0]?.job_id || "");
        setRunsList(runsResp);
        setSettings(setResp);
        setStocksInput(setResp.stocks.join(", "));
        setGdeltEnabled(Boolean(setResp.news_sources.gdelt ?? true));
        setDawnEnabled(Boolean(setResp.news_sources.dawn_rss ?? false));
        setStaleDays(setResp.stale_threshold_trading_days);
        setSchedule(schedResp);
        setSchedEnabled(schedResp.enabled);
        setDailyTime(schedResp.daily_time_pkt);
        setRetryTime(schedResp.retry_time_pkt);
        setRunPrices(schedResp.run_prices_and_forecast);
        setRunNews(schedResp.run_news);
        setQuarterlyRetrain(schedResp.quarterly_retrain_enabled);
        setSecretsStatus(secResp);
      } catch (err) {
        if (!signal?.aborted) {
          setBanner({ kind: "error", text: apiErrorMessage(err) });
        }
      }
    },
    [client, isAuthed],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadAll(controller.signal);
    return () => controller.abort();
  }, [loadAll]);

  // Poll active job logs every 2s
  const activeJob = jobs.find((j) => j.status === "queued" || j.status === "running") ?? null;

  useEffect(() => {
    if (!isAuthed || !selectedJobId) return;
    const controller = new AbortController();
    const fetchLogs = () => {
      client
        .getAdminJobLogs(selectedJobId, 0, controller.signal)
        .then((res) => {
          if (!controller.signal.aborted) setJobLogs(res);
        })
        .catch(() => {});
    };
    fetchLogs();
    if (!activeJob) return () => controller.abort();
    const interval = window.setInterval(() => {
      fetchLogs();
      void loadAll(controller.signal);
    }, 2000);
    return () => {
      window.clearInterval(interval);
      controller.abort();
    };
  }, [client, isAuthed, selectedJobId, activeJob, loadAll]);

  async function handleTriggerJob(jobType: string) {
    if (!csrfToken) return;
    setBusy(true);
    setBanner(null);
    try {
      const created = await client.createAdminJob(jobType, null, csrfToken);
      setSelectedJobId(created.job_id);
      setBanner({ kind: "ok", text: `Queued ${created.job_type} (${created.job_id}).` });
      await loadAll();
    } catch (err) {
      setBanner({ kind: "error", text: apiErrorMessage(err) });
    } finally {
      setBusy(false);
    }
  }

  async function handleCancelJob(jobId: string) {
    if (!csrfToken) return;
    setBusy(true);
    setBanner(null);
    try {
      await client.cancelAdminJob(jobId, csrfToken);
      setBanner({ kind: "ok", text: `Cancellation requested for ${jobId}.` });
      await loadAll();
    } catch (err) {
      setBanner({ kind: "error", text: apiErrorMessage(err) });
    } finally {
      setBusy(false);
    }
  }

  async function handlePromoteRun(runId: string) {
    if (!csrfToken) return;
    setBusy(true);
    setBanner(null);
    try {
      const res = await client.promoteActiveRun(runId, csrfToken);
      const msg = res.forecast_rebuild_job
        ? `Promoted ${runId} and queued forecast rebuild (${res.forecast_rebuild_job.job_id}).`
        : `Promoted ${runId} as active comparison run.`;
      setBanner({ kind: "ok", text: msg });
      await loadAll();
    } catch (err) {
      setBanner({ kind: "error", text: apiErrorMessage(err) });
    } finally {
      setBusy(false);
    }
  }

  async function handleSaveSchedule(event: FormEvent) {
    event.preventDefault();
    if (!csrfToken) return;
    setBusy(true);
    setBanner(null);
    try {
      const updated = await client.updateAdminSchedule(
        {
          enabled: schedEnabled,
          daily_time_pkt: dailyTime,
          retry_time_pkt: retryTime,
          run_prices_and_forecast: runPrices,
          run_news: runNews,
          quarterly_retrain_enabled: quarterlyRetrain,
        },
        csrfToken,
      );
      setSchedule(updated);
      setBanner({ kind: "ok", text: "PKT schedule saved." });
    } catch (err) {
      setBanner({ kind: "error", text: apiErrorMessage(err) });
    } finally {
      setBusy(false);
    }
  }

  async function handleSaveSettings(event: FormEvent) {
    event.preventDefault();
    if (!csrfToken) return;
    setBusy(true);
    setBanner(null);
    try {
      const stocks = stocksInput
        .split(",")
        .map((s) => s.trim().toUpperCase())
        .filter(Boolean);
      const updated = await client.updateAdminSettings(
        {
          stocks,
          news_sources: { gdelt: gdeltEnabled, dawn_rss: dawnEnabled },
          stale_threshold_trading_days: staleDays,
        },
        csrfToken,
      );
      setSettings(updated);
      setStocksInput(updated.stocks.join(", "));
      setBanner({ kind: "ok", text: "Settings saved." });
    } catch (err) {
      setBanner({ kind: "error", text: apiErrorMessage(err) });
    } finally {
      setBusy(false);
    }
  }

  async function handleSaveSecrets(event: FormEvent) {
    event.preventDefault();
    if (!csrfToken) return;
    const nonEmpty: Record<string, string> = {};
    for (const [k, v] of Object.entries(secretDrafts)) {
      if (v.trim()) nonEmpty[k] = v.trim();
    }
    if (Object.keys(nonEmpty).length === 0) {
      setBanner({ kind: "error", text: "Enter at least one API key before saving." });
      return;
    }
    setBusy(true);
    setBanner(null);
    try {
      const updated = await client.updateAdminSecrets(nonEmpty, csrfToken);
      setSecretsStatus(updated);
      setSecretDrafts({});
      setBanner({
        kind: "ok",
        text: `Encrypted and saved ${Object.keys(nonEmpty).join(", ")} (write-only).`,
      });
    } catch (err) {
      setBanner({ kind: "error", text: apiErrorMessage(err) });
    } finally {
      setBusy(false);
    }
  }

  async function handleLogout() {
    try {
      await client.logout();
    } finally {
      onSessionChange(
        authSession
          ? { ...authSession, authenticated: false, username: null, csrf_token: null }
          : null,
      );
    }
  }

  return (
    <div className="view-stack">
      <header className="view-header">
        <div>
          <p className="eyebrow">Control plane · Single-job queue & PKT scheduler</p>
          <h1>Operations & Settings</h1>
          <p className="view-lead">
            Trigger fixed, verified pipelines, review candidate models before
            promoting, configure PKT schedules, and rotate write-only API keys.
          </p>
        </div>
        {isAuthed ? (
          <button
            className="button"
            type="button"
            onClick={() => void handleLogout()}
          >
            Sign out ({authSession?.username})
          </button>
        ) : null}
      </header>

      <div className="disclaimer-inline" role="note">
        <strong>Academic simulation; not financial advice.</strong> Daily jobs
        write dated snapshots and rebuild forecast packs only; frozen evaluation
        runs are never overwritten.
      </div>

      {banner ? (
        <section
          className="panel"
          role="alert"
          style={{
            borderLeft: `4px solid ${banner.kind === "ok" ? "#1e4d3b" : "#c03e4b"}`,
            background: banner.kind === "ok" ? "#f2f8f4" : "#fff5f5",
          }}
        >
          <p style={{ margin: 0 }}>{banner.text}</p>
        </section>
      ) : null}

      {freshness ? (
        <section
          aria-label="System freshness"
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))",
            gap: "0.85rem",
          }}
        >
          <article className="panel" style={{ margin: 0, padding: "0.9rem 1rem" }}>
            <p className="eyebrow" style={{ margin: 0 }}>Active comparison</p>
            <strong style={{ wordBreak: "break-all" }}>
              {freshness.active_comparison_run_id ?? "None"}
            </strong>
          </article>
          <article className="panel" style={{ margin: 0, padding: "0.9rem 1rem" }}>
            <p className="eyebrow" style={{ margin: 0 }}>Latest forecast pack</p>
            <strong style={{ wordBreak: "break-all" }}>
              {freshness.latest_forecast_pack_id ?? "None"}
            </strong>
          </article>
          <article className="panel" style={{ margin: 0, padding: "0.9rem 1rem" }}>
            <p className="eyebrow" style={{ margin: 0 }}>PKT Schedule</p>
            <strong>
              {freshness.schedule_enabled
                ? `Enabled · ${freshness.daily_time_pkt} PKT`
                : "Paused"}
            </strong>
          </article>
        </section>
      ) : null}

      {!isAuthed ? (
        <OperationsAccess client={client} authSession={authSession} onSessionChange={onSessionChange} />
      ) : (
        <>
          {/* 1. Fixed Job Buttons + Live Logs */}
          <section className="panel" aria-label="Run fixed jobs">
            <div className="panel-header">
              <div>
                <p className="eyebrow">Fixed allowlist · One job at a time</p>
                <h2>Run Jobs</h2>
              </div>
              {activeJob ? (
                <button
                  className="button"
                  type="button"
                  disabled={busy}
                  onClick={() => void handleCancelJob(activeJob.job_id)}
                >
                  Cancel {activeJob.job_id}
                </button>
              ) : null}
            </div>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
                gap: "0.75rem",
                marginBottom: "1rem",
              }}
            >
              {JOB_BUTTONS.map((btn) => (
                <button
                  key={btn.jobType}
                  type="button"
                  className="button button-primary"
                  disabled={busy || activeJob !== null}
                  onClick={() => void handleTriggerJob(btn.jobType)}
                  title={btn.description}
                  style={{ textAlign: "left", padding: "0.75rem 1rem" }}
                >
                  <div style={{ fontWeight: 600 }}>{btn.label}</div>
                  <div style={{ fontSize: "0.76rem", opacity: 0.9, marginTop: "0.2rem" }}>
                    {btn.description}
                  </div>
                </button>
              ))}
            </div>

            {jobs.length > 0 ? (
              <div className="table-wrap" style={{ marginBottom: "1rem" }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Job ID</th>
                      <th>Type</th>
                      <th>Status</th>
                      <th>Trigger</th>
                      <th>Created (UTC)</th>
                      <th>Error / Summary</th>
                    </tr>
                  </thead>
                  <tbody>
                    {jobs.slice(0, 8).map((job) => (
                      <tr
                        key={job.job_id}
                        onClick={() => setSelectedJobId(job.job_id)}
                        style={{
                          cursor: "pointer",
                          background: job.job_id === selectedJobId ? "#f2f8f4" : undefined,
                        }}
                      >
                        <td><code>{job.job_id}</code></td>
                        <td>{job.job_type}</td>
                        <td><strong>{job.status}</strong></td>
                        <td>{job.trigger_source}</td>
                        <td>{job.created_at_utc.slice(0, 19).replace("T", " ")}</td>
                        <td>{job.error_message ?? (job.summary ? JSON.stringify(job.summary) : "—")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="empty-note">No jobs have been run yet.</p>
            )}

            {jobLogs ? (
              <div>
                <p className="eyebrow">Sanitized job log ({jobLogs.job_id})</p>
                <pre
                  style={{
                    background: "#16211c",
                    color: "#e6efe9",
                    padding: "0.85rem",
                    borderRadius: 6,
                    fontSize: "0.78rem",
                    maxHeight: 220,
                    overflow: "auto",
                    margin: 0,
                  }}
                >
                  {jobLogs.entries.length === 0
                    ? "No log lines recorded yet."
                    : jobLogs.entries
                        .map((e) => `[${e.timestamp_utc.slice(11, 19)}] ${e.level}: ${e.message}`)
                        .join("\n")}
                </pre>
              </div>
            ) : null}
          </section>

          {/* 2. Manual Candidate Model Promotion */}
          <section className="panel" aria-label="Promote candidate model">
            <p className="eyebrow">Explicit manual promotion</p>
            <h2>Candidate Comparison Runs</h2>
            <p style={{ fontSize: "0.88rem", color: "#5b635e", marginTop: 0 }}>
              Retrains never silently change the active model. Compare the active
              run and any verified candidate side-by-side on the same recent
              holdout window against the previous-day direction baseline before
              clicking <strong>Promote to Active</strong>.
            </p>
            {runsList && runsList.runs.length > 0 ? (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Comparison Run ID</th>
                      <th>Selected Model</th>
                      <th>Holdout Window</th>
                      <th className="num">Val Bal Acc</th>
                      <th className="num">Holdout Bal Acc</th>
                      <th className="num">Prev-Day Baseline</th>
                      <th>Integrity</th>
                      <th>State</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {runsList.runs.map((run) => {
                      const selModel =
                        run.selected_model && typeof run.selected_model.variant_id === "string"
                          ? run.selected_model.variant_id
                          : "—";
                      const fmtPct = (v: number | null | undefined) =>
                        typeof v === "number" ? `${(v * 100).toFixed(2)}%` : "—";
                      return (
                        <tr key={run.run_id}>
                          <td><code>{run.run_id}</code></td>
                          <td>{selModel}</td>
                          <td>{run.holdout_window ?? "—"}</td>
                          <td className="num">{fmtPct(run.val_balanced_accuracy)}</td>
                          <td className="num">{fmtPct(run.holdout_balanced_accuracy)}</td>
                          <td className="num">{fmtPct(run.prev_day_baseline_bal_acc)}</td>
                          <td>{run.verified ? "PASS (SHA-256)" : `FAILED: ${run.error ?? "error"}`}</td>
                          <td><strong>{run.is_active ? "Active" : "Candidate"}</strong></td>
                          <td>
                            {run.is_active ? (
                              "Currently active"
                            ) : (
                              <button
                                type="button"
                                className="button button-primary"
                                disabled={busy || !run.verified}
                                onClick={() => void handlePromoteRun(run.run_id)}
                              >
                                Promote to Active
                              </button>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="empty-note">No unified comparison runs discovered.</p>
            )}
          </section>

          {/* 3. PKT Schedule */}
          <section className="panel" aria-label="PKT schedule settings">
            <p className="eyebrow">Asia/Karachi (PKT) · Mon–Fri</p>
            <h2>Daily & Quarterly Schedule</h2>
            <form
              onSubmit={handleSaveSchedule}
              style={{ display: "grid", gap: "0.85rem", maxWidth: 560 }}
            >
              <label style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
                <input
                  type="checkbox"
                  checked={schedEnabled}
                  onChange={(e) => setSchedEnabled(e.target.checked)}
                />
                Enable automatic PKT schedule
              </label>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.75rem" }}>
                <div className="control-group">
                  <label htmlFor="sched-daily-time">Daily time (PKT, HH:MM)</label>
                  <input
                    id="sched-daily-time"
                    type="text"
                    value={dailyTime}
                    onChange={(e) => setDailyTime(e.target.value)}
                  />
                </div>
                <div className="control-group">
                  <label htmlFor="sched-retry-time">Morning retry (PKT, HH:MM)</label>
                  <input
                    id="sched-retry-time"
                    type="text"
                    value={retryTime}
                    onChange={(e) => setRetryTime(e.target.value)}
                  />
                </div>
              </div>
              <label style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
                <input
                  type="checkbox"
                  checked={runPrices}
                  onChange={(e) => setRunPrices(e.target.checked)}
                />
                Daily: Refresh dated PSX prices &amp; rebuild verified forecast pack
              </label>
              <label style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
                <input
                  type="checkbox"
                  checked={runNews}
                  onChange={(e) => setRunNews(e.target.checked)}
                />
                Daily: Refresh allowed news sources
              </label>
              <label style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
                <input
                  type="checkbox"
                  checked={quarterlyRetrain}
                  onChange={(e) => setQuarterlyRetrain(e.target.checked)}
                />
                Quarterly candidate retrain and SHAP (requires manual promotion)
              </label>
              <div>
                <button className="button button-primary" type="submit" disabled={busy || !schedule}>
                  Save Schedule
                </button>
              </div>
            </form>
          </section>

          {/* 4. Stocks & News Sources */}
          <section className="panel" aria-label="Stocks and news settings">
            <p className="eyebrow">Tracked universe &amp; data sources</p>
            <h2>Stocks &amp; News Sources</h2>
            <form
              onSubmit={handleSaveSettings}
              style={{ display: "grid", gap: "0.85rem", maxWidth: 560 }}
            >
              <div className="control-group">
                <label htmlFor="settings-stocks">Tracked PSX tickers (comma-separated)</label>
                <input
                  id="settings-stocks"
                  type="text"
                  value={stocksInput}
                  onChange={(e) => setStocksInput(e.target.value)}
                />
              </div>
              <div className="control-group">
                <label htmlFor="settings-stale-days">Stale-data warning threshold (trading days)</label>
                <input
                  id="settings-stale-days"
                  type="number"
                  min={1}
                  max={30}
                  value={staleDays}
                  onChange={(e) => setStaleDays(Number(e.target.value))}
                />
              </div>
              <label style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
                <input
                  type="checkbox"
                  checked={gdeltEnabled}
                  onChange={(e) => setGdeltEnabled(e.target.checked)}
                />
                GDELT GKG news (default)
              </label>
              <label style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
                <input
                  type="checkbox"
                  checked={dawnEnabled}
                  onChange={(e) => setDawnEnabled(e.target.checked)}
                />
                Dawn RSS (licence review required before public display)
              </label>
              <div>
                <button className="button button-primary" type="submit" disabled={busy || !settings}>
                  Save Settings
                </button>
              </div>
            </form>
          </section>

          {/* 5. Write-Only Encrypted API Keys */}
          <section className="panel" aria-label="Write-only API keys">
            <p className="eyebrow">Fernet encrypted at rest · Never echoed back</p>
            <h2>API Keys (Write-Only)</h2>
            <form
              onSubmit={handleSaveSecrets}
              style={{ display: "grid", gap: "0.85rem", maxWidth: 560 }}
            >
              {(secretsStatus?.secrets ?? []).map((item) => (
                <div className="control-group" key={item.key_name}>
                  <label htmlFor={`secret-${item.key_name}`}>
                    <code>{item.key_name}</code> —{" "}
                    {item.configured
                      ? `Configured (updated ${item.updated_at_utc?.slice(0, 10) ?? "yes"})`
                      : "Not configured"}
                  </label>
                  <input
                    id={`secret-${item.key_name}`}
                    type="password"
                    autoComplete="new-password"
                    placeholder="Enter new value to save or rotate (never shown back)"
                    value={secretDrafts[item.key_name] ?? ""}
                    onChange={(e) =>
                      setSecretDrafts((prev) => ({
                        ...prev,
                        [item.key_name]: e.target.value,
                      }))
                    }
                  />
                </div>
              ))}
              <div>
                <button className="button button-primary" type="submit" disabled={busy}>
                  Save / Rotate Keys
                </button>
              </div>
            </form>
          </section>
        </>
      )}
    </div>
  );
}
