import { useCallback, useEffect, useMemo, useState } from "react";

import {
  apiClient as defaultApiClient,
  apiErrorMessage,
  type PaisaApiClient,
} from "./api/client";
import type {
  CoreRunData,
  DrawdownRow,
  EquityCurveRow,
  PortfolioMetricRow,
  PortfoliosResponse,
  UnifiedComparisonData,
  UnifiedExperimentsResponse,
  VerticalSliceListResponse,
  VerticalSliceSummaryResponse,
} from "./api/types";
import type { AuthSession } from "./api/controlSchemas";
import { DataPipelineView } from "./components/DataPipelineView";
import { LoginView } from "./components/LoginView";
import { MergedExperimentsView } from "./components/MergedExperimentsView";
import { ModelsPipelineView } from "./components/ModelsPipelineView";
import { OperationsView } from "./components/OperationsView";
import { type PortfolioComparisonSourceMeta } from "./components/PortfolioComparisonView";
import { PredictView } from "./components/PredictView";
import { TrainingView, SimulationRules } from "./components/OverviewView";
import { ExplanationsView } from "./components/ExplanationsView";
import { ExperimentsExplorerView } from "./components/ExperimentsExplorerView";
import { UnifiedComparisonView } from "./components/UnifiedComparisonView";
import { PortfolioComparisonView } from "./components/PortfolioComparisonView";
import { Evidence } from "./components/Evidence";
import { formatDate } from "./utils/format";

function buildUnifiedPortfolios(
  unified: UnifiedComparisonData,
  core: CoreRunData,
): PortfoliosResponse {
  const buyAndHoldReturn =
    unified.summary.reported_outcomes.buy_and_hold_result.total_return;
  const modelRows: PortfolioMetricRow[] = unified.portfolioMetrics.models.map(
    (row) => ({
      portfolio_type: "model",
      model_id: row.variant_id,
      portfolio_id: row.portfolio_id,
      ending_portfolio_value: row.ending_equity,
      total_return: row.total_return,
      maximum_drawdown: row.maximum_drawdown,
      volatility: row.volatility,
      sharpe_ratio: row.sharpe_ratio,
      number_of_trades: row.number_of_trades,
      fees_paid: row.fees_paid,
      result_versus_buy_and_hold: row.excess_return_vs_buy_and_hold,
    }),
  );
  const benchmarkRows: PortfolioMetricRow[] =
    unified.portfolioMetrics.benchmarks.map((row) => {
      const isBuyAndHold = row.benchmark_id === "buy-and-hold";
      return {
        portfolio_type: isBuyAndHold ? "buy_and_hold" : "cash_only",
        model_id: isBuyAndHold ? "BUY-AND-HOLD" : "CASH-ONLY",
        portfolio_id: row.benchmark_id,
        ending_portfolio_value: row.ending_equity,
        total_return: row.total_return,
        maximum_drawdown: row.maximum_drawdown,
        volatility: row.volatility,
        sharpe_ratio: row.sharpe_ratio,
        number_of_trades: row.number_of_trades,
        fees_paid: row.fees_paid,
        result_versus_buy_and_hold: isBuyAndHold
          ? 0
          : row.total_return - buyAndHoldReturn,
      };
    });
  const rows = [...modelRows, ...benchmarkRows];
  return {
    ...core.portfolios,
    total: rows.length,
    rows,
  };
}

function buildUnifiedPortfolioSummary(
  unified: UnifiedComparisonData,
  core: CoreRunData,
): VerticalSliceSummaryResponse {
  const outcomes = unified.summary.reported_outcomes;
  const bestPortfolioMetric = unified.portfolioMetrics.models.find(
    (row) =>
      row.variant_id === outcomes.best_simulated_model_portfolio.variant_id,
  );
  return {
    ...core.summary,
    best_test_period_simulated_portfolio: {
      model_id: outcomes.best_simulated_model_portfolio.variant_id,
      portfolio_id: outcomes.best_simulated_model_portfolio.portfolio_id,
      ending_portfolio_value: outcomes.best_simulated_model_portfolio.ending_equity,
      total_return: outcomes.best_simulated_model_portfolio.total_return,
      sharpe_ratio: bestPortfolioMetric?.sharpe_ratio ?? null,
      selection_basis: outcomes.best_simulated_model_portfolio.criterion,
    },
    lowest_drawdown_portfolio: {
      model_id: outcomes.lowest_drawdown_model_portfolio.variant_id,
      portfolio_id: outcomes.lowest_drawdown_model_portfolio.portfolio_id,
      maximum_drawdown: outcomes.lowest_drawdown_model_portfolio.maximum_drawdown,
      total_return: outcomes.lowest_drawdown_model_portfolio.total_return,
    },
    buy_and_hold_result: {
      portfolio_id: "buy-and-hold",
      ending_portfolio_value: outcomes.buy_and_hold_result.ending_equity,
      total_return: outcomes.buy_and_hold_result.total_return,
      maximum_drawdown: outcomes.buy_and_hold_result.maximum_drawdown,
      fees_paid: outcomes.buy_and_hold_result.fees_paid,
    },
    any_model_portfolio_beat_buy_and_hold:
      outcomes.any_model_beat_buy_and_hold.value,
  };
}

const DEFAULT_DISCLAIMER = "Academic simulation; not financial advice.";

const stages = [
  { id: "data", label: "Data & features" },
  { id: "training", label: "Training" },
  { id: "evaluation", label: "Evaluation" },
  { id: "explanations", label: "Explainability" },
  { id: "predictions", label: "Predictions & backtests" },
] as const;
type ViewId = (typeof stages)[number]["id"] | "operations";

interface AppProps {
  client?: PaisaApiClient;
  skipAuthGate?: boolean;
  /** Session already resolved by the parent gate; keeps Operations unlocked. */
  initialAuthSession?: AuthSession | null;
}

interface AsyncState<T> {
  data: T | null;
  loading: boolean;
  error: string | null;
}

const initialAsyncState = <T,>(): AsyncState<T> => ({
  data: null,
  loading: true,
  error: null,
});

export function App({
  client = defaultApiClient,
  skipAuthGate = false,
  initialAuthSession = null,
}: AppProps) {
  const hasAuthClient = !skipAuthGate && typeof client.getAuthSession === "function";
  const [authChecked, setAuthChecked] = useState(!hasAuthClient);
  const [authSession, setAuthSession] = useState<AuthSession | null>(initialAuthSession);
  const startsAtExplanations = window.location.hash === "#explanations";
  const [activeView, setActiveView] = useState<ViewId>(
    startsAtExplanations ? "explanations" : "data",
  );
  const [menuOpen, setMenuOpen] = useState(false);
  const [lastStage, setLastStage] = useState<ViewId>("data");
  const index = stages.findIndex(stage => stage.id === activeView);
  const previous = stages[index - 1];
  const next = stages[index + 1];
  function navigate(view: ViewId) {
    if (view === "operations") setLastStage(activeView);
    setMenuOpen(false);
    setActiveView(view);
    document.getElementById("research-start")?.focus();
    if (document.documentElement.scrollTop) window.scrollTo(0, 0);
    if (window.location.hash === "#explanations") {
      window.history.replaceState(
        window.history.state,
        "",
        window.location.pathname + window.location.search,
      );
    }
  }
  const [runs, setRuns] = useState<AsyncState<VerticalSliceListResponse>>(
    initialAsyncState,
  );
  const [selectedRunId, setSelectedRunId] = useState("");
  const [core, setCore] = useState<AsyncState<CoreRunData>>({
    data: null,
    loading: false,
    error: null,
  });
  const [reloadRuns, setReloadRuns] = useState(0);
  const [reloadCore, setReloadCore] = useState(0);
  const [portfolioSeries, setPortfolioSeries] = useState<{
    scopeKey: string;
    equityRows: EquityCurveRow[];
    drawdownRows: DrawdownRow[];
    loading: boolean;
    error: string | null;
  }>({
    scopeKey: "",
    equityRows: [],
    drawdownRows: [],
    loading: false,
    error: null,
  });
  const [unifiedState, setUnifiedState] = useState<{
    data: UnifiedComparisonData | null;
    experiments: UnifiedExperimentsResponse | null;
    loading: boolean;
  }>({
    data: null,
    experiments: null,
    loading: false,
  });
  const visibleCore =
    core.data?.detail.run_id === selectedRunId ? core.data : null;

  const activeUnified = useMemo(() => {
    const candidate = unifiedState.data;
    if (!candidate || !selectedRunId) return null;
    const boundBaseline = candidate.sources.sources.find(
      (source) => source.role === "baseline_vertical_slice",
    );
    return boundBaseline?.run_id === selectedRunId ? candidate : null;
  }, [selectedRunId, unifiedState.data]);

  const activeUnifiedExperiments =
    activeUnified &&
    unifiedState.experiments?.comparison_id === activeUnified.detail.comparison_id
      ? unifiedState.experiments
      : null;

  const activeComparisonId = activeUnified?.detail.comparison_id ?? null;

  const authBlocked =
    !authChecked || Boolean(authSession?.auth_enabled && !authSession.authenticated);

  useEffect(() => {
    if (!hasAuthClient) {
      setAuthChecked(true);
      return;
    }
    const controller = new AbortController();
    client
      .getAuthSession(controller.signal)
      .then((session) => {
        if (controller.signal.aborted) return;
        setAuthSession(session);
        setAuthChecked(true);
      })
      .catch(() => {
        if (controller.signal.aborted) return;
        setAuthSession(null);
        setAuthChecked(true);
      });
    return () => controller.abort();
  }, [client, hasAuthClient]);

  useEffect(() => {
    if (authBlocked) return;
    const controller = new AbortController();
    setRuns({ data: null, loading: true, error: null });
    client
      .listRuns(controller.signal)
      .then((response) => {
        if (controller.signal.aborted) return;
        setRuns({ data: response, loading: false, error: null });
        setSelectedRunId((current) => {
          if (response.rows.some((run) => run.run_id === current)) return current;
          return response.rows[0]?.run_id ?? "";
        });
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        setRuns({ data: null, loading: false, error: apiErrorMessage(error) });
      });
    return () => controller.abort();
  }, [client, reloadRuns, authBlocked]);

  useEffect(() => {
    if (!selectedRunId) {
      setCore({ data: null, loading: false, error: null });
      return;
    }
    const controller = new AbortController();
    setCore({ data: null, loading: true, error: null });
    setPortfolioSeries({
      scopeKey: "",
      equityRows: [],
      drawdownRows: [],
      loading: false,
      error: null,
    });
    client
      .getCoreRunData(selectedRunId, controller.signal)
      .then((response) => {
        if (!controller.signal.aborted) {
          setUnifiedState({ data: null, experiments: null, loading: typeof client.listUnifiedComparisons === "function" });
          setCore({ data: response, loading: false, error: null });
        }
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setCore({ data: null, loading: false, error: apiErrorMessage(error) });
        }
      });
    return () => controller.abort();
  }, [client, reloadCore, selectedRunId]);

  useEffect(() => {
    if (
      !selectedRunId ||
      !visibleCore ||
      typeof client.listUnifiedComparisons !== "function"
    ) {
      setUnifiedState({ data: null, experiments: null, loading: false });
      return;
    }
    const controller = new AbortController();
    setUnifiedState({ data: null, experiments: null, loading: true });
    client
      .listUnifiedComparisons(controller.signal)
      .then(async (inventory) => {
        if (controller.signal.aborted) return;
        const candidateIds: string[] = [];
        if (inventory.default_comparison_id) {
          candidateIds.push(inventory.default_comparison_id);
        }
        for (const row of inventory.rows) {
          if (!candidateIds.includes(row.comparison_id)) {
            candidateIds.push(row.comparison_id);
          }
        }
        for (const comparisonId of candidateIds) {
          if (controller.signal.aborted) return;
          try {
            const comparisonData = await client.getUnifiedComparisonData(
              comparisonId,
              controller.signal,
            );
            if (controller.signal.aborted) return;
            const boundBaseline = comparisonData.sources.sources.find(
              (source) => source.role === "baseline_vertical_slice",
            );
            if (boundBaseline?.run_id !== selectedRunId || comparisonData.detail.symbol !== visibleCore.detail.symbol) continue;
            let unifiedExps: UnifiedExperimentsResponse | null = null;
            if (typeof client.getUnifiedExperiments === "function") {
              try {
                unifiedExps = await client.getUnifiedExperiments(
                  comparisonId,
                  controller.signal,
                );
              } catch {
                unifiedExps = null;
              }
            }
            if (!controller.signal.aborted) {
              setUnifiedState({
                data: comparisonData,
                experiments: unifiedExps,
                loading: false,
              });
            }
            return;
          } catch {
            // Try next candidate or fall back cleanly to the vertical slice.
          }
        }
        if (!controller.signal.aborted) {
          setUnifiedState({ data: null, experiments: null, loading: false });
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setUnifiedState({ data: null, experiments: null, loading: false });
        }
      });
    return () => controller.abort();
  }, [client, reloadCore, selectedRunId, visibleCore]);

  useEffect(() => {
    if (
      activeView !== "predictions" ||
      !selectedRunId ||
      !visibleCore ||
      unifiedState.loading
    ) {
      return;
    }
    const useUnified =
      Boolean(activeComparisonId) &&
      typeof client.getAllUnifiedEquityCurves === "function" &&
      typeof client.getAllUnifiedDrawdowns === "function";
    const scopeKey = useUnified
      ? `unified:${activeComparisonId}`
      : `vsl:${selectedRunId}`;
    const controller = new AbortController();
    setPortfolioSeries({
      scopeKey,
      equityRows: [],
      drawdownRows: [],
      loading: true,
      error: null,
    });
    const curvesPromise = useUnified
      ? client.getAllUnifiedEquityCurves(activeComparisonId!, controller.signal)
      : client.getAllEquityCurves(selectedRunId, controller.signal);
    const drawdownsPromise = useUnified
      ? client.getAllUnifiedDrawdowns(activeComparisonId!, controller.signal)
      : client.getAllDrawdowns(selectedRunId, controller.signal);
    Promise.all([curvesPromise, drawdownsPromise])
      .then(([equityRows, drawdownRows]) => {
        if (!controller.signal.aborted) {
          setPortfolioSeries({
            scopeKey,
            equityRows,
            drawdownRows,
            loading: false,
            error: null,
          });
        }
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setPortfolioSeries({
            scopeKey,
            equityRows: [],
            drawdownRows: [],
            loading: false,
            error: apiErrorMessage(error),
          });
        }
      });
    return () => controller.abort();
  }, [
    activeComparisonId,
    activeView,
    client,
    selectedRunId,
    unifiedState.loading,
    visibleCore,
  ]);

  const retryRuns = useCallback(() => setReloadRuns((value) => value + 1), []);
  const retryCore = useCallback(() => setReloadCore((value) => value + 1), []);

  const disclaimer =
    visibleCore?.detail.disclaimer ?? runs.data?.disclaimer ?? DEFAULT_DISCLAIMER;
  const selectedRun = useMemo(
    () => runs.data?.rows.find((run) => run.run_id === selectedRunId),
    [runs.data, selectedRunId],
  );

  function renderExperiment() {
    const useUnifiedExperiments =
        Boolean(activeUnified && activeUnifiedExperiments) &&
        typeof client.getUnifiedExperiment === "function";

    return (
        <MergedExperimentsView
          client={client}
          runId={selectedRunId}
          experiments={
            useUnifiedExperiments && activeUnifiedExperiments
              ? activeUnifiedExperiments
              : visibleCore?.experiments ?? null
          }
          comparisonId={
            useUnifiedExperiments && activeUnified
              ? activeUnified.detail.comparison_id
              : null
          }
          dateWindow={
            useUnifiedExperiments && activeUnified
              ? {
                  targetStart:
                    activeUnified.commonDateContract.shared_project_holdout
                      .target_start,
                  targetEnd:
                    activeUnified.commonDateContract.shared_project_holdout
                      .target_end,
                  commonCount:
                    activeUnified.commonDateContract.shared_project_holdout
                      .common_count,
                }
              : null
          }
          detailLoading={runs.loading || core.loading}
          detailError={runs.error ?? core.error}
          onRetryDetail={runs.error ? retryRuns : retryCore}
        />
    );
  }

  function renderContent() {
    if (unifiedState.loading && (activeView === "training" || activeView === "evaluation")) {
      return <LoadingPanel label="Checking for a matching model comparison…" />;
    }
    if (activeView === "evaluation") {
      return (
        <div className="pipeline-stage">
          {visibleCore ? <ModelsPipelineView data={visibleCore} unified={activeUnified} />
            : runs.loading || core.loading ? <LoadingPanel label="Loading evaluation…" />
            : <UnifiedComparisonView client={client} />}
          <Evidence title="Does news or macroeconomic data improve predictions?">
            <p className="scope-note">Separate walk-forward study · The filters below apply only to this study. Compare input sets over matching dates.</p>
            <ExperimentsExplorerView client={client} initialStock={selectedRun?.symbol} />
          </Evidence>
        </div>
      );
    }
    if (activeView === "explanations") {
      if (runs.loading || core.loading || unifiedState.loading) return <LoadingPanel label="Matching model explanations…" />;
      if (selectedRunId && !activeUnified) return <section className="state-panel" role="status">
        <h1>No matching comparison for this run</h1>
        <p>Choose a run with verified explanation data to inspect its model inputs.</p>
      </section>;
      return typeof client.listExplanationRuns === "function" ?
        <ExplanationsView key={activeComparisonId} client={client} comparisonId={activeComparisonId ?? undefined}
          initialModel={activeUnified?.summary.reported_outcomes.validation_selected_model.variant_id} />
        : <p role="status">Explanations are unavailable.</p>;
    }
    if (activeView === "predictions") {
      if (runs.loading) return <LoadingPanel label="Loading available stocks…" />;
      const useUnifiedCurves =
        Boolean(activeUnified) &&
        typeof client.getAllUnifiedEquityCurves === "function" &&
        typeof client.getAllUnifiedDrawdowns === "function";
      const expectedScopeKey = useUnifiedCurves
        ? `unified:${activeUnified!.detail.comparison_id}`
        : `vsl:${selectedRunId}`;
      const portfolioData =
        useUnifiedCurves && activeUnified && visibleCore
          ? buildUnifiedPortfolios(activeUnified, visibleCore)
          : visibleCore?.portfolios ?? null;
      const portfolioSummary =
        useUnifiedCurves && activeUnified && visibleCore
          ? buildUnifiedPortfolioSummary(activeUnified, visibleCore)
          : visibleCore?.summary ?? null;
      const sourceMeta: PortfolioComparisonSourceMeta | null =
        useUnifiedCurves && activeUnified
          ? {
              runId: activeUnified.detail.comparison_id,
              windowLabel: activeUnified.detail.holdout_term,
              targetStart:
                activeUnified.commonDateContract.shared_project_holdout
                  .target_start,
              targetEnd:
                activeUnified.commonDateContract.shared_project_holdout
                  .target_end,
              commonCount:
                activeUnified.commonDateContract.shared_project_holdout
                  .common_count,
            }
          : null;
      const scopeMatches = portfolioSeries.scopeKey === expectedScopeKey;
      return (
        <div className="pipeline-stage">
          {typeof client.getSelectedPrediction === "function" ?
            <PredictView key={selectedRunId} client={client} symbol={selectedRun?.symbol} comparisonId={activeComparisonId} matching={core.loading || unifiedState.loading} />
            : <p role="status">Forecast service unavailable.</p>}
          {unifiedState.loading && <p role="status">Checking for a matching backtest…</p>}
          {!unifiedState.loading && visibleCore && portfolioData && portfolioSummary && <>
            <Evidence title="Historical backtest · portfolios, returns and drawdowns">
              <PortfolioComparisonView
                portfolios={portfolioData}
                summary={portfolioSummary}
                equityRows={scopeMatches ? portfolioSeries.equityRows : []}
                drawdownRows={scopeMatches ? portfolioSeries.drawdownRows : []}
                loading={unifiedState.loading || portfolioSeries.loading || !scopeMatches}
                error={scopeMatches ? portfolioSeries.error : null}
                sourceMeta={sourceMeta}
              />
            </Evidence>
            <Evidence title="Simulation rules and trading costs">
              <SimulationRules data={visibleCore} />
            </Evidence>
            <Evidence title="Experiment settings, trades and daily balances">
              {renderExperiment()}
            </Evidence>
          </>}
        </div>
      );
    }
    if (activeView === "operations") {
      return (
        <OperationsView
          client={client}
          authSession={authSession}
          onSessionChange={setAuthSession}
        />
      );
    }
    if (runs.loading) {
      return <LoadingPanel label="Loading completed PAISA runs…" />;
    }
    if (runs.error) {
      return (
        <ErrorPanel
          title="Could not load PAISA runs"
          message={runs.error}
          onRetry={retryRuns}
        />
      );
    }
    if (!runs.data || runs.data.rows.length === 0) {
      return (
        <section className="state-panel empty-state" role="status">
          <span className="state-icon" aria-hidden="true">○</span>
          <p className="eyebrow">No completed runs</p>
          <h1>No immutable vertical-slice results are available.</h1>
          <p>
            Start the backend with a completed, checksum-valid PAISA run. The dashboard
            will not substitute fixture or fabricated results.
          </p>
          <button className="button button-primary" type="button" onClick={retryRuns}>
            Check again
          </button>
        </section>
      );
    }
    if (core.loading) return <LoadingPanel label={`Loading ${selectedRunId}…`} />;
    if (core.error) {
      return (
        <ErrorPanel
          title="This run could not be loaded"
          message={core.error}
          onRetry={retryCore}
        />
      );
    }
    if (!visibleCore) return null;

    return activeView === "training"
      ? <div className="pipeline-stage"><TrainingView data={visibleCore} unified={activeUnified} /></div>
      : <DataPipelineView matching={unifiedState.loading} client={client} data={visibleCore} unified={activeUnified} />;
  }

  if (!authChecked) {
    return <LoadingPanel label="Checking dashboard session…" />;
  }

  if (authSession?.auth_enabled && !authSession.authenticated) {
    return (
      <LoginView
        client={client}
        onAuthenticated={(loggedIn) => {
          setAuthSession({
            auth_enabled: true,
            auth_configured: true,
            authenticated: true,
            username: loggedIn.username,
            csrf_token: loggedIn.csrf_token,
            expires_at_utc: loggedIn.expires_at_utc,
            disclaimer: loggedIn.disclaimer,
          });
          setReloadRuns((v) => v + 1);
        }}
      />
    );
  }

  return (
    <div className="app-shell research-shell">
      <header className="topbar">
        <div className="brand-lockup">
          <div className="brand-mark" aria-hidden="true">
            <span />
            <span />
            <span />
          </div>
          <div>
            <p className="brand-name">PAISA · Research</p>
            <a className="brand-subtitle" href="/" style={{ color: "inherit" }}>← Investor platform</a>
          </div>
        </div>
        <div className="run-control">
          <label htmlFor="run-select">Analysis run</label>
          <select
            id="run-select"
            value={selectedRunId}
            disabled={!runs.data?.rows.length}
            onChange={(event) => {
              const nextRunId = event.target.value;
              setSelectedRunId(nextRunId);
              setCore({ data: null, loading: Boolean(nextRunId), error: null });
              setPortfolioSeries({
                scopeKey: "",
                equityRows: [],
                drawdownRows: [],
                loading: false,
                error: null,
              });
              navigate("data");
            }}
          >
            {runs.data?.rows.map((run) => (
              <option value={run.run_id} key={run.run_id}>
                {run.symbol} · {run.run_id}
              </option>
            ))}
          </select>
          {selectedRun ? (
            <span className="run-status">
              <span className="status-dot" aria-hidden="true" />
              {selectedRun.status} · {selectedRun.symbol} · {formatDate(selectedRun.data_date_range.start)} – {formatDate(selectedRun.data_date_range.end)}
            </span>
          ) : null}
        </div>
        <button className="research-admin" type="button" onClick={() => navigate(activeView === "operations" ? lastStage : "operations")}>
          {activeView === "operations" ? "← Research" : "Operations"}
        </button>
      </header>
      <div id="research-start" tabIndex={-1} className={index >= 0 ? "research-workspace" : undefined}>
        {index >= 0 && (
          <aside className="research-sidebar" aria-label="Research stages"
            onKeyDown={event => {
              if (event.key === "Escape" && menuOpen) {
                setMenuOpen(false);
                document.getElementById("stage-toggle")?.focus();
              }
            }}>
            <button id="stage-toggle" type="button" aria-controls="research-nav"
              aria-expanded={menuOpen} onClick={() => setMenuOpen(open => !open)}>
              <span>☰ &nbsp; Stages</span> {stages[index]?.label}
            </button>
            <nav id="research-nav" className="research-steps" aria-label="Research pipeline">
              <p>Research pipeline</p>
              {stages.map((stage, i) => (
                <button key={stage.id} type="button" onClick={() => navigate(stage.id)}
                  aria-current={activeView === stage.id ? "step" : undefined}>
                  <span>0{i + 1}</span>{stage.label}
                </button>
              ))}
            </nav>
          </aside>
        )}
        <main className="main-content" id="main-content">
          <div key={selectedRunId + activeView}>{renderContent()}</div>
          {index >= 0 && <div className="research-pager">
            {previous && <button type="button" className="button" onClick={() => navigate(previous.id)}>← Previous · {previous.label}</button>}
            {next && <button type="button" className="button button-primary" onClick={() => navigate(next.id)}>Next · {next.label} →</button>}
          </div>}
        </main>
      </div>

      <footer className="disclaimer-bar" role="note" aria-label="Simulation disclaimer">
        <span className="disclaimer-icon" aria-hidden="true">i</span>
        <span>{disclaimer}</span>
      </footer>
    </div>
  );
}

function LoadingPanel({ label }: { label: string }) {
  return (
    <section className="state-panel loading-state" role="status" aria-live="polite">
      <div className="loading-orbit" aria-hidden="true">
        <span />
      </div>
      <p className="eyebrow">PAISA results API</p>
      <h1>{label}</h1>
      <div className="skeleton-lines" aria-hidden="true">
        <span />
        <span />
        <span />
      </div>
    </section>
  );
}

function ErrorPanel({
  title,
  message,
  onRetry,
}: {
  title: string;
  message: string;
  onRetry: () => void;
}) {
  return (
    <section className="state-panel error-state" role="alert">
      <span className="state-icon" aria-hidden="true">!</span>
      <p className="eyebrow">API error</p>
      <h1>{title}</h1>
      <p>{message}</p>
      <p className="state-help">No fixture data has been substituted.</p>
      <button className="button button-primary" type="button" onClick={onRetry}>
        Retry request
      </button>
    </section>
  );
}
