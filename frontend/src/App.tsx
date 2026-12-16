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
import { ExperimentView } from "./components/ExperimentView";
import { ExperimentsExplorerView } from "./components/ExperimentsExplorerView";
import { ExplanationsView } from "./components/ExplanationsView";
import { HistoricalView } from "./components/HistoricalView";
import { LoginView } from "./components/LoginView";
import { ModelComparisonView } from "./components/ModelComparisonView";
import { OperationsView } from "./components/OperationsView";
import { OverviewView } from "./components/OverviewView";
import { PredictView } from "./components/PredictView";
import {
  PortfolioComparisonView,
  type PortfolioComparisonSourceMeta,
} from "./components/PortfolioComparisonView";
import { ProvenanceView } from "./components/ProvenanceView";
import { UnifiedComparisonView } from "./components/UnifiedComparisonView";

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

type ViewId =
  | "overview"
  | "predict"
  | "unified"
  | "explanations"
  | "experiments"
  | "history"
  | "models"
  | "portfolios"
  | "experiment"
  | "provenance"
  | "operations";

const NAVIGATION: Array<{ id: ViewId; label: string; short: string }> = [
  { id: "overview", label: "Overview", short: "01" },
  { id: "predict", label: "Prediction", short: "02" },
  { id: "unified", label: "Unified comparison", short: "03" },
  { id: "explanations", label: "Explanations (SHAP)", short: "04" },
  { id: "experiments", label: "Experiments", short: "05" },
  { id: "history", label: "Historical OGDC", short: "06" },
  { id: "models", label: "Model comparison", short: "07" },
  { id: "portfolios", label: "Portfolio comparison", short: "08" },
  { id: "experiment", label: "Experiment detail", short: "09" },
  { id: "provenance", label: "Data & limitations", short: "10" },
  { id: "operations", label: "Operations", short: "11" },
];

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
  const [activeView, setActiveView] = useState<ViewId>(
    window.location.hash === "#explanations" ? "explanations" : "overview",
  );
  function navigate(view: ViewId) {
    setActiveView(view);
    if (view !== "explanations" && window.location.hash === "#explanations") {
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
            if (boundBaseline?.run_id !== selectedRunId) continue;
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
      activeView !== "portfolios" ||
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

  function renderContent() {
    if (activeView === "unified") {
      return <UnifiedComparisonView client={client} />;
    }
    if (activeView === "explanations") {
      return <ExplanationsView client={client} />;
    }
    if (activeView === "predict") {
      return <PredictView client={client} />;
    }
    if (activeView === "experiments") {
      return <ExperimentsExplorerView client={client} />;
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

    switch (activeView) {
      case "history":
        return (
          <HistoricalView
            client={client}
            detail={visibleCore.detail}
            summary={visibleCore.summary}
          />
        );
      case "models":
        return (
          <ModelComparisonView
            models={visibleCore.models}
            summary={visibleCore.summary}
            unified={activeUnified}
          />
        );
      case "portfolios": {
        const useUnifiedCurves =
          Boolean(activeUnified) &&
          typeof client.getAllUnifiedEquityCurves === "function" &&
          typeof client.getAllUnifiedDrawdowns === "function";
        const expectedScopeKey = useUnifiedCurves
          ? `unified:${activeUnified!.detail.comparison_id}`
          : `vsl:${selectedRunId}`;
        const portfolioData =
          useUnifiedCurves && activeUnified
            ? buildUnifiedPortfolios(activeUnified, visibleCore)
            : visibleCore.portfolios;
        const portfolioSummary =
          useUnifiedCurves && activeUnified
            ? buildUnifiedPortfolioSummary(activeUnified, visibleCore)
            : visibleCore.summary;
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
          <PortfolioComparisonView
            portfolios={portfolioData}
            summary={portfolioSummary}
            equityRows={scopeMatches ? portfolioSeries.equityRows : []}
            drawdownRows={scopeMatches ? portfolioSeries.drawdownRows : []}
            loading={unifiedState.loading || portfolioSeries.loading || !scopeMatches}
            error={scopeMatches ? portfolioSeries.error : null}
            sourceMeta={sourceMeta}
          />
        );
      }
      case "experiment": {
        const useUnifiedExperiments =
          Boolean(activeUnified && activeUnifiedExperiments) &&
          typeof client.getUnifiedExperiment === "function";
        return (
          <ExperimentView
            client={client}
            runId={selectedRunId}
            experiments={
              useUnifiedExperiments && activeUnifiedExperiments
                ? activeUnifiedExperiments
                : visibleCore.experiments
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
          />
        );
      }
      case "provenance":
        return <ProvenanceView source={visibleCore.source} />;
      case "overview":
      default:
        return <OverviewView data={visibleCore} unified={activeUnified} />;
    }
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
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-lockup">
          <div className="brand-mark" aria-hidden="true">
            <span />
            <span />
            <span />
          </div>
          <div>
            <p className="brand-name">PAISA</p>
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
              navigate("overview");
            }}
          >
            {runs.data?.rows.map((run) => (
              <option value={run.run_id} key={run.run_id}>
                {run.run_id}
              </option>
            ))}
          </select>
          {selectedRun ? (
            <span className="run-status">
              <span className="status-dot" aria-hidden="true" />
              {selectedRun.status} · {selectedRun.symbol}
            </span>
          ) : null}
        </div>
      </header>

      <div className="workspace">
        <aside className="sidebar" aria-label="Dashboard sections">
          <nav>
            {NAVIGATION.map((item) => (
              <button
                key={item.id}
                type="button"
                className={`nav-item${activeView === item.id ? " active" : ""}`}
                aria-current={activeView === item.id ? "page" : undefined}
                onClick={() => navigate(item.id)}
                disabled={
                  item.id !== "unified" &&
                  item.id !== "predict" &&
                  item.id !== "explanations" &&
                  item.id !== "experiments" &&
                  item.id !== "operations" &&
                  !visibleCore
                }
              >
                <span>{item.short}</span>
                {item.label}
              </button>
            ))}
          </nav>
          <div className="sidebar-meta">
            <p>Read-only results</p>
            <span>Daily PSX · OGDC</span>
          </div>
        </aside>

        <main className="main-content" id="main-content">
          {renderContent()}
        </main>
      </div>

      <footer className="disclaimer-bar" role="note" aria-label="Simulation disclaimer">
        <span className="disclaimer-icon" aria-hidden="true">i</span>
        <strong>Academic simulation</strong>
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
