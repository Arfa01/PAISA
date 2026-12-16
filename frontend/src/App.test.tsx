import { render, screen, waitFor, within } from "@testing-library/react";
import { StrictMode } from "react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { App } from "./App";
import { ApiError, PaisaApiClient } from "./api/client";
import {
  COMPARISON_ID,
  DISCLAIMER,
  OTHER_RUN_ID,
  RUN_ID,
  makeBenchmarksResponse,
  makeCoreRunData,
  makeExperimentDetail,
  makeMockClient,
  makeRunList,
  makeRunListItem,
  makeSnapshotsResponse,
  makeTradesResponse,
  makeUnifiedComparisonData,
} from "./test/fixtures";

function deferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((promiseResolve, promiseReject) => {
    resolve = promiseResolve;
    reject = promiseReject;
  });
  return { promise, reject, resolve };
}

describe("PAISA dashboard shell", () => {
  it("renders a completed run overview and keeps the disclaimer visible", async () => {
    const client = makeMockClient();
    render(<App client={client} />);

    expect(
      await screen.findByRole("heading", {
        name: "OGDC · Run overview",
      }),
    ).toBeInTheDocument();
    const main = screen.getByRole("main");
    expect(within(main).getAllByText(RUN_ID).length).toBeGreaterThanOrEqual(1);
    expect(await within(main).findByText("Selected on validation")).toBeVisible();
    expect(client.getHistoricalPrices).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: /Next|Previous/ })).toBeNull();
    expect(main.querySelector("details")).toBeNull();
    const sidebar = screen.getByRole("complementary", { name: "Research workspace" });
    expect(within(sidebar).getByRole("navigation")).toHaveAccessibleName("Research tools");
    expect(within(sidebar).queryByRole("button", { name: "Operations" })).toBeNull();
    expect(screen.getByText("Test feature dates")).toBeInTheDocument();
    expect(screen.getByText("Test target dates")).toBeInTheDocument();
    expect(within(screen.getByRole("navigation")).getAllByRole("button")).toHaveLength(11);

    const disclaimer = screen.getByRole("note", {
      name: "Simulation disclaimer",
    });
    expect(disclaimer).toHaveTextContent(DISCLAIMER);
    expect(disclaimer).toBeVisible();
  });

  it("waits for comparison matching before reporting the selected model", async () => {
    const pending = deferred<ReturnType<typeof makeUnifiedComparisonData>>();
    const client = makeMockClient();
    vi.mocked(client.getUnifiedComparisonData).mockReturnValue(pending.promise);
    render(<App client={client} />);
    expect(await screen.findByText("Checking matching results…")).toBeVisible();
    expect(screen.queryByText("Selected on validation")).toBeNull();
    pending.resolve(makeUnifiedComparisonData());
    expect(await screen.findByText("Selected on validation")).toBeVisible();
  });

  it("shows a loading state while the run inventory is pending", () => {
    const client = makeMockClient();
    vi.mocked(client.listRuns).mockReturnValue(new Promise(() => undefined));

    render(<App client={client} />);

    expect(screen.getByRole("status")).toHaveTextContent(
      "Loading completed PAISA runs",
    );
  });

  it("shows an API failure without silently substituting fixture results", async () => {
    const client = makeMockClient();
    vi.mocked(client.listRuns).mockRejectedValue(
      new ApiError("Could not reach the test API.", "network"),
    );

    render(<App client={client} />);

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Could not load PAISA runs");
    expect(alert).toHaveTextContent("Could not reach the test API.");
    expect(alert).toHaveTextContent("No fixture data has been substituted.");
    expect(screen.queryByText("M-001")).not.toBeInTheDocument();
    expect(screen.queryByText("PKR 101,250.75")).not.toBeInTheDocument();
  });

  it("ignores Strict Mode cleanup cancellation and keeps the successful response", async () => {
    const client = makeMockClient();
    const signals: AbortSignal[] = [];
    vi.mocked(client.listRuns).mockImplementation((signal) => {
      if (!signal) throw new Error("listRuns requires a cancellation signal");
      signals.push(signal);
      if (signals.length === 1) {
        return new Promise((_resolve, reject) => {
          signal.addEventListener(
            "abort",
            () => reject(new ApiError("cancelled by cleanup", "cancelled")),
            { once: true },
          );
        });
      }
      return Promise.resolve(makeRunList());
    });

    render(
      <StrictMode>
        <App client={client} />
      </StrictMode>,
    );

    expect(
      await screen.findByRole("heading", {
        name: "OGDC · Run overview",
      }),
    ).toBeInTheDocument();
    expect(signals).toHaveLength(2);
    expect(signals[0]?.aborted).toBe(true);
    expect(signals[1]?.aborted).toBe(false);
    expect(client.listRuns).toHaveBeenCalledTimes(2);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("shows an explicit empty-run state and does not fabricate a result", async () => {
    const client = makeMockClient({ runList: makeRunList([]) });

    render(<App client={client} />);

    await screen.findByRole("heading", {
      name: "No immutable vertical-slice results are available.",
    });
    const status = screen.getByRole("status");
    expect(status).toHaveTextContent(
      "No immutable vertical-slice results are available.",
    );
    expect(status).toHaveTextContent(
      "will not substitute fixture or fabricated results",
    );
    expect(client.getCoreRunData).not.toHaveBeenCalled();
  });

  it("opens unified comparison when no vertical-slice runs are available", async () => {
    const user = userEvent.setup();
    const client = makeMockClient({ runList: makeRunList([]) });
    render(<App client={client} />);

    await screen.findByRole("heading", {
      name: "No immutable vertical-slice results are available.",
    });
    const modelsButton = screen.getByRole("button", {
      name: "Model scores",
    });
    expect(modelsButton).toBeEnabled();
    await user.click(modelsButton);

    expect(
      await screen.findByRole("heading", { name: "Unified Six-Model Comparison" }),
    ).toBeInTheDocument();
    expect(client.listUnifiedComparisons).toHaveBeenCalledWith(
      expect.any(AbortSignal),
    );
    expect(client.getCoreRunData).not.toHaveBeenCalled();
  });

  it("opens unified comparison after the vertical-run inventory fails", async () => {
    const user = userEvent.setup();
    const client = makeMockClient();
    vi.mocked(client.listRuns).mockRejectedValue(
      new ApiError("Vertical results are unavailable.", "network"),
    );
    render(<App client={client} />);

    await screen.findByRole("alert");
    await user.click(
      screen.getByRole("button", { name: "Model scores" }),
    );
    expect(
      await screen.findByRole("heading", { name: "Unified Six-Model Comparison" }),
    ).toBeInTheDocument();
    expect(screen.queryByText("Vertical results are unavailable.")).not.toBeInTheDocument();
  });

  it("loads the newly selected run and returns to its overview", async () => {
    const user = userEvent.setup();
    const runList = makeRunList([
      makeRunListItem(RUN_ID),
      makeRunListItem(OTHER_RUN_ID),
    ]);
    const client = makeMockClient({ runList });
    vi.mocked(client.getCoreRunData).mockImplementation(async (runId) =>
      makeCoreRunData(runId),
    );
    render(<App client={client} />);

    await screen.findByRole("heading", {
      name: "OGDC · Run overview",
    });
    await user.selectOptions(
      screen.getByRole("combobox", { name: "Analysis run" }),
      OTHER_RUN_ID,
    );

    await waitFor(() =>
      expect(client.getCoreRunData).toHaveBeenLastCalledWith(
        OTHER_RUN_ID,
        expect.any(AbortSignal),
      ),
    );
    const main = screen.getByRole("main");
    expect((await within(main).findAllByText(OTHER_RUN_ID)).length).toBeGreaterThanOrEqual(1);
    expect(
      within(main).getByRole("heading", {
        name: "OGDC · Run overview",
      }),
    ).toBeInTheDocument();
  });

  it("clears the previous run while a newly selected run is still loading", async () => {
    const user = userEvent.setup();
    const nextRun = deferred<ReturnType<typeof makeCoreRunData>>();
    const runList = makeRunList([
      makeRunListItem(RUN_ID),
      makeRunListItem(OTHER_RUN_ID),
    ]);
    const client = makeMockClient({ runList });
    vi.mocked(client.getCoreRunData).mockImplementation((runId) =>
      runId === OTHER_RUN_ID
        ? nextRun.promise
        : Promise.resolve(makeCoreRunData(runId)),
    );
    render(<App client={client} />);

    const main = screen.getByRole("main");
    expect((await within(main).findAllByText(RUN_ID)).length).toBeGreaterThanOrEqual(1);

    await user.selectOptions(
      screen.getByRole("combobox", { name: "Analysis run" }),
      OTHER_RUN_ID,
    );

    expect(
      await within(main).findByText(`Loading ${OTHER_RUN_ID}…`),
    ).toBeInTheDocument();
    expect(within(main).queryByText(RUN_ID)).not.toBeInTheDocument();
    expect(
      within(main).queryByText("Best validation prediction model"),
    ).not.toBeInTheDocument();

    nextRun.resolve(makeCoreRunData(OTHER_RUN_ID));
    expect((await within(main).findAllByText(OTHER_RUN_ID)).length).toBeGreaterThanOrEqual(1);
  });

  it("loads portfolio curves after navigation and renders both chart series sets", async () => {
    const user = userEvent.setup();
    const client = makeMockClient();
    render(<App client={client} />);

    await screen.findByRole("heading", {
      name: "OGDC · Run overview",
    });
    await user.click(screen.getByRole("button", { name: "Backtests" }));

    expect(
      await screen.findByRole("img", {
        name: /Line chart of total equity in PKR/,
      }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("img", {
        name: /Line chart of drawdown percentages/,
      }),
    ).toBeInTheDocument();
    expect(client.getAllEquityCurves).toHaveBeenCalledWith(
      RUN_ID,
      expect.any(AbortSignal),
    );
    expect(client.getAllDrawdowns).toHaveBeenCalledWith(
      RUN_ID,
      expect.any(AbortSignal),
    );
    expect(screen.queryByText(/Loading portfolio equity/)).not.toBeInTheDocument();

    const charts = screen.getAllByTestId("plotly-chart");
    expect(charts.length).toBeGreaterThanOrEqual(2);
    expect(charts.every((chart) => Number(chart.dataset.traceCount) > 0)).toBe(true);
  });

  it("renders historical price and volume charts from the API response", async () => {
    const user = userEvent.setup();
    const client = makeMockClient();
    render(<App client={client} />);

    await screen.findByRole("heading", {
      name: "OGDC · Run overview",
    });
    await user.click(screen.getByRole("button", { name: "Prices & news" }));

    expect(
      await screen.findByRole("img", {
        name: "Line chart of OGDC daily closing prices",
      }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("img", {
        name: "Bar chart of OGDC daily trading volume",
      }),
    ).toBeInTheDocument();
    expect(client.getHistoricalPrices).toHaveBeenCalledWith(
      RUN_ID,
      expect.any(AbortSignal),
      "OGDC",
    );
    expect(screen.getByText("Observations returned").parentElement).toHaveTextContent(
      "2",
    );
    expect(screen.getByText("Historical date range").parentElement).toHaveTextContent(
      "16 Sep 2021 – 15 Sep 2026",
    );
    expect(screen.getByText("Price source mode").parentElement).toHaveTextContent(
      "Verified Legacy Psx Cache",
    );
    expect(screen.getByText("Price source").parentElement).toHaveTextContent(
      "Psx Dps",
    );
  });

  it("reloads historical prices for the newly selected run", async () => {
    const user = userEvent.setup();
    const runList = makeRunList([
      makeRunListItem(RUN_ID),
      makeRunListItem(OTHER_RUN_ID),
    ]);
    const client = makeMockClient({ runList });
    vi.mocked(client.getCoreRunData).mockImplementation(async (runId) =>
      makeCoreRunData(runId),
    );
    render(<App client={client} />);

    await screen.findByRole("heading", {
      name: "OGDC · Run overview",
    });
    await user.click(screen.getByRole("button", { name: "Prices & news" }));
    await waitFor(() =>
      expect(client.getHistoricalPrices).toHaveBeenCalledWith(
        RUN_ID,
        expect.any(AbortSignal),
      "OGDC",
      ),
    );

    await user.selectOptions(
      screen.getByRole("combobox", { name: "Analysis run" }),
      OTHER_RUN_ID,
    );
    await within(screen.getByRole("main")).findAllByText(OTHER_RUN_ID);
    await user.click(screen.getByRole("button", { name: "Prices & news" }));

    await waitFor(() =>
      expect(client.getHistoricalPrices).toHaveBeenLastCalledWith(
        OTHER_RUN_ID,
        expect.any(AbortSignal),
      "OGDC",
      ),
    );
  });

  it("shows the explicit no-fixture state when historical prices fail", async () => {
    const user = userEvent.setup();
    const client = makeMockClient();
    vi.mocked(client.getHistoricalPrices).mockRejectedValue(
      new ApiError("The requested PAISA result was not found.", "http", 404),
    );
    render(<App client={client} />);

    await screen.findByRole("heading", {
      name: "OGDC · Run overview",
    });
    await user.click(screen.getByRole("button", { name: "Prices & news" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Historical price API unavailable");
    expect(alert).toHaveTextContent("The requested PAISA result was not found.");
    expect(alert).toHaveTextContent(
      "No fixture, sample, or synthetic price series has been substituted.",
    );
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("rejects an API payload containing an absolute local path before rendering it", async () => {
    const unsafePath = "/Users/private-owner/secret-run.json";
    const payload = makeRunList();
    payload.disclaimer = `Internal artifact: ${unsafePath}`;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        json: vi.fn().mockResolvedValue(payload),
      } as unknown as Response),
    );
    const client = new PaisaApiClient("http://127.0.0.1:8000", 1_000);

    const { container } = render(<App client={client} />);

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(
      "The PAISA API response contained prohibited path or model-binary data.",
    );
    expect(container).not.toHaveTextContent(unsafePath);
    expect(screen.queryByText(RUN_ID)).not.toBeInTheDocument();
  });

  it("shows all six models from the bound unified comparison across Overview, Model, Portfolio, and Experiment tabs", async () => {
    const user = userEvent.setup();
    const unified = makeUnifiedComparisonData(COMPARISON_ID);
    unified.sources.sources[1]!.run_id = RUN_ID;
    unified.summary.reported_outcomes.validation_selected_model = {
      ...unified.summary.reported_outcomes.validation_selected_model,
      variant_id: "M-005",
      registered_model_id: unified.detail.models[4]!.registered_model_id,
      balanced_accuracy: 0.5741,
      f1: 0.6068,
    };
    const unifiedContext = {
      schema_version: "1.0",
      comparison_id: COMPARISON_ID,
      status: "PASS" as const,
      symbol: "OGDC" as const,
      holdout_term: "shared project holdout" as const,
      outcomes_are_not_combined: true as const,
      limitations: unified.detail.limitations,
      disclaimer: DISCLAIMER,
    };
    const unifiedExperiments = {
      ...unifiedContext,
      total: 6,
      rows: unified.portfolioMetrics.models.map((row, index) => ({
        experiment_id: row.experiment_id,
        variant_id: row.variant_id,
        registered_model_id: row.registered_model_id,
        algorithm: unified.detail.models[index]!.algorithm,
        portfolio_id: row.portfolio_id,
        symbol: "OGDC",
        evaluation_dates: {
          feature_start: "2025-12-15",
          feature_end: "2026-09-14",
          target_start: "2025-12-16",
          target_end: "2026-09-15",
        },
        ending_equity: row.ending_equity,
        total_return: row.total_return,
        maximum_drawdown: row.maximum_drawdown,
        sharpe_ratio: row.sharpe_ratio,
        number_of_trades: row.number_of_trades,
      })),
    };
    const allEightSeries = [
      ...unified.portfolioMetrics.models.map((row) => ({
        series_id: row.variant_id,
        portfolio_type: "model",
        model_id: row.variant_id,
        portfolio_id: row.portfolio_id,
      })),
      {
        series_id: "CASH-ONLY",
        portfolio_type: "cash_only",
        model_id: null,
        portfolio_id: "cash-only",
      },
      {
        series_id: "BUY-AND-HOLD",
        portfolio_type: "buy_and_hold",
        model_id: null,
        portfolio_id: "buy-and-hold",
      },
    ];
    const unifiedEquity = allEightSeries.map((series) => ({
      date: "2025-12-16",
      ...series,
      cash: "100000.00",
      shares: 0,
      market_price: "250.00",
      total_equity: "100000.00",
      drawdown: 0,
    }));
    const unifiedDrawdowns = allEightSeries.map((series) => ({
      date: "2025-12-16",
      ...series,
      drawdown: 0,
    }));

    const client = makeMockClient();
    vi.mocked(client.getUnifiedComparisonData).mockResolvedValue(unified);
    const extendedClient = Object.assign(client, {
      getAllUnifiedEquityCurves: vi.fn().mockResolvedValue(unifiedEquity),
      getAllUnifiedDrawdowns: vi.fn().mockResolvedValue(unifiedDrawdowns),
      getUnifiedExperiments: vi.fn().mockResolvedValue(unifiedExperiments),
      getUnifiedExperiment: vi.fn(
        async (_comparisonId: string, experimentId: string) => {
          const variant =
            unifiedExperiments.rows.find((r) => r.experiment_id === experimentId)
              ?.variant_id ?? "M-001";
          const base = makeExperimentDetail(RUN_ID, experimentId, variant);
          return {
            ...unifiedContext,
            variant_id: variant,
            algorithm: variant === "M-005" || variant === "M-006" ? "lstm" : "random_forest",
            configuration: base.configuration,
            result: base.result,
            actual_class_usage: base.actual_class_usage,
          };
        },
      ),
      getUnifiedTrades: vi.fn(
        async (_comparisonId: string, experimentId: string, _limit: number, offset: number) => ({
          ...makeTradesResponse(offset, experimentId, RUN_ID),
          ...unifiedContext,
        }),
      ),
      getUnifiedSnapshots: vi.fn(
        async (_comparisonId: string, experimentId: string) => ({
          ...makeSnapshotsResponse(experimentId, RUN_ID),
          ...unifiedContext,
        }),
      ),
      getUnifiedBenchmarks: vi.fn(
        async (_comparisonId: string, experimentId: string) => ({
          ...makeBenchmarksResponse(experimentId, RUN_ID),
          ...unifiedContext,
        }),
      ),
    });

    render(<App client={extendedClient} />);

    expect(await within(screen.getByRole("main")).findByText(COMPARISON_ID)).toBeInTheDocument();
    expect(within(screen.getByRole("main")).getByText("M-005")).toBeVisible();
    const sidebar = screen.getByRole("navigation");
    await user.click(screen.getByRole("button", { name: "Training" }));
    expect(screen.getByRole("row", { name: /M-005.*Selected/ })).toBeVisible();
    await user.click(within(sidebar).getByRole("button", { name: "Model scores" }));
    expect(screen.queryByLabelText("Comparison run")).not.toBeInTheDocument();
    const modelTable = await screen.findByRole("table", {
      name: "Validation and test prediction metrics by model",
    });
    for (const id of ["M-001", "M-002", "M-003", "M-004", "M-005", "M-006"]) {
      expect(within(modelTable).getByRole("row", { name: new RegExp(id) })).toBeInTheDocument();
    }

    expect(screen.queryByRole("table", { name: "Model portfolio and benchmark performance metrics" })).toBeNull();
    expect(screen.queryByText("Lowest-fee model portfolio")).toBeNull();
    await user.click(screen.getByRole("button", { name: "Full comparison" }));
    expect(await screen.findByText("Lowest-fee model portfolio")).toBeVisible();
    expect(screen.getByText("Best shared project holdout F1")).toBeVisible();
    expect(screen.getByRole("heading", { name: "Validation-only selection" })).toBeVisible();
    expect(screen.getByText("Any model beat buy-and-hold?")).toBeVisible();
    await user.click(within(sidebar).getByRole("button", { name: "Backtests" }));
    const portfolioTable = await screen.findByRole("table", {
      name: "Model portfolio and benchmark performance metrics",
    });
    for (const id of ["M-001", "M-002", "M-003", "M-004", "M-005", "M-006", "CASH-ONLY", "BUY-AND-HOLD"]) {
      expect(within(portfolioTable).getByRole("row", { name: new RegExp(id) })).toBeInTheDocument();
    }
    const charts = await screen.findAllByTestId("plotly-chart");
    const eightTraceCharts = charts.filter(
      (chart) => chart.getAttribute("data-trace-count") === "8",
    );
    expect(eightTraceCharts.length).toBeGreaterThanOrEqual(2);

    await user.click(screen.getByRole("button", { name: "Trades & balances" }));
    const selector = await screen.findByRole("combobox", { name: "Experiment" });
    expect(within(selector).getAllByRole("option")).toHaveLength(6);
    await user.selectOptions(selector, "experiment-m-005");
    expect(await screen.findByText("registered-m-005")).toBeInTheDocument();
    await user.click(within(sidebar).getByRole("button", { name: "Training" }));
    await user.click(within(sidebar).getByRole("button", { name: "Trades & balances" }));
    expect(screen.getByRole("combobox", { name: "Experiment" })).toHaveValue("experiment-m-005");
    expect(extendedClient.getUnifiedExperiment).toHaveBeenLastCalledWith(
      COMPARISON_ID,
      "experiment-m-005",
      expect.any(AbortSignal),
    );
  });

  it("loads provenance and the news archive on demand", async () => {
    const user = userEvent.setup();
    const client = Object.assign(makeMockClient(), {
      getNews: vi.fn().mockResolvedValue({
        ticker: "OGDC",
        count: 1,
        linked_count: 1,
        sentiment_counts: { negative: 0, neutral: 0, positive: 1, unscored: 0 },
        articles: [
          {
            article_id: "ART-1",
            title: "OGDC reports higher production",
            source_name: "Dawn",
            url: "https://example.com/ogdc-1",
            published_at: "2026-12-15T05:00:00Z",
            available_at: "2026-12-15T05:10:00Z",
            linked_to_ticker: true,
            sentiment: { label: "positive", score: 0.91 },
          },
        ],
        note: "News sentiment is shown for context only.",
      }),
    });
    render(<App client={client} />);

    await screen.findByRole("heading", {
      name: "OGDC · Run overview",
    });

    await user.click(screen.getByRole("button", { name: "Data sources" }));
    expect(
      await screen.findByRole("heading", { name: /Interpretation limits/i }),
    ).toBeInTheDocument();


    await user.click(screen.getByRole("button", { name: "Prices & news" }));
    expect(
      await screen.findByText("OGDC reports higher production"),
    ).toBeInTheDocument();
    expect(screen.getByText(/News sentiment is shown for context only/)).toBeVisible();
  });
});
