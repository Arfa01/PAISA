import { StrictMode } from "react";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, it, vi } from "vitest";
import { Platform } from "../Platform";
import { ApiError } from "../api/client";
import { evaluatedPredictionSchema, selectedPredictionSchema } from "../api/schemas";
import { DISCLAIMER, makeExperimentDetail, makeHistoricalPrices, makeMockClient, makeUnifiedComparisonData, RUN_ID } from "../test/fixtures";
import { names } from "./data";

beforeEach(() => {
  history.replaceState({}, "", "/");
  vi.spyOn(window, "scrollTo").mockImplementation(() => {});
});

function nextSession() {
  const split = {
    row_count: 20, balanced_accuracy: 0.48, accuracy: 0.45, f1: null, matthews_corrcoef: null,
    target_start: "2026-01-01", target_end: "2026-02-01",
    baselines: { "majority-class-baseline": {accuracy: 0.55, balanced_accuracy: null, f1: null},
      "previous-direction-baseline": {accuracy: 0.5, balanced_accuracy: null, f1: null} },
  };
  const contributions = [
    {feature_name: "ma_5", feature_value: 95.5, shap_value: 0.02, rank: 2},
    {feature_name: "rsi_14", feature_value: 49, shap_value: -0.12, rank: 1},
  ];
  return selectedPredictionSchema.parse({
    ticker: "OGDC", mode: "forecast", schema_version: "1.0", verification_status: "PASS",
    comparison_id: "comparison-test", forecast_id: "forecast-test", generated_at: "2026-02-02T15:00:00Z",
    estimated_next_session_date: "2026-02-03", forecast_session_label: null, actual_outcome: null,
    staleness: {is_data_stale:true, last_trading_day:"2026-02-05", data_age_trading_days:3, stale_data_warning:null},
    parity_check: null, data_provider: "verified_snapshot", feature_date:"2026-02-02",
    latest_data_date:"2026-02-02", target_date:"2026-02-03",
    selected_model:{variant_id:"M-005",registered_model_id:"registered-m-005",algorithm:"lstm",
      label:"LSTM",selection_scope:"validation",selection_criterion:"balanced_accuracy",training_run_id:null,trained_at:null},
    prediction:{target:"next_trading_day_direction",predicted_class:0,predicted_direction:"down",
      confidence:0.6,class_probabilities:{up:0.4,down:0.6}},
    evaluation:{validation:split,shared_holdout:split},
    local_explanation:{explanation_run_id:"forecast-test",source_pack_run_id:"forecast-test",
      explainer_method:"Expected Gradients (LSTM)",expected_value:0.5, probability_up:0.4,
      additivity_error:0,top_contributions:contributions,contributions,interpretation_policy:null},
    available_target_dates:[],limitations:[],disclaimer:DISCLAIMER,
  });
}

function setup(path = "/") {
  history.replaceState({}, "", path);
  const pack = makeUnifiedComparisonData();
  const scope = pack.commonDateContract.shared_project_holdout;
  const dates = [scope.feature_start, ...scope.common_keys.map(r => r.target_date)];
  scope.target_end = dates.at(-1)!;
  scope.feature_end = scope.common_keys.at(-1)!.feature_date;
  const metrics = [...pack.portfolioMetrics.models, ...pack.portfolioMetrics.benchmarks];
  const points = metrics.flatMap(m => dates.map((date,i) => ({
    date, series_id: "variant_id" in m ? m.variant_id : m.benchmark_id.toUpperCase(),
    model_id: "variant_id" in m ? m.variant_id : null,
    portfolio_id: "portfolio_id" in m ? m.portfolio_id : m.benchmark_id,
    portfolio_type: "variant_id" in m ? "model" : m.benchmark_id.replaceAll("-", "_"),
    total_equity: i ? m.ending_equity : m.initial_equity,
  })));
  const client = Object.assign(makeMockClient(), {
    getSelectedPrediction: vi.fn().mockResolvedValue(nextSession()),
    getNews: vi.fn().mockResolvedValue({ articles: [] }),
    getUnifiedComparisonData: vi.fn().mockResolvedValue(pack),
    getUnifiedExperiment: vi.fn(async (comparison_id: string, id: string) => {
      const metric = pack.portfolioMetrics.models.find(m => m.experiment_id === id)!;
      const exp = makeExperimentDetail(RUN_ID,id,metric.variant_id);
      exp.configuration.evaluation_dates = {feature_start:scope.feature_start, feature_end:scope.feature_end,
        target_start:scope.target_start, target_end:scope.target_end};
      return {...exp, comparison_id};
    }),
    getAllUnifiedEquityCurves: vi.fn().mockResolvedValue(points),
  });
  const mount = () => render(<StrictMode><Platform client={client} /></StrictMode>);
  return { client, pack, points, mount, user: userEvent.setup() };
}

it("lands on the investor overview, changes real ranges without refetching and preserves missing fields", async () => {
  const { client, mount, user } = setup();
  const prices = makeHistoricalPrices();
  prices.rows.splice(1,0,{...prices.rows[0]!,date:"2026-09-14",close:"215.00"});
  vi.mocked(client.getHistoricalPrices).mockResolvedValue({...prices,total:3});
  mount();
  expect(await screen.findByText("213.58")).toBeVisible();
  expect(screen.getByText(/-1.42 .*0.66%/)).toBeVisible();
  expect(screen.getByText("500,000")).toBeVisible();
  expect(screen.getAllByText("Unavailable")).toHaveLength(2);
  expect(screen.queryByLabelText("Analysis run")).toBeNull();
  expect(screen.getByRole("link",{name:/Research Dashboard/})).toHaveAttribute("href","/research");
  expect(screen.getByTestId("plotly-chart").dataset.plotData).not.toContain("2021-09-16");
  await user.click(screen.getByRole("button",{name:"All"}));
  expect(screen.getByTestId("plotly-chart").dataset.plotData).toContain("2021-09-16");
  for (const name of ["1M","3M","6M","1Y"]) {
    await user.click(screen.getByRole("button",{name}));
    expect(screen.getByText("2 sessions")).toBeVisible();
  }
  await user.click(screen.getByRole("link",{name:"AI Predictions"}));
  expect(await screen.findByText("Historical accuracy")).toBeVisible();
  expect(client.getHistoricalPrices).toHaveBeenCalledTimes(1);
  expect(client.getSelectedPrediction).toHaveBeenCalledTimes(1);
  expect(client.listUnifiedComparisons).not.toHaveBeenCalled();
});

it("opens research directly and on remount with its own navigation", async () => {
  const {mount} = setup("/research");
  for (let i=0;i<2;i++) {
    const view = mount();
    expect(await screen.findByRole("heading",{name:/PAISA — Predictive/})).toBeVisible();
    expect(screen.getByRole("link",{name:/Investor platform/})).toHaveAttribute("href","/");
    expect(screen.queryByRole("navigation",{name:"Investor sections"})).toBeNull();
    view.unmount();
  }
});

it("keeps non-increase, estimated probability, historical reliability and attribution distinct", async () => {
  const {mount} = setup("/#predictions");
  mount();
  expect(await screen.findByText(/at or below/)).toBeVisible();
  for (const text of [/60.00% model probability/, /Stale forecast/, /Expected Gradients/, /Raised 2 pp/,
    /Lowered 12 pp/, /Relative strength index/, "45.00%", "55.00%", "50.00%"]) {
    expect(screen.getByText(text)).toBeVisible();
  }
  expect(screen.getByText(/full input window/)).toBeVisible();
  expect(screen.getByText(/matched or beat/)).toBeVisible();
  expect(document.body).not.toHaveTextContent(/\bSHAP\b|will decrease|buy recommendation/i);
});

it("shows upward Tree SHAP evidence and withholds past or unverified forecasts", async () => {
  const { client, mount, user } = setup("/#predictions");
  const next = nextSession();
  next.selected_model.variant_id = "M-001";
  next.selected_model.registered_model_id = "registered-m-001";
  next.selected_model.algorithm = "random_forest";
  next.prediction = { ...next.prediction, predicted_class: 1, predicted_direction: "up",
    class_probabilities: { up: 0.6, down: 0.4 } };
  next.local_explanation = { ...next.local_explanation!, explainer_method: "Tree SHAP",
    probability_up: 0.6, expected_value: 0.7 };
  client.getSelectedPrediction.mockResolvedValueOnce({ ...next, mode: "evaluated_past_session" })
    .mockResolvedValueOnce({ ...next, data_provider: "synthetic" }).mockResolvedValue(next);
  mount();
  for (let i = 0; i < 2; i++) {
    const state = await screen.findByText("Next-session forecast currently unavailable.");
    expect(screen.queryByText(/model probability/)).toBeNull();
    await user.click(within(state.closest("section")!).getByRole("button", { name: "Retry" }));
  }
  expect(await screen.findByText(/close above/)).toBeVisible();
  expect(screen.getByText(/Tree SHAP/)).toBeVisible();
});

it("keeps a valid forecast on explanation retry and rejects a different explanation pack", async () => {
  const {client,mount,user} = setup("/#predictions");
  const next = nextSession();
  client.getSelectedPrediction.mockResolvedValueOnce({...next,local_explanation:null})
    .mockResolvedValueOnce({...next,forecast_id:"other-pack"});
  mount();
  await screen.findByText("Forecast explanation currently unavailable.");
  await user.click(screen.getByRole("button",{name:"Retry"}));
  expect(await screen.findByText("Forecast explanation currently unavailable.")).toBeVisible();
  expect(screen.getByText(/60.00% model probability/)).toBeVisible();
  await user.click(screen.getByRole("button",{name:"Retry"}));
  expect(await screen.findByText(/Expected Gradients/)).toBeVisible();
});

it("renders all six portfolios and both benchmarks, including losses and signed returns", async () => {
  const {mount,user} = setup("/#performance");
  mount();
  const table = within(await screen.findByRole("table"));
  for (const model of Object.values(names)) expect(table.getByText(model)).toBeVisible();
  for (const value of ["Cash only","Controlled buy-and-hold","PKR -701.76","+5.99%","-3.89%","PKR 105,987.04"]) {
    expect(table.getByText(value)).toBeVisible();
  }
  expect(await screen.findByTestId("plotly-chart")).toHaveAttribute("data-trace-count","8");
  await user.click(screen.getByRole("button",{name:"M-006"}));
  expect(JSON.parse(screen.getByTestId("plotly-chart").dataset.plotData!)[5].visible).toBe(false);
});

it("withholds incompatible comparisons and independently rejects a mismatched curve", async () => {
  const {client,pack,points,mount,user} = setup("/#performance");
  client.getUnifiedComparisonData.mockResolvedValueOnce({...pack,summary:{...pack.summary,comparison_id:"other"}});
  points[0]!.portfolio_id = "another-portfolio";
  mount();
  await screen.findByText(/Historical performance currently unavailable/);
  expect(screen.queryByRole("table")).toBeNull();
  await user.click(screen.getByRole("button",{name:"Retry"}));
  expect(await screen.findByText(/Portfolio history currently unavailable/)).toBeVisible();
  expect(screen.getByRole("table")).toBeVisible();
});

it("accepts a reconstructed signed historical residual only on dated requests", () => {
  const next = nextSession();
  const local = {
    ...next.local_explanation!,
    source_pack_run_id: "XAI-20260101-010101-OGDC-lstm-v1",
    explanation_run_id: "XAI-20260101-010101-OGDC-lstm-v1",
    expected_value: 0.49999, additivity_error: -0.00001,
  };
  const past = { ...next, mode: "evaluated_past_session", forecast_id: null, local_explanation: local,
    actual_outcome: { actual_class: 0, actual_direction: "down", prediction_correct: true } };
  expect(evaluatedPredictionSchema.safeParse(past).success).toBe(true);
  expect(selectedPredictionSchema.safeParse({ ...next, local_explanation: local }).success).toBe(false);
  for (const change of [{ additivity_error: 0.00001 }, { additivity_error: -0.1, expected_value: 0.4 },
    { contributions: [] }, { probability_up: 0.9 }, { expected_value: Infinity }]) {
    expect(evaluatedPredictionSchema.safeParse({
      ...past, local_explanation: { ...local, ...change },
    }).success).toBe(false);
  }
});

it("withholds results with a mismatched evaluation window or trading cost", async () => {
  const {client, pack, mount, user} = setup("/#performance");
  const keys = pack.commonDateContract.shared_project_holdout.common_keys;
  const last = keys.pop()!;
  mount();
  await screen.findByText(/Historical performance currently unavailable/);
  keys.push(last);
  const getExperiment = client.getUnifiedExperiment.getMockImplementation()!;
  client.getUnifiedExperiment.mockImplementationOnce(async (id, experiment) => {
    const value = await getExperiment(id, experiment);
    value.configuration.transaction_cost.value += 1;
    return value;
  });
  await user.click(screen.getByRole("button", {name:"Retry"}));
  await screen.findByText(/Historical performance currently unavailable/);
  expect(client.getAllUnifiedEquityCurves).not.toHaveBeenCalled();
  expect(screen.queryByRole("table")).toBeNull();
});

it("replays only a matching evaluated date while the next-session forecast is missing", async () => {
  const {client,pack,mount,user} = setup("/#predictions");
  const key = pack.commonDateContract.shared_project_holdout.common_keys.at(-1)!;
  const next = nextSession();
  client.getSelectedPrediction.mockRejectedValueOnce(new ApiError("missing","http",409)).mockResolvedValue({
    ...next, mode:"evaluated_past_session",comparison_id:pack.detail.comparison_id,
    target_date:key.target_date,feature_date:key.feature_date,selected_model:pack.summary.reported_outcomes.validation_selected_model,
    actual_outcome:{actual_class:key.actual_class,actual_direction:"up",prediction_correct:false},
  });
  mount();
  await user.click(await screen.findByRole("button",{name:/Replay/}));
  expect(await screen.findByText("Incorrect")).toBeVisible();
  expect(screen.getByText("Next-session forecast currently unavailable.")).toBeVisible();
  expect(client.getSelectedPrediction).toHaveBeenLastCalledWith("OGDC",key.target_date,expect.any(AbortSignal));
});

it("counts only scored, linked articles in the dated sample and excludes unsafe links", async () => {
  const {client,mount} = setup("/#news");
  client.getNews.mockResolvedValue({articles:["negative","neutral","positive",null,"positive"].map((label,i) => ({
    article_id:String(i),source_name:"Publisher",title:"Story "+i,published_at:"2026-10-2"+i,
    linked_to_ticker:i!==4,sentiment:label ? {label} : null,url:i ? null : "javascript:alert(0)",
  }))});
  mount();
  expect(await screen.findByText(/3 of 4 displayed articles scored · 20 Oct 2026 – 22 Oct 2026/)).toBeVisible();
  expect(screen.getByText("Neutral · 1")).toBeVisible();
  expect(screen.getByText("Sentiment unavailable")).toBeVisible();
  expect(screen.queryByText("Story 4")).toBeNull();
  expect(screen.queryByRole("link",{name:/Story/})).toBeNull();
});

it("isolates API failures, hides internal errors and retries without fabricating data", async () => {
  const {client,mount,user} = setup();
  const error = new Error("/private/secret NaN Infinity");
  vi.mocked(client.listRuns).mockRejectedValue(error);
  client.getNews.mockRejectedValue(error);
  client.getSelectedPrediction.mockRejectedValueOnce(error);
  mount();
  await screen.findByText(/Check that the PAISA API/);
  expect(document.body).not.toHaveTextContent(/secret|NaN|Infinity|PKR [0-9]|model probability/);
  const card = screen.getByRole("heading",{name:"Next-session forecast"}).closest("section")!;
  await user.click(within(card).getByRole("button",{name:"Retry"}));
  expect(await screen.findByText(/60.00% model probability/)).toBeVisible();
  expect(screen.getByText(/News currently unavailable/)).toBeVisible();
  expect(client.listRuns).toHaveBeenCalledTimes(1);
});
