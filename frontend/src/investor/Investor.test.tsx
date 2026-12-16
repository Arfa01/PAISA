import { StrictMode } from "react";
import { flushSync } from "react-dom";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, it, vi } from "vitest";
import { Platform } from "../Platform";
import { ApiError } from "../api/client";
import { forecastResponseSchema, evaluatedPredictionSchema, selectedPredictionSchema } from "../api/schemas";
import { DISCLAIMER, makeExperimentDetail, makeHistoricalPrices, makeMockClient, makeRunList, makeRunListItem, makeUnifiedComparisonData, RUN_ID } from "../test/fixtures";
import { contributions } from "../test/selectedEvidence";
import { forecastStatus } from "../utils/forecastTime";
import { discover, forecast, market, names, validateDirection } from "./data";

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
  const items = contributions();
  return selectedPredictionSchema.parse({
    ticker: "OGDC", mode: "forecast", schema_version: "1.0", verification_status: "PASS",
    comparison_id: "CMP-TEST-OGDC-price-only-01", forecast_id: "FCT-20260202-150000-OGDC", generated_at: "2026-02-02T15:00:00Z",
    estimated_next_session_date: "2026-02-03", forecast_session_label: null, actual_outcome: null,
    staleness: {is_data_stale:true, last_trading_day:"2026-02-05", data_age_trading_days:3, stale_data_warning:null},
    parity_check: {passed:true, max_abs_diff:0, tolerance:1e-5, feature_date:"2026-01-30",
      target_date:"2026-02-02", stored_probability_up:0.4, reproduced_probability_up:0.4},
    data_provider: "pypsx_api", feature_date:"2026-02-02",
    latest_data_date:"2026-02-02", target_date:"2026-02-03",
    selected_model:{variant_id:"M-005",registered_model_id:"M-005-registered",algorithm:"lstm",
      label:"LSTM",selection_scope:"validation",selection_criterion:"balanced_accuracy",training_run_id:"LSTM-TEST-01",trained_at:"2026-02-02T12:00:00Z"},
    prediction:{target:"next_trading_day_direction",predicted_class:0,predicted_direction:"down",
      confidence:0.6,class_probabilities:{up:0.4,down:0.6}},
    evaluation:{validation:split,shared_holdout:split},
    local_explanation:{explanation_run_id:"FCT-20260202-150000-OGDC",source_pack_run_id:"FCT-20260202-150000-OGDC",
      explainer_method:"Expected Gradients (LSTM)",expected_value:0.5, probability_up:0.4,
      additivity_error:0,top_contributions:items.slice(0,8),contributions:items,interpretation_policy:null},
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
  const winner = { ...pack.summary.reported_outcomes.validation_selected_model,
    variant_id: "M-005", registered_model_id: "M-005-registered" };
  const client = Object.assign(makeMockClient(), {
    getSelectedPrediction: vi.fn().mockResolvedValue(nextSession()),
    getUnifiedSources: vi.fn().mockResolvedValue(pack.sources),
    getUnifiedSummary: vi.fn().mockResolvedValue({ ...pack.summary, reported_outcomes: {
      ...pack.summary.reported_outcomes, validation_selected_model: winner,
    }}),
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
  return { client, winner, pack, points, mount, user: userEvent.setup() };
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
  expect(document.querySelector('a[href^="/research"]')).toBeNull();
  expect(screen.getByTestId("plotly-chart").dataset.plotData).not.toContain("2021-09-16");
  await user.click(screen.getByRole("button",{name:"All"}));
  expect(screen.getByTestId("plotly-chart").dataset.plotData).toContain("2021-09-16");
  for (const name of ["1M","3M","6M","1Y"]) {
    await user.click(screen.getByRole("button",{name}));
    expect(screen.getByText("2 sessions")).toBeVisible();
  }
  await user.click(screen.getByRole("link",{name:"AI Outlook"}));
  expect(await screen.findByText("Historical accuracy")).toBeVisible();
  expect(client.getHistoricalPrices).toHaveBeenCalledTimes(1);
  expect(client.getSelectedPrediction).toHaveBeenCalledTimes(1);
  expect(client.listUnifiedComparisons).not.toHaveBeenCalled();
});

it("opens research directly and on remount with its own navigation", async () => {
  const {mount} = setup("/research");
  for (let i=0;i<2;i++) {
    const view = mount();
    expect(await screen.findByRole("heading",{name:/What went into the OGDC study/})).toBeVisible();
    expect(screen.getByRole("link",{name:/Investor platform/})).toHaveAttribute("href","/");
    expect(screen.queryByRole("navigation",{name:"Investor sections"})).toBeNull();
    view.unmount();
  }
});

it("clears the research explanations fragment when navigating away", async () => {
  const { client, mount, user } = setup("/research#explanations");
  Object.assign(client, { listExplanationRuns: vi.fn().mockResolvedValue({ runs: [] }) });
  mount();
  expect(await screen.findByRole("button", { name: /Explainability/, current: "step" })).toBeVisible();
  await user.click(screen.getByRole("button", { name: /01\s*Data/ }));
  expect(window.location.hash).toBe("");
  expect(window.location.pathname).toBe("/research");
});

it("keeps non-increase, estimated probability, historical reliability and attribution distinct", async () => {
  const {mount} = setup("/#predictions");
  mount();
  expect(await screen.findByText(/at or below/)).toBeVisible();
  for (const text of [/60.00% model probability/, /Stale forecast/, /Expected Gradients/, /Raised \+2 pp/,
    /Lowered −12 pp/, /Relative strength index/, "45.00%", "55.00%", "50.00%"]) {
    expect(screen.getByText(text)).toBeVisible();
  }
  expect(screen.getByText(/full input window/)).toBeVisible();
  expect(screen.getByText(/matched or beat/)).toBeVisible();
  expect(document.body).not.toHaveTextContent(/\bSHAP\b|will decrease|buy recommendation/i);
});

it("shows upward Tree SHAP evidence and withholds past or unverified forecasts", async () => {
  const { client, winner, mount, user } = setup("/#predictions");
  const next = nextSession();
  next.selected_model.variant_id = "M-001";
  next.selected_model.registered_model_id = "M-001-registered";
  next.selected_model.algorithm = "random_forest";
  next.selected_model.training_run_id = "TRN-TEST-01";
  Object.assign(winner, next.selected_model);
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
  const {mount,user,pack} = setup("/#performance");
  mount();
  const table = within(await screen.findByRole("table"));
  expect(table.getByRole("columnheader", {name:"Balanced accuracy"})).toBeVisible();
  for (const row of pack.predictionMetrics.models) {
    const name = names[row.competitor_id as keyof typeof names];
    const cell = table.getByText(name);
    expect(cell).toBeVisible();
    const balanced = within(cell.closest("tr")!).getAllByRole("cell")[1];
    expect(balanced).toHaveTextContent(((row.balanced_accuracy ?? 0) * 100).toFixed(2) + "%");
  }
  expect(table.getAllByText("N/A")).toHaveLength(4);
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

it("requires affirmative numerical parity, real providers and matching model lineage", async () => {
  const { client } = setup();
  const next = nextSession();
  const signal = new AbortController().signal;
  const bad = [
    { parity_check: null }, { data_provider: null }, {data_provider:"generated"},
    ...[{passed:false}, {max_abs_diff:0.01}, {max_abs_diff:-1}, {max_abs_diff:Infinity},
      {tolerance:0}, {tolerance:0.1}, {stored_probability_up:0.61}].map(change =>
      ({parity_check:{...next.parity_check,...change}})),
    ...[{training_run_id:null}, {training_run_id:"LSTM-other"}, {algorithm:"xgboost"},
      {registered_model_id:"M-001-other"}, {registered_model_id:"M-005-other"}].map(change =>
      ({selected_model:{...next.selected_model,...change}})),
    {comparison_id:"CMP-different"}, {prediction:{...next.prediction, target:"unsupported"}},
  ];
  for (const mutation of bad) {
    client.getSelectedPrediction.mockResolvedValueOnce({...next,...mutation});
    await expect(forecast(client, signal, "OGDC")).rejects.toThrow();
  }
  await expect(forecast(client, signal, "OGDC")).resolves.toMatchObject({mode:"forecast"});
});

it("reconciles all feature values, ordering, ties and residuals independently of the forecast", async () => {
  const {client, mount} = setup("/#predictions");
  const next = nextSession();
  const local = next.local_explanation!;
  const validResidual = 0.00006196639;
  local.expected_value += validResidual;
  local.additivity_error = validResidual;
  expect(selectedPredictionSchema.safeParse(next).success).toBe(true);
  const full = local.contributions;
  const top = local.top_contributions;
  const invalid = [
    { top_contributions: [{...top[0],shap_value:100}, ...top.slice(1)] },
    { top_contributions: [{...top[0],feature_value:100}, ...top.slice(1)] },
    { top_contributions: top.slice(1) },
    { contributions: full.slice(0, -1) },
    { contributions: [...full.slice(0,-1),full[0]] },
    { contributions: [...full.slice(0,-1),{...full.at(-1),feature_name:"invented"}] },
    { contributions: [...full.slice(0,-1),{...full.at(-1),shap_value:Infinity}] },
    { contributions: full.map(c => c.rank > 17 ? {...c,rank:37-c.rank} : c) },
    { contributions: full.map(c => c.rank < 3 ? {...c,rank:3-c.rank} : c) },
    { additivity_error:0.9 }, { additivity_error:0 }, { expected_value:0.6 },
    { probability_up:0.41, expected_value:0.51 + validResidual },
    { explainer_method:"Tree SHAP" }, { source_pack_run_id:"another-pack" },
  ];
  for (const change of invalid) {
    const response = {...next,local_explanation:{...local,...change}};
    expect(selectedPredictionSchema.safeParse(response).success).toBe(false);
    expect(forecastResponseSchema.parse(response).local_explanation).toBeNull();
  }
  client.getSelectedPrediction.mockResolvedValue({...next,local_explanation:{...local,...invalid[0]}});
  mount();
  expect(await screen.findByText(/60.00% model probability/)).toBeVisible();
  expect(screen.getByText("Forecast explanation currently unavailable.")).toBeVisible();
  expect(screen.queryByText(/Lowered/)).toBeNull();
});

it("separates the Karachi calendar date from weekday lag and forecast generation", () => {
  const next = nextSession();
  next.staleness = {...next.staleness!, is_data_stale:false, data_age_trading_days:0, last_trading_day:next.feature_date};
  expect(forecastStatus(next,new Date("2026-02-02T18:59:59Z"))).toBe("Upcoming estimate");
  expect(forecastStatus(next,new Date("2026-02-02T19:00:00Z"))).toMatch(/unconfirmed/);
  expect(forecastStatus(next,new Date("2026-02-03T19:00:00Z"))).toBe("Historical forecast");
  expect(forecastStatus({...next,generated_at:null},new Date("2026-02-02T18:00:00Z"))).toMatch(/unconfirmed/);
});

it("rejects wrong replay classes, direction, probability, confidence and correctness", () => {
  const next = nextSession();
  const replay = {...next, mode:"evaluated_past_session" as const, forecast_id:null, local_explanation:null,
    actual_outcome:{actual_class:0,actual_direction:"down",prediction_correct:true}} as const;
  const p = next.prediction;
  for (const change of [
    {predicted_direction:"up"}, {predicted_class:1, predicted_direction:"up"},
    {confidence:0.4}, {class_probabilities:{up:0.6,down:0.4}},
    {class_probabilities:{up:0.4,down:0.61}}, {confidence:NaN},
  ] as const) {
    const bad = {...replay, prediction:{...p,...change}};
    expect(evaluatedPredictionSchema.safeParse(bad).success).toBe(false);
    expect(() => validateDirection(bad, "OGDC")).toThrow();
  }
  expect(evaluatedPredictionSchema.safeParse({...replay,
    actual_outcome:{...replay.actual_outcome,prediction_correct:false}}).success).toBe(false);
  const tie = {...p,class_probabilities:{up:0.5,down:0.5},confidence:0.5};
  expect(evaluatedPredictionSchema.safeParse({...replay,prediction:tie}).success).toBe(true);
  expect(evaluatedPredictionSchema.safeParse({...replay,prediction:{...tie,predicted_class:1,predicted_direction:"up"},
    actual_outcome:{...replay.actual_outcome,prediction_correct:false}}).success).toBe(false);
});

it("accepts live pypsx but rejects unsupported modes, mixed providers and reverse dates", async () => {
  const {client} = setup();
  const signal = new AbortController().signal;
  const live = {...makeRunListItem(), source_mode:"live_pypsx_api"};
  const runs = vi.mocked(client.listRuns);
  for (const source_mode of ["unknown", "demo", "generated", ""]) {
    runs.mockResolvedValueOnce(makeRunList([{...live,source_mode}]));
    expect((await discover(client, signal)).size).toBe(0);
  }
  runs.mockResolvedValue(makeRunList([live]));
  expect((await discover(client, signal)).get("OGDC")).toEqual(live);
  const prices = makeHistoricalPrices();
  prices.source_mode = live.source_mode;
  prices.rows.forEach(r => {r.source = "pypsx_api";});
  vi.mocked(client.getHistoricalPrices).mockResolvedValue(prices);
  await expect(market(client, signal, live)).resolves.toEqual(prices);
  prices.rows.reverse();
  await expect(market(client, signal, live)).rejects.toThrow();
  prices.rows.reverse();
  for (const source of ["", "demo", "unknown", "generated", "psx_dps"]) {
    prices.rows[0]!.source = source;
    await expect(market(client, signal, live)).rejects.toThrow();
  }
});

it("labels ingestion separately from publication and never scores a missing label", async () => {
  const {client,mount} = setup("/#news");
  client.getNews.mockResolvedValue({articles:[null, "2026-10-21"].map((published_at,i) => ({
    article_id:String(i),title:"Article "+i,source_name:"Publisher",published_at,
    available_at:"2026-10-23",linked_to_ticker:true,sentiment:null,
  }))});
  mount();
  expect(await screen.findByText(/Publication date unavailable · Available 23 Oct 2026/)).toBeVisible();
  expect(screen.getByText(/Published 21 Oct 2026/)).toBeVisible();
  expect(screen.queryByText(/Published 23 Oct/)).toBeNull();
  expect(screen.getAllByText("Sentiment unavailable")).toHaveLength(2);
});

it("discovers only verified stocks, selects OGDC first and clears prior requests on a switch", async () => {
  const { client, mount, user } = setup();
  const other = makeRunListItem("VSL-TEST-OTHER", "TEST");
  const run = makeRunListItem();
  const failed = { ...other, symbol: "BAD", status: "FAIL" };
  vi.mocked(client.listRuns).mockResolvedValue(makeRunList([
    other, failed, run, { ...run, run_id: "VSL-OLDER", completed_at: "2026-01-01T00:00:00Z" },
  ]));
  vi.mocked(client.getHistoricalPrices).mockImplementation(async (id, _signal, symbol) => ({
    ...makeHistoricalPrices(id), ticker: symbol!,
  }));
  client.getNews.mockImplementationOnce(() => new Promise(() => {}));
  mount();
  await screen.findByRole("meter");
  expect(client.getHistoricalPrices).toHaveBeenCalledWith(RUN_ID, expect.any(AbortSignal), "OGDC");
  const pending = client.getNews.mock.calls[0]![2] as AbortSignal;
  await user.click(screen.getByText("Find a stock"));
  expect(screen.getByText("2 verified stocks")).toBeVisible();
  const search = screen.getByRole("searchbox");
  await user.type(search, "BAD");
  expect(screen.getByText("No supported stocks match.")).toBeVisible();
  await user.clear(search);
  await user.type(search, "tes");
  await user.click(screen.getByRole("button", { name: /TEST/ }));
  expect(pending.aborted).toBe(true);
  expect(await screen.findByRole("heading", { name: /TEST PSX/ })).toBeVisible();
  expect(client.getHistoricalPrices).toHaveBeenLastCalledWith(other.run_id, expect.any(AbortSignal), "TEST");
  expect(client.getNews).toHaveBeenLastCalledWith("TEST", 5, expect.any(AbortSignal));
  expect(client.getSelectedPrediction).toHaveBeenLastCalledWith("TEST", undefined, expect.any(AbortSignal));
  expect(screen.queryByRole("meter")).toBeNull();
  expect(await screen.findByText("Next-session forecast currently unavailable.")).toBeVisible();
  await user.click(screen.getByRole("link", { name: "Performance" }));
  expect(await screen.findByText(/No verified six-model comparison/)).toBeVisible();
  expect(client.getUnifiedComparisonData).not.toHaveBeenCalled();
  expect(screen.queryByRole("table")).toBeNull();
  expect(screen.getByRole("heading", { name: /TEST PSX/ })).toBeVisible();
});

it.each([
  ["/", "AI Outlook"],
  ["/#predictions", "Overview"],
  ["/#news", "AI Outlook"],
  ["/#performance", "Overview"],
])("recovers a 409 once when navigating from %s to %s", async (start, destination) => {
  const { client, mount, user } = setup(start);
  client.getSelectedPrediction.mockRejectedValueOnce(new ApiError("missing", "http", 409));
  mount();
  // Chrome can commit the navigation render between native hashchange listeners.
  // Flush after the router runs, before the failed forecast's listener runs.
  window.addEventListener("hashchange", () => flushSync(() => {}), { once: true });
  if (start === "/#news") await screen.findByText("No linked headlines available.");
  else if (start === "/#performance") await screen.findByRole("table");
  else await screen.findByText("Next-session forecast currently unavailable.");
  expect(client.getSelectedPrediction).toHaveBeenCalledTimes(1);
  await user.click(screen.getByRole("link", { name: destination }));
  expect(await screen.findByRole("meter")).toHaveAttribute("aria-valuenow", "40");
  const other = destination === "Overview" ? "AI Outlook" : "Overview";
  await user.click(screen.getByRole("link", { name: other }));
  expect(await screen.findByRole("link", { name: other, current: "page" })).toBeVisible();
  expect(client.getSelectedPrediction).toHaveBeenCalledTimes(2);
  expect(document.querySelector('a[href^="/research"]')).toBeNull();
});

it.each([0, 0.4, 0.5, 0.536676, 1])("maps upward probability %s to the full gauge", async up => {
  const { client, mount } = setup("/#predictions");
  const next = nextSession();
  next.local_explanation = null;
  next.prediction = {
    ...next.prediction, class_probabilities: {up, down: 1-up}, predicted_class: up >= 0.5 ? 1 : 0,
    predicted_direction: up >= 0.5 ? "up" : "down", confidence: Math.max(up, 1-up),
  };
  client.getSelectedPrediction.mockResolvedValue(next);
  mount();
  const meter = await screen.findByRole("meter", {name: "Higher-close probability"});
  expect(meter).toHaveAttribute("aria-valuenow", String(Number((up * 100).toFixed(4))));
  expect(meter.querySelector("[transform]")).toHaveAttribute("transform", `rotate(${up * 180} 140 124)`);
  expect(screen.getByText("Flat or lower")).toBeVisible();
  if (up === 0.536676) expect(screen.getByText(/Near 50%/)).toBeVisible();
  expect(document.querySelector('a[href^="/research"]')).toBeNull();
});

it("identifies the December 14 estimate as historical on December 15 in Karachi", async () => {
  const { client, mount } = setup("/#predictions");
  const next = nextSession();
  next.feature_date = next.latest_data_date = "2026-12-11";
  next.target_date = next.estimated_next_session_date = "2026-12-14";
  next.generated_at = "2026-12-14T06:33:32Z";
  next.staleness = { ...next.staleness!, last_trading_day: next.feature_date,
    data_age_trading_days: 0, is_data_stale: false };
  client.getSelectedPrediction.mockResolvedValue(next);
  vi.useFakeTimers({ toFake: ["Date"] });
  try {
    vi.setSystemTime(new Date("2026-12-14T19:00:00Z"));
    mount();
    expect(await screen.findByText("Historical forecast")).toBeVisible();
    expect(screen.getByText(/Estimated session · 14 Dec 2026/)).toBeVisible();
    expect(screen.queryByText(/Upcoming/)).toBeNull();
  } finally {
    vi.useRealTimers();
  }
});

it("reports every no-trade leader separately from validation and holdout results", async () => {
  const { pack, mount, points } = setup("/#performance");
  const tied = ["M-001", "M-002", "M-003", "M-004"];
  for (const row of pack.portfolioMetrics.models.filter(m => tied.includes(m.variant_id))) {
    Object.assign(row, { total_return: 0, number_of_trades: 0, ending_equity: row.initial_equity, maximum_drawdown: 0 });
    points.filter(p => p.series_id === row.variant_id).forEach(p => { p.total_equity = row.initial_equity; });
  }
  const results = pack.summary.reported_outcomes;
  for (const outcome of [results.best_simulated_model_portfolio, results.lowest_drawdown_model_portfolio]) {
    Object.assign(outcome, {total_return: 0, maximum_drawdown: 0, ending_equity: "100000.00"});
  }
  mount();
  expect(await screen.findByText(/4 models tied · 0.00%/)).toBeVisible();
  expect(screen.getByText(/M-001, M-002, M-003, M-004 tied/)).toHaveTextContent(/None .* made a trade/);
  expect(screen.getByText("Best holdout balanced accuracy").parentElement).toHaveTextContent("M-006");
  expect(screen.getByText("Selected on validation data").parentElement).toHaveTextContent("M-001");
});
