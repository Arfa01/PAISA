import { ApiError, type PaisaApiClient } from "../api/client";
import type { SelectedPredictionResponse, UnifiedModelVariant, VerticalSliceListItem } from "../api/types";
import { consistentDirection, forecastResponseSchema, realPriceProvider } from "../api/schemas";
import { parsePkrMinorUnits } from "../utils/format";

export const defaultSymbol = "OGDC";
export const companies = new Map([
  [defaultSymbol, { name: "Oil & Gas Development Company Limited", sector: "Oil & Gas Exploration" }],
]);

export const names: Record<UnifiedModelVariant, string> = {
  "M-001": "Baseline Random Forest", "M-002": "Conservative Random Forest",
  "M-003": "Flexible Random Forest", "M-004": "XGBoost",
  "M-005": "LSTM", "M-006": "Regularized LSTM",
};

function check(valid: boolean): asserts valid {
  if (!valid) throw new ApiError("Incompatible evidence", "malformed");
}

// Acquisition modes and providers accepted by paisa.vertical_slice.
const sources = new Map([
  ["verified_legacy_psx_cache", ["psx_dps"]],
  ["live_psx_dps", ["psx_dps"]],
  ["live_pypsx_api", ["pypsx_api"]],
  ["cached_real_fallback", realPriceProvider.options],
]);

export async function discover(client: PaisaApiClient, signal: AbortSignal) {
  const list = await client.listRuns(signal);
  const runs = new Map<string, VerticalSliceListItem>();
  const eligible = list.rows.filter(r => r.status === "PASS" && sources.has(r.source_mode) &&
    /^[A-Z0-9][A-Z0-9._-]{0,15}$/.test(r.symbol));
  eligible.sort((a, b) => b.data_date_range.end.localeCompare(a.data_date_range.end) ||
    b.completed_at.localeCompare(a.completed_at));
  for (const run of eligible) {
    if (!runs.has(run.symbol)) runs.set(run.symbol, run);
  }
  return runs;
}

export async function market(client: PaisaApiClient, signal: AbortSignal, run: VerticalSliceListItem) {
  const history = await client.getHistoricalPrices(run.run_id, signal, run.symbol);
  const provider = history.rows[0]?.source;
  const rows = history.rows;
  check(history.run_id === run.run_id && history.ticker === run.symbol &&
    history.source_mode === run.source_mode && history.data_date_range.start === run.data_date_range.start &&
    history.data_date_range.end === run.data_date_range.end && rows.every((row, i) =>
      row.source === provider && sources.get(run.source_mode)?.includes(row.source) &&
      (!i || rows[i - 1]!.date < row.date)));
  return history.rows.length ? history : null;
}

export function validateDirection(data: SelectedPredictionResponse, symbol: string) {
  const { prediction: p, selected_model: model } = data;
  check(data.ticker === symbol && data.verification_status === "PASS" &&
    Object.hasOwn(names, model.variant_id) && !!model.registered_model_id &&
    !!data.comparison_id && realPriceProvider.safeParse(data.data_provider).success &&
    p.target === "next_trading_day_direction" && data.feature_date < data.target_date &&
    consistentDirection(data));
}

export async function forecast(client: PaisaApiClient, signal: AbortSignal, symbol: string) {
  const data = forecastResponseSchema.parse(await client.getSelectedPrediction(symbol, undefined, signal));
  validateDirection(data, symbol);
  const id = data.comparison_id;
  const [summary, sources] = await Promise.all([
    client.getUnifiedSummary(id, signal), client.getUnifiedSources(id, signal),
  ]);
  const winner = summary.reported_outcomes.validation_selected_model;
  const model = data.selected_model;
  const role = model.algorithm === "lstm" ? "lstm" : "baseline_training";
  check(summary.comparison_id === id && sources.comparison_id === id &&
    summary.symbol === data.ticker && sources.symbol === data.ticker &&
    winner.variant_id === model.variant_id && winner.registered_model_id === model.registered_model_id &&
    sources.sources.find(s => s.role === role)?.run_id === model.training_run_id);
  return data;
}

export async function comparison(client: PaisaApiClient, signal: AbortSignal, symbol: string) {
  const inventory = await client.listUnifiedComparisons(signal);
  const ids = inventory.rows.filter(r => r.symbol === symbol && r.status === "PASS").map(r => r.comparison_id);
  const id = inventory.default_comparison_id && ids.includes(inventory.default_comparison_id)
    ? inventory.default_comparison_id : ids.sort().at(-1);
  if (!id) return null;
  const data = await client.getUnifiedComparisonData(id, signal);
  const { detail, portfolioMetrics, predictionMetrics, summary } = data;
  check(detail.symbol === symbol && summary.symbol === symbol);
  const period = data.commonDateContract.shared_project_holdout;
  const keys = period.common_keys;
  check(keys[0]?.feature_date === period.feature_start && keys[0]?.target_date === period.target_start &&
    keys.at(-1)?.feature_date === period.feature_end && keys.at(-1)?.target_date === period.target_end &&
    keys.every((k, i) => k.feature_date < k.target_date &&
      (i === 0 || keys[i - 1]!.target_date <= k.feature_date)));
  const outcomes = summary.reported_outcomes;
  const selected = outcomes.validation_selected_model;
  const best = outcomes.best_simulated_model_portfolio;
  const lowestDrawdown = outcomes.lowest_drawdown_model_portfolio;
  for (const outcome of [best, lowestDrawdown]) {
    check(portfolioMetrics.models.some(m => m.variant_id === outcome.variant_id &&
      m.registered_model_id === outcome.registered_model_id && m.portfolio_id === outcome.portfolio_id &&
      m.total_return === outcome.total_return && m.maximum_drawdown === outcome.maximum_drawdown &&
      m.ending_equity === outcome.ending_equity));
  }
  const capital = portfolioMetrics.models[0]?.initial_equity;
  check(Object.values(data).every(part => part.comparison_id === id) &&
    detail.models.some(m => m.variant_id === selected.variant_id && m.registered_model_id === selected.registered_model_id) &&
    [...portfolioMetrics.models, ...portfolioMetrics.benchmarks].every(row =>
      row.initial_equity === capital && parsePkrMinorUnits(row.ending_equity) !== null) &&
    [...predictionMetrics.models, ...predictionMetrics.reference_baselines].every(m => m.row_count === period.common_count));

  // All six strategies must use the same window, capital and trading rules.
  const configs = await Promise.all(portfolioMetrics.models.map(async row => {
    const experiment = await client.getUnifiedExperiment(id, row.experiment_id, signal);
    const c = experiment.configuration;
    check(experiment.comparison_id === id && experiment.variant_id === row.variant_id &&
      c.experiment_id === row.experiment_id && c.model_id === row.registered_model_id && c.portfolio_id === row.portfolio_id &&
      c.initial_cash === capital && c.symbol === detail.symbol &&
      c.evaluation_dates.feature_start === period.feature_start && c.evaluation_dates.feature_end === period.feature_end &&
      c.evaluation_dates.target_start === period.target_start && c.evaluation_dates.target_end === period.target_end);
    return c;
  }));
  const config = configs[0];
  check(!!config && parsePkrMinorUnits(config.initial_cash) !== null && new Set(configs.map(c => JSON.stringify([
    c.thresholds, c.maximum_allocation, c.transaction_cost, c.execution_policy, c.evaluation_dates,
  ]))).size === 1);
  return { ...data, config };
}

export type Comparison = NonNullable<Awaited<ReturnType<typeof comparison>>>;

export async function series(client: PaisaApiClient, data: Comparison, signal: AbortSignal) {
  const rows = await client.getAllUnifiedEquityCurves(data.detail.comparison_id, signal);
  if (!rows.length) return null;
  const scope = data.commonDateContract.shared_project_holdout;
  const dates = [scope.feature_start, ...scope.common_keys.map(key => key.target_date)];
  const groups = [...data.portfolioMetrics.models, ...data.portfolioMetrics.benchmarks].map(metric => {
    const model = "variant_id" in metric ? metric.variant_id : null;
    const id = "benchmark_id" in metric ? metric.benchmark_id.toUpperCase() : metric.variant_id;
    const portfolio = "portfolio_id" in metric ? metric.portfolio_id : metric.benchmark_id;
    const points = rows.filter(r => r.series_id === id);
    check(points.length === dates.length && points.every((r, i) =>
      r.date === dates[i] && r.model_id === model && r.portfolio_id === portfolio &&
      r.portfolio_type === (model ? "model" : portfolio.replaceAll("-", "_")) &&
      parsePkrMinorUnits(r.total_equity) !== null) &&
      points[0]?.total_equity === metric.initial_equity && points.at(-1)?.total_equity === metric.ending_equity);
    return { id, points };
  });
  check(rows.length === dates.length * groups.length);
  return groups;
}
