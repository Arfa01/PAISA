import { useState } from "react";
import type { UnifiedModelPortfolioMetric, UnifiedBenchmarkPortfolioMetric } from "../api/types";
import { formatDate, formatPercent, formatPkr, formatPkrMinorUnits, humanize, parsePkrMinorUnits } from "../utils/format";
import { names, type Comparison, type series } from "./data";
import { Chart, State, type Resource } from "./resource";

const colors = ["#006f61","#335bd1","#ac4c17","#8521a2","#bf315e","#447b9e","#545e6a","#877117"];
type Curves = Resource<NonNullable<Awaited<ReturnType<typeof series>>>>;

function CurvesChart({ curves }: { curves: Curves }) {
  const [hidden, setHidden] = useState<string[]>([]);
  const groups = curves.data;
  if (!groups) return <State resource={curves} name="Portfolio history" empty="No historical balances available." />;
  return <>
    <div className="iv-legend">{groups.map(({ id }, index) =>
      <button key={id} aria-pressed={!hidden.includes(id)}
        disabled={!hidden.includes(id) && hidden.length === groups.length - 1}
        onClick={() => setHidden(hidden.includes(id) ? hidden.filter(item => item !== id) : [...hidden, id])}>
        <i style={{backgroundColor: colors[index]}} />{id.startsWith("M-") ? id : humanize(id.toLowerCase())}
      </button>)}</div>
    <Chart ariaLabel="Simulated portfolio values in PKR" data={groups.map(({id, points}, index) => ({
      type: "scatter", mode: "lines", name: id, visible: !hidden.includes(id),
      x: points.map(r => r.date), y: points.map(r => Number(r.total_equity)),
      line: { color: colors[index], width: 2, dash: id.startsWith("M-") ? "solid" : "dash" },
      hovertemplate: id + " · PKR %{y:,.2f}<extra></extra>",
    }))} />
  </>;
}

function Metrics({ row, pack }: { row: UnifiedModelPortfolioMetric | UnifiedBenchmarkPortfolioMetric; pack: Comparison }) {
  const model = "variant_id" in row ? row.variant_id : null;
  const prediction = pack.predictionMetrics.models.find(m => m.competitor_id === model);
  const net = parsePkrMinorUnits(row.ending_equity)! - parsePkrMinorUnits(row.initial_equity)!;
  return <tr>
    <th scope="row">{"variant_id" in row ? <>{names[row.variant_id]}<small>{row.variant_id}
      {row.variant_id === pack.summary.reported_outcomes.validation_selected_model.variant_id && " · Validation pick"}</small></>
      : row.benchmark_id === "cash-only" ? "Cash only" : "Controlled buy-and-hold"}</th>
    <td data-label="Accuracy">{prediction ? formatPercent(prediction.accuracy) : "N/A"}</td>
    <td data-label="Balanced accuracy">{formatPercent(prediction?.balanced_accuracy)}</td>
    <td data-label="Return" className={row.total_return < 0 ? "loss" : row.total_return > 0 ? "gain" : ""}>
      {row.total_return > 0 ? "+" : ""}{formatPercent(row.total_return)}</td>
    <td data-label="Net gain / loss" className={net < 0 ? "loss" : net > 0 ? "gain" : ""}>{formatPkrMinorUnits(net)}</td>
    <td data-label="Max drawdown">{formatPercent(row.maximum_drawdown)}</td>
    <td data-label="Final value">{formatPkr(row.ending_equity)}</td>
  </tr>;
}

export function Performance({ comparison, curves }: { comparison: Resource<Comparison>; curves: Curves }) {
  const pack = comparison.data;
  if (!pack) return <section className="iv-card"><h2>Performance</h2>
    <State resource={comparison} name="Historical performance" empty="No verified six-model comparison available." /></section>;
  const { config, portfolioMetrics, predictionMetrics } = pack;
  const period = pack.commonDateContract.shared_project_holdout;
  const outcomes = pack.summary.reported_outcomes;
  const best = outcomes.best_simulated_model_portfolio;
  const leaders = portfolioMetrics.models.filter(m => m.total_return === best.total_return);
  const lowest = outcomes.lowest_drawdown_model_portfolio;
  const safest = portfolioMetrics.models.filter(m => m.maximum_drawdown === lowest.maximum_drawdown);
  const holdout = outcomes.best_shared_holdout_balanced_accuracy;
  const cost = config.transaction_cost;
  const policy = config.execution_policy;
  return <>
    <section className="iv-card">
      <h2>Historical performance</h2>
      <p>{formatDate(period.target_start)} – {formatDate(period.target_end)} · {period.common_count} evaluated sessions · {formatPkr(config.initial_cash)} per simulated portfolio</p>
      <div className="iv-highlights">
        <div><small>Selected on validation data</small>{outcomes.validation_selected_model.variant_id} · {names[outcomes.validation_selected_model.variant_id]}</div>
        <div><small>Best holdout balanced accuracy</small>{holdout.variant_id} · {formatPercent(holdout.balanced_accuracy)}</div>
        <div><small>Highest simulated model return</small>{leaders.length > 1 ? leaders.length + " models tied" : best.variant_id} · {formatPercent(best.total_return)}</div>
      </div>
      {leaders.length > 1 && <p>{leaders.map(m => m.variant_id).join(", ")} tied for the highest return.
        {leaders.every(m => m.number_of_trades === 0) && " None of these portfolios made a trade."}</p>}
      <table aria-label={pack.detail.symbol + " model and benchmark results"}>
        <thead><tr><th>Model or benchmark</th><th>Accuracy</th><th>Balanced accuracy</th><th>Return</th><th>Net gain / loss</th><th>Max drawdown</th><th>Final value</th></tr></thead>
        <tbody>{portfolioMetrics.models.map(row => <Metrics key={row.variant_id} row={row} pack={pack} />)}</tbody>
        <tbody>{portfolioMetrics.benchmarks.map(row => <Metrics key={row.benchmark_id} row={row} pack={pack} />)}</tbody>
      </table>
      <p>Smallest model drawdown · {safest.map(m => m.variant_id).join(", ")} ({formatPercent(lowest.maximum_drawdown)}).</p>
      <p>Balanced accuracy gives equal weight to higher closes and flat or lower closes, even when one outcome is more common.</p>
      <p>Simple rules for comparison · Most common direction {formatPercent(predictionMetrics.reference_baselines.find(b => b.competitor_id === "majority-class-baseline")?.accuracy)} · Repeat previous direction {formatPercent(predictionMetrics.reference_baselines.find(b => b.competitor_id === "previous-direction-baseline")?.accuracy)}</p>
      <p>One previously studied period cannot establish a dependable edge. Past simulated returns do not predict future returns.</p>
      <details><summary>How to read these results</summary>
        <p>Accuracy counts correct direction predictions. Return measures the portfolio’s gain or loss under the historical rules. Maximum drawdown measures the largest decline from an earlier peak.</p>
        <p>The validation pick was chosen before this comparison. Other models can lead on returns or drawdown.</p>
        <small>Comparison · {pack.detail.comparison_id}</small>
      </details>
    </section>
    <section className="iv-card">
      <h2>Simulated portfolio values</h2>
      <p>Each portfolio starts independently. Select a series to hide or show it. Dashed lines show benchmarks.</p>
      <CurvesChart curves={curves} />
      <p>Trading cost · {cost.type === "proportional_bps" ? formatPercent(cost.value / 10000) + " per trade" : humanize(cost.type) + " " + cost.value} · Maximum allocation {formatPercent(config.maximum_allocation)} · Slippage {policy.slippage_bps} basis points</p>
      <details><summary>Historical trading rules</summary>
        <p>Simulated buy threshold ≥ {formatPercent(config.thresholds.buy_probability_up_gte)} upward score. Simulated sell threshold ≤ {formatPercent(config.thresholds.sell_probability_up_lte)}.</p>
        <p>Signal · {humanize(policy.signal_timing)}. Execution · {humanize(policy.execution_session)} at {humanize(policy.reference_price_field)}. Valuation · {humanize(policy.valuation_price_field)}.</p>
      </details>
    </section>
  </>;
}
