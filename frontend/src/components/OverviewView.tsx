import type { CoreRunData, UnifiedComparisonData } from "../api/types";
import { formatDate, formatInteger, formatNumber, formatPercent, formatPkr, humanize } from "../utils/format";
import { Evidence } from "./Evidence";

interface RunProps {
  matching?: boolean;
  data: CoreRunData;
  unified?: UnifiedComparisonData | null;
}

export function OverviewView({ data, unified, matching }: RunProps) {
  const { detail, summary } = data;
  const period = detail.data_date_range;
  const test = unified?.commonDateContract.shared_project_holdout ?? detail.evaluation_dates;
  const winner = unified?.summary.reported_outcomes.validation_selected_model.variant_id
    ?? summary.best_validation_prediction_model.model_id;
  const comparedModelIds = unified?.detail.models.map(model => model.variant_id) ?? detail.model_variants;
  return (
    <>
      <header className="research-lead">
        <p className="eyebrow">01 / Data &amp; features</p>
        <h1>What went into the {detail.symbol} study?</h1>
        <p>Each model predicts whether the next session will close above the current close.</p>
        <div className="research-facts">
          <div><span>Price history</span><strong>{formatDate(period.start)} – {formatDate(period.end)}</strong></div>
          <div><span>Data source</span><strong>{humanize(summary.training_data.provider)}</strong></div>
          {matching ? <div role="status"><span>Models</span><strong>Checking matching results…</strong></div> : <>
          <div><span>Models compared</span><strong>{comparedModelIds.length}</strong></div>
          <div><span>Selected on validation</span><strong>{winner}</strong></div>
          </>}
        </div>
      </header>
      {summary.warnings.length > 0 && <p className="scope-note">{summary.warnings.join(" ")}</p>}
      <details className="research-evidence"><summary>Run identifiers and limitations</summary>
        <dl className="metadata-grid">
          <div><dt>Analysis run</dt><dd className="identifier">{detail.run_id}</dd></div>
          <div><dt>Completed</dt><dd>{formatDate(summary.completed_at)}</dd></div>
          <div><dt>Data source mode</dt><dd>{humanize(detail.source_mode)}</dd></div>
          <div><dt>Test feature dates</dt><dd>{formatDate(test.feature_start)} – {formatDate(test.feature_end)}</dd></div>
          <div><dt>Test target dates</dt><dd>{formatDate(test.target_start)} – {formatDate(test.target_end)}</dd></div>
          {unified && <div><dt>Comparison</dt><dd className="identifier">{unified.detail.comparison_id}</dd></div>}
        </dl>
        <p>{summary.target_interpretation}</p>
        <p>{summary.selection_policy}</p>
        {summary.limitations.map(item => <p key={item}>{item}</p>)}
      </details>
    </>
  );
}

export function TrainingView({ data, unified }: RunProps) {
  const { detail, summary } = data;
  const split = data.models.rows[0];
  const validation = unified?.commonDateContract.validation;
  const test = unified?.commonDateContract.shared_project_holdout;
  const rows = unified?.detail.models ?? data.models.rows.map(row => ({ ...row, variant_id: row.model_id }));
  const winner = unified?.summary.reported_outcomes.validation_selected_model;
  const chosen = winner?.variant_id ?? summary.best_validation_prediction_model.model_id;
  return (
    <>
      <header className="research-lead">
        <p className="eyebrow">02 / Model training</p>
        <h1>{chosen} was selected before testing</h1>
        <p>Models learn from earlier sessions. Validation selects one model. The later test period measures how well it generalizes.</p>
        <div className="research-facts">
          <div><span>01 · Training (baseline)</span><strong>{formatInteger(split?.train_count)} observations</strong></div>
          <div><span>02 · Validation</span><strong>{formatInteger(validation?.common_count ?? split?.validation_count)} observations</strong>
            {validation && <small>{formatDate(validation.target_start)} – {formatDate(validation.target_end)}</small>}</div>
          <div><span>03 · Held-out test</span><strong>{formatInteger(test?.common_count ?? split?.test_count)} observations</strong>
            <small>{formatDate((test ?? detail.evaluation_dates).target_start)} – {formatDate((test ?? detail.evaluation_dates).target_end)}</small></div>
        </div>
      </header>
      <section className="panel">
        <h2>Model candidates</h2>
        <p>{winner?.criterion ?? summary.selection_policy}</p>
        <div className="candidate-grid">
          {rows.map(row => <div key={row.variant_id} className={row.variant_id === chosen ? "chosen" : ""}>
            <strong>{row.variant_id}</strong> {humanize(row.algorithm)}
            {row.variant_id === chosen && <small>Selected</small>}
          </div>)}
        </div>
      </section>
      <Evidence title="Training references and registered models">
        <p>Baseline training run · {detail.model_training_run_id}</p>
        <p>Feature dates · {formatDate(summary.training_data.actual_feature_start)} – {formatDate(summary.training_data.actual_feature_end)}</p>
        {rows.map(row => <p key={row.variant_id}>{row.variant_id} · {row.registered_model_id}</p>)}
      </Evidence>
    </>
  );
}

export function SimulationRules({ data }: RunProps) {
  const assumptions = data.detail.shared_experiment_assumptions;
  return (
      <section className="panel" aria-labelledby="assumptions-title">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Controlled simulation</p>
            <h2 id="assumptions-title">Shared experiment assumptions</h2>
          </div>
        </div>
        <p>{data.summary.portfolio_return_interpretation}</p>
        <dl className="metadata-grid assumptions-grid">
          <div>
            <dt>Initial cash per portfolio</dt>
            <dd>{formatPkr(assumptions.initial_cash_pkr)}</dd>
          </div>
          <div>
            <dt>Buy threshold</dt>
            <dd>Probability up ≥ {formatPercent(assumptions.buy_probability_up_gte)}</dd>
          </div>
          <div>
            <dt>Sell threshold</dt>
            <dd>Probability up ≤ {formatPercent(assumptions.sell_probability_up_lte)}</dd>
          </div>
          <div>
            <dt>Maximum allocation</dt>
            <dd>{formatPercent(assumptions.maximum_allocation)}</dd>
          </div>
          <div>
            <dt>Position and quantity</dt>
            <dd>
              {assumptions.long_only ? "Long only" : "Not long only"};{" "}
              {assumptions.whole_shares ? "whole shares" : "fractional shares"}
            </dd>
          </div>
          <div>
            <dt>Transaction cost</dt>
            <dd>{formatNumber(assumptions.transaction_cost_bps, 0)} bps</dd>
          </div>
          <div>
            <dt>Slippage</dt>
            <dd>{formatNumber(assumptions.slippage_bps, 0)} bps</dd>
          </div>
          <div>
            <dt>Signal timing</dt>
            <dd>{humanize(assumptions.signal_timing)}</dd>
          </div>
          <div>
            <dt>Execution</dt>
            <dd>{humanize(assumptions.execution)}</dd>
          </div>
          <div>
            <dt>Valuation</dt>
            <dd>{humanize(assumptions.valuation)}</dd>
          </div>
          <div>
            <dt>Ending position</dt>
            <dd>{humanize(assumptions.ending_position)}</dd>
          </div>
        </dl>
      </section>
  );
}
