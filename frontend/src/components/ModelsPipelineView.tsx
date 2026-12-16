import type { CoreRunData, UnifiedComparisonData } from "../api/types";
import { ModelComparisonView } from "./ModelComparisonView";
import { formatPercent } from "../utils/format";

export function ModelsPipelineView({ data, unified }: {
  data: CoreRunData;
  unified: UnifiedComparisonData | null;
}) {
  const winner = unified?.summary.reported_outcomes.validation_selected_model.variant_id
    ?? data.summary.best_validation_prediction_model.model_id;
  const score = unified
    ? unified.predictionMetrics.models.find(row => row.competitor_id === winner)?.balanced_accuracy
    : data.models.rows.find(row => row.model_id === winner)?.test_balanced_accuracy;
  const baseline = unified?.predictionMetrics.reference_baselines.find(
    row => row.competitor_id === "previous-direction-baseline",
  )?.balanced_accuracy;
  return (
    <>
      <header className="research-lead">
        <h1>Model scores</h1>
        <div className="research-facts">
          <div><span>Validation selection</span><strong>{winner}</strong></div>
          <div><span>Test balanced accuracy</span><strong>{formatPercent(score)}</strong></div>
          {baseline != null && <div><span>Previous direction</span><strong>{formatPercent(baseline)}</strong></div>}
        </div>
      </header>
      <ModelComparisonView models={data.models} summary={data.summary} unified={unified} />

    </>
  );
}
