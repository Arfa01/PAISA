import type { CoreRunData, UnifiedComparisonData } from "../api/types";
import { ModelComparisonView } from "./ModelComparisonView";
import { UnifiedComparisonResults } from "./UnifiedComparisonView";
import { formatPercent } from "../utils/format";
import { Evidence } from "./Evidence";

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
        <p className="eyebrow">03 / Experiments &amp; evaluation</p>
        <h1>{winner} · {score == null ? "Test score unavailable" : formatPercent(score) + " balanced accuracy on test days"}</h1>
        <p>{baseline != null && <>Repeating the previous direction scored {formatPercent(baseline)}. </>}Balanced accuracy gives equal weight to rising and non-rising days.</p>
      </header>
      <ModelComparisonView models={data.models} summary={data.summary} unified={unified} />
      {unified && <Evidence title="Full six-model report · benchmarks, fees and confusion matrices">
        <UnifiedComparisonResults data={unified} />
      </Evidence>}
    </>
  );
}
