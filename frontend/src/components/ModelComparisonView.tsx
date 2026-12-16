import type { Data } from "plotly.js";

import type {
  ModelMetricRow,
  ModelsResponse,
  UnifiedComparisonData,
  VerticalSliceSummaryResponse,
} from "../api/types";
import { formatDate, formatInteger, formatPercent, humanize } from "../utils/format";
import { Evidence } from "./Evidence";
import { Plot } from "./Plot";

export interface ModelComparisonViewProps {
  models: ModelsResponse;
  summary: VerticalSliceSummaryResponse;
  unified?: UnifiedComparisonData | null;
}

interface ComparisonModelRow {
  model_id: string;
  registered_model_id: string;
  algorithm: string;
  validation_balanced_accuracy: number | null;
  validation_f1: number;
  test_accuracy: number;
  test_balanced_accuracy: number | null;
  test_f1: number;
}

type MetricAccessor = (row: ComparisonModelRow) => number | null;

function metricPoints(rows: ComparisonModelRow[], getValue: MetricAccessor) {
  return rows.flatMap((row) => {
    const value = getValue(row);
    return typeof value === "number" && Number.isFinite(value)
      ? [{ modelId: row.model_id, value }]
      : [];
  });
}

function metricTrace(
  rows: ComparisonModelRow[],
  name: string,
  color: string,
  getValue: MetricAccessor,
): Data {
  const points = metricPoints(rows, getValue);
  return {
    type: "bar",
    name,
    x: points.map((point) => point.modelId),
    y: points.map((point) => point.value),
    marker: { color },
    text: points.map((point) => formatPercent(point.value)),
    textposition: "auto",
    hovertemplate: `%{x}<br>${name}: %{y:.2%}<extra></extra>`,
  };
}

function unifiedModelRows(unified: UnifiedComparisonData): ComparisonModelRow[] {
  const validationById = new Map(
    unified.validationMetrics.models.map((row) => [row.competitor_id, row]),
  );
  const holdoutById = new Map(
    unified.predictionMetrics.models.map((row) => [row.competitor_id, row]),
  );
  return unified.detail.models.flatMap((identity) => {
    const validation = validationById.get(identity.variant_id);
    const holdout = holdoutById.get(identity.variant_id);
    if (!validation || !holdout) return [];
    return [
      {
        model_id: identity.variant_id,
        registered_model_id: identity.registered_model_id,
        algorithm: identity.algorithm,
        validation_balanced_accuracy: validation.balanced_accuracy,
        validation_f1: validation.f1,
        test_accuracy: holdout.accuracy,
        test_balanced_accuracy: holdout.balanced_accuracy,
        test_f1: holdout.f1,
      },
    ];
  });
}

export function ModelComparisonView({
  models,
  summary,
  unified = null,
}: ModelComparisonViewProps) {
  const rows: ComparisonModelRow[] = unified
    ? unifiedModelRows(unified)
    : models.rows.map((row: ModelMetricRow) => ({
        model_id: row.model_id,
        registered_model_id: row.registered_model_id,
        algorithm: row.algorithm,
        validation_balanced_accuracy: row.validation_balanced_accuracy,
        validation_f1: row.validation_f1,
        test_accuracy: row.test_accuracy,
        test_balanced_accuracy: row.test_balanced_accuracy,
        test_f1: row.test_f1,
      }));

  const selectedId = unified?.summary.reported_outcomes.validation_selected_model.variant_id
    ?? summary.best_validation_prediction_model.model_id;

  const validationData: Data[] = [
    metricTrace(
      rows,
      "Balanced accuracy",
      "#285b8f",
      (row) => row.validation_balanced_accuracy,
    ),
    metricTrace(
      rows,
      "F1 score",
      "#2f8877",
      (row) => row.validation_f1,
    ),
  ];
  const testData: Data[] = [
    metricTrace(
      rows,
      "Balanced accuracy",
      "#7c5cbf",
      (row) => row.test_balanced_accuracy,
    ),
    metricTrace(rows, "F1 score", "#c2762b", (row) => row.test_f1),
  ];

  const validationScope = unified?.commonDateContract.validation ?? null;
  const holdoutScope = unified?.commonDateContract.shared_project_holdout ?? null;

  return (
    <section aria-labelledby="model-comparison-title" className="view-section">
      <h2 id="model-comparison-title" className="sr-only">Model comparison</h2>
      {unified && validationScope && holdoutScope ? (
        <p className="supporting-copy" aria-label="Comparison run and common date windows">
          <strong>Source run:</strong>{" "}
          <span className="identifier">{unified.detail.comparison_id}</span> ·{" "}
          <strong>Validation:</strong>{" "}
          {formatInteger(validationScope.common_count)} common days (
          {formatDate(validationScope.target_start)} –{" "}
          {formatDate(validationScope.target_end)}) ·{" "}
          <strong>Shared project holdout:</strong>{" "}
          {formatInteger(holdoutScope.common_count)} common days (
          {formatDate(holdoutScope.target_start)} –{" "}
          {formatDate(holdoutScope.target_end)}).
        </p>
      ) : (
        <p className="supporting-copy" aria-label="Run and evaluation window">
          <strong>Source run:</strong>{" "}
          <span className="identifier">{summary.run_id}</span> ·{" "}
          <strong>Test target window:</strong>{" "}
          {formatDate(summary.evaluation_dates.target_start)} –{" "}
          {formatDate(summary.evaluation_dates.target_end)}.
        </p>
      )}

      {rows.length === 0 ? (
        <div className="state-panel state-panel--empty" role="status">
          No model results are available for this run.
        </div>
      ) : (
        <>
          <div className="table-wrap">
            <table>
              <caption className="sr-only">
                Validation and test prediction metrics by model
              </caption>
              <thead>
                <tr>
                  <th scope="col">Model ID</th>
                  <th scope="col">Algorithm</th>
                  <th scope="col">Validation balanced accuracy</th>
                  <th scope="col">Validation F1</th>
                  <th scope="col">
                    {unified ? "Holdout accuracy" : "Test accuracy"}
                  </th>
                  <th scope="col">
                    {unified ? "Holdout balanced accuracy" : "Test balanced accuracy"}
                  </th>
                  <th scope="col">{unified ? "Holdout F1" : "Test F1"}</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.registered_model_id}>
                    <th scope="row">
                      <span className="table-primary">{row.model_id}</span>
                      {row.model_id === selectedId ? (
                        <span className="status-tag">Validation selected</span>
                      ) : null}
                    </th>
                    <td>{humanize(row.algorithm)}</td>
                    <td>{formatPercent(row.validation_balanced_accuracy)}</td>
                    <td>{formatPercent(row.validation_f1)}</td>
                    <td>{formatPercent(row.test_accuracy)}</td>
                    <td>{formatPercent(row.test_balanced_accuracy)}</td>
                    <td>{formatPercent(row.test_f1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <Evidence title="Compare accuracy and F1 in charts">
          <div className="chart-grid">
            <Plot
              ariaLabel="Grouped bar chart comparing validation balanced accuracy and validation F1 for every model."
              data={validationData}
              layout={{
                barmode: "group",
                title: { text: "Validation prediction metrics" },
                xaxis: { title: { text: "Model" }, type: "category" },
                yaxis: {
                  range: [0, 1],
                  tickformat: ".0%",
                  title: { text: "Score" },
                },
              }}
            />
            <Plot
              ariaLabel="Grouped bar chart comparing test balanced accuracy and test F1 for every model."
              data={testData}
              layout={{
                barmode: "group",
                title: {
                  text: unified
                    ? "Shared project holdout prediction metrics"
                    : "Held-out test prediction metrics",
                },
                xaxis: { title: { text: "Model" }, type: "category" },
                yaxis: {
                  range: [0, 1],
                  tickformat: ".0%",
                  title: { text: "Score" },
                },
              }}
            />
          </div>
          </Evidence>
        </>
      )}
    </section>
  );
}
