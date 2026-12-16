import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { PaisaApiClient } from "../api/client";
import type { SelectedLocalExplanation, SelectedPredictionResponse } from "../api/types";
import { selectedPredictionSchema } from "../api/schemas";
import { DISCLAIMER, makeMockClient } from "../test/fixtures";
import { contributions } from "../test/selectedEvidence";
import { FactorChart } from "./FactorChart";
import { Prediction } from "./Prediction";

function makeExplanation(overrides: Partial<SelectedLocalExplanation> = {}): SelectedLocalExplanation {
  const items = contributions();
  return {
    explanation_run_id: "FCT-20260202-150000-OGDC",
    source_pack_run_id: "FCT-20260202-150000-OGDC",
    explainer_method: "Expected Gradients (LSTM)",
    expected_value: 0.5,
    probability_up: 0.4,
    additivity_error: 0,
    top_contributions: items.slice(0, 8),
    contributions: items,
    interpretation_policy: null,
    ...overrides,
  };
}

function makeForecast(overrides: Partial<SelectedPredictionResponse> = {}): SelectedPredictionResponse {
  const split = {
    row_count: 20,
    balanced_accuracy: 0.48,
    accuracy: 0.45,
    f1: null,
    matthews_corrcoef: null,
    target_start: "2026-01-01",
    target_end: "2026-02-01",
    baselines: {
      "majority-class-baseline": { accuracy: 0.55, balanced_accuracy: null, f1: null },
      "previous-direction-baseline": { accuracy: 0.5, balanced_accuracy: null, f1: null },
    },
  };
  return selectedPredictionSchema.parse({
    ticker: "OGDC",
    mode: "forecast",
    schema_version: "1.0",
    verification_status: "PASS",
    comparison_id: "CMP-TEST-OGDC-price-only-01",
    forecast_id: "FCT-20260202-150000-OGDC",
    generated_at: "2026-02-02T15:00:00Z",
    estimated_next_session_date: "2026-02-03",
    forecast_session_label: null,
    actual_outcome: null,
    staleness: {
      is_data_stale: false,
      last_trading_day: "2026-02-02",
      data_age_trading_days: 0,
      stale_data_warning: null,
    },
    parity_check: {
      passed: true,
      max_abs_diff: 0,
      tolerance: 1e-5,
      feature_date: "2026-01-30",
      target_date: "2026-02-02",
      stored_probability_up: 0.4,
      reproduced_probability_up: 0.4,
    },
    data_provider: "pypsx_api",
    feature_date: "2026-02-02",
    latest_data_date: "2026-02-02",
    target_date: "2026-02-03",
    selected_model: {
      variant_id: "M-005",
      registered_model_id: "M-005-registered",
      algorithm: "lstm",
      label: "LSTM",
      selection_scope: "validation",
      selection_criterion: "balanced_accuracy",
      training_run_id: "LSTM-TEST-01",
      trained_at: "2026-02-02T12:00:00Z",
    },
    prediction: {
      target: "next_trading_day_direction",
      predicted_class: 0,
      predicted_direction: "down",
      confidence: 0.6,
      class_probabilities: { up: 0.4, down: 0.6 },
    },
    evaluation: { validation: split, shared_holdout: split },
    local_explanation: makeExplanation(),
    available_target_dates: [],
    limitations: [],
    disclaimer: DISCLAIMER,
    ...overrides,
  });
}

describe("FactorChart", () => {
  it("renders top drivers first, expands to all contributions, and shows base rate + bars = model probability", async () => {
    const user = userEvent.setup();
    const explanation = makeExplanation();
    const total = explanation.contributions.length;
    expect(total).toBeGreaterThan(5);

    render(
      <FactorChart
        explanation={explanation}
        featureDate="2026-02-02"
        algorithm="lstm"
        formatFeatureLabel={(name) => name}
        formatFeatureValue={(_name, value) => String(value)}
        initialCount={5}
      />,
    );

    // Top 5 drivers shown by default, sorted by absolute contribution descending
    const initialRows = screen.getAllByTestId("factor-row");
    expect(initialRows).toHaveLength(5);
    expect(initialRows[0]).toHaveTextContent("Lowered −12 pp");
    expect(initialRows[0]!.querySelector('[data-direction="down"]')).not.toBeNull();
    expect(initialRows[1]).toHaveTextContent("Raised +2 pp");
    expect(initialRows[1]!.querySelector('[data-direction="up"]')).not.toBeNull();

    // Exact reconciliation line from payload expected_value and probability_up
    const summary = screen.getByTestId("factor-reconciliation");
    expect(summary).toHaveTextContent("Base rate 50.00% + bars (−10 pp) = 40.00% model probability");

    // Method labeled from explainer_method without leaking "SHAP" for LSTM
    expect(screen.getByTestId("factor-method-label")).toHaveTextContent("Expected Gradients (LSTM)");
    expect(document.body).not.toHaveTextContent(/\bSHAP\b|\bbuy\b|\bsell\b/i);

    // Expand reveals all contributions; collapse returns to top 5
    const toggle = screen.getByRole("button", { name: new RegExp(`Show all ${total} factors`) });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    await user.click(toggle);
    expect(screen.getAllByTestId("factor-row")).toHaveLength(total);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    await user.click(toggle);
    expect(screen.getAllByTestId("factor-row")).toHaveLength(5);
  });

  it("labels Tree SHAP correctly for tree models and omits LSTM window note", () => {
    const explanation = makeExplanation({
      explainer_method: "Tree SHAP",
      expected_value: 0.45,
      probability_up: 0.55,
      contributions: [
        { feature_name: "rsi_14", feature_value: 62.5, shap_value: 0.08, rank: 1 },
        { feature_name: "close_lag_1", feature_value: 290.1, shap_value: 0.02, rank: 2 },
      ],
    });
    render(
      <FactorChart
        explanation={explanation}
        featureDate="2026-02-02"
        algorithm="random_forest"
        formatFeatureLabel={(name) => name}
        formatFeatureValue={(_name, value) => String(value)}
      />,
    );

    expect(screen.getByTestId("factor-method-label")).toHaveTextContent("Tree SHAP");
    expect(screen.getByTestId("factor-reconciliation")).toHaveTextContent(
      "Base rate 45.00% + bars (+10 pp) = 55.00% model probability",
    );
    expect(screen.queryByText(/full input window/)).toBeNull();
    expect(screen.queryByRole("button", { name: /Show all/ })).toBeNull();
  });

  it("withholds the factor chart when the forecast is past or unverified", () => {
    const client = makeMockClient() as unknown as PaisaApiClient;
    const pastData = {
      ...makeForecast(),
      mode: "evaluated_past_session" as const,
    };
    const { rerender } = render(
      <Prediction
        client={client}
        result={{ status: "ready", data: pastData, retry: vi.fn() }}
      />,
    );
    expect(screen.queryByTestId("factor-row")).toBeNull();
    expect(screen.queryByTestId("factor-reconciliation")).toBeNull();

    const unverifiedData = {
      ...makeForecast(),
      verification_status: "FAIL",
    };
    rerender(
      <Prediction
        client={client}
        result={{ status: "ready", data: unverifiedData, retry: vi.fn() }}
      />,
    );
    expect(screen.queryByTestId("factor-row")).toBeNull();
    expect(screen.queryByTestId("factor-reconciliation")).toBeNull();
    expect(within(document.body).queryByText(/\bbuy\b|\bsell\b/i)).toBeNull();
  });
});
