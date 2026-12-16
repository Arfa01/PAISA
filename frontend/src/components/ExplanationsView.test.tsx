import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import type { PaisaApiClient } from "../api/client";
import type { ExplanationDetail, LocalExplanation } from "../api/schemas";
import { ExplanationsView } from "./ExplanationsView";

const TREE_RUN_ID = "XAI-20261213-074943-OGDC-tree-v1";
const LSTM_RUN_ID = "XAI-20261213-103000-OGDC-lstm-v1";

function makeSixModelExplanation(): ExplanationDetail {
  const models: ExplanationDetail["models"] = (
    [
      ["M-001", "random_forest", "Tree SHAP"],
      ["M-002", "random_forest", "Tree SHAP"],
      ["M-003", "random_forest", "Tree SHAP"],
      ["M-004", "xgboost", "Tree SHAP"],
      ["M-005", "lstm", "Expected Gradients (LSTM)"],
      ["M-006", "lstm", "Expected Gradients (LSTM)"],
    ] as const
  ).map(([model_id, algorithm, explainer_method], index) => ({
    model_id,
    registered_model_id: `${model_id}-reg`,
    algorithm,
    explainer_method,
    expected_value: 0.48,
    maximum_absolute_additivity_error: 0.00001,
    additivity_tolerance: 0.0005,
    features: [
      {
        feature_name: "rsi_14",
        rank: index % 2 === 0 ? 1 : 2,
        mean_absolute_shap_value: 0.03,
        signed_mean_shap_value: 0.01,
        share_of_total_absolute_attribution: 0.6,
        positive_contribution_count: 110,
        negative_contribution_count: 109,
      },
      {
        feature_name: "daily_return",
        rank: index % 2 === 0 ? 2 : 1,
        mean_absolute_shap_value: 0.02,
        signed_mean_shap_value: -0.005,
        share_of_total_absolute_attribution: 0.4,
        positive_contribution_count: 95,
        negative_contribution_count: 124,
      },
    ],
  }));

  return {
    run_id: TREE_RUN_ID,
    companion_lstm_run_id: LSTM_RUN_ID,
    status: "PASS",
    integrity_status: "PASS",
    authentication_status: "NOT_AUTHENTICATED",
    artifact_manifest_sha256: "a".repeat(64),
    created_at: "2026-12-13T07:49:43Z",
    shap_version: "0.54.1",
    ticker: "OGDC",
    holdout_terminology: "shared project holdout",
    sources: {
      model_training: "TRN-20261211-114017-543827-nogit",
      unified_comparison: "CMP-20261212-123934-OGDC-pypsx",
      vertical_slice: "VSL-20261211-114015-009596-nogit",
      lstm_experiment: "LSTM-20261212-122616-OGDC-pypsx",
    },
    row_count: 2,
    target_dates: ["2026-12-10", "2026-12-11"],
    models,
    cross_model: [
      {
        feature_name: "rsi_14",
        ranks: {
          "M-001": 1,
          "M-002": 2,
          "M-003": 1,
          "M-004": 2,
          "M-005": 1,
          "M-006": 2,
        },
        rank_range: 1,
      },
    ],
    limitations: ["Academic simulation; not financial advice."],
    interpretation_policy: "Attributions describe model behaviour on past data.",
    disclaimer: "Academic simulation; not financial advice.",
  };
}

function makeLocal(model_id: LocalExplanation["model_id"]): LocalExplanation {
  return {
    run_id: TREE_RUN_ID,
    source_pack_run_id: model_id === "M-005" || model_id === "M-006" ? LSTM_RUN_ID : TREE_RUN_ID,
    model_id,
    registered_model_id: `${model_id}-reg`,
    algorithm: model_id === "M-005" || model_id === "M-006" ? "lstm" : "random_forest",
    explainer_method:
      model_id === "M-005" || model_id === "M-006"
        ? "Expected Gradients (LSTM)"
        : "Tree SHAP",
    feature_date: "2026-12-10",
    target_date: "2026-12-11",
    expected_value: 0.48,
    probability_up: 0.55,
    predicted_class: 1,
    actual_class: 1,
    additivity_error: 0.0,
    contributions: [
      { feature_name: "rsi_14", feature_value: 62.5, shap_value: 0.05, rank: 1 },
      { feature_name: "daily_return", feature_value: 0.01, shap_value: 0.02, rank: 2 },
    ],
    interpretation_policy: "Attributions describe model behaviour on past data.",
    disclaimer: "Academic simulation; not financial advice.",
  };
}

describe("ExplanationsView", () => {
  it("rejects unrelated explanations before fetching a local prediction", async () => {
    const client = {
      listExplanationRuns: vi.fn().mockResolvedValue({ runs: [{ run_id: TREE_RUN_ID }] }),
      getExplanations: vi.fn().mockResolvedValue(makeSixModelExplanation()),
      getLocalExplanation: vi.fn(),
    } as unknown as PaisaApiClient;
    render(<ExplanationsView client={client} comparisonId="unrelated" />);
    expect(await screen.findByText(/No verified explanation matches/)).toBeVisible();
    expect(client.getLocalExplanation).not.toHaveBeenCalled();
  });

  it("renders all six models including M-005 and M-006 LSTMs and loads LSTM local explanations", async () => {
    const user = userEvent.setup();
    const detail = makeSixModelExplanation();
    const client = {
      listExplanationRuns: vi.fn().mockResolvedValue({
        runs: [{ run_id: TREE_RUN_ID }, { run_id: LSTM_RUN_ID }],
        default_run_id: TREE_RUN_ID,
        disclaimer: detail.disclaimer,
      }),
      getExplanations: vi.fn().mockResolvedValue(detail),
      getLocalExplanation: vi.fn(async (_runId: string, modelId: string) =>
        makeLocal(modelId as LocalExplanation["model_id"]),
      ),
    } as unknown as PaisaApiClient;

    render(<ExplanationsView client={client} />);

    const selector = await screen.findByRole("combobox", { name: "Model" });
    expect(screen.getByRole("img", { name: "Average share of attribution per input" })).toHaveTextContent("Relative strength index (14 sessions)");
    expect(within(selector).getAllByRole("option")).toHaveLength(6);
    expect(screen.getByText(LSTM_RUN_ID)).toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: "Do all 6 models rely on the same inputs?" }),
    ).toBeInTheDocument();

    const table = screen.getByRole("table");
    for (const modelId of ["M-001", "M-002", "M-003", "M-004", "M-005", "M-006"]) {
      expect(within(table).getByRole("columnheader", { name: modelId })).toBeInTheDocument();
    }

    await user.selectOptions(selector, "M-005");
    expect(await screen.findByText("What M-005 relies on most")).toBeInTheDocument();
    expect(screen.getByText("Expected Gradients (LSTM)")).toBeInTheDocument();
    expect(await screen.findByRole("img", { name: /Expected Gradients \(LSTM\) waterfall/ })).toBeVisible();
    expect(screen.getByText(/within numerical tolerance/)).toBeVisible();
    expect(client.getLocalExplanation).toHaveBeenLastCalledWith(
      TREE_RUN_ID,
      "M-005",
      "2026-12-11",
      expect.any(AbortSignal),
    );
  });
});
