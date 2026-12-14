import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { ApiError, type PaisaApiClient } from "../api/client";
import {
  ACADEMIC_DISCLAIMER,
  newsSchema,
  selectedPredictionSchema,
} from "../api/schemas";
import type { NewsResponse, SelectedPredictionResponse } from "../api/types";
import { PredictView } from "./PredictView";

function makeSelectedPrediction(
  overrides: Partial<SelectedPredictionResponse> = {},
): SelectedPredictionResponse {
  return {
    schema_version: "1.0",
    ticker: "OGDC",
    comparison_id: "CMP-20261212-123934-OGDC-pypsx",
    verification_status: "PASS",
    selected_model: {
      variant_id: "M-005",
      registered_model_id: "M-005-lstm-registered",
      algorithm: "lstm",
      label: "baseline recurrent",
      selection_scope: "validation",
      selection_criterion: "highest validation balanced accuracy, then F1, then accuracy",
      training_run_id: "LSTM-20261212-122616-OGDC-pypsx",
      trained_at: "2026-12-12T07:27:37Z",
    },
    data_provider: "pypsx",
    feature_date: "2026-12-10",
    target_date: "2026-12-11",
    latest_data_date: "2026-12-10",
    prediction: {
      target: "next_trading_day_direction",
      predicted_direction: "up",
      predicted_class: 1,
      confidence: 0.53604,
      class_probabilities: { down: 0.46396, up: 0.53604 },
    },
    evaluation: {
      validation: {
        row_count: 250,
        balanced_accuracy: 0.5741,
        accuracy: 0.576,
        f1: 0.6068,
        matthews_corrcoef: 0.149,
        baselines: {
          "majority-class-baseline": {
            label: "Majority-class baseline",
            accuracy: 0.52,
            balanced_accuracy: 0.5,
            f1: 0.6842,
          },
          "previous-direction-baseline": {
            label: "Previous-day direction baseline",
            accuracy: 0.512,
            balanced_accuracy: 0.511,
            f1: 0.52,
          },
        },
      },
      shared_holdout: {
        term: "shared project holdout",
        target_start: "2026-01-02",
        target_end: "2026-12-11",
        row_count: 229,
        balanced_accuracy: 0.531,
        accuracy: 0.5328,
        f1: 0.561,
        matthews_corrcoef: 0.062,
        baselines: {
          "majority-class-baseline": {
            label: "Majority-class baseline",
            accuracy: 0.5066,
            balanced_accuracy: 0.5,
            f1: 0.6725,
          },
          "previous-direction-baseline": {
            label: "Previous-day direction baseline",
            accuracy: 0.5153,
            balanced_accuracy: 0.514,
            f1: 0.519,
          },
        },
      },
    },
    local_explanation: {
      explanation_run_id: "XAI-20261213-074943-OGDC-tree-v1",
      source_pack_run_id: "XAI-20261213-103505-OGDC-lstm-v1",
      explainer_method: "Expected Gradients (LSTM)",
      expected_value: 0.512,
      probability_up: 0.53604,
      additivity_error: 0.00012,
      top_contributions: [
        { feature_name: "return_1d", feature_value: 0.0185, shap_value: 0.0142, rank: 1 },
        { feature_name: "rsi_14", feature_value: 56.4, shap_value: 0.00984, rank: 2 },
      ],
      contributions: [
        { feature_name: "return_1d", feature_value: 0.0185, shap_value: 0.0142, rank: 1 },
        { feature_name: "rsi_14", feature_value: 56.4, shap_value: 0.00984, rank: 2 },
      ],
      interpretation_policy: "Attributions describe model behaviour on past data.",
    },
    explanation_unavailable_reason: null,
    available_target_dates: ["2026-12-10", "2026-12-11"],
    limitations: ["Academic simulation only."],
    disclaimer: ACADEMIC_DISCLAIMER,
    ...overrides,
  };
}

function makeNews(overrides: Partial<NewsResponse> = {}): NewsResponse {
  return {
    ticker: "OGDC",
    count: 2,
    linked_count: 1,
    sentiment_counts: { negative: 1, neutral: 0, positive: 0, unscored: 1 },
    articles: [
      {
        article_id: "A1",
        title: "OGDC reports new gas discovery",
        source_name: "Dawn",
        url: "https://example.com/a1",
        published_at: "2026-12-01T05:00:00Z",
        linked_to_ticker: true,
        sentiment: {
          label: "negative",
          probability: 0.7,
          negative: 0.7,
          neutral: 0.2,
          positive: 0.1,
        },
      },
      {
        article_id: "A2",
        title: "Rupee steady against dollar",
        source_name: "Dawn",
        url: null,
        published_at: null,
        linked_to_ticker: false,
        sentiment: null,
      },
    ],
    note: "News sentiment is shown for context only. It is not yet an input to the prediction model.",
    ...overrides,
  };
}

function makeClient(
  getSelectedPrediction: PaisaApiClient["getSelectedPrediction"],
  getNews: PaisaApiClient["getNews"] = vi
    .fn()
    .mockResolvedValue(makeNews({ count: 0, linked_count: 0, articles: [] })),
  getPrediction: PaisaApiClient["getPrediction"] = vi.fn(),
): PaisaApiClient {
  return { getSelectedPrediction, getPrediction, getNews } as unknown as PaisaApiClient;
}

describe("PredictView (Task 8 validation-selected model)", () => {
  it("shows validation-selected model, training date, baselines, local explanation and disclaimer", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const getSelectedPrediction = vi.fn().mockResolvedValue(makeSelectedPrediction());
    const getPrediction = vi.fn();

    render(<PredictView client={makeClient(getSelectedPrediction, undefined, getPrediction)} />);

    expect(await screen.findByTestId("predicted-direction")).toHaveTextContent("Up");
    expect(getSelectedPrediction).toHaveBeenCalledWith("OGDC", undefined, expect.any(AbortSignal));
    expect(getPrediction).not.toHaveBeenCalled();
    expect(fetchSpy).not.toHaveBeenCalled();

    expect(screen.getByTestId("selected-model-id")).toHaveTextContent("M-005 (Lstm)");
    expect(screen.getByTestId("model-trained-at")).toHaveTextContent("2026-12-12 07:27 UTC");
    expect(screen.getAllByText("53.60%").length).toBeGreaterThanOrEqual(2);

    const evalTable = screen.getByRole("table", {
      name: /Selected model accuracy compared with reference baselines/i,
    });
    expect(within(evalTable).getByText(/Majority-class baseline/)).toBeInTheDocument();
    expect(within(evalTable).getByText(/Previous-day direction baseline/)).toBeInTheDocument();
    expect(within(evalTable).getByText("57.60%")).toBeInTheDocument();

    const contribTable = screen.getByRole("table", {
      name: /Top local feature contributions/i,
    });
    expect(within(contribTable).getByRole("rowheader", { name: "return_1d" })).toBeInTheDocument();
    expect(screen.getByText(/Expected Gradients \(LSTM\)/)).toBeInTheDocument();
    expect(screen.getByText(ACADEMIC_DISCLAIMER)).toBeInTheDocument();

    fetchSpy.mockRestore();
  });

  it("switches target date via the selector without calling legacy v0", async () => {
    const getSelectedPrediction = vi
      .fn()
      .mockResolvedValueOnce(makeSelectedPrediction())
      .mockResolvedValueOnce(
        makeSelectedPrediction({ target_date: "2026-12-10", feature_date: "2026-12-09" }),
      );
    const getPrediction = vi.fn();

    render(<PredictView client={makeClient(getSelectedPrediction, undefined, getPrediction)} />);
    await screen.findByTestId("predicted-direction");

    await userEvent.selectOptions(screen.getByLabelText("Target date"), "2026-12-10");
    expect(getSelectedPrediction).toHaveBeenLastCalledWith(
      "OGDC",
      "2026-12-10",
      expect.any(AbortSignal),
    );
    expect(getPrediction).not.toHaveBeenCalled();
  });

  it("fails closed with an explicit error and never falls back to legacy v0", async () => {
    const getSelectedPrediction = vi
      .fn()
      .mockResolvedValueOnce(makeSelectedPrediction())
      .mockRejectedValueOnce(
        new ApiError("The PAISA result is not ready or failed integrity checks.", "http", 409),
      );
    const getPrediction = vi.fn();

    render(<PredictView client={makeClient(getSelectedPrediction, undefined, getPrediction)} />);
    await screen.findByTestId("predicted-direction");

    const input = screen.getByLabelText("Ticker");
    await userEvent.clear(input);
    await userEvent.type(input, "hbl");
    await userEvent.click(screen.getByRole("button", { name: "Predict" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("No verified prediction for HBL");
    expect(alert).toHaveTextContent(/will not silently fall back to the legacy v0/i);
    expect(getPrediction).not.toHaveBeenCalled();
    expect(screen.queryByTestId("predicted-direction")).not.toBeInTheDocument();
  });

  it("keeps the prediction visible when news fails", async () => {
    const getNews = vi
      .fn()
      .mockRejectedValue(new ApiError("The requested PAISA result was not found.", "http", 404));
    render(
      <PredictView
        client={makeClient(vi.fn().mockResolvedValue(makeSelectedPrediction()), getNews)}
      />,
    );

    expect(await screen.findByText(/News is unavailable/)).toBeInTheDocument();
    expect(screen.getByTestId("predicted-direction")).toHaveTextContent("Up");
  });

  it("validates the selected prediction and news schemas", () => {
    expect(selectedPredictionSchema.safeParse(makeSelectedPrediction()).success).toBe(true);
    expect(
      selectedPredictionSchema.safeParse({
        ...makeSelectedPrediction(),
        verification_status: "FAIL",
      }).success,
    ).toBe(false);
    expect(newsSchema.safeParse(makeNews()).success).toBe(true);
  });
});
