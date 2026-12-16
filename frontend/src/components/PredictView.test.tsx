import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { ApiError, type PaisaApiClient } from "../api/client";
import {
  ACADEMIC_DISCLAIMER,
  newsSchema,
  forecastResponseSchema,
  selectedPredictionSchema,
} from "../api/schemas";
import type { NewsResponse, SelectedPredictionResponse } from "../api/types";
import { contributions } from "../test/selectedEvidence";
import { PredictView } from "./PredictView";

function makeSelectedPrediction(
  overrides: Partial<SelectedPredictionResponse> = {},
): SelectedPredictionResponse {
  return {
    schema_version: "1.0",
    mode: "forecast",
    ticker: "OGDC",
    comparison_id: "CMP-20261212-123934-OGDC-pypsx",
    verification_status: "PASS",
    forecast_id: "FCT-20261214-063332-OGDC",
    generated_at: "2026-12-14T06:33:32Z",
    estimated_next_session_date: "2026-12-14",
    forecast_session_label: "Next trading session after 2026-12-11",
    staleness: {
      last_trading_day: "2026-12-11",
      data_age_trading_days: 0,
      is_data_stale: false,
      stale_data_warning: null,
    },
    actual_outcome: null,
    parity_check: {
      feature_date: "2026-12-10",
      target_date: "2026-12-11",
      reproduced_probability_up: 0.53604006,
      stored_probability_up: 0.53604,
      max_abs_diff: 5.96e-8,
      tolerance: 1e-5,
      passed: true,
    },
    selected_model: {
      variant_id: "M-005",
      registered_model_id: "M-005-lstm-registered",
      algorithm: "lstm",
      label: "20-session baseline recurrent",
      selection_scope: "all_six_models",
      selection_criterion: "validation balanced accuracy, then F1, accuracy, and model ID",
      training_run_id: "LSTM-20261212-122616-OGDC-pypsx",
      trained_at: "2026-12-12T07:27:37Z",
    },
    data_provider: "pypsx_api",
    feature_date: "2026-12-11",
    target_date: "2026-12-14",
    latest_data_date: "2026-12-11",
    prediction: {
      target: "next_trading_day_direction",
      predicted_direction: "up",
      predicted_class: 1,
      confidence: 0.536676,
      class_probabilities: { down: 0.463324, up: 0.536676 },
    },
    evaluation: {
      validation: {
        row_count: 217,
        balanced_accuracy: 0.5741,
        accuracy: 0.576,
        f1: 0.6068,
        matthews_corrcoef: 0.149,
        baselines: {
          "majority-class-baseline": {
            accuracy: 0.4839,
            balanced_accuracy: 0.5,
            f1: 0.0,
          },
          "previous-direction-baseline": {
            accuracy: 0.4839,
            balanced_accuracy: 0.4833,
            f1: 0.5,
          },
        },
      },
      shared_holdout: {
        term: "shared project holdout",
        target_start: "2026-01-23",
        target_end: "2026-12-11",
        row_count: 219,
        balanced_accuracy: 0.4955,
        accuracy: 0.4977,
        f1: 0.4608,
        matthews_corrcoef: -0.009,
        baselines: {
          "majority-class-baseline": {
            accuracy: 0.5251,
            balanced_accuracy: 0.5,
            f1: 0.0,
          },
          "previous-direction-baseline": {
            accuracy: 0.5023,
            balanced_accuracy: 0.5013,
            f1: 0.4785,
          },
        },
      },
    },
    local_explanation: {
      explanation_run_id: "FCT-20261214-063332-OGDC",
      source_pack_run_id: "FCT-20261214-063332-OGDC",
      explainer_method: "Expected Gradients (LSTM)",
      expected_value: 0.636738,
      probability_up: 0.536676,
      additivity_error: 0.000062,
      top_contributions: contributions().slice(0, 8),
      contributions: contributions(),
      interpretation_policy: "Attributions describe model behaviour.",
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
    count: 0,
    linked_count: 0,
    sentiment_counts: { negative: 0, neutral: 0, positive: 0, unscored: 0 },
    articles: [],
    note: "News sentiment is shown for context only.",
    ...overrides,
  };
}

function makeClient(
  getSelectedPrediction: PaisaApiClient["getSelectedPrediction"],
  getNews: PaisaApiClient["getNews"] = vi.fn().mockResolvedValue(makeNews()),
  getPrediction: PaisaApiClient["getPrediction"] = vi.fn(),
  getPredictionHistory: PaisaApiClient["getPredictionHistory"] = vi.fn().mockResolvedValue({
    ticker: "OGDC", rows: [], scored_sessions: 0, hit_rate: null, previous_day_hit_rate: null,
    disclaimer: ACADEMIC_DISCLAIMER,
  }),
): PaisaApiClient {
  return { getSelectedPrediction, getPrediction, getNews, getPredictionHistory } as unknown as PaisaApiClient;
}

describe("PredictView (Task 8 next-session forecast + evaluated past sessions)", () => {
  it("uses the research stock and identifies a forecast from a different comparison", async () => {
    const predict = vi.fn().mockResolvedValue(makeSelectedPrediction({ ticker: "PPL" }));
    const client = makeClient(predict);
    render(<PredictView client={client} symbol="PPL" comparisonId="other-run" />);
    expect(await screen.findByText(/Separate forecast for PPL/)).toBeVisible();
    expect(predict).toHaveBeenCalledWith("PPL", undefined, expect.any(AbortSignal));
    expect(client.getNews).not.toHaveBeenCalled();
  });

  it("shows next-session forecast banner, selected model, baselines, local explanation and zero external fetch", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const getSelectedPrediction = vi.fn().mockResolvedValue(makeSelectedPrediction());
    const getPrediction = vi.fn();

    render(<PredictView client={makeClient(getSelectedPrediction, undefined, getPrediction)} />);

    expect(await screen.findByTestId("predicted-direction")).toHaveTextContent("Up");
    expect(getSelectedPrediction).toHaveBeenCalledWith("OGDC", undefined, expect.any(AbortSignal));
    expect(getPrediction).not.toHaveBeenCalled();
    expect(fetchSpy).not.toHaveBeenCalled();

    expect(screen.getByTestId("forecast-horizon-banner")).toHaveTextContent(
      /Data up to 11 Dec 2026, forecast for next session after it/i,
    );
    expect(screen.queryByTestId("stale-data-warning")).not.toBeInTheDocument();
    expect(screen.getByTestId("selected-model-id")).toHaveTextContent("M-005 (Lstm)");
    expect(screen.getByTestId("model-trained-at")).toHaveTextContent("2026-12-12 07:27 UTC");
    expect(screen.getAllByText("53.67%").length).toBeGreaterThanOrEqual(2);

    const evalTable = screen.getByRole("table", {
      name: /Selected model accuracy compared with reference baselines/i,
    });
    expect(within(evalTable).getByText(/Majority class baseline/i)).toBeInTheDocument();
    expect(within(evalTable).getByText(/Previous direction baseline/i)).toBeInTheDocument();
    expect(screen.getByText(/Expected Gradients \(LSTM\)/)).toBeInTheDocument();
    expect(screen.getAllByText(ACADEMIC_DISCLAIMER).length).toBeGreaterThan(0);
    expect(await screen.findByText(/Past forecasts are never backfilled/)).toBeInTheDocument();

    fetchSpy.mockRestore();
  });

  it("shows the live forecast alongside the comparable previous-day hit rate", async () => {
    const history = vi.fn().mockResolvedValue({
      ticker: "OGDC",
      rows: [{
        forecast_id: "FCT-20261214-063332-OGDC", target_session_date: "2026-12-14",
        model_variant_id: "M-005", probability_up: 0.8, predicted_direction: "up", actual_direction: "up",
      }],
      scored_sessions: 1, hit_rate: 1, previous_day_hit_rate: 0,
      disclaimer: ACADEMIC_DISCLAIMER,
    });
    render(<PredictView client={makeClient(vi.fn().mockResolvedValue(makeSelectedPrediction()), undefined, undefined, history)} />);
    expect(await screen.findByText(/Running hit rate 100\.00%.*Previous-day direction 0\.00%/)).toBeInTheDocument();
    const table = within(screen.getByRole("region", { name: "Live Prediction History" })).getByRole("table");
    expect(within(table).getByText("M-005")).toBeInTheDocument();
  });

  it("keeps a dated forecast visible without an unverified explanation", async () => {
    const data = makeSelectedPrediction();
    data.local_explanation!.top_contributions[0]!.shap_value = 100;
    const response = forecastResponseSchema.parse(data);
    render(<PredictView client={makeClient(vi.fn().mockResolvedValue(response))} />);
    expect(await screen.findByTestId("predicted-direction")).toHaveTextContent("Up");
    expect(screen.getByText(/contributions could not be verified/)).toBeVisible();
    expect(screen.queryByRole("table", { name: "Top local feature contributions" })).toBeNull();
  });

  it("shows a stale-data warning when price data is older than the last trading day", async () => {
    const getSelectedPrediction = vi.fn().mockResolvedValue(
      makeSelectedPrediction({
        staleness: {
          last_trading_day: "2026-12-14",
          data_age_trading_days: 2,
          is_data_stale: true,
          stale_data_warning: "Price data ends on 2026-12-11, which is 2 trading days older.",
        },
      }),
    );

    render(<PredictView client={makeClient(getSelectedPrediction)} />);
    expect(await screen.findByTestId("stale-data-warning")).toHaveTextContent(
      /2 trading days older/i,
    );
  });

  it("switches to an evaluated past session via 'Evaluated past sessions' and shows actual outcome", async () => {
    const getSelectedPrediction = vi
      .fn()
      .mockResolvedValueOnce(makeSelectedPrediction())
      .mockResolvedValueOnce(
        makeSelectedPrediction({
          mode: "evaluated_past_session",
          forecast_id: null,
          estimated_next_session_date: null,
          forecast_session_label: null,
          staleness: null,
          feature_date: "2026-12-10",
          target_date: "2026-12-11",
          actual_outcome: {
            actual_class: 0,
            actual_direction: "down",
            prediction_correct: false,
          },
        }),
      );
    const getPrediction = vi.fn();

    render(<PredictView client={makeClient(getSelectedPrediction, undefined, getPrediction)} />);
    await screen.findByTestId("predicted-direction");

    await userEvent.selectOptions(
      screen.getByLabelText("Evaluated past sessions"),
      "2026-12-11",
    );
    expect(getSelectedPrediction).toHaveBeenLastCalledWith(
      "OGDC",
      "2026-12-11",
      expect.any(AbortSignal),
    );
    expect(await screen.findByTestId("actual-outcome-card")).toHaveTextContent(/Flat or lower.*Incorrect/);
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

  it("warns when the forecast was built from synthetic sample prices", async () => {
    const getSelectedPrediction = vi
      .fn()
      .mockResolvedValue(makeSelectedPrediction({ data_provider: "sample" }));
    render(<PredictView client={makeClient(getSelectedPrediction)} />);
    expect(await screen.findByText(/synthetic sample prices/)).toBeInTheDocument();
  });

  it("shows recent news with the not-a-model-input note", async () => {
    const news = makeNews({
      count: 1,
      linked_count: 1,
      sentiment_counts: { negative: 1, neutral: 0, positive: 0, unscored: 0 },
      articles: [
        {
          article_id: "A1",
          title: "OGDC reports new gas discovery",
          source_name: "Dawn",
          url: "https://example.com/a1",
          published_at: "2026-12-01T05:00:00Z",
          linked_to_ticker: true,
          sentiment: { label: "negative", probability: 0.7, negative: 0.7, neutral: 0.2, positive: 0.1 },
        },
      ],
      note: "News sentiment is shown for context only. It is not yet an input to the prediction model.",
    });
    const getNews = vi.fn().mockResolvedValue(news);
    const getSelectedPrediction = vi.fn().mockResolvedValue(makeSelectedPrediction());
    render(<PredictView client={makeClient(getSelectedPrediction, getNews)} />);
    const link = await screen.findByRole("link", { name: "OGDC reports new gas discovery" });
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
    expect(screen.getByText("Negative 70%")).toBeInTheDocument();
    expect(screen.getByText(/not yet an input to the prediction model/)).toBeInTheDocument();
    expect(getNews).toHaveBeenCalledWith("OGDC", 15, expect.any(AbortSignal));
  });

  it("keeps the forecast visible when news fails", async () => {
    const getNews = vi
      .fn()
      .mockRejectedValue(new ApiError("The requested PAISA result was not found.", "http", 404));
    const getSelectedPrediction = vi.fn().mockResolvedValue(makeSelectedPrediction());
    render(<PredictView client={makeClient(getSelectedPrediction, getNews)} />);
    expect(await screen.findByText(/News is unavailable/)).toBeInTheDocument();
    expect(screen.getByTestId("predicted-direction")).toHaveTextContent("Up");
  });

  it("validates selectedPredictionSchema and newsSchema", () => {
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
