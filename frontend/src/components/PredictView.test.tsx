import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { ApiError, type PaisaApiClient } from "../api/client";
import { predictionSchema } from "../api/schemas";
import type { PredictionResponse } from "../api/types";
import { PredictView } from "./PredictView";

function makePrediction(overrides: Partial<PredictionResponse> = {}): PredictionResponse {
  return {
    ticker: "OGDC",
    as_of_date: "2026-09-15",
    data_provider: "manual-csv",
    model: "baseline_random_forest",
    prediction: {
      target: "next_trading_day_direction",
      predicted_direction: "up",
      predicted_class: 1,
      confidence: 0.61,
      class_probabilities: { down: 0.39, up: 0.61 },
    },
    explanation: {
      method: "RandomForest feature importance v0; SHAP comes in a later version.",
      top_factors: [
        { feature: "close_lag_1", importance: 0.08, latest_value: 271.5 },
        { feature: "rsi_14", importance: 0.06, latest_value: 48.2 },
      ],
    },
    disclaimer: "Academic prototype only. This is not financial advice.",
    ...overrides,
  };
}

function makeClient(getPrediction: PaisaApiClient["getPrediction"]): PaisaApiClient {
  return { getPrediction } as unknown as PaisaApiClient;
}

describe("PredictView", () => {
  it("shows direction, probabilities, factors and the disclaimer", async () => {
    const getPrediction = vi.fn().mockResolvedValue(makePrediction());
    render(<PredictView client={makeClient(getPrediction)} />);

    expect(await screen.findByTestId("predicted-direction")).toHaveTextContent("Up");
    expect(getPrediction).toHaveBeenCalledWith("OGDC", expect.any(AbortSignal));
    expect(screen.getByText("61.00%")).toBeInTheDocument();
    const table = screen.getByRole("table");
    expect(within(table).getByRole("rowheader", { name: "close_lag_1" })).toBeInTheDocument();
    expect(screen.getByText(/not financial advice/)).toBeInTheDocument();
    expect(screen.queryByText(/synthetic sample prices/)).not.toBeInTheDocument();
  });

  it("warns when the prediction was built from synthetic sample prices", async () => {
    const getPrediction = vi.fn().mockResolvedValue(makePrediction({ data_provider: "sample" }));
    render(<PredictView client={makeClient(getPrediction)} />);

    expect(await screen.findByText(/synthetic sample prices/)).toBeInTheDocument();
  });

  it("requests a new ticker and shows API errors without substituting data", async () => {
    const getPrediction = vi
      .fn()
      .mockResolvedValueOnce(makePrediction())
      .mockRejectedValueOnce(new ApiError("The requested PAISA result was not found.", "http", 404));
    render(<PredictView client={makeClient(getPrediction)} />);
    await screen.findByTestId("predicted-direction");

    const input = screen.getByLabelText("Ticker");
    await userEvent.clear(input);
    await userEvent.type(input, "hbl");
    await userEvent.click(screen.getByRole("button", { name: "Predict" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("No prediction for HBL");
    expect(getPrediction).toHaveBeenLastCalledWith("HBL", expect.any(AbortSignal));
    expect(screen.queryByTestId("predicted-direction")).not.toBeInTheDocument();
  });

  it("accepts the real /predict response shape", () => {
    expect(predictionSchema.safeParse(makePrediction()).success).toBe(true);
    expect(
      predictionSchema.safeParse({ ...makePrediction(), as_of_date: "15/09/2026" }).success,
    ).toBe(false);
  });
});
