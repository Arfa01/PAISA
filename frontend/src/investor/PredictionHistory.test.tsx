import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { PaisaApiClient } from "../api/client";
import type { PredictionHistory as PredictionHistoryData } from "../api/controlSchemas";
import { DISCLAIMER } from "../test/fixtures";
import { PredictionHistory } from "./PredictionHistory";

function makeHistory(overrides: Partial<PredictionHistoryData> = {}): PredictionHistoryData {
  return {
    ticker: "OGDC",
    scored_sessions: 2,
    hit_rate: 0.5,
    previous_day_hit_rate: 0.5,
    rows: [
      {
        forecast_id: "FCT-20261216-060000-OGDC",
        target_session_date: "2026-12-16",
        model_variant_id: "M-005",
        probability_up: 0.54,
        predicted_direction: "up",
        actual_direction: null,
      },
      {
        forecast_id: "FCT-20261215-060000-OGDC",
        target_session_date: "2026-12-15",
        model_variant_id: "M-005",
        probability_up: 0.56,
        predicted_direction: "up",
        actual_direction: "up",
      },
      {
        forecast_id: "FCT-20261214-060000-OGDC",
        target_session_date: "2026-12-14",
        model_variant_id: "M-005",
        probability_up: 0.52,
        predicted_direction: "up",
        actual_direction: "down",
      },
    ],
    disclaimer: DISCLAIMER,
    ...overrides,
  };
}

describe("PredictionHistory", () => {
  it("shows live prediction history with Correct, Incorrect, and Pending outcomes", async () => {
    const getPredictionHistory = vi.fn().mockResolvedValue(makeHistory());
    const client = { getPredictionHistory } as unknown as PaisaApiClient;

    render(<PredictionHistory client={client} symbol="OGDC" />);

    const region = screen.getByRole("region", { name: "Live prediction history" });
    expect(await within(region).findByTestId("live-history-summary")).toHaveTextContent(
      /2 scored live sessions.*Model hit rate 50.00%.*Repeat previous direction 50.00%/i,
    );
    expect(getPredictionHistory).toHaveBeenCalledWith("OGDC", expect.any(AbortSignal));

    const rows = within(region).getAllByTestId("live-history-row");
    expect(rows).toHaveLength(3);
    expect(rows[0]).toHaveTextContent("Pending");
    expect(rows[1]).toHaveTextContent("Correct");
    expect(rows[2]).toHaveTextContent("Incorrect");
    expect(region).toHaveTextContent(/not financial advice/i);
    expect(region).not.toHaveTextContent(/\bbuy\b|\bsell\b|\bSHAP\b/i);
  });

  it("shows a clean empty state when no live forecasts exist yet", async () => {
    const getPredictionHistory = vi.fn().mockResolvedValue(
      makeHistory({
        scored_sessions: 0,
        hit_rate: null,
        previous_day_hit_rate: null,
        rows: [],
      }),
    );
    const client = { getPredictionHistory } as unknown as PaisaApiClient;

    render(<PredictionHistory client={client} symbol="OGDC" />);
    expect(await screen.findByText(/No live forecasts have been recorded yet for OGDC/i)).toBeVisible();
  });
});
