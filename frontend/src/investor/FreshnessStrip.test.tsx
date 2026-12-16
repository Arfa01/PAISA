import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import type { PaisaApiClient } from "../api/client";
import { systemFreshnessSchema } from "../api/controlSchemas";
import { ACADEMIC_DISCLAIMER } from "../api/schemas";
import { FreshnessStrip } from "./FreshnessStrip";

function makeFreshness(overrides: Record<string, unknown> = {}) {
  return systemFreshnessSchema.parse({
    active_comparison_run_id: "CMP-20261212-123934-OGDC-pypsx",
    latest_forecast_pack_id: "FCT-20261215-113500-OGDC",
    latest_experiment_pack_id: "EXP-20261214-120000-OGDC",
    schedule_enabled: true,
    daily_time_pkt: "16:30",
    last_price_date: "2026-12-15",
    last_forecast_time: "2026-12-15T11:35:00Z",
    last_news_refresh: "2026-12-15T05:52:04Z",
    last_successful_job: {
      job_id: "JOB-20261215-113500-abc123",
      job_type: "refresh_prices_and_forecast",
      finished_at_utc: "2026-12-15T11:35:00Z",
    },
    disclaimer: ACADEMIC_DISCLAIMER,
    ...overrides,
  });
}

describe("FreshnessStrip", () => {
  it("shows loading state while fetching /api/v1/system/freshness", () => {
    const client = {
      getSystemFreshness: vi.fn(() => new Promise(() => {})),
    } as unknown as PaisaApiClient;

    render(<FreshnessStrip client={client} />);
    const region = screen.getByRole("region", { name: "Data freshness" });
    expect(within(region).getByText("Checking data freshness…")).toBeVisible();
  });

  it("renders all four freshness fields from /api/v1/system/freshness", async () => {
    const client = {
      getSystemFreshness: vi.fn().mockResolvedValue(makeFreshness()),
    } as unknown as PaisaApiClient;

    render(<FreshnessStrip client={client} />);

    const region = screen.getByRole("region", { name: "Data freshness" });
    expect(await within(region).findByText("Daily 16:30 PKT")).toBeVisible();
    expect(within(region).getByText("Last price date")).toBeVisible();
    expect(within(region).getByText("15 Dec 2026")).toBeVisible();
    expect(within(region).getByText("Last forecast time")).toBeVisible();
    expect(within(region).getByText("15 Dec 2026, 16:35 PKT")).toBeVisible();
    expect(within(region).getByText("Last news refresh")).toBeVisible();
    expect(within(region).getByText("15 Dec 2026, 10:52 PKT")).toBeVisible();
    expect(within(region).getByText("Last successful job")).toBeVisible();
    expect(
      within(region).getByText("Prices & forecast · 15 Dec 2026, 16:35 PKT"),
    ).toBeVisible();
  });

  it("shows Unavailable for null/missing fields without inventing values", async () => {
    const client = {
      getSystemFreshness: vi.fn().mockResolvedValue(
        makeFreshness({
          schedule_enabled: false,
          last_price_date: null,
          last_forecast_time: null,
          last_news_refresh: null,
          last_successful_job: null,
        }),
      ),
    } as unknown as PaisaApiClient;

    render(<FreshnessStrip client={client} />);

    const region = screen.getByRole("region", { name: "Data freshness" });
    expect(await within(region).findByText("Schedule paused")).toBeVisible();
    expect(within(region).getAllByText("Unavailable")).toHaveLength(4);
  });

  it("shows a non-blocking Unavailable error state and recovers on Retry", async () => {
    const user = userEvent.setup();
    const getSystemFreshness = vi
      .fn()
      .mockRejectedValueOnce(new Error("network error"))
      .mockResolvedValueOnce(makeFreshness({ last_price_date: "2026-12-14" }));
    const client = { getSystemFreshness } as unknown as PaisaApiClient;

    render(<FreshnessStrip client={client} />);

    const region = screen.getByRole("region", { name: "Data freshness" });
    expect(
      await within(region).findByText("Data freshness unavailable."),
    ).toBeVisible();

    await user.click(within(region).getByRole("button", { name: "Retry" }));
    expect(await within(region).findByText("Daily 16:30 PKT")).toBeVisible();
    expect(within(region).getByText("14 Dec 2026")).toBeVisible();
    expect(getSystemFreshness).toHaveBeenCalledTimes(2);
  });
});
