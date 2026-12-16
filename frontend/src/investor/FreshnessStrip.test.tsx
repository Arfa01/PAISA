import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import type { PaisaApiClient } from "../api/client";
import { ACADEMIC_DISCLAIMER } from "../api/schemas";
import { FreshnessStrip } from "./FreshnessStrip";

function makeFreshness() {
  return {
    active_comparison_run_id: "CMP-20261212-123934-OGDC-pypsx",
    latest_forecast_pack_id: "FCT-20261215-113500-OGDC",
    latest_experiment_pack_id: "EXP-20261214-120000-OGDC",
    schedule_enabled: true,
    daily_time_pkt: "16:30",
    disclaimer: ACADEMIC_DISCLAIMER,
  };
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

  it("renders last price date, last forecast time, last news refresh, and last successful job", async () => {
    const client = {
      getSystemFreshness: vi.fn().mockResolvedValue(makeFreshness()),
      listAdminJobs: vi.fn().mockResolvedValue({
        jobs: [
          {
            job_id: "JOB-20261215-113500-abc123",
            job_type: "refresh_prices_and_forecast",
            status: "succeeded",
            trigger_source: "scheduled",
            requested_by: "scheduler",
            params: { ticker: "OGDC" },
            created_at_utc: "2026-12-15T11:30:00Z",
            started_at_utc: "2026-12-15T11:30:02Z",
            finished_at_utc: "2026-12-15T11:35:00Z",
            summary: { snapshots: [{ latest_data_date: "2026-12-15" }] },
            error_message: null,
          },
          {
            job_id: "JOB-20261215-054812-def456",
            job_type: "refresh_news",
            status: "succeeded",
            trigger_source: "manual",
            requested_by: "admin",
            params: {},
            created_at_utc: "2026-12-15T05:48:12Z",
            started_at_utc: "2026-12-15T05:48:14Z",
            finished_at_utc: "2026-12-15T05:52:04Z",
            summary: { scored_run_ids: ["NEWS-20261215-054820-eca2e729"] },
            error_message: null,
          },
        ],
        disclaimer: ACADEMIC_DISCLAIMER,
      }),
    } as unknown as PaisaApiClient;

    render(
      <FreshnessStrip
        client={client}
        lastPriceDate="2026-12-15"
        lastForecastTime="2026-12-15T11:35:00Z"
      />,
    );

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

  it("handles missing fields and failed jobs endpoint gracefully without inventing numbers", async () => {
    const client = {
      getSystemFreshness: vi.fn().mockResolvedValue({
        active_comparison_run_id: null,
        latest_forecast_pack_id: null,
        latest_experiment_pack_id: null,
        schedule_enabled: false,
        daily_time_pkt: "16:30",
        disclaimer: ACADEMIC_DISCLAIMER,
      }),
      listAdminJobs: vi.fn().mockRejectedValue(new Error("forbidden")),
    } as unknown as PaisaApiClient;

    render(<FreshnessStrip client={client} />);

    const region = screen.getByRole("region", { name: "Data freshness" });
    expect(await within(region).findByText("Schedule paused")).toBeVisible();
    expect(within(region).getAllByText("Not recorded")).toHaveLength(4);
  });

  it("shows a non-blocking error state and recovers on Retry", async () => {
    const user = userEvent.setup();
    const getSystemFreshness = vi
      .fn()
      .mockRejectedValueOnce(new Error("network error"))
      .mockResolvedValueOnce(makeFreshness());
    const client = { getSystemFreshness } as unknown as PaisaApiClient;

    render(<FreshnessStrip client={client} lastPriceDate="2026-12-14" />);

    const region = screen.getByRole("region", { name: "Data freshness" });
    expect(
      await within(region).findByText("Data freshness status could not be loaded."),
    ).toBeVisible();

    await user.click(within(region).getByRole("button", { name: "Retry" }));
    expect(await within(region).findByText("Daily 16:30 PKT")).toBeVisible();
    expect(within(region).getByText("14 Dec 2026")).toBeVisible();
    expect(getSystemFreshness).toHaveBeenCalledTimes(2);
  });
});
