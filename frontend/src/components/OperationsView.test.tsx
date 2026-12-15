import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { PaisaApiClient } from "../api/client";
import type { AuthSession } from "../api/controlSchemas";
import { ACADEMIC_DISCLAIMER } from "../api/schemas";
import { App } from "../App";
import { OperationsView } from "./OperationsView";

afterEach(cleanup);

function makeAuthedSession(): AuthSession {
  return {
    auth_enabled: true,
    auth_configured: true,
    authenticated: true,
    username: "waqas-admin",
    csrf_token: "csrf-token-test-123",
    expires_at_utc: "2026-12-15T00:00:00+00:00",
    disclaimer: ACADEMIC_DISCLAIMER,
  };
}

describe("Task 7 Phase 4: Login gate & OperationsView", () => {
  it("blocks the entire dashboard behind LoginView when auth_enabled and unauthenticated", async () => {
    const listRuns = vi.fn().mockResolvedValue({ rows: [], total: 0, disclaimer: ACADEMIC_DISCLAIMER });
    const login = vi.fn().mockResolvedValue({
      authenticated: true,
      username: "waqas-admin",
      csrf_token: "csrf-live-123",
      expires_at_utc: "2026-12-15T00:00:00+00:00",
      disclaimer: ACADEMIC_DISCLAIMER,
    });
    const client = {
      getAuthSession: vi.fn().mockResolvedValue({
        auth_enabled: true,
        auth_configured: true,
        authenticated: false,
        username: null,
        csrf_token: null,
        disclaimer: ACADEMIC_DISCLAIMER,
      }),
      login,
      listRuns,
    } as unknown as PaisaApiClient;

    render(<App client={client} />);

    // Login screen appears and protected listRuns is NOT called before sign-in
    await waitFor(() => {
      expect(screen.getByText(/Sign in to dashboard/i)).toBeInTheDocument();
    });
    expect(listRuns).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText(/Username/i), {
      target: { value: "waqas-admin" },
    });
    fireEvent.change(screen.getByLabelText(/Password/i), {
      target: { value: "CorrectPassword!2026" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^Sign in$/i }));

    await waitFor(() => {
      expect(login).toHaveBeenCalledWith("waqas-admin", "CorrectPassword!2026");
    });
    await waitFor(() => {
      expect(listRuns).toHaveBeenCalled();
    });
  });

  it("renders jobs, manual promote, PKT schedule, settings, and write-only secrets", async () => {
    const createAdminJob = vi.fn().mockResolvedValue({
      job_id: "JOB-20261214-163000-abcdef",
      job_type: "refresh_prices_and_forecast",
      status: "queued",
      trigger_source: "manual",
      requested_by: "waqas-admin",
      params: {},
      created_at_utc: "2026-12-14T11:30:00+00:00",
      started_at_utc: null,
      finished_at_utc: null,
      summary: null,
      error_message: null,
      cancel_requested: false,
    });
    const promoteActiveRun = vi.fn().mockResolvedValue({
      active_pointer: {
        pointer_name: "active_comparison",
        run_id: "CMP-20261214-150000-OGDC-candidate",
        manifest_sha256: "a".repeat(64),
        promoted_at_utc: "2026-12-14T11:31:00+00:00",
        promoted_by: "waqas-admin",
      },
      forecast_rebuild_job: null,
      disclaimer: ACADEMIC_DISCLAIMER,
    });
    const updateAdminSecrets = vi.fn().mockResolvedValue({
      secrets: [
        {
          key_name: "pypsx_api_key_id",
          configured: true,
          updated_at_utc: "2026-12-14T11:32:00+00:00",
        },
      ],
      disclaimer: ACADEMIC_DISCLAIMER,
    });

    const client = {
      getSystemFreshness: vi.fn().mockResolvedValue({
        active_comparison_run_id: "CMP-20261212-123934-OGDC-pypsx",
        latest_forecast_pack_id: "FCT-20261214-163000-OGDC",
        latest_experiment_pack_id: "EXP-20261213-174839-psx-sentiment-v1",
        schedule_enabled: true,
        daily_time_pkt: "16:30",
        disclaimer: ACADEMIC_DISCLAIMER,
      }),
      listAdminJobs: vi.fn().mockResolvedValue({
        total: 0,
        allowed_job_types: ["refresh_prices_and_forecast"],
        jobs: [],
        disclaimer: ACADEMIC_DISCLAIMER,
      }),
      listAdminRuns: vi.fn().mockResolvedValue({
        active_comparison_run_id: "CMP-20261212-123934-OGDC-pypsx",
        promoted_at_utc: null,
        promoted_by: null,
        runs: [
          {
            run_id: "CMP-20261212-123934-OGDC-pypsx",
            manifest_sha256: "b".repeat(64),
            status: "PASS",
            created_at_utc: "2026-12-12T12:39:34+00:00",
            ticker: "OGDC",
            selected_model: { variant_id: "M-005" },
            verified: true,
            is_active: true,
            error: null,
          },
          {
            run_id: "CMP-20261214-150000-OGDC-candidate",
            manifest_sha256: "a".repeat(64),
            status: "PASS",
            created_at_utc: "2026-12-14T15:00:00+00:00",
            ticker: "OGDC",
            selected_model: { variant_id: "M-006" },
            verified: true,
            is_active: false,
            error: null,
          },
        ],
        disclaimer: ACADEMIC_DISCLAIMER,
      }),
      getAdminSettings: vi.fn().mockResolvedValue({
        stocks: ["OGDC", "PPL", "MARI", "POL"],
        news_sources: { gdelt: true, dawn_rss: false },
        stale_threshold_trading_days: 2,
        disclaimer: ACADEMIC_DISCLAIMER,
      }),
      getAdminSchedule: vi.fn().mockResolvedValue({
        enabled: true,
        daily_time_pkt: "16:30",
        retry_time_pkt: "08:00",
        run_prices_and_forecast: true,
        run_news: false,
        quarterly_retrain_enabled: false,
        disclaimer: ACADEMIC_DISCLAIMER,
      }),
      getAdminSecretsStatus: vi.fn().mockResolvedValue({
        secrets: [
          { key_name: "pypsx_api_key_id", configured: false, updated_at_utc: null },
        ],
        disclaimer: ACADEMIC_DISCLAIMER,
      }),
      createAdminJob,
      getAdminJobLogs: vi.fn().mockResolvedValue({
        job_id: "JOB-20261214-163000-abcdef",
        status: "queued",
        entries: [],
        disclaimer: ACADEMIC_DISCLAIMER,
      }),
      promoteActiveRun,
      updateAdminSecrets,
    } as unknown as PaisaApiClient;

    render(
      <OperationsView
        client={client}
        authSession={makeAuthedSession()}
        onSessionChange={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText(/CMP-20261214-150000-OGDC-candidate/)).toBeInTheDocument();
    });

    // Trigger fixed job button with CSRF token
    fireEvent.click(screen.getByRole("button", { name: /Refresh Prices & Forecast/i }));
    await waitFor(() => {
      expect(createAdminJob).toHaveBeenCalledWith(
        "refresh_prices_and_forecast",
        null,
        "csrf-token-test-123",
      );
    });

    // Promote candidate run explicitly
    fireEvent.click(screen.getByRole("button", { name: /Promote to Active/i }));
    await waitFor(() => {
      expect(promoteActiveRun).toHaveBeenCalledWith(
        "CMP-20261214-150000-OGDC-candidate",
        "csrf-token-test-123",
      );
    });

    // Write-only API key clears input after save and never echoes value
    const secretInput = screen.getByLabelText(/pypsx_api_key_id/i) as HTMLInputElement;
    fireEvent.change(secretInput, { target: { value: "my_secret_key_id_999" } });
    fireEvent.click(screen.getByRole("button", { name: /Save \/ Rotate Keys/i }));
    await waitFor(() => {
      expect(updateAdminSecrets).toHaveBeenCalledWith(
        { pypsx_api_key_id: "my_secret_key_id_999" },
        "csrf-token-test-123",
      );
    });
    expect(secretInput.value).toBe("");
  });

  it("accepts safe root-relative base paths like /admindashboard and rejects protocol-relative URLs", () => {
    const rel = new PaisaApiClient("/admindashboard/");
    expect(rel.baseUrl).toBe("/admindashboard");
    expect(() => new PaisaApiClient("//evil.example")).toThrow();
  });
});
