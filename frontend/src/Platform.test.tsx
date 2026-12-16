import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { PaisaApiClient } from "./api/client";
import { ACADEMIC_DISCLAIMER } from "./api/schemas";
import { Platform } from "./Platform";

describe("Platform root and /research/ routing behind whole-site auth gate", () => {
  afterEach(() => {
    window.history.replaceState(null, "", "/");
  });

  it("gates / (Investor Platform) behind LoginView when auth is enabled", async () => {
    window.history.replaceState(null, "", "/");
    const getAuthSession = vi.fn().mockResolvedValue({
      auth_enabled: true,
      auth_configured: true,
      authenticated: false,
      username: null,
      csrf_token: null,
      expires_at_utc: null,
      disclaimer: ACADEMIC_DISCLAIMER,
    });
    const login = vi.fn().mockResolvedValue({
      authenticated: true,
      username: "admin",
      csrf_token: "csrf-1",
      expires_at_utc: "2026-12-16T00:00:00Z",
      disclaimer: ACADEMIC_DISCLAIMER,
    });
    const client = {
      getAuthSession,
      login,
      listRuns: vi.fn().mockResolvedValue({ rows: [], total: 0, limit: 50, offset: 0 }),
      listUnifiedComparisons: vi.fn().mockResolvedValue({ rows: [], total: 0, limit: 50, offset: 0 }),
      getSelectedPrediction: vi.fn().mockRejectedValue(new Error("no forecast")),
      getNews: vi.fn().mockResolvedValue({
        ticker: "OGDC",
        count: 0,
        linked_count: 0,
        sentiment_counts: { negative: 0, neutral: 0, positive: 0, unscored: 0 },
        articles: [],
        note: "News sentiment is shown for context only.",
      }),
    } as unknown as PaisaApiClient;

    render(<Platform client={client} />);
    expect(await screen.findByLabelText(/Password/i)).toBeInTheDocument();

    await userEvent.clear(screen.getByLabelText(/Username/i));
    await userEvent.type(screen.getByLabelText(/Username/i), "admin");
    await userEvent.type(screen.getByLabelText(/Password/i), "secret-pass");
    await userEvent.click(screen.getByRole("button", { name: /Sign in/i }));

    expect(login).toHaveBeenCalledWith("admin", "secret-pass");
    expect(await screen.findByText(/Find a stock/i)).toBeInTheDocument();
  });

  it("gates /research/ behind LoginView and unlocks the Research dashboard after login", async () => {
    window.history.replaceState(null, "", "/research/");
    const getAuthSession = vi.fn().mockResolvedValue({
      auth_enabled: true,
      auth_configured: true,
      authenticated: false,
      username: null,
      csrf_token: null,
      expires_at_utc: null,
      disclaimer: ACADEMIC_DISCLAIMER,
    });
    const login = vi.fn().mockResolvedValue({
      authenticated: true,
      username: "admin",
      csrf_token: "csrf-2",
      expires_at_utc: "2026-12-16T00:00:00Z",
      disclaimer: ACADEMIC_DISCLAIMER,
    });
    const client = {
      getAuthSession,
      login,
      listRuns: vi.fn().mockResolvedValue({ rows: [], total: 0, limit: 50, offset: 0 }),
    } as unknown as PaisaApiClient;

    render(<Platform client={client} />);
    expect(await screen.findByLabelText(/Password/i)).toBeInTheDocument();

    await userEvent.type(screen.getByLabelText(/Username/i), "admin");
    await userEvent.type(screen.getByLabelText(/Password/i), "secret-pass");
    await userEvent.click(screen.getByRole("button", { name: /Sign in/i }));

    expect(await screen.findByText(/Investor platform/i)).toBeInTheDocument();
  });

  it.each(["valid", "missed", "missing token"] as const)(
    "opens Operations with a %s initial session check",
    async (scenario) => {
      window.history.replaceState(null, "", "/research/");
      const getAuthSession = vi.fn().mockResolvedValue({
        auth_enabled: true,
        auth_configured: true,
        authenticated: true,
        username: "admin",
        csrf_token: "csrf-3",
        expires_at_utc: "2026-12-16T00:00:00Z",
        disclaimer: ACADEMIC_DISCLAIMER,
      });
      if (scenario === "missed") getAuthSession.mockRejectedValueOnce(new Error("timeout"));
      if (scenario === "missing token") {
        getAuthSession.mockResolvedValueOnce({ authenticated: true, csrf_token: null, auth_enabled: true });
      }
      const reject = () => vi.fn().mockRejectedValue(new Error("unavailable"));
      const client = {
        getAuthSession,
        listRuns: vi.fn().mockResolvedValue({ rows: [], total: 0, limit: 50, offset: 0 }),
        getSystemFreshness: reject(),
        listAdminJobs: reject(),
        listAdminRuns: reject(),
        getAdminSettings: reject(),
        getAdminSchedule: reject(),
        getAdminSecretsStatus: reject(),
      } as unknown as PaisaApiClient;

      render(<Platform client={client} />);
      await userEvent.click(await screen.findByRole("button", { name: /Operations/i }));

      expect(await screen.findByRole("heading", { name: "Run Jobs" })).toBeInTheDocument();
      expect(screen.queryByLabelText(/Password/i)).not.toBeInTheDocument();
      expect(getAuthSession).toHaveBeenCalledTimes(scenario === "valid" ? 1 : 2);
    },
  );

  it("normalizes '/' and '' API base URLs to same-origin root ''", () => {
    expect(new PaisaApiClient("/").baseUrl).toBe("");
    expect(new PaisaApiClient("").baseUrl).toBe("");
  });
});
