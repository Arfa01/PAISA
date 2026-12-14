import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ApiError, type PaisaApiClient } from "../api/client";
import {
  ACADEMIC_DISCLAIMER,
  experimentComparisonListSchema,
  experimentComparisonPackSchema,
  type ExperimentComparisonPack,
} from "../api/schemas";
import { ExperimentsExplorerView } from "./ExperimentsExplorerView";

afterEach(cleanup);

function makePack(): ExperimentComparisonPack {
  const baseBaselines = {
    majority_class_bal_acc: 0.5,
    majority_class_acc: 0.5164,
    prev_dir_bal_acc: 0.5145,
    prev_dir_mcc: 0.029,
    prev_dir_acc: 0.5145,
    buy_and_hold_return: 1.081,
  };
  return {
    schema_version: "1.0",
    run_id: "EXP-20261213-224500-dynamic-v1",
    status: "PASS",
    manifest_sha256: "a".repeat(64),
    created_at_utc: "2026-12-13T22:45:00+00:00",
    record_count: 4,
    timing_policy: "Prices <= D-1, news < 08:00 PKT on D.",
    significance_policy:
      "Date-block bootstrap only (4 of 48 comparisons p < 0.05 vs ~2.4 by chance).",
    dimensions: {
      stocks: [
        { id: "OGDC", label: "OGDC (single-stock)", open_price_verified: true },
        { id: "HBL", label: "HBL (new dynamic stock)", open_price_verified: false },
      ],
      models: [{ id: "M-003", label: "M-003 · RF CFG-C" }],
      arms: [
        { id: "price_only", label: "A · Price only" },
        { id: "price_plus_event_graph", label: "F · Price + Event Graph" },
      ],
      labels: [
        { id: "close_to_close", label: "Close-to-close (primary)" },
        { id: "open_to_close", label: "Open-to-close (intraday)" },
      ],
      test_periods: [
        {
          id: "walk_forward_all",
          label: "All walk-forward (2022–2026)",
          is_repeated_evaluation: false,
        },
        {
          id: "repeated_eval_219d",
          label: "219-day repeated evaluation (2026-01-23..2026-12-11)",
          is_repeated_evaluation: true,
        },
      ],
    },
    source_provenance: {},
    limitations: [
      "No arm clearly beats previous-day direction (51.45%).",
      "Academic simulation; not financial advice.",
    ],
    disclaimer: "Academic simulation; not financial advice.",
    records: [
      {
        stock: "OGDC",
        model_id: "M-003",
        arm: "price_only",
        label: "close_to_close",
        test_period: "walk_forward_all",
        is_repeated_evaluation: false,
        open_price_verified: true,
        open_price_note: "Verified 0.0000 diff vs PSX.",
        rows: 1225,
        date_start: "2022-01-03",
        date_end: "2026-12-11",
        balanced_accuracy: 0.492,
        mcc: -0.016,
        accuracy: 0.4947,
        f1: 0.5,
        pred_up_rate: 0.5,
        actual_up_rate: 0.51,
        baselines: baseBaselines,
        bootstrap_vs_price_only: null,
        bootstrap_vs_macro: null,
        portfolio_result: null,
      },
      {
        stock: "OGDC",
        model_id: "M-003",
        arm: "price_plus_event_graph",
        label: "close_to_close",
        test_period: "walk_forward_all",
        is_repeated_evaluation: false,
        open_price_verified: true,
        open_price_note: "Verified 0.0000 diff vs PSX.",
        rows: 1225,
        date_start: "2022-01-03",
        date_end: "2026-12-11",
        balanced_accuracy: 0.5142,
        mcc: 0.0285,
        accuracy: 0.5154,
        f1: 0.52,
        pred_up_rate: 0.51,
        actual_up_rate: 0.51,
        baselines: baseBaselines,
        bootstrap_vs_price_only: {
          diff_bal_acc: 0.0222,
          ci_95_low: 0.004,
          ci_95_high: 0.04,
          p_value: 0.007,
          significant_05: true,
          block_size_days: 10,
          n_boot: 2000,
        },
        bootstrap_vs_macro: null,
        portfolio_result: null,
      },
      {
        stock: "OGDC",
        model_id: "M-003",
        arm: "price_only",
        label: "close_to_close",
        test_period: "repeated_eval_219d",
        is_repeated_evaluation: true,
        open_price_verified: true,
        open_price_note: "Verified 0.0000 diff vs PSX.",
        rows: 219,
        date_start: "2026-01-23",
        date_end: "2026-12-11",
        balanced_accuracy: 0.5,
        mcc: 0.0,
        accuracy: 0.525,
        f1: 0.0,
        pred_up_rate: 0.0,
        actual_up_rate: 0.525,
        baselines: baseBaselines,
        bootstrap_vs_price_only: null,
        bootstrap_vs_macro: null,
        portfolio_result: {
          source_comparison_id: "CMP-20261212-123934-OGDC-pypsx",
          ending_equity_pkr: 100000,
          total_return: 0,
          maximum_drawdown: 0,
          number_of_trades: 0,
          buy_and_hold_total_return: -0.0633,
        },
      },
      {
        stock: "HBL",
        model_id: "M-003",
        arm: "price_only",
        label: "open_to_close",
        test_period: "walk_forward_all",
        is_repeated_evaluation: false,
        open_price_verified: false,
        open_price_note: "Open price not independently cross-checked against PSX download.",
        rows: 1225,
        date_start: "2022-01-03",
        date_end: "2026-12-11",
        balanced_accuracy: 0.501,
        mcc: 0.002,
        accuracy: 0.501,
        f1: 0.5,
        pred_up_rate: 0.5,
        actual_up_rate: 0.5,
        baselines: baseBaselines,
        bootstrap_vs_price_only: null,
        bootstrap_vs_macro: null,
        portfolio_result: null,
      },
    ],
  };
}

describe("ExperimentsExplorerView", () => {
  it("renders dynamic drop-downs, baselines, repeated-eval warning, and open-price caution", async () => {
    const pack = makePack();
    const listResponse = experimentComparisonListSchema.parse({
      default_run_id: pack.run_id,
      runs: [pack.run_id],
      disclaimer: ACADEMIC_DISCLAIMER,
    });
    const parsedPack = experimentComparisonPackSchema.parse(pack);
    const client = {
      listExperimentComparisons: vi.fn().mockResolvedValue(listResponse),
      getExperimentComparison: vi.fn().mockResolvedValue(parsedPack),
    } as unknown as PaisaApiClient;

    render(<ExperimentsExplorerView client={client} />);

    // Dynamic stock & custom arm appear without any code change
    await waitFor(() => {
      expect(screen.getByText(/EXP-20261213-224500-dynamic-v1/)).toBeInTheDocument();
    });
    expect(screen.getAllByText(/F · Price \+ Event Graph/).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/Previous-day direction baseline/i).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/Academic simulation; not financial advice/i).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/48 pre-planned/i).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/†/).length).toBeGreaterThan(0);

    // Switch to repeated_eval_219d -> repeated evaluation warning & portfolio outcome appear
    fireEvent.change(screen.getByLabelText(/Test period/i), {
      target: { value: "repeated_eval_219d" },
    });
    expect(screen.getByText(/Repeated evaluation on previously exposed dates/i)).toBeInTheDocument();
    expect(screen.getByText(/PKR 100,000/)).toBeInTheDocument();

    // Switch to HBL + open_to_close -> unverified open-price caution appears
    fireEvent.change(screen.getByLabelText(/Stock \/ universe/i), {
      target: { value: "HBL" },
    });
    fireEvent.change(screen.getByLabelText(/Target label/i), {
      target: { value: "open_to_close" },
    });
    expect(screen.getAllByText(/Open price not independently cross-checked/i).length).toBeGreaterThan(0);
  });

  it("fails closed with visible error when pack fails integrity verification", async () => {
    const client = {
      listExperimentComparisons: vi.fn().mockResolvedValue({
        default_run_id: "EXP-20261213-224500-tampered-v1",
        runs: ["EXP-20261213-224500-tampered-v1"],
        disclaimer: ACADEMIC_DISCLAIMER,
      }),
      getExperimentComparison: vi
        .fn()
        .mockRejectedValue(
          new ApiError("Pack failed SHA-256 verification.", "http", 409),
        ),
    } as unknown as PaisaApiClient;

    render(<ExperimentsExplorerView client={client} />);

    await waitFor(() => {
      expect(
        screen.getByText(/Could not load verified experiment comparison pack/i),
      ).toBeInTheDocument();
    });
    expect(screen.getByText(/never substitutes fixture or unverified data/i)).toBeInTheDocument();
  });
});
