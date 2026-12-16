import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import {
  makeCoreRunData,
  makeMockClient,
  RUN_ID,
} from "../test/fixtures";
import { MergedExperimentsView } from "./MergedExperimentsView";

describe("MergedExperimentsView", () => {
  it("defaults to Variation explorer and drills down into Experiment detail with the same run data", async () => {
    const user = userEvent.setup();
    const core = makeCoreRunData();
    const client = Object.assign(makeMockClient(), {
      listExperimentComparisons: vi.fn().mockResolvedValue({
        runs: [],
        default_run_id: null,
        disclaimer: core.detail.disclaimer,
      }),
    });

    render(
      <MergedExperimentsView
        client={client}
        runId={RUN_ID}
        experiments={core.experiments}
      />,
    );

    expect(
      screen.getByRole("button", { name: "Variation explorer" }),
    ).toHaveAttribute("aria-pressed", "true");
    expect(
      screen.getByRole("button", { name: "Experiment detail" }),
    ).toHaveAttribute("aria-pressed", "false");

    await user.click(screen.getByRole("button", { name: "Experiment detail" }));

    expect(
      screen.getByRole("button", { name: "Experiment detail" }),
    ).toHaveAttribute("aria-pressed", "true");
    expect(
      await screen.findByRole("combobox", { name: "Experiment" }),
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Variation explorer" }));
    expect(
      screen.getByRole("button", { name: "Variation explorer" }),
    ).toHaveAttribute("aria-pressed", "true");
  });

  it("shows a clean empty state when no run is loaded for Experiment detail", async () => {
    const user = userEvent.setup();
    const client = Object.assign(makeMockClient(), {
      listExperimentComparisons: vi.fn().mockResolvedValue({
        runs: [],
        default_run_id: null,
        disclaimer: "Academic simulation; not financial advice.",
      }),
    });

    render(
      <MergedExperimentsView
        client={client}
        runId=""
        experiments={null}
      />,
    );

    await user.click(screen.getByRole("button", { name: "Experiment detail" }));
    expect(
      screen.getByText(/No completed run is selected for experiment detail/i),
    ).toBeVisible();
  });
});
