import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import {
  makeCoreRunData,
  makeMockClient,
  RUN_ID,
} from "../test/fixtures";
import { MergedExperimentsView } from "./MergedExperimentsView";

describe("MergedExperimentsView", () => {
  it("renders Variation explorer and inline Experiment detail on one scrolling page with no mode switcher", async () => {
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
      screen.queryByRole("button", { name: "Variation explorer" }),
    ).not.toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: "Experiment detail" }),
    ).toBeVisible();
    expect(
      await screen.findByRole("combobox", { name: "Experiment" }),
    ).toBeInTheDocument();
  });

  it("shows a clean inline empty state when no run is loaded for Experiment detail", () => {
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

    expect(
      screen.getByText(/No completed run is selected for experiment detail/i),
    ).toBeVisible();
  });
});
