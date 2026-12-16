import { useState } from "react";

import type { PaisaApiClient } from "../api/client";
import type {
  ExperimentsResponse,
  UnifiedExperimentsResponse,
} from "../api/types";
import { ExperimentView } from "./ExperimentView";
import { ExperimentsExplorerView } from "./ExperimentsExplorerView";

export interface MergedExperimentsViewProps {
  client: PaisaApiClient;
  runId: string;
  experiments: ExperimentsResponse | UnifiedExperimentsResponse | null;
  comparisonId?: string | null;
  dateWindow?: {
    targetStart: string;
    targetEnd: string;
    commonCount: number;
  } | null;
  detailLoading?: boolean;
  detailError?: string | null;
  onRetryDetail?: () => void;
}

type ExperimentsSubView = "explorer" | "detail";

export function MergedExperimentsView({
  client,
  runId,
  experiments,
  comparisonId = null,
  dateWindow = null,
  detailLoading = false,
  detailError = null,
  onRetryDetail,
}: MergedExperimentsViewProps) {
  const [subView, setSubView] = useState<ExperimentsSubView>("explorer");

  return (
    <div className="merged-experiments">
      <div
        className="experiments-subnav"
        role="group"
        aria-label="Experiments view"
      >
        <button
          type="button"
          className={`button ${subView === "explorer" ? "button-primary" : "button-secondary"}`}
          aria-pressed={subView === "explorer"}
          onClick={() => setSubView("explorer")}
        >
          Variation explorer
        </button>
        <button
          type="button"
          className={`button ${subView === "detail" ? "button-primary" : "button-secondary"}`}
          aria-pressed={subView === "detail"}
          onClick={() => setSubView("detail")}
        >
          Experiment detail
        </button>
      </div>

      {subView === "explorer" ? (
        <ExperimentsExplorerView client={client} />
      ) : detailLoading ? (
        <section className="state-panel loading-state" role="status" aria-live="polite">
          <p className="eyebrow">Experiment detail</p>
          <h2>Loading experiment detail…</h2>
        </section>
      ) : detailError ? (
        <section className="state-panel error-state" role="alert">
          <p className="eyebrow">API error</p>
          <h2>Experiment detail could not be loaded</h2>
          <p>{detailError}</p>
          {onRetryDetail ? (
            <button
              type="button"
              className="button button-primary"
              onClick={onRetryDetail}
            >
              Retry request
            </button>
          ) : null}
        </section>
      ) : experiments && runId ? (
        <ExperimentView
          client={client}
          runId={runId}
          experiments={experiments}
          comparisonId={comparisonId}
          dateWindow={dateWindow}
        />
      ) : (
        <section className="state-panel empty-state" role="status">
          <p className="eyebrow">Experiment detail</p>
          <h2>No completed run is selected for experiment detail.</h2>
          <p>
            Select an immutable vertical-slice run above to inspect per-model
            configuration, trades, snapshots, and benchmarks.
          </p>
        </section>
      )}
    </div>
  );
}
