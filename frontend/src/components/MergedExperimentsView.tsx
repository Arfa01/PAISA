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
  return (
    <div className="pipeline-stage merged-experiments">
      <ExperimentsExplorerView client={client} />

      <div className="pipeline-section">
        <h2 className="pipeline-section-heading">Experiment detail</h2>
        {detailLoading ? (
          <section className="state-panel loading-state" role="status" aria-live="polite">
            <p className="eyebrow">Experiment detail</p>
            <h3>Loading experiment detail…</h3>
          </section>
        ) : detailError ? (
          <section className="state-panel error-state" role="alert">
            <p className="eyebrow">API error</p>
            <h3>Experiment detail could not be loaded</h3>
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
            <h3>No completed run is selected for experiment detail.</h3>
            <p>
              Select an immutable vertical-slice run above to inspect per-model
              configuration, trades, snapshots, and benchmarks.
            </p>
          </section>
        )}
      </div>
    </div>
  );
}
