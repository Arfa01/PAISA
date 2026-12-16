import type { PaisaApiClient } from "../api/client";
import type {
  CoreRunData,
  DrawdownRow,
  EquityCurveRow,
  PortfoliosResponse,
  UnifiedComparisonData,
  VerticalSliceSummaryResponse,
} from "../api/types";
import { ExplanationsView } from "./ExplanationsView";
import { ModelComparisonView } from "./ModelComparisonView";
import {
  PortfolioComparisonView,
  type PortfolioComparisonSourceMeta,
} from "./PortfolioComparisonView";
import { UnifiedComparisonView } from "./UnifiedComparisonView";

export type ModelsSubView =
  | "unified"
  | "models"
  | "portfolios"
  | "explanations";

export interface ModelsPipelineViewProps {
  client: PaisaApiClient;
  subView: ModelsSubView;
  onSubViewChange: (next: ModelsSubView) => void;
  visibleCore: CoreRunData | null;
  activeUnified: UnifiedComparisonData | null;
  coreLoading: boolean;
  coreError: string | null;
  onRetryCore: () => void;
  portfolioData: PortfoliosResponse | null;
  portfolioSummary: VerticalSliceSummaryResponse | null;
  portfolioEquityRows: EquityCurveRow[];
  portfolioDrawdownRows: DrawdownRow[];
  portfolioLoading: boolean;
  portfolioError: string | null;
  portfolioSourceMeta: PortfolioComparisonSourceMeta | null;
}

const MODEL_TABS: Array<{ id: ModelsSubView; label: string }> = [
  { id: "unified", label: "Unified comparison" },
  { id: "models", label: "Model comparison" },
  { id: "portfolios", label: "Portfolio comparison" },
  { id: "explanations", label: "Explanations (SHAP)" },
];

export function ModelsPipelineView({
  client,
  subView,
  onSubViewChange,
  visibleCore,
  activeUnified,
  coreLoading,
  coreError,
  onRetryCore,
  portfolioData,
  portfolioSummary,
  portfolioEquityRows,
  portfolioDrawdownRows,
  portfolioLoading,
  portfolioError,
  portfolioSourceMeta,
}: ModelsPipelineViewProps) {
  function renderBody() {
    if (subView === "unified") {
      return <UnifiedComparisonView client={client} />;
    }
    if (subView === "explanations") {
      return <ExplanationsView client={client} />;
    }
    if (coreLoading) {
      return (
        <section className="state-panel loading-state" role="status" aria-live="polite">
          <p className="eyebrow">Models</p>
          <h2>Loading completed run metrics…</h2>
        </section>
      );
    }
    if (coreError) {
      return (
        <section className="state-panel error-state" role="alert">
          <p className="eyebrow">API error</p>
          <h2>Run metrics could not be loaded</h2>
          <p>{coreError}</p>
          <button
            type="button"
            className="button button-primary"
            onClick={onRetryCore}
          >
            Retry request
          </button>
        </section>
      );
    }
    if (!visibleCore) {
      return (
        <section className="state-panel empty-state" role="status">
          <p className="eyebrow">Models</p>
          <h2>No completed run is selected.</h2>
          <p>
            Select an immutable vertical-slice run above, or inspect the
            Unified comparison and Explanations (SHAP) views.
          </p>
        </section>
      );
    }
    if (subView === "models") {
      return (
        <ModelComparisonView
          models={visibleCore.models}
          summary={visibleCore.summary}
          unified={activeUnified}
        />
      );
    }
    return (
      <PortfolioComparisonView
        portfolios={portfolioData ?? visibleCore.portfolios}
        summary={portfolioSummary ?? visibleCore.summary}
        equityRows={portfolioEquityRows}
        drawdownRows={portfolioDrawdownRows}
        loading={portfolioLoading}
        error={portfolioError}
        sourceMeta={portfolioSourceMeta}
      />
    );
  }

  return (
    <div className="pipeline-stage">
      <div className="experiments-subnav" role="group" aria-label="Models view">
        {MODEL_TABS.map((tab) => (
          <button
            key={tab.id}
            type="button"
            className={`button ${subView === tab.id ? "button-primary" : "button-secondary"}`}
            aria-pressed={subView === tab.id}
            aria-current={subView === tab.id ? "page" : undefined}
            onClick={() => onSubViewChange(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </div>
      {renderBody()}
    </div>
  );
}
