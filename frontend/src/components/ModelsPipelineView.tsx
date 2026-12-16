import { useEffect, useRef } from "react";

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

export interface ModelsPipelineViewProps {
  client: PaisaApiClient;
  visibleCore: CoreRunData | null;
  activeUnified: UnifiedComparisonData | null;
  portfolioData: PortfoliosResponse | null;
  portfolioSummary: VerticalSliceSummaryResponse | null;
  portfolioEquityRows: EquityCurveRow[];
  portfolioDrawdownRows: DrawdownRow[];
  portfolioLoading: boolean;
  portfolioError: string | null;
  portfolioSourceMeta: PortfolioComparisonSourceMeta | null;
  focusExplanations?: boolean;
}

export function ModelsPipelineView({
  client,
  visibleCore,
  activeUnified,
  portfolioData,
  portfolioSummary,
  portfolioEquityRows,
  portfolioDrawdownRows,
  portfolioLoading,
  portfolioError,
  portfolioSourceMeta,
  focusExplanations = false,
}: ModelsPipelineViewProps) {
  const explanationsRef = useRef<HTMLDivElement | null>(null);
  const hasExplanationsApi = typeof client.listExplanationRuns === "function";

  useEffect(() => {
    if (focusExplanations && explanationsRef.current?.scrollIntoView) {
      explanationsRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [focusExplanations]);

  return (
    <div className="pipeline-stage">
      <UnifiedComparisonView client={client} />

      {visibleCore ? (
        <>
          <div className="pipeline-section">
            <h2 className="pipeline-section-heading">Model comparison</h2>
            <ModelComparisonView
              models={visibleCore.models}
              summary={visibleCore.summary}
              unified={activeUnified}
            />
          </div>

          <div className="pipeline-section">
            <h2 className="pipeline-section-heading">Portfolio comparison</h2>
            <PortfolioComparisonView
              portfolios={portfolioData ?? visibleCore.portfolios}
              summary={portfolioSummary ?? visibleCore.summary}
              equityRows={portfolioEquityRows}
              drawdownRows={portfolioDrawdownRows}
              loading={portfolioLoading}
              error={portfolioError}
              sourceMeta={portfolioSourceMeta}
            />
          </div>
        </>
      ) : null}

      {hasExplanationsApi ? (
        <div
          className="pipeline-section"
          id="explanations"
          ref={explanationsRef}
        >
          <h2 className="pipeline-section-heading">Explanations (SHAP)</h2>
          <ExplanationsView client={client} />
        </div>
      ) : null}
    </div>
  );
}
