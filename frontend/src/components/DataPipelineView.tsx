import { useState } from "react";

import type { CoreRunData, UnifiedComparisonData } from "../api/types";
import { OverviewView } from "./OverviewView";
import { ProvenanceView } from "./ProvenanceView";

export interface DataPipelineViewProps {
  data: CoreRunData;
  unified?: UnifiedComparisonData | null;
}

type DataSubView = "overview" | "provenance";

export function DataPipelineView({ data, unified = null }: DataPipelineViewProps) {
  const [subView, setSubView] = useState<DataSubView>("overview");

  return (
    <div className="pipeline-stage">
      <div className="experiments-subnav" role="group" aria-label="Data view">
        <button
          type="button"
          className={`button ${subView === "overview" ? "button-primary" : "button-secondary"}`}
          aria-pressed={subView === "overview"}
          onClick={() => setSubView("overview")}
        >
          Overview
        </button>
        <button
          type="button"
          className={`button ${subView === "provenance" ? "button-primary" : "button-secondary"}`}
          aria-pressed={subView === "provenance"}
          onClick={() => setSubView("provenance")}
        >
          Data &amp; limitations
        </button>
      </div>

      {subView === "overview" ? (
        <OverviewView data={data} unified={unified} />
      ) : (
        <ProvenanceView source={data.source} />
      )}
    </div>
  );
}
