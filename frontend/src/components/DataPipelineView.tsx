import type { CoreRunData, UnifiedComparisonData } from "../api/types";
import { OverviewView } from "./OverviewView";
import { ProvenanceView } from "./ProvenanceView";

export interface DataPipelineViewProps {
  data: CoreRunData;
  unified?: UnifiedComparisonData | null;
}

export function DataPipelineView({ data, unified = null }: DataPipelineViewProps) {
  return (
    <div className="pipeline-stage">
      <OverviewView data={data} unified={unified} />
      <div className="pipeline-section">
        <h2 className="pipeline-section-heading">Data &amp; limitations</h2>
        <ProvenanceView source={data.source} />
      </div>
    </div>
  );
}
