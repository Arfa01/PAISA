import type { CoreRunData, UnifiedComparisonData } from "../api/types";
import type { PaisaApiClient } from "../api/client";
import { OverviewView } from "./OverviewView";
import { ProvenanceView } from "./ProvenanceView";
import { PricesNewsView } from "./PricesNewsView";
import { Evidence } from "./Evidence";

export function DataPipelineView({ data, unified, client, matching }: {
  matching: boolean;
  data: CoreRunData;
  unified: UnifiedComparisonData | null;
  client: PaisaApiClient;
}) {
  return (
    <div className="pipeline-stage">
      <OverviewView matching={matching} data={data} unified={unified} />
      <section className="panel">
        <h2>Which inputs are being tested?</h2>
        <p>The baseline uses historical prices. The separate study in Evaluation tests article counts, sentiment and macroeconomic inputs. Headlines in the archive provide context only.</p>
      </section>
      <Evidence title="Prices &amp; news archive">
        <PricesNewsView client={client} detail={data.detail} summary={data.summary} />
      </Evidence>
      <Evidence title="Data sources and quality checks"><ProvenanceView source={data.source} /></Evidence>
    </div>
  );
}
