import { Component, type ReactNode } from "react";
import { Plot, type PlotProps } from "../components/Plot";
import type { Resource } from "./useResource";
export type { Resource } from "./useResource";

export function State({ resource, name, empty }: {
  resource: Resource<unknown>; name: string; empty?: string;
}) {
  const { status, retry } = resource;
  if (status === "loading") return <p role="status">Loading {name.toLowerCase()}…</p>;
  return <div className="iv-state" role="status">
    <div>{status === "empty" && empty ? empty : name + " currently unavailable."}
      {status === "error" && <small>Check the API connection and verified data.</small>}
    </div>
    <button onClick={retry}>Retry</button>
  </div>;
}

class ChartBoundary extends Component<{children: ReactNode}, {failed: boolean}> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() {
    return this.state.failed
      ? <div className="iv-state">Chart unavailable.<button onClick={() => this.setState({ failed: false })}>Retry chart</button></div>
      : this.props.children;
  }
}

export function Chart({ data, ariaLabel, layout }: Omit<PlotProps, "layout"> & {layout?: PlotProps["layout"]}) {
  return <ChartBoundary>
    <Plot data={data} ariaLabel={ariaLabel} config={{ displayModeBar: false }}
      layout={{
        showlegend: false, hovermode: "x unified", dragmode: false,
        font: { color: "#526379", size: 11 },
        margin: { t: 12, l: 8, b: 36, r: 14 },
        xaxis: { type: "date", showgrid: false, fixedrange: true, nticks: 5, automargin: true },
        yaxis: { side: "right", gridcolor: "#e5eaf1", fixedrange: true, automargin: true, tickformat: ",.2f" },
        ...layout,
      }} />
  </ChartBoundary>;
}
