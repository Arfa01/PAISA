import { useState } from "react";
import type { HistoricalPricesResponse } from "../api/types";
import { formatDate, formatInteger, formatNumber, formatPercent, humanize } from "../utils/format";
import { Chart, State, type Resource } from "./resource";

const ranges = { "1M": 1, "3M": 3, "6M": 6, "1Y": 12, All: 0 };

function startDate(end: string, months: number) {
  if (!months) return "";
  const date = new Date(end);
  const day = date.getUTCDate();
  date.setUTCMonth(date.getUTCMonth() - months, 1);
  const last = new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth() + 1, 0));
  date.setUTCDate(Math.min(day, last.getUTCDate()));
  return date.toISOString().slice(0, 10);
}

type Props = { prices: Resource<HistoricalPricesResponse> };

export function Quote({ prices }: Props) {
  const last = prices.data?.rows.at(-1);
  const previous = prices.data?.rows.at(-2);
  if (!last) return <State name="Market overview" resource={prices} empty="No verified OGDC prices available." />;
  const change = previous && previous.source === last.source ? Number(last.close) - Number(previous.close) : null;
  const sign = change && change > 0 ? "+" : "";
  return <div className="iv-quote">
    <div><strong>{formatNumber(Number(last.close))}</strong> PKR</div>
    {previous && change !== null
      ? <span className={change > 0 ? "gain" : change < 0 ? "loss" : ""}>
        {change > 0 ? "▲" : change < 0 ? "▼" : ""} {sign}{formatNumber(change)} ({sign}{formatPercent(change / Number(previous.close))})
      </span> : <span>Daily change unavailable</span>}
    <small>Close · {formatDate(last.date)} · Historical snapshot</small>
  </div>;
}

export function MarketChart({ prices }: Props) {
  const [range, setRange] = useState<keyof typeof ranges>("1Y");
  const last = prices.data?.rows.at(-1);
  const start = last ? startDate(last.date, ranges[range]) : "";
  const rows = prices.data?.rows.filter(r => r.date >= start) ?? [];
  const first = rows[0];
  const values = rows.map(r => Number(r.close));
  const min = values.reduce((a, b) => Math.min(a, b), Infinity);
  const max = values.reduce((a, b) => Math.max(a, b), -Infinity);
  const pad = (max - min || max) * 0.08;
  return <section className="iv-card iv-history">
    <div className="iv-row"><h2>Price history</h2>
      <div className="iv-ranges" role="group" aria-label="Price range">
        {(Object.keys(ranges) as (keyof typeof ranges)[]).map(r =>
          <button key={r} disabled={!last} aria-pressed={range === r} onClick={() => setRange(r)}>{r}</button>)}
      </div>
    </div>
    {first && last ? <>
      <small>Daily close · PKR &nbsp; / &nbsp; {formatDate(first.date)} – {formatDate(last.date)}</small>
      {rows.length > 1 ? <Chart ariaLabel="OGDC daily closing prices in PKR" data={[{
        type: "scatter", mode: "lines", name: "OGDC", x: rows.map(r => r.date), y: values,
        line: { color: "#007b68", width: 2.3 }, fill: "tozeroy", fillcolor: "rgba(20,169,132,0.09)",
        hovertemplate: "PKR %{y:,.2f}<extra></extra>",
      }]} layout={{ yaxis: { range: [min - pad, max + pad], side: "right", fixedrange: true,
        automargin: true, gridcolor: "#e5eae9", nticks: 6 } }} />
        : <div className="iv-state">Only one close in this range.<button onClick={prices.retry}>Retry</button></div>}
      <div className="iv-row iv-foot"><span>{formatInteger(rows.length)} sessions</span>
        <span>Source · {last.source === "psx_dps" ? "PSX DPS" : humanize(last.source)}</span></div>
    </> : <State name="Price history" resource={prices} />}
  </section>;
}

export function Session({ prices }: Props) {
  const row = prices.data?.rows.at(-1);
  const previous = prices.data?.rows.at(-2);
  const price = (v?: string | null) => v ? "PKR " + formatNumber(Number(v)) : "Unavailable";
  return <section className="iv-card">
    <h2>Session summary</h2>
    {row ? <>
      <small>{formatDate(row.date)}</small>
      <dl>
        <div><dt>Previous close</dt><dd>{price(previous?.source === row.source ? previous.close : null)}</dd></div>
        <div><dt>Open</dt><dd>{price(row.open)}</dd></div>
        <div><dt>High</dt><dd>{price(row.high)}</dd></div>
        <div><dt>Low</dt><dd>{price(row.low)}</dd></div>
        <div><dt>Volume</dt><dd>{formatInteger(row.volume)}</dd></div>
      </dl>
      <small>{prices.data?.source_mode === "verified_legacy_psx_cache" ? "Verified PSX archive" : humanize(prices.data?.source_mode)}</small>
    </> : <State resource={prices} name="Session data" />}
  </section>;
}
