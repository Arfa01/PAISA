import { useCallback, useEffect, useState } from "react";
import type { PaisaApiClient } from "../api/client";
import { companies, comparison, defaultSymbol, discover, forecast, market, series } from "./data";
import { useResource } from "./useResource";
import { Quote, MarketChart } from "./Market";
import { State, type Resource } from "./resource";
import { Prediction } from "./Prediction";
import { Performance } from "./Performance";
import { News } from "./News";
import { Replay } from "./Replay";
import { FreshnessStrip } from "./FreshnessStrip";
import "./investor.css";

const pages = [
  ["overview", "Overview", "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z"],
  ["predictions", "AI Outlook", "M10 3q1 8 9 9-8 1-9 9-1-8-9-9 8-1 9-9ZM19 1v6m-3-3h6"],
  ["performance", "Performance", "M3 3v18h18M7 15l4-5 4 3 6-8M16 5h5v5"],
  ["news", "News", "M5 5H2v14q0 2 3 2h14q2 0 2-2V3H6v15M10 8h7m-7 4h7m-7 4h4"],
] as const;
function currentPage() {
  return pages.find(([id]) => window.location.hash === "#" + id)?.[0] ?? "overview";
}

type ClientProps = { client: PaisaApiClient };

function StockPicker({ symbols, symbol, onChoose }: {
  symbols: string[]; symbol: string; onChoose: (symbol: string) => void;
}) {
  const [query, setQuery] = useState("");
  const matches = symbols.filter(id =>
    (id + " " + (companies.get(id)?.name ?? "")).toLowerCase().includes(query.trim().toLowerCase()));
  return <details className="iv-picker" onKeyDown={event => {
    if (event.key === "Escape") event.currentTarget.open = false;
  }} onBlur={event => {
    if (!event.currentTarget.contains(event.relatedTarget)) event.currentTarget.open = false;
  }}>
    <summary>
      <svg width="17" height="17" viewBox="0 0 20 20" stroke="currentColor" fill="none" strokeWidth="1.7" aria-hidden="true">
        <circle cx="8" cy="8" r="6"/><path d="m13 13 5 5"/>
      </svg>Find a stock <span>⌄</span>
    </summary>
    <div className="iv-picker-panel">
      <input type="search" placeholder="Company or ticker" aria-label="Search stocks"
        value={query} onChange={event => setQuery(event.target.value)} />
      <small>{symbols.length} verified {symbols.length === 1 ? "stock" : "stocks"}</small>
      {matches.map(id => <button key={id} aria-pressed={id === symbol} onClick={event => {
        onChoose(id);
        setQuery("");
        event.currentTarget.closest("details")!.open = false;
      }}>
        {id} {id === symbol && "✓"}
        <small>{companies.get(id)?.name ?? "Pakistan Stock Exchange"}</small>
      </button>)}
      {!matches.length && <p role="status">No supported stocks match.</p>}
    </div>
  </details>;
}

export function Investor({ client }: ClientProps) {
  const discovery = useResource(useCallback(s => discover(client, s), [client]));
  const [selected, setSelected] = useState(defaultSymbol);
  const symbols = Array.from(discovery.data?.keys() ?? []);
  const symbol = symbols.includes(selected) ? selected : symbols[0] ?? defaultSymbol;
  const [page, setPage] = useState(currentPage);
  const [showPerformance, setShowPerformance] = useState(page === "performance");
  useEffect(() => {
    function navigate() {
      const next = currentPage();
      setPage(next);
      if (next === "performance") setShowPerformance(true);
      window.scrollTo(0, 0);
    }
    window.addEventListener("hashchange", navigate);
    return () => window.removeEventListener("hashchange", navigate);
  }, []);
  return <div className="investor">
    <header><div className="iv-wrap iv-bar">
      <a className="iv-logo" href="#overview" aria-label="PAISA home">
        <svg width="34" height="34" viewBox="0 0 36 36" aria-hidden="true">
          <rect width="36" height="36" rx="10" fill="#8cf2c6"/>
          <path d="M9 26V16M17 26V11M25 26V6" stroke="#0b3632" strokeWidth="4"/>
        </svg>PAISA
      </a>
      <nav aria-label="Investor sections">{pages.map(([id, name, icon]) =>
        <a href={"#" + id} key={id} aria-current={page === id ? "page" : undefined}>
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={icon}/></svg>
          {name}
        </a>)}</nav>
      <StockPicker symbols={symbols} symbol={symbol} onChoose={setSelected} />
    </div></header>
    <main className="iv-wrap">
      {discovery.status === "loading" ? <State resource={discovery} name="Stocks" /> :
        <Stock key={symbol} client={client} symbol={symbol} page={page} showPerformance={showPerformance} discovery={discovery} />}
    </main>
    <footer>Academic simulation · Not professional financial advice</footer>
  </div>;
}

function Stock({ client, symbol, page, discovery, showPerformance }: ClientProps & {
  symbol: string; page: ReturnType<typeof currentPage>; showPerformance: boolean;
  discovery: Resource<Awaited<ReturnType<typeof discover>>>;
}) {
  const company = companies.get(symbol);
  const run = discovery.data?.get(symbol);
  const [requestedReplay, setRequestedReplay] = useState(false);
  const history = useResource(useCallback(async (s) => run ? market(client, s, run) : null,
    [client, run]), !!run);
  const prices = run ? history : { ...history, data: null, status: "unavailable" as const, retry: discovery.retry };
  const prediction = useResource(useCallback(s => forecast(client, s, symbol), [client, symbol]));
  const { status, retry } = prediction;
  useEffect(() => {
    if (status !== "error" && status !== "unavailable") return;
    function recover() {
      if (!document.hidden && ["overview", "predictions"].includes(currentPage())) retry();
    }
    document.addEventListener("visibilitychange", recover);
    window.addEventListener("hashchange", recover);
    return () => {
      document.removeEventListener("visibilitychange", recover);
      window.removeEventListener("hashchange", recover);
    };
  }, [status, retry]);
  const news = useResource(useCallback(async (signal: AbortSignal) => {
    const data = await client.getNews(symbol, 5, signal);
    const linked = data.articles.filter(a => a.linked_to_ticker).slice(0,5);
    return linked.length ? linked : null;
  }, [client, symbol]));
  const performance = useResource(useCallback((s) => comparison(client, s, symbol), [client, symbol]), showPerformance || requestedReplay);
  const pack = performance.data;
  const curves = useResource(useCallback((s: AbortSignal) => series(client, pack!, s), [client, pack]), showPerformance && !!pack);
  const noData = [prices, prediction, news].every(r => !r.data && r.status !== "loading");
  const lastPriceDate = prices.data?.data_date_range.end ?? prices.data?.rows.at(-1)?.date ?? null;
  const lastForecastTime = prediction.data?.generated_at ?? null;
  const lastNewsRefresh = news.data?.[0]?.available_at ?? news.data?.[0]?.published_at ?? null;
  return <>
      <FreshnessStrip
        client={client}
        lastPriceDate={lastPriceDate}
        lastForecastTime={lastForecastTime}
        lastNewsRefresh={lastNewsRefresh}
      />
      <div className="iv-stock">
        <div className="iv-company">
          {company && <svg width="58" height="58" viewBox="0 0 60 60" aria-hidden="true">
            <rect width="60" height="60" rx="16" fill="#d8f1eb"/>
            <path fill="#00735e" d="M30 9C26 17 15 27 15 36a15 15 0 0 0 30 0C45 27 34 17 30 9Z"/>
            <path d="M21 36q0 7 7 9" stroke="white" fill="none" strokeWidth="3" strokeLinecap="round"/>
          </svg>}
          <div><h1>{symbol} <span>PSX</span></h1>
            {company && <strong>{company.name}</strong>}
            <small>Pakistan Stock Exchange{company && " · " + company.sector}</small>
          </div>
        </div>
        <Quote prices={prices} />
      </div>
      {noData && <p className="iv-warning">Check that the PAISA API is running and verified {symbol} data is configured. Retry each section once available.</p>}
      {page === "overview" && <>
        <div className="iv-grid">
          <MarketChart prices={prices} />
          <aside><Prediction client={client} result={prediction} brief /></aside>
        </div>
        <News symbol={symbol} articles={news} brief />
      </>}
      {page === "predictions" && <>
        <Prediction client={client} result={prediction} />
        <Replay client={client} comparison={performance} onRequest={() => setRequestedReplay(true)} />
      </>}
      {page === "performance" && <Performance comparison={performance} curves={curves} />}
      {page === "news" && <News symbol={symbol} articles={news} />}
  </>;
}
