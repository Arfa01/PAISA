import { useCallback, useEffect, useState } from "react";
import type { PaisaApiClient } from "../api/client";
import { comparison, forecast, market, series } from "./data";
import { useResource } from "./useResource";
import { Quote, MarketChart, Session } from "./Market";
import { Prediction } from "./Prediction";
import { Performance } from "./Performance";
import { News } from "./News";
import { Replay } from "./Replay";
import "./investor.css";

const pages = [
  ["overview", "Overview", "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z"],
  ["predictions", "AI Predictions", "M10 3q1 8 9 9-8 1-9 9-1-8-9-9 8-1 9-9ZM19 1v6m-3-3h6"],
  ["performance", "AI Performance", "M3 3v18h18M7 15l4-5 4 3 6-8M16 5h5v5"],
  ["news", "News & Sentiment", "M5 5H2v14q0 2 3 2h14q2 0 2-2V3H6v15M10 8h7m-7 4h7m-7 4h4"],
] as const;
function currentPage() {
  return pages.find(([id]) => window.location.hash === "#" + id)?.[0] ?? "overview";
}

export function Investor({ client }: { client: PaisaApiClient }) {
  const [page, setPage] = useState(currentPage);
  const [showPerformance, setShowPerformance] = useState(page === "performance");
  const [requestedReplay, setRequestedReplay] = useState(false);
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
  const prices = useResource(useCallback((s) => market(client, s), [client]));
  const prediction = useResource(useCallback((s) => forecast(client, s), [client]));
  const news = useResource(useCallback(async (signal: AbortSignal) => {
    const data = await client.getNews("OGDC", 5, signal);
    const linked = data.articles.filter(a => a.linked_to_ticker).slice(0,5);
    return linked.length ? linked : null;
  }, [client]));
  const performance = useResource(useCallback((s) => comparison(client, s), [client]), showPerformance || requestedReplay);
  const pack = performance.data;
  const curves = useResource(useCallback((s: AbortSignal) => series(client, pack!, s), [client, pack]), showPerformance && !!pack);
  const noData = [prices, prediction, news].every(r => !r.data && r.status !== "loading");
  return <div className="investor">
    <header><div className="iv-wrap iv-bar">
      <a className="iv-logo" href="#overview" aria-label="PAISA home">
        <svg width="35" height="35" viewBox="0 0 36 36" aria-hidden="true" fill="none">
          <rect width="36" height="36" rx="10" fill="#006d58"/>
          <path d="M8 25V18M15 25V14M22 25V19" stroke="#a0f0bc" strokeWidth="3"/>
          <path d="m7 15 8-6 6 4 8-7m-6 0h6v6" stroke="white" strokeWidth="2.3" strokeLinejoin="round"/>
        </svg>PAISA
      </a>
      <nav aria-label="Investor sections">{pages.map(([id, name, icon]) =>
        <a href={"#" + id} key={id} aria-current={page === id ? "page" : undefined}>
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinejoin="round" aria-hidden="true"><path d={icon}/></svg>
          {name}
        </a>)}</nav>
      <a className="iv-research" href="/research">Research Dashboard ↗</a>
    </div></header>
    <main className="iv-wrap">
      <div className="iv-stock">
        <div className="iv-company">
          <svg width="58" height="58" viewBox="0 0 60 60" aria-hidden="true">
            <rect width="60" height="60" rx="16" fill="#d8f1eb"/>
            <path fill="#00735e" d="M30 9C26 17 15 27 15 36a15 15 0 0 0 30 0C45 27 34 17 30 9Z"/>
            <path d="M21 36q0 7 7 9" stroke="white" fill="none" strokeWidth="3" strokeLinecap="round"/>
          </svg>
          <div><h1>OGDC <span>PSX</span></h1>
            <strong>Oil &amp; Gas Development Company Limited</strong>
            <small>Pakistan Stock Exchange · Oil &amp; Gas Exploration</small>
          </div>
        </div>
        {page === "overview" && <Quote prices={prices} />}
      </div>
      {noData && <p className="iv-warning">Check that the PAISA API is running and verified OGDC data is configured. Retry each section once available.</p>}
      {page === "overview" && <>
        <div className="iv-grid">
          <MarketChart prices={prices} />
          <aside><Prediction client={client} result={prediction} brief /><Session prices={prices} /></aside>
        </div>
        <News articles={news} brief />
      </>}
      {page === "predictions" && <>
        <Prediction client={client} result={prediction} />
        <Replay client={client} comparison={performance} onRequest={() => setRequestedReplay(true)} />
      </>}
      {page === "performance" && <Performance comparison={performance} curves={curves} />}
      {page === "news" && <News articles={news} />}
    </main>
    <footer>Academic simulation · Not professional financial advice</footer>
  </div>;
}
