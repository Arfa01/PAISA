import type { NewsArticle } from "../api/types";
import { formatDate, humanize } from "../utils/format";
import { State, type Resource } from "./resource";

export function News({ articles, symbol, brief = false }: { symbol: string; articles: Resource<NewsArticle[]>; brief?: boolean }) {
  const items = articles.data ?? [];
  const scored = items.filter(a => a.sentiment);
  const dates = scored.flatMap(a => a.published_at ? [a.published_at] : []).sort();
  return <section className="iv-card iv-news">
    <div className="iv-row">
      <h2>{brief ? symbol + " headlines" : "News & Sentiment"}</h2>
      {brief && <a href="#news">View all →</a>}
    </div>
    {!items.length ? <State name="News" resource={articles} empty="No linked headlines available." /> : <>
      {!brief && <>
        <p>Article sentiment gives context only. It does not establish what the forecast uses or how the wider market feels.</p>
        {scored.length >= 2 ? <>
          <div className="iv-tags">{(["positive", "neutral", "negative"] as const).map(label =>
            <span key={label} className={label}>{humanize(label)} · {scored.filter(a => a.sentiment?.label === label).length}</span>)}</div>
          <p>{scored.length} of {items.length} displayed articles scored · {dates.length === scored.length
            ? formatDate(dates[0]) + " – " + formatDate(dates.at(-1)) : "Publication period incomplete"}</p>
        </> : <div className="iv-state">Sentiment summary unavailable. Fewer than two articles scored.<button onClick={articles.retry}>Retry</button></div>}
      </>}
      {items.slice(0, brief ? 2 : 5).map(a => <article key={a.article_id}>
        <div><small>{a.source_name} · {a.published_at ? "Published " + formatDate(a.published_at) :
            "Publication date unavailable" + (a.available_at ? " · Available " + formatDate(a.available_at) : "")}</small>
          <h3>{a.url && /^https?:\/\//i.test(a.url)
            ? <a href={a.url} target="_blank" rel="noopener noreferrer">{a.title} ↗</a> : a.title}</h3></div>
        {!brief && (a.sentiment ? <span className={a.sentiment.label}>{humanize(a.sentiment.label)}</span> : <small>Sentiment unavailable</small>)}
      </article>)}
    </>}
  </section>;
}
