"""GDELT headline classification, cutoff alignment, and daily sentiment features.

Task 1 (sentiment vs price-only experiment) uses GDELT GKG v2 headlines scored
with the pinned FinBERT revision.  This module implements:
  1. Deterministic HTML unescaping and high-precision company/sector/macro
     tagging from headline + GDELT metadata (never fetching article URLs).
  2. Earliest-timestamp deduplication by URL and by normalized headline.
  3. Strict pre-open cutoff alignment (default 08:00 PKT = 03:00 UTC, at least
     1 hour before PSX open across Mon-Thu, Friday, and Ramadan schedules)
     with weekend/holiday rollover to the next trading day.
  4. Causal daily feature aggregation (mean score, log(1+count), no-news flag,
     and 3-session half-life exponential decay; zero before first article; no
     interpolation).

Relaxed timing assumption (documented experiment setting, separate from the
frozen October contemporaneous-evidence policy): GDELT's UTC ``DATE`` timestamp
is treated as the time the headline became public.

Academic simulation; not financial advice.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import html
import math
import re
from typing import Iterable, Mapping, Sequence

import pandas as pd

PKT = timezone(timedelta(hours=5))
DEFAULT_CUTOFF_PKT = time(8, 0, 0)  # 08:00 PKT = 03:00 UTC (>= 1h before PSX open)
DEFAULT_DECAY_HALF_LIFE_SESSIONS = 3.0
EXPERIMENT_TIMING_POLICY = (
    "fixed_0800_pkt_pre_open_gdelt_seen_time"
)

TARGET_COMPANIES: tuple[str, ...] = ("OGDC", "PPL", "MARI", "POL")
FEATURE_GROUPS: tuple[str, ...] = ("company", "sector", "macro")

_PK_DOMAINS_RE = re.compile(
    r"(?:^|\.)(?:dawn\.com|brecorder\.com|tribune\.com\.pk|thenews\.com\.pk|"
    r"geo\.tv|arynews\.tv|pakistantoday\.com\.pk|mettisglobal\.news|"
    r"nation\.com\.pk|samaa\.tv|dunyanews\.tv|app\.com\.pk|propakistani\.pk|"
    r"businessrecorder\.com|pakistanobserver\.net|dailytimes\.com\.pk)$",
    re.IGNORECASE,
)
_PK_CONTEXT_RE = re.compile(
    r"\b(?:pakistan|pakistani|psx|kse-?100|karachi\s+stock|karachi|islamabad|"
    r"state\s+bank\s+of\s+pakistan|pkr|pakistani\s+rupee|"
    r"ogdc|ogdcl|sngpl|ssgc|sui\s+northern|sui\s+southern|"
    r"oil\s+and\s+gas\s+regulatory\s+authority)\b",
    re.IGNORECASE,
)

# High-precision company patterns (recomputed in Python from unescaped titles + orgs)
_OGDC_SYMBOL_RE = re.compile(r"\bogdcl?\b", re.IGNORECASE)
_OGDC_EXCLUDE_RE = re.compile(r"decarboni[sz]ation\s+charter", re.IGNORECASE)
_OGDC_NAME_RE = re.compile(
    r"oil\s*(?:and|&)\s*gas\s+development\s+(?:company|co\.?|corp|ltd|limited)\b",
    re.IGNORECASE,
)

_PPL_NAME_RE = re.compile(r"\bpakistan\s+petroleum(?:\s+(?:limited|ltd))?\b", re.IGNORECASE)
_PPL_DEALERS_EXCLUDE_RE = re.compile(
    r"\bpakistan\s+petroleum\s+dealers\b", re.IGNORECASE
)
_PPL_SYMBOL_RE = re.compile(r"\bppl\b", re.IGNORECASE)
_PPL_US_EXCLUDE_RE = re.compile(
    r"\b(?:ppl\s+corp(?:oration)?|pennsylvania\s+power|allentown|kentucky\s+utilities|"
    r"louisville\s+gas|rhode\s+island\s+energy|nyse:\s*ppl)\b",
    re.IGNORECASE,
)

_MARI_NAME_RE = re.compile(
    r"\b(?:mari\s+petroleum|mari\s+energies|mari\s+gas)\b",
    re.IGNORECASE,
)
_MARI_SYMBOL_RE = re.compile(r"\bmpcl\b", re.IGNORECASE)

_POL_NAME_RE = re.compile(r"\bpakistan\s+oil\s*fields?(?:\s+(?:limited|ltd))?\b", re.IGNORECASE)
_POL_SYMBOL_RE = re.compile(r"\bpol\b", re.IGNORECASE)
_POL_COMPANY_CUE_RE = re.compile(
    r"\b(?:pakistan\s+oil\s*fields?|attock|shares?|profit|profits|dividend|"
    r"earnings?|eps|payout|board|agm|quarterly|annual\s+results?|financial\s+results?|"
    r"psx|kse-?100|stock\s+exchange|brokerage|analyst|ogdc|ppl|mari)\b",
    re.IGNORECASE,
)
_POL_PRODUCTS_RE = re.compile(
    r"\bpol\s+(?:products?|prices?|rates?|import|imports|sales|levy|taxes?|dealers?|consumption)\b",
    re.IGNORECASE,
)

_SECTOR_ENERGY_RE = re.compile(
    r"(?:oil\s*(?:and|&)\s*gas|crude\s+oil|\bbrent\b|petroleum|natural\s+gas|"
    r"\br?lng\b|circular\s+debt|gas\s+tariff|petroleum\s+levy|fuel\s+price|"
    r"petrol\s+price|diesel\s+price|\bpol\s+(?:prices?|products?|rates?|sales|levy)\b|"
    r"refinery|exploration\s+and\s+production|"
    r"\bogra\b|\bsngpl\b|\bssgc\b|sui\s+northern|sui\s+southern|"
    r"pakistan\s+state\s+oil|\bpso\b|attock\s+refinery|hubco|energy\s+sector|"
    r"power\s+sector|gas\s+discovery|oil\s+discovery|hydrocarbon|offshore\s+drilling)",
    re.IGNORECASE,
)
_MACRO_PK_RE = re.compile(
    r"(?:pakistan\s+stock\s+exchange|\bpsx\b|kse-?100|state\s+bank\s+of\s+pakistan|"
    r"monetary\s+policy|policy\s+rate|interest\s+rate|inflation|\bcpi\b|\bimf\b|"
    r"international\s+monetary\s+fund|exchange\s+rate|\brupee\b|forex\s+reserves|"
    r"foreign\s+exchange\s+reserves|current\s+account|trade\s+deficit|fiscal\s+deficit|"
    r"federal\s+budget|mini-?budget|finance\s+bill|sovereign\s+rating|moody|fitch|"
    r"eurobond|sukuk|t-?bill|treasury\s+bill|gdp\s+growth|"
    r"large[- ]scale\s+manufacturing|\blsm\b|remittances|privati[sz]ation)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ClassifiedHeadline:
    """One deduplicated GDELT headline with recomputed group flags."""

    title_id: str
    seen_utc: datetime
    url: str
    source_domain: str
    page_title: str
    v2_tone_overall: float | None
    match_ogdc: bool
    match_ppl: bool
    match_mari: bool
    match_pol: bool
    match_sector_energy: bool
    match_macro_pk: bool

    def matches_company(self, ticker: str) -> bool:
        key = ticker.upper()
        if key == "OGDC":
            return self.match_ogdc
        if key == "PPL":
            return self.match_ppl
        if key == "MARI":
            return self.match_mari
        if key == "POL":
            return self.match_pol
        raise ValueError(f"Unsupported company ticker: {ticker}")


def clean_headline(raw_title: str | None) -> str:
    """HTML-unescape and collapse whitespace without altering meaning."""

    if not raw_title:
        return ""
    unescaped = html.unescape(str(raw_title))
    # Run twice in case of double-encoded entities like &amp;quot;
    unescaped = html.unescape(unescaped)
    return " ".join(unescaped.split()).strip()


def normalize_title_key(title: str) -> str:
    """Casefolded canonical key for identical-title deduplication."""

    return clean_headline(title).casefold()


def compute_title_id(title: str) -> str:
    """Stable SHA-256 identifier for a unique cleaned headline."""

    canonical = normalize_title_key(title)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def parse_gdelt_utc(value: str | int) -> datetime:
    """Parse GDELT 14-digit YYYYMMDDHHMMSS integer/string into UTC datetime."""

    text = str(value).strip()
    if len(text) != 14 or not text.isdigit():
        raise ValueError(f"Invalid GDELT DATE timestamp: {value!r}")
    return datetime.strptime(text, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)


def parse_v2_tone_overall(v2_tone: str | None) -> float | None:
    if not v2_tone:
        return None
    head = str(v2_tone).split(",", 1)[0].strip()
    try:
        val = float(head)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def has_pakistan_context(
    *, title: str, v2_organizations: str, source_domain: str
) -> bool:
    if source_domain and _PK_DOMAINS_RE.search(source_domain):
        return True
    combined = f"{title} {v2_organizations}"
    return _PK_CONTEXT_RE.search(combined) is not None


def classify_flags(
    *,
    title: str,
    v2_organizations: str = "",
    source_domain: str = "",
) -> dict[str, bool]:
    """Recompute strict company, sector, and macro flags in Python.

    All company, sector, and macro topic terms are matched strictly on the
    cleaned headline only (never V2Organizations).  Pakistan context may come
    from the headline, V2Organizations, or a Pakistani news domain.
    """

    cleaned = clean_headline(title)
    orgs = str(v2_organizations or "")
    domain = str(source_domain or "").strip().lower()
    pk = has_pakistan_context(
        title=cleaned, v2_organizations=orgs, source_domain=domain
    )

    match_ogdc = bool(
        not _OGDC_EXCLUDE_RE.search(cleaned)
        and (
            _OGDC_SYMBOL_RE.search(cleaned)
            or (pk and _OGDC_NAME_RE.search(cleaned))
        )
    )

    match_ppl = bool(
        not _PPL_DEALERS_EXCLUDE_RE.search(cleaned)
        and (
            _PPL_NAME_RE.search(cleaned)
            or (
                pk
                and _PPL_SYMBOL_RE.search(cleaned)
                and not _PPL_US_EXCLUDE_RE.search(cleaned)
            )
        )
    )

    match_mari = bool(
        _MARI_NAME_RE.search(cleaned)
        or (pk and _MARI_SYMBOL_RE.search(cleaned))
    )

    match_pol = bool(
        _POL_NAME_RE.search(cleaned)
        or (
            pk
            and _POL_SYMBOL_RE.search(cleaned)
            and _POL_COMPANY_CUE_RE.search(cleaned)
            and not _POL_PRODUCTS_RE.search(cleaned)
        )
    )

    match_sector_energy = bool(pk and _SECTOR_ENERGY_RE.search(cleaned))
    match_macro_pk = bool(pk and _MACRO_PK_RE.search(cleaned))

    return {
        "match_ogdc": match_ogdc,
        "match_ppl": match_ppl,
        "match_mari": match_mari,
        "match_pol": match_pol,
        "match_sector_energy": match_sector_energy,
        "match_macro_pk": match_macro_pk,
    }


def is_english_like_headline(title: str) -> bool:
    """Reject clearly non-Latin headlines (Russian/Arabic/etc.) before FinBERT."""

    letters = [ch for ch in title if ch.isalpha()]
    if len(letters) < 6:
        return False
    ascii_letters = sum(1 for ch in letters if "a" <= ch.lower() <= "z")
    return (ascii_letters / len(letters)) >= 0.80


DEFAULT_TITLE_DEDUP_WINDOW_DAYS = 3


def classify_and_deduplicate_rows(
    rows: Iterable[Mapping[str, object]],
    *,
    min_title_length: int = 10,
    title_dedup_window_days: int = DEFAULT_TITLE_DEDUP_WINDOW_DAYS,
) -> list[ClassifiedHeadline]:
    """Unescape, re-tag, and deduplicate by URL and identical title (3-day window).

    Sorted ascending by ``seen_utc`` first so deduplication always keeps the
    earliest observed timestamp.  Exact URLs are deduplicated globally;
    identical headlines are deduplicated only within ``title_dedup_window_days``
    (default 3 days) so recurring daily headlines across weeks/years still count.
    """

    parsed: list[ClassifiedHeadline] = []
    for raw in rows:
        title = clean_headline(str(raw.get("page_title") or ""))
        if len(title) < min_title_length or not is_english_like_headline(title):
            continue
        url = str(raw.get("url") or "").strip()
        if not url:
            continue
        domain = str(raw.get("source_domain") or "").strip().lower()
        orgs = str(raw.get("v2_organizations") or "")
        flags = classify_flags(
            title=title, v2_organizations=orgs, source_domain=domain
        )
        if not any(flags.values()):
            continue
        seen_utc = parse_gdelt_utc(str(raw["gdelt_date"]))
        parsed.append(
            ClassifiedHeadline(
                title_id=compute_title_id(title),
                seen_utc=seen_utc,
                url=url,
                source_domain=domain,
                page_title=title,
                v2_tone_overall=parse_v2_tone_overall(
                    str(raw.get("v2_tone") or "")
                ),
                match_ogdc=flags["match_ogdc"],
                match_ppl=flags["match_ppl"],
                match_mari=flags["match_mari"],
                match_pol=flags["match_pol"],
                match_sector_energy=flags["match_sector_energy"],
                match_macro_pk=flags["match_macro_pk"],
            )
        )

    parsed.sort(key=lambda item: (item.seen_utc, item.url.casefold(), item.title_id))

    dedup_window = timedelta(days=title_dedup_window_days)
    seen_urls: set[str] = set()
    last_kept_by_title: dict[str, datetime] = {}
    deduped: list[ClassifiedHeadline] = []
    for item in parsed:
        url_key = item.url.casefold()
        if url_key in seen_urls:
            continue
        prev_seen = last_kept_by_title.get(item.title_id)
        if prev_seen is not None and (item.seen_utc - prev_seen) <= dedup_window:
            continue
        seen_urls.add(url_key)
        last_kept_by_title[item.title_id] = item.seen_utc
        deduped.append(item)
    return deduped


def cutoff_utc_for_trading_day(
    trading_day: date, *, cutoff_pkt: time = DEFAULT_CUTOFF_PKT
) -> datetime:
    """Return the strict UTC cutoff instant for predicting ``trading_day``."""

    local_dt = datetime.combine(trading_day, cutoff_pkt, tzinfo=PKT)
    return local_dt.astimezone(timezone.utc)


def assign_trading_day(
    seen_utc: datetime,
    sorted_trading_days: Sequence[date],
    *,
    cutoff_pkt: time = DEFAULT_CUTOFF_PKT,
) -> date | None:
    """Assign an article to the earliest trading day whose cutoff is > seen_utc.

    Strict inequality ``seen_utc < cutoff_utc(D)`` ensures an article at or
    after the cutoff (e.g. 08:00:00 or 08:01:00 PKT on day D) NEVER reaches
    day D and instead rolls to the next trading day.  Weekends and holidays
    automatically roll to the next trading day in ``sorted_trading_days``.
    """

    if seen_utc.tzinfo is None:
        raise ValueError("seen_utc must be timezone-aware")
    utc_dt = seen_utc.astimezone(timezone.utc)
    if not sorted_trading_days:
        return None

    # Binary search over trading days using their UTC cutoffs
    lo = 0
    hi = len(sorted_trading_days)
    while lo < hi:
        mid = (lo + hi) // 2
        if utc_dt < cutoff_utc_for_trading_day(
            sorted_trading_days[mid], cutoff_pkt=cutoff_pkt
        ):
            hi = mid
        else:
            lo = mid + 1
    if lo >= len(sorted_trading_days):
        return None
    return sorted_trading_days[lo]


def build_daily_news_features(
    *,
    ticker: str,
    trading_days: Sequence[date],
    headlines: Sequence[ClassifiedHeadline],
    title_scores: Mapping[str, float],
    cutoff_pkt: time = DEFAULT_CUTOFF_PKT,
    half_life_sessions: float = DEFAULT_DECAY_HALF_LIFE_SESSIONS,
) -> pd.DataFrame:
    """Build causal daily news features for one stock across ``trading_days``.

    Columns generated for each group in ``("company", "sector", "macro")``:
      - ``{group}_mean_score``: mean FinBERT score (pos - neg) on that day's bucket (0 if no news)
      - ``{group}_log_count``: ``log(1 + count)``
      - ``{group}_no_news``: ``1.0`` if count == 0 else ``0.0``
      - ``{group}_decayed_score``: causal exponential decay (half-life = 3 sessions), 0 before first article
      - ``{group}_decayed_log_count``: causal exponential decay of log_count, 0 before first article
    """

    if half_life_sessions <= 0:
        raise ValueError("half_life_sessions must be positive")
    sorted_days = sorted(dict.fromkeys(trading_days))
    if not sorted_days:
        raise ValueError("trading_days must not be empty")

    decay = 0.5 ** (1.0 / half_life_sessions)

    buckets: dict[str, dict[date, list[float]]] = {
        group: {day: [] for day in sorted_days} for group in FEATURE_GROUPS
    }
    counts_only: dict[str, dict[date, int]] = {
        group: {day: 0 for day in sorted_days} for group in FEATURE_GROUPS
    }

    for item in headlines:
        assigned = assign_trading_day(
            item.seen_utc, sorted_days, cutoff_pkt=cutoff_pkt
        )
        if assigned is None:
            continue
        score = title_scores.get(item.title_id)
        if item.matches_company(ticker):
            counts_only["company"][assigned] += 1
            if score is not None:
                buckets["company"][assigned].append(float(score))
        if item.match_sector_energy:
            counts_only["sector"][assigned] += 1
            if score is not None:
                buckets["sector"][assigned].append(float(score))
        if item.match_macro_pk:
            counts_only["macro"][assigned] += 1
            if score is not None:
                buckets["macro"][assigned].append(float(score))

    records: list[dict[str, object]] = []
    prev_decayed_score = {group: 0.0 for group in FEATURE_GROUPS}
    prev_decayed_log_count = {group: 0.0 for group in FEATURE_GROUPS}
    seen_first = {group: False for group in FEATURE_GROUPS}

    for day in sorted_days:
        row: dict[str, object] = {"target_date": day}
        for group in FEATURE_GROUPS:
            day_scores = buckets[group][day]
            day_count = counts_only[group][day]
            log_count = math.log1p(day_count)
            no_news = 1.0 if day_count == 0 else 0.0
            mean_score = (
                sum(day_scores) / len(day_scores) if day_scores else 0.0
            )

            if day_count > 0:
                if not seen_first[group]:
                    decayed_score = mean_score if day_scores else 0.0
                    decayed_log_count = log_count
                    seen_first[group] = True
                else:
                    if day_scores:
                        decayed_score = (
                            decay * prev_decayed_score[group]
                            + (1.0 - decay) * mean_score
                        )
                    else:
                        decayed_score = decay * prev_decayed_score[group]
                    decayed_log_count = (
                        decay * prev_decayed_log_count[group] + log_count
                    )
            else:
                if seen_first[group]:
                    decayed_score = decay * prev_decayed_score[group]
                    decayed_log_count = decay * prev_decayed_log_count[group]
                else:
                    decayed_score = 0.0
                    decayed_log_count = 0.0

            prev_decayed_score[group] = decayed_score
            prev_decayed_log_count[group] = decayed_log_count

            row[f"{group}_raw_count"] = day_count
            row[f"{group}_mean_score"] = mean_score
            row[f"{group}_log_count"] = log_count
            row[f"{group}_no_news"] = no_news
            row[f"{group}_decayed_score"] = decayed_score
            row[f"{group}_decayed_log_count"] = decayed_log_count
        records.append(row)

    return pd.DataFrame(records)


def join_news_to_price_rows(
    price_df: pd.DataFrame,
    news_df: pd.DataFrame,
    *,
    feature_date_col: str = "feature_date",
    target_date_col: str = "target_date",
) -> pd.DataFrame:
    """Join daily news features onto price-feature rows strictly by ``target_date``.

    Each price row at ``feature_date = D-1`` predicts ``target_date = D``.
    News features keyed by ``target_date = D`` contain only headlines seen
    strictly before ``08:00 PKT`` on ``D`` (including overnight/weekend news
    after ``D-1`` close).  Joining on ``target_date`` (never ``feature_date``)
    ensures every row predicting ``D`` uses prices up to ``D-1`` and pre-open
    news up to ``08:00 PKT`` on ``D``.
    """

    if feature_date_col not in price_df.columns or target_date_col not in price_df.columns:
        raise ValueError(
            f"price_df must contain both '{feature_date_col}' and '{target_date_col}'"
        )
    if target_date_col not in news_df.columns:
        raise ValueError(f"news_df must contain '{target_date_col}'")

    left = price_df.copy()
    right = news_df.copy()
    left["_join_target_date"] = pd.to_datetime(left[target_date_col]).dt.date
    left_feat_dates = pd.to_datetime(left[feature_date_col]).dt.date
    if (left_feat_dates >= left["_join_target_date"]).any():
        raise ValueError("Every price row must satisfy feature_date < target_date")
    right["_join_target_date"] = pd.to_datetime(right[target_date_col]).dt.date
    if right["_join_target_date"].duplicated().any():
        raise ValueError("news_df must have at most one row per target_date")

    right_cols = ["_join_target_date"] + [
        c for c in right.columns if c not in (target_date_col, "_join_target_date")
    ]
    merged = left.merge(right[right_cols], on="_join_target_date", how="left", validate="many_to_one")
    return merged.drop(columns=["_join_target_date"])


def news_feature_columns(*, include_sentiment: bool) -> tuple[str, ...]:
    """Return ordered feature column names for count-only or full-news arms."""

    cols: list[str] = []
    for group in FEATURE_GROUPS:
        cols.extend(
            [
                f"{group}_log_count",
                f"{group}_no_news",
                f"{group}_decayed_log_count",
            ]
        )
        if include_sentiment:
            cols.extend([f"{group}_mean_score", f"{group}_decayed_score"])
    return tuple(cols)
