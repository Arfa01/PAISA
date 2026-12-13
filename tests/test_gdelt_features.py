"""Unit and leakage-safety tests for GDELT headline features (Task 1)."""

from __future__ import annotations

from datetime import date, datetime, timezone
import math

import pandas as pd
import pytest

from paisa.sentiment.gdelt_features import (
    DEFAULT_CUTOFF_PKT,
    PKT,
    assign_trading_day,
    build_daily_news_features,
    classify_and_deduplicate_rows,
    classify_flags,
    clean_headline,
    compute_title_id,
    cutoff_utc_for_trading_day,
    join_news_to_price_rows,
    news_feature_columns,
)


def _row(
    *,
    gdelt_date: str,
    title: str,
    url: str,
    domain: str = "dawn.com",
    orgs: str = "",
) -> dict[str, object]:
    return {
        "gdelt_date": gdelt_date,
        "url": url,
        "source_domain": domain,
        "v2_tone": "1.2,2.0,0.8",
        "v2_organizations": orgs,
        "page_title": title,
    }


def test_html_unescape_decodes_entities():
    raw = "Oil &amp; Gas Development Co&#39;s &quot;record&quot; profit"
    assert clean_headline(raw) == 'Oil & Gas Development Co\'s "record" profit'


def test_company_flag_precision_rules():
    # US PPL Corp must NOT match Pakistan Petroleum Limited
    us_ppl = classify_flags(
        title="PPL Corp reports Q3 utility earnings in Pennsylvania",
        v2_organizations="PPL Corp,10",
        source_domain="reuters.com",
    )
    assert us_ppl["match_ppl"] is False

    # Bare PPL with Pakistan context MUST match
    pk_ppl = classify_flags(
        title="PPL discovers gas reserves in Sindh",
        v2_organizations="",
        source_domain="dawn.com",
    )
    assert pk_ppl["match_ppl"] is True

    # Pakistani "POL prices" / "POL products" must NOT match Pakistan Oilfields Ltd
    pol_products = classify_flags(
        title="Government hikes POL prices by Rs 5 per litre across Pakistan",
        v2_organizations="OGRA,10",
        source_domain="brecorder.com",
    )
    assert pol_products["match_pol"] is False
    assert pol_products["match_sector_energy"] is True

    # Bare POL with company cue + Pakistan context MUST match
    pol_company = classify_flags(
        title="POL posts higher quarterly profit and announces Rs 25 dividend on PSX",
        v2_organizations="",
        source_domain="brecorder.com",
    )
    assert pol_company["match_pol"] is True

    # Generic "oil and gas development" without company/co + Pakistan context must NOT match OGDC
    generic_ogd = classify_flags(
        title="Offshore oil and gas development expands in North Sea",
        v2_organizations="",
        source_domain="reuters.com",
    )
    assert generic_ogd["match_ogdc"] is False

    # OGDC / OGDCL and "Oil and Gas Development Company" with PK context MUST match
    ogdc_full = classify_flags(
        title="Oil and Gas Development Company reports new discovery in KP",
        v2_organizations="",
        source_domain="dawn.com",
    )
    assert ogdc_full["match_ogdc"] is True
    assert classify_flags(title="OGDCL announces interim dividend", source_domain="geo.tv")["match_ogdc"] is True

    # Mari Petroleum and renamed Mari Energies MUST match MARI
    assert classify_flags(title="Mari Energies announces gas discovery", source_domain="dawn.com")["match_mari"] is True
    assert classify_flags(title="Mari Petroleum quarterly earnings rise", source_domain="brecorder.com")["match_mari"] is True

    # Regression checks from real GDELT audit: Indian rupee, Polish "ogra", COP28 OGDC charter
    assert classify_flags(
        title="Indian Rupee weakens further as FIIs keep paring stake",
        source_domain="fxstreet.com",
    )["match_macro_pk"] is False
    assert classify_flags(
        title="Jak Berlin ogra Tuska",
        source_domain="gazetapolska.pl",
    )["match_sector_energy"] is False
    assert classify_flags(
        title="50 oil and gas companies sign Oil and Gas Decarbonization Charter (OGDC) at COP28",
        source_domain="oilreviewmiddleeast.com",
    )["match_ogdc"] is False

    # Checkpoint 2 fixes: headline-only for company, sector, and macro topics + PPL dealers exclusion
    assert classify_flags(
        title="Pakistan Petroleum Dealers Association threatens strike",
        v2_organizations="Pakistan Petroleum Dealers Association,10",
        source_domain="dawn.com",
    )["match_ppl"] is False
    # Company mentioned only in V2Organizations (NOT headline) must NOT match company flag
    org_only_company = classify_flags(
        title="Stocks rebound on institutional buying binge",
        v2_organizations="Pakistan Petroleum Limited,100;Mari Petroleum,200;Pakistan Oilfields,300;OGDC,400",
        source_domain="thenews.com.pk",
    )
    assert org_only_company["match_ogdc"] is False
    assert org_only_company["match_ppl"] is False
    assert org_only_company["match_mari"] is False
    assert org_only_company["match_pol"] is False
    # Non-economic headline with energy/macro org in V2Organizations must NOT match sector/macro
    hockey = classify_flags(
        title="NBP edge WAPDA to win third CNS hockey title",
        v2_organizations="Mari Petroleum,10;Oil and Gas Regulatory Authority,50;International Monetary Fund,90",
        source_domain="thenews.com.pk",
    )
    assert hockey["match_mari"] is False
    assert hockey["match_sector_energy"] is False
    assert hockey["match_macro_pk"] is False


def test_deduplication_three_day_window_keeps_recurring_headlines():
    rows = [
        _row(
            gdelt_date="20240110020000",
            title="PSX closes higher on institutional buying",
            url="https://dawn.com/news/1",
        ),
        _row(
            gdelt_date="20240112020000",  # 2 days later (<= 3 days) -> deduped
            title="PSX closes higher on institutional buying",
            url="https://dawn.com/news/2",
        ),
        _row(
            gdelt_date="20240120020000",  # 10 days later (> 3 days) -> kept!
            title="PSX closes higher on institutional buying",
            url="https://dawn.com/news/3",
        ),
        _row(
            gdelt_date="20250120020000",  # 1 year later -> kept!
            title="PSX closes higher on institutional buying",
            url="https://dawn.com/news/4",
        ),
    ]
    deduped = classify_and_deduplicate_rows(rows)
    assert len(deduped) == 3
    assert [item.seen_utc.date() for item in deduped] == [
        date(2024, 1, 10),
        date(2024, 1, 20),
        date(2025, 1, 20),
    ]


def test_join_news_to_price_rows_aligns_by_target_date_not_feature_date():
    trading_days = [
        date(2024, 1, 8),   # Mon
        date(2024, 1, 9),   # Tue
        date(2024, 1, 10),  # Wed
    ]
    # Overnight headline at 20:00 PKT Mon Jan 8 (= 15:00 UTC Jan 8) -> before 08:00 PKT Tue Jan 9
    # Post-cutoff headline at 08:01 PKT Tue Jan 9 (= 03:01 UTC Jan 9) -> rolls to Wed Jan 10
    rows = [
        _row(
            gdelt_date="20240108150000",
            title="OGDC announces major discovery after market close",
            url="https://dawn.com/overnight",
        ),
        _row(
            gdelt_date="20240109030100",
            title="OGDC trading update after pre-open cutoff",
            url="https://dawn.com/post-cutoff",
        ),
    ]
    headlines = classify_and_deduplicate_rows(rows)
    scores = {
        compute_title_id("OGDC announces major discovery after market close"): 0.85,
        compute_title_id("OGDC trading update after pre-open cutoff"): -0.75,
    }
    news_df = build_daily_news_features(
        ticker="OGDC",
        trading_days=trading_days,
        headlines=headlines,
        title_scores=scores,
    )
    # Price rows: row at feature_date = Mon Jan 8 predicts target_date = Tue Jan 9
    price_df = pd.DataFrame(
        [
            {"feature_date": date(2024, 1, 8), "target_date": date(2024, 1, 9), "close": 120.0},
            {"feature_date": date(2024, 1, 9), "target_date": date(2024, 1, 10), "close": 122.0},
        ]
    )
    joined = join_news_to_price_rows(price_df, news_df)
    row_predicting_tue = joined.loc[joined["target_date"] == date(2024, 1, 9)].iloc[0]
    row_predicting_wed = joined.loc[joined["target_date"] == date(2024, 1, 10)].iloc[0]

    # Row predicting Tue (prices from Mon) gets Mon overnight news (0.85), NOT Tue post-cutoff (-0.75)
    assert row_predicting_tue["feature_date"] == date(2024, 1, 8)
    assert row_predicting_tue["company_raw_count"] == 1
    assert row_predicting_tue["company_mean_score"] == pytest.approx(0.85)

    # Row predicting Wed (prices from Tue) gets Tue 08:01 PKT news (-0.75)
    assert row_predicting_wed["feature_date"] == date(2024, 1, 9)
    assert row_predicting_wed["company_raw_count"] == 1
    assert row_predicting_wed["company_mean_score"] == pytest.approx(-0.75)

    # Reject invalid price rows where feature_date >= target_date
    bad_price_df = pd.DataFrame(
        [{"feature_date": date(2024, 1, 9), "target_date": date(2024, 1, 9), "close": 122.0}]
    )
    with pytest.raises(ValueError, match="feature_date < target_date"):
        join_news_to_price_rows(bad_price_df, news_df)


def test_deduplication_keeps_earliest_timestamp_by_url_and_title():
    rows = [
        _row(
            gdelt_date="20240110050000",
            title="OGDC announces new gas discovery",
            url="https://dawn.com/news/2",
        ),
        _row(
            gdelt_date="20240110020000",
            title="OGDC announces new gas discovery",
            url="https://dawn.com/news/1",
        ),
        _row(
            gdelt_date="20240110060000",
            title="Different headline same URL",
            url="https://dawn.com/news/1",
        ),
    ]
    deduped = classify_and_deduplicate_rows(rows)
    assert len(deduped) == 1
    assert deduped[0].seen_utc == datetime(2024, 1, 10, 2, 0, 0, tzinfo=timezone.utc)


def test_cutoff_one_minute_after_never_reaches_same_trading_day():
    trading_days = [
        date(2024, 1, 8),   # Mon
        date(2024, 1, 9),   # Tue
        date(2024, 1, 10),  # Wed
    ]
    # 08:00 PKT = 03:00 UTC
    assert cutoff_utc_for_trading_day(date(2024, 1, 9)) == datetime(
        2024, 1, 9, 3, 0, 0, tzinfo=timezone.utc
    )

    # 1 minute BEFORE cutoff (07:59 PKT = 02:59 UTC) -> reaches Tue Jan 9
    before = datetime(2024, 1, 9, 7, 59, 0, tzinfo=PKT)
    assert assign_trading_day(before, trading_days, cutoff_pkt=DEFAULT_CUTOFF_PKT) == date(2024, 1, 9)

    # Exact cutoff (08:00:00 PKT) -> rolls to Wed Jan 10
    at_cutoff = datetime(2024, 1, 9, 8, 0, 0, tzinfo=PKT)
    assert assign_trading_day(at_cutoff, trading_days, cutoff_pkt=DEFAULT_CUTOFF_PKT) == date(2024, 1, 10)

    # 1 minute AFTER cutoff (08:01 PKT = 03:01 UTC) -> NEVER reaches Tue Jan 9, rolls to Wed Jan 10
    one_min_after = datetime(2024, 1, 9, 8, 1, 0, tzinfo=PKT)
    assert assign_trading_day(one_min_after, trading_days, cutoff_pkt=DEFAULT_CUTOFF_PKT) == date(2024, 1, 10)

    # Weekend news (Saturday 14:00 PKT) -> rolls to Monday
    weekend_days = [date(2024, 1, 5), date(2024, 1, 8)]  # Fri, Mon
    sat_news = datetime(2024, 1, 6, 14, 0, 0, tzinfo=PKT)
    assert assign_trading_day(sat_news, weekend_days, cutoff_pkt=DEFAULT_CUTOFF_PKT) == date(2024, 1, 8)


def test_changing_future_news_never_changes_past_rows():
    trading_days = [
        date(2024, 1, 8),
        date(2024, 1, 9),
        date(2024, 1, 10),
        date(2024, 1, 11),
        date(2024, 1, 12),
    ]
    base_rows = [
        _row(
            gdelt_date="20240109020000",  # 07:00 PKT Tue -> Tue Jan 9
            title="OGDC discovers major oil field in Sindh",
            url="https://dawn.com/1",
        ),
        _row(
            gdelt_date="20240109030100",  # 08:01 PKT Tue (1 min after cutoff) -> Wed Jan 10
            title="OGDC reports unexpected pipeline outage",
            url="https://dawn.com/2",
        ),
    ]
    base_headlines = classify_and_deduplicate_rows(base_rows)
    base_scores = {
        compute_title_id("OGDC discovers major oil field in Sindh"): 0.8,
        compute_title_id("OGDC reports unexpected pipeline outage"): -0.9,
    }
    df_base = build_daily_news_features(
        ticker="OGDC",
        trading_days=trading_days,
        headlines=base_headlines,
        title_scores=base_scores,
    )

    # Verify day before first article is strictly zero (no interpolation)
    row_mon = df_base.loc[df_base["target_date"] == date(2024, 1, 8)].iloc[0]
    assert row_mon["company_raw_count"] == 0
    assert row_mon["company_no_news"] == 1.0
    assert row_mon["company_decayed_score"] == 0.0

    # Verify 08:01 PKT Tue article did NOT leak into Tue Jan 9
    row_tue = df_base.loc[df_base["target_date"] == date(2024, 1, 9)].iloc[0]
    assert row_tue["company_raw_count"] == 1
    assert row_tue["company_mean_score"] == pytest.approx(0.8)

    # Verify decay half-life = 3 sessions on Thu/Fri with no news
    decay = 0.5 ** (1.0 / 3.0)
    row_wed = df_base.loc[df_base["target_date"] == date(2024, 1, 10)].iloc[0]
    row_thu = df_base.loc[df_base["target_date"] == date(2024, 1, 11)].iloc[0]
    assert row_thu["company_decayed_score"] == pytest.approx(
        decay * row_wed["company_decayed_score"]
    )

    # Now mutate/add heavy future news after Tue Jan 9 cutoff (on Wed, Thu, Fri)
    mutated_rows = [
        base_rows[0],
        _row(
            gdelt_date="20240109030100",
            title="OGDC reports unexpected pipeline outage",
            url="https://dawn.com/2",
        ),
        _row(
            gdelt_date="20240111010000",
            title="OGDC signs massive international LNG deal",
            url="https://dawn.com/3",
        ),
        _row(
            gdelt_date="20240112020000",
            title="IMF approves Pakistan economic bailout tranche",
            url="https://dawn.com/4",
        ),
    ]
    mutated_headlines = classify_and_deduplicate_rows(mutated_rows)
    mutated_scores = {
        **base_scores,
        compute_title_id("OGDC reports unexpected pipeline outage"): 0.99,  # flipped sign!
        compute_title_id("OGDC signs massive international LNG deal"): 0.95,
        compute_title_id("IMF approves Pakistan economic bailout tranche"): 0.70,
    }
    df_mutated = build_daily_news_features(
        ticker="OGDC",
        trading_days=trading_days,
        headlines=mutated_headlines,
        title_scores=mutated_scores,
    )

    # Rows on or before Tue Jan 9 MUST be bit-for-bit identical!
    past_base = df_base.loc[df_base["target_date"] <= date(2024, 1, 9)].reset_index(drop=True)
    past_mutated = df_mutated.loc[df_mutated["target_date"] <= date(2024, 1, 9)].reset_index(drop=True)
    pd.testing.assert_frame_equal(past_base, past_mutated)


def test_news_feature_columns_count_only_excludes_sentiment():
    count_cols = news_feature_columns(include_sentiment=False)
    full_cols = news_feature_columns(include_sentiment=True)
    assert len(count_cols) == 9
    assert len(full_cols) == 15
    assert all("score" not in col for col in count_cols)
    assert set(count_cols).issubset(set(full_cols))
    assert math.isclose(0.5 ** (1.0 / 3.0), 0.7937005259840998)
