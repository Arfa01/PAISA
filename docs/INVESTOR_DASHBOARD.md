# PAISA investor platform

## Routes and demonstration

Open `/` for OGDC. The four links use URL fragments, so Back, Forward and
refresh keep the selected section. Vite dev and preview serve the same entry point
at `/research`. That route keeps the technical dashboard, its navigation and its
run selector. It provides no access control. The research header links back to
the investor overview. `/research#explanations` opens historical explanations.

1. **Overview** shows the last recorded close, daily change, session details and
   linked headlines. Hover over prices and switch between 1M, 3M, 6M, 1Y and
   All. Ranges end at the last observation. The daily change uses the previous
   observation from the same run and provider. Missing fields stay unavailable.
   Company and sector labels follow the [PSX OGDC profile](https://dps.psx.com.pk/company/OGDC).
2. **AI Predictions** (`/#predictions`) separates the validation-selected
   forecast from an expandable evaluated session. Show the feature date, estimated
   session date, selected class score and historical accuracy against simple
   rules. Class 1 means the next close exceeds the feature-day close. Class 0
   includes an unchanged close. A stale forecast is historical only. The API
   estimates trading dates from weekdays, without a full exchange holiday calendar.
3. **AI Performance** (`/#performance`) shows six model portfolios and two
   benchmarks on a shared historical evaluation window. Toggle series, then
   expand the trading rules. Selection, highest model return and smallest model
   drawdown answer different questions. Net PKR equals ending less starting
   equity, calculated in integer paisa. There are no personal holdings.
4. **News & Sentiment** (`/#news`) shows up to five linked articles. Counts use
   only the displayed labelled sample, with at least two scored articles.
   Unscored stories stay unscored. These counts give context and cannot establish
   market sentiment or which inputs the selected model used.

This is an academic simulation, not professional financial advice. Model scores
may be uncalibrated. Accuracy measures direction, while simulated returns depend
on the historical trading policy. Neither predicts future profits. Attributions
explain the model output and do not establish economic causation.

## API contracts and provenance

All calls are GETs through the existing typed client. The browser does not read
artifact files or substitute demonstration data.

| Section | Requests and selection |
| --- | --- |
| Overview | `/api/v1/vertical-slices`, then `/api/v1/vertical-slices/{run_id}/stocks/OGDC/prices?limit=5000&offset=0` and remaining pages. Choose the latest end date among passing OGDC runs, then latest completion time. A historical snapshot is never a live quote. |
| Forecast | `/api/v1/predictions/selected/OGDC` without a date. Only verified forecast mode is shown. The API binds a forecast pack to the comparison manifest and selected variant. The overview price is omitted here because the response does not establish an identical price snapshot. |
| Local explanation | The forecast's own `local_explanation`. Match both source IDs and the upward probability. Show up to three largest absolute contributions in percentage points using the recorded method. An explanation retry checks identity against the retained forecast. |
| Replay | Same prediction endpoint with `?target_date=YYYY-MM-DD` from the shared holdout. Require evaluated mode, selected model, comparison, dates and outcome to agree. Historical XAI stores a signed reconstruction residual. The dated validator checks its sign, magnitude and reconstructed probability. Forecast errors remain nonnegative. |
| Performance | `/api/v1/unified-comparisons` and `/api/v1/unified-comparisons/{comparison_id}`. Use the configured default or highest discovered ID. The typed comparison loader reads `sources`, `summary`, `prediction-metrics`, `validation-metrics`, `portfolio-metrics`, `prediction-rankings`, `portfolio-rankings`, `common-date-contract` and `confusion-matrices` under that ID. Cross-check each `experiments/{experiment_id}` configuration before comparing portfolios. Paginate `equity-curves` and verify all eight series against the dates, identities and initial and final balances. |
| News | `/news/OGDC?limit=5` reads the local news database. Only linked articles and HTTP(S) article links are shown. |

The overview and chart share one price request. The forecast and explanation
share a response. Performance and replay share one verified comparison. Curves
load separately. Missing packs, empty responses, timeouts and validation failures
leave unrelated sections usable. Retry the affected section after correcting
configuration. A malformed envelope can invalidate all fields in that response.
The app never substitutes a replay for a forecast or splices results from different
comparison packs.

## Local startup

Use the existing Python environment described in [RUN_FROM_GITHUB.md](../RUN_FROM_GITHUB.md).
From the repository root, run the following in terminal A. Use verified, extracted
directories under each root. Preserve existing immutable run directories.

```bash
source .venv/bin/activate
export PAISA_VERTICAL_SLICE_ROOT=artifacts/vertical_slice
export PAISA_MODEL_TRAINING_ROOT=artifacts/model_training
export PAISA_UNIFIED_COMPARISON_ROOT=artifacts/model_comparisons
export PAISA_EXPLAINABILITY_ROOT=artifacts/explainability
export PAISA_EXPERIMENT_COMPARISONS_ROOT=artifacts/experiment_comparisons
export PAISA_FORECAST_ROOT=artifacts/forecasts
export PAISA_NEWS_DB=data/news/paisa_news.sqlite3
unset PAISA_DEFAULT_VERTICAL_SLICE_RUN_ID PAISA_DEFAULT_UNIFIED_COMPARISON_RUN_ID
unset PAISA_DEFAULT_EXPLAINABILITY_RUN_ID PAISA_DEFAULT_EXPERIMENT_COMPARISON_RUN_ID
PYTHONPATH=src python -m uvicorn paisa.api.main:app --host 127.0.0.1 --port 8000
```

The unset commands remove stale shell overrides. If multiple packs exist,
explicitly export the intended verified IDs **after** the unset commands and
**before** starting the API. Check them against the inventories below. For the
October-only demonstration these two optional overrides are known locally.

```bash
export PAISA_DEFAULT_VERTICAL_SLICE_RUN_ID=VSL-20261020-OGDC-main-02
export PAISA_DEFAULT_UNIFIED_COMPARISON_RUN_ID=CMP-20261024-OGDC-price-only-02
```

The vertical-slice default applies to API default-run requests. Research starts
with the first listed run and lets you choose another. Check the selection
independently of the investor's latest price series. The comparison default affects forecast resolution.
The explanation default should identify a verified tree pack with its matching
LSTM companion. Experiment comparisons use their own verified pack. If
`PAISA_NEWS_DB` is unset, the API uses `news/paisa_news.sqlite3` under
`PAISA_DATA_DIR` (default `data`).

In terminal B, from the repository root, use the supported Node version.

```bash
cd frontend
npm ci
VITE_PAISA_API_BASE_URL=http://127.0.0.1:8000 npm run dev
```

Open [the investor platform](http://127.0.0.1:5173/) and
[research](http://127.0.0.1:5173/research). For production preview, stop the
development server and run these commands from `frontend`. The API URL is
embedded at build time.

```bash
npm run test
npm run lint
VITE_PAISA_API_BASE_URL=http://127.0.0.1:8000 npm run build
npm run preview
```

Repeat the route checks on port 4173.

## Real-data acceptance after transfer

Restart terminal A with the restored roots and matching defaults. Use terminal C
from the repository root. These checks only read local API responses. Each
failed request identifies an unavailable dependency. Inspect the run IDs before
accepting a demonstration as current.

```bash
source .venv/bin/activate
python - <<'PY'
import json
from urllib.error import HTTPError
from urllib.request import urlopen

def get(path):
    print("Checking", path)
    try:
        with urlopen("http://127.0.0.1:8000" + path, timeout=90) as response:
            return json.load(response)
    except HTTPError as error:
        raise SystemExit(f"Unavailable: {path} (HTTP {error.code})") from None

v1 = "/api/v1/"
runs = get(v1 + "vertical-slices")["rows"]
prices = max((r for r in runs if r["status"] == "PASS" and r["symbol"] == "OGDC"),
             key=lambda r: (r["data_date_range"]["end"], r["completed_at"]))
print(prices["run_id"], prices["source_mode"])
page = get(v1 + "vertical-slices/" + prices["run_id"] + "/stocks/OGDC/prices?limit=5000&offset=0")
assert page["rows"] and page["run_id"] == prices["run_id"]
print(page["data_date_range"], page["total"])
inventory = get(v1 + "unified-comparisons")
print([r["comparison_id"] for r in inventory["rows"]])
print(get(v1 + "explanations")["default_run_id"])
print(get(v1 + "experiment-comparisons")["default_run_id"])
print(get("/news/OGDC?limit=5")["sentiment_counts"])
p = get(v1 + "predictions/selected/OGDC")
assert p["verification_status"] == "PASS" and p["mode"] == "forecast"
assert p["actual_outcome"] is None and p["parity_check"]["passed"]
assert p["latest_data_date"] == p["feature_date"] < p["target_date"] == p["estimated_next_session_date"]
print(p["forecast_id"], p["comparison_id"], p["feature_date"], p["target_date"], p["staleness"])
local = p["local_explanation"]
assert local["source_pack_run_id"] == local["explanation_run_id"] == p["forecast_id"]
assert abs(local["probability_up"] - p["prediction"]["class_probabilities"]["up"]) <= 1e-4
print(local["explainer_method"], local["top_contributions"][:3])
base = v1 + "unified-comparisons/" + p["comparison_id"]
summary = get(base + "/summary")
pick = summary["reported_outcomes"]["validation_selected_model"]
assert all(pick[k] == p["selected_model"][k] for k in ("variant_id", "registered_model_id"))
metrics = get(base + "/portfolio-metrics")
assert len(metrics["models"]) == 6 and len(metrics["benchmarks"]) == 2
day = summary["holdout_context"]["target_end"]
past = get(v1 + "predictions/selected/OGDC?target_date=" + day)
assert past["mode"] == "evaluated_past_session" and past["actual_outcome"] is not None
assert past["comparison_id"] == p["comparison_id"] and past["target_date"] == day
xai = get(v1 + "explanations/default")
assert xai["integrity_status"] == "PASS" and len(xai["models"]) == 6
assert xai["sources"]["unified_comparison"] == p["comparison_id"]
assert get(v1 + "experiment-comparisons/default")["verification_status"] == "PASS"
PY
```

- [ ] Confirm the intended **new** vertical slice, comparison and forecast IDs
  against the transferred manifests. Confirm the date range, last two prices,
  volume and missing fields. Test all five ranges.
- [ ] Check the model, exact class meaning, score, feature date, target date,
  timestamp, freshness and simple baselines. Only demonstrate an upcoming
  forecast if the API reports fresh data and the estimated session is upcoming.
- [ ] Match the local method, top contributions and signs. Verify replay on
  two different dates with known outcomes. No historical explanation should
  appear as a forecast explanation.
- [ ] Match six portfolio rows, start capital, rules, fees, dates and all
  eight chart endpoints to the same comparison. Toggle the legend.
- [ ] Verify publisher links and the labelled sample against the database.
  With fewer than two labels expect an unavailable summary.
- [ ] Confirm research prediction, six-model explanation ranks, experiments
  and original research navigation. Reload both routes at desktop and mobile
  widths. Check the console, absence of repeated requests and retry behavior.

The October-only checkout has historical prices, comparison, replay and news.
It lacks a matching next-session forecast, companion LSTM explanations and
experiment-comparison pack. The tree-only research response lacks M-005 and
M-006 ranks. Unlabelled articles do not verify a sentiment distribution.
Fixture tests cover those UI states separately and cannot certify a restored pack.
