# PAISA investor platform

## Routes and demonstration

Open `/` and use **Find a stock** to search the verified price inventory.
OGDC is preferred and is the only stock in the December comparison. Discovery
groups passing real-source runs by ticker. A selection cancels pending requests
and clears the previous company's results. A price series alone does not
establish forecast, portfolio or news coverage. The dated price header stays
visible across the investor sections. The four links use URL fragments, so Back, Forward and
refresh keep the selected section. Vite dev and preview serve the same entry point
at `/research`. That route keeps the technical dashboard, its navigation and its
run selector. Investor pages have no links into research. Hiding links does
not enforce access control. Coordinate deployment restrictions separately. The research header links back to
the investor overview. `/research#explanations` opens historical explanations.

1. **Overview** shows the last recorded close, daily change, session details and
   linked headlines. Hover over prices and switch between 1M, 3M, 6M, 1Y and
   All. Ranges end at the last observation. The daily change uses the previous
   observation from the same run and provider. Missing fields stay unavailable.
   Company and sector labels follow the [PSX OGDC profile](https://dps.psx.com.pk/company/OGDC).
2. **AI Outlook** (`/#predictions`) separates the validation-selected
   forecast from an expandable evaluated session. Show the feature date, estimated
   session date, selected class score and historical accuracy against simple
   rules. The 0–100% gauge always measures the higher-close class. Within five
   percentage points of 50%, the label calls out proximity to the boundary.
   This presentation does not change the classifier decision. Class 1 means the next close exceeds the feature-day close. Class 0
   includes an unchanged close. A stale forecast is historical only.
   The Karachi date determines whether the estimate has passed. Same-day
   estimates have unconfirmed session status. The API
   estimates trading dates from weekdays, without a full exchange holiday calendar.
3. **Performance** (`/#performance`) shows six model portfolios and two
   benchmarks on a shared historical evaluation window. Toggle series, then
   expand the trading rules. Selection, highest model return and smallest model
   drawdown answer different questions. Compare the validation pick with the
   highest holdout balanced accuracy separately. Equal recorded model returns
   share the same position, including portfolios that made no trades. Net PKR equals ending less starting
   equity, calculated in integer paisa. There are no personal holdings.
4. **News** (`/#news`) shows up to five linked articles. Counts use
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
| Overview | `/api/v1/vertical-slices`, then `/api/v1/vertical-slices/{run_id}/stocks/{symbol}/prices?limit=5000&offset=0` and remaining pages. Choose the latest end date among passing runs for the chosen symbol, then latest completion time. A historical snapshot is never a live quote. |
| Forecast | `/api/v1/predictions/selected/{symbol}` without a date. Only verified forecast mode is shown. The API binds a forecast pack to the comparison manifest and selected variant. The market header remains an independent dated snapshot. Invalid probability or classifier evidence returns HTTP 409. Invalid attributions leave the verified forecast intact with a null explanation. |
| Local explanation | The forecast's own `local_explanation`. Check all 19 features, signed effects, ranks and top eight against the full list. Reconcile the output with the method-specific tolerance. Show up to three largest absolute contributions in percentage points using the recorded method. An explanation retry checks identity against the retained forecast. |
| Replay | Same prediction endpoint with `?target_date=YYYY-MM-DD` from the shared holdout. Require evaluated mode, selected model, comparison, dates and outcome to agree. Historical XAI stores a signed reconstruction residual. The dated validator checks its sign, magnitude and reconstructed probability. Forecast errors remain nonnegative. |
| Performance | `/api/v1/unified-comparisons` and `/api/v1/unified-comparisons/{comparison_id}`. Use the configured default or highest discovered ID. The typed comparison loader reads `sources`, `summary`, `prediction-metrics`, `validation-metrics`, `portfolio-metrics`, `prediction-rankings`, `portfolio-rankings`, `common-date-contract` and `confusion-matrices` under that ID. Cross-check each `experiments/{experiment_id}` configuration before comparing portfolios. Paginate `equity-curves` and verify all eight series against the dates, identities and initial and final balances. |
| News | `/news/{symbol}?limit=5` reads the local news database. Only linked articles and HTTP(S) article links are shown. A missing `published_at` remains unknown. `available_at` records availability separately. |

The overview and chart share one price request. The forecast and explanation
share a response. Performance and replay share one verified comparison. Curves
load separately. Missing packs, empty responses, timeouts and validation failures
leave unrelated sections usable. Retry the affected section after correcting
configuration. Returning to Overview or AI Outlook after a failed forecast also retries the request once. An invalid forecast explanation is withheld independently.
The app never substitutes a replay for a forecast or splices results from different
comparison packs.

## Local startup

From the repository root, activate the existing environment. In terminal A set
the roots once, select **one** profile below, then start the API. Restore only
verified run directories alongside existing runs. Never edit a manifest or reuse
an ID for another pack.

```bash
source .venv/bin/activate
export PAISA_VERTICAL_SLICE_ROOT=artifacts/vertical_slice
export PAISA_MODEL_TRAINING_ROOT=artifacts/model_training
export PAISA_UNIFIED_COMPARISON_ROOT=artifacts/model_comparisons
export PAISA_FORECAST_ROOT=artifacts/forecasts
export PAISA_EXPLAINABILITY_ROOT=artifacts/explainability
export PAISA_EXPERIMENT_COMPARISONS_ROOT=artifacts/experiment_comparisons
export PAISA_NEWS_DB=data/news/paisa_news.sqlite3
export PAISA_DEFAULT_EXPLAINABILITY_RUN_ID=XAI-20261213-074943-OGDC-tree-v1
export PAISA_DEFAULT_EXPERIMENT_COMPARISON_RUN_ID=EXP-20261213-174839-psx-sentiment-v1
```

### October partial demo

```bash
export PAISA_DEFAULT_VERTICAL_SLICE_RUN_ID=VSL-20261020-OGDC-main-02
export PAISA_DEFAULT_UNIFIED_COMPARISON_RUN_ID=CMP-20261024-OGDC-price-only-02
```

Show the October price series, six portfolios, benchmarks, historical replay
and linked news. The restored December tree and LSTM explanations and experiments
are separate research evidence. Show their run IDs. They do not explain October
results. The December forecast cannot be served with this comparison. HTTP 409
is expected. The complete acceptance check below must fail for this profile.

### December demo after transfer

Only use this profile after the matching vertical slice, training and comparison
runs have been restored. Check the comparison's copied training and LSTM
manifest identities against `TRN-20261211-114017-543827-nogit` and
`LSTM-20261212-122616-OGDC-pypsx`. Keep the original LSTM run under
`artifacts/lstm_experiments` for lineage verification. Serving an existing
pack uses its copied evidence and requires no training or weight loading.

```bash
export PAISA_DEFAULT_VERTICAL_SLICE_RUN_ID=VSL-20261211-114015-009596-nogit
export PAISA_DEFAULT_UNIFIED_COMPARISON_RUN_ID=CMP-20261212-123934-OGDC-pypsx
```

### Start the API and frontend

```bash
PYTHONPATH=src python -m uvicorn paisa.api.main:app --host 127.0.0.1 --port 8000
```

The default leaderboard and `/api/v1/unified-comparisons/default` need their
explicit run IDs. The latter returns HTTP 409 without one. List endpoints
discover packs independently. The selected prediction resolver tries the
configured comparison first and can discover other IDs. Confirm the returned
ID. There is no forecast default environment variable. The API checks the
matching forecast against the comparison digest, validation winner, registered
model, training lineage and price provider. It selects a companion LSTM
explanation by comparison and dates. Research starts with the first listed
vertical slice. The investor chart independently selects the latest eligible
series. The news database defaults to `news/paisa_news.sqlite3` under
`PAISA_DATA_DIR` (default `data`) when `PAISA_NEWS_DB` is absent.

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
npm run preview -- --host 127.0.0.1 --port 4173 --strictPort
```

Repeat the route checks on port 4173. Reload an older tab after a rebuild.
A running preview is independent of the development server on 5173. On macOS
use `lsof -nP -iTCP:4173 -sTCP:LISTEN` to identify the preview owner. Check
8000 separately before restarting the API. Use the original linked news
database above. General articles without company links are excluded.

## Real-data acceptance after transfer

In a separate terminal at the repository root, use the command below. It checks
the specific December transfer. It reports every section and exits nonzero if
any required check fails. A valid archived forecast can pass these checks
even after its estimated date. It must then be presented as historical evidence.

```bash
source .venv/bin/activate
python - <<'PY'
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

base = os.getenv("PAISA_CHECK_API", "http://127.0.0.1:8000")
cmp_id = "CMP-20261212-123934-OGDC-pypsx"
vsl = "VSL-20261211-114015-009596-nogit"
training = "TRN-20261211-114017-543827-nogit"
lstm = "LSTM-20261212-122616-OGDC-pypsx"
model = "M-005-1cdb87e5fab7a2d7-63b54228-75a24503-9c36-45ad-b51b-487533a1be18"
digest = "da12145cc9842976e5a1b8893094cca75354b5937434b93b9745819e23effc5a"
failed = []

def get(path):
    with urlopen(base + path, timeout=90) as response:
        return json.load(response)

def check(name, test):
    try:
        if not test():
            raise ValueError("missing or mismatched evidence")
        print("PASS", name)
    except Exception as error:
        print("FAIL", name, error)
        failed.append(name)

def prices():
    data = get(f"/api/v1/vertical-slices/{vsl}/stocks/OGDC/prices?limit=5000&offset=0")
    print(data["data_date_range"], data["total"], data["source_mode"])
    return (data["run_id"] == vsl and data["rows"] and
            all(r["source"] == "pypsx_api" for r in data["rows"]))

def sources():
    data = get(f"/api/v1/unified-comparisons/{cmp_id}/sources")
    return {s["role"]: s["run_id"] for s in data["sources"]} == {
        "baseline_vertical_slice": vsl, "baseline_training": training, "lstm": lstm}

def performance():
    data = get(f"/api/v1/unified-comparisons/{cmp_id}/portfolio-metrics")
    return len(data["models"]) == 6 and len(data["benchmarks"]) == 2

def forecast():
    p = get("/api/v1/predictions/selected/OGDC")
    print(p["comparison_id"], p["forecast_id"], p["feature_date"], p["target_date"], p["staleness"])
    selected = p["selected_model"]
    parity = p["parity_check"]
    local = p["local_explanation"]
    residual = local["expected_value"] + sum(c["shap_value"] for c in local["contributions"]) - local["probability_up"]
    return (p["verification_status"] == "PASS" and p["mode"] == "forecast"
            and p["comparison_id"] == cmp_id and p["forecast_id"] == "FCT-20261214-063332-OGDC"
            and p["actual_outcome"] is None and p["data_provider"] == "pypsx_api"
            and selected["variant_id"] == "M-005" and selected["registered_model_id"] == model
            and selected["training_run_id"] == lstm
            and p["feature_date"] == p["latest_data_date"] == "2026-12-11"
            and p["target_date"] == p["estimated_next_session_date"] == "2026-12-14"
            and parity["passed"] is True and 0 <= parity["max_abs_diff"] <= parity["tolerance"] <= 1e-5
            and parity["tolerance"] > 0 and local["explainer_method"] == "Expected Gradients (LSTM)"
            and local["source_pack_run_id"] == local["explanation_run_id"] == p["forecast_id"]
            and abs(local["probability_up"] - p["prediction"]["class_probabilities"]["up"]) <= 5.01e-7
            and abs(abs(residual) - local["additivity_error"]) <= 1e-9 and abs(residual) <= 5e-4)

def replay():
    day = "2026-12-11"
    p = get("/api/v1/predictions/selected/OGDC?target_date=" + day)
    return (p["mode"] == "evaluated_past_session" and p["comparison_id"] == cmp_id
            and p["actual_outcome"] is not None and p["target_date"] == day)

def explanations():
    data = get("/api/v1/explanations/default")
    print(data["run_id"], data.get("companion_lstm_run_id"))
    return (data["integrity_status"] == "PASS" and len(data["models"]) == 6
            and data["run_id"] == "XAI-20261213-074943-OGDC-tree-v1"
            and data["companion_lstm_run_id"] == "XAI-20261213-103505-OGDC-lstm-v1"
            and data["sources"]["unified_comparison"] == cmp_id)

def experiments():
    data = get("/api/v1/experiment-comparisons/default")
    return data["verification_status"] == "PASS" and data["run_id"] == "EXP-20261213-174839-psx-sentiment-v1"

def news():
    data = get("/news/OGDC?limit=5")
    print(data["sentiment_counts"])
    return data["linked_count"] > 0 and all("available_at" in a for a in data["articles"])

root = Path(os.getenv("PAISA_UNIFIED_COMPARISON_ROOT", "artifacts/model_comparisons"))
check("comparison manifest", lambda: hashlib.sha256((root / cmp_id / "manifest.json").read_bytes()).hexdigest() == digest)
check("vertical slice", lambda: get("/api/v1/leaderboard")["run_id"] == vsl)
check("prices", prices)
check("comparison default", lambda: get("/api/v1/unified-comparisons/default")["comparison_id"] == cmp_id)
check("sources", sources)
check("performance", performance)
check("forecast", forecast)
check("replay", replay)
check("explanations", explanations)
check("experiments", experiments)
check("news", news)
raise SystemExit(1 if failed else 0)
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
