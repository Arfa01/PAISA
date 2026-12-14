# Control panel schedule and live forecasts

New control databases enable daily prices, forecast generation and GDELT news.
Dawn RSS stays disabled by default. Existing databases retain their daily
schedule and news settings. The schedule API uses `quarterly_retrain_enabled`.
Migrating a legacy monthly setting leaves quarterly retraining off. When
enabled, the scheduler queues one candidate during the first three calendar
days of January, April, July and October, subject to its weekday and time
checks. Candidate promotion still requires a separate admin action.

If prices end on the same session as the latest verified snapshot and a
verified forecast already covers that session, the refresh job succeeds
without creating a new snapshot or forecast. Regressing provider dates fail.

`GET /api/v1/prediction-history?ticker=OGDC` returns live forecasts in reverse
session order and hit rates calculated over the same scored sessions for the
model and the previous-day direction baseline. The worker records the first
verified forecast per ticker and target date when generated before that
calendar day in Pakistan. It fills outcomes once the verified price history
contains the exact target date. A holiday estimate may remain unscored. The
worker never imports older artifact packs into the live history.

Academic simulation. This application does not provide financial advice.
