"""PKT (Asia/Karachi) daily & quarterly job scheduler for PAISA (Task 7 Phase 3).

Uses Python stdlib ``zoneinfo`` (zero extra dependencies) and persists
last-triggered markers in ``ControlStore`` so worker restarts never
double-trigger a scheduled slot.

Daily jobs update live dated price snapshots and rebuild the verified forecast
pack (``FCT-*``) only — they NEVER modify frozen evaluation runs. Optional
quarterly retrains create an unpromoted candidate ``CMP-*`` pack requiring manual
admin promotion.

Academic simulation; not financial advice.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from paisa.control.store import ControlStore, JobAlreadyActiveError
from paisa.control.worker import JobType

PKT_TZ = ZoneInfo("Asia/Karachi")
_SCHEDULER_STATE_KEY = "scheduler_state"


def _parse_hhmm(hhmm: str) -> tuple[int, int]:
    parts = hhmm.strip().split(":")
    return int(parts[0]), int(parts[1])


def _load_state(store: ControlStore) -> dict[str, Any]:
    settings = store.get_settings()
    raw = settings.get(_SCHEDULER_STATE_KEY)
    return dict(raw) if isinstance(raw, dict) else {}


def _save_state(store: ControlStore, state: dict[str, Any]) -> None:
    store.update_settings({_SCHEDULER_STATE_KEY: state}, updated_by="scheduler")


def _last_daily_price_job_failed(store: ControlStore) -> bool:
    for job in store.list_jobs(limit=20):
        if job["job_type"] == JobType.REFRESH_PRICES_AND_FORECAST.value:
            return job["status"] == "failed"
    return False


class PktScheduler:
    """Evaluates the configured PKT schedule and enqueues at most one job per tick."""

    def __init__(self, store: ControlStore) -> None:
        self.store = store

    def tick(self, *, now_utc: datetime | None = None) -> dict[str, Any] | None:
        """Check schedule against ``now_utc`` (converted to PKT).

        Returns the enqueued job dict if a scheduled job was created, else ``None``.
        """
        schedule = self.store.get_schedule()
        if not schedule["enabled"]:
            return None

        current_utc = now_utc if now_utc is not None else datetime.now(timezone.utc)
        now_pkt = current_utc.astimezone(PKT_TZ)

        # PSX trades Mon–Fri (weekday 0..4)
        if now_pkt.weekday() >= 5:
            return None

        today_str = now_pkt.strftime("%Y-%m-%d")
        quarter = f"{now_pkt.year}-Q{(now_pkt.month - 1) // 3 + 1}"
        now_hm = (now_pkt.hour, now_pkt.minute)
        daily_hm = _parse_hhmm(schedule["daily_time_pkt"])
        retry_hm = _parse_hhmm(schedule["retry_time_pkt"])

        state = _load_state(self.store)

        # 1) Morning retry if the last daily price+forecast job failed
        if (
            schedule["run_prices_and_forecast"]
            and now_hm >= retry_hm
            and now_hm < daily_hm
            and state.get("last_retry_date") != today_str
            and _last_daily_price_job_failed(self.store)
        ):
            job = self._try_enqueue(
                JobType.REFRESH_PRICES_AND_FORECAST,
                trigger_source="scheduled_retry",
                params={"scheduled_date_pkt": today_str},
            )
            if job is not None:
                state["last_retry_date"] = today_str
                _save_state(self.store, state)
                return job
            return None

        # 2) Primary daily prices -> forecast pack rebuild (after PSX close)
        if (
            schedule["run_prices_and_forecast"]
            and now_hm >= daily_hm
            and state.get("last_daily_prices_date") != today_str
        ):
            job = self._try_enqueue(
                JobType.REFRESH_PRICES_AND_FORECAST,
                trigger_source="scheduled",
                params={"scheduled_date_pkt": today_str},
            )
            if job is not None:
                state["last_daily_prices_date"] = today_str
                _save_state(self.store, state)
                return job
            return None

        # 3) Optional daily news refresh (after primary daily time)
        if (
            schedule["run_news"]
            and now_hm >= daily_hm
            and state.get("last_daily_news_date") != today_str
        ):
            job = self._try_enqueue(
                JobType.REFRESH_NEWS,
                trigger_source="scheduled",
                params={"scheduled_date_pkt": today_str},
            )
            if job is not None:
                state["last_daily_news_date"] = today_str
                _save_state(self.store, state)
                return job
            return None

        # 4) Optional candidate retrain at the start of each calendar quarter.
        if (
            schedule["quarterly_retrain_enabled"]
            and now_pkt.month in {1, 4, 7, 10}
            and now_pkt.day <= 3
            and now_hm >= daily_hm
            and state.get("last_quarterly_retrain_quarter") != quarter
        ):
            job = self._try_enqueue(
                JobType.RUN_COMPARISON_AND_SHAP,
                trigger_source="scheduled_quarterly",
                params={"scheduled_quarter_pkt": quarter},
            )
            if job is not None:
                state["last_quarterly_retrain_quarter"] = quarter
                _save_state(self.store, state)
                return job
            return None

        return None

    def _try_enqueue(
        self,
        job_type: JobType,
        *,
        trigger_source: str,
        params: dict[str, Any],
    ) -> dict[str, Any] | None:
        try:
            job = self.store.enqueue_job(
                job_type=job_type.value,
                trigger_source=trigger_source,
                requested_by="scheduler",
                params=params,
            )
            self.store.record_audit(
                username="scheduler",
                action="scheduler.enqueue",
                target=job["job_id"],
                outcome="success",
                detail={"job_type": job_type.value, "trigger": trigger_source, **params},
            )
            return job
        except JobAlreadyActiveError:
            return None
