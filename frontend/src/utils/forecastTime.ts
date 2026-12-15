import { useEffect, useReducer } from "react";
import type { SelectedPredictionResponse } from "../api/types";

// Dates are estimated weekdays. A calendar date alone cannot establish an
// exchange opening, close or holiday, so same-day forecasts stay neutral.
export function forecastStatus(data: SelectedPredictionResponse, now = new Date()) {
  const today = new Intl.DateTimeFormat("sv-SE", { timeZone: "Asia/Karachi" }).format(now);
  if (data.target_date < today) return "Historical forecast";
  if (data.target_date === today) return "Estimated session today · Market status unconfirmed";
  if (data.staleness?.is_data_stale === false && data.staleness.data_age_trading_days === 0 &&
      data.staleness.last_trading_day === data.feature_date && data.generated_at && Date.parse(data.generated_at) <= now.getTime() && data.feature_date <= today) {
    return "Upcoming estimate";
  }
  return "Session timing unconfirmed";
}

// A tab may stay open across the estimated session. Refresh the wording without
// fetching the pack again or treating the original lag as a live market check.
export function useForecastStatus(data: SelectedPredictionResponse | null) {
  const [, refresh] = useReducer((n: number) => n + 1, 0);
  const status = data?.mode === "forecast" ? forecastStatus(data) : null;
  useEffect(() => {
    if (!status || status === "Historical forecast") return;
    const timer = window.setInterval(refresh, 60_000);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [status]);
  return status;
}
