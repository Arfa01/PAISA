import { humanize } from "./format";

const features: Record<string, string> = {
  open: "Opening price", close: "Closing price", volume: "Trading volume",
  daily_return: "Daily price change", volume_change: "Change in trading volume",
  log_return: "Logarithmic daily return",
  close_lag_1: "Previous closing price", volume_lag_1: "Previous trading volume",
  rsi_14: "Relative strength index (14 sessions)", macd_line: "MACD trend line",
  macd_signal: "MACD signal line", macd_hist: "MACD histogram",
};
export function featureLabel(key: string) {
  if (Object.hasOwn(features, key)) return features[key]!;
  return humanize(key).replace(/^Close Lag (\d+)$/, "Closing price $1 sessions ago")
    .replace(/^Ma (\d+)$/, "$1-session moving average")
    .replace(/^Return Volatility (\d+)$/, "$1-session return volatility");
}
