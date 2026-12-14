// The remaining technical inputs have zero effect in these deterministic tests.
// Alphabetical ordering breaks equal absolute-magnitude ties.
export function contributions() {
  const zeros = [
    "open", "close", "volume", "daily_return", "log_return", "close_lag_1", "close_lag_5",
    "close_lag_10", "volume_lag_1", "ma_10", "ma_20", "return_volatility_5",
    "return_volatility_10", "volume_change", "macd_line", "macd_signal", "macd_hist",
  ].sort();
  return [
    {feature_name: "rsi_14", feature_value: 49, shap_value: -0.12, rank: 1},
    {feature_name: "ma_5", feature_value: 95.5, shap_value: 0.02, rank: 2},
    ...zeros.map((feature_name, index) => ({feature_name, feature_value: 1, shap_value: 0, rank: index + 3})),
  ];
}
