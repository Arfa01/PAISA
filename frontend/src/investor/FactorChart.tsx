import { useMemo, useState } from "react";
import type { SelectedLocalContribution, SelectedLocalExplanation } from "../api/types";
import { formatDate, formatPercent } from "../utils/format";

export interface FactorChartProps {
  explanation: SelectedLocalExplanation;
  featureDate: string;
  algorithm: string;
  formatFeatureLabel: (name: string) => string;
  formatFeatureValue: (name: string, value: number) => string;
  initialCount?: number;
}

function formatPp(absValue: number): string {
  return (absValue * 100).toLocaleString("en-US", { maximumSignificantDigits: 4 });
}

function formatSignedPp(value: number): string {
  if (value > 0) return `+${formatPp(value)} pp`;
  if (value < 0) return `−${formatPp(Math.abs(value))} pp`;
  return "0 pp";
}

function formatEffectText(value: number): string {
  if (value > 0) return `Raised +${formatPp(value)} pp`;
  if (value < 0) return `Lowered −${formatPp(Math.abs(value))} pp`;
  return "No change 0 pp";
}

function sortContributions(items: SelectedLocalContribution[]): SelectedLocalContribution[] {
  return [...items].sort(
    (a, b) =>
      Math.abs(b.shap_value) - Math.abs(a.shap_value) ||
      a.rank - b.rank ||
      a.feature_name.localeCompare(b.feature_name),
  );
}

export function FactorChart({
  explanation,
  featureDate,
  algorithm,
  formatFeatureLabel,
  formatFeatureValue,
  initialCount = 5,
}: FactorChartProps) {
  const [expanded, setExpanded] = useState(false);

  const sorted = useMemo(
    () => sortContributions(explanation.contributions),
    [explanation.contributions],
  );

  const maxAbs = useMemo(
    () => Math.max(...sorted.map((item) => Math.abs(item.shap_value)), 1e-9),
    [sorted],
  );

  const netBars = useMemo(
    () => sorted.reduce((sum, item) => sum + item.shap_value, 0),
    [sorted],
  );

  const visible = expanded ? sorted : sorted.slice(0, initialCount);
  const hiddenCount = Math.max(0, sorted.length - initialCount);

  return (
    <div className="iv-factor-chart">
      <div className="iv-row iv-factor-head">
        <p>
          Effects on the higher-close probability, in percentage points (pp). Values as of{" "}
          {formatDate(featureDate)}.
        </p>
        <span className="iv-chip" data-testid="factor-method-label">
          {explanation.explainer_method}
        </span>
      </div>

      <p className="iv-factor-summary" data-testid="factor-reconciliation">
        {`Base rate ${formatPercent(explanation.expected_value)} + bars (${formatSignedPp(netBars)}) = ${formatPercent(explanation.probability_up)} model probability`}
      </p>

      <div className="iv-factor-legend" aria-hidden="true">
        <span>
          <i className="iv-swatch iv-swatch--down" /> Pushes probability down
        </span>
        <span>
          <i className="iv-swatch iv-swatch--up" /> Pushes probability up
        </span>
      </div>

      <ul
        className="iv-factor-list"
        aria-label={`${explanation.explainer_method} feature contributions`}
      >
        {visible.map((item) => {
          const isUp = item.shap_value > 0;
          const isDown = item.shap_value < 0;
          const widthPct = Math.min(100, (Math.abs(item.shap_value) / maxAbs) * 100);
          return (
            <li key={item.feature_name} className="iv-factor-row" data-testid="factor-row">
              <div className="iv-factor-meta">
                <strong>{formatFeatureLabel(item.feature_name)}</strong>
                <small>{formatFeatureValue(item.feature_name, item.feature_value)}</small>
              </div>
              <div className="iv-factor-track" aria-hidden="true">
                <div className="iv-factor-half iv-factor-half--neg">
                  {isDown && (
                    <span
                      className="iv-factor-bar iv-factor-bar--down"
                      data-direction="down"
                      style={{ width: `${widthPct}%` }}
                    />
                  )}
                </div>
                <div className="iv-factor-axis" />
                <div className="iv-factor-half iv-factor-half--pos">
                  {isUp && (
                    <span
                      className="iv-factor-bar iv-factor-bar--up"
                      data-direction="up"
                      style={{ width: `${widthPct}%` }}
                    />
                  )}
                </div>
              </div>
              <span className={`iv-factor-delta ${isUp ? "gain" : isDown ? "loss" : ""}`}>
                {formatEffectText(item.shap_value)}
              </span>
            </li>
          );
        })}
      </ul>

      {hiddenCount > 0 && (
        <div className="iv-factor-actions">
          <button
            type="button"
            className="iv-factor-toggle"
            aria-expanded={expanded}
            onClick={() => setExpanded((prev) => !prev)}
          >
            {expanded
              ? `Show top ${initialCount} factors`
              : `Show all ${sorted.length} factors (${hiddenCount} more)`}
          </button>
        </div>
      )}

      <small className="iv-factor-note">
        {algorithm === "lstm" && "Each effect spans the full input window. "}
        These effects describe the model. They cannot establish why prices moved.
      </small>
    </div>
  );
}
