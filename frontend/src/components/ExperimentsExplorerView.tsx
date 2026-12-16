import { useEffect, useMemo, useState } from "react";

import { apiErrorMessage, type PaisaApiClient } from "../api/client";
import type {
  ExperimentComparisonList,
  ExperimentComparisonPack,
  ExperimentComparisonRecord,
} from "../api/schemas";
import { formatInteger, formatNumber } from "../utils/format";

interface AsyncState<T> {
  data: T | null;
  loading: boolean;
  error: string | null;
}

const ARM_PALETTE = [
  "#1e4d3b",
  "#2e6fa8",
  "#c67a22",
  "#7b4da8",
  "#c03e4b",
  "#2a8f7b",
  "#6e6b65",
];

function pct(value: number): string {
  return `${formatNumber(value * 100, 2)}%`;
}

function signedPp(value: number): string {
  const pts = value * 100;
  return `${pts >= 0 ? "+" : "−"}${formatNumber(Math.abs(pts), 2)} pp`;
}

function signedNum(value: number, digits = 3): string {
  return `${value >= 0 ? "+" : "−"}${formatNumber(Math.abs(value), digits)}`;
}

function formatPValue(p: number): string {
  if (p < 0.001) return "<0.001";
  return formatNumber(p, 4);
}

const PREPLANNED_PRIMARY_STOCKS = new Set(["OGDC", "POOLED"]);

function isPreplannedVsPrice(row: ExperimentComparisonRecord): boolean {
  return (
    row.test_period === "walk_forward_all" &&
    PREPLANNED_PRIMARY_STOCKS.has(row.stock) &&
    row.arm === "price_plus_news"
  );
}

function isPreplannedVsMacro(row: ExperimentComparisonRecord): boolean {
  return (
    row.test_period === "walk_forward_all" &&
    PREPLANNED_PRIMARY_STOCKS.has(row.stock) &&
    row.arm === "price_plus_macro_plus_news"
  );
}

function sigMarker(significant: boolean | undefined, preplanned: boolean): string {
  if (!significant) return "";
  return preplanned ? " *" : " †";
}

export function ExperimentsExplorerView({ client, initialStock = "" }: { client: PaisaApiClient; initialStock?: string }) {
  const [runsList, setRunsList] = useState<ExperimentComparisonList | null>(null);
  const [selectedPackId, setSelectedPackId] = useState<string>("");
  const [packState, setPackState] = useState<AsyncState<ExperimentComparisonPack>>({
    data: null,
    loading: true,
    error: null,
  });
  const [reloadNonce, setReloadNonce] = useState(0);

  // Dynamic filter state — initialized from pack.dimensions (zero hard-coded lists)
  const [stock, setStock] = useState(initialStock);
  const [modelId, setModelId] = useState("ALL");
  const [arm, setArm] = useState("ALL");
  const [label, setLabel] = useState("");
  const [testPeriod, setTestPeriod] = useState("");

  useEffect(() => {
    if (typeof client.listExperimentComparisons !== "function") {
      setPackState({
        data: null,
        loading: false,
        error: "No verified experiment comparison pack is available on the API.",
      });
      return;
    }
    const controller = new AbortController();
    setPackState({ data: null, loading: true, error: null });
    client
      .listExperimentComparisons(controller.signal)
      .then((list) => {
        if (controller.signal.aborted) return null;
        setRunsList(list);
        const chosen = selectedPackId || list.default_run_id || list.runs[0] || "";
        if (!chosen) {
          throw new Error(
            "No verified experiment comparison pack is available on the API.",
          );
        }
        return client.getExperimentComparison(chosen, controller.signal);
      })
      .then((pack) => {
        if (!pack || controller.signal.aborted) return;
        setPackState({ data: pack, loading: false, error: null });
        setStock((cur) =>
          pack.dimensions.stocks.some((s) => s.id === cur)
            ? cur
            : (pack.dimensions.stocks[0]?.id ?? ""),
        );
        setLabel((cur) =>
          pack.dimensions.labels.some((l) => l.id === cur)
            ? cur
            : (pack.dimensions.labels[0]?.id ?? ""),
        );
        setTestPeriod((cur) =>
          pack.dimensions.test_periods.some((p) => p.id === cur)
            ? cur
            : (pack.dimensions.test_periods[0]?.id ?? ""),
        );
        setModelId((cur) =>
          cur === "ALL" || pack.dimensions.models.some((m) => m.id === cur)
            ? cur
            : "ALL",
        );
        setArm((cur) =>
          cur === "ALL" || pack.dimensions.arms.some((a) => a.id === cur)
            ? cur
            : "ALL",
        );
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        setPackState({
          data: null,
          loading: false,
          error: apiErrorMessage(error),
        });
      });
    return () => controller.abort();
  }, [client, selectedPackId, reloadNonce]);

  const pack = packState.data;

  const armLabelMap = useMemo(() => {
    const m = new Map<string, string>();
    pack?.dimensions.arms.forEach((a) => m.set(a.id, a.label));
    return m;
  }, [pack]);

  const modelLabelMap = useMemo(() => {
    const m = new Map<string, string>();
    pack?.dimensions.models.forEach((item) => m.set(item.id, item.label));
    return m;
  }, [pack]);

  const selectedStockMeta = useMemo(
    () => pack?.dimensions.stocks.find((s) => s.id === stock) ?? null,
    [pack, stock],
  );
  const selectedPeriodMeta = useMemo(
    () => pack?.dimensions.test_periods.find((p) => p.id === testPeriod) ?? null,
    [pack, testPeriod],
  );

  // Periods that actually have rows for the selected stock
  const availablePeriods = useMemo(() => {
    if (!pack) return [];
    const present = new Set(
      pack.records.filter((r) => r.stock === stock).map((r) => r.test_period),
    );
    return pack.dimensions.test_periods.filter((p) => present.has(p.id));
  }, [pack, stock]);

  // Keep testPeriod valid if switching from OGDC (which has 219d slice) to POOLED/PPL
  useEffect(() => {
    const firstPeriod = availablePeriods[0];
    if (
      firstPeriod &&
      !availablePeriods.some((p) => p.id === testPeriod)
    ) {
      setTestPeriod(firstPeriod.id);
    }
  }, [availablePeriods, testPeriod]);

  const filteredRecords: ExperimentComparisonRecord[] = useMemo(() => {
    if (!pack) return [];
    return pack.records.filter(
      (r) =>
        r.stock === stock &&
        r.label === label &&
        r.test_period === testPeriod &&
        (modelId === "ALL" || r.model_id === modelId) &&
        (arm === "ALL" || r.arm === arm),
    );
  }, [pack, stock, label, testPeriod, modelId, arm]);

  const firstRecord = filteredRecords[0] ?? null;

  if (packState.loading) {
    return (
      <section className="state-panel loading-state" role="status" aria-live="polite">
        <div className="loading-orbit" aria-hidden="true">
          <span />
        </div>
        <p className="eyebrow">PAISA results explorer</p>
        <h1>Verifying experiment comparison pack…</h1>
      </section>
    );
  }

  if (packState.error || !pack) {
    return (
      <section className="state-panel error-state" role="alert">
        <span className="state-icon" aria-hidden="true">!</span>
        <p className="eyebrow">Integrity / API error</p>
        <h1>Could not load verified experiment comparison pack</h1>
        <p>{packState.error ?? "No verified experiment comparison pack is available."}</p>
        <p className="state-help">
          The dashboard verifies SHA-256 checksums before rendering and never
          substitutes fixture or unverified data.
        </p>
        <button
          className="button button-primary"
          type="button"
          onClick={() => setReloadNonce((n) => n + 1)}
        >
          Retry verification
        </button>
      </section>
    );
  }

  const showOpenPriceWarning =
    label === "open_to_close" &&
    selectedStockMeta !== null &&
    !selectedStockMeta.open_price_verified;

  // Chart scaling: compare balanced accuracy across filtered variations on same days
  const minVal = Math.min(
    0.44,
    ...filteredRecords.map((r) => r.balanced_accuracy),
    firstRecord ? firstRecord.baselines.prev_dir_bal_acc : 0.5,
  );
  const maxVal = Math.max(
    0.55,
    ...filteredRecords.map((r) => r.balanced_accuracy),
    firstRecord ? firstRecord.baselines.prev_dir_bal_acc : 0.52,
  );
  const scaleSpan = Math.max(maxVal - minVal, 0.04);
  const toPctWidth = (val: number) =>
    `${Math.max(2, Math.min(100, ((val - minVal) / scaleSpan) * 100))}%`;

  const armColorIndex = new Map<string, string>();
  pack.dimensions.arms.forEach((a, idx) => {
    armColorIndex.set(a.id, ARM_PALETTE[idx % ARM_PALETTE.length] ?? "#1e4d3b");
  });

  const hasAnyPortfolio = filteredRecords.some((r) => r.portfolio_result !== null);

  return (
    <div className="view-stack">
      <header className="view-header">
        <div>
          <p className="eyebrow">
            Experiments explorer · {pack.dimensions.models.length} models ·{" "}
            {pack.dimensions.arms.length} input versions
          </p>
          <h1>Compare every experiment variation on the same days</h1>
          <p className="view-lead">
            Filter by stock, model, input version, target label, and walk-forward
            period. Every figure is loaded from a SHA-256-verified pack with
            baselines and date-block bootstrap significance beside each result.
          </p>
        </div>
        {runsList && runsList.runs.length > 1 ? (
          <div className="control-group">
            <label htmlFor="exp-pack-select">Verified pack</label>
            <select
              id="exp-pack-select"
              value={selectedPackId || pack.run_id}
              onChange={(e) => setSelectedPackId(e.target.value)}
            >
              {runsList.runs.map((runId) => (
                <option key={runId} value={runId}>
                  {runId}
                </option>
              ))}
            </select>
          </div>
        ) : null}
      </header>

      <div className="disclaimer-inline" role="note">
        <strong>Academic simulation; not financial advice.</strong>{" "}
        {pack.significance_policy}
      </div>

      {/* 5 Dynamic Drop-Down Controls */}
      <section className="panel" aria-label="Experiment filters">
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(185px, 1fr))",
            gap: "0.85rem",
          }}
        >
          <div className="control-group" style={{ minWidth: 0 }}>
            <label htmlFor="exp-stock-select">Stock / universe</label>
            <select
              id="exp-stock-select"
              style={{ width: "100%", maxWidth: "100%" }}
              value={stock}
              onChange={(e) => setStock(e.target.value)}
            >
              {pack.dimensions.stocks.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </div>

          <div className="control-group" style={{ minWidth: 0 }}>
            <label htmlFor="exp-model-select">Model</label>
            <select
              id="exp-model-select"
              style={{ width: "100%", maxWidth: "100%" }}
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
            >
              <option value="ALL">
                All {pack.dimensions.models.length} models
              </option>
              {pack.dimensions.models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>

          <div className="control-group" style={{ minWidth: 0 }}>
            <label htmlFor="exp-arm-select">Input version (arm)</label>
            <select
              id="exp-arm-select"
              style={{ width: "100%", maxWidth: "100%" }}
              value={arm}
              onChange={(e) => setArm(e.target.value)}
            >
              <option value="ALL">
                All {pack.dimensions.arms.length} input versions
              </option>
              {pack.dimensions.arms.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.label}
                </option>
              ))}
            </select>
          </div>

          <div className="control-group" style={{ minWidth: 0 }}>
            <label htmlFor="exp-label-select">Target label</label>
            <select
              id="exp-label-select"
              style={{ width: "100%", maxWidth: "100%" }}
              value={label}
              onChange={(e) => setLabel(e.target.value)}
            >
              {pack.dimensions.labels.map((l) => (
                <option key={l.id} value={l.id}>
                  {l.label}
                </option>
              ))}
            </select>
          </div>

          <div className="control-group" style={{ minWidth: 0 }}>
            <label htmlFor="exp-period-select">Test period</label>
            <select
              id="exp-period-select"
              style={{ width: "100%", maxWidth: "100%" }}
              value={testPeriod}
              onChange={(e) => setTestPeriod(e.target.value)}
            >
              {availablePeriods.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
            </select>
          </div>
        </div>
      </section>

      {/* Conditional Safety & Caveat Banners */}
      {selectedPeriodMeta?.is_repeated_evaluation ? (
        <section
          className="panel"
          role="alert"
          style={{ borderLeft: "4px solid #c67a22", background: "#fffaf2" }}
        >
          <p className="eyebrow" style={{ color: "#9c5b0e" }}>
            Repeated evaluation warning
          </p>
          <p style={{ margin: 0 }}>
            <strong>Repeated evaluation on previously exposed dates:</strong>{" "}
            {selectedPeriodMeta.label} overlaps the December baseline holdout. Treat
            these figures as a repeated-evaluation reference, not a fresh
            out-of-sample test.
          </p>
        </section>
      ) : null}

      {showOpenPriceWarning ? (
        <section
          className="panel"
          role="alert"
          style={{ borderLeft: "4px solid #c03e4b", background: "#fff5f5" }}
        >
          <p className="eyebrow" style={{ color: "#9b2330" }}>
            Open-price caution ({stock})
          </p>
          <p style={{ margin: 0 }}>
            <strong>Open price not independently cross-checked:</strong>{" "}
            {firstRecord?.open_price_note ??
              "PPL, MARI, and POL open prices from pypsx were not independently cross-checked against PSX downloads; read open-to-close results with caution."}
          </p>
        </section>
      ) : null}

      {/* Baselines & Common Window Strip */}
      {firstRecord ? (
        <section
          aria-label="Matched-date baselines"
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))",
            gap: "0.85rem",
          }}
        >
          <article
            className="panel"
            style={{
              margin: 0,
              padding: "0.9rem 1rem",
              display: "flex",
              flexDirection: "column",
              gap: "0.25rem",
            }}
          >
            <p className="eyebrow" style={{ margin: 0 }}>Matched window</p>
            <strong style={{ fontSize: "1.25rem" }}>
              {formatInteger(firstRecord.rows)} rows
            </strong>
            <span style={{ fontSize: "0.82rem", color: "#5b635e" }}>
              {firstRecord.date_start} to {firstRecord.date_end}
            </span>
          </article>
          <article
            className="panel"
            style={{
              margin: 0,
              padding: "0.9rem 1rem",
              display: "flex",
              flexDirection: "column",
              gap: "0.25rem",
            }}
          >
            <p className="eyebrow" style={{ margin: 0 }}>Previous-day direction baseline</p>
            <strong style={{ fontSize: "1.25rem" }}>
              {pct(firstRecord.baselines.prev_dir_bal_acc)}
            </strong>
            <span style={{ fontSize: "0.82rem", color: "#5b635e" }}>
              MCC {signedNum(firstRecord.baselines.prev_dir_mcc)} · Acc{" "}
              {pct(firstRecord.baselines.prev_dir_acc)}
            </span>
          </article>
          <article
            className="panel"
            style={{
              margin: 0,
              padding: "0.9rem 1rem",
              display: "flex",
              flexDirection: "column",
              gap: "0.25rem",
            }}
          >
            <p className="eyebrow" style={{ margin: 0 }}>Majority-class baseline</p>
            <strong style={{ fontSize: "1.25rem" }}>
              {pct(firstRecord.baselines.majority_class_bal_acc)}
            </strong>
            <span style={{ fontSize: "0.82rem", color: "#5b635e" }}>
              Acc {pct(firstRecord.baselines.majority_class_acc)}
            </span>
          </article>
          <article
            className="panel"
            style={{
              margin: 0,
              padding: "0.9rem 1rem",
              display: "flex",
              flexDirection: "column",
              gap: "0.25rem",
            }}
          >
            <p className="eyebrow" style={{ margin: 0 }}>Buy-and-hold reference</p>
            <strong style={{ fontSize: "1.25rem" }}>
              {firstRecord.baselines.buy_and_hold_return >= 0 ? "+" : "−"}
              {formatNumber(
                Math.abs(firstRecord.baselines.buy_and_hold_return * 100),
                2,
              )}
              %
            </strong>
            <span style={{ fontSize: "0.82rem", color: "#5b635e" }}>
              Compounded {label.replaceAll("_", "-")}
            </span>
          </article>
        </section>
      ) : null}

      {/* Visual Comparison Chart */}
      <section className="panel" aria-label="Balanced accuracy comparison chart">
        <div className="panel-header">
          <div>
            <p className="eyebrow">Same-day comparison chart</p>
            <h2>
              Balanced accuracy vs. previous-day direction baseline (
              {firstRecord ? pct(firstRecord.baselines.prev_dir_bal_acc) : "—"})
            </h2>
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem", fontSize: "0.8rem" }}>
            {pack.dimensions.arms.map((a) => (
              <span key={a.id} style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
                <span
                  style={{
                    width: 10,
                    height: 10,
                    borderRadius: 2,
                    background: armColorIndex.get(a.id),
                    display: "inline-block",
                  }}
                />
                {a.label}
              </span>
            ))}
          </div>
        </div>

        {filteredRecords.length === 0 ? (
          <p className="empty-note">No records match the current filter selection.</p>
        ) : (
          <div style={{ position: "relative", paddingTop: "0.5rem" }}>
            {firstRecord ? (
              <div
                style={{
                  fontSize: "0.78rem",
                  color: "#5b635e",
                  marginBottom: "0.5rem",
                  display: "flex",
                  justifyContent: "space-between",
                }}
              >
                <span>Scale: {pct(minVal)}</span>
                <span>
                  Dashed line = previous-day direction baseline (
                  {pct(firstRecord.baselines.prev_dir_bal_acc)})
                </span>
                <span>{pct(maxVal)}</span>
              </div>
            ) : null}
            <div style={{ display: "flex", flexDirection: "column", gap: "0.45rem", position: "relative" }}>
              {filteredRecords.map((row) => {
                const color = armColorIndex.get(row.arm) ?? "#1e4d3b";
                const preplannedSig =
                  (row.bootstrap_vs_price_only?.significant_05 &&
                    isPreplannedVsPrice(row)) ||
                  (row.bootstrap_vs_macro?.significant_05 &&
                    isPreplannedVsMacro(row));
                const exploratorySig =
                  (row.bootstrap_vs_price_only?.significant_05 &&
                    !isPreplannedVsPrice(row)) ||
                  (row.bootstrap_vs_macro?.significant_05 &&
                    !isPreplannedVsMacro(row));
                const sigStar = preplannedSig
                  ? " *"
                  : exploratorySig
                    ? " †"
                    : "";
                return (
                  <div
                    key={`${row.stock}-${row.label}-${row.test_period}-${row.model_id}-${row.arm}`}
                    style={{
                      display: "grid",
                      gridTemplateColumns: "230px 1fr 82px",
                      alignItems: "center",
                      gap: "0.75rem",
                      fontSize: "0.85rem",
                    }}
                  >
                    <span
                      style={{
                        whiteSpace: "nowrap",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        fontWeight: 500,
                      }}
                      title={`${row.model_id} · ${armLabelMap.get(row.arm) ?? row.arm}`}
                    >
                      {row.model_id} · {armLabelMap.get(row.arm) ?? row.arm}
                    </span>
                    <div
                      style={{
                        position: "relative",
                        height: 18,
                        background: "#eef2ef",
                        borderRadius: 4,
                        overflow: "hidden",
                      }}
                    >
                      <div
                        style={{
                          width: toPctWidth(row.balanced_accuracy),
                          height: "100%",
                          background: color,
                          borderRadius: 4,
                        }}
                      />
                      {firstRecord ? (
                        <div
                          aria-hidden="true"
                          style={{
                            position: "absolute",
                            top: 0,
                            bottom: 0,
                            left: toPctWidth(firstRecord.baselines.prev_dir_bal_acc),
                            borderLeft: "2px dashed #1f2421",
                          }}
                        />
                      ) : null}
                    </div>
                    <strong style={{ textAlign: "right", fontVariantNumeric: "tabular-nums" }}>
                      {pct(row.balanced_accuracy)}
                      {sigStar}
                    </strong>
                  </div>
                );
              })}
            </div>
            <p
              style={{
                fontSize: "0.78rem",
                color: "#5b635e",
                margin: "0.75rem 0 0",
              }}
            >
              <strong>*</strong> p &lt; 0.05 on one of the 48 pre-planned
              walk-forward comparisons (C − A and E − D on OGDC &amp; POOLED).{" "}
              <strong>†</strong> p &lt; 0.05 exploratory (outside the 48
              pre-planned comparisons).
            </p>
          </div>
        )}
      </section>

      {/* Detailed Comparison Table */}
      <section className="panel" aria-label="Experiment comparison table">
        <div className="panel-header">
          <div>
            <p className="eyebrow">Matched-date metrics table</p>
            <h2>
              {selectedStockMeta?.label ?? stock} ·{" "}
              {pack.dimensions.labels.find((l) => l.id === label)?.label ?? label}
            </h2>
          </div>
          <span className="pill">
            {filteredRecords.length} variation{filteredRecords.length === 1 ? "" : "s"} ·{" "}
            {selectedPeriodMeta?.is_repeated_evaluation
              ? "Repeated evaluation"
              : "Walk-forward OOS"}
          </span>
        </div>

        <p
          style={{
            fontSize: "0.78rem",
            color: "#5b635e",
            margin: "0 0 0.75rem",
          }}
        >
          Only <strong>C − A</strong> and <strong>E − D</strong> on{" "}
          <code>walk_forward_all</code> (OGDC &amp; POOLED) are the 48
          pre-planned comparisons (marked <strong>*</strong> when p &lt; 0.05);
          other p &lt; 0.05 cells are exploratory (marked <strong>†</strong>).
        </p>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Input version</th>
                <th className="num">Bal. acc</th>
                <th className="num">MCC</th>
                <th className="num">Accuracy</th>
                <th className="num">Prev-dir baseline</th>
                <th className="num">Δ vs Price (boot 95% CI, p)</th>
                <th className="num">Δ vs Macro (E − D)</th>
                {hasAnyPortfolio ? (
                  <th className="num">Portfolio (where simulated)</th>
                ) : null}
              </tr>
            </thead>
            <tbody>
              {filteredRecords.map((row) => {
                const bp = row.bootstrap_vs_price_only;
                const bm = row.bootstrap_vs_macro;
                const port = row.portfolio_result;
                return (
                  <tr
                    key={`tbl-${row.stock}-${row.label}-${row.test_period}-${row.model_id}-${row.arm}`}
                  >
                    <td>
                      <strong>{row.model_id}</strong>
                      <div style={{ fontSize: "0.75rem", color: "#5b635e" }}>
                        {(modelLabelMap.get(row.model_id) ?? row.model_id).replace(
                          `${row.model_id} · `,
                          "",
                        )}
                      </div>
                    </td>
                    <td>{armLabelMap.get(row.arm) ?? row.arm}</td>
                    <td className="num">
                      <strong>{pct(row.balanced_accuracy)}</strong>
                    </td>
                    <td className="num">{signedNum(row.mcc)}</td>
                    <td className="num">{pct(row.accuracy)}</td>
                    <td className="num">{pct(row.baselines.prev_dir_bal_acc)}</td>
                    <td className="num">
                      {bp ? (
                        <>
                          <strong>
                            {signedPp(bp.diff_bal_acc)}
                            {sigMarker(bp.significant_05, isPreplannedVsPrice(row))}
                          </strong>
                          <div style={{ fontSize: "0.75rem", color: "#5b635e" }}>
                            [{signedPp(bp.ci_95_low)}, {signedPp(bp.ci_95_high)}] p=
                            {formatPValue(bp.p_value)}
                          </div>
                        </>
                      ) : (
                        "— (baseline arm)"
                      )}
                    </td>
                    <td className="num">
                      {bm ? (
                        <>
                          <strong>
                            {signedPp(bm.diff_bal_acc)}
                            {sigMarker(bm.significant_05, isPreplannedVsMacro(row))}
                          </strong>
                          <div style={{ fontSize: "0.75rem", color: "#5b635e" }}>
                            p={formatPValue(bm.p_value)}
                          </div>
                        </>
                      ) : (
                        "—"
                      )}
                    </td>
                    {hasAnyPortfolio ? (
                      <td className="num">
                        {port ? (
                          <>
                            <strong>PKR {formatNumber(port.ending_equity_pkr, 0)}</strong>
                            <div style={{ fontSize: "0.75rem", color: "#5b635e" }}>
                              {signedNum(port.total_return * 100, 2)}% · {port.number_of_trades}{" "}
                              trades
                            </div>
                          </>
                        ) : (
                          "Not simulated"
                        )}
                      </td>
                    ) : null}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Provenance & Limitations */}
      <section className="panel" aria-label="Pack provenance and limitations">
        <p className="eyebrow">Evidence & limitations</p>
        <h2>Verified artifact provenance</h2>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))",
            gap: "0.85rem",
            marginBottom: "1rem",
          }}
        >
          <div style={{ display: "flex", flexDirection: "column", gap: "0.15rem" }}>
            <span style={{ fontSize: "0.78rem", color: "#5b635e" }}>Pack run ID</span>
            <strong style={{ wordBreak: "break-all" }}>{pack.run_id}</strong>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.15rem" }}>
            <span style={{ fontSize: "0.78rem", color: "#5b635e" }}>Verification</span>
            <strong>PASS · SHA-256 re-checked on load</strong>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.15rem" }}>
            <span style={{ fontSize: "0.78rem", color: "#5b635e" }}>Manifest SHA-256</span>
            <strong>{pack.manifest_sha256.slice(0, 16)}…</strong>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.15rem" }}>
            <span style={{ fontSize: "0.78rem", color: "#5b635e" }}>Records in pack</span>
            <strong>{formatInteger(pack.record_count)}</strong>
          </div>
        </div>
        <p style={{ fontSize: "0.88rem", color: "#3d4540" }}>{pack.timing_policy}</p>
        <ul style={{ margin: "0.5rem 0 0", paddingLeft: "1.2rem", fontSize: "0.88rem" }}>
          {pack.limitations.map((item) => (
            <li key={item} style={{ marginBottom: "0.3rem" }}>
              {item}
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
