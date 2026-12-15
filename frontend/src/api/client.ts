import type { ZodType } from "zod";

import { containsProhibitedPublicArtifactText } from "./publicText";
import {
  adminJobListSchema,
  adminJobLogsSchema,
  adminJobSingleSchema,
  adminPromoteResponseSchema,
  adminRunsListSchema,
  adminScheduleSchema,
  adminSecretsStatusSchema,
  adminSettingsSchema,
  authSessionSchema,
  loginResponseSchema,
  logoutResponseSchema,
  systemFreshnessSchema,
  type AdminJob,
  type AdminJobList,
  type AdminJobLogs,
  type AdminPromoteResponse,
  type AdminRunsList,
  type AdminSchedule,
  type AdminSecretsStatus,
  type AdminSettings,
  type AuthSession,
  type LoginResponse,
  type SystemFreshness,
  predictionHistorySchema,
} from "./controlSchemas";
import {
  experimentComparisonListSchema,
  experimentComparisonPackSchema,
  type ExperimentComparisonList,
  type ExperimentComparisonPack,
  explanationDetailSchema,
  explanationRunListSchema,
  localExplanationSchema,
  type ExplanationDetail,
  type ExplanationRunList,
  type LocalExplanation,
  benchmarksSchema,
  drawdownsSchema,
  equityCurvesSchema,
  experimentDetailSchema,
  experimentsSchema,
  historicalPricesSchema,
  leaderboardSchema,
  modelsSchema,
  newsSchema,
  portfoliosSchema,
  predictionSchema,
  forecastResponseSchema,
  evaluatedPredictionSchema,
  snapshotsSchema,
  sourceSchema,
  tradesSchema,
  unifiedBenchmarksSchema,
  unifiedCommonDateSchema,
  unifiedComparisonDetailSchema,
  unifiedComparisonListSchema,
  unifiedConfusionMatricesSchema,
  unifiedDrawdownsSchema,
  unifiedEquityCurvesSchema,
  unifiedExperimentDetailSchema,
  unifiedExperimentsSchema,
  unifiedPortfolioMetricsSchema,
  unifiedPortfolioRankingsSchema,
  unifiedPredictionMetricsSchema,
  unifiedPredictionRankingsSchema,
  unifiedSnapshotsSchema,
  unifiedSourcesSchema,
  unifiedSummarySchema,
  unifiedTradesSchema,
  unifiedValidationMetricsSchema,
  verticalSliceDetailSchema,
  verticalSliceListSchema,
  verticalSliceSummarySchema,
} from "./schemas";
import type {
  BenchmarksResponse,
  CoreRunData,
  DrawdownRow,
  DrawdownsResponse,
  EquityCurveRow,
  EquityCurvesResponse,
  ExperimentDetailResponse,
  ExperimentsResponse,
  HistoricalPricesPageResponse,
  HistoricalPricesResponse,
  LeaderboardResponse,
  ModelsResponse,
  NewsResponse,
  PortfoliosResponse,
  PredictionResponse,
  SelectedPredictionResponse,
  SnapshotsResponse,
  SourceResponse,
  TradesResponse,
  UnifiedBenchmarksResponse,
  UnifiedCommonDateResponse,
  UnifiedComparisonData,
  UnifiedComparisonDetailResponse,
  UnifiedComparisonListItem,
  UnifiedComparisonListResponse,
  UnifiedComparisonSummaryResponse,
  UnifiedConfusionMatricesResponse,
  UnifiedDrawdownsResponse,
  UnifiedEquityCurvesResponse,
  UnifiedExperimentDetailResponse,
  UnifiedExperimentsResponse,
  UnifiedPortfolioMetricsResponse,
  UnifiedPortfolioRankingsResponse,
  UnifiedPredictionMetricsResponse,
  UnifiedPredictionRankingsResponse,
  UnifiedSnapshotsResponse,
  UnifiedSourcesResponse,
  UnifiedTradesResponse,
  UnifiedValidationMetricsResponse,
  VerticalSliceDetailResponse,
  VerticalSliceListItem,
  VerticalSliceListResponse,
  VerticalSliceSummaryResponse,
} from "./types";

export type ApiErrorKind =
  | "http"
  | "network"
  | "timeout"
  | "cancelled"
  | "malformed";

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly kind: ApiErrorKind,
    public readonly status?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

function safeHttpMessage(status: number): string {
  if (status === 401) return "Dashboard sign-in required.";
  if (status === 403) return "Request rejected (CSRF or permission check failed).";
  if (status === 404) return "The requested PAISA result was not found.";
  if (status === 409) return "The PAISA result is not ready, failed integrity checks, or another job is active.";
  if (status === 422) return "The PAISA API rejected the request parameters.";
  if (status === 429) return "Too many attempts. Please wait and try again.";
  return `The PAISA API returned HTTP ${status}.`;
}

interface PageEnvelope<T> {
  total: number;
  limit: number;
  offset: number;
  rows: T[];
  run_id?: string;
}

const HISTORICAL_PRICE_PAGE_SIZE = 5_000;

function assertRunIdentity(response: { run_id: string }, expectedRunId: string): void {
  if (response.run_id !== expectedRunId) {
    throw new ApiError("The PAISA API returned inconsistent run identity.", "malformed");
  }
}

function assertExperimentIdentity(actualExperimentId: string, expectedExperimentId: string): void {
  if (actualExperimentId !== expectedExperimentId) {
    throw new ApiError(
      "The PAISA API returned inconsistent experiment identity.",
      "malformed",
    );
  }
}

function assertComparisonIdentity(
  response: { comparison_id: string },
  expectedComparisonId: string,
): void {
  if (response.comparison_id !== expectedComparisonId) {
    throw new ApiError(
      "The PAISA API returned inconsistent comparison identity.",
      "malformed",
    );
  }
}

function unifiedContextFingerprint(response: {
  schema_version: string;
  comparison_id: string;
  status: string;
  symbol: string;
  holdout_term: string;
  outcomes_are_not_combined: boolean;
  limitations: string[];
  disclaimer: string;
}): string {
  return JSON.stringify({
    schema_version: response.schema_version,
    comparison_id: response.comparison_id,
    status: response.status,
    symbol: response.symbol,
    holdout_term: response.holdout_term,
    outcomes_are_not_combined: response.outcomes_are_not_combined,
    limitations: response.limitations,
    disclaimer: response.disclaimer,
  });
}

function assertRequestedPage(
  response: PageEnvelope<unknown>,
  expectedLimit: number,
  expectedOffset: number,
): void {
  if (
    response.limit !== expectedLimit ||
    response.offset !== expectedOffset ||
    response.rows.length > response.limit ||
    response.offset + response.rows.length > response.total
  ) {
    throw new ApiError("The PAISA API returned inconsistent pagination metadata.", "malformed");
  }
}

function normalizeBaseUrl(value: string): string {
  const raw = value.trim();
  if (raw === "" || raw === "/") {
    return "";
  }
  const trimmed = raw.replace(/\/+$/, "");
  if (/^https?:\/\//i.test(trimmed)) {
    return trimmed;
  }
  if (/^\/(?!\/)[A-Za-z0-9/_-]*$/.test(trimmed)) {
    return trimmed;
  }
  throw new Error("VITE_PAISA_API_BASE_URL must be an HTTP(S) URL or a safe root-relative path");
}

export function configuredApiBaseUrl(): string {
  const explicit = import.meta.env.VITE_PAISA_API_BASE_URL;
  if (explicit !== undefined && explicit !== "") {
    return normalizeBaseUrl(explicit);
  }
  const viteBase = import.meta.env.BASE_URL ?? "/";
  if (viteBase && viteBase !== "/") {
    return normalizeBaseUrl(viteBase);
  }
  if (import.meta.env.PROD) {
    return "";
  }
  return normalizeBaseUrl("http://127.0.0.1:8000");
}

export class PaisaApiClient {
  readonly baseUrl: string;

  constructor(
    baseUrl = configuredApiBaseUrl(),
    private readonly timeoutMs = 30_000,
  ) {
    this.baseUrl = normalizeBaseUrl(baseUrl);
  }

  private async request<T>(
    path: string,
    schema: ZodType<T>,
    signal?: AbortSignal,
    timeoutMs = this.timeoutMs,
  ): Promise<T> {
    const controller = new AbortController();
    let timedOut = false;
    const abortFromCaller = () => controller.abort();
    if (signal?.aborted) {
      controller.abort();
    } else {
      signal?.addEventListener("abort", abortFromCaller, { once: true });
    }
    const timer = window.setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, timeoutMs);

    try {
      const response = await fetch(`${this.baseUrl}${path}`, {
        credentials: "include",
        headers: { Accept: "application/json" },
        signal: controller.signal,
      });
      let payload: unknown;
      try {
        payload = await response.json();
      } catch {
        throw new ApiError(
          "The PAISA API returned a non-JSON response.",
          "malformed",
          response.status,
        );
      }
      if (!response.ok) {
        throw new ApiError(safeHttpMessage(response.status), "http", response.status);
      }
      if (containsProhibitedPublicArtifactText(payload)) {
        throw new ApiError(
          "The PAISA API response contained prohibited path or model-binary data.",
          "malformed",
          response.status,
        );
      }
      const parsed = schema.safeParse(payload);
      if (!parsed.success) {
        throw new ApiError(
          "The PAISA API returned data in an unexpected format.",
          "malformed",
          response.status,
        );
      }
      return parsed.data;
    } catch (error) {
      if (error instanceof ApiError) throw error;
      if (controller.signal.aborted) {
        if (timedOut) {
          throw new ApiError("The PAISA API request timed out.", "timeout");
        }
        throw new ApiError("The PAISA API request was cancelled.", "cancelled");
      }
      throw new ApiError(
        "Could not reach the PAISA API. Check that the backend is running.",
        "network",
      );
    } finally {
      window.clearTimeout(timer);
      signal?.removeEventListener("abort", abortFromCaller);
    }
  }

  private async requestForRun<T extends { run_id: string }>(
    path: string,
    schema: ZodType<T>,
    runId: string,
    signal?: AbortSignal,
  ): Promise<T> {
    const response = await this.request(path, schema, signal);
    assertRunIdentity(response, runId);
    return response;
  }

  private async requestForComparison<T extends { comparison_id: string }>(
    path: string,
    schema: ZodType<T>,
    comparisonId: string,
    signal?: AbortSignal,
  ): Promise<T> {
    const response = await this.request(path, schema, signal);
    assertComparisonIdentity(response, comparisonId);
    return response;
  }

  async listUnifiedComparisons(
    signal?: AbortSignal,
  ): Promise<UnifiedComparisonListResponse> {
    let firstPage: UnifiedComparisonListResponse | undefined;
    let listFingerprint: string | undefined;
    const { rows, total } = await this.collectPages<UnifiedComparisonListItem>(
      async (limit, offset) => {
        const page = await this.request(
          `/api/v1/unified-comparisons?limit=${limit}&offset=${offset}`,
          unifiedComparisonListSchema,
          signal,
        );
        const fingerprint = JSON.stringify({
          schema_version: page.schema_version,
          default_comparison_id: page.default_comparison_id,
          disclaimer: page.disclaimer,
        });
        if (listFingerprint === undefined) {
          listFingerprint = fingerprint;
          firstPage = page;
        } else if (listFingerprint !== fingerprint) {
          throw new ApiError(
            "The PAISA API returned inconsistent comparison-list context.",
            "malformed",
          );
        }
        return page;
      },
      (row) => row.comparison_id,
    );
    if (!firstPage) {
      throw new ApiError(
        "The PAISA API returned an incomplete paginated result.",
        "malformed",
      );
    }
    return {
      ...firstPage,
      total,
      limit: Math.max(firstPage.limit, rows.length),
      offset: 0,
      rows,
    };
  }

  getUnifiedComparison(
    comparisonId: string,
    signal?: AbortSignal,
  ): Promise<UnifiedComparisonDetailResponse> {
    return this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}`,
      unifiedComparisonDetailSchema,
      comparisonId,
      signal,
    );
  }

  getUnifiedSources(
    comparisonId: string,
    signal?: AbortSignal,
  ): Promise<UnifiedSourcesResponse> {
    return this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}/sources`,
      unifiedSourcesSchema,
      comparisonId,
      signal,
    );
  }

  getUnifiedSummary(
    comparisonId: string,
    signal?: AbortSignal,
  ): Promise<UnifiedComparisonSummaryResponse> {
    return this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}/summary`,
      unifiedSummarySchema,
      comparisonId,
      signal,
    );
  }

  getUnifiedPredictionMetrics(
    comparisonId: string,
    signal?: AbortSignal,
  ): Promise<UnifiedPredictionMetricsResponse> {
    return this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}/prediction-metrics`,
      unifiedPredictionMetricsSchema,
      comparisonId,
      signal,
    );
  }

  getUnifiedValidationMetrics(
    comparisonId: string,
    signal?: AbortSignal,
  ): Promise<UnifiedValidationMetricsResponse> {
    return this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}/validation-metrics`,
      unifiedValidationMetricsSchema,
      comparisonId,
      signal,
    );
  }

  getUnifiedPortfolioMetrics(
    comparisonId: string,
    signal?: AbortSignal,
  ): Promise<UnifiedPortfolioMetricsResponse> {
    return this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}/portfolio-metrics`,
      unifiedPortfolioMetricsSchema,
      comparisonId,
      signal,
    );
  }

  getUnifiedPredictionRankings(
    comparisonId: string,
    signal?: AbortSignal,
  ): Promise<UnifiedPredictionRankingsResponse> {
    return this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}/prediction-rankings`,
      unifiedPredictionRankingsSchema,
      comparisonId,
      signal,
    );
  }

  getUnifiedPortfolioRankings(
    comparisonId: string,
    signal?: AbortSignal,
  ): Promise<UnifiedPortfolioRankingsResponse> {
    return this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}/portfolio-rankings`,
      unifiedPortfolioRankingsSchema,
      comparisonId,
      signal,
    );
  }

  getUnifiedCommonDateContract(
    comparisonId: string,
    signal?: AbortSignal,
  ): Promise<UnifiedCommonDateResponse> {
    return this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}/common-date-contract`,
      unifiedCommonDateSchema,
      comparisonId,
      signal,
    );
  }

  getUnifiedConfusionMatrices(
    comparisonId: string,
    signal?: AbortSignal,
  ): Promise<UnifiedConfusionMatricesResponse> {
    return this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}/confusion-matrices`,
      unifiedConfusionMatricesSchema,
      comparisonId,
      signal,
    );
  }

  // The API re-verifies a SHAP pack in full on first load (about 15 s).
  async listExplanationRuns(signal?: AbortSignal): Promise<ExplanationRunList> {
    return this.request("/api/v1/explanations", explanationRunListSchema, signal);
  }

  async getExplanations(
    runId: string,
    signal?: AbortSignal,
  ): Promise<ExplanationDetail> {
    const response = await this.request(
      `/api/v1/explanations/${encodeURIComponent(runId)}`,
      explanationDetailSchema,
      signal,
      60_000,
    );
    assertRunIdentity(response, runId);
    return response;
  }

  async getLocalExplanation(
    runId: string,
    modelId: string,
    targetDate: string,
    signal?: AbortSignal,
  ): Promise<LocalExplanation> {
    const response = await this.request(
      `/api/v1/explanations/${encodeURIComponent(runId)}/local/${encodeURIComponent(
        modelId,
      )}/${encodeURIComponent(targetDate)}`,
      localExplanationSchema,
      signal,
      60_000,
    );
    assertRunIdentity(response, runId);
    if (response.model_id !== modelId || response.target_date !== targetDate) {
      throw new ApiError(
        "The PAISA API returned an explanation for a different model or date.",
        "malformed",
      );
    }
    return response;
  }

  async getUnifiedComparisonData(
    comparisonId: string,
    signal?: AbortSignal,
  ): Promise<UnifiedComparisonData> {
    const [
      detail,
      sources,
      summary,
      predictionMetrics,
      validationMetrics,
      portfolioMetrics,
      predictionRankings,
      portfolioRankings,
      commonDateContract,
      confusionMatrices,
    ] = await Promise.all([
      this.getUnifiedComparison(comparisonId, signal),
      this.getUnifiedSources(comparisonId, signal),
      this.getUnifiedSummary(comparisonId, signal),
      this.getUnifiedPredictionMetrics(comparisonId, signal),
      this.getUnifiedValidationMetrics(comparisonId, signal),
      this.getUnifiedPortfolioMetrics(comparisonId, signal),
      this.getUnifiedPredictionRankings(comparisonId, signal),
      this.getUnifiedPortfolioRankings(comparisonId, signal),
      this.getUnifiedCommonDateContract(comparisonId, signal),
      this.getUnifiedConfusionMatrices(comparisonId, signal),
    ]);
    const responses = [
      detail,
      sources,
      summary,
      predictionMetrics,
      validationMetrics,
      portfolioMetrics,
      predictionRankings,
      portfolioRankings,
      commonDateContract,
      confusionMatrices,
    ];
    const context = unifiedContextFingerprint(detail);
    if (responses.some((response) => unifiedContextFingerprint(response) !== context)) {
      throw new ApiError(
        "The PAISA API returned inconsistent unified-comparison context.",
        "malformed",
      );
    }
    if (
      detail.validation_count !== commonDateContract.validation.common_count ||
      detail.shared_holdout_count !==
        commonDateContract.shared_project_holdout.common_count ||
      summary.holdout_context.common_count !== detail.shared_holdout_count ||
      summary.holdout_context.target_start !==
        commonDateContract.shared_project_holdout.target_start ||
      summary.holdout_context.target_end !==
        commonDateContract.shared_project_holdout.target_end
    ) {
      throw new ApiError(
        "The PAISA API returned inconsistent common-date evidence.",
        "malformed",
      );
    }
    const registeredModels = new Map<string, string>(
      detail.models.map((model) => [model.variant_id, model.registered_model_id]),
    );
    const identityRows = [
      ...predictionMetrics.models,
      ...validationMetrics.models,
      ...portfolioMetrics.models.map((row) => ({
        competitor_id: row.variant_id,
        registered_model_id: row.registered_model_id,
      })),
    ];
    if (
      identityRows.some(
        (row) =>
          row.registered_model_id !== registeredModels.get(row.competitor_id),
      )
    ) {
      throw new ApiError(
        "The PAISA API returned inconsistent registered-model identity.",
        "malformed",
      );
    }
    return {
      detail,
      sources,
      summary,
      predictionMetrics,
      validationMetrics,
      portfolioMetrics,
      predictionRankings,
      portfolioRankings,
      commonDateContract,
      confusionMatrices,
    };
  }

  async listRuns(signal?: AbortSignal): Promise<VerticalSliceListResponse> {
    let firstPage: VerticalSliceListResponse | undefined;
    const { rows, total } = await this.collectPages<VerticalSliceListItem>(
      async (limit, offset) => {
        const page = await this.request(
          `/api/v1/vertical-slices?limit=${limit}&offset=${offset}`,
          verticalSliceListSchema,
          signal,
        );
        firstPage ??= page;
        return page;
      },
      (row) => row.run_id,
    );
    if (!firstPage) {
      throw new ApiError("The PAISA API returned an incomplete paginated result.", "malformed");
    }
    return {
      ...firstPage,
      total,
      limit: Math.max(firstPage.limit, rows.length),
      offset: 0,
      rows,
    };
  }

  getRun(runId: string, signal?: AbortSignal): Promise<VerticalSliceDetailResponse> {
    return this.requestForRun(
      `/api/v1/vertical-slices/${encodeURIComponent(runId)}`,
      verticalSliceDetailSchema,
      runId,
      signal,
    );
  }

  getSummary(runId: string, signal?: AbortSignal): Promise<VerticalSliceSummaryResponse> {
    return this.requestForRun(
      `/api/v1/vertical-slices/${encodeURIComponent(runId)}/summary`,
      verticalSliceSummarySchema,
      runId,
      signal,
    );
  }

  getLeaderboard(runId: string, signal?: AbortSignal): Promise<LeaderboardResponse> {
    return this.requestForRun(
      `/api/v1/vertical-slices/${encodeURIComponent(runId)}/leaderboard`,
      leaderboardSchema,
      runId,
      signal,
    );
  }

  getModels(runId: string, signal?: AbortSignal): Promise<ModelsResponse> {
    return this.requestForRun(
      `/api/v1/vertical-slices/${encodeURIComponent(runId)}/models`,
      modelsSchema,
      runId,
      signal,
    );
  }

  getPortfolios(runId: string, signal?: AbortSignal): Promise<PortfoliosResponse> {
    return this.requestForRun(
      `/api/v1/vertical-slices/${encodeURIComponent(runId)}/portfolios`,
      portfoliosSchema,
      runId,
      signal,
    );
  }

  getSource(runId: string, signal?: AbortSignal): Promise<SourceResponse> {
    return this.requestForRun(
      `/api/v1/vertical-slices/${encodeURIComponent(runId)}/source`,
      sourceSchema,
      runId,
      signal,
    );
  }

  getExperiments(runId: string, signal?: AbortSignal): Promise<ExperimentsResponse> {
    return this.requestForRun(
      `/api/v1/vertical-slices/${encodeURIComponent(runId)}/experiments`,
      experimentsSchema,
      runId,
      signal,
    );
  }

  async getCoreRunData(runId: string, signal?: AbortSignal): Promise<CoreRunData> {
    const [detail, summary, leaderboard, models, portfolios, source, experiments] =
      await Promise.all([
        this.getRun(runId, signal),
        this.getSummary(runId, signal),
        this.getLeaderboard(runId, signal),
        this.getModels(runId, signal),
        this.getPortfolios(runId, signal),
        this.getSource(runId, signal),
        this.getExperiments(runId, signal),
      ]);
    [detail, summary, leaderboard, models, portfolios, source, experiments].forEach(
      (response) => assertRunIdentity(response, runId),
    );
    return { detail, summary, leaderboard, models, portfolios, source, experiments };
  }

  private getEquityPage(
    runId: string,
    limit: number,
    offset: number,
    signal?: AbortSignal,
  ): Promise<EquityCurvesResponse> {
    return this.requestForRun(
      `/api/v1/vertical-slices/${encodeURIComponent(runId)}/equity-curves?limit=${limit}&offset=${offset}`,
      equityCurvesSchema,
      runId,
      signal,
    );
  }

  private getDrawdownPage(
    runId: string,
    limit: number,
    offset: number,
    signal?: AbortSignal,
  ): Promise<DrawdownsResponse> {
    return this.requestForRun(
      `/api/v1/vertical-slices/${encodeURIComponent(runId)}/drawdowns?limit=${limit}&offset=${offset}`,
      drawdownsSchema,
      runId,
      signal,
    );
  }

  private async collectPages<T>(
    fetchPage: (limit: number, offset: number) => Promise<PageEnvelope<T>>,
    rowKey: (row: T) => string,
    expectedRunId?: string,
    pageSize = 1000,
  ): Promise<{ rows: T[]; total: number }> {
    const rows: T[] = [];
    const seenRowKeys = new Set<string>();
    let expectedTotal: number | undefined;
    let offset = 0;
    for (let page = 0; page < 100; page += 1) {
      const response = await fetchPage(pageSize, offset);
      if (expectedRunId !== undefined && response.run_id !== expectedRunId) {
        throw new ApiError("The PAISA API returned inconsistent run identity.", "malformed");
      }
      if (response.limit !== pageSize || response.offset !== offset) {
        throw new ApiError("The PAISA API returned inconsistent pagination metadata.", "malformed");
      }
      if (expectedTotal === undefined) {
        expectedTotal = response.total;
      } else if (response.total !== expectedTotal) {
        throw new ApiError("The PAISA API returned inconsistent pagination metadata.", "malformed");
      }
      if (
        response.rows.length > response.limit ||
        rows.length + response.rows.length > expectedTotal
      ) {
        throw new ApiError("The PAISA API returned inconsistent pagination metadata.", "malformed");
      }
      for (const row of response.rows) {
        const key = rowKey(row);
        if (seenRowKeys.has(key)) {
          throw new ApiError("The PAISA API returned duplicate paginated rows.", "malformed");
        }
        seenRowKeys.add(key);
        rows.push(row);
      }
      if (rows.length === expectedTotal) return { rows, total: expectedTotal };
      if (response.rows.length === 0) {
        throw new ApiError("The PAISA API returned an incomplete paginated result.", "malformed");
      }
      offset += response.rows.length;
    }
    throw new ApiError("The PAISA API result exceeded the safe pagination limit.", "malformed");
  }

  async getAllEquityCurves(runId: string, signal?: AbortSignal): Promise<EquityCurveRow[]> {
    const { rows } = await this.collectPages(
      (limit, offset) => this.getEquityPage(runId, limit, offset, signal),
      (row) => `${row.series_id}\u0000${row.date}`,
      runId,
    );
    return rows;
  }

  async getAllDrawdowns(runId: string, signal?: AbortSignal): Promise<DrawdownRow[]> {
    const { rows } = await this.collectPages(
      (limit, offset) => this.getDrawdownPage(runId, limit, offset, signal),
      (row) => `${row.series_id}\u0000${row.date}`,
      runId,
    );
    return rows;
  }

  private getUnifiedEquityPage(
    comparisonId: string,
    limit: number,
    offset: number,
    signal?: AbortSignal,
  ): Promise<UnifiedEquityCurvesResponse> {
    return this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}/equity-curves?limit=${limit}&offset=${offset}`,
      unifiedEquityCurvesSchema,
      comparisonId,
      signal,
    );
  }

  private getUnifiedDrawdownPage(
    comparisonId: string,
    limit: number,
    offset: number,
    signal?: AbortSignal,
  ): Promise<UnifiedDrawdownsResponse> {
    return this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}/drawdowns?limit=${limit}&offset=${offset}`,
      unifiedDrawdownsSchema,
      comparisonId,
      signal,
    );
  }

  async getAllUnifiedEquityCurves(
    comparisonId: string,
    signal?: AbortSignal,
  ): Promise<EquityCurveRow[]> {
    const { rows } = await this.collectPages(
      (limit, offset) => this.getUnifiedEquityPage(comparisonId, limit, offset, signal),
      (row) => `${row.series_id}\u0000${row.date}`,
    );
    return rows;
  }

  async getAllUnifiedDrawdowns(
    comparisonId: string,
    signal?: AbortSignal,
  ): Promise<DrawdownRow[]> {
    const { rows } = await this.collectPages(
      (limit, offset) => this.getUnifiedDrawdownPage(comparisonId, limit, offset, signal),
      (row) => `${row.series_id}\u0000${row.date}`,
    );
    return rows;
  }

  getUnifiedExperiments(
    comparisonId: string,
    signal?: AbortSignal,
  ): Promise<UnifiedExperimentsResponse> {
    return this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}/experiments`,
      unifiedExperimentsSchema,
      comparisonId,
      signal,
    );
  }

  async getUnifiedExperiment(
    comparisonId: string,
    experimentId: string,
    signal?: AbortSignal,
  ): Promise<UnifiedExperimentDetailResponse> {
    const response = await this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}/experiments/${encodeURIComponent(experimentId)}`,
      unifiedExperimentDetailSchema,
      comparisonId,
      signal,
    );
    assertExperimentIdentity(response.configuration.experiment_id, experimentId);
    assertExperimentIdentity(response.result.experiment_id, experimentId);
    return response;
  }

  async getUnifiedTrades(
    comparisonId: string,
    experimentId: string,
    limit: number,
    offset: number,
    signal?: AbortSignal,
  ): Promise<UnifiedTradesResponse> {
    const response = await this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}/experiments/${encodeURIComponent(experimentId)}/trades?limit=${limit}&offset=${offset}`,
      unifiedTradesSchema,
      comparisonId,
      signal,
    );
    assertExperimentIdentity(response.experiment_id, experimentId);
    assertRequestedPage(response, limit, offset);
    return response;
  }

  async getUnifiedSnapshots(
    comparisonId: string,
    experimentId: string,
    limit: number,
    offset: number,
    signal?: AbortSignal,
  ): Promise<UnifiedSnapshotsResponse> {
    const response = await this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}/experiments/${encodeURIComponent(experimentId)}/snapshots?limit=${limit}&offset=${offset}`,
      unifiedSnapshotsSchema,
      comparisonId,
      signal,
    );
    assertExperimentIdentity(response.experiment_id, experimentId);
    assertRequestedPage(response, limit, offset);
    return response;
  }

  async getUnifiedBenchmarks(
    comparisonId: string,
    experimentId: string,
    limit: number,
    offset: number,
    signal?: AbortSignal,
  ): Promise<UnifiedBenchmarksResponse> {
    const response = await this.requestForComparison(
      `/api/v1/unified-comparisons/${encodeURIComponent(comparisonId)}/experiments/${encodeURIComponent(experimentId)}/benchmarks?limit=${limit}&offset=${offset}`,
      unifiedBenchmarksSchema,
      comparisonId,
      signal,
    );
    assertExperimentIdentity(response.experiment_id, experimentId);
    assertRequestedPage(response.cash_only, limit, offset);
    assertRequestedPage(response.buy_and_hold, limit, offset);
    assertRequestedPage(response.buy_and_hold_trades, limit, offset);
    return response;
  }

  private getHistoricalPricePage(
    runId: string,
    ticker: string,
    limit: number,
    offset: number,
    signal?: AbortSignal,
  ): Promise<HistoricalPricesPageResponse> {
    return this.requestForRun(
      `/api/v1/vertical-slices/${encodeURIComponent(runId)}/stocks/${encodeURIComponent(ticker)}/prices?limit=${limit}&offset=${offset}`,
      historicalPricesSchema,
      runId,
      signal,
    );
  }

  async getHistoricalPrices(
    runId: string,
    signal?: AbortSignal,
    ticker = "OGDC",
  ): Promise<HistoricalPricesResponse> {
    let firstPage: HistoricalPricesPageResponse | undefined;
    let contextFingerprint: string | undefined;
    const { rows, total } = await this.collectPages(
      async (limit, offset) => {
        const response = await this.getHistoricalPricePage(
          runId,
          ticker,
          limit,
          offset,
          signal,
        );
        if (response.ticker !== ticker) {
          throw new ApiError("The PAISA API returned inconsistent ticker identity.", "malformed");
        }
        const fingerprint = JSON.stringify({
          schema_version: response.schema_version,
          run_id: response.run_id,
          ticker: response.ticker,
          source_mode: response.source_mode,
          data_date_range: response.data_date_range,
          warnings: response.warnings,
          disclaimer: response.disclaimer,
        });
        if (contextFingerprint === undefined) {
          contextFingerprint = fingerprint;
          firstPage = response;
        } else if (fingerprint !== contextFingerprint) {
          throw new ApiError(
            "The PAISA API returned inconsistent historical-price context.",
            "malformed",
          );
        }
        return response;
      },
      (row) => row.date,
      runId,
      HISTORICAL_PRICE_PAGE_SIZE,
    );
    if (!firstPage) {
      throw new ApiError("The PAISA API returned an incomplete paginated result.", "malformed");
    }
    for (let index = 1; index < rows.length; index += 1) {
      if (rows[index - 1]!.date >= rows[index]!.date) {
        throw new ApiError(
          "The PAISA API returned historical prices outside chronological order.",
          "malformed",
        );
      }
    }
    if (
      total > 0 &&
      (rows[0]?.date !== firstPage.data_date_range.start ||
        rows[rows.length - 1]?.date !== firstPage.data_date_range.end)
    ) {
      throw new ApiError(
        "The PAISA API returned inconsistent historical-price coverage.",
        "malformed",
      );
    }
    return {
      schema_version: firstPage.schema_version,
      run_id: firstPage.run_id,
      ticker: firstPage.ticker,
      source_mode: firstPage.source_mode,
      data_date_range: firstPage.data_date_range,
      total,
      rows,
      warnings: firstPage.warnings,
      disclaimer: firstPage.disclaimer,
    };
  }

  async getExperiment(
    runId: string,
    experimentId: string,
    signal?: AbortSignal,
  ): Promise<ExperimentDetailResponse> {
    const response = await this.requestForRun(
      `/api/v1/vertical-slices/${encodeURIComponent(runId)}/experiments/${encodeURIComponent(experimentId)}`,
      experimentDetailSchema,
      runId,
      signal,
    );
    assertExperimentIdentity(response.configuration.experiment_id, experimentId);
    assertExperimentIdentity(response.result.experiment_id, experimentId);
    return response;
  }

  async getTrades(
    runId: string,
    experimentId: string,
    limit: number,
    offset: number,
    signal?: AbortSignal,
  ): Promise<TradesResponse> {
    const response = await this.requestForRun(
      `/api/v1/vertical-slices/${encodeURIComponent(runId)}/experiments/${encodeURIComponent(experimentId)}/trades?limit=${limit}&offset=${offset}`,
      tradesSchema,
      runId,
      signal,
    );
    assertExperimentIdentity(response.experiment_id, experimentId);
    assertRequestedPage(response, limit, offset);
    return response;
  }

  async getSnapshots(
    runId: string,
    experimentId: string,
    limit: number,
    offset: number,
    signal?: AbortSignal,
  ): Promise<SnapshotsResponse> {
    const response = await this.requestForRun(
      `/api/v1/vertical-slices/${encodeURIComponent(runId)}/experiments/${encodeURIComponent(experimentId)}/snapshots?limit=${limit}&offset=${offset}`,
      snapshotsSchema,
      runId,
      signal,
    );
    assertExperimentIdentity(response.experiment_id, experimentId);
    assertRequestedPage(response, limit, offset);
    return response;
  }

  async getBenchmarks(
    runId: string,
    experimentId: string,
    limit: number,
    offset: number,
    signal?: AbortSignal,
  ): Promise<BenchmarksResponse> {
    const response = await this.requestForRun(
      `/api/v1/vertical-slices/${encodeURIComponent(runId)}/experiments/${encodeURIComponent(experimentId)}/benchmarks?limit=${limit}&offset=${offset}`,
      benchmarksSchema,
      runId,
      signal,
    );
    assertExperimentIdentity(response.experiment_id, experimentId);
    assertRequestedPage(response.cash_only, limit, offset);
    assertRequestedPage(response.buy_and_hold, limit, offset);
    assertRequestedPage(response.buy_and_hold_trades, limit, offset);
    return response;
  }

  async getPrediction(ticker: string, signal?: AbortSignal): Promise<PredictionResponse> {
    const response = await this.request(
      `/predict/${encodeURIComponent(ticker)}`,
      predictionSchema,
      signal,
    );
    if (response.ticker !== ticker.toUpperCase()) {
      throw new ApiError(
        "The PAISA API returned a prediction for a different ticker.",
        "malformed",
      );
    }
    return response;
  }

  async getPredictionHistory(ticker: string, signal?: AbortSignal) {
    const result = await this.request(
      `/api/v1/prediction-history?ticker=${encodeURIComponent(ticker)}`,
      predictionHistorySchema,
      signal,
    );
    if (result.ticker !== ticker.toUpperCase()) {
      throw new ApiError("The PAISA API returned history for a different ticker.", "malformed");
    }
    return result;
  }

  async getSelectedPrediction(
    ticker: string,
    targetDate?: string,
    signal?: AbortSignal,
  ): Promise<SelectedPredictionResponse> {
    const query = targetDate ? `?target_date=${encodeURIComponent(targetDate)}` : "";
    const response = await this.request<SelectedPredictionResponse>(
      `/api/v1/predictions/selected/${encodeURIComponent(ticker)}${query}`,
      targetDate ? evaluatedPredictionSchema : forecastResponseSchema,
      signal,
    );
    if (targetDate && response.target_date !== targetDate) {
      throw new ApiError("The PAISA API returned a different evaluated session.", "malformed");
    }
    if (response.ticker !== ticker.toUpperCase()) {
      throw new ApiError(
        "The PAISA API returned a prediction for a different ticker.",
        "malformed",
      );
    }
    return response;
  }

  async getNews(ticker: string, limit: number, signal?: AbortSignal): Promise<NewsResponse> {
    const response = await this.request(
      `/news/${encodeURIComponent(ticker)}?limit=${limit}`,
      newsSchema,
      signal,
    );
    if (response.ticker !== ticker.toUpperCase()) {
      throw new ApiError("The PAISA API returned news for a different ticker.", "malformed");
    }
    return response;
  }

  async listExperimentComparisons(
    signal?: AbortSignal,
  ): Promise<ExperimentComparisonList> {
    return this.request(
      "/api/v1/experiment-comparisons",
      experimentComparisonListSchema,
      signal,
    );
  }

  async getExperimentComparison(
    runId?: string,
    signal?: AbortSignal,
  ): Promise<ExperimentComparisonPack> {
    const path = runId
      ? `/api/v1/experiment-comparisons/${encodeURIComponent(runId)}`
      : "/api/v1/experiment-comparisons/default";
    return this.request(path, experimentComparisonPackSchema, signal);
  }

  private async mutate<T>(
    path: string,
    method: "POST" | "PUT",
    body: unknown,
    schema: ZodType<T>,
    csrfToken?: string | null,
    signal?: AbortSignal,
  ): Promise<T> {
    const headers: Record<string, string> = {
      Accept: "application/json",
      "Content-Type": "application/json",
    };
    if (csrfToken) {
      headers["X-PAISA-CSRF-Token"] = csrfToken;
    }
    let response: Response;
    try {
      response = await fetch(`${this.baseUrl}${path}`, {
        method,
        credentials: "include",
        headers,
        body: body === undefined ? undefined : JSON.stringify(body),
        signal,
      });
    } catch {
      throw new ApiError(
        "Could not reach the PAISA API. Check that the backend is running.",
        "network",
      );
    }
    let payload: unknown;
    try {
      payload = await response.json();
    } catch {
      throw new ApiError(
        "The PAISA API returned a non-JSON response.",
        "malformed",
        response.status,
      );
    }
    if (!response.ok) {
      const detail =
        payload && typeof payload === "object" && "detail" in payload && typeof (payload as { detail: unknown }).detail === "string"
          ? (payload as { detail: string }).detail
          : safeHttpMessage(response.status);
      throw new ApiError(detail, "http", response.status);
    }
    const parsed = schema.safeParse(payload);
    if (!parsed.success) {
      throw new ApiError(
        "The PAISA API returned data in an unexpected format.",
        "malformed",
        response.status,
      );
    }
    return parsed.data;
  }

  async getAuthSession(signal?: AbortSignal): Promise<AuthSession> {
    return this.request("/api/v1/auth/session", authSessionSchema, signal);
  }

  async login(username: string, password: string, signal?: AbortSignal): Promise<LoginResponse> {
    return this.mutate(
      "/api/v1/auth/login",
      "POST",
      { username, password },
      loginResponseSchema,
      null,
      signal,
    );
  }

  async logout(signal?: AbortSignal): Promise<void> {
    await this.mutate("/api/v1/auth/logout", "POST", undefined, logoutResponseSchema, null, signal);
  }

  async getSystemFreshness(signal?: AbortSignal): Promise<SystemFreshness> {
    return this.request("/api/v1/system/freshness", systemFreshnessSchema, signal);
  }

  async getAdminSettings(signal?: AbortSignal): Promise<AdminSettings> {
    return this.request("/api/v1/admin/settings", adminSettingsSchema, signal);
  }

  async updateAdminSettings(
    payload: {
      stocks?: string[];
      news_sources?: Record<string, boolean>;
      stale_threshold_trading_days?: number;
    },
    csrfToken: string,
    signal?: AbortSignal,
  ): Promise<AdminSettings> {
    return this.mutate(
      "/api/v1/admin/settings",
      "PUT",
      payload,
      adminSettingsSchema,
      csrfToken,
      signal,
    );
  }

  async getAdminSchedule(signal?: AbortSignal): Promise<AdminSchedule> {
    return this.request("/api/v1/admin/schedule", adminScheduleSchema, signal);
  }

  async updateAdminSchedule(
    payload: {
      enabled: boolean;
      daily_time_pkt: string;
      retry_time_pkt: string;
      run_prices_and_forecast: boolean;
      run_news: boolean;
      quarterly_retrain_enabled: boolean;
    },
    csrfToken: string,
    signal?: AbortSignal,
  ): Promise<AdminSchedule> {
    return this.mutate(
      "/api/v1/admin/schedule",
      "PUT",
      payload,
      adminScheduleSchema,
      csrfToken,
      signal,
    );
  }

  async getAdminSecretsStatus(signal?: AbortSignal): Promise<AdminSecretsStatus> {
    return this.request("/api/v1/admin/secrets/status", adminSecretsStatusSchema, signal);
  }

  async updateAdminSecrets(
    secrets: Record<string, string>,
    csrfToken: string,
    signal?: AbortSignal,
  ): Promise<AdminSecretsStatus> {
    return this.mutate(
      "/api/v1/admin/secrets",
      "PUT",
      { secrets },
      adminSecretsStatusSchema,
      csrfToken,
      signal,
    );
  }

  async listAdminJobs(limit = 20, signal?: AbortSignal): Promise<AdminJobList> {
    return this.request(`/api/v1/admin/jobs?limit=${limit}`, adminJobListSchema, signal);
  }

  async createAdminJob(
    jobType: string,
    ticker: string | null,
    csrfToken: string,
    signal?: AbortSignal,
  ): Promise<AdminJob> {
    const body: Record<string, unknown> = { job_type: jobType };
    if (ticker) body.ticker = ticker;
    const resp = await this.mutate(
      "/api/v1/admin/jobs",
      "POST",
      body,
      adminJobSingleSchema,
      csrfToken,
      signal,
    );
    return resp.job;
  }

  async getAdminJobLogs(
    jobId: string,
    afterSeq = 0,
    signal?: AbortSignal,
  ): Promise<AdminJobLogs> {
    return this.request(
      `/api/v1/admin/jobs/${encodeURIComponent(jobId)}/logs?after_seq=${afterSeq}`,
      adminJobLogsSchema,
      signal,
    );
  }

  async cancelAdminJob(
    jobId: string,
    csrfToken: string,
    signal?: AbortSignal,
  ): Promise<AdminJob> {
    const resp = await this.mutate(
      `/api/v1/admin/jobs/${encodeURIComponent(jobId)}/cancel`,
      "POST",
      undefined,
      adminJobSingleSchema,
      csrfToken,
      signal,
    );
    return resp.job;
  }

  async listAdminRuns(signal?: AbortSignal): Promise<AdminRunsList> {
    return this.request("/api/v1/admin/runs", adminRunsListSchema, signal);
  }

  async promoteActiveRun(
    comparisonRunId: string,
    csrfToken: string,
    signal?: AbortSignal,
  ): Promise<AdminPromoteResponse> {
    return this.mutate(
      "/api/v1/admin/active-run",
      "POST",
      { comparison_run_id: comparisonRunId, enqueue_forecast_rebuild: true },
      adminPromoteResponseSchema,
      csrfToken,
      signal,
    );
  }
}

export const apiClient = new PaisaApiClient();

export function apiErrorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  return "An unexpected dashboard error occurred.";
}
