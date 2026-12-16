import { z } from "zod";

import { ACADEMIC_DISCLAIMER } from "./schemas";

const disclaimer = z.literal(ACADEMIC_DISCLAIMER);

const direction = z.enum(["up", "down"]);
export const predictionHistorySchema = z.object({
  ticker: z.string(),
  scored_sessions: z.number().int().nonnegative(),
  hit_rate: z.number().min(0).max(1).nullable(),
  previous_day_hit_rate: z.number().min(0).max(1).nullable(),
  rows: z.array(z.object({
    forecast_id: z.string(),
    target_session_date: z.string(),
    model_variant_id: z.string(),
    probability_up: z.number().min(0).max(1),
    predicted_direction: direction,
    actual_direction: direction.nullable(),
  })),
  disclaimer,
});
export type PredictionHistory = z.infer<typeof predictionHistorySchema>;

export const authSessionSchema = z.object({
  auth_enabled: z.boolean(),
  auth_configured: z.boolean(),
  authenticated: z.boolean(),
  username: z.string().nullable(),
  csrf_token: z.string().nullable(),
  expires_at_utc: z.string().optional(),
  disclaimer,
});

export const loginResponseSchema = z.object({
  authenticated: z.literal(true),
  username: z.string(),
  csrf_token: z.string(),
  expires_at_utc: z.string(),
  disclaimer,
});

export const logoutResponseSchema = z.object({
  authenticated: z.literal(false),
  disclaimer,
});

export const lastSuccessfulJobSchema = z.object({
  job_id: z.string(),
  job_type: z.string(),
  finished_at_utc: z.string().nullable(),
});

export const systemFreshnessSchema = z.object({
  active_comparison_run_id: z.string().nullable(),
  latest_forecast_pack_id: z.string().nullable(),
  latest_experiment_pack_id: z.string().nullable(),
  schedule_enabled: z.boolean(),
  daily_time_pkt: z.string(),
  last_price_date: z.string().nullable().optional(),
  last_forecast_time: z.string().nullable().optional(),
  last_news_refresh: z.string().nullable().optional(),
  last_successful_job: lastSuccessfulJobSchema.nullable().optional(),
  disclaimer,
});

export const adminSettingsSchema = z.object({
  stocks: z.array(z.string()),
  news_sources: z.record(z.string(), z.boolean()),
  stale_threshold_trading_days: z.number().int().min(1),
  updated_at_utc: z.string().nullable().optional(),
  updated_by: z.string().nullable().optional(),
  disclaimer,
});

export const adminScheduleSchema = z.object({
  enabled: z.boolean(),
  daily_time_pkt: z.string(),
  retry_time_pkt: z.string(),
  run_prices_and_forecast: z.boolean(),
  run_news: z.boolean(),
  quarterly_retrain_enabled: z.boolean(),
  updated_at_utc: z.string().nullable().optional(),
  updated_by: z.string().nullable().optional(),
  disclaimer,
});

export const secretStatusItemSchema = z.object({
  key_name: z.string(),
  configured: z.boolean(),
  updated_at_utc: z.string().nullable(),
});

export const adminSecretsStatusSchema = z.object({
  secrets: z.array(secretStatusItemSchema),
  disclaimer,
});

export const adminJobSchema = z.object({
  job_id: z.string(),
  job_type: z.string(),
  status: z.enum(["queued", "running", "succeeded", "failed", "cancelled"]),
  trigger_source: z.string(),
  requested_by: z.string(),
  params: z.record(z.string(), z.unknown()),
  created_at_utc: z.string(),
  started_at_utc: z.string().nullable(),
  finished_at_utc: z.string().nullable(),
  summary: z.record(z.string(), z.unknown()).nullable(),
  error_message: z.string().nullable(),
  cancel_requested: z.boolean(),
});

export const adminJobListSchema = z.object({
  total: z.number().int().nonnegative(),
  allowed_job_types: z.array(z.string()),
  jobs: z.array(adminJobSchema),
  disclaimer,
});

export const adminJobSingleSchema = z.object({
  job: adminJobSchema,
  disclaimer,
});

export const adminJobLogsSchema = z.object({
  job_id: z.string(),
  status: z.string(),
  entries: z.array(
    z.object({
      seq: z.number().int().positive(),
      timestamp_utc: z.string(),
      level: z.string(),
      message: z.string(),
    }),
  ),
  disclaimer,
});

export const adminComparisonRunItemSchema = z.object({
  run_id: z.string(),
  manifest_sha256: z.string().nullable(),
  status: z.string().nullable(),
  created_at_utc: z.string().nullable(),
  ticker: z.string().nullable(),
  selected_model: z.record(z.string(), z.unknown()).nullable(),
  holdout_window: z.string().nullable().optional(),
  val_balanced_accuracy: z.number().finite().nullable().optional(),
  holdout_balanced_accuracy: z.number().finite().nullable().optional(),
  prev_day_baseline_bal_acc: z.number().finite().nullable().optional(),
  verified: z.boolean(),
  is_active: z.boolean(),
  error: z.string().nullable(),
});

export const adminRunsListSchema = z.object({
  active_comparison_run_id: z.string().nullable(),
  promoted_at_utc: z.string().nullable(),
  promoted_by: z.string().nullable(),
  runs: z.array(adminComparisonRunItemSchema),
  disclaimer,
});

export const adminPromoteResponseSchema = z.object({
  active_pointer: z.object({
    pointer_name: z.string(),
    run_id: z.string(),
    manifest_sha256: z.string(),
    promoted_at_utc: z.string(),
    promoted_by: z.string(),
  }),
  forecast_rebuild_job: adminJobSchema.nullable(),
  disclaimer,
});

export type AuthSession = z.infer<typeof authSessionSchema>;
export type LoginResponse = z.infer<typeof loginResponseSchema>;
export type SystemFreshness = z.infer<typeof systemFreshnessSchema>;
export type AdminSettings = z.infer<typeof adminSettingsSchema>;
export type AdminSchedule = z.infer<typeof adminScheduleSchema>;
export type AdminSecretsStatus = z.infer<typeof adminSecretsStatusSchema>;
export type AdminJob = z.infer<typeof adminJobSchema>;
export type AdminJobList = z.infer<typeof adminJobListSchema>;
export type AdminJobLogs = z.infer<typeof adminJobLogsSchema>;
export type AdminRunsList = z.infer<typeof adminRunsListSchema>;
export type AdminPromoteResponse = z.infer<typeof adminPromoteResponseSchema>;
