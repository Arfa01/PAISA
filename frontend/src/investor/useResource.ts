import { useCallback, useEffect, useState } from "react";
import { ApiError } from "../api/client";
type Load<T> = (signal: AbortSignal) => Promise<T | null>;
export type Resource<T> = {
  data: T | null;
  status: "loading" | "ready" | "empty" | "unavailable" | "error";
  retry: () => void;
};

export function useResource<T>(load: Load<T>, enabled = true): Resource<T> {
  const [attempt, setAttempt] = useState(0);
  // Keep recovery listeners attached when navigation renders during hashchange.
  const retry = useCallback(() => setAttempt(n => n + 1), []);
  const [result, setResult] = useState<{
    load: Load<T>; attempt: number; data: T | null; status: Resource<T>["status"];
  }>();
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    const { signal } = controller;
    // Let StrictMode clean up its first mount before starting network requests.
    queueMicrotask(async () => {
      if (signal.aborted) return;
      try {
        const data = await load(signal);
        if (!signal.aborted) setResult({ load, attempt, data, status: data ? "ready" : "empty" });
      } catch (error) {
        const missing = error instanceof ApiError && (error.status === 404 || error.status === 409);
        if (!signal.aborted) setResult({ load, attempt, data: null, status: missing ? "unavailable" : "error" });
      }
    });
    return () => controller.abort();
  }, [load, enabled, attempt]);
  const current = enabled && result?.load === load && result.attempt === attempt ? result : null;
  return { data: current?.data ?? null, status: current?.status ?? "loading", retry };
}
