import { useEffect, useState } from "react";

import { App } from "./App";
import { apiClient, type PaisaApiClient } from "./api/client";
import type { AuthSession } from "./api/controlSchemas";
import { LoginView } from "./components/LoginView";
import { Investor } from "./investor/Investor";

interface PlatformProps {
  client?: PaisaApiClient;
}

export function Platform({ client = apiClient }: PlatformProps) {
  const hasAuthClient = typeof client.getAuthSession === "function";
  const [authChecked, setAuthChecked] = useState(!hasAuthClient);
  const [authSession, setAuthSession] = useState<AuthSession | null>(null);

  useEffect(() => {
    if (!hasAuthClient) {
      setAuthChecked(true);
      return;
    }
    const controller = new AbortController();
    client
      .getAuthSession(controller.signal)
      .then((session) => {
        if (controller.signal.aborted) return;
        setAuthSession(session);
        setAuthChecked(true);
      })
      .catch(() => {
        if (controller.signal.aborted) return;
        setAuthSession(null);
        setAuthChecked(true);
      });
    return () => controller.abort();
  }, [client, hasAuthClient]);

  if (!authChecked) {
    return (
      <section className="state-panel loading-state" role="status" aria-live="polite">
        <div className="loading-orbit" aria-hidden="true">
          <span />
        </div>
        <p className="eyebrow">PAISA results API</p>
        <h1>Checking dashboard session…</h1>
      </section>
    );
  }

  if (authSession?.auth_enabled && !authSession.authenticated) {
    return (
      <LoginView
        client={client}
        onAuthenticated={(loggedIn) => {
          setAuthSession({
            auth_enabled: true,
            auth_configured: true,
            authenticated: true,
            username: loggedIn.username,
            csrf_token: loggedIn.csrf_token,
            expires_at_utc: loggedIn.expires_at_utc,
            disclaimer: loggedIn.disclaimer,
          });
        }}
      />
    );
  }

  return /^\/research\/?$/.test(window.location.pathname) ? (
    <App client={client} skipAuthGate initialAuthSession={authSession} />
  ) : (
    <Investor client={client} />
  );
}
