import { useState, type FormEvent } from "react";

import { apiErrorMessage, type PaisaApiClient } from "../api/client";
import type { LoginResponse } from "../api/controlSchemas";

interface LoginViewProps {
  client: PaisaApiClient;
  onAuthenticated: (session: LoginResponse) => void;
}

export function LoginView({ client, onAuthenticated }: LoginViewProps) {
  const [username, setUsername] = useState("admin");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      const result = await client.login(username.trim(), password);
      setPassword("");
      onAuthenticated(result);
    } catch (err) {
      setError(apiErrorMessage(err));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div
      style={{
        minHeight: "100vh",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: "2rem",
        background: "#f4f6f3",
      }}
    >
      <section
        className="panel"
        aria-label="PAISA dashboard sign in"
        style={{ width: "100%", maxWidth: 420, padding: "2rem" }}
      >
        <p className="eyebrow">PAISA · Predictive AI Stock Assessment</p>
        <h1 style={{ marginTop: "0.25rem", marginBottom: "0.5rem" }}>
          Sign in to dashboard
        </h1>
        <p style={{ color: "#5b635e", fontSize: "0.9rem", marginBottom: "1.25rem" }}>
          This PAISA instance is protected by a dashboard password. Sign in to
          view verified results and manage operations.
        </p>

        {error ? (
          <div
            role="alert"
            style={{
              background: "#fff5f5",
              borderLeft: "4px solid #c03e4b",
              padding: "0.75rem 1rem",
              marginBottom: "1rem",
              fontSize: "0.88rem",
            }}
          >
            {error}
          </div>
        ) : null}

        <form onSubmit={handleSubmit} style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
          <div className="control-group">
            <label htmlFor="login-username">Username</label>
            <input
              id="login-username"
              type="text"
              autoComplete="username"
              required
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              disabled={submitting}
              style={{ width: "100%", padding: "0.6rem 0.75rem" }}
            />
          </div>

          <div className="control-group">
            <label htmlFor="login-password">Password</label>
            <input
              id="login-password"
              type="password"
              autoComplete="current-password"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              disabled={submitting}
              style={{ width: "100%", padding: "0.6rem 0.75rem" }}
            />
          </div>

          <button
            className="button button-primary"
            type="submit"
            disabled={submitting || !username.trim() || !password}
          >
            {submitting ? "Signing in…" : "Sign in"}
          </button>
        </form>

        <p
          style={{
            marginTop: "1.25rem",
            fontSize: "0.78rem",
            color: "#5b635e",
            textAlign: "center",
          }}
        >
          Academic simulation; not financial advice.
        </p>
      </section>
    </div>
  );
}
