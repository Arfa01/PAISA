"""Authentication, whole-dashboard password gate, CSRF, and rate limiting for PAISA.

Password hashing uses Python stdlib ``hashlib.scrypt`` (RFC 7914, memory-hard)
with constant-time ``hmac.compare_digest``. Sessions are stored server-side in
SQLite WAL so logout revokes cookies immediately.

Academic simulation; not financial advice.
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import os
import secrets
from typing import Any

from fastapi import HTTPException, Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from paisa.control import (
    ADMIN_PASSWORD_HASH_ENV,
    ADMIN_USERNAME_ENV,
    AUTH_ENABLED_ENV,
    COOKIE_PATH_ENV,
    COOKIE_SECURE_ENV,
    CSRF_HEADER_NAME,
    SESSION_COOKIE_NAME,
    SESSION_SECRET_ENV,
    TRUST_PROXY_ENV,
    get_control_db_path,
)
from paisa.control.store import ControlStore

SESSION_TTL_HOURS = 12
LOGIN_RATE_LIMIT_MAX = 5
LOGIN_RATE_LIMIT_WINDOW_SECONDS = 900  # 15 minutes

_PUBLIC_EXACT_PATHS = frozenset(
    {
        "/health",
        "/api/v1/auth/login",
        "/api/v1/auth/logout",
        "/api/v1/auth/session",
    }
)
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def hash_password(password: str) -> str:
    """Create a portable ``scrypt$n$r$p$<salt_b64>$<dk_b64>`` hash."""
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    n, r, p = 2**14, 8, 1
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)
    return (
        f"scrypt${n}${r}${p}$"
        f"{base64.urlsafe_b64encode(salt).decode('ascii')}$"
        f"{base64.urlsafe_b64encode(dk).decode('ascii')}"
    )


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a ``scrypt$...`` or ``pbkdf2_sha256$...`` hash."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.strip().split("$")
    try:
        if len(parts) == 6 and parts[0] == "scrypt":
            n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
            salt = base64.urlsafe_b64decode(parts[4].encode("ascii"))
            expected = base64.urlsafe_b64decode(parts[5].encode("ascii"))
            actual = hashlib.scrypt(
                password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=len(expected)
            )
            return hmac.compare_digest(actual, expected)
        if len(parts) == 4 and parts[0] == "pbkdf2_sha256":
            iterations = int(parts[1])
            salt = base64.urlsafe_b64decode(parts[2].encode("ascii"))
            expected = base64.urlsafe_b64decode(parts[3].encode("ascii"))
            actual = hashlib.pbkdf2_hmac(
                "sha256", password.encode("utf-8"), salt, iterations, dklen=len(expected)
            )
            return hmac.compare_digest(actual, expected)
    except Exception:
        return False
    return False


def is_auth_configured() -> bool:
    return bool(os.getenv(ADMIN_PASSWORD_HASH_ENV, "").strip())


def is_whole_dashboard_auth_enabled() -> bool:
    """True when ``PAISA_AUTH_ENABLED=true`` or when a password hash is configured."""
    flag = os.getenv(AUTH_ENABLED_ENV, "").strip().lower()
    if flag in {"1", "true", "yes", "on"}:
        return True
    if flag in {"0", "false", "no", "off"}:
        return False
    return is_auth_configured()


def get_admin_username() -> str:
    return os.getenv(ADMIN_USERNAME_ENV, "admin").strip() or "admin"


def _get_signing_key() -> bytes:
    configured = os.getenv(SESSION_SECRET_ENV, "").strip()
    if configured:
        return configured.encode("utf-8")
    # Deterministic fallback derived from the password hash so restarts don't fail
    # if PAISA_SESSION_SECRET wasn't set separately (still never exposed).
    pw_hash = os.getenv(ADMIN_PASSWORD_HASH_ENV, "").strip()
    if not pw_hash:
        raise RuntimeError("Auth signing secret is not configured.")
    return hashlib.sha256(f"paisa-session-key:{pw_hash}".encode("utf-8")).digest()


def sign_session_cookie(session_id: str) -> str:
    sig = hmac.new(_get_signing_key(), session_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{session_id}.{sig}"


def verify_session_cookie(cookie_value: str | None) -> str | None:
    if not cookie_value or "." not in cookie_value:
        return None
    session_id, provided_sig = cookie_value.rsplit(".", 1)
    if not session_id or len(provided_sig) != 64:
        return None
    try:
        expected_sig = hmac.new(
            _get_signing_key(), session_id.encode("utf-8"), hashlib.sha256
        ).hexdigest()
    except RuntimeError:
        return None
    if not hmac.compare_digest(provided_sig, expected_sig):
        return None
    return session_id


def get_client_ip(request: Request) -> str:
    trust_proxy = os.getenv(TRUST_PROXY_ENV, "").strip().lower() in {"1", "true", "yes", "on"}
    if trust_proxy:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            hops = [part.strip() for part in forwarded.split(",") if part.strip()]
            if hops:
                return hops[-1]
    return request.client.host if request.client else "unknown"


def _cookie_secure() -> bool:
    """Fail-closed Secure cookie flag: True by default unless explicitly opted out."""
    flag = os.getenv(COOKIE_SECURE_ENV, "").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    return True


def get_cookie_path() -> str:
    raw = os.getenv(COOKIE_PATH_ENV, "/").strip()
    if not raw or not raw.startswith("/"):
        return "/"
    return raw


def create_login_session(
    *,
    store: ControlStore,
    username: str,
    response: Response,
) -> dict[str, Any]:
    session_id = secrets.token_urlsafe(32)
    csrf_token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(hours=SESSION_TTL_HOURS)
    store.create_session(
        session_id=session_id,
        username=username,
        csrf_token=csrf_token,
        expires_at_utc=expires.isoformat(),
    )
    signed = sign_session_cookie(session_id)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=signed,
        httponly=True,
        secure=_cookie_secure(),
        samesite="lax",
        max_age=SESSION_TTL_HOURS * 3600,
        path=get_cookie_path(),
    )
    return {
        "authenticated": True,
        "username": username,
        "csrf_token": csrf_token,
        "expires_at_utc": expires.isoformat(),
    }


def resolve_session_from_request(request: Request, store: ControlStore) -> dict[str, Any] | None:
    cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
    session_id = verify_session_cookie(cookie_val)
    if session_id is None:
        return None
    return store.get_active_session(session_id)


def require_admin_session(request: Request) -> dict[str, Any]:
    """Dependency for ``/api/v1/admin/*`` routes — ALWAYS fails closed."""
    if not is_auth_configured():
        raise HTTPException(
            status_code=503,
            detail="Admin authentication is not configured on this server.",
        )
    store = ControlStore(get_control_db_path())
    session = resolve_session_from_request(request, store)
    if session is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    if request.method in _MUTATING_METHODS:
        csrf_header = request.headers.get(CSRF_HEADER_NAME, "")
        if not csrf_header or not hmac.compare_digest(csrf_header, session["csrf_token"]):
            raise HTTPException(status_code=403, detail="Invalid or missing CSRF token.")
    return session


class WholeDashboardAuthMiddleware(BaseHTTPMiddleware):
    """Protects the entire PAISA API behind the dashboard password when enabled."""

    async def dispatch(self, request: Request, call_next: Any) -> Any:
        if request.method == "OPTIONS":
            return await call_next(request)

        path = request.url.path
        if path in _PUBLIC_EXACT_PATHS:
            return await call_next(request)

        # Admin routes always fail closed via dependency (even when whole-dashboard gate is off).
        if not is_whole_dashboard_auth_enabled():
            return await call_next(request)

        if not is_auth_configured():
            return JSONResponse(
                status_code=503,
                content={"detail": "Dashboard authentication is enabled but not configured."},
            )

        store = ControlStore(get_control_db_path())
        session = resolve_session_from_request(request, store)
        if session is None:
            return JSONResponse(
                status_code=401,
                content={"detail": "Dashboard sign-in required."},
            )
        if request.method in _MUTATING_METHODS:
            csrf_header = request.headers.get(CSRF_HEADER_NAME, "")
            if not csrf_header or not hmac.compare_digest(csrf_header, session["csrf_token"]):
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Invalid or missing CSRF token."},
                )
        request.state.paisa_session = session
        return await call_next(request)
