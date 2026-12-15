"""PAISA dashboard control plane: auth, SQLite WAL state store, write-only secrets.

Academic simulation; not financial advice.
"""

from __future__ import annotations

import os
from pathlib import Path

CONTROL_DB_ENV = "PAISA_CONTROL_DB"
SECRETS_FILE_ENV = "PAISA_SECRETS_FILE"
SECRETS_KEY_ENV = "PAISA_SECRETS_MASTER_KEY"
AUTH_ENABLED_ENV = "PAISA_AUTH_ENABLED"
ADMIN_USERNAME_ENV = "PAISA_ADMIN_USERNAME"
ADMIN_PASSWORD_HASH_ENV = "PAISA_ADMIN_PASSWORD_HASH"
SESSION_SECRET_ENV = "PAISA_SESSION_SECRET"
COOKIE_SECURE_ENV = "PAISA_COOKIE_SECURE"
COOKIE_PATH_ENV = "PAISA_COOKIE_PATH"
TRUST_PROXY_ENV = "PAISA_TRUST_PROXY"

SESSION_COOKIE_NAME = "paisa_session"
CSRF_HEADER_NAME = "X-PAISA-CSRF-Token"

DEFAULT_CONTROL_STATE_DIR = Path(__file__).resolve().parents[3] / "artifacts" / "control_state"


def get_control_db_path() -> Path:
    configured = os.getenv(CONTROL_DB_ENV)
    if configured:
        return Path(configured)
    return DEFAULT_CONTROL_STATE_DIR / "control.sqlite3"


def get_secrets_file_path() -> Path:
    configured = os.getenv(SECRETS_FILE_ENV)
    if configured:
        return Path(configured)
    return DEFAULT_CONTROL_STATE_DIR / "secrets.enc"
