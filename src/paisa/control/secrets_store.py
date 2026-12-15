"""Write-only encrypted server-side secret store for PAISA API keys.

Secrets are encrypted at rest with ``PAISA_SECRETS_MASTER_KEY`` using
``cryptography.fernet.Fernet`` (AES-128-CBC + HMAC-SHA256 authenticated
encryption).

Public APIs only ever expose ``{key_name, configured, updated_at_utc}`` — secret
values are never returned over HTTP or written to logs.

Academic simulation; not financial advice.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from paisa.control import SECRETS_KEY_ENV
from paisa.control.store import utc_now_iso

ALLOWED_SECRET_KEYS: tuple[str, ...] = (
    "pypsx_api_key_id",
    "pypsx_api_secret_key",
    "pypsx_api_key",
    "currencyfreaks_api_key",
)
ALLOWED_SECRET_KEY_SET: frozenset[str] = frozenset(ALLOWED_SECRET_KEYS)


class SecretsStoreError(RuntimeError):
    """Raised when the encrypted secret store cannot be read or written."""


class SecretsNotConfiguredError(SecretsStoreError):
    """Raised when ``PAISA_SECRETS_MASTER_KEY`` is missing or too short."""


def _require_fernet(master_key: str | None = None) -> Fernet:
    raw = master_key if master_key is not None else os.getenv(SECRETS_KEY_ENV, "")
    raw = raw.strip()
    if len(raw) < 16:
        raise SecretsNotConfiguredError(
            f"{SECRETS_KEY_ENV} must be configured with at least 16 characters to store secrets."
        )
    derived = hmac.new(raw.encode("utf-8"), b"paisa-secrets-fernet-v1", hashlib.sha256).digest()
    return Fernet(base64.urlsafe_b64encode(derived))


class EncryptedSecretsStore:
    """Write-only encrypted key store backed by a single atomic Fernet file."""

    def __init__(self, file_path: Path, master_key: str | None = None) -> None:
        self.file_path = Path(file_path)
        self._explicit_master_key = master_key

    def _fernet(self) -> Fernet:
        return _require_fernet(self._explicit_master_key)

    def _read_all(self) -> dict[str, dict[str, Any]]:
        if not self.file_path.exists():
            return {}
        fernet = self._fernet()
        try:
            plaintext = fernet.decrypt(self.file_path.read_bytes())
            data = json.loads(plaintext.decode("utf-8"))
        except (InvalidToken, ValueError, UnicodeDecodeError) as exc:
            raise SecretsStoreError("Secrets file failed integrity check or decryption.") from exc
        if not isinstance(data, dict):
            raise SecretsStoreError("Secrets payload must be a JSON object.")
        return data

    def _write_all(self, data: dict[str, dict[str, Any]]) -> None:
        fernet = self._fernet()
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        encrypted = fernet.encrypt(json.dumps(data, sort_keys=True).encode("utf-8"))
        fd, tmp_name = tempfile.mkstemp(prefix=".secrets-", dir=str(self.file_path.parent))
        tmp_path = Path(tmp_name)
        try:
            try:
                os.fchmod(fd, 0o600)
            except (AttributeError, OSError):
                pass
            with os.fdopen(fd, "wb") as handle:
                handle.write(encrypted)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.file_path)
            try:
                os.chmod(self.file_path, 0o600)
            except OSError:
                pass
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def set_secrets(self, updates: dict[str, str], *, updated_by: str) -> list[dict[str, Any]]:
        """Validate and encrypt write-only secret updates; return metadata status only."""
        for key_name, value in updates.items():
            if key_name not in ALLOWED_SECRET_KEY_SET:
                raise ValueError(f"Unsupported secret key: {key_name!r}")
            cleaned = value.strip()
            if not cleaned or any(ord(ch) < 32 for ch in cleaned):
                raise ValueError(f"Secret {key_name!r} must be a non-empty printable string.")

        existing = self._read_all()
        now = utc_now_iso()
        for key_name, value in updates.items():
            existing[key_name] = {
                "value": value.strip(),
                "updated_at_utc": now,
                "updated_by": updated_by,
            }
        self._write_all(existing)
        return self.get_status()

    def get_status(self) -> list[dict[str, Any]]:
        """Return safe metadata only — NEVER returns any secret value or prefix."""
        try:
            existing = self._read_all()
        except SecretsNotConfiguredError:
            existing = {}
        return [
            {
                "key_name": key_name,
                "configured": key_name in existing and bool(existing[key_name].get("value")),
                "updated_at_utc": existing[key_name].get("updated_at_utc")
                if key_name in existing
                else None,
            }
            for key_name in ALLOWED_SECRET_KEYS
        ]

    def get_secret_for_worker(self, key_name: str) -> str | None:
        """Internal worker-only accessor; never expose to HTTP endpoints."""
        if key_name not in ALLOWED_SECRET_KEY_SET:
            return None
        existing = self._read_all()
        entry = existing.get(key_name)
        return str(entry["value"]) if entry and entry.get("value") else None

    def scrub_secrets(self, text: str) -> str:
        """Replace any stored secret values (len >= 6) in log text with ``[REDACTED]``."""
        if not text:
            return text
        try:
            existing = self._read_all()
        except SecretsStoreError:
            return text
        redacted = text
        for entry in existing.values():
            val = entry.get("value")
            if isinstance(val, str) and len(val) >= 6 and val in redacted:
                redacted = redacted.replace(val, "[REDACTED]")
        return redacted
