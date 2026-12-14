"""Write-only encrypted server-side secret store for PAISA API keys.

Secrets are encrypted at rest with ``PAISA_SECRETS_MASTER_KEY`` using
``cryptography.fernet.Fernet`` when installed, or OpenSSL AES-256-CBC
(PBKDF2-HMAC-SHA256) wrapped in an outer HMAC-SHA256 tag (Encrypt-then-MAC).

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
import subprocess
import tempfile
from typing import Any

from paisa.control import SECRETS_KEY_ENV
from paisa.control.store import utc_now_iso

ALLOWED_SECRET_KEYS: tuple[str, ...] = (
    "pypsx_api_key",
    "currencyfreaks_api_key",
)
ALLOWED_SECRET_KEY_SET: frozenset[str] = frozenset(ALLOWED_SECRET_KEYS)

_ENVELOPE_VERSION = 1


class SecretsStoreError(RuntimeError):
    """Raised when the encrypted secret store cannot be read or written."""


class SecretsNotConfiguredError(SecretsStoreError):
    """Raised when ``PAISA_SECRETS_MASTER_KEY`` is missing or too short."""


def _require_master_key(master_key: str | None = None) -> bytes:
    raw = master_key if master_key is not None else os.getenv(SECRETS_KEY_ENV, "")
    raw = raw.strip()
    if len(raw) < 16:
        raise SecretsNotConfiguredError(
            f"{SECRETS_KEY_ENV} must be configured with at least 16 characters to store secrets."
        )
    return raw.encode("utf-8")


def _derive_subkeys(master_key: bytes) -> tuple[bytes, bytes]:
    enc_key = hmac.new(master_key, b"paisa-secrets-enc-v1", hashlib.sha256).digest()
    mac_key = hmac.new(master_key, b"paisa-secrets-mac-v1", hashlib.sha256).digest()
    return enc_key, mac_key


def _try_fernet(enc_key: bytes) -> Any | None:
    try:
        from cryptography.fernet import Fernet  # type: ignore[import-not-found]
    except ImportError:
        return None
    return Fernet(base64.urlsafe_b64encode(enc_key))


def _encrypt_bytes(plaintext: bytes, master_key: bytes) -> bytes:
    enc_key, mac_key = _derive_subkeys(master_key)
    fernet = _try_fernet(enc_key)
    if fernet is not None:
        token = fernet.encrypt(plaintext)
        envelope = {
            "v": _ENVELOPE_VERSION,
            "alg": "fernet",
            "ct": base64.b64encode(token).decode("ascii"),
        }
        return json.dumps(envelope, separators=(",", ":")).encode("utf-8")

    # Fallback: OpenSSL AES-256-CBC + PBKDF2-SHA256 + outer HMAC-SHA256 (Encrypt-then-MAC)
    passphrase = base64.urlsafe_b64encode(enc_key).decode("ascii")
    env = dict(os.environ)
    env["PAISA_OPENSSL_PASS"] = passphrase
    proc = subprocess.run(
        [
            "openssl",
            "enc",
            "-aes-256-cbc",
            "-pbkdf2",
            "-iter",
            "200000",
            "-salt",
            "-pass",
            "env:PAISA_OPENSSL_PASS",
        ],
        input=plaintext,
        capture_output=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise SecretsStoreError("Failed to encrypt secrets store with OpenSSL.")
    ct = proc.stdout
    mac = hmac.new(mac_key, b"openssl-aes256cbc-v1:" + ct, hashlib.sha256).hexdigest()
    envelope = {
        "v": _ENVELOPE_VERSION,
        "alg": "openssl-aes256cbc-hmac",
        "ct": base64.b64encode(ct).decode("ascii"),
        "mac": mac,
    }
    return json.dumps(envelope, separators=(",", ":")).encode("utf-8")


def _decrypt_bytes(blob: bytes, master_key: bytes) -> bytes:
    enc_key, mac_key = _derive_subkeys(master_key)
    try:
        envelope = json.loads(blob.decode("utf-8"))
    except Exception as exc:
        raise SecretsStoreError("Corrupted secrets envelope.") from exc

    alg = envelope.get("alg")
    ct_b64 = envelope.get("ct")
    if not isinstance(ct_b64, str):
        raise SecretsStoreError("Invalid secrets envelope payload.")
    ct = base64.b64decode(ct_b64.encode("ascii"))

    if alg == "fernet":
        fernet = _try_fernet(enc_key)
        if fernet is None:
            raise SecretsStoreError("Secrets file requires cryptography.fernet to decrypt.")
        try:
            return bytes(fernet.decrypt(ct))
        except Exception as exc:
            raise SecretsStoreError("Secrets decryption failed (wrong key or tampered file).") from exc

    if alg == "openssl-aes256cbc-hmac":
        expected_mac = envelope.get("mac")
        if not isinstance(expected_mac, str):
            raise SecretsStoreError("Missing HMAC tag on secrets file.")
        actual_mac = hmac.new(mac_key, b"openssl-aes256cbc-v1:" + ct, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_mac, actual_mac):
            raise SecretsStoreError("Secrets file failed HMAC integrity check.")
        passphrase = base64.urlsafe_b64encode(enc_key).decode("ascii")
        env = dict(os.environ)
        env["PAISA_OPENSSL_PASS"] = passphrase
        proc = subprocess.run(
            [
                "openssl",
                "enc",
                "-d",
                "-aes-256-cbc",
                "-pbkdf2",
                "-iter",
                "200000",
                "-pass",
                "env:PAISA_OPENSSL_PASS",
            ],
            input=ct,
            capture_output=True,
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            raise SecretsStoreError("Secrets decryption failed.")
        return proc.stdout

    raise SecretsStoreError(f"Unsupported secrets encryption algorithm: {alg!r}")


class EncryptedSecretsStore:
    """Write-only encrypted key store backed by a single atomic file."""

    def __init__(self, file_path: Path, master_key: str | None = None) -> None:
        self.file_path = Path(file_path)
        self._explicit_master_key = master_key

    def _master_key(self) -> bytes:
        return _require_master_key(self._explicit_master_key)

    def _read_all(self) -> dict[str, dict[str, Any]]:
        if not self.file_path.exists():
            return {}
        key = self._master_key()
        plaintext = _decrypt_bytes(self.file_path.read_bytes(), key)
        data = json.loads(plaintext.decode("utf-8"))
        if not isinstance(data, dict):
            raise SecretsStoreError("Secrets payload must be a JSON object.")
        return data

    def _write_all(self, data: dict[str, dict[str, Any]]) -> None:
        key = self._master_key()
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        encrypted = _encrypt_bytes(json.dumps(data, sort_keys=True).encode("utf-8"), key)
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

    def delete_secret(self, key_name: str) -> list[dict[str, Any]]:
        if key_name not in ALLOWED_SECRET_KEY_SET:
            raise ValueError(f"Unsupported secret key: {key_name!r}")
        existing = self._read_all()
        if key_name in existing:
            del existing[key_name]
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
