"""Generate a portable scrypt password hash for PAISA_ADMIN_PASSWORD_HASH.

Usage:
    python scripts/hash_admin_password.py

Reads the password interactively via getpass (never from CLI argv so it does
not appear in shell history or process listings).
"""

from __future__ import annotations

import getpass
import sys

from paisa.control.auth import hash_password


def main() -> None:
    pw1 = getpass.getpass("New PAISA admin password (min 8 chars): ")
    pw2 = getpass.getpass("Confirm password: ")
    if pw1 != pw2:
        print("Passwords do not match.", file=sys.stderr)
        sys.exit(1)
    try:
        hashed = hash_password(pw1)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
    print(f"PAISA_ADMIN_PASSWORD_HASH={hashed}")


if __name__ == "__main__":
    main()
