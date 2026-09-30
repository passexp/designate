"""Process-independent hashing."""

from __future__ import annotations

import hashlib


def stable_id(value: str) -> int:
    """A process-independent 48-bit id for *value* (exact as a float)."""
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:6], "big")
