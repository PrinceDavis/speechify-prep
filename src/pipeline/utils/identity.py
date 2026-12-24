"""Deterministic identifiers for clip sources and dataset group ordering."""

import hashlib
import json


def stable_id(*parts: object) -> str:
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()
