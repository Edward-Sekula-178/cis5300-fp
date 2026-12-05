"""Deterministic SHA-256 hashing and frozen artifact manifest helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize any JSON-compatible object deterministically."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_object(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_frozen_json(path: str | Path, payload: Any) -> str:
    """Write JSON deterministically and return its SHA-256 content hash."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    out_path.write_text(raw, encoding="utf-8")
    return sha256_object(payload)


def verify_manifest(manifest_path: str | Path) -> dict[str, bool]:
    """Verify every file hash listed in a frozen manifest JSON."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    results: dict[str, bool] = {}
    for name, entry in manifest.get("artifacts", {}).items():
        p = Path(entry["path"])
        if not p.exists():
            results[name] = False
        else:
            results[name] = sha256_file(p) == entry["file_sha256"]
    return results
