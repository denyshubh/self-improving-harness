"""Verifier service: a separate process that owns the labels (NFR-1).

Run as ``python -m recon_taskpack.verifier.service --data <db> --labels <db>``. It
speaks JSON lines on stdio and is the only process that ever opens the labels file.
It has no write path: both databases are opened read-only.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from recon_taskpack.store import ReadOnlyStore
from recon_taskpack.verifier.core import LabelStore, run_invariants, verify_case


def handle(store: ReadOnlyStore, labels: LabelStore, request: dict[str, Any]) -> dict[str, Any]:
    op = request.get("op")
    if op == "ping":
        return {"ok": True}
    if op == "verify":
        verdict = verify_case(store, labels, str(request["case_id"]), request.get("submission"), str(request.get("stop_reason", "")))
        return {"ok": True, "verdict": verdict.model_dump(mode="json")}
    if op == "run_invariants":
        return {"ok": True, "problems": run_invariants(request.get("submissions") or {})}
    return {"ok": False, "error": f"unknown op {op!r}"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic reconciliation verifier")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args(argv)
    store, labels = ReadOnlyStore(args.data), LabelStore(args.labels)
    for raw in sys.stdin:
        try:
            request = json.loads(raw)
            response = handle(store, labels, request)
        except Exception as exc:  # noqa: BLE001 - report every failure to the caller, keep serving
            response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(response, separators=(",", ":")) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
