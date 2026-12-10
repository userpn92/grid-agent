"""Append-only run log: one JSON line per event, one file per run.

It records what was asked, which tools were called with which arguments, what the gate decided,
how long each step took and what it cost. It does not store tool results, only their size and a
short fingerprint, so a log can be kept and shared without price data."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path


class RunLog:
    def __init__(self, directory: Path | str | None):
        self._dir = Path(directory) if directory else None

    def event(self, run_id: str, kind: str, **fields) -> None:
        if self._dir is None:
            return
        self._dir.mkdir(parents=True, exist_ok=True)
        record = {"ts": round(time.time(), 3), "run": run_id, "event": kind, **fields}
        with (self._dir / f"{run_id}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def read(self, run_id: str) -> list[dict]:
        path = (self._dir or Path(".")) / f"{run_id}.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def fingerprint(text: str) -> dict:
    return {"chars": len(text), "sha256": hashlib.sha256(text.encode()).hexdigest()[:12]}
