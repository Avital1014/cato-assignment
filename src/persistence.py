"""Persist and load run state as JSON."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

TRACES_DIR = Path("traces")


def save_run(opportunity_id: str, user_id: str, state: dict) -> Path:
    TRACES_DIR.mkdir(exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    path = TRACES_DIR / f"{opportunity_id}_{user_id}_{ts}.json"
    path.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    return path


def list_runs() -> list[Path]:
    if not TRACES_DIR.exists():
        return []
    return sorted(TRACES_DIR.glob("*.json"), reverse=True)


def load_run(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
