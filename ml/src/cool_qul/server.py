"""Python side of the recording flow: spectrogram and database.

    uvicorn cool_qul.server:app --reload --port 8000

The Next.js app owns the files: it writes each .wav, then calls POST /api/recordings.
This server trims the .wav in place, writes the .npy next to it and stores the row.
Only this server talks to the database.

Settings come from the repo-root .env (see .env.example):
    RECORDS_DIR    shared with Next.js; relative paths are relative to the repo root
    PROMPTS_FILE   Buckwalter prompts, one per line       default: ml/prompts/iqro.txt
    MYSQL_*        set MYSQL_HOST to use MySQL instead of RECORDS_DIR/metadata.jsonl

Endpoints:
    GET    /api/health              backend and records folder in use
    GET    /api/prompts/next        next prompt, with the speed to ask for
    POST   /api/recordings          {record_id, path_to_wav, label, speed}: trim, .npy, row
    GET    /api/recordings?limit=20 latest rows
    DELETE /api/recordings/{id}     remove the row; returns it so the caller can delete files
"""

import os
import random
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .buckwalter import from_buckwalter, is_buckwalter
from .config import REPO_ROOT, load_env, records_dir
from .labels import VOWEL_SOUNDS, text_to_sounds
from .storage import RecordingRejected, RecordStore

load_env()
PROMPTS_FILE = Path(os.environ.get("PROMPTS_FILE", "ml/prompts/iqro.txt"))
if not PROMPTS_FILE.is_absolute():
    PROMPTS_FILE = REPO_ROOT / PROMPTS_FILE
SPEED_SHARE = {"slow": 0.25, "normal": 0.5, "fast": 0.25}

store = RecordStore(records_dir())
app = FastAPI(title="cool-qul recording server")


def load_prompts() -> list[str]:
    lines = PROMPTS_FILE.read_text(encoding="utf-8").splitlines()
    prompts = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    bad = [p for p in prompts if not is_buckwalter(p)]
    if bad:
        raise HTTPException(500, f"not Buckwalter in {PROMPTS_FILE}: {bad}")
    return prompts


def syllable_count(bw: str) -> int:
    return sum(1 for s in text_to_sounds(from_buckwalter(bw)) if s in VOWEL_SOUNDS)


def with_arabic(row: dict) -> dict:
    return dict(row, label_ar=from_buckwalter(row["label"]))


@app.get("/api/health")
def health():
    return {"ok": True, "backend": store.backend.name, "records_dir": str(store.dir.resolve())}


@app.get("/api/prompts/next")
def next_prompt():
    """The prompt with the fewest takes; for 2+ syllables, the speed most under its share."""
    prompts = load_prompts()
    rows = store.rows()
    per_label = Counter(r["label"] for r in rows)
    fewest = min(per_label.get(p, 0) for p in prompts)
    prompt = random.choice([p for p in prompts if per_label.get(p, 0) == fewest])

    speed = None
    if syllable_count(prompt) >= 2:
        speeds = Counter(r["speed"] for r in rows if r.get("speed"))
        total = sum(speeds.values()) or 1
        speed = min(SPEED_SHARE, key=lambda s: speeds.get(s, 0) / total - SPEED_SHARE[s])

    ar = from_buckwalter(prompt)
    return {"prompt_bw": prompt, "prompt_ar": ar, "sounds": text_to_sounds(ar),
            "syllables": syllable_count(prompt), "speed_asked": speed,
            "recorded": per_label.get(prompt, 0), "total_recorded": len(rows)}


class NewRecording(BaseModel):
    record_id: str
    path_to_wav: str
    label: str
    speed: str | None = None


@app.post("/api/recordings")
def register(body: NewRecording):
    try:
        row = store.register(body.record_id, body.path_to_wav, body.label, body.speed)
    except RecordingRejected as e:
        raise HTTPException(422, str(e))
    return with_arabic(row)


@app.get("/api/recordings")
def list_recordings(limit: int = 20):
    rows = sorted(store.rows(), key=lambda r: r["created_at"], reverse=True)[:limit]
    return [with_arabic(r) for r in rows]


@app.delete("/api/recordings/{record_id}")
def delete_recording(record_id: str):
    row = store.delete(record_id)
    if not row:
        raise HTTPException(404, "no such recording")
    return row
