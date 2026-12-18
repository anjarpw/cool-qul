"""Python side of the recording flow: spectrogram and database.

    uvicorn cool_qul.server:app --reload --port 8000

The Next.js app owns the files: it writes each .wav, then calls POST /api/recordings.
This server trims the .wav in place, writes the .npy next to it and stores the row.
Only this server talks to the database.

Settings come from the repo-root .env (see .env.example):
    RECORDS_DIR    shared with Next.js; relative paths are relative to the repo root
    PROMPTS_FILE   Buckwalter prompts, one per line       default: ml/prompts/iqro.txt
    MYSQL_*        set MYSQL_HOST to use MySQL: tables recordings and prompts (created on
                   start; prompts filled from PROMPTS_FILE).
    SQLITE_PATH    otherwise, a SQLite file (e.g. ml/data/cool_qul.db): prompts, recordings and
                   training runs (db/schema.sqlite.sql). Fill it with python -m cool_qul.import_sqlite.
                   With neither: metadata.jsonl, PROMPTS_FILE and RUNS_DIR/<run>/run.json.

Endpoints:
    GET    /api/health              backend and records folder in use
    GET    /api/prompts/next        next prompt, with the speed to ask for
    GET    /api/prompts             the word list, with sections and take counts
    GET    /api/prompts/check?text= would this word be accepted (Buckwalter or Arabic)
    POST   /api/prompts             {words: [...]}: add; returns added and refused with reasons
    PATCH  /api/prompts             {prompt_bw, active}: turn a word on or off
    DELETE /api/prompts             {prompt_bw}: remove an added word (recordings stay); presets
                                    can only be turned off
    POST   /api/recordings          {record_id, path_to_wav, label, speed, recording_session}:
                                    trim, .npy, row
    GET    /api/recordings?limit=20 latest rows
    DELETE /api/recordings/{id}     remove the row; returns it so the caller can delete files

    GET    /api/training            the training now (or last), and what there is to train on
    POST   /api/training            {epochs, lr, batch_size}: start training in the background
    POST   /api/training/stop       stop after the current batch (the best model so far is kept)
    GET    /api/runs                every training run, newest first
    GET    /api/runs/{run_id}       one run, with its per-epoch history
    POST   /api/runs/{run_id}/hear  multipart: file (.wav), expected (Buckwalter, optional):
                                    what that run's model hears in the take
"""

import os
import random
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from . import prompts as prompt_list
from . import sqlite_db, training

from .buckwalter import from_buckwalter, is_buckwalter
from .config import REPO_ROOT, load_env, records_dir
from .labels import VOWEL_SOUNDS, syllable_parts, text_to_sounds
from .storage import RecordingRejected, RecordStore, mysql_connect

load_env()
PROMPTS_FILE = Path(os.environ.get("PROMPTS_FILE", "ml/prompts/iqro.txt"))
if not PROMPTS_FILE.is_absolute():
    PROMPTS_FILE = REPO_ROOT / PROMPTS_FILE
SPEED_SHARE = {"slow": 0.25, "normal": 0.5, "fast": 0.25}

store = RecordStore(records_dir())
if store.backend.name == "mysql":
    prompt_store = prompt_list.PromptList(prompt_list.MySQLPrompts(mysql_connect, seed_file=PROMPTS_FILE))
elif store.backend.name == "sqlite":
    prompt_store = prompt_list.PromptList(sqlite_db.SQLitePrompts(store.backend.path, seed_file=PROMPTS_FILE))
else:
    prompt_store = prompt_list.PromptList(prompt_list.FilePrompts(PROMPTS_FILE))
app = FastAPI(title="cool-qul recording server")


def load_prompts() -> list[str]:
    """The words turned on, for recording."""
    prompts = prompt_store.active()
    bad = [p for p in prompts if not is_buckwalter(p)]
    if bad:
        raise HTTPException(500, f"not Buckwalter in the word list: {bad}")
    if not prompts:
        raise HTTPException(409, "every word is turned off: turn some on in Settings")
    return prompts


def syllable_count(bw: str) -> int:
    return sum(1 for s in text_to_sounds(from_buckwalter(bw)) if s in VOWEL_SOUNDS)


def with_arabic(row: dict) -> dict:
    return dict(row, label_ar=from_buckwalter(row["label"]))


@app.get("/api/health")
def health():
    return {"ok": True, "backend": store.backend.name, "prompts": prompt_store.backend.name,
            "runs": trainer.runs.name,
            "records_dir": str(store.dir.resolve())}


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

    return dict(describe(prompt), speed_asked=speed,
                recorded=per_label.get(prompt, 0), total_recorded=len(rows))


def describe(prompt_bw: str) -> dict:
    """Arabic, sounds and syllables of one word."""
    ar = from_buckwalter(prompt_bw)
    parts = [{k: p[k] for k in ("text", "arabic", "shape", "weight")} for p in syllable_parts(ar)]
    return {"prompt_bw": prompt_bw, "prompt_ar": ar, "sounds": text_to_sounds(ar),
            "syllables": syllable_count(prompt_bw), "syllable_parts": parts,
            "units": round(sum(p["weight"] for p in parts), 2)}


# ---- the word list, for the settings page ---------------------------------

@app.get("/api/prompts")
def list_prompts():
    """Every word, in list order: section, preset or added, on or off, and how many takes it has."""
    per_label = Counter(r["label"] for r in store.rows())
    return [dict(describe(p["prompt_bw"]), section=p["section"], source=p["source"], active=p["active"],
                 recorded=per_label.get(p["prompt_bw"], 0))
            for p in prompt_store.load()]


@app.get("/api/prompts/check")
def check_prompt(text: str):
    """Would this word be accepted? Buckwalter or Arabic in."""
    try:
        bw = prompt_list.normalize(text)
    except prompt_list.BadPrompt as e:
        raise HTTPException(422, str(e))
    found = next((p for p in prompt_store.load() if p["prompt_bw"] == bw), None)
    return dict(describe(bw), exists=found is not None,
                exists_as=None if found is None else found["source"] + ("" if found["active"] else ", turned off"))


class NewPrompts(BaseModel):
    words: list[str]


@app.post("/api/prompts")
def add_prompts(body: NewPrompts):
    added, refused = prompt_store.add(body.words)
    return {"added": [describe(w) for w in added], "refused": refused}


class RemovePrompt(BaseModel):
    prompt_bw: str


class ActivePrompt(BaseModel):
    prompt_bw: str
    active: bool


@app.patch("/api/prompts")
def set_prompt_active(body: ActivePrompt):
    """Turns a word on or off. Turned-off words are not offered for recording."""
    if not prompt_store.set_active(body.prompt_bw, body.active):
        raise HTTPException(404, "not in the list")
    return {"prompt_bw": body.prompt_bw, "active": body.active}


@app.delete("/api/prompts")
def remove_prompt(body: RemovePrompt):
    """Removes an added word. Presets can only be turned off. Recordings are kept."""
    try:
        removed = prompt_store.remove(body.prompt_bw)
    except prompt_list.PresetWord as e:
        raise HTTPException(409, str(e))
    if not removed:
        raise HTTPException(404, "not in the list")
    return {"removed": body.prompt_bw}


class NewRecording(BaseModel):
    record_id: str
    path_to_wav: str
    label: str
    speed: str | None = None
    recording_session: str | None = None


@app.post("/api/recordings")
def register(body: NewRecording):
    try:
        row = store.register(body.record_id, body.path_to_wav, body.label, body.speed,
                             body.recording_session)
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


# ---- training and testing ---------------------------------------------------

trainer = training.Trainer(
    sqlite_db.SQLiteRuns(store.backend.path) if store.backend.name == "sqlite" else training.FileRuns())


@app.get("/api/training")
def training_status():
    rows = store.rows()
    val = sum(1 for r in rows if training.split_of(r["record_id"]) == "val")
    return {"current": trainer.status(),
            "data": {"takes": len(rows), "train_takes": len(rows) - val, "val_takes": val,
                     "words": len({r["label"] for r in rows})}}


class StartTraining(BaseModel):
    epochs: int = 150
    lr: float = 1e-3
    batch_size: int = 8


@app.post("/api/training")
def start_training(body: StartTraining):
    if not 1 <= body.epochs <= 1000:
        raise HTTPException(422, "epochs must be between 1 and 1000")
    if not 1e-5 <= body.lr <= 0.1:
        raise HTTPException(422, "learning rate must be between 0.00001 and 0.1")
    if not 1 <= body.batch_size <= 64:
        raise HTTPException(422, "batch size must be between 1 and 64")
    try:
        return trainer.start(store.rows(), store.dir, body.epochs, body.lr, body.batch_size)
    except training.Busy as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/api/training/stop")
def stop_training():
    return trainer.stop()


@app.get("/api/runs")
def list_runs():
    return trainer.list_runs()


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    run = trainer.get_run(run_id)
    if run is None:
        raise HTTPException(404, "no such run")
    return run


@app.post("/api/runs/{run_id}/hear")
def hear(run_id: str, file: UploadFile = File(...), expected: str = Form("")):
    try:
        return training.Predictor.hear(run_id, file.file, expected.strip() or None)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except (EOFError, ValueError) as e:
        raise HTTPException(422, f"cannot read the take: {e}")
