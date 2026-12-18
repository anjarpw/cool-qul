"""Copy the word list, the takes and the training runs into the SQLite file.

    python -m cool_qul.import_sqlite            # shows what it would do
    python -m cool_qul.import_sqlite --apply    # does it

The file is SQLITE_PATH from the repo-root .env (or --db). Creates it and its tables
(db/schema.sqlite.sql) if needed. Reads, and never changes:
    PROMPTS_FILE                  the word list, with preset/added and on/off ("!")
    RECORDS_DIR/metadata.jsonl    the takes
    RUNS_DIR/*/run.json           training runs made before SQLite (weights stay in model.pt)
Anything already in the database (same word, record_id or run_id) is skipped, so it is safe to
run twice. Only the standard library is needed.
"""

import argparse
import json
import os
from contextlib import closing
from pathlib import Path

from .config import REPO_ROOT, load_env, records_dir
from .prompts import read_file
from .sqlite_db import (RECORDING_COLUMNS, SQLitePrompts, SQLiteRuns, connect, ensure_schema,
                        sqlite_path)


def runs_dir() -> Path:
    p = Path(os.environ.get("RUNS_DIR", "ml/outputs/runs"))
    return p if p.is_absolute() else REPO_ROOT / p


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--apply", action="store_true", help="write to the database (default: only report)")
    p.add_argument("--db", help="the SQLite file (default: SQLITE_PATH from .env)")
    a = p.parse_args()

    load_env()
    db_path = Path(a.db) if a.db else sqlite_path()
    if db_path is None:
        raise SystemExit("SQLITE_PATH is empty: add SQLITE_PATH=ml/data/cool_qul.db to the repo-root .env, "
                         "or pass --db")
    prompts_file = Path(os.environ.get("PROMPTS_FILE", "ml/prompts/iqro.txt"))
    prompts_file = prompts_file if prompts_file.is_absolute() else REPO_ROOT / prompts_file
    jsonl = records_dir() / "metadata.jsonl"

    words = read_file(prompts_file) if prompts_file.exists() else []
    takes = ([json.loads(ln) for ln in jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
             if jsonl.exists() else [])
    runs = []
    if runs_dir().exists():
        for f in sorted(runs_dir().glob("*/run.json")):
            try:
                runs.append((json.loads(f.read_text(encoding="utf-8")), f.parent / "model.pt"))
            except ValueError:
                print(f"  skipped {f}: not readable")

    exists = db_path.exists()
    have_words, have_takes, have_runs = set(), set(), set()
    if exists:
        ensure_schema(db_path)
        with closing(connect(db_path)) as db:
            have_words = {r["prompt_bw"] for r in db.execute("SELECT prompt_bw FROM prompts")}
            have_takes = {r["record_id"] for r in db.execute("SELECT record_id FROM recordings")}
            have_runs = {r["run_id"] for r in db.execute("SELECT run_id FROM training_runs")}

    new_words = [w for w in words if w["prompt_bw"] not in have_words]
    seen, new_takes, dupes = set(have_takes), [], 0
    for t in takes:
        if t["record_id"] in seen:
            dupes += 1
            continue
        seen.add(t["record_id"])
        new_takes.append(t)
    new_runs = [(r, m) for r, m in runs if r["run_id"] not in have_runs]
    missing_wav = [t for t in new_takes if not (records_dir() / t["path_to_wav"]).exists()]

    print(f"database      {db_path}{'' if exists else '  (new)'}")
    print(f"word list     {prompts_file}: {len(words)} words "
          f"({sum(w['source'] == 'preset' for w in words)} preset, {sum(w['source'] == 'added' for w in words)} added, "
          f"{sum(not w['active'] for w in words)} off); {len(new_words)} to copy")
    print(f"takes         {jsonl}: {len(takes)} rows; {len(new_takes)} to copy"
          + (f", {dupes} already there" if dupes else ""))
    if missing_wav:
        print(f"              note: {len(missing_wav)} of them have no .wav file; copied anyway")
    print(f"runs          {runs_dir()}: {len(runs)} run.json; {len(new_runs)} to copy")

    if not a.apply:
        print("\nnothing written: run again with --apply")
        return

    ensure_schema(db_path)
    added_words = SQLitePrompts(db_path).insert_rows(new_words)
    with closing(connect(db_path)) as db:
        db.execute("BEGIN")
        db.executemany(f"INSERT OR IGNORE INTO recordings ({', '.join(RECORDING_COLUMNS)}) VALUES "
                       f"({', '.join('?' * len(RECORDING_COLUMNS))})",
                       [[t.get(c) or None for c in RECORDING_COLUMNS] for t in new_takes])
        db.execute("COMMIT")
    run_store = SQLiteRuns(db_path)
    added_runs = sum(run_store.import_run(r, m) for r, m in new_runs)

    with closing(connect(db_path)) as db:
        n = {t: db.execute(f"SELECT COUNT(*) AS n FROM {t}").fetchone()["n"]
             for t in ("prompts", "recordings", "training_runs", "training_epochs")}
    print(f"\ncopied {added_words} words, {len(new_takes)} takes, {added_runs} runs")
    print("now in the database: " + ", ".join(f"{v} {k}" for k, v in n.items()))


if __name__ == "__main__":
    main()
