"""SQLite storage: one file holding the word list, the takes and the training runs.

Used when SQLITE_PATH is set in .env (and MYSQL_HOST is not). Tables: db/schema.sqlite.sql.
Only the standard library is needed.
"""

import os
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

from .config import REPO_ROOT

SCHEMA = Path(__file__).resolve().parents[2] / "db" / "schema.sqlite.sql"
RECORDING_COLUMNS = ["record_id", "label", "path_to_wav", "speed", "recording_session", "created_at"]
RUN_COLUMNS = ["run_id", "created_at", "finished_at", "status", "message", "epochs", "epochs_done", "lr",
               "batch_size", "val_percent", "takes", "train_takes", "val_takes", "words",
               "best_val_error", "best_epoch", "model_path"]


def sqlite_path() -> Path | None:
    p = os.environ.get("SQLITE_PATH", "").strip()
    if not p:
        return None
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path, timeout=10, isolation_level=None)      # autocommit; BEGIN where needed
    db.row_factory = lambda cur, row: {d[0]: v for d, v in zip(cur.description, row)}
    db.execute("PRAGMA foreign_keys = ON")
    return db


def ensure_schema(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(path)) as db:
        db.executescript(SCHEMA.read_text(encoding="utf-8"))


class _Db:
    def __init__(self, path: Path):
        self.path = Path(path)
        ensure_schema(self.path)

    @contextmanager
    def db(self):
        """A connection, closed afterwards. Closing in the middle of BEGIN ... COMMIT rolls back."""
        conn = connect(self.path)
        try:
            yield conn
        finally:
            conn.close()


# ---- 2. recordings: same methods as storage.JsonlBackend / MySQLBackend ----

class SQLiteBackend(_Db):
    name = "sqlite"

    def insert(self, row: dict) -> None:
        with self.db() as db:
            db.execute(f"INSERT INTO recordings ({', '.join(RECORDING_COLUMNS)}) VALUES "
                       f"({', '.join('?' * len(RECORDING_COLUMNS))})", [row.get(c) for c in RECORDING_COLUMNS])

    def rows(self) -> list[dict]:
        with self.db() as db:
            return db.execute(f"SELECT {', '.join(RECORDING_COLUMNS)} FROM recordings "
                              "ORDER BY created_at, rowid").fetchall()

    def get(self, record_id: str) -> dict | None:
        with self.db() as db:
            return db.execute(f"SELECT {', '.join(RECORDING_COLUMNS)} FROM recordings WHERE record_id = ?",
                              (record_id,)).fetchone()

    def delete(self, record_id: str) -> bool:
        with self.db() as db:
            return db.execute("DELETE FROM recordings WHERE record_id = ?", (record_id,)).rowcount > 0


# ---- 1. prompts: same methods as prompts.FilePrompts / MySQLPrompts -------

class SQLitePrompts(_Db):
    name = "sqlite"

    def __init__(self, path: Path, seed_file: Path | None = None):
        super().__init__(path)
        with self.db() as db:
            empty = db.execute("SELECT COUNT(*) AS n FROM prompts").fetchone()["n"] == 0
        if empty and seed_file and seed_file.exists():
            from .prompts import read_file
            self.insert_rows(read_file(seed_file))

    def load(self) -> list[dict]:
        with self.db() as db:
            rows = db.execute("SELECT prompt_bw, section, source, active FROM prompts ORDER BY id").fetchall()
        return [dict(r, active=bool(r["active"])) for r in rows]

    def insert(self, words: list[str]) -> None:
        from .prompts import ADDED_SECTION
        self.insert_rows([{"prompt_bw": w, "section": ADDED_SECTION, "source": "added", "active": True}
                          for w in words])

    def insert_rows(self, rows: list[dict]) -> int:
        """Rows already in the table (same prompt_bw) are left as they are. Returns how many were new."""
        with self.db() as db:
            before = db.total_changes
            db.executemany("INSERT OR IGNORE INTO prompts (prompt_bw, section, source, active) VALUES (?, ?, ?, ?)",
                           [(r["prompt_bw"], r["section"], r["source"], int(r["active"])) for r in rows])
            return db.total_changes - before

    def set_active(self, prompt_bw: str, active: bool) -> bool:
        with self.db() as db:
            return db.execute("UPDATE prompts SET active = ? WHERE prompt_bw = ?",
                              (int(active), prompt_bw)).rowcount > 0

    def delete(self, prompt_bw: str) -> bool:
        with self.db() as db:
            return db.execute("DELETE FROM prompts WHERE prompt_bw = ?", (prompt_bw,)).rowcount > 0


# ---- 3. training runs -------------------------------------------------------

def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def model_path_text(path: Path) -> str:
    """Relative to the repo root when inside it, so the database moves with the folder."""
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


class SQLiteRuns(_Db):
    """One row per run in training_runs, one per epoch in training_epochs, the takes used in
    training_run_takes. The weights stay in RUNS_DIR/<run_id>/model.pt."""
    name = "sqlite"

    def create(self, run: dict, takes: list[tuple[str, str]], model_path: Path) -> None:
        row = {c: run.get(c) for c in RUN_COLUMNS}
        row.update(epochs_done=run.get("epoch", 0), model_path=model_path_text(model_path))
        with self.db() as db:
            db.execute("BEGIN")
            db.execute(f"INSERT INTO training_runs ({', '.join(RUN_COLUMNS)}) VALUES "
                       f"({', '.join('?' * len(RUN_COLUMNS))})", [row[c] for c in RUN_COLUMNS])
            db.executemany("INSERT INTO training_run_takes (run_id, record_id, split) VALUES (?, ?, ?)",
                           [(run["run_id"], rid, split) for rid, split in takes])
            db.execute("COMMIT")

    def save(self, run: dict) -> None:
        """After an epoch and at the end: the run's numbers and any new epochs."""
        finished = None if run["status"] in ("running", "stopping") else _now()
        with self.db() as db:
            db.execute("BEGIN")
            db.execute("UPDATE training_runs SET status = ?, message = ?, epochs_done = ?, best_val_error = ?, "
                       "best_epoch = ?, finished_at = COALESCE(finished_at, ?) WHERE run_id = ?",
                       (run["status"], run.get("message", ""), run.get("epoch", 0), run.get("best_val_error"),
                        run.get("best_epoch"), finished, run["run_id"]))
            db.executemany("INSERT OR IGNORE INTO training_epochs (run_id, epoch, loss, val_error) VALUES (?, ?, ?, ?)",
                           [(run["run_id"], h["epoch"], h["loss"], h["val_error"]) for h in run.get("history", [])])
            db.execute("COMMIT")

    def _row_to_run(self, r: dict) -> dict:
        run = dict(r, epoch=r["epochs_done"])
        run["has_model"] = bool(r["model_path"]) and self._model_file(r["model_path"]).exists()
        return run

    @staticmethod
    def _model_file(text: str) -> Path:
        p = Path(text)
        return p if p.is_absolute() else REPO_ROOT / p

    def list(self) -> list[dict]:
        with self.db() as db:
            rows = db.execute("SELECT * FROM training_runs ORDER BY created_at DESC, run_id DESC").fetchall()
        return [self._row_to_run(r) for r in rows]

    def get(self, run_id: str) -> dict | None:
        with self.db() as db:
            r = db.execute("SELECT * FROM training_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not r:
                return None
            history = db.execute("SELECT epoch, loss, val_error FROM training_epochs WHERE run_id = ? "
                                 "ORDER BY epoch", (run_id,)).fetchall()
            words = db.execute("SELECT DISTINCT r.label FROM training_run_takes t JOIN recordings r "
                               "USING (record_id) WHERE t.run_id = ? ORDER BY r.label", (run_id,)).fetchall()
        return dict(self._row_to_run(r), history=history, word_list=[w["label"] for w in words])

    def import_run(self, run: dict, model_path: Path) -> bool:
        """A run.json from before SQLite. False if the run is already in the table."""
        with self.db() as db:
            if db.execute("SELECT 1 FROM training_runs WHERE run_id = ?", (run["run_id"],)).fetchone():
                return False
        status = run["status"] if run["status"] in ("done", "stopped", "failed") else "stopped"
        self.create(dict(run, status=status, val_percent=run.get("val_percent", 15)), [], model_path)
        self.save(dict(run, status=status))
        return True
