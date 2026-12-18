"""Registering recordings: spectrogram and database row for a .wav the web app wrote.

The Next.js app writes RECORDS_DIR/2026-12/<record_id>.wav and calls register(). Then:

    the .wav is trimmed in place (120 ms of silence kept each side)
    2026-12/<record_id>.npy    spectrogram of the trimmed audio, float32 [frames x 40]
    one row:  record_id, label (Buckwalter), path_to_wav (relative), speed,
              recording_session, created_at

    MySQL   when MYSQL_HOST is set (see db/schema.sql)
    SQLite  when SQLITE_PATH is set (see db/schema.sqlite.sql)
    JSONL   otherwise: RECORDS_DIR/metadata.jsonl, which training reads directly

If the take is rejected, nothing is changed: the web app deletes its .wav.
The .npy path is always the .wav path with a different extension.
"""

import json
import re
import os
from datetime import datetime
from pathlib import Path

import numpy as np

from .audio import load_audio, measure_speed, save_audio, spectrogram, trim
from .buckwalter import from_buckwalter, is_buckwalter
from .labels import VOWEL_SOUNDS, syllabify, syllable_units, text_to_sounds

MAX_SECONDS = 4.25    # the page records at most 4 s; trimming adds at most 2 x 120 ms of padding
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
COLUMNS = ["record_id", "label", "path_to_wav", "speed", "recording_session", "created_at"]


class RecordingRejected(ValueError):
    """The take cannot be used (silent, too long, bad label). Nothing was saved."""


def npy_path(path_to_wav: str) -> str:
    return str(Path(path_to_wav).with_suffix(".npy")).replace("\\", "/")


# ---------------------------------------------------------------------------
# Backends: where the rows go
# ---------------------------------------------------------------------------

class JsonlBackend:
    """One JSON object per line in RECORDS_DIR/metadata.jsonl."""
    name = "jsonl"

    def __init__(self, records_dir: Path):
        self.path = records_dir / "metadata.jsonl"

    def insert(self, row: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({c: row.get(c) for c in COLUMNS}, ensure_ascii=False) + "\n")

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def get(self, record_id: str) -> dict | None:
        return next((r for r in self.rows() if r["record_id"] == record_id), None)

    def delete(self, record_id: str) -> bool:
        rows = self.rows()
        keep = [r for r in rows if r["record_id"] != record_id]
        if len(keep) == len(rows):
            return False
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(self.path)
        return True


def mysql_connect(database: bool = True):
    """A new connection using the MYSQL_* settings (rows come back as dicts)."""
    import pymysql
    return pymysql.connect(
        host=os.environ["MYSQL_HOST"], port=int(os.environ.get("MYSQL_PORT") or 3306),
        user=os.environ.get("MYSQL_USER") or "root", password=os.environ.get("MYSQL_PASSWORD", ""),
        database=os.environ.get("MYSQL_DATABASE") or "cool_qul" if database else None,
        charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor, autocommit=True)


def ensure_schema() -> None:
    """Create the database and tables from db/schema.sql if they do not exist yet."""
    schema = Path(__file__).resolve().parents[2] / "db" / "schema.sql"
    # drop comments first: they contain ";" that would split a statement
    sql = "\n".join(re.sub(r"(^|\s)--(\s.*)?$", "", ln) for ln in schema.read_text(encoding="utf-8").splitlines())
    name = os.environ.get("MYSQL_DATABASE") or "cool_qul"
    sql = sql.replace("cool_qul", name)
    with mysql_connect(database=False) as db, db.cursor() as cur:
        for statement in sql.split(";"):
            if statement.strip():
                cur.execute(statement)


class MySQLBackend:
    """The recordings table from db/schema.sql."""
    name = "mysql"

    def __init__(self):
        self.connect = mysql_connect

    def insert(self, row: dict) -> None:
        with self.connect() as db, db.cursor() as cur:
            cur.execute(f"INSERT INTO recordings ({', '.join(COLUMNS)}) "
                        f"VALUES ({', '.join(['%s'] * len(COLUMNS))})", [row.get(c) for c in COLUMNS])

    def rows(self) -> list[dict]:
        with self.connect() as db, db.cursor() as cur:
            cur.execute(f"SELECT {', '.join(COLUMNS)} "
                        "FROM recordings ORDER BY created_at")
            return [self._clean(r) for r in cur.fetchall()]

    def get(self, record_id: str) -> dict | None:
        with self.connect() as db, db.cursor() as cur:
            cur.execute(f"SELECT {', '.join(COLUMNS)} "
                        "FROM recordings WHERE record_id = %s", (record_id,))
            r = cur.fetchone()
        return self._clean(r) if r else None

    def delete(self, record_id: str) -> bool:
        with self.connect() as db, db.cursor() as cur:
            return cur.execute("DELETE FROM recordings WHERE record_id = %s", (record_id,)) > 0

    @staticmethod
    def _clean(r: dict) -> dict:
        if isinstance(r.get("created_at"), datetime):
            r["created_at"] = r["created_at"].isoformat(timespec="seconds")
        return r


def make_backend(records_dir: Path):
    if os.environ.get("MYSQL_HOST"):
        ensure_schema()
        return MySQLBackend()
    from .sqlite_db import SQLiteBackend, sqlite_path
    if sqlite_path():
        return SQLiteBackend(sqlite_path())
    return JsonlBackend(records_dir)


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------

class RecordStore:
    def __init__(self, records_dir: str | Path, backend=None):
        self.dir = Path(records_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.backend = backend or make_backend(self.dir)

    def resolve(self, path_to_wav: str) -> Path:
        """RECORDS_DIR / path_to_wav, refusing anything that would leave RECORDS_DIR."""
        if not path_to_wav.endswith(".wav") or "\\" in path_to_wav or Path(path_to_wav).is_absolute():
            raise RecordingRejected(f"bad path: {path_to_wav!r}")
        full = (self.dir / path_to_wav).resolve()
        if not full.is_relative_to(self.dir.resolve()):
            raise RecordingRejected(f"path is outside the records folder: {path_to_wav!r}")
        return full

    def register(self, record_id: str, path_to_wav: str, label: str, speed: str | None = None,
                 recording_session: str | None = None) -> dict:
        """The web app wrote path_to_wav (relative to RECORDS_DIR); label = what was said,
        in Buckwalter; speed = the speed asked for (stored as given); recording_session = the
        id shared by takes sliced from one continuous recording (None for a single take).

        Trims the .wav in place, writes the .npy next to it and inserts the row.
        Returns the row plus extra info for the page (sounds, frames, warnings).
        Raises RecordingRejected when the take cannot be used; then nothing has changed."""
        if not UUID.fullmatch(record_id or ""):
            raise RecordingRejected(f"record_id must be a UUID: {record_id!r}")
        if recording_session and not UUID.fullmatch(recording_session):
            raise RecordingRejected(f"recording_session must be a UUID: {recording_session!r}")
        if speed not in (None, "", "slow", "normal", "fast"):
            raise RecordingRejected(f"speed must be slow, normal or fast: {speed!r}")
        label = (label or "").strip()
        if not label or not is_buckwalter(label):
            raise RecordingRejected(f"label is not valid Buckwalter: {label!r}")
        sounds = text_to_sounds(from_buckwalter(label))
        if not sounds:
            raise RecordingRejected("the label has no sounds")
        wav = self.resolve(path_to_wav)
        if not wav.exists():
            raise RecordingRejected(f"no file at {path_to_wav}")
        if self.backend.get(record_id):
            raise RecordingRejected(f"record {record_id} already exists")

        try:
            raw = load_audio(wav)
        except Exception as e:                                   # not a readable 16-bit wav
            raise RecordingRejected(f"cannot read the .wav: {e}")
        audio, info = trim(raw)
        if info["speech_ms"] == 0:
            raise RecordingRejected("; ".join(info["problems"]) or "no sound found")
        if len(audio) > MAX_SECONDS * 16_000:
            raise RecordingRejected(f"longer than {MAX_SECONDS:.0f} s after trimming")

        spec = spectrogram(audio)
        save_audio(wav, audio)                                   # trimmed, in place
        np.save(wav.with_suffix(".npy"), spec.numpy().astype(np.float32))

        row = {"record_id": record_id, "label": label, "path_to_wav": path_to_wav,
               "speed": speed or None, "recording_session": recording_session or None,
               "created_at": datetime.now().isoformat(timespec="seconds")}
        self.backend.insert(row)

        warnings = list(info["problems"])
        syllables = sum(1 for s in sounds if s in VOWEL_SOUNDS)
        measured = measure_speed(syllables, info["speech_ms"], syllable_units(syllabify(sounds)))
        if speed and measured and measured != speed:
            warnings.append(f"asked {speed}, sounded {measured}")
        return dict(row, sounds=sounds, frames=int(spec.shape[0]),
                    duration_ms=round(len(audio) * 1000 / 16_000), warnings=warnings)

    def rows(self) -> list[dict]:
        return self.backend.rows()

    def get(self, record_id: str) -> dict | None:
        return self.backend.get(record_id)

    def spectrogram_of(self, row: dict) -> np.ndarray:
        return np.load(self.dir / npy_path(row["path_to_wav"]))

    def delete(self, record_id: str) -> dict | None:
        """Remove the row only and return it; the web app deletes the files."""
        row = self.backend.get(record_id)
        if not row or not self.backend.delete(record_id):
            return None
        return row
