"""Training from the web app, and testing a trained model on a new take.

Training runs in a background thread of the API server, one at a time. Every run gets a folder:

    RUNS_DIR/<run_id>/model.pt    the best weights so far (lowest validation error)
    RUNS_DIR/<run_id>/run.json    settings, data counts, status and the per-epoch history

RUNS_DIR defaults to ml/outputs/runs. Runs are kept until you delete the folder.

Validation: about 15% of the takes, picked by record_id, so the same take stays on the same
side in every run. Those takes are never trained on: the validation error says how well the
model hears takes it has not seen.
"""

import hashlib
import json
import math
import os
import threading
from datetime import datetime
from pathlib import Path

import torch

from .audio import load_audio, spectrogram, trim
from .buckwalter import from_buckwalter, to_buckwalter
from .config import REPO_ROOT
from .data import MAX_FRAMES, Recording
from .labels import (BLANK, BOUNDARY, CONSONANTS, HEADS, JOINT, VOWELS, sounds_to_arabic, syllabify,
                     syllable_text, text_to_sounds)
from .model import SoundModel
from .train import train_recordings

VAL_PERCENT = 15


def runs_dir() -> Path:
    p = Path(os.environ.get("RUNS_DIR", "ml/outputs/runs"))
    return p if p.is_absolute() else REPO_ROOT / p


def split_of(record_id: str) -> str:
    """Same answer for the same take, every run."""
    return "val" if int(hashlib.sha1(record_id.encode()).hexdigest()[:8], 16) % 100 < VAL_PERCENT else "train"


def recordings_from_rows(rows: list[dict], records_dir: Path) -> list[Recording]:
    out = []
    for r in rows:
        path = records_dir / r["path_to_wav"]
        if path.exists():
            out.append(Recording(path, from_buckwalter(r["label"]), speed=r.get("speed") or "",
                                 split=split_of(r["record_id"]), record_id=r["record_id"]))
    return out


def _clean(x):
    return None if isinstance(x, float) and math.isnan(x) else x


class Busy(RuntimeError):
    pass


def _valid_run_id(run_id: str) -> bool:
    return bool(run_id) and run_id.replace("_", "").replace("-", "").isalnum()


class FileRuns:
    """Runs as RUNS_DIR/<run_id>/run.json (when there is no SQLite)."""
    name = "file"

    def create(self, run: dict, takes, model_path: Path) -> None:
        self.save(run)

    def save(self, run: dict) -> None:
        folder = runs_dir() / run["run_id"]
        tmp = folder / "run.json.tmp"
        tmp.write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(folder / "run.json")

    def list(self) -> list[dict]:
        out, base = [], runs_dir()
        if not base.exists():
            return out
        for folder in sorted(base.iterdir(), reverse=True):
            f = folder / "run.json"
            try:
                run = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            run["has_model"] = (folder / "model.pt").exists()
            out.append(run)
        return out

    def get(self, run_id: str) -> dict | None:
        f = runs_dir() / run_id / "run.json"
        return json.loads(f.read_text(encoding="utf-8")) if _valid_run_id(run_id) and f.exists() else None


class Trainer:
    """One training at a time, in a background thread."""

    def __init__(self, runs=None):
        self.runs = runs or FileRuns()
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.run: dict | None = None          # the run being trained (or the last one)

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, rows: list[dict], records_dir: Path, epochs: int, lr: float, batch_size: int = 8) -> dict:
        with self.lock:
            if self.running:
                raise Busy("a training is already running")
            recordings = [r for r in recordings_from_rows(rows, records_dir) if r.frames <= MAX_FRAMES]
            takes = [(r.record_id, r.split) for r in recordings]
            train_set = [r for r in recordings if r.split == "train"]
            val_set = [r for r in recordings if r.split == "val"]
            if not train_set:
                raise ValueError("no recordings to train on")

            run_id = datetime.now().strftime("%Y-%m-%d_%H%M%S")
            folder = runs_dir() / run_id
            folder.mkdir(parents=True, exist_ok=False)
            words = sorted({to_buckwalter(r.text) for r in recordings})
            self.run = {
                "run_id": run_id, "created_at": datetime.now().isoformat(timespec="seconds"),
                "status": "running", "message": "",
                "epochs": epochs, "lr": lr, "batch_size": batch_size,
                "val_percent": VAL_PERCENT, "takes": len(recordings), "train_takes": len(train_set), "val_takes": len(val_set),
                "words": len(words), "word_list": words,
                "epoch": 0, "best_val_error": None, "best_epoch": None, "has_model": False,
                "history": [],
            }
            self.runs.create(self.run, takes, folder / "model.pt")
            self.stop_flag.clear()
            self.thread = threading.Thread(target=self._train, args=(folder, train_set, val_set),
                                           daemon=True, name=f"train-{run_id}")
            self.thread.start()
            return self.status()

    def stop(self) -> dict:
        if self.running:
            self.stop_flag.set()
            self.run["status"] = "stopping"
        return self.status()

    def status(self) -> dict:
        return dict(self.run) if self.run else {"status": "idle"}

    def _write(self, folder: Path) -> None:
        self.runs.save(self.run)

    def list_runs(self) -> list[dict]:
        """Every run, newest first, without the long fields. A run still marked running that is
        not this server's current one was cut off by a server restart: shown as interrupted."""
        out = []
        for run in self.runs.list():
            if self.running and self.run and run["run_id"] == self.run["run_id"]:
                run = dict(self.run, has_model=(runs_dir() / run["run_id"] / "model.pt").exists())
            elif run["status"] in ("running", "stopping"):
                run = dict(run, status="interrupted")
            out.append({k: v for k, v in run.items() if k not in ("history", "word_list")})
        return out

    def get_run(self, run_id: str) -> dict | None:
        if self.run and self.run.get("run_id") == run_id:
            return self.status()
        run = self.runs.get(run_id) if _valid_run_id(run_id) else None
        if run and run["status"] in ("running", "stopping"):
            run["status"] = "interrupted"
        return run

    def _train(self, folder: Path, train_set, val_set) -> None:
        run = self.run

        def save(model):
            torch.save(model.state_dict(), folder / "model.pt")
            run["has_model"] = True

        def on_epoch(e):
            run["epoch"] = e["epoch"]
            run["history"].append({"epoch": e["epoch"], "loss": round(e["loss"], 4),
                                   "val_error": _clean(round(e["val_error"], 4))})
            run["lr_now"] = e.get("lr")
            if e["improved"]:
                run["best_val_error"] = _clean(round(e["best"], 4))
                run["best_epoch"] = e["epoch"]
            self._write(folder)

        try:
            train_recordings(train_set, val_set, run["epochs"], run["batch_size"], run["lr"],
                             save=save, on_epoch=on_epoch, should_stop=self.stop_flag.is_set)
            run["status"] = "stopped" if self.stop_flag.is_set() else "done"
        except Exception as e:                                  # noqa: BLE001  shown on the page
            run["status"], run["message"] = "failed", f"{type(e).__name__}: {e}"
        self._write(folder)
        Predictor.forget(run["run_id"])


class Predictor:
    """Loads a run's model (kept in memory) and says what it hears in a take."""

    _cache: dict[str, SoundModel] = {}

    @classmethod
    def forget(cls, run_id: str) -> None:
        cls._cache.pop(run_id, None)

    @classmethod
    def model(cls, run_id: str) -> SoundModel:
        if run_id not in cls._cache:
            path = runs_dir() / run_id / "model.pt"
            if not _valid_run_id(run_id) or not path.exists():
                raise FileNotFoundError(f"run {run_id} has no model")
            m = SoundModel()
            m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            m.eval()
            cls._cache[run_id] = m
        return cls._cache[run_id]

    @classmethod
    @torch.no_grad()
    def hear(cls, run_id: str, wav_file, expected_bw: str | None = None) -> dict:
        audio = load_audio(wav_file)
        audio, info = trim(audio)
        spec = spectrogram(audio)
        out = cls.model(run_id)(spec[None, None])
        n = spec.shape[0] // 4

        joint = out["joint"][0, :n].exp()                       # [slices, 38] probabilities
        best_p, best_c = joint.max(-1)
        sounds, sure, prev = [], [], None
        for c, p in zip(best_c.tolist(), best_p.tolist()):
            if c != prev and c != BLANK:
                sounds.append(JOINT[c])
                sure.append(p)
            elif c == prev and c != BLANK:
                sure[-1] = max(sure[-1], p)
            prev = c
        slices = [{"label": JOINT[c], "p": round(p, 3)} for c, p in zip(best_c.tolist(), best_p.tolist())]

        def decode(head, alphabet):
            out_, prev_ = [], None
            for c in out[head][0, :n].argmax(-1).tolist():
                if c != prev_ and c != BLANK:
                    out_.append(alphabet[c])
                prev_ = c
            return out_

        heard = [s for s in sounds if s != BOUNDARY]
        arabic = sounds_to_arabic(sounds)
        try:
            bw = to_buckwalter(arabic)
        except ValueError:
            bw = ""
        result = {
            "run_id": run_id,
            "sounds": [{"sound": s, "p": round(p, 3)} for s, p in zip(sounds, sure)],
            "syllables": [syllable_text(x) for x in syllabify(heard)],
            "arabic": arabic, "buckwalter": bw,
            "consonants": decode("consonant", CONSONANTS), "vowels": decode("vowel", VOWELS),
            "slices": slices,
            "spectrogram": {"rows": int(spec.shape[0]), "cols": int(spec.shape[1]),
                            "data": [round(v, 3) for v in spec.flatten().tolist()]},
            "duration_ms": round(len(audio) / 16), "problems": info.get("problems", []),
            "peak": round(float(info.get("peak", 0)), 3),
        }
        if expected_bw:
            from .ctc import edit_distance
            expected = [s for s in text_to_sounds(from_buckwalter(expected_bw)) if s in HEADS["joint"]]
            result["expected"] = {"buckwalter": expected_bw, "arabic": from_buckwalter(expected_bw),
                                  "sounds": expected,
                                  "syllables": [syllable_text(x) for x in syllabify(expected)],
                                  "errors": edit_distance(heard, expected),
                                  "match": heard == expected}
        return result
