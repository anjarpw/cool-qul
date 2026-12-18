import importlib
import json
import sqlite3
import subprocess
import sys
import time
import uuid

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from tests.test_server import write_take  # noqa: E402


def env(monkeypatch, tmp_path, db=True):
    f = tmp_path / "prompts.txt"
    if not f.exists():
        f.write_text("# one\nba\n!bi\n\n# added in settings\nhumaA\n", encoding="utf-8")
    values = {"PROMPTS_FILE": str(f), "RECORDS_DIR": str(tmp_path / "rec"), "RUNS_DIR": str(tmp_path / "runs"),
              "MYSQL_HOST": "", "SQLITE_PATH": str(tmp_path / "cool_qul.db") if db else ""}
    for k, v in values.items():
        monkeypatch.setenv(k, v)
    return values


def server():
    import cool_qul.server as s
    importlib.reload(s)
    return TestClient(s.app)


def q(tmp_path, sql):
    with sqlite3.connect(tmp_path / "cool_qul.db") as db:
        return db.execute(sql).fetchall()


def test_server_on_sqlite(tmp_path, monkeypatch):
    env(monkeypatch, tmp_path)
    c = server()
    assert {k: c.get("/api/health").json()[k] for k in ("backend", "prompts", "runs")} == \
        {"backend": "sqlite", "prompts": "sqlite", "runs": "sqlite"}

    # 1. word list: seeded from the file with preset/added and on/off, then edited
    words = c.get("/api/prompts").json()
    assert [(w["prompt_bw"], w["source"], w["active"]) for w in words] == [
        ("ba", "preset", True), ("bi", "preset", False), ("humaA", "added", True)]
    c.post("/api/prompts", json={"words": ["kataba"]})
    c.patch("/api/prompts", json={"prompt_bw": "bi", "active": True})
    assert c.request("DELETE", "/api/prompts", json={"prompt_bw": "ba"}).status_code == 409
    assert c.request("DELETE", "/api/prompts", json={"prompt_bw": "humaA"}).status_code == 200
    assert q(tmp_path, "SELECT prompt_bw, source, active FROM prompts ORDER BY id") == [
        ("ba", "preset", 1), ("bi", "preset", 1), ("kataba", "added", 1)]
    assert q(tmp_path, "SELECT COUNT(*) FROM prompts WHERE prompt_bw = 'BA'") == [(0,)]   # case-sensitive

    # 2. recordings
    for i in range(12):
        rid, rel = write_take(tmp_path / "rec")
        r = c.post("/api/recordings", json={"record_id": rid, "path_to_wav": rel, "label": ["ba", "kataba"][i % 2],
                                            "speed": "normal", "recording_session": str(uuid.uuid4())})
        assert r.status_code == 200, r.text
    assert q(tmp_path, "SELECT COUNT(*) FROM recordings") == [(12,)]
    assert not (tmp_path / "rec" / "metadata.jsonl").exists()
    assert c.request("DELETE", f"/api/recordings/{rid}").status_code == 200
    assert len(c.get("/api/recordings").json()) == 11

    # 3. a training run: one row, its epochs, the takes it used
    c.post("/api/training", json={"epochs": 2})
    end = time.time() + 60
    while c.get("/api/training").json()["current"]["status"] == "running" and time.time() < end:
        time.sleep(0.2)
    run_id = c.get("/api/runs").json()[0]["run_id"]
    (row,) = q(tmp_path, "SELECT status, epochs, epochs_done, takes, model_path, finished_at FROM training_runs")
    assert row[:4] == ("done", 2, 2, 11) and row[4].endswith(f"{run_id}/model.pt") and row[5]
    assert q(tmp_path, "SELECT epoch FROM training_epochs ORDER BY epoch") == [(1,), (2,)]
    assert q(tmp_path, "SELECT COUNT(*) FROM training_run_takes") == [(11,)]
    assert not (tmp_path / "runs" / run_id / "run.json").exists()                  # only the weights
    assert (tmp_path / "runs" / run_id / "model.pt").exists()

    # all of it is still there after a restart
    c = server()
    run = c.get(f"/api/runs/{run_id}").json()
    assert run["status"] == "done" and [h["epoch"] for h in run["history"]] == [1, 2]
    assert run["word_list"] == ["ba", "kataba"] and c.get("/api/runs").json()[0]["has_model"]
    assert len(c.get("/api/recordings").json()) == 11 and len(c.get("/api/prompts").json()) == 3


def test_import_script(tmp_path, monkeypatch):
    values = env(monkeypatch, tmp_path, db=False)
    rec = tmp_path / "rec"
    lines = []
    for i in range(5):
        rid, rel = write_take(rec)
        lines.append({"record_id": rid, "label": "ba", "path_to_wav": rel, "speed": "" if i else "slow",
                      "recording_session": None, "created_at": f"2026-12-18T10:00:0{i}"})
    lines.append(lines[0])                                                    # a duplicate line
    (rec / "metadata.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    run_dir = tmp_path / "runs" / "2026-12-18_100000"
    run_dir.mkdir(parents=True)
    (run_dir / "model.pt").write_bytes(b"x")
    (run_dir / "run.json").write_text(json.dumps({
        "run_id": "2026-12-18_100000", "created_at": "2026-12-18T10:00:00", "status": "running", "message": "",
        "epochs": 80, "lr": 0.001, "batch_size": 32, "takes": 5, "train_takes": 4, "val_takes": 1, "words": 1,
        "epoch": 2, "best_val_error": 0.5, "best_epoch": 2,
        "history": [{"epoch": 1, "loss": 9.0, "val_error": 0.8}, {"epoch": 2, "loss": 5.0, "val_error": 0.5}]}))

    db = tmp_path / "cool_qul.db"
    run = lambda *args: subprocess.run(                                       # noqa: E731
        [sys.executable, "-m", "cool_qul.import_sqlite", "--db", str(db), *args],
        capture_output=True, text=True, env={**__import__("os").environ, **values}, check=True).stdout
    out = run()
    assert "3 words" in out and "5 to copy, 1 already there" in out and "1 to copy" in out and not db.exists()
    out = run("--apply")
    assert "copied 3 words, 5 takes, 1 runs" in out
    assert q(tmp_path, "SELECT prompt_bw, source, active FROM prompts ORDER BY id") == [
        ("ba", "preset", 1), ("bi", "preset", 0), ("humaA", "added", 1)]
    assert q(tmp_path, "SELECT speed FROM recordings ORDER BY created_at")[:2] == [("slow",), (None,)]
    assert q(tmp_path, "SELECT status, epochs_done, best_val_error FROM training_runs") == [("stopped", 2, 0.5)]
    assert q(tmp_path, "SELECT COUNT(*) FROM training_epochs") == [(2,)]
    assert "copied 0 words, 0 takes, 0 runs" in run("--apply")              # safe to run twice

    # and the server then works from the file
    monkeypatch.setenv("SQLITE_PATH", str(db))
    c = server()
    assert len(c.get("/api/recordings").json()) == 5
    assert [r["run_id"] for r in c.get("/api/runs").json()] == ["2026-12-18_100000"]
