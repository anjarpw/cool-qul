import importlib
import json
import uuid

import numpy as np
import pytest
import torch

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from cool_qul.audio import load_audio, save_audio  # noqa: E402


def write_take(folder, seconds_silence=0.3, seconds_sound=0.6, silent=False):
    """What the Next.js app does: write <yyyy-mm>/<uuid>.wav and return (id, relative path)."""
    rid = str(uuid.uuid4())
    rel = f"2026-12/{rid}.wav"
    (folder / "2026-12").mkdir(parents=True, exist_ok=True)
    sil = torch.zeros(int(16000 * seconds_silence))
    t = torch.arange(int(16000 * seconds_sound)) / 16000
    tone = 0.3 * torch.sin(2 * torch.pi * 220 * t) * torch.hann_window(len(t))
    save_audio(folder / rel, torch.zeros(16000) if silent else torch.cat([sil, tone, sil]))
    return rid, rel


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("RECORDS_DIR", str(tmp_path / "records"))
    monkeypatch.setenv("MYSQL_HOST", "")
    import cool_qul.server as server
    importlib.reload(server)
    return TestClient(server.app), tmp_path / "records"


def register(c, rid, rel, label="yafoEalu", speed="normal"):
    return c.post("/api/recordings", json={"record_id": rid, "path_to_wav": rel, "label": label, "speed": speed})


def test_next_prompt(client):
    c, _ = client
    p = c.get("/api/prompts/next").json()
    assert p["prompt_bw"] and p["prompt_ar"] and p["sounds"]
    assert (p["speed_asked"] is None) == (p["syllables"] < 2)


def test_register_trims_in_place_writes_npy_and_row(client):
    c, folder = client
    rid, rel = write_take(folder)
    before = len(load_audio(folder / rel))
    r = register(c, rid, rel)
    assert r.status_code == 200, r.text
    row = r.json()
    assert row["record_id"] == rid and row["path_to_wav"] == rel
    assert row["label_ar"] == "يَفْعَلُ" and row["speed"] == "normal"
    assert row["sounds"] == "y a f ʕ a l u".split()

    after = len(load_audio(folder / rel))
    assert after < before                                  # 1.2 s file -> about 0.84 s
    assert 700 < row["duration_ms"] < 950
    spec = np.load((folder / rel).with_suffix(".npy"))
    assert spec.shape == (row["frames"], 40) and spec.dtype == np.float32

    line = json.loads((folder / "metadata.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert list(line) == ["record_id", "label", "path_to_wav", "speed", "created_at"]


def test_rejected_take_changes_nothing(client):
    c, folder = client
    rid, rel = write_take(folder, silent=True)
    size = (folder / rel).stat().st_size
    r = register(c, rid, rel, label="ba", speed=None)
    assert r.status_code == 422
    assert (folder / rel).stat().st_size == size           # left for the web app to delete
    assert not (folder / rel).with_suffix(".npy").exists()
    assert not (folder / "metadata.jsonl").exists()


@pytest.mark.parametrize("bad", ["../secret.wav", "/etc/passwd.wav", "2026-12/../../x.wav",
                                 "2026-12\\x.wav", "2026-12/x.txt"])
def test_paths_outside_records_are_refused(client, bad):
    c, _ = client
    assert register(c, str(uuid.uuid4()), bad).status_code == 422


def test_other_bad_input(client):
    c, folder = client
    rid, rel = write_take(folder)
    assert register(c, "not-a-uuid", rel).status_code == 422
    assert register(c, rid, rel, label="qola!").status_code == 422
    assert register(c, rid, rel, speed="medium").status_code == 422
    assert register(c, rid, "2026-12/missing.wav").status_code == 422
    assert register(c, rid, rel).status_code == 200
    assert register(c, rid, rel).status_code == 422          # same id twice


def test_list_and_delete_row(client):
    c, folder = client
    rid, rel = write_take(folder)
    register(c, rid, rel, label="kataba")
    assert [r["record_id"] for r in c.get("/api/recordings").json()] == [rid]
    deleted = c.delete(f"/api/recordings/{rid}").json()
    assert deleted["path_to_wav"] == rel                      # the web app deletes the files
    assert c.get("/api/recordings").json() == []
    assert c.delete(f"/api/recordings/{rid}").status_code == 404


def test_training_reads_registered_takes(client):
    c, folder = client
    rid, rel = write_take(folder)
    register(c, rid, rel, label="kataba")
    from cool_qul.data import load_dataset
    recs = load_dataset(folder)
    assert len(recs) == 1 and recs[0].text == "كَتَبَ" and recs[0].audio_path.exists()
