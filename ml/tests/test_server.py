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
    assert list(line) == ["record_id", "label", "path_to_wav", "speed", "recording_session", "created_at"]
    assert line["recording_session"] is None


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


def test_quiet_take_is_saved_with_a_warning(client):
    c, folder = client
    rid, rel = write_take(folder)
    from cool_qul.audio import load_audio, save_audio
    save_audio(folder / rel, load_audio(folder / rel) * 0.2)      # peak 0.3 -> 0.06
    r = register(c, rid, rel)
    assert r.status_code == 200
    assert any(w.startswith("quiet: loudest point is 6%") for w in r.json()["warnings"])


def test_clicks_before_and_after_are_trimmed_away(client):
    """Key clicks at the start and end of a quiet 4 s take must not stretch the trim."""
    c, folder = client
    rid = str(uuid.uuid4())
    rel = f"2026-12/{rid}.wav"
    (folder / "2026-12").mkdir(parents=True, exist_ok=True)
    x = torch.randn(64000) * 0.0005                          # 4 s of room noise
    x[800:1100] += 0.08 * torch.randn(300)                   # click at 0.05 s (about 20 ms)
    t = torch.arange(16000) / 16000
    x[24000:40000] += 0.06 * torch.sin(2 * torch.pi * 200 * t) * torch.hann_window(16000)  # 1 s word, quiet
    x[63000:63300] += 0.08 * torch.randn(300)                # click at 3.94 s
    save_audio(folder / rel, x)
    r = register(c, rid, rel)
    assert r.status_code == 200, r.text
    assert 800 < r.json()["duration_ms"] < 1350              # the word + 2 x 120 ms, not about 4 s


def test_slow_reading_with_pauses_keeps_every_syllable(client):
    c, folder = client
    rid = str(uuid.uuid4())
    rel = f"2026-12/{rid}.wav"
    (folder / "2026-12").mkdir(parents=True, exist_ok=True)
    t = torch.arange(4000) / 16000                           # 250 ms syllables
    syl = 0.3 * torch.sin(2 * torch.pi * 200 * t) * torch.hann_window(4000)
    gap = torch.zeros(6400)                                  # 400 ms pauses
    x = torch.cat([torch.zeros(4800), syl, gap, syl, gap, syl, torch.zeros(4800)])
    save_audio(folder / rel, x)
    r = register(c, rid, rel, label="faEala", speed="slow")
    assert r.status_code == 200
    assert r.json()["duration_ms"] > 1500                    # 3 x 250 + 2 x 400 + margins


def test_takes_of_one_session_share_its_id(client):
    c, folder = client
    session = str(uuid.uuid4())
    for _ in range(3):
        rid, rel = write_take(folder)
        r = c.post("/api/recordings", json={"record_id": rid, "path_to_wav": rel, "label": "kataba",
                                            "speed": "normal", "recording_session": session})
        assert r.status_code == 200, r.text
    rows = c.get("/api/recordings").json()
    assert len(rows) == 3 and {r["recording_session"] for r in rows} == {session}
    rid, rel = write_take(folder)
    bad = c.post("/api/recordings", json={"record_id": rid, "path_to_wav": rel, "label": "kataba",
                                          "recording_session": "session-1"})
    assert bad.status_code == 422
