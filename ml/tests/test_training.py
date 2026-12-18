import importlib
import io
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from cool_qul import training  # noqa: E402
from tests.test_server import write_take  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    f = tmp_path / "prompts.txt"
    f.write_text("# words\nba\nbi\n", encoding="utf-8")
    for k, v in {"PROMPTS_FILE": str(f), "RECORDS_DIR": str(tmp_path / "rec"), "MYSQL_HOST": "",
                 "RUNS_DIR": str(tmp_path / "runs")}.items():
        monkeypatch.setenv(k, v)
    import cool_qul.server as server
    importlib.reload(server)
    c = TestClient(server.app)
    for i in range(14):
        rid, rel = write_take(tmp_path / "rec")
        r = c.post("/api/recordings", json={"record_id": rid, "path_to_wav": rel,
                                            "label": "ba" if i % 2 else "bi"})
        assert r.status_code == 200, r.text
    return c, tmp_path


def wait(c, until=("done", "stopped", "failed"), timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        s = c.get("/api/training").json()["current"]
        if s["status"] in until:
            return s
        time.sleep(0.2)
    raise AssertionError("training did not finish")


def test_split_is_stable():
    ids = [f"id-{i}" for i in range(2000)]
    assert [training.split_of(i) for i in ids] == [training.split_of(i) for i in ids]
    assert 0.10 < sum(training.split_of(i) == "val" for i in ids) / len(ids) < 0.20


def test_train_list_and_hear(client):
    c, tmp = client
    d = c.get("/api/training").json()
    assert d["current"]["status"] == "idle" and d["data"]["takes"] == 14 and d["data"]["words"] == 2
    assert c.post("/api/training", json={"epochs": 0}).status_code == 422

    s = c.post("/api/training", json={"epochs": 3, "lr": 0.001}).json()
    assert s["status"] == "running" and s["takes"] == 14
    assert c.post("/api/training", json={"epochs": 3}).status_code == 409      # one at a time
    s = wait(c)
    assert s["status"] == "done", s["message"]
    assert [h["epoch"] for h in s["history"]] == [1, 2, 3] and s["has_model"]

    runs = c.get("/api/runs").json()
    assert len(runs) == 1 and runs[0]["status"] == "done" and "history" not in runs[0]
    run_id = runs[0]["run_id"]
    assert len(c.get(f"/api/runs/{run_id}").json()["history"]) == 3

    wav = io.BytesIO()
    from cool_qul.audio import load_audio, save_audio
    save_audio(wav, load_audio(next((tmp / "rec").rglob("*.wav"))))
    r = c.post(f"/api/runs/{run_id}/hear", files={"file": ("t.wav", wav.getvalue(), "audio/wav")},
               data={"expected": "ba"})
    assert r.status_code == 200, r.text
    h = r.json()
    assert h["expected"]["syllables"] == ["ba"] and isinstance(h["sounds"], list)
    assert h["spectrogram"]["cols"] == 40 and len(h["slices"]) == h["spectrogram"]["rows"] // 4
    assert c.post("/api/runs/nope/hear", files={"file": ("t.wav", wav.getvalue())}).status_code == 404


def test_stop_keeps_best_model(client):
    c, _ = client
    c.post("/api/training", json={"epochs": 500})
    time.sleep(0.5)
    assert c.post("/api/training/stop").json()["status"] in ("stopping", "stopped")
    s = wait(c)
    assert s["status"] == "stopped" and s["epoch"] < 500


def test_interrupted_run_is_marked(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    (tmp_path / "2026-01-01_000000").mkdir()
    (tmp_path / "2026-01-01_000000" / "run.json").write_text(
        '{"run_id": "2026-01-01_000000", "status": "running", "history": []}')
    assert training.Trainer().list_runs()[0]["status"] == "interrupted"


def test_sounds_to_arabic():
    import unicodedata

    from cool_qul.labels import sounds_to_arabic

    def same(sounds, arabic):
        n = lambda x: unicodedata.normalize("NFC", x)  # noqa: E731  shaddah/vowel order
        return n(sounds_to_arabic(sounds)) == n(arabic)
    assert same(list("kataba"), "كَتَبَ")
    assert same(["ʔ", "i", "n", "ñ", "a"], "إِنَّ")
    assert same(["y", "a", "k", "t", "u", "b", "u"], "يَكْتُبُ")
    assert same(["m", "ā"], "مَا")
