import importlib

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from cool_qul import prompts  # noqa: E402


@pytest.fixture
def setup(tmp_path, monkeypatch):
    f = tmp_path / "prompts.txt"
    f.write_text("# single syllables\nba\nbi\n\n# three syllables\nkataba\n", encoding="utf-8")
    monkeypatch.setenv("PROMPTS_FILE", str(f))
    monkeypatch.setenv("RECORDS_DIR", str(tmp_path / "records"))
    monkeypatch.setenv("MYSQL_HOST", "")
    import cool_qul.server as server
    importlib.reload(server)
    return TestClient(server.app), f


def test_list_has_sections_and_details(setup):
    c, _ = setup
    words = c.get("/api/prompts").json()
    assert [(w["prompt_bw"], w["section"]) for w in words] == [
        ("ba", "single syllables"), ("bi", "single syllables"), ("kataba", "three syllables")]
    assert words[2]["prompt_ar"] == "كَتَبَ" and words[2]["units"] == 3.0 and words[2]["recorded"] == 0
    assert all(w["source"] == "preset" and w["active"] for w in words)


@pytest.mark.parametrize("text, bw", [("yafoEalu", "yafoEalu"), ("يَفْعَلُ", "yafoEalu"), ("  rab~ ", "rab~")])
def test_normalize_accepts_buckwalter_and_arabic(text, bw):
    assert prompts.normalize(text) == bw


@pytest.mark.parametrize("text, reason", [
    ("ktb", "no vowel"),
    ("kataba!", "not Buckwalter"),
    ("kaTba", "T .ط. has no haraka or sukun"),
    ("Dha", "D .ض. has no haraka or sukun"),     # the old typo for ضَ
    ("كتب", "no vowel"),
    ("", "empty"),
])
def test_normalize_refuses(text, reason):
    with pytest.raises(prompts.BadPrompt, match=reason):
        prompts.normalize(text)


@pytest.mark.parametrize("text", ["him", "katab", "rab~", "<in~a", "Da"])
def test_bare_last_letter_and_shaddah_are_fine(text):
    assert prompts.normalize(text) == text


def test_check(setup):
    c, _ = setup
    ok = c.get("/api/prompts/check", params={"text": "يَفْعَلُ"}).json()
    assert ok["prompt_bw"] == "yafoEalu" and not ok["exists"]
    assert [p["text"] for p in ok["syllable_parts"]] == ["yaf", "ʿa", "lu"]
    assert c.get("/api/prompts/check", params={"text": "kataba"}).json()["exists"]
    assert c.get("/api/prompts/check", params={"text": "ktb"}).status_code == 422


def test_add_keeps_file_and_reports_refusals(setup):
    c, f = setup
    r = c.post("/api/prompts", json={"words": ["yafoEalu", "قَالَ", "kataba", "ktb", ""]}).json()
    assert [w["prompt_bw"] for w in r["added"]] == ["yafoEalu", "qaAla"]
    assert [x["reason"] for x in r["refused"]] == ["already in the list (preset)",
                                                   "ktb: no vowel, add harakat (a, i, u)"]
    text = f.read_text(encoding="utf-8")
    assert text.startswith("# single syllables\nba\nbi\n")              # existing lines untouched
    assert text.endswith("# added in settings\nyafoEalu\nqaAla\n")
    c.post("/api/prompts", json={"words": ["humaA"]})
    assert f.read_text(encoding="utf-8").count("# added in settings") == 1
    assert c.get("/api/prompts").json()[-1] == {**c.get("/api/prompts").json()[-1], "section": "added in settings"}


def test_remove_added_only(setup):
    c, f = setup
    c.post("/api/prompts", json={"words": ["humaA"]})
    assert c.get("/api/prompts").json()[-1]["source"] == "added"
    assert c.request("DELETE", "/api/prompts", json={"prompt_bw": "humaA"}).status_code == 200
    assert "humaA" not in [w["prompt_bw"] for w in c.get("/api/prompts").json()]
    assert c.request("DELETE", "/api/prompts", json={"prompt_bw": "humaA"}).status_code == 404
    r = c.request("DELETE", "/api/prompts", json={"prompt_bw": "bi"})       # preset
    assert r.status_code == 409 and "turn it off" in r.json()["detail"]
    assert "bi" in [w["prompt_bw"] for w in c.get("/api/prompts").json()]
    assert c.get("/api/prompts/next").status_code == 200                  # the recorder still works


def test_turn_off_and_on(setup):
    c, f = setup
    for w in ("ba", "bi"):
        assert c.patch("/api/prompts", json={"prompt_bw": w, "active": False}).status_code == 200
    assert "!ba\n!bi\n" in f.read_text(encoding="utf-8")
    words = {w["prompt_bw"]: w for w in c.get("/api/prompts").json()}
    assert not words["ba"]["active"] and words["ba"]["source"] == "preset" and words["kataba"]["active"]
    for _ in range(10):                                                   # only kataba is offered
        assert c.get("/api/prompts/next").json()["prompt_bw"] == "kataba"
    r = c.get("/api/prompts/check", params={"text": "ba"}).json()
    assert r["exists"] and r["exists_as"] == "preset, turned off"
    assert "turned off" in c.post("/api/prompts", json={"words": ["ba"]}).json()["refused"][0]["reason"]

    c.patch("/api/prompts", json={"prompt_bw": "kataba", "active": False})
    assert c.get("/api/prompts/next").status_code == 409                 # nothing left to record
    c.patch("/api/prompts", json={"prompt_bw": "ba", "active": True})
    assert f.read_text(encoding="utf-8").startswith("# single syllables\nba\n!bi\n")
    assert c.get("/api/prompts/next").json()["prompt_bw"] == "ba"
    assert c.patch("/api/prompts", json={"prompt_bw": "zzz", "active": True}).status_code == 404


# ---- the same against a real MySQL, when one is available -----------------

def mysql_available():
    import os
    try:
        import pymysql
        pymysql.connect(host=os.environ.get("TEST_MYSQL_HOST", "127.0.0.1"), user="root",
                        password=os.environ.get("TEST_MYSQL_PASSWORD", "test")).close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not mysql_available(), reason="no MySQL on 127.0.0.1 (root / test)")
def test_mysql_tables_seed_add_remove_and_recordings(tmp_path, monkeypatch):
    import uuid
    db = "cool_qul_test_" + uuid.uuid4().hex[:8]
    f = tmp_path / "prompts.txt"
    f.write_text("# single syllables\nba\nbi\n", encoding="utf-8")
    for k, v in {"MYSQL_HOST": "127.0.0.1", "MYSQL_USER": "root", "MYSQL_PASSWORD": "test",
                 "MYSQL_DATABASE": db, "PROMPTS_FILE": str(f), "RECORDS_DIR": str(tmp_path / "rec")}.items():
        monkeypatch.setenv(k, v)
    import cool_qul.server as server
    importlib.reload(server)
    c = TestClient(server.app)
    try:
        assert c.get("/api/health").json()["prompts"] == "mysql"
        assert [w["prompt_bw"] for w in c.get("/api/prompts").json()] == ["ba", "bi"]   # seeded
        r = c.post("/api/prompts", json={"words": ["يَفْعَلُ", "ba"]}).json()
        assert [w["prompt_bw"] for w in r["added"]] == ["yafoEalu"] and len(r["refused"]) == 1
        assert c.request("DELETE", "/api/prompts", json={"prompt_bw": "bi"}).status_code == 409  # preset
        assert c.patch("/api/prompts", json={"prompt_bw": "bi", "active": False}).status_code == 200
        c.post("/api/prompts", json={"words": ["humaA"]})
        assert c.request("DELETE", "/api/prompts", json={"prompt_bw": "humaA"}).status_code == 200
        words = c.get("/api/prompts").json()
        assert [(w["prompt_bw"], w["section"], w["source"], w["active"]) for w in words] == [
            ("ba", "single syllables", "preset", True), ("bi", "single syllables", "preset", False),
            ("yafoEalu", "added in settings", "added", True)]
        f.write_text("# changed\nzzz\n", encoding="utf-8")                # the file no longer matters
        importlib.reload(server)
        c = TestClient(server.app)
        assert [w["prompt_bw"] for w in c.get("/api/prompts").json()] == ["ba", "bi", "yafoEalu"]
        assert all(c.get("/api/prompts/next").json()["prompt_bw"] != "bi" for _ in range(10))

        # a prompts table from before source/active gets the columns, added words marked
        from cool_qul.storage import mysql_connect
        with mysql_connect() as conn, conn.cursor() as cur:
            cur.execute("ALTER TABLE prompts DROP COLUMN source, DROP COLUMN active")
        importlib.reload(server)
        c = TestClient(server.app)
        assert [(w["prompt_bw"], w["source"], w["active"]) for w in c.get("/api/prompts").json()] == [
            ("ba", "preset", True), ("bi", "preset", True), ("yafoEalu", "added", True)]

        # recordings go to MySQL too, with Arabic intact
        from tests.test_server import write_take
        rid, rel = write_take(tmp_path / "rec")
        r = c.post("/api/recordings", json={"record_id": rid, "path_to_wav": rel, "label": "yafoEalu",
                                            "speed": "normal", "recording_session": str(uuid.uuid4())})
        assert r.status_code == 200, r.text
        row = c.get("/api/recordings").json()[0]
        assert row["label_ar"] == "يَفْعَلُ" and row["recording_session"]
    finally:
        from cool_qul.storage import mysql_connect
        with mysql_connect(database=False) as conn, conn.cursor() as cur:
            cur.execute(f"DROP DATABASE IF EXISTS {db}")
