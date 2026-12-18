"""The list of words to record, with two places it can live:

    MySQL   table `prompts` (db/schema.sql), when MYSQL_HOST is set. If the table is empty on
            first use, it is filled from PROMPTS_FILE.
    file    PROMPTS_FILE (default ml/prompts/iqro.txt) otherwise: one Buckwalter word per line,
            "# section name" lines start a section, "!" before a word means turned off.

Each word is either
    preset  from the prompts file: can be turned off and on, not removed
    added   added on the settings page (section "added in settings"): can also be removed
Turned-off words stay in the list but are not offered for recording.
"""

import unicodedata
from pathlib import Path

from .buckwalter import from_buckwalter, is_buckwalter, to_buckwalter
from .labels import CONSONANT_SOUNDS, MARKS, SUKUN, VOWEL_SOUNDS, text_to_sounds_with_arabic

ADDED_SECTION = "added in settings"


OFF = "!"


class BadPrompt(ValueError):
    pass


class PresetWord(ValueError):
    """Preset words can only be turned off, not removed."""


def normalize(text: str) -> str:
    """Buckwalter or Arabic in, checked Buckwalter out. Raises BadPrompt with the reason.

    Every consonant needs a haraka, sukun or shaddah, except the last letter of the word,
    which is read with sukun at a stop (waqf): "him" and "himo" are both fine."""
    text = " ".join(text.split())
    if not text:
        raise BadPrompt("empty")
    if any("\u0600" <= ch <= "\u06ff" for ch in text):
        try:
            bw = to_buckwalter(unicodedata.normalize("NFC", text))
        except ValueError as e:
            raise BadPrompt(str(e))
    elif is_buckwalter(text):
        bw = text
    else:
        bad = sorted({ch for ch in text if ch != " " and not is_buckwalter(ch)})
        raise BadPrompt(f"not Buckwalter: {' '.join(bad)}")

    for word in bw.split():
        sounds, src = text_to_sounds_with_arabic(from_buckwalter(word))
        if not any(s in VOWEL_SOUNDS for s in sounds):
            raise BadPrompt(f"{word}: no vowel, add harakat (a, i, u)")
        last = max((i for i, s in enumerate(sounds) if s in CONSONANT_SOUNDS), default=-1)
        for i, (sound, arabic) in enumerate(zip(sounds, src)):
            if sound not in CONSONANT_SOUNDS or not arabic or i == last:
                continue
            if any(ch in MARKS for ch in arabic):
                continue
            if i > 0 and src[i - 1] == arabic[0] + SUKUN:          # 2nd half of a shaddah
                continue
            raise BadPrompt(f"{to_buckwalter(arabic)} ({arabic}) has no haraka or sukun")
    return bw


# ---------------------------------------------------------------------------
# Where the list lives
# ---------------------------------------------------------------------------

def source_of(section: str) -> str:
    return "added" if section == ADDED_SECTION else "preset"


def read_file(path: Path) -> list[dict]:
    """[{"prompt_bw", "section", "source", "active"}] in file order."""
    out, section = [], ""
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            section = s.lstrip("#").strip()
        else:
            active = not s.startswith(OFF)
            out.append({"prompt_bw": s.lstrip(OFF).strip(), "section": section,
                        "source": source_of(section), "active": active})
    return out


class FilePrompts:
    name = "file"

    def __init__(self, path: Path):
        self.path = path

    def load(self) -> list[dict]:
        return read_file(self.path)

    def insert(self, words: list[str]) -> None:
        content = self.path.read_text(encoding="utf-8").rstrip("\n") + "\n"
        header = f"# {ADDED_SECTION}"
        if header not in content.splitlines():
            content += f"\n{header}\n"
        self._write(content + "".join(w + "\n" for w in words))

    def _is(self, line: str, prompt_bw: str) -> bool:
        s = line.strip()
        return not s.startswith("#") and s.lstrip(OFF).strip() == prompt_bw

    def set_active(self, prompt_bw: str, active: bool) -> bool:
        lines = self.path.read_text(encoding="utf-8").splitlines()
        hits = [i for i, ln in enumerate(lines) if self._is(ln, prompt_bw)]
        for i in hits:
            lines[i] = prompt_bw if active else OFF + prompt_bw
        if hits:
            self._write("\n".join(lines) + "\n")
        return bool(hits)

    def delete(self, prompt_bw: str) -> bool:
        lines = self.path.read_text(encoding="utf-8").splitlines()
        keep = [ln for ln in lines if not self._is(ln, prompt_bw)]
        if len(keep) == len(lines):
            return False
        self._write("\n".join(keep) + "\n")
        return True

    def _write(self, content: str) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(self.path)


class MySQLPrompts:
    """Table `prompts`: id (keeps the order), prompt_bw (unique), section, source, active, created_at."""
    name = "mysql"

    def __init__(self, connect, seed_file: Path | None = None):
        self.connect = connect
        self._upgrade()
        with self.connect() as db, db.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM prompts")
            empty = cur.fetchone()["n"] == 0
        if empty and seed_file and seed_file.exists():
            self._insert(read_file(seed_file))

    def _upgrade(self) -> None:
        """A prompts table made before source/active existed gets the two columns."""
        with self.connect() as db, db.cursor() as cur:
            cur.execute("SHOW COLUMNS FROM prompts")
            columns = {r["Field"] for r in cur.fetchall()}
            if "source" not in columns:
                cur.execute("ALTER TABLE prompts ADD COLUMN source VARCHAR(8) NOT NULL DEFAULT 'preset' AFTER section")
                cur.execute("UPDATE prompts SET source = 'added' WHERE section = %s", (ADDED_SECTION,))
            if "active" not in columns:
                cur.execute("ALTER TABLE prompts ADD COLUMN active TINYINT(1) NOT NULL DEFAULT 1 AFTER source")

    def load(self) -> list[dict]:
        with self.connect() as db, db.cursor() as cur:
            cur.execute("SELECT prompt_bw, section, source, active FROM prompts ORDER BY id")
            return [dict(r, active=bool(r["active"])) for r in cur.fetchall()]

    def insert(self, words: list[str]) -> None:
        self._insert([{"prompt_bw": w, "section": ADDED_SECTION, "source": "added", "active": True}
                      for w in words])

    def _insert(self, rows: list[dict]) -> None:
        with self.connect() as db, db.cursor() as cur:
            cur.executemany("INSERT INTO prompts (prompt_bw, section, source, active) VALUES (%s, %s, %s, %s)",
                            [(r["prompt_bw"], r["section"], r["source"], int(r["active"])) for r in rows])

    def set_active(self, prompt_bw: str, active: bool) -> bool:
        with self.connect() as db, db.cursor() as cur:
            cur.execute("SELECT 1 FROM prompts WHERE prompt_bw = %s", (prompt_bw,))
            if not cur.fetchone():
                return False
            cur.execute("UPDATE prompts SET active = %s WHERE prompt_bw = %s", (int(active), prompt_bw))
            return True

    def delete(self, prompt_bw: str) -> bool:
        with self.connect() as db, db.cursor() as cur:
            return cur.execute("DELETE FROM prompts WHERE prompt_bw = %s", (prompt_bw,)) > 0


class PromptList:
    """What the server uses: load, add (with checks), remove."""

    def __init__(self, backend):
        self.backend = backend

    def load(self) -> list[dict]:
        return self.backend.load()

    def add(self, words: list[str]) -> tuple[list[str], list[dict]]:
        """Returns (added Buckwalter words, [{"text", "reason"}] refused)."""
        existing = {p["prompt_bw"]: p for p in self.load()}
        added, refused = [], []
        for text in words:
            if not text.strip():
                continue
            try:
                bw = normalize(text)
            except BadPrompt as e:
                refused.append({"text": text, "reason": str(e)})
                continue
            if bw in existing:
                off = "" if existing[bw]["active"] else ", turned off"
                refused.append({"text": text, "reason": f"already in the list ({existing[bw]['source']}{off})"})
                continue
            existing[bw] = {"source": "added", "active": True}
            added.append(bw)
        if added:
            self.backend.insert(added)
        return added, refused

    def active(self) -> list[str]:
        return [p["prompt_bw"] for p in self.load() if p["active"]]

    def set_active(self, prompt_bw: str, active: bool) -> bool:
        return self.backend.set_active(prompt_bw, active)

    def remove(self, prompt_bw: str) -> bool:
        """Added words only. Raises PresetWord for a preset; False if not in the list."""
        word = next((p for p in self.load() if p["prompt_bw"] == prompt_bw), None)
        if word is None:
            return False
        if word["source"] == "preset":
            raise PresetWord(f"{prompt_bw} is a preset word: turn it off instead")
        return self.backend.delete(prompt_bw)
