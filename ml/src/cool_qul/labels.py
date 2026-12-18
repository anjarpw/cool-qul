"""Sound labels and the text -> sounds rules.

The model never sees letters. Diacritized text is turned into a list of sounds by rule,
and each output head gets its own label list made from those sounds.
"""

BLANK = 0
BOUNDARY = "|"          # end of a word

# 28 consonants incl. hamza, plus the two ghunnah sounds (held nasal of نّ and مّ)
CONSONANT_SOUNDS = ["ʔ", "b", "t", "θ", "j", "ḥ", "x", "d", "ð", "r", "z", "s", "š", "ṣ",
                    "ḍ", "ṭ", "ẓ", "ʕ", "ġ", "f", "q", "k", "l", "m", "n", "h", "w", "y",
                    "ñ", "ṃ"]
VOWEL_SOUNDS = ["a", "i", "u", "ā", "ī", "ū"]

# Index 0 is always the CTC blank.
CONSONANTS = ["_"] + CONSONANT_SOUNDS                        # 31
VOWELS = ["_"] + VOWEL_SOUNDS                                # 7
JOINT = ["_"] + CONSONANT_SOUNDS + VOWEL_SOUNDS + [BOUNDARY]  # 38

HEADS = {"consonant": CONSONANTS, "vowel": VOWELS, "joint": JOINT}

# ---------------------------------------------------------------------------
# Arabic text -> sounds
# ---------------------------------------------------------------------------

LETTERS = {
    "ء": "ʔ", "أ": "ʔ", "إ": "ʔ", "ؤ": "ʔ", "ئ": "ʔ",
    "ب": "b", "ت": "t", "ث": "θ", "ج": "j", "ح": "ḥ", "خ": "x", "د": "d", "ذ": "ð",
    "ر": "r", "ز": "z", "س": "s", "ش": "š", "ص": "ṣ", "ض": "ḍ", "ط": "ṭ", "ظ": "ẓ",
    "ع": "ʕ", "غ": "ġ", "ف": "f", "ق": "q", "ك": "k", "ل": "l", "م": "m", "ن": "n",
    "ه": "h", "و": "w", "ي": "y", "ة": "t",
}
FATHA, KASRA, DAMMA = "\u064e", "\u0650", "\u064f"
FATHATAN, KASRATAN, DAMMATAN = "\u064b", "\u064d", "\u064c"
SUKUN, SHADDA, DAGGER_ALIF = "\u0652", "\u0651", "\u0670"
VOWEL_MARKS = {FATHA: "a", KASRA: "i", DAMMA: "u"}
TANWIN = {FATHATAN: "a", KASRATAN: "i", DAMMATAN: "u"}
MARKS = set(VOWEL_MARKS) | set(TANWIN) | {SUKUN, SHADDA, DAGGER_ALIF}
GHUNNAH = {"n": "ñ", "m": "ṃ"}
LONG = {"a": "ā", "i": "ī", "u": "ū"}


def text_to_sounds(text: str) -> list[str]:
    """Fully diacritized Arabic -> sounds, with "|" between words.

        كَتَبَ    -> k a t a b a
        قَالَتْ   -> q ā l a t
        فِيهِمْ   -> f ī h i m
        رَبّ      -> r a b b
        إِنَّ      -> ʔ i n ñ a      (ghunnah)

    Covered: harakat, sukun, shaddah, tanwin, long vowels with ا ى ي و, dagger alif,
    hamza seats, ta marbuta.
    Not yet: hamzat wasl in connected speech, sun letters, idgham, iqlab, waqf.
    Those join words, so they are applied when sentences are added (stage 2).
    """
    out: list[str] = []
    for w, word in enumerate(text.split()):
        if w > 0:
            out.append(BOUNDARY)
        chars, i = list(word), 0
        while i < len(chars):
            ch = chars[i]
            i += 1
            marks = []
            while i < len(chars) and chars[i] in MARKS:
                marks.append(chars[i])
                i += 1
            has_vowel = any(m in VOWEL_MARKS or m in TANWIN for m in marks)

            # Alif: lengthens a fatha, carries a vowel at the start of a word, else silent
            if ch in ("ا", "ى"):
                if not has_vowel and out and out[-1] == "a":
                    out[-1] = "ā"
                    continue
                if has_vowel:
                    out.append("ʔ")
                    _add_marks(out, marks)
                continue
            if ch == "آ":
                out += ["ʔ", "ā"]
                continue
            if ch == "ٱ":                      # hamzat wasl: silent inside connected speech
                continue

            # ي and و with no mark after a matching short vowel make it long
            if ch in ("ي", "و") and not marks and out and out[-1] == ("i" if ch == "ي" else "u"):
                out[-1] = LONG[out[-1]]
                continue

            sound = LETTERS.get(ch)
            if sound is None:
                continue                       # punctuation, tatweel, unknown
            out.append(sound)
            if SHADDA in marks:
                out.append(GHUNNAH.get(sound, sound))
            _add_marks(out, marks)
    return out


def _add_marks(out: list[str], marks: list[str]) -> None:
    for m in marks:
        if m in VOWEL_MARKS:
            out.append(VOWEL_MARKS[m])
        elif m in TANWIN:
            out += [TANWIN[m], "n"]
        elif m == DAGGER_ALIF:
            if out and out[-1] == "a":
                out[-1] = "ā"
            else:
                out.append("ā")


def sounds_to_labels(sounds: list[str]) -> dict[str, list[int]]:
    """One label list per head, as indices (no blanks, no timing)."""
    return {
        "consonant": [CONSONANTS.index(s) for s in sounds if s in CONSONANT_SOUNDS],
        "vowel": [VOWELS.index(s) for s in sounds if s in VOWEL_SOUNDS],
        "joint": [JOINT.index(s) for s in sounds],
    }


def text_to_labels(text: str) -> dict[str, list[int]]:
    return sounds_to_labels(text_to_sounds(text))
