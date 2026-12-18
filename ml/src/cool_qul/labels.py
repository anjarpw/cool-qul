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
    return text_to_sounds_with_arabic(text)[0]


def text_to_sounds_with_arabic(text: str) -> tuple[list[str], list[str]]:
    """Like text_to_sounds, plus for each sound the Arabic it came from, so syllables can be
    shown in Arabic. A consonant carries its letter and marks, a vowel carries "" (its mark is
    on the consonant) plus any lengthening letter. A shaddah letter is written twice, the way
    Iqro' teaches it: إِنَّ -> إِنْ + نَ."""
    out: list[str] = []
    src: list[str] = []

    def add(sound: str, arabic: str = "") -> None:
        out.append(sound)
        src.append(arabic)

    for w, word in enumerate(text.split()):
        if w > 0:
            add(BOUNDARY, " ")
        chars, i = list(word), 0
        while i < len(chars):
            ch = chars[i]
            i += 1
            marks = []
            while i < len(chars) and chars[i] in MARKS:
                marks.append(chars[i])
                i += 1
            has_vowel = any(m in VOWEL_MARKS or m in TANWIN for m in marks)
            plain = "".join(m for m in marks if m != SHADDA)

            # Alif: lengthens a fatha, carries a vowel at the start of a word, else silent
            if ch in ("ا", "ى"):
                if not has_vowel and out and out[-1] == "a":
                    out[-1] = "ā"
                    src[-1] += ch
                    continue
                if has_vowel:
                    add("ʔ", ch + plain)
                    _add_marks(out, src, marks)
                continue
            if ch == "آ":
                add("ʔ", ch)
                add("ā")
                continue
            if ch == "ٱ":                      # hamzat wasl: silent inside connected speech
                continue

            # ي and و with no mark after a matching short vowel make it long
            if ch in ("ي", "و") and not marks and out and out[-1] == ("i" if ch == "ي" else "u"):
                out[-1] = LONG[out[-1]]
                src[-1] += ch
                continue

            sound = LETTERS.get(ch)
            if sound is None:
                continue                       # punctuation, tatweel, unknown
            if SHADDA in marks:
                add(sound, ch + SUKUN)          # closes the syllable before
                add(GHUNNAH.get(sound, sound), ch + plain)
            else:
                add(sound, ch + plain)
            _add_marks(out, src, marks)
    return out, src


def _add_marks(out: list[str], src: list[str], marks: list[str]) -> None:
    for m in marks:
        if m in VOWEL_MARKS:
            out.append(VOWEL_MARKS[m])
            src.append("")
        elif m in TANWIN:
            out += [TANWIN[m], "n"]
            src += ["", ""]
        elif m == DAGGER_ALIF:
            if out and out[-1] == "a":
                out[-1] = "ā"
            else:
                out.append("ā")
                src.append("")


def sounds_to_labels(sounds: list[str]) -> dict[str, list[int]]:
    """One label list per head, as indices (no blanks, no timing)."""
    return {
        "consonant": [CONSONANTS.index(s) for s in sounds if s in CONSONANT_SOUNDS],
        "vowel": [VOWELS.index(s) for s in sounds if s in VOWEL_SOUNDS],
        "joint": [JOINT.index(s) for s in sounds],
    }


def text_to_labels(text: str) -> dict[str, list[int]]:
    return sounds_to_labels(text_to_sounds(text))


# ---------------------------------------------------------------------------
# Syllables
# ---------------------------------------------------------------------------

# How long each syllable shape takes, in short syllables (CV = 1). A long vowel is about two
# harakat; a closing consonant adds a little. Used for the karaoke bar and the speed check.
SHAPE_WEIGHT = {"CV": 1.0, "CVC": 1.3, "CVCC": 1.6, "CVV": 1.8, "CVVC": 2.1}
LONG_VOWELS = {"ā", "ī", "ū"}


def syllabify(sounds: list[str]) -> list[list[str]]:
    """Sounds -> syllables. A new syllable starts at every consonant that has a vowel right
    after it; other consonants close the syllable before them. Word boundaries are dropped.

        y a f ʕ a l u  ->  [y a f] [ʕ a] [l u]
        r a b b        ->  [r a b b]
        q ā l a t      ->  [q ā] [l a t]
    """
    s = [x for x in sounds if x != BOUNDARY]
    out: list[list[str]] = []
    for i, x in enumerate(s):
        starts = x not in VOWEL_SOUNDS and i + 1 < len(s) and s[i + 1] in VOWEL_SOUNDS
        if starts or not out:
            out.append([x])
        else:
            out[-1].append(x)
    return out


def syllable_shape(syllable: list[str]) -> str:
    """C for a consonant, V for a short vowel, VV for a long one: [q ā] -> CVV."""
    return "".join("VV" if x in LONG_VOWELS else "V" if x in VOWEL_SOUNDS else "C" for x in syllable)


def syllable_units(syllables: list[list[str]]) -> float:
    """Length of a word in short syllables, e.g. yaf·ʕa·lu = 1.3 + 1 + 1 = 3.3."""
    return round(sum(SHAPE_WEIGHT.get(syllable_shape(s), 1.0) for s in syllables), 2)


DISPLAY = {"ʔ": "'", "ʕ": "ʿ", "ñ": "n", "ṃ": "m"}


def syllable_text(syllable: list[str]) -> str:
    """Readable Latin for one syllable: [ʔ i n] -> 'in, [ñ a] -> na."""
    return "".join(DISPLAY.get(x, x) for x in syllable)


# Letters that never connect to the letter after them (and hamza, which connects to neither side).
NON_JOINING_AFTER = set("اأإآٱدذرزوؤةء")
ZWJ = "\u200d"     # zero-width joiner: keeps a letter in its connected form across a cut


def _join_arabic(chunks: list[str]) -> str:
    """Join a syllable's Arabic. Both halves of a shaddah inside one syllable (رَبّ) become one
    letter with shaddah again instead of "بْ" + "ب"."""
    out: list[str] = []
    for c in chunks:
        if out and out[-1].endswith(SUKUN) and c and out[-1][0] == c[0] and len(out[-1]) == 2:
            out[-1] = c[0] + SHADDA + c[1:]
        else:
            out.append(c)
    return "".join(out)


def syllable_parts(text: str) -> list[dict]:
    """Diacritized Arabic -> one dict per syllable:
        {"sounds": [...], "text": "yaf", "arabic": "يَفْ", "shape": "CVC", "weight": 1.3}
    The Arabic pieces keep their joined letter forms (zero-width joiners at each cut)."""
    sounds, src = text_to_sounds_with_arabic(text)
    pairs = [(x, a) for x, a in zip(sounds, src) if x != BOUNDARY]
    groups: list[list[tuple[str, str]]] = []
    for i, (x, a) in enumerate(pairs):
        starts = x not in VOWEL_SOUNDS and i + 1 < len(pairs) and pairs[i + 1][0] in VOWEL_SOUNDS
        if starts or not groups:
            groups.append([(x, a)])
        else:
            groups[-1].append((x, a))

    parts = []
    for g in groups:
        syl = [x for x, _ in g]
        shape = syllable_shape(syl)
        parts.append({"sounds": syl, "text": syllable_text(syl), "arabic": _join_arabic([a for _, a in g]),
                      "shape": shape, "weight": SHAPE_WEIGHT.get(shape, 1.0)})

    for a, b in zip(parts, parts[1:]):
        letters = [ch for ch in a["arabic"] if ch not in MARKS]
        if letters and letters[-1] not in NON_JOINING_AFTER:
            a["arabic"] += ZWJ
            b["arabic"] = ZWJ + b["arabic"]
    return parts


# ---------------------------------------------------------------------------
# Sounds -> Arabic, for showing what the model heard
# ---------------------------------------------------------------------------

SOUND_LETTER = {
    "ʔ": "ء", "b": "ب", "t": "ت", "θ": "ث", "j": "ج", "ḥ": "ح", "x": "خ", "d": "د", "ð": "ذ",
    "r": "ر", "z": "ز", "s": "س", "š": "ش", "ṣ": "ص", "ḍ": "ض", "ṭ": "ط", "ẓ": "ظ", "ʕ": "ع",
    "ġ": "غ", "f": "ف", "q": "ق", "k": "ك", "l": "ل", "m": "م", "n": "ن", "h": "ه", "w": "و",
    "y": "ي", "ñ": "ن", "ṃ": "م",
}
VOWEL_MARK = {"a": "\u064e", "i": "\u0650", "u": "\u064f",
              "ā": "\u064e\u0627", "ī": "\u0650\u064a", "ū": "\u064f\u0648"}
GHUNNAH_OF = {"ñ": "n", "ṃ": "m"}


def sounds_to_arabic(sounds: list[str]) -> str:
    """The model's sounds written as vowelled Arabic: [y a k t u b u] -> يَكْتُبُ.
    A doubled consonant (or n + ñ, m + ṃ) becomes a shaddah; a consonant with no vowel after
    it gets a sukun, except at the end of a word. Hamza at the start of a word sits on alif."""
    out, i, start = [], 0, True
    while i < len(sounds):
        s = sounds[i]
        if s == BOUNDARY:
            out.append(" ")
            start = True
        elif s in VOWEL_MARK:                              # a vowel with no consonant: carry it on alif
            out.append("\u0627" + VOWEL_MARK[s])
            start = False
        elif s in SOUND_LETTER:
            letter = SOUND_LETTER[s]
            if s == "ʔ" and start:
                nxt = sounds[i + 1] if i + 1 < len(sounds) else ""
                letter = "\u0625" if nxt in ("i", "ī") else "\u0623"
            nxt = sounds[i + 1] if i + 1 < len(sounds) else None
            doubled = nxt is not None and (nxt == s or GHUNNAH_OF.get(nxt) == s)
            if doubled:
                letter += "\u0651"
                i += 1
                nxt = sounds[i + 1] if i + 1 < len(sounds) else None
            if nxt in VOWEL_MARK:
                out.append(letter + VOWEL_MARK[nxt])
                i += 1
            elif nxt is None or nxt == BOUNDARY:
                out.append(letter)
            else:
                out.append(letter + ("" if doubled else SUKUN))
            start = False
        i += 1
    return "".join(out)
