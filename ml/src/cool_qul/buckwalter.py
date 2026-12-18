"""Buckwalter transliteration: exact, reversible, plain ASCII.

    to_buckwalter("كَتَبَ")       -> "kataba"
    from_buckwalter("yafoEalu")  -> "يَفْعَلُ"

One ASCII character per Arabic letter or mark, so labels can be typed on any keyboard
and stored without collation problems.
"""

AR_TO_BW = {
    "\u0621": "'",  # ء hamza
    "\u0622": "|",  # آ
    "\u0623": ">",  # أ
    "\u0624": "&",  # ؤ
    "\u0625": "<",  # إ
    "\u0626": "}",  # ئ
    "\u0627": "A",  # ا
    "\u0628": "b",  # ب
    "\u0629": "p",  # ة
    "\u062a": "t",  # ت
    "\u062b": "v",  # ث
    "\u062c": "j",  # ج
    "\u062d": "H",  # ح
    "\u062e": "x",  # خ
    "\u062f": "d",  # د
    "\u0630": "*",  # ذ
    "\u0631": "r",  # ر
    "\u0632": "z",  # ز
    "\u0633": "s",  # س
    "\u0634": "$",  # ش
    "\u0635": "S",  # ص
    "\u0636": "D",  # ض
    "\u0637": "T",  # ط
    "\u0638": "Z",  # ظ
    "\u0639": "E",  # ع
    "\u063a": "g",  # غ
    "\u0640": "_",  # ـ tatweel
    "\u0641": "f",  # ف
    "\u0642": "q",  # ق
    "\u0643": "k",  # ك
    "\u0644": "l",  # ل
    "\u0645": "m",  # م
    "\u0646": "n",  # ن
    "\u0647": "h",  # ه
    "\u0648": "w",  # و
    "\u0649": "Y",  # ى
    "\u064a": "y",  # ي
    "\u064b": "F",  # fathatan
    "\u064c": "N",  # dammatan
    "\u064d": "K",  # kasratan
    "\u064e": "a",  # fatha
    "\u064f": "u",  # damma
    "\u0650": "i",  # kasra
    "\u0651": "~",  # shadda
    "\u0652": "o",  # sukun
    "\u0670": "`",  # dagger alif
    "\u0671": "{",  # alif wasla
}
BW_TO_AR = {v: k for k, v in AR_TO_BW.items()}


VOWELS_BW = set("aiuFNK")


def to_buckwalter(arabic: str) -> str:
    """Arabic -> Buckwalter. Spaces are kept; anything unknown raises an error.
    Shaddah is always written before the vowel ("<in~a"), whichever order the
    Arabic text stored them in (Unicode normalization puts the vowel first)."""
    out: list[str] = []
    for ch in arabic:
        if ch == " ":
            out.append(" ")
        elif ch in AR_TO_BW:
            bw = AR_TO_BW[ch]
            if bw == "~" and out and out[-1] in VOWELS_BW:
                out.insert(len(out) - 1, "~")
            else:
                out.append(bw)
        else:
            raise ValueError(f"no Buckwalter character for {ch!r} (U+{ord(ch):04X})")
    return "".join(out)


def from_buckwalter(bw: str) -> str:
    """Buckwalter -> Arabic. Spaces are kept; anything unknown raises an error."""
    out = []
    for ch in bw:
        if ch == " ":
            out.append(" ")
        elif ch in BW_TO_AR:
            out.append(BW_TO_AR[ch])
        else:
            raise ValueError(f"{ch!r} is not a Buckwalter character")
    return "".join(out)


def is_buckwalter(text: str) -> bool:
    return all(ch == " " or ch in BW_TO_AR for ch in text)
