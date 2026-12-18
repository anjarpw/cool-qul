"""Make a small fake dataset to check that the whole pipeline runs.

    python scripts/make_synthetic.py data/synthetic --count 300

Every sound gets its own made-up acoustic signature (a noise burst for a consonant,
a set of resonances for a vowel), so the model can learn it. This is NOT Arabic speech:
use it to test code, never to judge accuracy.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from cool_qul.audio import SAMPLE_RATE, save_audio
from cool_qul.labels import BOUNDARY, CONSONANT_SOUNDS, VOWEL_SOUNDS, text_to_sounds

WORDS = ["بَ", "بِ", "بُ", "فَ", "يَ", "هِمْ", "هُمْ", "مَا", "بَيْ", "رَبّ",
         "قَالَ", "قَالَتْ", "فِيهِمْ", "هُمَا", "فَعَلَ", "يَفْعَلُ", "يَعْمَلُ",
         "كَتَبَ", "جَلَسَ", "دَرَسَ", "سَمِعَ", "نَصَرَ", "ذَهَبَ", "إِنَّ"]
SPEEDS = {"slow": 1.8, "normal": 1.0, "fast": 0.65}


def signature(sound: str, rng: np.random.Generator):
    """Fixed made-up frequencies for one sound."""
    seed = sum(ord(c) for c in sound)
    r = np.random.default_rng(seed)
    if sound in VOWEL_SOUNDS:
        return sorted(r.uniform(300, 3200, 3))
    return r.uniform(1500, 7000)


def render(sounds: list[str], speed: float, rng: np.random.Generator) -> np.ndarray:
    parts = [np.zeros(int(0.12 * SAMPLE_RATE))]
    f0 = rng.uniform(100, 220)
    for s in sounds:
        if s == BOUNDARY:
            parts.append(np.zeros(int(0.03 * SAMPLE_RATE)))
        elif s in VOWEL_SOUNDS:
            ms = (300 if s in ("ā", "ī", "ū") else 150) * speed
            t = np.arange(int(SAMPLE_RATE * ms / 1000)) / SAMPLE_RATE
            wave = np.zeros_like(t)
            for h in range(1, int(7500 / f0)):
                a = sum(np.exp(-((h * f0 - F) / 150) ** 2) for F in signature(s, rng)) + 0.02
                wave += a * np.sin(2 * np.pi * h * f0 * t)
            parts.append(0.3 * wave / (np.abs(wave).max() + 1e-9) * np.hanning(len(t)) ** 0.3)
        elif s in CONSONANT_SOUNDS:
            ms = 45 * speed ** 0.5
            n = int(SAMPLE_RATE * ms / 1000)
            t = np.arange(n) / SAMPLE_RATE
            tone = np.sin(2 * np.pi * signature(s, rng) * t) + 0.5 * rng.normal(0, 1, n)
            parts.append(0.25 * tone / np.abs(tone).max() * np.hanning(n))
    parts.append(np.zeros(int(0.12 * SAMPLE_RATE)))
    audio = np.concatenate(parts)
    return audio * rng.uniform(0.5, 1.0) + rng.normal(0, 0.002, len(audio))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--count", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metadata.jsonl", "w", encoding="utf-8") as meta:
        for i in range(a.count):
            text = random.choice(WORDS)
            speed = random.choices(list(SPEEDS), weights=[1, 2, 1])[0]
            audio = render(text_to_sounds(text), SPEEDS[speed], rng)
            name = f"{i:05d}.wav"
            save_audio(out / name, torch.tensor(audio, dtype=torch.float32))
            meta.write(json.dumps({"audio": name, "text": text, "speaker": "synthetic",
                                   "speed": speed, "split": "val" if i % 10 == 0 else "train"},
                                  ensure_ascii=False) + "\n")
    print(f"wrote {a.count} recordings to {out}")


if __name__ == "__main__":
    main()
