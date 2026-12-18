"""Recordings, size categories, batching.

A dataset is a folder with .wav files and one metadata.jsonl, one line per recording:

    {"audio": "0042.wav", "text": "كَتَبَ", "speaker": "anjar", "speed": "normal",
     "speed_asked": "normal", "device": "phone", "split": "train"}

See data/README.md.
"""

import json
import random
import wave
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from .audio import augment, frame_count, load_audio, spec_augment, spectrogram
from .buckwalter import from_buckwalter
from .labels import text_to_labels

MAX_FRAMES = 425           # about 4.25 s: the longest take the recording page can produce


@dataclass
class Recording:
    audio_path: Path
    text: str              # fully diacritized Arabic, what was actually said
    speaker: str = ""
    speed: str = ""        # measured: slow / normal / fast (metadata only)
    split: str = "train"   # train / val / test
    record_id: str = ""

    @property
    def frames(self) -> int:
        with wave.open(str(self.audio_path), "rb") as w:
            n = round(w.getnframes() * 16_000 / w.getframerate())
        return frame_count(n)


def load_dataset(folder: str | Path) -> list[Recording]:
    """Two row formats are accepted:
        recording page: {"record_id", "label" (Buckwalter), "path_to_wav", "speed", "created_at"}
        hand-made:      {"audio", "text" (Arabic), "speaker", "speed", "split"}"""
    folder = Path(folder)
    recordings = []
    with open(folder / "metadata.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            m = json.loads(line)
            if "label" in m:
                audio, text = m["path_to_wav"], from_buckwalter(m["label"])
            else:
                audio, text = m["audio"], m["text"]
            recordings.append(Recording(folder / audio, text, m.get("speaker") or "",
                                        m.get("speed") or "", m.get("split") or "train"))
    return recordings


def category(frames: int) -> str:
    """A: up to 1 s, B: up to 2 s, C: up to 3 s, D: longer."""
    return "A" if frames <= 100 else "B" if frames <= 200 else "C" if frames <= 300 else "D"


def batching_with_shuffling(recordings, batch_size, handler_fn):
    """One epoch.

    Group by size category, shuffle inside each group, cut into batches,
    shuffle the order of all batches (A, B and C mixed), call handler_fn(batch) on each.
    Returns the handler's results.
    """
    groups: dict[str, list[Recording]] = {"A": [], "B": [], "C": [], "D": []}
    for r in recordings:
        if r.frames <= MAX_FRAMES:
            groups[category(r.frames)].append(r)

    batches = []
    for group in groups.values():
        random.shuffle(group)
        batches += [group[i:i + batch_size] for i in range(0, len(group), batch_size)]
    random.shuffle(batches)
    return [handler_fn(batch) for batch in batches]


def collate(batch: list[Recording], train: bool = True):
    """Recordings -> model input.

    Returns:
        x       [B, 1, frames, 40]  padded with 0 (silence) to the longest in the batch
        slices  [B]                 real number of 40 ms slices per recording
        labels  list of {"consonant": [...], "vowel": [...], "joint": [...]}
    """
    specs, labels = [], []
    for r in batch:
        audio = load_audio(r.audio_path)
        if train:
            audio = augment(audio)
        spec = spectrogram(audio)
        if train:
            spec = spec_augment(spec)
        specs.append(spec)
        labels.append(text_to_labels(r.text))
    frames = torch.tensor([s.shape[0] for s in specs])
    x = pad_sequence(specs, batch_first=True, padding_value=0.0)
    return x.unsqueeze(1), frames // 4, labels                  # 4 frames = one 40 ms slice
