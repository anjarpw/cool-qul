# Datasets

Everything in this folder except this file is ignored by git.

One dataset = one folder:

```
data/recordings/
  metadata.jsonl
  00001.wav
  00002.wav
  ...
```

**Audio:** `.wav`, 16-bit PCM, mono, ideally 16 kHz (other rates are resampled). Each file is one
word or syllable, trimmed with about 120 ms of silence before and after.

**metadata.jsonl:** one JSON object per line.

```json
{"audio": "00001.wav", "text": "كَتَبَ", "speaker": "anjar", "speed": "normal", "speed_asked": "normal", "device": "phone", "split": "train"}
```

| Field | Required | Meaning |
|---|---|---|
| `audio` | yes | file name, relative to this folder |
| `text` | yes | fully diacritized Arabic of what was **actually said** (e.g. كَتَبْ if the reader stopped on the last letter) |
| `split` | yes | `train`, `val` or `test`. Keep whole roots, and if possible whole speakers, out of `train` |
| `speaker` | no | who read it |
| `speed` | no | measured: `slow`, `normal`, `fast` |
| `speed_asked` | no | what the recording page asked for |
| `device` | no | `phone`, `laptop`, ... |

The labels are not stored: they are made from `text` by `cool_qul.labels.text_to_sounds`,
so changing the sound list never means re-recording.

`data/synthetic/` can be generated with `python scripts/make_synthetic.py data/synthetic` to
test the code. It is not speech.
