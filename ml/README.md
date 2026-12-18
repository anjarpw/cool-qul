# cool-qul / ml

Python side of cool-qul: turns recordings into spectrograms, trains a small CNN with CTC heads
to detect Arabic sounds, and draws what the model sees.

## Setup (Windows, PowerShell)

```powershell
cd ml
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev,server]"
pytest
```

On macOS or Linux, activate with `source .venv/bin/activate`. Python 3.10 or newer.

## Recording server

Registers takes that the web app saved: trims each `.wav` in place, writes its spectrogram
`.npy` next to it and stores the row. It is the only program that talks to the database.

```powershell
uvicorn cool_qul.server:app --reload --port 8000
```

Settings come from the repo-root `.env` (copy `../.env.example`). `RECORDS_DIR` is shared with
the web app; relative paths are relative to the repo root.

```
ml/data/records/                (RECORDS_DIR)
  metadata.jsonl                one row per take (when MySQL is not configured)
  2026-12/<record_id>.wav       written by the web app, trimmed here
  2026-12/<record_id>.npy       spectrogram, float32 [frames x 40]
```

Each row: `record_id`, `label` (what was said, in **Buckwalter**, e.g. `yafoEalu`),
`path_to_wav` (relative to `RECORDS_DIR`), `speed` (the speed asked for) and `created_at`.

| Endpoint | |
|---|---|
| `GET /api/prompts/next` | next word to record, and the speed to ask for |
| `POST /api/recordings` | `{record_id, path_to_wav, label, speed}`: trim, `.npy`, row. 422 with a reason if the take is unusable; nothing is changed then |
| `GET /api/recordings?limit=20` | latest rows |
| `DELETE /api/recordings/{id}` | removes the row and returns it; the web app deletes the files |

Paths that would leave `RECORDS_DIR` are refused.

**MySQL:** create the table with `mysql -u root -p < db/schema.sql` and fill in the `MYSQL_*`
values in `.env`. With `MYSQL_HOST` empty, rows go to `metadata.jsonl`.

Prompts come from `ml/prompts/iqro.txt` (`PROMPTS_FILE`), one Buckwalter word per line.

Train on what you recorded (JSONL mode): `python -m cool_qul.train data/records`.

## Try it

```powershell
python scripts/make_synthetic.py data/synthetic --count 300     # fake data, to test the code
python -m cool_qul.train data/synthetic --epochs 5 --out outputs/smoke
python -m cool_qul.visualize data/synthetic/00001.wav           # waveform + spectrogram PNG
python -m cool_qul.visualize data/synthetic/00001.wav --conv1 --weights outputs/smoke/best.pt
```

## Layout

| File | What it does |
|---|---|
| `src/cool_qul/labels.py` | the 31 consonant / 7 vowel / 38 joint labels, and diacritized text -> sounds |
| `src/cool_qul/buckwalter.py` | Arabic <-> Buckwalter, exact and reversible |
| `src/cool_qul/storage.py` | registering a take: path check, trim in place, `.npy`, the row (MySQL or JSONL) |
| `src/cool_qul/config.py` | reads the repo-root `.env`, resolves `RECORDS_DIR` |
| `src/cool_qul/server.py` | FastAPI: prompts, register, list, delete row |
| `db/schema.sql` | MySQL tables (`utf8mb4_bin`, so diacritics are never ignored) |
| `prompts/iqro.txt` | words to record, in Buckwalter |
| `src/cool_qul/audio.py` | load .wav, spectrogram (25 ms windows, 10 ms step, 40 mel bands), augmentation |
| `src/cool_qul/data.py` | dataset loading, size categories A/B/C, `batching_with_shuffling`, `collate` |
| `src/cool_qul/model.py` | `conv_block`, `flatten_per_slice`, `slice_network`, `SoundModel` |
| `src/cool_qul/ctc.py` | `ctc_loss` written out, `batch_loss`, greedy decoding, edit distance |
| `src/cool_qul/train.py` | training loop: forward, loss, backward, clip, Adam; validation; CLI |
| `src/cool_qul/visualize.py` | waveform + spectrogram picture, optional conv 1 maps |
| `scripts/make_synthetic.py` | fake dataset to check the pipeline runs |
| `data/README.md` | dataset format (`metadata.jsonl`) |

## Model

```
[B, 1, frames, 40]
  conv 32  + ReLU + pool (2,2)    20 ms per column
  conv 64  + ReLU + pool (2,2)    40 ms per column
  conv 128 + ReLU + pool (1,2)    40 ms, 5 rows
  flatten each 40 ms slice        640 numbers
  hidden 1: 256, 5 neighbouring slices
  hidden 2: 256, 5 slices, 2 apart
  heads: consonant 31, vowel 7, joint 38   (CTC loss on each, added)
```

About 1.26 million weights.

## Not done yet

- `text_to_sounds` handles single words; rules across words (hamzat wasl, sun letters,
  idgham, iqlab, waqf) come with stage 2 (sentences)
- speed augmentation
- ONNX export for the web app
- loading training data straight from MySQL (JSONL mode works now)
- speed thresholds are fixed (2.2 and 4 syllables per second); per-reader ranges later
