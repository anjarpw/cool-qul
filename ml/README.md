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
`path_to_wav` (relative to `RECORDS_DIR`), `speed` (the speed asked for), `recording_session`
(shared by the takes cut from one karaoke session; empty for a single take) and `created_at`.
An older MySQL table needs the `ALTER TABLE` at the end of `db/schema.sql`.

| Endpoint | |
|---|---|
| `GET /api/training` | the training now (or last), and how many takes there are to train on |
| `POST /api/training` | `{epochs, lr}`: start training in a background thread (409 if one is running) |
| `POST /api/training/stop` | stop after the current batch; the best model so far is kept |
| `GET /api/runs`, `GET /api/runs/{run_id}` | every run (newest first); one run with its per-epoch history |
| `POST /api/runs/{run_id}/hear` | multipart `file` (.wav) and optional `expected` (Buckwalter): what that run's model hears |
| `GET /api/prompts/next` | next word to record, and the speed to ask for |
| `GET /api/prompts` | the word list, with sections and take counts |
| `GET /api/prompts/check?text=` | would this word be accepted (Buckwalter or Arabic) |
| `POST /api/prompts` | `{words: [...]}`: add; returns what was added and what was refused, with reasons |
| `PATCH /api/prompts` | `{prompt_bw, active}`: turn a word on or off (off = not offered for recording) |
| `DELETE /api/prompts` | `{prompt_bw}`: remove an **added** word (its recordings stay); presets get 409 |
| `POST /api/recordings` | `{record_id, path_to_wav, label, speed, recording_session}`: trim, `.npy`, row. 422 with a reason if the take is unusable; nothing is changed then |
| `GET /api/recordings?limit=20` | latest rows |
| `DELETE /api/recordings/{id}` | removes the row and returns it; the web app deletes the files |

Paths that would leave `RECORDS_DIR` are refused.

**SQLite (simplest):** set `SQLITE_PATH=ml/data/cool_qul.db` in `.env`. One file holds
everything; tables in `db/schema.sqlite.sql`, created on server start:

| Table | What |
|---|---|
| `prompts` | the words to record: `prompt_bw`, `section`, `source` (preset/added), `active` |
| `recordings` | one row per take: `record_id`, `label`, `path_to_wav`, `speed`, `recording_session`, `created_at` |
| `training_runs` | one row per training: status, epochs planned/done, learning rate, batch size, take and word counts, best held-out error and epoch, `model_path` |
| `training_epochs` | loss and held-out error of every epoch of every run |
| `training_run_takes` | which takes each run trained on (`train`) and held out (`val`) |

The audio (`.wav`), spectrograms (`.npy`) and weights (`ml/outputs/runs/<run_id>/model.pt`) stay
files; the database stores their paths. To move existing files into it:
`python -m cool_qul.import_sqlite` (shows what it would copy), then `--apply` (safe to run twice).
Back it up by copying the `.db` file while the server is stopped.

**MySQL:** fill in the `MYSQL_*` values in `.env` and start the server: it creates the database
and both tables from `db/schema.sql` if they are missing, and fills an empty `prompts` table from
`ml/prompts/iqro.txt`. With `MYSQL_HOST` empty, recordings go to `metadata.jsonl` and the word list
stays in `iqro.txt`.

| Table | What |
|---|---|
| `recordings` | one row per take: `record_id`, `label`, `path_to_wav`, `speed`, `recording_session`, `created_at` |
| `prompts` | the words to record: `prompt_bw`, `section`, `source` (preset/added), `active`, in order; edited on the web app's Settings page |

**Switching an existing file setup to MySQL:** set `MYSQL_*`, then
`python -m cool_qul.import_jsonl` (shows what it would copy) and
`python -m cool_qul.import_jsonl --apply` (copies the rows of `metadata.jsonl`; safe to run twice).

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
| `src/cool_qul/training.py` | training from the web app (background thread, run folders), testing a take |
| `src/cool_qul/sqlite_db.py` | SQLite storage: word list, takes, training runs |
| `src/cool_qul/import_sqlite.py` | copies iqro.txt, metadata.jsonl and run.json files into SQLite |
| `src/cool_qul/prompts.py` | the word list (MySQL `prompts` table or the file), checking new words |
| `src/cool_qul/import_jsonl.py` | copies `metadata.jsonl` rows into MySQL |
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
- measured speed uses the fixed standard (0.6 / 0.35 / 0.22 s per syllable); per-reader ranges later
