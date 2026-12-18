# cool-qul

Detects spoken Arabic sounds (consonants, harakat, madd) for Iqro'-style reading practice.

**How it works:** [METHODOLOGY.md](METHODOLOGY.md): labels, recording protocol, features, the
CNN + CTC model, training, how it is measured, and results so far.

**Design and idea:** [docs/SAMPLING_AND_TRAINING.md](docs/SAMPLING_AND_TRAINING.md): the original
design (two heads, CTC from text alone), how recordings are sampled, and how the model is trained,
with diagrams.

| Folder | What | Status |
|---|---|---|
| `ml/` | Python: audio features, the CNN + CTC model, training, testing, storage | working |
| `web/` | Next.js app: recording, train & test, settings (word list); reading practice later | working |

## Screenshots

**Recording.** Karaoke session mode: the word, its Buckwalter label and syllables, the target length,
and how many times to record it. While a session runs, bars move toward the line and you say the
word as each one arrives.

![Recording page](docs/images/screenshot-recording.jpg)

**Train & test.** Start and stop training, keep every run, and test a word with the microphone.

![Train & test page](docs/images/screenshot-train-test.jpg)

**Settings.** The word list in tabs by syllable count, with preset and added words, an on/off
switch, and the take count for each word.

![Settings page, word list](docs/images/screenshot-settings-word-list.jpg)

## What the model sees

One of your own takes, *kataba* at normal speed. Top: the waveform, with the 120 ms margins kept
on each side in grey. Bottom: the spectrogram the model gets, 80 frames × 40 mel bands; the three
bright bursts are *ka*, *ta* and *ba*. A faint line marks every 40 ms, the size of one slice.

![Waveform and spectrogram of kataba](docs/images/spectrogram-kataba.png)

**The convolution step.** Conv 1 slides 32 small 3×3 filters over that spectrogram. At every
position the 9 numbers under the filter are multiplied by its 9 weights and added up, and ReLU
turns negatives into 0. Each filter gives one map, so the 32 maps below are the same take seen
through 32 different filters (the small square in each corner is the filter; red is negative,
blue is positive). These filters are untrained, picked at random; training changes them so that each
one picks out something useful.

![Conv 1 maps of kataba](docs/images/conv1-maps-kataba.png)

The same step with plain numbers, then max pooling, which keeps the biggest number in each 2×2
block:

![What a filter and a pool do to the numbers](docs/images/filter-and-pool.svg)

The step by step shapes, from the 80 × 40 input to 640 numbers per slice, are in
[docs/SAMPLING_AND_TRAINING.md](docs/SAMPLING_AND_TRAINING.md).

## Who does what

| Step | Where |
|---|---|
| Record, convert to 16 kHz WAV | browser (`web/`) |
| Write `RECORDS_DIR/<yyyy-mm>/<record_id>.wav` | Next.js server (`web/app/api/takes`) |
| Trim it in place, write the `.npy`, store the row | Python (`ml/`, `POST /api/recordings`) |
| Database (SQLite, MySQL, or plain files) | Python only; Next.js asks Python's API |
| Play `.wav`, draw `.npy` | browser, files served by Next.js (`web/app/api/files`) |
| Training and testing | Python, started from the Train & test page |

Both servers read the repo-root `.env` (copy `.env.example`), so they use the same `RECORDS_DIR`.

## Start recording

```powershell
copy .env.example .env

# terminal 1
cd ml
.venv\Scripts\Activate.ps1
uvicorn cool_qul.server:app --port 8000      # no --reload while training: a reload stops it

# terminal 2
cd web
npm run dev          # open http://localhost:3000
npm run dev:phone    # or: https on the Wi-Fi, for recording from a phone (see web/README.md)
```

First-time setup for each part: `ml/README.md` and `web/README.md`.
