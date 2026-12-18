# cool-qul

Detects spoken Arabic sounds (consonants, harakat, madd) for Iqro'-style reading practice.

| Folder | What | Status |
|---|---|---|
| `ml/` | Python: audio features, the CNN + CTC model, training, visualizer | started |
| `web/` | Next.js app: recording page now; reading practice and the exported model later | started |

## Who does what

| Step | Where |
|---|---|
| Record, convert to 16 kHz WAV | browser (`web/`) |
| Write `RECORDS_DIR/<yyyy-mm>/<record_id>.wav` | Next.js server (`web/app/api/takes`) |
| Trim it in place, write the `.npy`, store the row | Python (`ml/`, `POST /api/recordings`) |
| Database (MySQL or `metadata.jsonl`) | Python only; Next.js asks Python's API |
| Play `.wav`, draw `.npy` | browser, files served by Next.js (`web/app/api/files`) |
| Training | Python |

Both servers read the repo-root `.env` (copy `.env.example`), so they use the same `RECORDS_DIR`.

## Start recording

```powershell
copy .env.example .env

# terminal 1
cd ml
.venv\Scripts\Activate.ps1
uvicorn cool_qul.server:app --reload --port 8000

# terminal 2
cd web
npm run dev          # open http://localhost:3000
```

First-time setup for each part: `ml/README.md` and `web/README.md`.
