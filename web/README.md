# cool-qul / web

Next.js app. For now one page: the **recording page**, which collects training data.

## Run

Copy `../.env.example` to `../.env` (shared with Python), start the Python server
(see `../ml/README.md`), then:

```powershell
cd web
npm install
npm run dev                       # http://localhost:3000
```

The browser only talks to this app. Its server routes write and serve the files and pass
everything else to Python:

| Route | |
|---|---|
| `POST /api/takes` | writes `RECORDS_DIR/<yyyy-mm>/<uuid>.wav`, asks Python to register it, deletes it again if Python refuses |
| `GET /api/files/<yyyy-mm>/<uuid>.wav` or `.npy` | reads a file from `RECORDS_DIR` (nothing else can be read) |
| `GET /api/recordings`, `GET /api/prompts/next` | passed to Python |
| `DELETE /api/recordings/<id>` | Python removes the row, then the `.wav` and `.npy` are deleted |

## How the recording page works

1. The server picks the next **prompt**: the one with the fewest saved takes, and for words of
   2+ syllables the speed to ask for (25% slow, 50% normal, 25% fast).
2. **Record** (or press Space). Recording stops by itself after 4 s.
3. Listen back. If you said it differently from the prompt (for example stopped on the last
   letter), tick the box and type what you said in Buckwalter.
4. **Save** (or Enter). The browser converts the take to 16 kHz mono WAV and uploads it; Next.js
   writes the `.wav`, and Python trims it, writes the spectrogram `.npy` and stores the row. The page reads the
   `.npy` and draws it (hover for time, band and value), with any warnings (asked normal,
   sounded fast; clipped).
5. **Next** (Enter), or **Delete this take** to remove its row and files. Older takes are listed below; click
   **Spectrogram** to draw one.

Microphone access needs `localhost` or HTTPS. Browser noise suppression and auto gain are turned
off on purpose: the model should learn from the raw sound.

| File | What |
|---|---|
| `app/page.tsx` | the recording page |
| `lib/wav.ts` | recorded audio to 16 kHz mono WAV |
| `lib/api.ts` | browser calls to this app's `/api` routes |
| `lib/server/config.ts` | reads the repo-root `.env`; `RECORDS_DIR`, file-path check |
| `app/api/...` | the server routes above |
| `lib/buckwalter.ts` | Buckwalter to Arabic, for showing typed labels |
| `lib/npy.ts` | reads a NumPy `.npy` file (float32, 2-D) |
| `components/Spectrogram.tsx` | draws a spectrogram on a canvas, a line every 40 ms |
