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
| `GET/POST /api/training`, `POST /api/training/stop`, `GET /api/runs`, `GET /api/runs/<id>`, `POST /api/runs/<id>/hear` | training and testing, passed to Python |
| `GET/POST/PATCH/DELETE /api/prompts`, `GET /api/prompts/check` | the word list, passed to Python |
| `DELETE /api/recordings/<id>` | Python removes the row, then the `.wav` and `.npy` are deleted |

## How the recording page works

The server picks the next **prompt** (the word with the fewest takes, and for 2+ syllables the
speed to ask for). Under the word, **"Target for this word"** opens the speed standard: how
long a word should take, by speed (`lib/session.ts`, `SECONDS_PER_SYLLABLE`, per short syllable)
and by the shape of each syllable (a long vowel counts 1.8, a closed syllable 1.3; the weights live
in `ml/src/cool_qul/labels.py`, `SHAPE_WEIGHT`).

**Session (karaoke)**, the default:

1. Set how many times to record (default 10) and the gap between readings (at least 2 s).
2. **Start session.** Bars move from right to left. Say the word when a bar's front reaches the
   marker line, then stay quiet until the next bar. Each bar is as long as the speed standard
   says the word should take, split into its syllables (*yaf · ʿa · lu*); the syllable under the
   marker lights up, karaoke style. The first bar arrives after 3 s.
3. The page cuts the recording into one take per bar: 0.5 s before the bar, and after it 40% of
   the bar (at least 0.5 s), never reaching into the next take.
4. Listen to the takes, untick any that went wrong, **Save**. Every take is saved with the same
   `recording_session` id.

**Single take**: Record (Space), listen, Save (Enter). Use it to redo one take, or when you said
it differently from the prompt (tick the box and type what you said in Buckwalter).

In both modes Next.js writes the `.wav`, and Python trims it, writes the spectrogram `.npy` and
stores the row. A quiet take (loudest point under 10%) gets a warning. Older takes are listed
below; **Spectrogram** draws one, with a line that follows playback.

## On a phone (same Wi-Fi)

Browsers only give a page the microphone on `https://` or `localhost`, so a phone needs https:

    npm run dev:phone

This makes (once) a small certificate authority for this PC and (each start) a certificate for
`localhost` and every current IPv4 address of the PC, then starts the dev server on the network
with https. It prints the address to open, e.g. `https://192.168.1.23:3000`.

Once per phone, install the certificate authority so the phone trusts it:

1. On the phone open `https://<PC address>:3000/cool-qul-ca.crt` (the first time Safari warns:
   Show Details > visit this website) and allow the download.
2. iPhone: Settings > Profile Downloaded > Install, then Settings > General > About >
   Certificate Trust Settings: turn on *cool-qul dev CA*.
   Android: Settings > Security > Encryption & credentials > Install a certificate > CA certificate.

Keys stay in `web/certificates/` (git-ignored). Windows Firewall must allow port 3000 on a
Private network, and `next.config.mjs` allows the private address ranges in development.

## Train & test page

`/train` has three parts:

- **Train:** set epochs and learning rate, press **Start training**. The Python server trains in the
  background on every saved take; a live chart shows the loss and the held-out error per epoch.
  About 15% of the takes (picked by record_id, the same ones every run) are never trained on: the
  held-out error on them is the real score. **Stop** ends after the current batch; the best model
  so far is kept.
- **Runs:** every training is kept in `ml/outputs/runs/<run_id>/` (`model.pt` + `run.json`), with
  its takes, words, epochs and best error. Pick which run the test uses.
- **Test:** choose the word you will say (or anything), press **Record**, and see what the model
  hears: Arabic, Buckwalter, syllables, how sure it is of each sound, and which sound it picked in
  every 40 ms slice under the spectrogram. Nothing is saved.

Training runs inside the Python server: restarting it (or `--reload` noticing a code change)
ends the training, and the run shows as *interrupted* with its best model so far.

## Settings page

`/settings` lists the words to record in tabs by number of syllables, with their syllables, target
length and number of takes. Each word is **Preset** (from `iqro.txt`) or **Added** (from this page).
Any word can be switched off: it keeps its recordings but is not offered on the Recording page.
Only added words can be removed. Add words in Buckwalter or Arabic, one per line: each line is
checked as you type before anything is saved. A clickable Buckwalter table helps with typing. The list lives in the MySQL `prompts` table, or in
`ml/prompts/iqro.txt` without MySQL.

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
| `components/PlayableSpectrogram.tsx` | spectrogram + player, with the moving playback line |
| `components/SessionRecorder.tsx` | karaoke session: settings, moving bars, slicing, review, save |
| `components/SpeedGuide.tsx` | the speed standard table |
| `lib/session.ts` | speed standard, session timing, slicing |
