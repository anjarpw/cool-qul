# Methodology

How cool-qul learns to hear Arabic reading, Iqro' style: which sounds a reader said (consonants,
harakat, madd, shaddah, ghunnah), and how they group into syllables. This document covers the
whole path: what is recorded, how it is labelled, how audio becomes model input, the model,
how it is trained and measured, and how a new take is tested.

The original design notes, with the idea, the sampling and the training plan, are in
[docs/SAMPLING_AND_TRAINING.md](docs/SAMPLING_AND_TRAINING.md) (with diagrams).

Contents

1. [The task](#1-the-task)
2. [The pipeline at a glance](#2-the-pipeline-at-a-glance)
3. [Labels: from Arabic text to sounds](#3-labels-from-arabic-text-to-sounds)
4. [Recording protocol](#4-recording-protocol)
5. [Cleaning a take](#5-cleaning-a-take)
6. [Features: the spectrogram](#6-features-the-spectrogram)
7. [The model](#7-the-model)
8. [The loss: CTC](#8-the-loss-ctc)
9. [Training](#9-training)
10. [Measuring: held-out error](#10-measuring-held-out-error)
11. [Testing a new take](#11-testing-a-new-take)
12. [Results so far](#12-results-so-far)
13. [Storage](#13-storage)
14. [Limits and next steps](#14-limits-and-next-steps)

---

## 1. The task

The reader says one word or syllable from an Iqro'-style list: single syllables (بَ ، بِ ، بُ),
closed syllables (هِمْ), long vowels (مَا), shaddah (رَبّ ، إِنَّ), and words of two or three syllables
(قَالَ ، يَفْعَلُ ، كَتَبَ). The model must say **which sounds it heard, in order**, for example
`k a t a b a`. The syllables (`ka · ta · ba`) and the Arabic (كَتَبَ) are worked out from those sounds.

What the model is **not** told: where each sound starts and ends. A take is labelled only with
the word that was said. Learning *when* each sound happens is part of the job (section 8).

## 2. The pipeline at a glance

```mermaid
flowchart LR
    A["Browser<br/>record, resample to 16 kHz,<br/>encode WAV"] --> B["Next.js server<br/>save RECORDS_DIR/yyyy-mm/id.wav"]
    B --> C["Python<br/>trim, spectrogram .npy,<br/>database row"]
    C --> D["Python training<br/>CNN + CTC, best epoch kept<br/>runs/id/model.pt"]
    D --> E["Test page<br/>say a word, see what<br/>the model hears"]
```

| Step | Where | Output |
|---|---|---|
| Record and resample | browser (`web/`) | 16 kHz mono 16-bit WAV |
| Save the take | Next.js (`web/app/api/takes`) | `RECORDS_DIR/<yyyy-mm>/<record_id>.wav` |
| Clean, features, row | Python (`ml/`, `storage.py`) | trimmed `.wav`, `.npy`, a `recordings` row |
| Train | Python (`train.py`, `training.py`) | `ml/outputs/runs/<run_id>/model.pt` and its history |
| Test | Python (`training.Predictor`) via the Train & test page | sounds, syllables, confidences |

## 3. Labels: from Arabic text to sounds

### Writing the label

Every take is labelled with the word in **Buckwalter** transliteration, one Latin character per
Arabic letter or mark, so it is exact, reversible and safe to store and type:
`yafoEalu` = يَفْعَلُ. Upper and lower case are different letters (`s` س, `S` ص), so the database
compares text byte by byte. Words must be fully vowelled: every letter carries a haraka, sukun or
shaddah, except the last letter, which is read with sukun at a stop (waqf).

### Text to sounds (`labels.py`)

| Arabic | Becomes | Example |
|---|---|---|
| letter + fatha / kasra / damma | consonant + `a` / `i` / `u` | بَ → `b a` |
| letter + sukun, or the last letter | consonant alone | هِمْ → `h i m` |
| fatha + alif, kasra + ya, damma + waw | long vowel `ā` / `ī` / `ū` (madd) | مَا → `m ā` |
| shaddah | the consonant twice | رَبّ → `r a b b` |
| shaddah on ن or م | the consonant, then its held nasal (ghunnah) `ñ` / `ṃ` | إِنَّ → `ʔ i n ñ a` |
| hamza in any form | `ʔ` | أَلَمَ → `ʔ a l a m a` |

That gives **30 consonant sounds** (28 letters with hamza, plus the two ghunnah sounds) and
**6 vowel sounds** (`a i u ā ī ū`), plus `|` for a word boundary in multi-word prompts.

### Syllables

A new syllable starts at every consonant that has a vowel right after it; other consonants close
the syllable before them. Each syllable has a shape and a weight, its length in short syllables:

| Shape | Example | Weight |
|---|---|---|
| CV | ba | 1.0 |
| CVC | him | 1.3 |
| CVCC | rabb | 1.6 |
| CVV | mā | 1.8 |
| CVVC | qāl | 2.1 |

A word's **units** are the sum of its weights: `yaf · ʿa · lu` = 1.3 + 1.0 + 1.0 = 3.3. Units set
how long a reading should take (section 4) and how its speed is judged.

## 4. Recording protocol

### Speed standard

Readers are asked for a speed, and the speed is defined in seconds per short syllable:

| Speed | Seconds per short syllable (CV) |
|---|---|
| slow | 0.60 |
| normal | 0.35 |
| fast | 0.22 |

Time allowed for one reading (the karaoke bar):
`bar = min(3 s, units × seconds per syllable + 0.3 s breath)`, rounded to 0.1 s. A single
syllable is said once clearly with no speed asked: `units × 0.5 s + 0.3 s`. After trimming, Python
measures the real speed from the speech length and compares it with what was asked
(slow above 0.475 s per unit, fast below 0.285 s, normal in between).

### Session mode (karaoke)

The reader records one word n times (default 10) in **one continuous recording**:

- a 3 s lead-in, then n bars with a gap of at least 2 s between them;
- the bar is split into the word's syllables, each as wide as its weight, and moves towards a
  marker; the reader starts when it arrives (romanized or Arabic lane);
- afterwards the browser cuts the recording into n takes: **0.5 s before** each bar, and after it
  **40% of the bar, at least 0.5 s**, capped so a take never reaches into the next one.

Slicing generously and trimming later (section 5) means a late start or a slow ending is not cut
off.

### Level checks

A live meter shows the input level while recording. A take whose loudest point is under 1% is
refused ("nothing was heard"); under 10% it is kept with a "quiet" warning; more than 0.1% of
samples at full scale gives a "clipped" warning. The browser's echo cancellation, noise
suppression and automatic gain are **off**, so the model learns from the raw sound it will meet
later.

## 5. Cleaning a take

Python trims every take in place (`audio.trim`) so that all takes start and end the same way:

1. Loudness = RMS per 10 ms frame. Background = the quietest 10% of frames.
2. A frame is sound when it is above **both** 2.5 × background **and** 8% of the loudest frame.
3. Sound frames closer than **250 ms** are joined into one piece, so a slow reading with pauses
   between syllables stays whole.
4. Pieces shorter than **80 ms** are dropped when a longer piece exists: those are clicks (the key
   or mouse that started or stopped recording), not syllables, which last well over 80 ms.
5. Keep **120 ms** of silence before and after. Takes longer than **4.25 s** after trimming are
   refused.

## 6. Features: the spectrogram

Each trimmed take becomes a **log-mel spectrogram** (`audio.spectrogram`), saved as `.npy`:

| Setting | Value |
|---|---|
| Sample rate | 16 kHz |
| Window | 25 ms (400 samples), Hann |
| Hop | **10 ms** (160 samples): one column per 10 ms |
| FFT size | 512 → 257 frequencies |
| Mel bands | **40**, 60–7600 Hz |
| Scale | log(power + 1e-6) |
| Normalization | the silent margin is subtracted (silence → 0), then divided by the spread |

A take of n samples gives `(n − 400) // 160 + 1` columns of 40 numbers. Because silence is 0,
padding a batch with zeros means "more silence", not noise.

## 7. The model

A small convolutional network that gives an answer **for every 40 ms slice** of the take
(`model.py`). About **1.26 million weights, 5 MB** in float32.

```
input            [1 × frames × 40]                      one column per 10 ms
conv 3×3, 32  + ReLU + max-pool (2,2)  → 20 ms per column, 20 mel rows
conv 3×3, 64  + ReLU + max-pool (2,2)  → 40 ms per column, 10 rows
conv 3×3, 128 + ReLU + max-pool (1,2)  → 40 ms per column,  5 rows
flatten each slice                     → 128 × 5 = 640 numbers per 40 ms slice
time-conv 256, kernel 5               → each slice looks at 5 neighbouring slices
time-conv 256, kernel 5, dilation 2   → 5 slices, 2 apart
three heads, each its own softmax per slice:
    consonant  31  (blank + 30 consonants)
    vowel       7  (blank + 6 vowels)
    joint      38  (blank + 30 consonants + 6 vowels + word boundary)
```

- **Why 40 ms slices.** The shortest sounds (a stop like ب or a short vowel) last 40–80 ms, so a
  40 ms slice is fine enough to separate them while keeping the sequence short.
- **Context.** Counting every layer, one slice's answer depends on about **630 ms** of audio around
  it (measured). That is what lets it tell a long ā (several slices) from a short a, or hear a
  doubled consonant in a shaddah.
- **Variable length.** Nothing in the model has a fixed length: a 0.4 s take gives about 10
  slices, a 3 s take about 75. No resizing or padding to a fixed size is needed.
- **Three heads.** The joint head gives the full sequence used for testing. The consonant and
  vowel heads each learn one half of the problem; training all three together helps the shared
  layers learn both "which letter" and "which haraka".

The diagrams below come from the design notes ([docs/SAMPLING_AND_TRAINING.md](docs/SAMPLING_AND_TRAINING.md)).
The first shows the consonant and vowel heads; the joint head sits next to them on the same 256
numbers per slice.

![Two heads share one network, and pairing makes syllables](docs/images/two-heads-overview.svg)

How the shapes change layer by layer, for one take of 122 frames:

![kataba through the model: the shape after each layer](docs/images/layer-by-layer.svg)

## 8. The loss: CTC

The label says *what* was said (`k a t a b a`), not *when*. **CTC** (Connectionist Temporal
Classification) handles that:

- Each slice can output a sound or **blank** ("nothing new here").
- Reading the slices in order, repeats are merged and blanks dropped:
  `_ k k _ a a _ t _ a _ b b a _` → `k a t a b a`.
- The CTC loss adds up the probability of **every** slice-by-slice path that collapses to the
  correct label, and training makes that total more likely. The model finds the timing itself.
- A doubled sound (shaddah `b b`) needs a blank or another sound between the two `b`s; otherwise
  they merge into one.

The loss of a take is the sum of the three heads' CTC losses; a batch's loss is the average over
its takes (`ctc.batch_loss`, PyTorch's `ctc_loss`). A written-out CTC (`ctc.ctc_loss`) is kept for
learning and is tested against the built-in one.

## 9. Training

`train.py` (`train_recordings`), started from the Train & test page or the command line.

| Setting | Value | Why |
|---|---|---|
| Held-out takes | ~15%, chosen by a hash of `record_id` | the same takes are held out in every run, so runs compare fairly |
| Batches | grouped by length (A ≤ 1 s, B ≤ 2 s, C ≤ 3 s, D longer), shuffled inside and between groups | takes of similar length waste little padding |
| Batch size | **8** | see the blank stage below |
| Optimizer | Adam, learning rate 0.001 | a good default for small conv nets |
| Gradient clipping | norm 5 | CTC can give large gradients early on |
| Learning rate schedule | no cuts before epoch **40**; then ×0.3 after **20** epochs without a better held-out error; never below 0.00001 | see the blank stage below |
| Epochs | **150** by default | |
| Weights kept | the epoch with the **lowest held-out error** | later epochs may overfit |

Augmentation, new every epoch, only on training takes:

- volume ×0.6–1.2 and light background noise (up to 0.003);
- SpecAugment: 2 time strips of up to 80 ms and 2 bands of up to 5 mel rows set to silence.

### The blank stage

CTC training starts by learning that blank is the most common output. For 10–20 epochs the model
says blank (plus perhaps one common vowel) everywhere, and the held-out error sits flat at
**85–100%**. Then it starts hearing real sounds and the error drops quickly.

Two settings decide whether it gets out of that stage:

- **Enough weight updates.** About 240 takes in batches of 32 give only 8 updates an epoch;
  batches of 8 give about 32.
- **Do not lower the learning rate during it.** An earlier version cut the learning rate by ×0.1
  after 5 flat epochs. During the blank stage the error is always flat, so the learning rate
  reached 1/100 by epoch 20 and the model stayed at 85% for good (section 12).

## 10. Measuring: held-out error

After every epoch the model listens to each held-out take with no help, decodes it (best sound per
slice, merge repeats, drop blanks) and compares with what was said:

```
held-out error = (wrong + missing + extra sounds) ÷ sounds that were said
```

counted with edit distance over all held-out takes. Example, said `k a t a b a` (6 sounds):
heard `k a d a b a` is 1 wrong (17%); `k a t b a` is 1 missing (17%); `k a d b a a` is 3 (50%).

- **Loss** is what training pushes down, measured on the training takes.
- **Held-out error** is measured on takes the model never trained on: it is the number that says
  how well the model hears a new take, and the one used to pick the best epoch.

If the loss keeps falling while the held-out error rises, the model is memorising the training
takes (overfitting); keeping the best epoch protects against that.

## 11. Testing a new take

On the Train & test page, a new take goes through the same path as training, without changes:

1. Record, trim (section 5), spectrogram (section 6).
2. **One forward pass** for the whole take, giving 38 probabilities per 40 ms slice from the joint
   head.
3. Greedy decoding: the most likely label in each slice, repeats merged, blanks dropped →
   sounds → syllables → vowelled Arabic and Buckwalter.
4. Returned with: each sound's confidence (its highest probability over the slices it covers),
   the label picked in every slice (shown under the spectrogram), the consonant and vowel heads'
   own readings, and, if the reader picked the word they meant, how many sounds differ.

Nothing from a test is saved.

## 12. Results so far

One reader (the author), 280 takes of 36 words, 241 for training and 39 held out. Same takes,
same split, same model; only the training settings differ.

| Epoch | Batch 32, learning rate cut ×0.1 after 5 flat epochs | Batch 8, no cuts before epoch 40 |
|---|---|---|
| 5 | 85% | 85% |
| 20 | 85% (learning rate already 1/100) | 62% |
| 40 | 85% | 28% |
| 70 | 85% | 18% |
| 110 | 85% | 14% |
| best | **85%** | **13%** (epoch 149) |

With the second setting, 26 of the 39 held-out takes were heard exactly right. Most remaining
mistakes are in the first syllable of a word (ka → qā, fī → hī, hu → ha). One mistake came from
the data, not the model: 6 takes labelled `Dha` (ض + ه) taught it to hear "ḍ ha" in a take of `Da`.

These numbers come from a small set of one person's voice; they show that the method learns,
not how it will do for other readers.

## 13. Storage

| What | Where |
|---|---|
| Audio, trimmed | `ml/data/records/<yyyy-mm>/<record_id>.wav` |
| Spectrogram | the same path with `.npy`, float32 [frames × 40] |
| Weights of a run | `ml/outputs/runs/<run_id>/model.pt` |
| Word list, takes, runs | SQLite `ml/data/cool_qul.db` (`ml/db/schema.sqlite.sql`), or MySQL, or plain files |

SQLite tables: `prompts` (word list: preset or added, on or off), `recordings` (one row per
take), `training_runs` (settings, counts, status, best error), `training_epochs` (loss and
held-out error per epoch), `training_run_takes` (which takes each run trained on and held out).
With all of it in one place, any run can be traced back to its exact data and settings.

## 14. Limits and next steps

- **One voice.** All takes so far are one reader on one microphone. Other readers, children,
  phones and rooms will sound different; recording them is the most useful next step.
- **Few takes per word.** About 5–10 per word. More takes per word, especially of the words
  that are still misheard, should lower the error further.
- **Label checks.** A wrong label teaches a wrong sound (`Dha`). Relabel or delete those takes,
  and listen to takes the model keeps getting wrong: some may be mislabelled.
- **Speed augmentation.** Changing the speed of training takes by ×0.9–1.1 is planned but not yet
  in (`audio.augment`).
- **Top choices.** The test shows only the best label per slice; showing the runner-up (e.g.
  ص 52% vs س 31%) would show which letters the model confuses.
- **Words in a sentence.** Splitting continuous reading into words is designed separately and not
  built yet.
- **On the device.** At about 5 MB (smaller in 8-bit), the model is meant to be exported (ONNX)
  and run in the browser or on a phone, offline.
