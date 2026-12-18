# Arabic sound detector: sampling and training

One recording is one word. A shared CNN listens to it and two heads write out the consonants and the vowels; a pairing rule joins them into syllables, and both heads are trained with CTC from the text alone.

> **Design notes.** This is the original design for the sound detector: the idea (two heads, CTC from
> text alone), how recordings are sampled, and how the model is trained. The running code follows it
> closely, and [METHODOLOGY.md](../METHODOLOGY.md) describes what is actually implemented. Where they
> differ:
>
> | Design here | In the code today |
> | --- | --- |
> | Two heads (consonant, vowel) | Those two, plus a third **joint** head of 38 outputs (blank, 30 consonants, 6 vowels, word boundary) that gives the full sound sequence used when testing |
> | Batches of 16 to 32, 50 to 100 epochs, learning rate cut to a tenth on a plateau | Batches of **8**, **150** epochs, no learning-rate cuts for the first 40 epochs, then a cut of ×0.3 after 20 epochs without progress (see "The blank stage" in METHODOLOGY.md) |
> | Test set made of whole roots and speakers | A fixed random ~15% of the takes, chosen by a hash of the take id (same takes every run); roots and speakers are not yet held out |
> | Augmentation includes speed ×0.9 / ×1.1 | Volume, noise and SpecAugment are built; **speed is not built yet** |
> | One slice hears about 560 ms | Measured at about **630 ms** |
>
> The English phonics appendix is a plan only; no code exists for it.

## At a glance

![Two heads share one network, and pairing makes syllables](images/two-heads-overview.svg)

*Two heads share one network, and pairing makes syllables.*

Each head has its own CTC loss, and the underscores are the blank: “nothing new in this slice”. At run time, a consonant is paired with the vowel that follows it before the next consonant. A consonant with no vowel after it closes the previous syllable, as the ف does in *yaf-ʿa-lu*.

## Sampling

One recording is one word, or one syllable. We save the **audio and the text that was on screen**, and make the labels from the text afterwards, so a change to the sound list never means re-recording.

### Two label lists per recording

The text is converted to sounds by rule, then split into a consonant list and a vowel list. The lists can have different lengths, because a consonant with a sukun has no vowel after it.

| Word | Sounds | Consonant list | Vowel list |
| --- | --- | --- | --- |
| كَتَبَ *kataba* | `k a t a b a` | `k t b` | `a a a` |
| قَالَتْ *qālat* | `q ā l a t` | `q l t` | `ā a` |
| رَبّ *rabb* | `r a b b` | `r b b` | `a` |
| يَفْعَلُ *yafʿalu* | `y a f ʿ a l u` | `y f ʿ l` | `a a u` |

The consonant head has 31 outputs: 29 consonants, ghunnah and the blank. The vowel head has 7: `a i u ā ī ū` and the blank. A heavy letter like ض is followed by a plain `a`; the app can show it as “o”.

### From a recording to the model’s input

1. **Record** at 16 kHz, mono, one word per file, at slow, normal and fast speed. Long vowels are only “long” compared with the speaker’s own pace.
2. **Trim** with the same loudness check as the current app, but keep **120 ms before and 120 ms after** the sound. A final vowel fades out slowly, so the tail matters. The length is **not fixed**: the current app always cuts 0.8 s, and this model takes whatever the word needs.
3. **Spectrogram:** 25 ms windows, one every 10 ms, 40 mel bands, as before.
4. **Normalize** each recording: subtract its own average and divide by its own spread, so a quiet phone microphone and a loud one look alike.
5. **Group** recordings of similar length into one batch, and pad the shorter ones with zeros. We record the real length of each, so the padding is ignored.

| Recording length | Spectrogram | Time slices the model outputs |
| --- | --- | --- |
| 0.5 s | 48 × 40 | 12 |
| 1.0 s | 98 × 40 | 24 |
| 1.5 s | 148 × 40 | 37 |
| 2.0 s | 198 × 40 | 49 |

Each slice covers 40 ms. A head needs at least as many slices as it has labels, plus one extra for every pair of identical neighbours, such as the `b b` in *rabb*. Splitting into two heads helps here, because each head only has to fit its own list: *taktubāni* has 5 consonants and 4 vowels, not 9 sounds in one list.

### Keeping a test set

Before any training, set aside whole **roots** (all forms of ك-ت-ب, for example) and, when we can, whole **speakers**. If *kataba* is in training, then *yaktubu* is half-memorized as a test word, so the test set must be words the model has never been near.

## Training

The loop is the same as in the syllable app: guess, measure the error, work out the blame for every weight, nudge them. Three things change: the model keeps the time axis, there are two outputs, and the error is measured with CTC instead of a single label.

### The model

Shapes are for a 1.5 s recording. Time is pooled twice, so one slice covers 40 ms; the third pool shrinks frequency only.

| Part | Layers | Output |
| --- | --- | --- |
| Input | log-mel spectrogram | 1 × 148 × 40 |
| Block 1 | conv 32 filters 3×3, ReLU, pool 2×2 | 32 × 74 × 20 |
| Block 2 | conv 64 filters 3×3, ReLU, pool 2×2 | 64 × 37 × 10 |
| Block 3 | conv 128 filters 3×3, ReLU, pool 1×2 | 128 × 37 × 5 |
| One row per slice | stack the 128 × 5 values of each slice | 640 × 37 |
| Time convs | conv1d 256 kernel 5, then conv1d 256 kernel 5 with dilation 2, ReLU | 256 × 37 |
| Consonant head | conv1d 256 → 31, kernel 1 | 31 × 37 |
| Vowel head | conv1d 256 → 7, kernel 1 | 7 × 37 |

About 1.25 million weights: roughly 5 MB, or 1.3 MB after int8 quantization. Both heads read the same 256 numbers per slice, so the shared part learns from both.

### Layer by layer, for one recording

The example is *kataba* at normal speed: 1.24 s, so 122 frames × 40 mel bands. The whole spectrogram goes in at once; nothing is cut into pieces beforehand.

![kataba through the model: the shape after each layer](images/layer-by-layer.svg)

*kataba through the model: the shape after each layer.*

Each conv adds maps, each pool shrinks them; the last pool keeps time, so 30 slices of 40 ms come out.

1. **Input.** One map of 122 × 40 = 4,880 numbers. A frame starts every 10 ms and covers 25 ms of audio.
2. **Conv 1.** A 3×3 filter slides over every position. At each one, the 9 numbers under it are multiplied by its 9 weights and added up, then ReLU turns negatives into 0. Padding keeps the output the same size. 32 filters give 32 maps of 122 × 40.
3. **Max pool 2×2.** Each map is cut into 2×2 blocks and only the largest number in each is kept. Time and frequency are halved: 61 × 20. A pool has no weights.
4. **Conv 2, then pool.** A conv 2 filter is 3 × 3 × 32: one 3×3 grid of weights for each of the 32 input maps. It multiplies each map’s patch by its own grid and adds all 32 results into one number. 64 filters give 64 maps; the 2×2 pool makes them 30 × 10.
5. **Conv 3, then pool frequency only.** Same as conv 2, with 128 filters of 3 × 3 × 64. The pool is 1 × 2: frequency goes from 10 to 5, time stays at 30. One slice is now 4 frames, 40 ms.
6. **Flatten one slice at a time.** For each of the 30 time columns, take its 5 rows from all 128 maps: 128 × 5 = 640 numbers. The size of a column never changes, so a longer recording simply has more columns.
7. **Time convs.** Two layers that slide along time only, so each slice also hears its neighbours, about 560 ms around it. Each slice ends with 256 numbers.
8. **Two heads.** The same 256 numbers of a slice go into two separate final layers (next section). Each runs once per slice, with the same weights for all 30 slices.

A real take goes through the same steps. This is one recording of *kataba*, with its spectrogram
(the three bursts are *ka*, *ta*, *ba*), and the 32 maps conv 1 makes from it. The filters here are
untrained, so the maps look like different blurs and edges of the same picture; training makes each
filter pick out something useful.

![Waveform and spectrogram of kataba](images/spectrogram-kataba.png)

![Conv 1 maps of kataba](images/conv1-maps-kataba.png)

![A 3×3 filter, a 2×2 max pool, and a conv 2 filter up close](images/filter-and-pool.svg)

*A 3×3 filter, a 2×2 max pool, and a conv 2 filter up close.*

A filter turns 9 numbers into 1 with its own weights; a pool keeps the largest number and has no weights; a conv 2 or conv 3 filter does the same across every input map and adds the results.

Conv weights depend only on the filter (size, input maps, number of filters), never on the length of the recording. That is why one set of weights handles every length.

### The network after conv 3

After flattening, each 40 ms slice is 640 numbers. From there it goes through two hidden layers of 256 nodes and ends in 38 output nodes, split into a group of 31 and a group of 7.

![The network after conv 3, for one 40 ms slice](images/network-after-conv3.svg)

*The network after conv 3, for one 40 ms slice.*

| Layer | Nodes | Activation | Each node is connected to | Weights |
| --- | --- | --- | --- | --- |
| Input | 640 per slice | none | nothing, it is the input | 0 |
| Hidden 1 | 256 | ReLU | the 640 numbers of this slice and the 2 slices on each side: 3,200 inputs | 3,200 × 256 + 256 = 819,456 |
| Hidden 2 | 256 | ReLU | hidden 1 of slices −4, −2, 0, +2, +4: 1,280 inputs | 1,280 × 256 + 256 = 327,936 |
| Consonant output | 31 | softmax over 31 | hidden 2 of this slice: 256 inputs | 256 × 31 + 31 = 7,967 |
| Vowel output | 7 | softmax over 7 | hidden 2 of this slice: 256 inputs | 256 × 7 + 7 = 1,799 |

In code, hidden 1 and hidden 2 are the two time convs (kernel 5, the second with dilation 2), and the outputs are the two heads. Looking at neighbouring slices is the only difference from a plain dense network: if hidden 1 read only its own slice, it would be an ordinary 640 → 256 dense layer. The neighbours are what let a slice tell ت from د, because that difference is in how the sound moves into the vowel next to it.

The same network, with the same weights, runs once for every slice. A longer recording has more slices, not more weights.

### The two heads

There is one network. Everything up to the 256 numbers per slice is shared; only the very last layer is split in two.

```
                                           ┌─▶ consonant layer: 256 → 31 → softmax over 31
spectrogram ─▶ CNN ─▶ time convs ─▶ 256 ─┤
                                           └─▶ vowel layer:     256 → 7  → softmax over 7
```

|  | Consonant head | Vowel head |
| --- | --- | --- |
| Weights | 256 × 31 + 31 = 7,967 | 256 × 7 + 7 = 1,799 |
| Output per slice | 31 scores that add up to 1 | 7 scores that add up to 1 |
| Label for *kataba* | `k t b` | `a a a` |
| Loss | CTC | CTC |

The two losses are added, so the shared part is trained by both. Because each head has its own softmax, a slice can say “consonant k” and “vowel a” at the same time, independently. A single softmax over all 38 would force each slice to pick one of the two.

### What one training step does

- Sort recordings into groups of similar length, then shuffle the groups. Repeat for 50 to 100 epochs:
  - For every group of 16 to 32 recordings:
    - **Augment** the audio (table below), then make the spectrograms.
    - **Forward:** run the model, get 31 × 37 consonant scores and 7 × 37 vowel scores per recording.
    - **Loss:** one CTC loss for each head, added together.
    - **Backward:** work out the gradient for every weight. Clip it to a maximum size of 5.
    - **Adam:** nudge every weight, learning rate 0.001.
  - **Validate** on the held-out words and keep the weights if the error rate is the best so far.
  - When validation stops improving for several epochs, lower the learning rate to a tenth.

### The two losses

```math
L = L_{CTC}(\text{consonant scores},\ \text{consonant list}) + L_{CTC}(\text{vowel scores},\ \text{vowel list})
```

CTC accepts every way of laying a label list over the time slices, as long as it collapses to the right list. For each head it adds up the probability of all those ways, and training pushes that total up. Nobody has to say when each sound happens. Each CTC call receives three things: the scores, the **real** number of slices of that recording (not the padded one), and the label list.

### Augmentation

| Change | Why |
| --- | --- |
| Speed ×0.9 or ×1.1 | speakers have different paces |
| Background noise | rooms and phone microphones |
| Random volume | loud and quiet voices |
| Blank out a few time strips and mel bands (SpecAugment) | stops the model from relying on one spot |

There is no random time shift, which the current app uses: CTC does not care where in the recording a sound happens.

### Measuring progress

Accuracy no longer fits, because the answer is a list. After each epoch, take the best label in each slice, merge repeats and remove blanks, then count the wrong, missing and extra labels compared with the correct list, divided by the length of the correct list. That is the **error rate**, measured separately for consonants and vowels. At the end we also pair the two lists into syllables and measure how many syllables are fully right.

### Stages

| Stage | Data | What it tells us |
| --- | --- | --- |
| 0. The quick test | 18 syllables: ب س ص ت ط م × a i u, about 20 recordings each | can it separate سَ from صَ on your voice and phone? |
| 1. Pattern words | roots × patterns (kataba, yaktubu, taktub, maktub...), with some roots held out | does it hear sounds in new contexts? |
| 2. Real text | Iqro’ pages and Qur’an verses with known text | connected speech and word boundaries |
| 3. Learners | recordings from real learners and children | non-professional voices and mistakes |

### What to watch for

| Symptom | Cause and response |
| --- | --- |
| For the first epochs the model outputs only blanks | normal for CTC; keep training |
| The loss suddenly jumps | clip the gradient; lower the learning rate |
| Perfect on training words, poor on new ones | too few different words; add more roots and recombinations so each consonant appears at the start, middle and end |
| A word has fewer slices than labels | pool time once instead of twice, giving 20 ms slices |

## Appendix: adapting the model to English phonics

The same design works for English phonics (SATIPN, CVC words, digraphs, long vowels, clusters), as a separate model with the same code. The main rule is to label **sounds, not letters**: English has about 44 phonemes, and many phonics stages are different spellings of the same sound.

```
rain, day, make     → /eɪ/
boat, home, snow    → /əʊ/
feet, eat, these    → /iː/
ship                → /ʃ/   two letters, one sound
```

The stages “long vowels”, “more spellings” and “split digraphs” therefore add training words, not output nodes. Which spelling the child is learning is handled by the app’s text rules.

### What changes

| Part | Arabic | English |
| --- | --- | --- |
| Size categories | A, B, C (up to 3 s) | add D, up to 4 s, for words like *football* said slowly |
| Second grouping | stages 0 to 3 | the phonics stages, trained and tested in the order the child learns them |
| Frames | 25 ms window, 10 ms step, 16 kHz | same |
| Mel bands | 40 | 64, to separate s / sh / f / th |
| Slice length | 40 ms | 20 ms, because clusters like *str* pack 3 sounds into about 150 ms |
| Consonant head | 31 | 25 (24 + blank) |
| Vowel head | 7 | 21 (about 20 short, long and diphthong vowels + blank) |
| Joint head | 37 + boundary + blank | 46 (44 + boundary + blank) |
| Syllable rule | one consonant, then a vowel | any consonants, a vowel, any consonants; split so the next syllable starts with as many consonants as an English word can (*mon-ster*) |

Because English syllables can start with several consonants, the joint head becomes the main source of order, and the consonant and vowel heads confirm what each sound is.

### Network

```
                        Arabic                   English
input                   N × 40                   N × 64
conv 32 + pool          (2,2) → 20 ms, 20 rows   (2,2) → 20 ms, 32 rows
conv 64 + pool          (2,2) → 40 ms, 10 rows   (1,2) → 20 ms, 16 rows
conv 128 + pool         (1,2) → 40 ms,  5 rows   (1,2) → 20 ms,  8 rows
flatten per slice       128 × 5 = 640            128 × 8 = 1,024
hidden 1 (k5, d1)       256, ReLU                256, ReLU
hidden 2 (k5, d2)       256, ReLU                256, ReLU
hidden 3 (k5, d4)       none                     256, ReLU
heads                   31 / 7 / 39              25 / 21 / 46
weights                 about 1.26 M             about 2.1 M (8 MB, or 2 MB in int8)
```

The third hidden layer makes up for the shorter slices: with dilation 4, each slice again hears about half a second around it.

### Children’s voices

Phonics learners are young children, whose voices are higher and resonate differently. A model trained on adults does noticeably worse on them, so the data needs children’s recordings, plus **vocal tract length perturbation**: an augmentation that stretches the frequency axis slightly so adult recordings sound more like children’s. This matters more than any of the network changes.
