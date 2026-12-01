# Benchmarks

Two questions, two benchmarks:

- **[Accuracy](#accuracy)** — how close are the line timestamps to the truth,
  per Whisper model? Measured on 79 songs with hand-annotated timings.
- **[Speed](#speed)** — how long does transcription take per model, on CPU and
  on GPU? Measured on one song.

## Accuracy

How close does each line's timestamp land to the moment the line is really
sung? This is measured with
[`benchmarks/accuracy.py`](https://github.com/wickeddoc/syncalong/tree/master/benchmarks)
on [JamendoLyrics MultiLang](https://huggingface.co/datasets/jamendolyrics/jamendolyrics):
79 songs — 20 English, 20 German, 20 Spanish, 19 French — whose line start
times were annotated by hand. Every song goes through the real pipeline with
the options a user gets by default: lyrics prompt on, language detected, no
vocal separation.

!!! note "Test setup"
    - **Data:** JamendoLyrics MultiLang at revision `de188c96`; the dataset's
      lyrics are fed in as-is and each sung line's timestamp is compared with
      the annotated start of that line.
    - **Stack:** syncalong 2.1, openai-whisper 20250625, PyTorch 2.11 on an
      NVIDIA RTX 5090.
    - **Metrics** are computed per song and then combined over the 79 songs,
      following the definitions of `mir_eval.alignment`.
    - **Reproduce:** `python benchmarks/accuracy.py --device cuda` (downloads
      about 400 MB of audio once; see the
      [benchmarks README](https://github.com/wickeddoc/syncalong/tree/master/benchmarks)).

### Results per model

| Model | Typical song | Lines within 0.3 s | Lines > 2 s off | Broken songs | Wrong language |
|---|--:|--:|--:|--:|--:|
| `tiny` | 0.54 s | 35% | 31% | 35 | 5 |
| `base` | 0.44 s | 33% | 17% | 15 | 2 |
| `small` | 0.45 s | 35% | 9% | 6 | 0 |
| **`medium`** (default) | **0.26 s** | **56%** | 10% | 8 | 1 |
| `turbo` | 0.50 s | 34% | 7% | 2 | 0 |
| `large-v2` | 0.41 s | 41% | 9% | 5 | 0 |
| `large-v3` | 0.62 s | 21% | 9% | 4 | 0 |

- **Typical song** — the median, over the 79 songs, of each song's median line
  error. Half of the songs are better than this.
- **Lines within 0.3 s** — share of sung lines that land within 0.3 s of the
  annotation: close enough to feel in sync.
- **Lines > 2 s off** — share of sung lines that are plainly wrong.
- **Broken songs** — songs (of 79) in which more than a quarter of the lines are
  more than 2 s off.
- **Wrong language** — songs (of 79) decoded in a language other than their own.

What the numbers say:

- **`medium` places lines far more precisely than any other model** — 56% of
  lines within 0.3 s, against 21–41% for the rest — which is why it is the
  default. The reason is a quirk of Whisper's word timestamps: every model
  from `base` up marks words *early*, by an amount that depends on the model. Among lines timed
  from their own words, the median offset is −0.10 s for `medium`, but −0.27 s
  for `base` and `large-v2`, −0.31 s for `small`, −0.35 s for `turbo` and
  −0.52 s for `large-v3`.
- **`turbo` and `large-v3` are the most robust** (fewest broken songs) **but
  the least precise**: they find the most lyric words (88–89%), then place them
  a third to half a second early.
- **`small` is the sensible choice without a GPU:** about half of `base`'s gross
  errors and far fewer broken songs, in well under half of `medium`'s CPU time
  (see [Speed](#speed)).
- **`tiny` and `base` fail too often** to recommend: a third and a sixth of
  their lines are more than 2 s off.

!!! info "How stable are these numbers?"
    Whisper's decoding is not deterministic on hard audio, so two runs of the
    same model differ slightly. Repeating `medium` and `turbo` from scratch
    moved the two share columns by at most one percentage point, the typical
    song by 0.01 s, and the broken-song count by one (`medium` 8 → 7, `turbo`
    2 → 3). Differences of that size between two rows mean nothing; the gaps
    discussed above are far larger.

    The repeat also showed the two models failing differently: `medium` breaks
    the *same* seven or eight songs every time, while `turbo`'s two or three
    are different songs on each run. If a particular song comes out badly with
    `medium`, trying `-m turbo` on it is worthwhile: most of the songs `medium`
    broke were fine with `turbo`.

### Whole-song language detection (new in 2.1)

Whisper decides the language from the first 30 seconds of audio. In music that
is often an intro, and a wrong language ruins the whole transcript. syncalong
2.1 averages Whisper's language probabilities over the whole song instead (see
[How it works](how-it-works.md#1-transcribe)). Same songs, same models, before
and after:

| Model | Wrong language (of 79) | Lines > 2 s off | Broken songs |
|---|--:|--:|--:|
| `tiny` | 15 → 5 | 33% → 31% | 35 → 35 |
| `base` | 11 → 2 | 19% → 17% | 18 → 15 |
| `small` | 9 → 0 | 16% → 9% | 15 → 6 |
| `medium` | 13 → 1 | 16% → 10% | 15 → 8 |
| `turbo` | 9 → 0 | 14% → 7% | 12 → 2 |
| `large-v2` | 11 → 0 | 14% → 9% | 15 → 5 |
| `large-v3` | 10 → 0 | 13% → 9% | 9 → 4 |

With first-30-seconds detection, every model — including the largest — got the
language wrong on roughly one song in eight. From `small` upward the whole-song
vote removes almost all of those, and with them between a third and a half of
the gross errors.

### Measured and estimated lines

A line whose own words were found in the audio is *measured*; any other sung
line is *estimated* by interpolating between its neighbours. Breaking the same
runs down by kind shows how different the two are: with `small` and larger
models, 4–5% of measured lines are more than 2 s off — against 56–75% of
estimated lines. That is why the CLI summary and
[`AlignmentResult`](library.md#is-the-result-any-good) report the two counts
separately.

The share of lyric words that Whisper found — *word coverage* — predicts
trouble well. Over all 1,106 song-runs of both benchmark passes:

| Word coverage | Song-runs | Broken |
|---|--:|--:|
| below 30% | 65 | 97% |
| 30–50% | 55 | 85% |
| 50–70% | 185 | 38% |
| 70–85% | 275 | 4% |
| 85% and above | 526 | 1% |

Hence the CLI's warning when coverage is below 70%.

### How to read these numbers

- **They are line-level.** Published lyrics-alignment research scores the onset
  of every *word*, with systems built for that task, and reports much smaller
  errors. A line start hangs on a single word, so the figures here are not
  comparable with those.
- **The dataset is not your music collection.** These are 79 independent
  Creative-Commons productions in four European languages. Other genres,
  languages or mixes will behave differently — the ranking of the models is
  more portable than the absolute numbers.
- **The lyrics match the recording.** The dataset's lyrics follow what is
  actually sung. Lyrics from a booklet or a website, with missing repeats or
  extra lines, will do worse.

??? note "Full script output"
    2.1, language detected from the whole song:

    | Model | Songs | Failed | Mean AE | Median AE | Typical song | ≤ 0.3 s | > 2 s | Songs > 25% bad | Measured | Word coverage | Wrong language |
    |---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
    | `tiny` | 79 | 0 | 6.91 s | 3.91 s | 0.54 s | 35% | 31% | 35 | 82% | 56% | 5 |
    | `base` | 79 | 0 | 2.49 s | 1.13 s | 0.44 s | 33% | 17% | 15 | 90% | 71% | 2 |
    | `small` | 79 | 0 | 1.10 s | 0.52 s | 0.45 s | 35% | 9% | 6 | 94% | 83% | 0 |
    | `medium` | 79 | 0 | 1.74 s | 0.83 s | 0.26 s | 56% | 10% | 8 | 93% | 85% | 1 |
    | `turbo` | 79 | 0 | 1.03 s | 0.53 s | 0.50 s | 34% | 7% | 2 | 95% | 88% | 0 |
    | `large-v2` | 79 | 0 | 1.37 s | 0.49 s | 0.41 s | 41% | 9% | 5 | 93% | 86% | 0 |
    | `large-v3` | 79 | 0 | 1.09 s | 0.70 s | 0.62 s | 21% | 9% | 4 | 95% | 89% | 0 |

    2.0.1 behaviour (language from the first 30 seconds), same script:

    | Model | Songs | Failed | Mean AE | Median AE | Typical song | ≤ 0.3 s | > 2 s | Songs > 25% bad | Measured | Word coverage | Wrong language |
    |---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
    | `tiny` | 79 | 0 | 7.13 s | 4.38 s | 0.60 s | 32% | 33% | 35 | 80% | 53% | 15 |
    | `base` | 79 | 0 | 3.69 s | 2.07 s | 0.51 s | 32% | 19% | 18 | 90% | 69% | 11 |
    | `small` | 79 | 0 | 2.39 s | 1.42 s | 0.46 s | 33% | 16% | 15 | 91% | 77% | 9 |
    | `medium` | 79 | 1 | 2.82 s | 1.54 s | 0.28 s | 51% | 16% | 15 | 87% | 78% | 13 |
    | `turbo` | 79 | 1 | 2.90 s | 1.98 s | 0.51 s | 32% | 14% | 12 | 91% | 81% | 9 |
    | `large-v2` | 79 | 0 | 3.31 s | 2.31 s | 0.45 s | 39% | 14% | 15 | 89% | 81% | 11 |
    | `large-v3` | 79 | 0 | 2.02 s | 1.33 s | 0.63 s | 22% | 13% | 9 | 92% | 82% | 10 |

    *Mean AE* and *Median AE* are averages over songs of each song's mean and
    median error. One or two songs that fail outright dominate them — for
    `medium` above, two songs account for 0.54 s of the 0.83 s — so they say
    more about the worst song than about the model.

## Speed

Transcription (Whisper) is syncalong's only heavy stage — lyrics parsing,
alignment, and LRC formatting take milliseconds. So these numbers measure
**Whisper speed across model sizes on CPU vs GPU**, driven through the real
syncalong pipeline.

The short version: on a GPU every model transcribes a 4-minute song in
single-digit seconds; on CPU it ranges from a few seconds to well over a minute,
and the gap widens sharply with model size.

!!! note "Test setup"
    - **Audio:** one ~4-minute (247 s) studio rock recording with a full band
      mix — a deliberately hard case (lots of instrumentation over the vocal).
      Real audio; not distributed with the project.
    - **Machine:** AMD Ryzen 9 9950X3D (16C/32T), NVIDIA RTX 5090 (32 GB),
      60 GB RAM.
    - **Stack:** PyTorch 2.11 (CUDA 13), openai-whisper 20250625, Python 3.14.
    - **Method:** the real `Transcriber` with the lyrics prompt on and
      `word_timestamps=True`, as of syncalong 2.0. Since 2.1 the language is
      detected from the whole song unless you pass `-l`, which adds roughly a
      tenth to these times: for this track about 0.5 s on the GPU (`medium`),
      and 2.5 s (`small`) or 7.5 s (`medium`) on the CPU. GPU = fastest of two timed passes
      (CUDA-synchronized); CPU = a single pass. Weights are pre-cached, so load
      times are disk reads, not downloads.
    - **Reproduce:** `python benchmarks/benchmark.py AUDIO LYRICS` — see
      [`benchmarks/`](https://github.com/wickeddoc/syncalong/tree/master/benchmarks).

### CPU vs GPU

Wall-clock time to transcribe the whole 247-second track, and the GPU speedup:

| Model | CPU time | GPU time | GPU speedup |
|---|--:|--:|--:|
| `tiny` | 3.2 s | 0.5 s | 6.4× |
| `base` | 7.2 s | 1.1 s | 6.5× |
| `small` | 30.1 s | 2.5 s | 12.0× |
| `medium` | 79.5 s | 4.8 s | 16.6× |
| `large` | 76.1 s | 3.0 s | 25.4× |
| `turbo` | 69.6 s | 1.9 s | 36.6× |

The bigger the model, the more a GPU pays off: `tiny` is ~6× faster on the GPU,
but `large`/`turbo` are 25–37× faster. On this (high-end) CPU even `large` stays
faster than real time — but on a typical laptop CPU the `medium`/`large` rows
would be several times slower, often slower than real time. That is exactly the
case [remote transcription](remote.md) (run Whisper on a GPU box, keep a thin
client) is built for.

### GPU, per model

Real numbers on the RTX 5090 — transcription time, speed as a multiple of the
audio's real-time duration, peak VRAM, and one-time load:

| Model | Transcribe | Speed | Peak VRAM | Load |
|---|--:|--:|--:|--:|
| `tiny` | 0.5 s | 465× realtime | 0.3 GB | 0.2 s |
| `base` | 1.1 s | 217× | 0.5 GB | 0.4 s |
| `small` | 2.5 s | 98× | 1.5 GB | 1.1 s |
| `medium` | 4.8 s | 51× | 4.6 GB | 3.0 s |
| `large` | 3.0 s | 82× | 9.4 GB | 5.8 s |
| `turbo` | 1.9 s | 128× | 4.9 GB | 2.5 s |

A few things worth noting:

- **Transcribe time tracks how much is decoded, not just model size.** `large`
  here is *faster* than `medium` because it decoded this audio in fewer steps —
  parameter count sets a rough floor, but the content actually decoded dominates.
  `turbo` (a distilled `large-v3`) is the fastest of the big models — but speed
  is not accuracy: see the [accuracy table](#accuracy) before choosing.
- **VRAM** ranges from 0.3 GB (`tiny`) to 9.4 GB (`large`), so even `large` fits
  on modest GPUs; the 32 GB card is nowhere near saturated.
- **Load time** (weights → GPU) is a one-time cost per process. A long-running
  job should reuse one
  [`Transcriber`](library.md#batch-process-an-album-reuse-the-model) so it's paid
  once, not per song.

### Vocal separation (Demucs)

`--separate-vocals` runs [Demucs](https://github.com/facebookresearch/demucs) to
isolate the vocal track before transcription. It's a second heavy stage, and like
Whisper it's far faster on a GPU:

| Device | Separation time | Speed | Speedup vs CPU |
|---|--:|--:|--:|
| CPU | 29.5 s | 8.4× realtime | 1× |
| GPU (CUDA) | 4.5 s | 55.2× realtime | 6.6× |

Isolating vocals took ~30 s on this fast 16-core CPU and 4.5 s on the GPU. On a
typical laptop CPU, Demucs is much slower — often *several minutes* per track — so
a GPU (or a [remote server](remote.md)) matters even more for separation than for
transcription.

#### Does separation improve accuracy?

A little, and not for every song. The same 79 songs with `medium`, with and
without `--separate-vocals`:

| Input | Typical song | Lines within 0.3 s | Lines > 2 s off | Broken songs | Wrong language |
|---|--:|--:|--:|--:|--:|
| Full mix | 0.26 s | 56% | 10% | 8 | 1 |
| Isolated vocals | 0.20 s | 61% | 8% | 9 | 0 |

Timing gets somewhat tighter overall, but separation is not a rescue for songs
that go wrong: it repaired four of the broken songs and broke five others, and
counting a song as changed when its share of lines more than 2 s off moves by
over five points, it made 16 better and 9 worse. Reach for it when a
particular track aligns poorly and compare the two results — not as a default.
(One model, one pass over the dataset.)

!!! info "Vocal separation needs torchcodec (and ffmpeg)"
    Demucs saves its output through torchaudio, which on current torch delegates
    to [torchcodec](https://github.com/pytorch/torchcodec); the `vocal-separation`
    extra installs it, and ffmpeg must be on `PATH` (the same ffmpeg Whisper
    needs). Without torchcodec, `--separate-vocals` fails at write time on recent
    torch.

!!! warning "Speed numbers are hardware- and track-specific"
    These are one machine and one song — treat them as *ratios and orders of
    magnitude*, not guarantees. A different CPU/GPU, a longer track, or another
    genre will shift the absolute times. Re-run `benchmarks/benchmark.py` on your
    own hardware and audio for numbers that match your setup.
