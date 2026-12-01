# Benchmarks

Two scripts, two questions:

| Script | Question | Needs |
| --- | --- | --- |
| [`benchmark.py`](#speed-benchmarkpy) | How **fast** is transcription per model and device? | one local audio file |
| [`accuracy.py`](#accuracy-accuracypy) | How **accurate** are the line timestamps? | downloads a public dataset |

The published numbers in [`docs/benchmarks.md`](../docs/benchmarks.md) are
produced by these scripts.

## Speed: `benchmark.py`

`benchmark.py` measures syncalong's transcription speed by driving the **real**
`syncalong.Transcriber` over one audio file for each Whisper model and device,
then printing a Markdown table. It says nothing about accuracy — that is what
`accuracy.py` is for.

### Requirements

- `pip install -e ".[whisper]"` (Whisper + PyTorch) and **ffmpeg** on `PATH`.
- A CUDA GPU (plus a CUDA-enabled PyTorch build) for the `cuda` device rows;
  CPU-only machines can still run `--devices cpu`.

### Usage

```bash
python benchmarks/benchmark.py AUDIO LYRICS [options]
```

For example, the full CPU-vs-GPU matrix used in the docs:

```bash
python benchmarks/benchmark.py \
    "test/song.mp3" "test/song.txt" \
    --models tiny base small medium large turbo \
    --devices cpu cuda \
    --markdown results.md
```

Options:

| Flag | Meaning | Default |
| --- | --- | --- |
| `--models` | Whisper models to sweep. | `tiny base small medium large turbo` |
| `--devices` | Devices to sweep (`cpu`, `cuda`). | `cpu cuda` |
| `--repeats` | Timed transcription passes per config; the fastest is kept. | `1` |
| `--no-prompt` | Don't bias Whisper with the lyrics prompt. | off |
| `--no-prefetch` | Skip the untimed weight-download pass. | off |
| `--markdown` | Also write the table to this file. | — |

### Reported metrics

- **Load (s)** — time to construct the `Transcriber` (load weights to the device).
- **Transcribe (s)** — wall time of `.transcribe()` (CUDA-synchronized).
- **Speed** — audio duration ÷ transcribe time (multiples of real time; higher
  is faster).
- **Peak VRAM** — `torch.cuda.max_memory_allocated()` for `cuda` rows.

`--separation` times Demucs vocal separation per device instead of the model
matrix.

### Methodology notes

- To keep CPU and GPU numbers comparable, **run one device at a time** — a
  concurrent CPU sweep and GPU sweep contend for the CPU and distort the CPU
  timings.
- Weights are prefetched (untimed) before the matrix so `Load (s)` reflects a
  disk read, not a download. Re-run once to warm the OS file cache if you want
  the steadiest load times.
- Numbers are hardware-specific — the script records CPU/GPU/torch/Whisper
  versions as HTML comments at the top of the table so results stay traceable.

### Audio is never committed

Pass a **local** file (e.g. one under the git-ignored `test/` directory). Only
the numeric results are published; no audio or lyrics leave your machine.

## Accuracy: `accuracy.py`

`accuracy.py` runs the real pipeline (lyrics prompt, transcription, alignment)
over [JamendoLyrics MultiLang](https://huggingface.co/datasets/jamendolyrics/jamendolyrics)
— 79 songs in English, German, Spanish and French with hand-annotated line
timings — and compares every predicted line start with the annotation.

```bash
# everything: 7 models x 79 songs (about 400 MB of audio is downloaded once)
python benchmarks/accuracy.py --device cuda

# a quick look: one model, ten English songs
python benchmarks/accuracy.py --models medium --languages en --limit 10
```

| Flag | Meaning | Default |
| --- | --- | --- |
| `--models` | Whisper models to score. | `tiny base small medium turbo large-v2 large-v3` |
| `--languages` | Only songs in these languages (`en de es fr`). | all |
| `--limit N` | Only the first N songs. | all |
| `--language auto\|true` | `auto`: syncalong detects the language, as users get it. `true`: pin the dataset's language, isolating alignment quality from detection. | `auto` |
| `--device` | Torch device for Whisper. | Whisper's choice |
| `--separate-vocals` | Isolate vocals with Demucs first. | off |
| `--data-dir` | Where the dataset and transcript cache live. | `~/.cache/syncalong/jamendolyrics/<revision>/` |
| `--markdown FILE` | Also write the table to this file. | — |
| `--json FILE` | Write per-song results, so two runs can be compared. | — |
| `--no-cache` | Transcribe again instead of reusing cached transcripts. | off |

### Reported metrics

Each metric is computed per song and then averaged over songs (the convention
in the lyrics-alignment literature); the definitions follow `mir_eval.alignment`.

- **Mean AE / Median AE** — mean and median absolute error of the line start,
  in seconds, over the lines that received a timestamp, averaged over songs.
  A few songs that fail outright dominate these averages, and which songs fail
  varies from run to run (Whisper's decoding is not deterministic on hard
  audio) — expect them to move by a few tenths of a second between runs.
- **Typical song** — the *median* over songs of the per-song median error:
  what a typical song looks like, unaffected by the few failures.
- **≤ 0.3 s** — share of sung lines within 0.3 s of the annotation.
- **> 2 s** — share of sung lines more than 2 s off (gross errors). A sung line
  with no timestamp counts as a miss for the first and as a gross error here.
- **Songs > 25% bad** — songs in which more than a quarter of the lines are
  gross errors: the ones a listener would call broken.
- **Failed** — songs in which no line received a timestamp.
- **Measured** — share of sung lines timed from their own matched words (the
  rest are interpolated or extrapolated).
- **Word coverage** — share of lyric words found in the transcript.
- **Wrong language** — songs decoded in a language other than their own
  (`auto` mode only).

The share columns are stable to about one percentage point between runs; use
them (and *Typical song*) to compare two versions of the code.

These are **line-level** numbers. Published lyrics-alignment results score
*word* onsets, so they are not directly comparable.

### The transcript cache

Whisper's word timestamps are cached per song, model and options under
`<data-dir>/transcripts/`, so a change to the aligner can be re-scored in
seconds. The cache key includes a fingerprint of syncalong's transcription
code and the installed Whisper version: change either and the affected songs
are transcribed again.

### The dataset is never committed

The dataset's annotations and code are MIT-licensed, but the audio and lyrics
are per-song Creative Commons — most of them NonCommercial, many NoDerivatives.
The script therefore downloads into a cache **outside the repository** (pinned
to one dataset revision, for reproducibility), and nothing derived from the
audio or lyrics may be committed. Only aggregate numbers are published.
