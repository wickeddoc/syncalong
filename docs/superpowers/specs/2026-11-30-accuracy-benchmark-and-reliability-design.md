# Accuracy benchmark and reliability release (2.1) — design

**Status:** Approved 2026-12-01
**Date:** 2026-11-30
**Author:** wickeddoc (with Claude)

## Why

A review of the pipeline on 2026-11-30 found that syncalong is less reliable
than its own output suggests, and that it has no way to notice:

- **The reported match count cannot see failures.** `matched` counts every line
  that has a timestamp, including interpolated and extrapolated ones, so it is
  simply the number of non-blank lines. On a local fixture the CLI printed the
  same "30/36 lines matched" for a near-perfect result and for one whose median
  line was 38 s off. `docs/benchmarks.md` draws accuracy conclusions from that
  count.
- **Language auto-detection breaks whole songs.** Whisper detects the language
  from the first 30 seconds, which in music is often an intro. Measured on the
  79 songs of JamendoLyrics (true language known), that picks the wrong
  language on 9–15 songs for every model size (table in decision 2). A wrong
  language yields a transcript the aligner cannot match.
- **Estimated lines are usually wrong, and look like measured ones.** With
  `turbo` on JamendoLyrics (language pinned), the 3,189 lines timed from their
  own matched words have a median error of 0.40 s and 4% are more than 2 s off;
  the 194 interpolated or extrapolated lines have a median error of 2.31 s and
  60% are more than 2 s off. Nothing in the output distinguishes the two.
- **The default model, `base`, is weak on sung vocals** (numbers in decision 5).

This release makes accuracy measurable and removes the cheap causes of failure.
It deliberately does **not** change the alignment algorithm. A later project
(a forced-alignment stage on isolated vocals) will, and it needs the benchmark
built here to be judged.

## Goals

1. A reproducible accuracy benchmark on a public dataset with ground-truth line
   timings, so any future change is judged by numbers.
2. Language detection that is right for the whole song, not its first 30 s.
3. Output that tells the truth: which lines were measured, which were
   estimated, how much of the lyrics Whisper heard, which language was used.
4. A warning when the result is probably bad.
5. A default model chosen from benchmark results.
6. Documentation that matches measured behaviour.

## Non-goals

- No forced-alignment stage, no CTC model, no change to the DP scoring,
  interpolation or extrapolation. Timestamps for a given transcript stay
  byte-identical to 2.0.1.
- No change to how the lyrics prompt is used (only its documentation).
- No faster-whisper backend, no new vocal separator.
- No per-line confidence score beyond "measured or estimated" and the count of
  matched words.
- No change to the LRC output: estimated lines keep their time tags.
- No CI job that downloads audio or runs Whisper.

## Anti-goals (would make this a failure even if it works)

- Dataset audio, lyrics or derived stems ending up in git or in the sdist.
- `import syncalong` pulling in whisper, torch, fastapi or numpy.
- CI needing torch.
- Breaking existing callers: `align_lyrics_to_transcript()`, `AlignmentResult`
  construction and its `matched` / `total` meaning, `Transcriber.transcribe()`,
  injected fake models, third-party objects that only implement
  `.transcribe()`, and old clients talking to a new server (or the reverse).

## Decided by the maintainer

- Do the benchmark and the small reliability fixes first, as one release; the
  forced-alignment stage comes afterwards as its own project.

Everything below is Claude's call unless marked otherwise, made from the
measurements quoted. Each is open to change at review.

## Decisions

### 1. Accuracy benchmark — `benchmarks/accuracy.py`

**Dataset.** JamendoLyrics MultiLang, 79 songs (20 English, 20 German,
20 Spanish, 19 French), hand-annotated line and word timings. Fetched from
Hugging Face over plain HTTPS with the standard library, pinned to revision
`de188c963fd4539bc769b3feb83582e5a9595e36`:

```
https://huggingface.co/datasets/jamendolyrics/jamendolyrics/resolve/<rev>/<path>

JamendoLyrics.csv                 one row per song: Filepath, Language, LicenseType, …
subsets/<lang>/mp3/<stem>.mp3     audio; <lang> is en|de|es|fr, <stem> = Filepath minus ".mp3"
lyrics/<stem>.txt                 lyrics, one line per sung line, blank lines between sections
annotations/lines/<stem>.csv      columns: start_time,end_time,lyrics_line (seconds)
```

(The repository's top-level `mp3/` entries are text pointers, not audio. All
four paths were fetched successfully on 2026-11-30; 391 MB of audio.)

**Licensing.** The dataset's code and annotations are MIT. Audio and lyrics are
per-song Creative Commons: 57 of 79 songs are NonCommercial and 39 are
NoDerivatives. So the benchmark downloads at run time into a cache **outside
the repository** — default `~/.cache/syncalong/jamendolyrics/<rev>/`,
overridable with `--data-dir` — and nothing derived from the audio or lyrics is
committed. Only numeric results are published.

**What is scored.** For each song the script feeds `lyrics/<stem>.txt` and the
audio through the real pipeline, then compares each sung line's timestamp with
`start_time` of the matching annotation row. The i-th non-blank lyric line
corresponds to the i-th annotation row (the counts match for all 79 songs; the
script must assert this per song and skip-with-a-warning on a mismatch).

**Metrics**, computed per song and then averaged over songs (the convention in
the literature), following `mir_eval.alignment`'s definitions:

| Metric | Definition |
|---|---|
| Mean AE | mean of \|predicted − reference\| line start, seconds |
| Median AE | median of the same |
| PCO@0.3 | share of lines with error ≤ 0.3 s |
| Gross errors | share of lines with error > 2.0 s |
| Measured | share of sung lines timed from their own matched words |
| Word coverage | matched lyric words ÷ lyric words |

A sung line with no timestamp counts as a miss for PCO and as a gross error,
and is left out of the AE means; the number of songs with no usable output is
reported separately. Also reported per run: songs whose detected language
differs from the dataset's.

The metrics are implemented in the script (they are a few lines each) rather
than adding `mir_eval` as a dependency.

**Modes and options.**

- `--language auto` (default: what users get) or `--language true` (pin the
  dataset's language, isolating alignment quality from detection).
- `--models`, `--languages`, `--limit N`, `--device`, `--separate-vocals`,
  `--data-dir`, `--markdown FILE`, `--json FILE`.
- **Transcript cache.** Word timestamps are cached per song, model and
  transcription options inside the data dir, so a change to the aligner can be
  re-scored in seconds without re-running Whisper. `--no-cache` forces
  re-transcription.

**Output.** A Markdown summary table (one row per model and mode) on stdout,
and optionally a JSON file with per-song rows so two commits can be diffed.

**Results from a throwaway version of this benchmark** (2.0.1 code, lyrics
prompt on, GPU), to be regenerated by the real script for the docs:

| Model | Language detection | Mean AE | Median AE | ≤ 0.3 s | > 2 s | Songs with > 25% of lines > 2 s off | Wrong language |
|---|---|--:|--:|--:|--:|--:|--:|
| `base` | first 30 s (2.0.1) | 2.86 s | 1.37 s | 31% | 20% | 17 | 11 |
| `base` | whole-song vote | 2.24 s | 0.79 s | 32% | 18% | 17 | 2 |
| `small` | first 30 s (2.0.1) | 2.07 s | 1.03 s | 33% | 14% | 15 | 9 |
| `small` | whole-song vote | 1.28 s | 0.53 s | 36% | 10% | 11 | 0 |
| `medium` | first 30 s (2.0.1) | 2.76 s | 1.92 s | 52% | 15% | 14 | 13 |
| `medium` | whole-song vote | 1.23 s | 0.41 s | 57% | 8% | 5 | 1 |
| `turbo` | first 30 s (2.0.1) | 2.58 s | 1.67 s | 32% | 12% | 10 | 9 |
| `turbo` | whole-song vote | 1.25 s | 0.61 s | 33% | 8% | 4 | 0 |
| `large-v3` | first 30 s (2.0.1) | 2.66 s | 2.02 s | 21% | 14% | 10 | 10 |
| `large-v3` | whole-song vote | 1.15 s | 0.70 s | 21% | 9% | 3 | 0 |

All 79 songs; means over songs. Two caveats on these throwaway numbers: the
vote here used every window (songs have 5–11, so the cap of 8 would change a
few songs slightly), and one song that produced no output under first-30 s
detection (`medium`, `turbo`) is left out of that row's averages rather than
counted as misses.

Line-level numbers are not comparable with published results, which score
word onsets (state of the art there: mean 0.15–0.25 s, 92–95% within 0.3 s).
The docs must say so.

**The existing speed benchmark** (`benchmarks/benchmark.py`,
`docs/benchmarks.md`) keeps its speed and VRAM tables. Its "Matched" column,
the "Does separation improve alignment?" table and the "Accuracy note" are
removed, since they rest on the uninformative count; the accuracy section
replaces them.

### 2. Language detection by whole-song vote

When `Transcriber` is asked to transcribe with `language=None`:

1. If the model is English-only (`is_multilingual` is false), use `en`.
2. Otherwise, if the model object has a `detect_language` method: split the
   audio into consecutive 30 s windows (dropping a final window shorter than
   10 s unless it is the only one); if there are more than 8, take 8 evenly
   spaced ones including the first and last; run `detect_language` on each;
   **average the probability per language across windows**; the highest
   average wins.
3. Call `model.transcribe(..., language=<winner>)`.
4. A model object without `detect_language` (the test doubles, any
   user-injected stand-in) behaves exactly as today.

An explicit `language` skips all of this.

With `separate_vocals=True` the vote runs on the audio that is transcribed,
i.e. the isolated stem. The evidence below was measured on full mixes only, so
before release one benchmark run with `--separate-vocals --language auto` must
confirm the vote is no worse on stems; if it is, vote on the original mix
instead.

**Evidence** — songs with the wrong language, out of 79 (JamendoLyrics, true
language from the dataset):

| Strategy | tiny | base | small | medium | turbo | large-v3 |
|---|--:|--:|--:|--:|--:|--:|
| First window (today) | 15 | 11 | 9 | 13 | 9 | 10 |
| First 3 windows | 2 | 2 | 3 | 4 | 0 | 2 |
| 3 evenly spaced | 11 | 4 | 3 | 5 | 4 | 4 |
| 6 evenly spaced | 4 | 3 | 1 | 1 | 0 | 0 |
| All windows | 5 | 2 | 0 | 1 | 0 | 0 |

Songs here have 5–11 windows (median 7), so a cap of 8 means "all windows" for
almost every song while bounding the cost on very long files.

**Cost.** One encoder pass and one decoder step per window. Measured on a
16-core desktop CPU: base 0.11 s, small 0.30 s, medium 0.99 s, turbo 1.55 s,
large-v3 1.76 s per window — at most about 12 s for `turbo` on CPU, negligible
on a GPU.

**Not chosen.** Guessing the language from the lyrics text: it needs a new
dependency in the torch-free core, and fails on romanized lyrics where the
text's script does not tell you what Whisper should decode. Majority voting
over a few windows: measured worse than averaging probabilities.

### 3. Truthful results

**Aligner** (`align.py`):

```python
LineSource = Literal["matched", "interpolated", "extrapolated"]

@dataclass(frozen=True)
class TimedLine:
    line: LyricLine
    timestamp: float | None       # seconds; None for blank lines, or when nothing in the song matched
    source: LineSource | None     # None exactly when timestamp is None
    matched_words: int            # words of this line paired with a transcript word

def align_lines(lyric_lines, transcript, *, threshold=55.0) -> list[TimedLine]: ...
```

`align_lyrics_to_transcript()` keeps its signature and return value and
becomes a thin wrapper over `align_lines()`.

**Transcription** (`transcribe.py`, `remote.py`, `server.py`):

```python
@dataclass
class Transcription:
    words: list[WordTimestamp]
    language: str | None = None               # language Whisper decoded with
    language_probability: float | None = None # vote average; None when the caller supplied the language
```

`language` is the caller's value when one was given, else the vote's winner,
else whatever the model's own result reports (Whisper's result dict carries a
`language` key), else `None`.

- `Transcriber.transcribe_detailed(...)` and
  `RemoteTranscriber.transcribe_detailed(...)` take the same arguments as
  `transcribe()` and return a `Transcription`. `transcribe()` is unchanged and
  returns `.words`.
- The server's `/transcribe` response gains `language` and
  `language_probability` (null when unknown) next to `words` and `model`.
  Purely additive: an old client ignores them; a new client talking to an old
  server reads them as `None`.
- The server and `align()` call `transcribe_detailed` when the transcriber
  object has it and fall back to `transcribe` otherwise. A subclass of
  `Transcriber` or `RemoteTranscriber` that overrides only `transcribe()` must
  still have its override used: prefer `transcribe_detailed` only when the
  class has not overridden `transcribe` without also overriding
  `transcribe_detailed`.

**Facade** (`pipeline.py`) — `AlignmentResult` gains fields, all with
defaults so existing constructor calls keep working:

| Field | Meaning |
|---|---|
| `lines: list[TimedLine]` | per-line detail |
| `measured: int` | sung lines with `source == "matched"` |
| `estimated: int` | sung lines interpolated or extrapolated |
| `sung: int` | non-blank lines |
| `word_coverage: float` | matched lyric words ÷ lyric words (0.0 if there are none) |
| `language: str \| None` | language used, given or detected; `None` if the transcriber did not report it |

`timed_lines`, `lrc`, `matched` and `total` keep their current values.
`matched` is documented precisely as "lines that received a timestamp,
including estimated ones" and the docs point readers to `measured`.

**Public API.** `TimedLine`, `align_lines` and `Transcription` are added to
`syncalong.__all__` (15 → 18 names).

**CLI.** stdout (the LRC) is unchanged. stderr changes from
`Done — 33/40 lines matched.` to a summary of this shape:

```
Language: en (detected, p=0.97)
Done — 30 of 33 sung lines measured, 3 estimated.
```

### 4. Low-coverage warning

When `word_coverage` is below **0.70**, the CLI prints a warning on stderr
saying the result is probably unreliable and naming the remedies: a larger
model (`-m`), an explicit language (`-l`), `--separate-vocals`. The exit code
stays 0 and the LRC is still written. The library prints nothing; callers read
`word_coverage`.

**Evidence** — per song-run on JamendoLyrics, by word coverage:

| Word coverage | Song-runs | Typical per-song median error | Runs with > 25% of lines > 2 s off |
|---|--:|--:|--:|
| below 30% | 29 | 10.45 s | 100% |
| 30–50% | 28 | 1.64 s | 82% |
| 50–70% | 117 | 0.50 s | 36% |
| 70–85% | 187 | 0.49 s | 4% |
| 85% and above | 427 | 0.42 s | 1% |

(788 song-runs: five models, first-30 s and pinned-language runs.) Below 0.70
more than a third of runs go badly wrong; above it almost none do.

### 5. Default model

The default changes from `base` to **`medium`**, everywhere a default is
declared: the CLI `-m`, `syncalong-serve -m`, `create_app(model_name=…)`,
`Transcriber`, `transcribe_audio()` and `align()`. One constant
(`DEFAULT_MODEL`) replaces the six literals.

**Evidence** — JamendoLyrics, 79 songs, whole-song language vote, means over
songs; CPU/GPU times are the existing `docs/benchmarks.md` figures for one
247 s song:

| Model | Median AE | Lines ≤ 0.3 s | Lines > 2 s | Songs with > 25% of lines > 2 s off | CPU | GPU |
|---|--:|--:|--:|--:|--:|--:|
| `base` (today) | 0.79 s | 32% | 18% | 17 | 7 s | 1.1 s |
| `small` | 0.53 s | 36% | 10% | 11 | 30 s | 2.5 s |
| `medium` | 0.41 s | 57% | 8% | 5 | 80 s | 4.8 s |
| `turbo` | 0.61 s | 33% | 8% | 4 | 70 s | 1.9 s |
| `large-v3` | 0.70 s | 21% | 9% | 3 | 76 s | 3.0 s |

`medium`, `turbo` and `large-v3` are about equally robust, but `medium` places lines much more
precisely. The reason is a model-specific early bias in Whisper's word
timestamps: among lines timed from their own words, the median signed error is
−0.09 s for `medium`, against −0.28 s (`base`), −0.31 s (`small`), −0.35 s
(`turbo`) and −0.53 s (`large-v3`); 66% of `medium`'s measured lines land
within 0.3 s, against 39% for `turbo` and 25% for `large-v3`.

**Cost of the change.** A 1.5 GB first-run download instead of 145 MB, about
5 GB of VRAM, and on CPU roughly eleven times `base`'s run time. The docs must
say this plainly and name `-m small` as the faster choice for CPU-only
machines (half of `base`'s gross errors at four times its run time).

**Not chosen.** `turbo`: faster on a GPU, no more accurate, worse timing.
A device-dependent default (one model on GPU, another on CPU): results would
differ between machines for the same command. Correcting each model's bias
with a constant offset: that changes timestamps, which this release does not.

The published accuracy table should also cover `tiny` and `large-v2`, which
were not measured; if `large-v2` turns out clearly better than `medium`, the
docs recommend it for GPU users but the default stays `medium`.

### 6. Documentation corrections

- `docs/benchmarks.md`: remove the match-count tables and the claims drawn
  from them; add the accuracy section (method, table, the line-level caveat).
- `docs/how-it-works.md`: the lyrics prompt only conditions the first 30 s
  window (with `condition_on_previous_text=False` Whisper drops it afterwards);
  describe the language vote; describe measured vs. estimated lines.
- `docs/cli.md` (tuning section), `docs/library.md`, `README.md`: new summary
  output, new result fields, default model, when to pass `-l`.
- `src/syncalong/vocal_separator.py` module docstring: drop "dramatically
  improves alignment accuracy"; say it helps on some material and is measured
  by the accuracy benchmark.
- `benchmarks/README.md`: document `accuracy.py`.
- `CLAUDE.md`: API count, new modules/fields, benchmark command.
- `CHANGELOG.md`: a 2.1.0 entry (Added: benchmark, result fields,
  `transcribe_detailed`, server response fields, coverage warning. Changed:
  language detection, default model, CLI summary text. Fixed: docs claims).

## Constraints the builder must respect

- Python 3.9+, the existing quality gate (`pytest`, `ruff check .`,
  `black --check .`, `pyright src`), Google-style docstrings.
- CI stays torch-free. The existing tests inject `_FakeModel` (no
  `detect_language`) and a fake `whisper` module via `sys.modules`; those tests
  must pass unchanged. The vote's arithmetic (window selection, probability
  averaging) must be unit-tested without torch; so must the benchmark's metric
  functions and its lyric-line ↔ annotation mapping, on synthetic data.
  `benchmarks/accuracy.py` therefore imports whisper/torch lazily.
- Whisper stays a lazy import; `import syncalong` stays light.
- Existing aligner tests must pass unchanged — the timestamps do not move.

## Suggested order

Truthful-results API, then the benchmark, then the language vote, then the
default model. In that order the real benchmark script can still record the
2.0.1 first-30 s baseline before the vote lands; afterwards it cannot.

## Left to the builder

- Internal structure of `benchmarks/accuracy.py`, cache key format, download
  concurrency and retry behaviour, table layout.
- How the vote obtains its mel windows (decode once and reuse, or let Whisper
  decode again), and where the helper lives.
- Private helper names, exact CLI wording, docs prose.
- Whether `transcribe_audio()` grows a detailed sibling (not required).

## Release

Version 2.1.0: the API changes are additive; the behaviour changes (language
detection, default model, stderr text) are called out under "Changed".
