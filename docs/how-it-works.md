# How it works

syncalong is a linear pipeline. The lyrics file and the audio file enter from
opposite ends and meet at the aligner:

```
audio file ─► transcribe ─► align ─► format ─► LRC
                              ▲
lyrics file ─► parse ─────────┘
```

## 1. Transcribe

[Whisper](https://github.com/openai/whisper) runs on the audio with
`word_timestamps=True`, producing a list of
[`WordTimestamp`](reference/transcribe.md#syncalong.transcribe.WordTimestamp)
records — each a word plus its start/end time in seconds.

Three decisions make this robust on music:

- **Language from the whole song.** On its own, Whisper detects the language
  from the first 30 seconds — which in music is often an instrumental intro,
  and a wrong language produces a transcript the aligner cannot match. When you
  don't name the language, syncalong instead runs Whisper's language detection
  on up to eight 30-second windows spread across the song and averages the
  probabilities. On the [accuracy benchmark](benchmarks.md#accuracy) this cuts
  wrong-language songs from roughly one in eight to almost none. Naming the
  language (`-l` / `language=`) skips the detection; English-only models
  (`small.en`, …) always decode English.
- **Lyrics as a decoding prompt.** The beginning of your lyrics is passed to
  Whisper as an `initial_prompt`, biasing the decoder toward the correct words.
  Its reach is limited: because each 30-second window is decoded independently
  (next point), the prompt only conditions the **first** window of the song.
  (Disable with `--no-lyrics-prompt` / `use_lyrics_prompt=False`.)
- **No conditioning on previous text.** `condition_on_previous_text=False`
  avoids the repetition/hallucination loops Whisper is prone to on songs with
  repeated choruses.

!!! info "This is the only stage that can move off the client"
    Transcription (Whisper, and optional Demucs) is the sole GPU-heavy step, so
    it's the one syncalong can offload to a server. With `--server` /
    [`RemoteTranscriber`](reference/remote.md#syncalong.remote.RemoteTranscriber)
    the audio is uploaded and the server returns the same `WordTimestamp`
    records described here. **Every step from normalization onward always runs
    on the client** — the aligner and formatter never touch the network. See
    [Remote transcription](remote.md).

## 2. Normalize

Both the lyrics and the transcript pass through the **same**
[`normalize()`](reference/textnorm.md#syncalong.textnorm.normalize) function, so
the two sides of the aligner compare like with like. Normalization lowercases,
strips accents, and collapses whitespace. Apostrophes are deleted so
contractions stay a single token (`don't` → `dont`), while other punctuation
becomes a word boundary so hyphenated compounds split the way Whisper
transcribes them (`déjà-vu` → `deja vu`).

Sharing one normalizer is a deliberate design rule: if the lyric side and the
transcript side normalized differently, fuzzy matching would silently degrade.

## 3. Align

A Needleman–Wunsch-style
[dynamic-programming aligner](reference/align.md#syncalong.align.align_lyrics_to_transcript)
finds the optimal **monotonic** mapping between the flat list of lyric words and
the flat list of transcript words. Word similarity is scored with
[rapidfuzz](https://github.com/rapidfuzz/RapidFuzz) (a Levenshtein ratio, 0–100,
cached because song vocabularies repeat heavily); pairs scoring below the
`threshold` (default 55) are treated as non-matches.

Two properties matter:

- **Order preservation.** Lyric word 5 can't match a transcript word that comes
  before word 4's match. This is what stops repeated choruses from collapsing
  onto the same audio segment.
- **Fuzzy tolerance.** A mishearing like `runnin'` vs `running` still scores
  well above threshold, so minor Whisper errors don't break the line.

The complexity is `O(N·M)` in the number of lyric and transcript words — a few
milliseconds for a typical song.

## 4. Map to lines and fill gaps

Each lyric line takes the timestamp of its **earliest matched word** — these
are the **measured** lines. Then two passes give every other sung line an
**estimated** time, because untagged lines are dropped by many LRC players:

- **Interpolation.** An unmatched line sitting between two matched lines gets a
  linearly interpolated timestamp.
- **Extrapolation.** Unmatched lines before the first match or after the last
  one are extrapolated using the transcript's start and end times as virtual
  anchors.

As long as at least one line matched, every non-blank line comes out timed.

### Measured vs. estimated

The two kinds of timestamp are not equally trustworthy. A measured line was
heard in the audio; an estimated line is a guess that the singer spread the
missing lines evenly between two anchors — and a line usually went unmatched
precisely because something unusual happens there (an instrumental break, a
passage Whisper could not transcribe). On the
[accuracy benchmark](benchmarks.md#accuracy), most estimated lines are more
than two seconds off, against a few percent of measured ones.

That is why syncalong reports them separately:

- the CLI summary reads `Done — 30 of 33 sung lines measured, 3 estimated.`;
- [`AlignmentResult`](reference/pipeline.md#syncalong.pipeline.AlignmentResult)
  carries `measured`, `estimated` and, per line, a
  [`TimedLine`](reference/align.md#syncalong.align.TimedLine) with its
  `source` (`"matched"`, `"interpolated"` or `"extrapolated"`) and the number
  of words that matched;
- `word_coverage` — the share of lyric words found in the transcript — sums up
  how much of the song was heard at all. Below about 70% results are often
  unreliable, and the CLI prints a warning.

The LRC output itself is the same either way: estimated lines keep their time
tags.

## 5. Format

Finally the timed lines are rendered as an LRC document by
[`format_lrc()`](reference/formatter.md#syncalong.formatter.format_lrc), with
`[mm:ss.xx]` tags (rounded to centiseconds, carrying correctly across the
minute boundary). Blank lines are preserved to keep the song's visual
structure.

## Why forced alignment instead of recognition?

Because you already have the lyrics. Open-ended speech-to-text on music is
error-prone; treating the known lyrics as ground truth and solving only the
*timing* problem is far more reliable. syncalong never has to guess *what* is
sung — only *when*.
