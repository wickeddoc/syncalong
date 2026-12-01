# CLI guide

The `syncalong` console script aligns a lyrics file to an audio file and writes
LRC to standard output. Progress messages go to standard error, so redirecting
stdout gives you a clean `.lrc` file.

```bash
syncalong LYRICS_FILE AUDIO_FILE [options]
```

## Examples

Align a song and print LRC to the terminal:

```bash
syncalong song.txt song.mp3
```

Save the result to a file (progress still shows on stderr):

```bash
syncalong song.txt song.mp3 > song.lrc
```

The default Whisper model is `medium`. On a machine without a GPU, pick a
smaller, faster one:

```bash
syncalong song.txt song.wav -m small
```

Isolate vocals first — worth trying when a track aligns poorly
(requires the [`vocal-separation` extra](installation.md#optional-vocal-separation)):

```bash
syncalong song.txt song.flac --separate-vocals
```

The language is detected from the whole song. Name it to skip the detection
(and to be certain):

```bash
syncalong lied.txt lied.mp3 -l de
```

## Options

| Flag | Description | Default |
| --- | --- | --- |
| `-m, --model` | Whisper model: `tiny`, `base`, `small`, `medium`, `large`, `turbo`, or variants like `small.en` (English-only) and `large-v3`. See [Choosing a model](#choosing-a-model). | `medium` |
| `-l, --language` | Language code (e.g. `en`, `de`, `ja`). Detected from the whole song if omitted. | auto |
| `--separate-vocals` | Run Demucs to isolate vocals before transcription. | off |
| `--no-lyrics-prompt` | Don't feed the lyrics to Whisper as a decoding prompt. | off |
| `--threshold` | Minimum fuzzy-match score (0–100) to accept a word alignment. | `55` |
| `--server` | Transcribe on a remote syncalong server instead of locally (**new in 2.0**); falls back to `$SYNCALONG_SERVER`. | local |
| `--token` | Bearer token for the remote server; falls back to `$SYNCALONG_TOKEN`. | none |

Run `syncalong --help` for the authoritative list.

!!! info "Remote mode is new in 2.0"
    `--server` and `--token` (and the `syncalong-serve` server) are available
    from **syncalong 2.0** onward; 1.x is local-only. See
    [Remote transcription](remote.md).

## Lyrics file format

One lyric line per text line. Blank lines are preserved as instrumental breaks.
Section headers wrapped in brackets or parentheses (like `[Chorus]` or
`(Bridge)`) are detected and kept as structural markers — they aren't matched
against the audio.

```text
[Verse 1]
I walk a lonely road
The only one that I have ever known

[Chorus]
My shadow's the only one that walks beside me
```

!!! tip "Match the performance, not the booklet"
    The closer the lyrics are to what is actually sung — right number of
    repeats, ad-libs included or excluded — the better the alignment. Extra or
    missing words reduce quality.

## Output format

Standard LRC with `[mm:ss.xx]` timestamps, written to stdout:

```text
[00:12.34] I walk a lonely road
[00:15.67] The only one that I have ever known
```

Every sung line receives a timestamp as long as at least one line matched:
lines between two matches are linearly interpolated, and lines before the first
or after the last match are extrapolated from the transcript's start and end.
Those estimated lines look the same in the LRC as measured ones — the summary
on stderr tells you how many there are. See
[How it works](how-it-works.md#measured-vs-estimated) for the details.

## Reading the summary

Progress and the final summary go to **stderr**, so they never end up in the
LRC file:

```text
Language: en (detected, p=0.97)
Done — 30 of 33 sung lines measured, 3 estimated.
```

- **Language** — the language Whisper decoded with: `(detected, p=…)` when
  syncalong worked it out from the song, `(given)` when you passed `-l`, and
  no remark for an English-only model. If it is wrong, the whole result is
  wrong: re-run with `-l`.
- **Measured** lines were timed from their own words, heard in the audio.
- **Estimated** lines were not heard; their time is interpolated between
  neighbours and is often seconds off. A handful is normal; many means trouble.

When Whisper found fewer than 70% of the lyric words in the audio, a warning
follows:

```text
WARNING: only 41% of the lyric words were found in the audio; the timestamps are probably unreliable.
Try another model (-m), an explicit language (-l), or --separate-vocals.
```

The LRC is still written and the exit code is still 0 — the warning is advice,
not an error. Typical causes are the wrong language, lyrics that don't match the
recording (a different version, missing repeats), or vocals buried in the mix.

## Choosing a model

The model decides both how often syncalong gets a line badly wrong and how
precisely it places the lines it gets right. Measured on 79 songs (see
[Benchmarks](benchmarks.md#accuracy)):

| Model | Lines within 0.3 s | Lines > 2 s off | Good for |
| --- | --: | --: | --- |
| `medium` (default) | 56% | 10% | Best timing by a wide margin. Needs about 5 GB of VRAM, or patience on a CPU. |
| `small` | 35% | 9% | CPU-only machines: well under half of `medium`'s run time. |
| `turbo` | 34% | 7% | Fast on a GPU and rarely breaks a song, but places lines about a third of a second early. |
| `large-v2` | 41% | 9% | A GPU with 10 GB of VRAM; second-best timing. |
| `large-v3` | 21% | 9% | Not recommended here: places lines about half a second early. |
| `base`, `tiny` | 33–35% | 17–31% | Quick experiments only. |

`medium` is a 1.5 GB download on first use and runs roughly eleven times slower
than `base` on a CPU — about 80 seconds for a four-minute song on a fast
16-core desktop (plus about 7 for detecting the language, unless you pass
`-l`), and several times that on a laptop. If that is too slow, use
`-m small`, or run Whisper on a GPU machine with
[remote transcription](remote.md).

The English-only variants (`small.en`, `medium.en`) skip language detection
and always decode English.

## Tuning for better results

Start from the summary on stderr (see [Reading the summary](#reading-the-summary)):

- **Wrong language shown?** Pass it explicitly: `-l de`. Detection looks at the
  whole song and is right almost always, but when it is wrong nothing else can
  work.
- **Low word coverage, or many estimated lines?** First check the lyrics
  against the recording: missing repeats, extra verses or a different version
  of the song are the most common cause, and no option fixes them.
- **Vocals buried in the mix?** Try `--separate-vocals` and compare the two
  summaries. On the benchmark it tightened timing a little overall (61% instead
  of 56% of lines within 0.3 s with `medium`) but it helped some songs and hurt
  others, so it is something to try, not a default.
- **One song stubbornly bad?** Try another model on it. On the benchmark, most
  of the songs `medium` got badly wrong came out fine with `turbo`.
- **Lines consistently a little early or late?** That is the model, not your
  lyrics — `medium` has the smallest offset.
- **`--threshold`** decides how similar a heard word must be to a lyric word
  to count as a match (default 55). Lower it if Whisper mishears a lot (strong
  accent, heavy effects); raise it if unrelated words are being matched.
- **GPU acceleration** — if PyTorch is installed with CUDA support, Whisper uses
  the GPU automatically. See [Benchmarks](benchmarks.md#speed) for real
  CPU-vs-GPU timings per model.

## Exit behavior

`syncalong` exits non-zero and prints an error to stderr when the lyrics or
audio file is missing, the lyrics file is empty, Whisper returns no words, or
`--separate-vocals` is requested without Demucs installed.
