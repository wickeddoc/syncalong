# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Server container image.** `ghcr.io/wickeddoc/syncalong-server` packages
  the server half (Whisper, Demucs, ffmpeg, PyTorch with CUDA 13) for NVIDIA
  GPUs, on Debian stable with Python 3.13. It is configured through
  environment variables (`SYNCALONG_TOKEN`, `SYNCALONG_MODEL`,
  `SYNCALONG_DEVICE`, …), keeps model weights in a `/cache` volume, refuses to
  start without an access token (unless told that is intended) or when it was
  told to use a GPU it cannot see — each with a clear message — and is built,
  smoke-tested end to end and published for every release. Its
  dependencies are pinned to the versions the accuracy benchmarks ran with.
  See the [Docker & Unraid guide](https://syncalong.readthedocs.io/en/latest/docker/).
- **Unraid template** for that image (`unraid/`), with the GPU settings, a
  masked token field and the model cache on the appdata share. Unraid's
  **Use Tailscale** switch works with it, with nothing to add by hand: the
  container starts as root, which Unraid's Tailscale set-up requires, and the
  image then hands the server (and its health check) over to `nobody:users`
  (uid 99 / gid 100) before it starts — the server never runs as root. Start
  it with `--user 99:100` for a container without root at all. Tailscale's
  login is kept
  in a folder of its own that only root can read, apart from the model cache,
  so the server cannot touch what Tailscale's service (which stays root)
  loads; the container refuses to start with that folder anywhere the server
  could reach it.

## [2.1.0] — 2026-12-01

The 2.1 release is about **reliability**: syncalong can now measure its own
accuracy, no longer mis-detects the language of songs with an intro, and tells
you honestly which lines it actually heard. Alignment itself is unchanged — the
same transcript still produces the same timestamps.

### Upgrading from 2.0

No code changes are required: every 2.0 call keeps working, and 2.0 clients and
servers interoperate with 2.1 ones. Four things are different:

- **Python 3.11 or newer is required** (was 3.9). On Python 3.9 or 3.10, both
  past their end of life, `pip` keeps installing syncalong 2.0.1.
- **The first run downloads the `medium` model (about 1.5 GB)** and runs slower
  than before, especially on a CPU. Pass `-m base` (or `model_name="base"`) to
  keep the old model, or `-m small` as a faster middle ground. A server started
  as `syncalong-serve` without `-m` now loads `medium` too.
- **The CLI's closing line on stderr reads differently** (see *Changed*). If a
  script parses `N/M lines matched`, update it — or better, use the library's
  `measured` and `word_coverage`.
- **Songs may come out in a different language than before** — the one they are
  actually sung in. Whole-song detection replaces Whisper's first-30-seconds
  guess; pass `-l` to pin a language as before.

### Added

- **Accuracy benchmark** (`benchmarks/accuracy.py`). Runs the real pipeline over
  the public JamendoLyrics dataset (79 songs, four languages, hand-annotated
  line timings) and reports line-start error per Whisper model: mean and median
  absolute error, share of lines within 0.3 s, gross errors (> 2 s), and more.
  The dataset is downloaded into `~/.cache/syncalong/` at run time and never
  committed. Results are on the
  [benchmarks page](https://syncalong.readthedocs.io/en/latest/benchmarks/).
- **Measured vs. estimated lines.** `AlignmentResult` gains `measured` (lines
  timed from their own words), `estimated` (lines interpolated or extrapolated
  from neighbours — often seconds off), `sung`, `word_coverage` (share of lyric
  words found in the audio), `language`, and `lines` (per-line detail). New
  public names: `TimedLine`, `align_lines()` and `Transcription`.
- **`transcribe_detailed()`** on `Transcriber` and `RemoteTranscriber`: like
  `transcribe()`, but returns a `Transcription` with the language Whisper
  decoded with and, when it was detected, its probability.
- **Server:** the `/transcribe` response carries `language` and
  `language_probability`. Purely additive — 2.0 clients and servers keep
  working with 2.1 counterparts.
- **Low-coverage warning.** When fewer than 70% of the lyric words were found
  in the audio, the CLI warns on stderr that the timestamps are probably
  unreliable and names the remedies. The LRC is still written and the exit
  code stays 0. The library never prints; read `word_coverage`.
- **Release notes on GitHub.** Each GitHub Release now lists that version's
  changes: the release workflow publishes this file's section for the tagged
  version as the release notes (`scripts/release_notes.py`), and refuses to
  release a tag that has no section here.

### Changed

- **Language detection uses the whole song.** When no language is given,
  syncalong averages Whisper's language probabilities over up to eight
  30-second windows spread across the file instead of relying on the first 30
  seconds (in music, often an intro). On the benchmark this cuts wrong-language
  songs from 9–13 of 79 to 0–2 for every model from `base` up, and removes a
  third to a half of the gross errors for `small` and larger. An explicit `-l`
  / `language=` skips the detection, and English-only models decode English.
- **The default Whisper model is now `medium`** (was `base`), everywhere a
  default is declared: `syncalong -m`, `syncalong-serve -m`, `align()`,
  `Transcriber()`, `transcribe_audio()` and `create_app()`. On the benchmark
  `medium` places 56% of lines within 0.3 s of the truth, against 33% for
  `base`, with 10% instead of 17% of lines more than 2 s off. The cost:
  a 1.5 GB first-run download, about 5 GB of VRAM, and roughly eleven times
  `base`'s run time on a CPU. Pass `-m small` for a faster CPU run, or
  `-m base` for the old default. `medium` is the most *precise* model, not the
  most *robust* one: it badly mis-times 7–8 of the benchmark's 79 songs, where
  `turbo` does so on 2–3 — but `turbo` places only 34% of lines within 0.3 s.
  If a song comes out wrong, `-m turbo` is worth a try.
- **Minimum Python is 3.11** (was 3.9); 3.9 and 3.10 have reached end of life.
  The suite is tested on 3.11, 3.12 and 3.13, and 3.13 — the Python of Debian
  stable — is the reference version used for linting, docs and release builds.
- **CLI summary.** The closing line on stderr changes from
  `Done — 33/40 lines matched.` to the language used and
  `Done — 30 of 33 sung lines measured, 3 estimated.` stdout (the LRC) is
  unchanged.
- `AlignmentResult.matched` keeps its value but is now documented precisely:
  it counts every line that has a timestamp, *including estimated ones*, so it
  cannot distinguish a good result from a bad one. Use `measured`.
- `benchmarks/benchmark.py` reports speed only; its "Matched" column is gone.

### Security

- **The server checks the token before it reads a request.** With a token set
  (`--token` / `SYNCALONG_TOKEN`), 2.0 still received and parsed an upload
  before answering `401`, so anyone who could reach the port could make the
  server store arbitrarily large files — in memory, where `/tmp` is a tmpfs.
  Requests without the token are now turned away before their body is read.
- **The API pages need the token too.** `/docs`, `/redoc` and `/openapi.json`
  were served to everyone; now only `GET /health` is open.
- **`syncalong-serve` warns when it is open to the network:** started on a
  non-local address without a token, it says so on stderr. Set
  `SYNCALONG_TOKEN` on the server and on its clients — see the
  [remote guide](https://syncalong.readthedocs.io/en/latest/remote/#auth-exposure).

### Fixed

- **Documentation claims that rested on the match count.** The benchmarks page
  concluded that every model placed lines equally well and that vocal
  separation made no difference, from a count that is the same for a perfect
  and a badly wrong result. Those sections are replaced by measured accuracy.
- The docs said the lyrics prompt biases Whisper "toward the correct words";
  it only conditions the first 30 seconds of a song.
- The vocal-separation docstring no longer claims it "dramatically improves"
  accuracy.

## [2.0.1] — 2026-07-24

### Fixed

- **Memory/disk leak in long-running processes using vocal separation.**
  Demucs output directories were only removed at process exit (`atexit`), so a
  long-running `syncalong-serve` (or any long-lived `Transcriber`) leaked the
  full-length stem WAVs of every `separate_vocals` request — on a tmpfs `/tmp`
  (RAM-backed, the default on many Linux distributions) this fills **memory**,
  not disk, and can eventually trigger the kernel OOM killer.
  `Transcriber.transcribe()` now reclaims the separation directory immediately
  after transcription (also on failure), failed Demucs runs clean up their
  output directory right away, and the `atexit` registration remains only as a
  backstop for one-shot CLI runs and crashes. New
  `syncalong.vocal_separator.cleanup_separation()` exposes the early cleanup
  for callers that invoke `separate()` directly.

## [2.0.0] — 2026-07-23

The 2.0 release introduces a **client/server architecture**. syncalong's only
GPU-heavy stage — Whisper transcription (plus optional Demucs) — can now run on
a separate machine while a thin, torch-free client parses lyrics, aligns, and
writes LRC. To make that split possible, Whisper is no longer a core dependency.

### Upgrading from 1.x

- **Local CLI / library users:** `pip install syncalong` is now thin and
  **torch-free**, so it no longer transcribes on its own. Reinstall with the new
  extra to keep transcribing locally: `pip install "syncalong[whisper]"`.
  Nothing else about local use changes — the same commands and the same
  `align()` / `Transcriber` API keep working. The CLI now exits with an install
  hint if you run it locally without the `whisper` extra.
- **New thin-client + server users:** run `syncalong-serve` on a GPU box
  (`pip install "syncalong[server]"`) and point clients at it with `--server URL`
  (CLI) or [`RemoteTranscriber`](https://syncalong.readthedocs.io/en/latest/reference/remote/)
  (library). The client needs neither Whisper nor ffmpeg. See the
  [remote transcription guide](https://syncalong.readthedocs.io/en/latest/remote/).

### Added

- **Transcription server (`syncalong-serve` / `syncalong.server`).** A FastAPI
  app exposing `GET /health` and `POST /transcribe`, loading the Whisper model
  once and reusing it for every request. Installed by the new `server` extra.
  `create_app()` is importable for embedding the server in a larger ASGI app.
- **`RemoteTranscriber` (stdlib-only client).** A drop-in replacement for
  `Transcriber` that uploads audio to the server over HTTP and returns the word
  timestamps it computes; alignment still runs locally on the client. Added to
  the public API (`syncalong.RemoteTranscriber`).
- **Remote-mode CLI flags.** `--server URL` transcribes on a remote server
  instead of locally, and `--token` supplies a bearer token; both fall back to
  `$SYNCALONG_SERVER` / `$SYNCALONG_TOKEN`. In remote mode `-m/--model` is
  ignored (the server chooses the model).
- **Server-side vocal separation.** The `separate_vocals` request flag runs
  Demucs on the server; `syncalong-serve --no-vocal-separation` rejects it.
- **Optional shared-token auth.** Setting a token (flag or `$SYNCALONG_TOKEN`)
  requires `Authorization: Bearer <token>`; wrong/missing tokens get HTTP 401.
- **Documentation.** A remote transcription guide, an HTTP API contract, a
  `syncalong.server` API-reference page, and a CPU-vs-GPU benchmarks page backed
  by a reusable `benchmarks/` harness.

### Changed

- **BREAKING:** `openai-whisper` moved from a core dependency to the new
  `whisper` extra. `pip install syncalong` is now thin (torch-free); install
  `syncalong[whisper]` for local transcription, or `syncalong[server]` to run
  the server. Existing local CLI use now needs `pip install "syncalong[whisper]"`.

### Fixed

- **Vocal separation on current torch.** The `vocal-separation` extra now pulls
  in `torchcodec`, which recent torchaudio requires to save Demucs output —
  without it, `--separate-vocals` failed at write time
  (`TorchCodec is required for save_with_torchcodec`).

## [1.0.0] — 2026-07-21

First public release — the initial version published to PyPI.

### Added

- Forced alignment of plain-text lyrics to audio, exported as LRC.
- Command-line tool (`syncalong` console script) with options for model size,
  language, fuzzy-match threshold, optional vocal separation, and lyrics
  prompting.
- Library API: `align()` returning a structured `AlignmentResult`,
  `align_to_lrc()` convenience wrapper, and a reusable `Transcriber` that loads
  the Whisper model once for batch processing.
- Type-driven `lyrics` argument (`Path` = file, `str` = text,
  `list[LyricLine]` = pre-parsed).
- Optional Demucs-based vocal separation via the `vocal-separation` extra.
- `py.typed` marker and a curated, typed public API.
- Google-style docstrings across the codebase and a MkDocs Material +
  mkdocstrings documentation site.

## [0.1.0] — 2026-07-19

Initial development tag — never published to PyPI. The feature set above was
first released publicly as 1.0.0.

[Unreleased]: https://github.com/wickeddoc/syncalong/compare/v2.1.0...HEAD
[2.1.0]: https://github.com/wickeddoc/syncalong/compare/v2.0.1...v2.1.0
[2.0.1]: https://github.com/wickeddoc/syncalong/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/wickeddoc/syncalong/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/wickeddoc/syncalong/compare/v0.1.0...v1.0.0
[0.1.0]: https://github.com/wickeddoc/syncalong/releases/tag/v0.1.0
