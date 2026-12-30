# CLAUDE.md

## Project Overview

**syncalong** is a Python library and CLI tool that performs forced alignment of plain-text lyrics against an audio file and outputs timestamped lyrics in LRC format. It uses OpenAI's Whisper for word-level speech-to-text, then a dynamic-programming sequence aligner to map transcript words back onto the original lyric lines. The same pipeline is usable two ways: the `syncalong` console script, or the importable package API (`syncalong.align()`, `syncalong.Transcriber`, …) for embedding in other projects.

## Architecture

The package lives in `src/syncalong/` with ten modules forming a linear pipeline:

```
audio file ─► transcribe.py ─► align.py ─► formatter.py ─► LRC stdout
                                  ▲
lyrics file ─► lyrics.py ─────────┘
```

- `cli.py` — Argparse CLI and orchestration. Entry point: `main()`. Registered as `syncalong` console script.
- `lyrics.py` — Parses a plain-text lyrics file into `LyricLine` dataclasses. Detects section headers like `[Chorus]` and `(Bridge)` as blank lines. Also builds the Whisper `initial_prompt` from the lyric text (`lyrics_prompt()`).
- `textnorm.py` — Shared `normalize()` (lowercase, strip accents, collapse whitespace; apostrophes deleted so contractions stay one token, other punctuation becomes a word boundary so hyphenated compounds split) used by both `lyrics.py` and `transcribe.py` so the two sides of the aligner normalize identically.
- `transcribe.py` — The `Transcriber` class loads a Whisper model once (`whisper.load_model()`) and exposes `.transcribe()` (with `word_timestamps=True`, `condition_on_previous_text=False`, and an optional lyrics `initial_prompt`), returning `WordTimestamp` dataclasses. `.transcribe_detailed()` does the work and returns a `Transcription` (words + `language` + `language_probability`); `.transcribe()` returns its `.words`. When no language is given it is detected by a **whole-song vote**: `detect_language` probabilities averaged over up to 8 thirty-second windows (`_window_starts`, `_spaced_indices`, `_vote` are pure and unit-tested; `_language_window_probs` is the only whisper-touching piece). The vote only runs for a real multilingual Whisper model (`is_multilingual is True`, checked by identity so a `MagicMock` stand-in never reaches Whisper); any other model object is called exactly as before. `detailed_transcription(transcriber, …)` is the one place that decides between `transcribe_detailed` and plain `transcribe` — it falls back to `transcribe()` for duck types and whenever `transcribe` was overridden in a subclass, patched on the class, or stubbed on the instance (`_stock_transcribe` records the stock delegate for that check). `DEFAULT_MODEL` (`medium`) is the single source of every model default. A long-running caller reuses one `Transcriber`; `transcribe_audio()` is a thin one-shot wrapper over it (unchanged API). The heavy whisper import stays lazy inside `Transcriber.__init__` (reached only when no model is injected), so `import syncalong` never pulls in whisper.
- `remote.py` — stdlib-only `RemoteTranscriber`, same `.transcribe()` / `.transcribe_detailed()` interface as `Transcriber`, but uploads audio to a syncalong server over HTTP (`urllib`) and returns the word timestamps it computes. Lets a thin client (no Whisper, no GPU) drive the same `align()` pipeline.
- `server.py` — FastAPI `create_app` + `/health` + `/transcribe`. Auth is one shared bearer token (`--token` / `SYNCALONG_TOKEN`), enforced by an HTTP **middleware** for every path except `/health` — deliberately not inside the endpoint, because FastAPI parses the whole upload before an endpoint or dependency runs, which would let a tokenless client make the server store huge files. The gate takes the path from the raw ASGI scope (`_route_path`), **never from `request.url`**: older Starlette rebuilds that URL from the client's `Host` header, so `Host: x/health?` would make `POST /transcribe` look like `/health`. `/transcribe` also re-checks the token through a dependency, as a second, path-independent layer. `syncalong-serve` warns when it binds a non-loopback address without a token. (Response: `words`, `model`, plus `language` / `language_probability` since 2.1 — additive, so old clients and servers interoperate), model loaded lazily/once. Only imported by `syncalong.cli.serve_main` and the `syncalong-serve` console script (the `server` extra); never imported by the package root, so `import syncalong` never pulls in fastapi.
- `align.py` — Core algorithm. Needleman–Wunsch-style DP over the flat lyric word list × transcript word list. Uses `rapidfuzz.fuzz.ratio` for fuzzy word scoring (falls back to `difflib`; scores are `functools.cache`d since song vocabularies repeat heavily). Enforces monotonic alignment so repeated sections don't cross-match. Interpolates timestamps linearly for unmatched lines between matched anchors, and extrapolates lines before the first / after the last anchor from the transcript's start and end times. Public API: `align_lines()` returns one `TimedLine` per lyric line (timestamp, `source` = `matched`/`interpolated`/`extrapolated`, `matched_words`); `align_lyrics_to_transcript()` is its `(line, timestamp)` view.
- `formatter.py` — Converts `list[tuple[LyricLine, float | None]]` to LRC string. Timestamps formatted as `[mm:ss.xx]`.
- `vocal_separator.py` — Optional module, only imported when `--separate-vocals` is passed. Shells out to `demucs` via subprocess to isolate vocals before transcription. Progress streams to stderr (stdout stays clean for LRC). The temp output dir is reclaimed per call: `Transcriber.transcribe()` calls `cleanup_separation()` right after transcribing (critical for the long-running server — on a tmpfs `/tmp` leaked stems accumulate in RAM), failures clean up immediately, and an `atexit` backstop covers one-shot CLI runs and crashes.
- `pipeline.py` — High-level library facade. `align()` runs the whole lyrics+audio → `AlignmentResult` pipeline (`.timed_lines`, `.lrc`, `.matched`, `.total`, and the truthful fields `.lines`, `.measured`, `.estimated`, `.sung`, `.word_coverage`, `.language`; `build_result()` derives them all from `align_lines()` output and is shared with the CLI); its `lyrics` argument is type-driven (`Path` = read a file, `str` = lyrics text, `list[LyricLine]` = already parsed). `align_to_lrc()` returns just the LRC string. `separate_vocals=True` raises `ModuleNotFoundError` when demucs is absent (library-appropriate, vs the CLI's `sys.exit`). Both are re-exported from the package root alongside the building blocks; the CLI keeps its own orchestration so its stderr/exit behavior is unchanged.

## Key Design Decisions

- **Forced alignment, not open recognition.** We already know the lyrics; the aligner just needs to find *when* each word occurs. This is more robust than STT → fuzzy search.
- **Monotonic DP alignment.** The mapping must be order-preserving — word 5 in the lyrics can't match a transcript word that comes before word 4's match. This prevents repeated choruses from collapsing onto the same audio segment.
- **Fuzzy matching threshold.** Default 55 (configurable via `--threshold`). Below this score, a word pair is treated as non-matching. This tolerates Whisper mishearing ("runnin" vs "running") without accepting garbage matches.
- **Gap interpolation and edge extrapolation.** If lines A and C are matched but B is not, B gets a linearly interpolated timestamp. Unmatched lines before the first match / after the last are extrapolated using the transcript's start and end as virtual anchors. Untagged lines are dropped by many LRC players, so every sung line should get a timestamp as long as at least one line matched.
- **Measured vs. estimated, reported honestly.** `matched` counts every line that has a timestamp, estimated ones included, so it cannot tell a good result from a bad one. `measured` / `estimated` / `word_coverage` can: estimated lines are usually seconds off, and word coverage below 0.70 (`cli.LOW_COVERAGE_THRESHOLD`) triggers a CLI warning. The LRC output is the same either way.
- **Language from the whole song.** Whisper's own detection looks at the first 30 s only (often an intro) and picks the wrong language on roughly one song in eight on the benchmark; the probability vote over the whole file fixes nearly all of them. An explicit `-l` / `language=` skips it.
- **Accuracy is measured, not assumed.** `benchmarks/accuracy.py` scores line starts against JamendoLyrics (79 songs, 4 languages). Any change to transcription or alignment should be judged by it. The dataset is cached outside the repo (`~/.cache/syncalong/jamendolyrics/`) because most of its audio is NonCommercial — never commit audio, lyrics, or anything derived from them.
- **Library-first, CLI-preserving.** The package exposes a curated public API (`__init__.py` + `__all__`, 18 names) and ships a `py.typed` marker. A reusable `Transcriber` lets a long-running consumer (e.g. a jukebox) load the Whisper model once; `align()` returns structured per-line timestamps (`AlignmentResult`), not just an LRC blob. The CLI is a thin layer over the same building blocks and its behavior is unchanged.

## Commands

```bash
# Install dev + docs tooling in editable mode
pip install -e ".[dev,docs]"

# Install with optional vocal separation
pip install -e ".[vocal-separation]"

# Quality gate (mirrors CI — all four must pass)
python -m pytest tests/ -v
ruff check .
black --check .
pyright src

# Build & preview the docs site
mkdocs serve          # live preview at http://127.0.0.1:8000
mkdocs build --strict # what CI runs

# Build the package
python -m build       # sdist + wheel into ./dist

# Run the tool
syncalong lyrics.txt song.mp3
syncalong lyrics.txt song.wav -m small --separate-vocals > output.lrc

# Accuracy benchmark (needs the whisper extra; downloads JamendoLyrics once)
python benchmarks/accuracy.py --models medium --device cuda

# Remote transcription: run Whisper on a GPU box, keep the client thin
syncalong-serve --model medium --host 0.0.0.0 --device cuda   # on the GPU box
syncalong lyrics.txt song.mp3 --server http://gpu-box:8000 > song.lrc
```

### Library use

```python
import syncalong
from pathlib import Path

tx = syncalong.Transcriber()                    # load the model once (medium), reuse it
# lyrics: Path → read a file; str → lyrics text; list[LyricLine] → pre-parsed
res = syncalong.align(Path("lyrics.txt"), "song.mp3", transcriber=tx)
res.timed_lines         # [(LyricLine, 12.3), ...]   per-line timestamps
res.lrc                 # "[00:12.30] ..."           formatted LRC document
res.measured, res.sung  # 28, 30   sung lines actually heard in the audio
res.word_coverage       # 0.93     share of lyric words found (< 0.7 = unreliable)
res.language            # "en"     language Whisper decoded with

# one-liner when you only want the LRC text:
lrc = syncalong.align_to_lrc(Path("lyrics.txt"), "song.mp3", transcriber=tx)
```

## Dependencies

Runtime (core, always installed):

- `rapidfuzz` — fast fuzzy string matching for the aligner

`openai-whisper` is **not** a core dependency — it moved to the `whisper`
extra so a bare `pip install syncalong` stays thin and torch-free. Install it
locally, or run Whisper on a separate GPU box via the `server` extra and talk
to it with `RemoteTranscriber`/`--server` (see `remote.py`/`server.py` above).

Optional-dependency groups (`pyproject.toml`):

- `whisper` — `openai-whisper` (local transcription; pulls in PyTorch)
- `server` — `openai-whisper`, `fastapi`, `uvicorn[standard]`,
  `python-multipart` (the `syncalong-serve` GPU-side server)
- `vocal-separation` — `demucs`, `torchcodec` (vocal isolation from Meta;
  `torchcodec` is Demucs's audio I/O backend on modern torchaudio — separation
  fails to save without it)
- `dev` — `pytest`, `ruff`, `black`, `pyright`, `build`, `twine`, plus
  `fastapi`/`httpx`/`uvicorn`/`python-multipart` for testing `server.py`
  torch-free
- `docs` — `mkdocs-material`, `mkdocstrings[python]`

System dependency: `ffmpeg` must be installed wherever Whisper actually runs
(the local machine with the `whisper` extra, or the `server` box).

## Release, Packaging & Documentation

- **Versioning is tag-driven.** `setuptools-scm` derives the version from the
  latest git tag — there is **no** hardcoded version in the source. Tag `v0.1.0`
  → version `0.1.0`; commits after a tag → `0.1.1.devN+g<hash>`. `__version__`
  is read at runtime from installed metadata (`importlib.metadata.version`).
  To release, give the version its own dated `## [X.Y.Z]` section in `CHANGELOG.md` (plus its compare link at the bottom), then `git tag -a vX.Y.Z && git push --tags`.
- **CI** (`.github/workflows/ci.yml`, on push/PR): a `quality` job (ruff, black
  `--check`, `pyright src`), a `test` matrix (Python 3.11–3.13), and a strict
  `docs` build. CI is intentionally **torch-free** — the test suite injects a
  fake Whisper model, and pyright resolves everything except the lazy
  `import whisper` (which carries a `# type: ignore[import-not-found]`). This
  keeps CI fast and avoids torch/Python-version flakiness.
- **Release** (`.github/workflows/release.yml`, on `v*.*.*` tag): builds the
  sdist + wheel, publishes to PyPI via **Trusted Publishing (OIDC)** — no stored
  token — then creates a GitHub Release with the artifacts attached. The release notes are the tagged version's section of `CHANGELOG.md`, extracted (and unwrapped) by `scripts/release_notes.py` in the first build step — a tag with no changelog section fails there, before anything is published. Preview with `python scripts/release_notes.py vX.Y.Z`. PyPI must
  have a trusted publisher configured for this repo + `release.yml` + the `pypi`
  environment.
- **Docs** are MkDocs Material + mkdocstrings (`mkdocs.yml`, `docs/`), published
  on ReadTheDocs (`.readthedocs.yaml`). The API reference is generated from the
  Google-style docstrings; mkdocstrings reads the source statically from `src/`
  (via `paths: [src]`), so the docs build never installs whisper/torch either.
- **Server container image** (`docker/`, published as
  `ghcr.io/wickeddoc/syncalong-server`). `docker/Dockerfile` builds on
  `python:3.13-slim-trixie` and installs a *released* syncalong from PyPI
  (`--build-arg SYNCALONG_VERSION=X.Y.Z`) under `docker/constraints.txt`, a
  lock generated with `uv pip compile` from `docker/requirements.in` that pins
  the ML stack to the versions the accuracy benchmarks ran with (PyTorch 2.11
  on **CUDA 13** → host driver ≥ 580, GTX 16 / RTX 20 series or newer).
  `docker/entrypoint.sh` maps `SYNCALONG_*` environment variables to
  `syncalong-serve` flags, **refuses to start unless the `SYNCALONG_TOKEN`
  environment variable is set** or `SYNCALONG_ALLOW_UNAUTHENTICATED=true` (the
  image fails closed; the bare CLI only warns). That check reads the environment
  only and deliberately never interprets `--token`/`--host` arguments — a second
  reading of what argparse will decide would be a way round it; it is sound
  because an empty `--token` falls back to the environment's token
  (`test_an_empty_token_argument_cannot_remove_the_environments_token`). It also
  checks that `/cache` (model weights) is writable and,
  when `SYNCALONG_DEVICE=cuda`, that PyTorch can actually see a GPU — failing
  with instructions instead of a traceback. The server runs as 99:100
  (Unraid's nobody:users). That uid has no `/etc/passwd` entry in the image, so
  the Dockerfile sets `LOGNAME`/`USER`: PyTorch calls `getpass.getuser()` when
  Demucs saves its stems and fails without a name (the first CI build's smoke
  test caught exactly this). **The container starts as root — the Dockerfile
  deliberately has no `USER` — and the entrypoint re-executes itself through
  `setpriv` as 99:100** as its very first step — before the checks, the
  server, or a command run in the server's place — and the container stops if
  that fails; nothing it starts is ever root. `docker/healthcheck.sh` (the
  image's `HEALTHCHECK`, which Docker runs as root) drops to 99:100 the same
  way and runs `python -I`. `--user 99:100` gives a container that never has
  root. Root start exists for Unraid's "Use Tailscale" switch: Unraid replaces
  the entrypoint with a hook that must be root to install and start Tailscale
  and then runs ours. It is the image's default, not a `--user 0:0` in the
  template, because Unraid keeps its own copy of an installed container's
  settings and a container without the parameter kept failing with "No root
  privileges!". The hook also needs a persistent state directory and only
  guesses `/config` and `/data`, hence `ENV TAILSCALE_STATE_DIR` in the
  Dockerfile. **Whatever root reads must stay out of uid 99's reach** (Tailscale
  keeps running as root next to the server): the state directory is
  `/var/lib/syncalong-tailscale`, never inside `/cache`, and the entrypoint
  makes it root-only (`chown 0:0`, `chmod 700`, refusing a symlink) before the
  handover, because Unraid creates mapped host folders for 99:100 — and stops
  the container when any folder above it is not root's and root-writable only
  (Unraid's *Tailscale State Directory* setting can point it elsewhere); and `HOME` /
  `XDG_CACHE_HOME` are exported by the entrypoint *after* the handover instead
  of `ENV` in the Dockerfile, because the hook runs as root with the image's
  environment (`wget` reads `~/.wgetrc`). The smoke test starts the image both
  ways (default, and `--user 99:100`) and checks process 1's uid, the model's
  place in `/cache`, the state directory's owner and mode, and that the health
  check passes. `docker/smoke-test.sh` is an end-to-end check
  (health, token, transcription, vocal separation) against an image or, with
  `SMOKE_URL`, a running server.
- **Image publishing** (`.github/workflows/docker.yml`): called by the release
  workflow after PyPI, runnable by hand for any released version, and build-only
  on pull requests touching `docker/`. It builds, runs the smoke test on the
  CPU, then pushes — **only from the default branch or a `v*` tag**; a manual
  run from another branch stops after the test. It deliberately uses **plain
  `docker` commands and no third-party actions**, and passes every input
  through `env:` — keep it so.
- **Unraid** (`unraid/syncalong-server.xml` + icon, and `ca_profile.xml` at the
  repo root, which Community Applications requires there). The template's
  *Extra Parameters* are `--runtime=nvidia` only — no `--user`, which could
  only break the Tailscale switch (see the image's root start above) — and its
  *Tailscale state* path maps a host folder of its own — a sibling of the model
  cache's folder, never inside it. `tests/test_docker.py`
  checks the template against the image and the store's formal rules;
  `unraid/README.md` has the submission steps. Neither the image nor the GPU
  path can be exercised in CI or without a Docker daemon — the smoke test on a
  real host is the proof.
- **License:** MIT (`LICENSE`), declared with the PEP 639 SPDX expression
  `license = "MIT"` in `pyproject.toml`.
- **Copyrighted audio never ships.** The git-ignored `test/` directory holds
  local audio fixtures; the sdist file list (via setuptools-scm) only includes
  git-tracked files, so nothing under `test/` can leak into a release.

## Testing

Tests are in `tests/` (`test_core.py`, `test_language_vote.py`, `test_accuracy_benchmark.py`, `test_release_notes.py`, `test_docker.py`, `test_remote.py`, `test_server.py`). They exercise the text pipeline (parsing, scoring, DP alignment, formatting) and the library API with synthetic `WordTimestamp` data and an injected fake Whisper model — no audio files or real Whisper model needed. Run with `pytest`.

Test classes:
- `TestParseLyrics` / `TestParseLyricsText` — lyrics file and in-memory text parsing, blank lines, section headers, punctuation, normalization
- `TestLyricsPrompt` — Whisper prompt building and truncation
- `TestTranscribeOptions` — transcription option defaults and CLI prompt flag
- `TestTranscriber` — model reuse via an injected fake model (no real Whisper load), option forwarding, and `transcribe_audio` delegation
- `TestWordScore` — fuzzy similarity scoring
- `TestDPAlign` — DP alignment with exact matches, extra transcript words, fuzzy matches, empty inputs
- `TestAlignLyricsToTranscript` — end-to-end alignment, repeated-chorus monotonicity, gap interpolation, edge extrapolation
- `TestAlignLines` — per-line `source` / `matched_words`, and that the tuple API is a view of `align_lines()`
- `TestTranscriptionDetail` — `transcribe_detailed()` language reporting and the `detailed_transcription()` fallback rules (plain duck types, subclasses overriding one method)
- `TestCliSummary` — the stderr summary lines, the low-coverage warning, and that stdout stays a clean LRC
- `TestDefaultModel` — every declared model default is `DEFAULT_MODEL`
- `test_language_vote.py` — window selection, probability averaging, and the vote's wiring in `Transcriber` (no torch)
- `test_docker.py` — the container files without a Docker daemon: the entrypoint run with stub executables (env → flags, GPU and cache pre-flight, the handover from root), the health check run against a local stand-in server, and consistency between Dockerfile, pinned constraints, publishing workflow, Unraid template, store profile and docs
- `test_release_notes.py` — the changelog-section extractor (`scripts/release_notes.py`): unwrapping, missing/empty sections, and that every version in the real `CHANGELOG.md` yields notes
- `test_accuracy_benchmark.py` — the benchmark's metrics, line pairing, download/cache behaviour and CLI on synthetic data (loads `benchmarks/accuracy.py` by path)
- `TestAlignFacade` — `align()` / `AlignmentResult` end-to-end: all three `lyrics` input forms, prompt toggle, bad-type `TypeError`, and the demucs-missing `ModuleNotFoundError`
- `TestVocalSeparator` — demucs orchestration with a faked subprocess (vocals path, cleanup registration, failure)
- `TestResolveAudioPath` — CLI vocal-separation guard and missing-demucs error
- `TestLRCFormatter` — timestamp conversion, rounding carry, LRC output
- `TestPublicAPI` — package re-exports / `__all__`, and the `import syncalong` does-not-load-whisper guarantee (checked in a subprocess)
- `TestPackaging` — the `py.typed` marker is present

## Code Conventions

- Python **3.11+** (the minimum since 2.1; `requires-python`, ruff/black `target-version` and pyright `pythonVersion` all say 3.11). **3.13 is the reference version** — Debian stable's Python — used by CI's lint/docs jobs, the release build and ReadTheDocs. Modules keep `from __future__ import annotations`.
- Dataclasses for structured data (`LyricLine`, `WordTimestamp`).
- Text normalization lives in `textnorm.py` and is shared by `lyrics.py` and `transcribe.py` — never reimplement it locally; both sides must normalize identically.
- Status/progress messages go to stderr; only LRC output goes to stdout.
- Whisper is imported lazily inside `Transcriber.__init__()` (reached only when no model is injected) to keep CLI startup fast and ensure `import syncalong` never loads whisper.
- The public API is curated in `src/syncalong/__init__.py` via explicit re-exports + `__all__`; the package ships a `py.typed` marker, so keep type hints on the public surface correct (`pyright src/` should stay clean). `__version__` is sourced from installed metadata, not hardcoded.
- All classes and functions use Google-style docstrings (`Args:` / `Returns:` / `Raises:` / `Attributes:` as applicable). Ruff's pydocstyle rules (google convention) enforce their presence.
- Formatting is **black** and linting is **ruff** (both configured in `pyproject.toml`, line length 88); run `black .` / `ruff check --fix .` before committing. The full quality gate — `pytest`, `ruff check .`, `black --check .`, `pyright src` — must stay green and is enforced in CI.
