# Accuracy benchmark and reliability release (2.1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make syncalong's accuracy measurable (a JamendoLyrics line-level benchmark) and remove the cheap causes of bad results: wrong language detection, a match count that cannot see failures, and a weak default model.

**Architecture:** The aligner gains `align_lines()`, which returns per-line detail (`TimedLine`) from the unchanged DP; the old tuple API becomes a wrapper. Transcribers gain `transcribe_detailed()` returning a `Transcription` (words + language); a single helper, `detailed_transcription()`, lets the facade, server and CLI use it while still honouring objects that only implement `transcribe()`. `Transcriber` detects language by averaging `detect_language` probabilities over 30 s windows. `benchmarks/accuracy.py` drives the real pipeline over JamendoLyrics, with data cached outside the repo.

**Tech Stack:** Python 3.9+, rapidfuzz, openai-whisper (lazy, optional), FastAPI (server extra), pytest, ruff, black, pyright. Benchmark: stdlib only (`urllib`, `csv`, `json`) plus syncalong.

**Spec:** `docs/superpowers/specs/2026-11-30-accuracy-benchmark-and-reliability-design.md`

## Global Constraints

- Python 3.9+; every module starts with `from __future__ import annotations`; Google-style docstrings on all public classes and functions (ruff `D`, enforced outside `tests/`).
- Quality gate after every task, all four green: `python -m pytest tests/ -q`, `ruff check .`, `black --check .`, `pyright src`. Use the project virtualenv's Python (it has whisper, torch, demucs and the dev tools).
- CI stays torch-free: no test may import `whisper` or `torch`. Existing tests must pass **unchanged** unless a task says otherwise.
- `import syncalong` must not load whisper, torch, fastapi or numpy. Whisper imports stay inside functions.
- Alignment timestamps for a given transcript are byte-identical to 2.0.1: `_dp_align`, `_interpolate_gaps` and `_extrapolate_edges` are not modified.
- stdout carries only the LRC; all status text goes to stderr.
- Nothing derived from dataset audio or lyrics is committed. Benchmark data lives in `~/.cache/syncalong/jamendolyrics/<revision>/` (or `--data-dir`). Only aggregate numbers go into docs.
- Existing callers keep working: `align_lyrics_to_transcript()`, positional/keyword construction of `AlignmentResult` with its four original fields, `matched`/`total` values, `Transcriber.transcribe()`, `RemoteTranscriber.transcribe()`, `transcribe_audio()`, any object that only implements `.transcribe()`, old client ↔ new server and the reverse.
- Commit after each task on branch `feat/accuracy-benchmark-and-reliability`; never push. Commit messages end with `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`.
- Outbound HTTP from the benchmark uses urllib's default User-Agent and sends nothing but the request path.

## Review Focus

1. **Lyrics that match nothing** (wrong song, instrumental): the CLI still writes the LRC, exits 0, says the lines have no timestamp, and warns. Test in Task 5.
2. **Lyrics with no sung lines, or an empty transcript:** `word_coverage` is `0.0` with no `ZeroDivisionError`, and the CLI does not print "only 0% of the lyric words". Tests in Tasks 4 and 5.
3. **Audio shorter than one window, and audio longer than 8 windows:** the vote uses the single window, or 8 evenly spaced ones including first and last. Tests in Task 8.
4. **Transcriber objects that only implement `transcribe()`** — plain duck types and subclasses of `Transcriber` that override only `transcribe()` — and **an old server that returns no language**: all keep working and report `language=None` or the caller's value. Tests in Tasks 2 and 3.
5. **Benchmark input that does not line up:** a song whose lyric line count differs from its annotation is skipped with a warning; a song with no usable output counts as failed (not a crash, not dropped from PCO); an interrupted download never leaves a file that looks complete. Tests in Tasks 6 and 7.

---

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `src/syncalong/align.py` | modify | add `LineSource`, `TimedLine`, `align_lines()`; `align_lyrics_to_transcript()` wraps it |
| `src/syncalong/transcribe.py` | modify | `Transcription`, `Transcriber.transcribe_detailed()`, `detailed_transcription()`, language vote, `DEFAULT_MODEL` |
| `src/syncalong/remote.py` | modify | `RemoteTranscriber.transcribe_detailed()` |
| `src/syncalong/server.py` | modify | `/transcribe` returns `language`, `language_probability` |
| `src/syncalong/pipeline.py` | modify | new `AlignmentResult` fields, `build_result()`, `align()` uses detail |
| `src/syncalong/cli.py` | modify | truthful summary, low-coverage warning, default model |
| `src/syncalong/__init__.py` | modify | export `TimedLine`, `align_lines`, `Transcription` |
| `benchmarks/accuracy.py` | create | JamendoLyrics accuracy benchmark |
| `benchmarks/benchmark.py`, `benchmarks/README.md` | modify | drop match-count outputs; document `accuracy.py` |
| `tests/test_core.py`, `tests/test_remote.py`, `tests/test_server.py` | modify | tests next to their existing siblings |
| `tests/test_language_vote.py`, `tests/test_accuracy_benchmark.py` | create | vote and benchmark tests (torch-free) |
| `docs/*.md`, `README.md`, `CLAUDE.md`, `CHANGELOG.md`, `src/syncalong/vocal_separator.py` (docstring) | modify | documentation corrections |

---

### Task 1: Per-line alignment detail (`align_lines`, `TimedLine`)

**Files:**
- Modify: `src/syncalong/align.py`
- Test: `tests/test_core.py` (new class `TestAlignLines`, placed after `TestAlignLyricsToTranscript`)

**Interfaces:**
- Produces:
  ```python
  LineSource = Literal["matched", "interpolated", "extrapolated"]

  @dataclass(frozen=True)
  class TimedLine:
      line: LyricLine
      timestamp: float | None   # None for blank lines, or when nothing in the song matched
      source: LineSource | None # None exactly when timestamp is None
      matched_words: int        # words of this line paired with a transcript word

  def align_lines(lyric_lines: list[LyricLine], transcript: list[WordTimestamp], *, threshold: float = 55.0) -> list[TimedLine]
  ```

- [ ] **Step 1: Write the failing tests**

```python
class TestAlignLines:
    LYRICS = "zzzz qqqq\nhello world\n\nxyzzy plugh\ngoodbye moon\nvvvv kkkk\n"
    TRANSCRIPT = [
        ("la", 2.0, 2.5), ("hello", 10.0, 10.5), ("world", 11.0, 11.5),
        ("goodbye", 20.0, 20.5), ("moon", 21.0, 21.5), ("yeah", 29.0, 30.0),
    ]

    def test_sources_and_matched_words(self):
        out = align_lines(parse_lyrics_text(self.LYRICS), _make_transcript(self.TRANSCRIPT))
        assert [t.source for t in out] == [
            "extrapolated", "matched", None, "interpolated", "matched", "extrapolated",
        ]
        assert [t.matched_words for t in out] == [0, 2, 0, 0, 2, 0]
        assert out[0].timestamp == pytest.approx(6.0)
        assert out[1].timestamp == 10.0
        assert out[2].timestamp is None
        assert out[3].timestamp == pytest.approx(10.0 + 20.0 / 3)
        assert out[4].timestamp == 20.0
        assert out[5].timestamp == pytest.approx(25.0)

    def test_tuple_api_is_a_view_of_align_lines(self):
        lines = parse_lyrics_text(self.LYRICS)
        transcript = _make_transcript(self.TRANSCRIPT)
        assert align_lyrics_to_transcript(lines, transcript) == [
            (t.line, t.timestamp) for t in align_lines(lines, transcript)
        ]

    def test_partial_line_counts_only_matched_words(self):
        out = align_lines(
            parse_lyrics_text("hello zzzz world\n"),
            _make_transcript([("hello", 1.0, 1.5), ("world", 2.0, 2.5)]),
        )
        assert (out[0].source, out[0].matched_words) == ("matched", 2)

    @pytest.mark.parametrize("words", [[], [("nothing", 1.0, 2.0)]])
    def test_nothing_matched_leaves_lines_untimed(self, words):
        out = align_lines(parse_lyrics_text("hello world\ngoodbye moon\n"), _make_transcript(words))
        assert [(t.timestamp, t.source, t.matched_words) for t in out] == [(None, None, 0)] * 2
```

Add `align_lines` to the `syncalong.align` import at the top of the file.

- [ ] **Step 2: Run to verify failure** — `python -m pytest tests/test_core.py::TestAlignLines -q` → FAIL with `ImportError: cannot import name 'align_lines'`.

- [ ] **Step 3: Implement in `src/syncalong/align.py`**

Move the body of `align_lyrics_to_transcript()` into `align_lines()`. After the DP, a line with at least one mapped word is `"matched"`; a line that receives its timestamp from `_interpolate_gaps` is `"interpolated"`; from `_extrapolate_edges`, `"extrapolated"` (compare the timestamp dict's keys before and after each call — the two helpers are not modified). `matched_words` is the number of `mapping` entries belonging to the line. `align_lyrics_to_transcript()` keeps its signature and docstring contract and returns `[(t.line, t.timestamp) for t in align_lines(...)]`.

- [ ] **Step 4: Run** — `python -m pytest tests/ -q` → all pass (existing aligner tests unchanged), then the quality gate.

- [ ] **Step 5: Commit** — `feat(align): add align_lines() with per-line source and matched word count`

---

### Task 2: Transcription detail in `transcribe.py`

**Files:**
- Modify: `src/syncalong/transcribe.py`
- Test: `tests/test_core.py` (new class `TestTranscriptionDetail`, after `TestTranscriber`)

**Interfaces:**
- Produces:
  ```python
  @dataclass
  class Transcription:
      words: list[WordTimestamp]
      language: str | None = None
      language_probability: float | None = None

  class Transcriber:
      def transcribe_detailed(self, audio_path: Path, *, language: str | None = None,
                              initial_prompt: str | None = None,
                              separate_vocals: bool = False) -> Transcription: ...

  def detailed_transcription(transcriber: Any, audio_path: Path, *, language: str | None = None,
                             initial_prompt: str | None = None,
                             separate_vocals: bool = False) -> Transcription
  ```
  `detailed_transcription` is module-level in `syncalong.transcribe`, not exported from the package root. Tasks 3–5 and 7 call it.

- [ ] **Step 1: Write the failing tests**

```python
class TestTranscriptionDetail:
    RESULT = {
        "language": "de",
        "segments": [{"words": [{"word": " Hallo", "start": 1.0, "end": 1.5}]}],
    }

    def test_reports_the_models_language(self):
        out = Transcriber(model=_FakeModel(self.RESULT)).transcribe_detailed(Path("s.mp3"))
        assert isinstance(out, Transcription)
        assert [w.word for w in out.words] == ["hallo"]
        assert (out.language, out.language_probability) == ("de", None)

    def test_callers_language_wins(self):
        out = Transcriber(model=_FakeModel(self.RESULT)).transcribe_detailed(Path("s.mp3"), language="en")
        assert out.language == "en"

    def test_language_unknown_is_none(self):
        out = Transcriber(model=_FakeModel({"segments": []})).transcribe_detailed(Path("s.mp3"))
        assert (out.words, out.language) == ([], None)

    def test_transcribe_returns_the_same_words(self):
        tx = Transcriber(model=_FakeModel(self.RESULT))
        assert tx.transcribe(Path("s.mp3")) == tx.transcribe_detailed(Path("s.mp3")).words

    def test_helper_falls_back_to_plain_transcribe(self):
        class Plain:
            def transcribe(self, audio_path, *, language=None, initial_prompt=None, separate_vocals=False):
                return [WordTimestamp("hi", "hi", 0.0, 0.5)]

        out = detailed_transcription(Plain(), Path("s.mp3"), language="de")
        assert out == Transcription([WordTimestamp("hi", "hi", 0.0, 0.5)], "de", None)
        assert detailed_transcription(Plain(), Path("s.mp3")).language is None

    def test_helper_uses_transcribe_detailed_when_available(self):
        out = detailed_transcription(Transcriber(model=_FakeModel(self.RESULT)), Path("s.mp3"))
        assert out.language == "de"

    def test_subclass_overriding_only_transcribe_is_honoured(self):
        class Custom(Transcriber):
            def transcribe(self, audio_path, **kwargs):
                return [WordTimestamp("mine", "mine", 0.0, 1.0)]

        out = detailed_transcription(Custom(model=_FakeModel(self.RESULT)), Path("s.mp3"))
        assert [w.word for w in out.words] == ["mine"]

    def test_subclass_overriding_only_transcribe_detailed_is_honoured(self):
        class Custom(Transcriber):
            def transcribe_detailed(self, audio_path, **kwargs):
                return Transcription([], "xx", 0.5)

        tx = Custom(model=_FakeModel(self.RESULT))
        assert detailed_transcription(tx, Path("s.mp3")).language == "xx"
        assert tx.transcribe(Path("s.mp3")) == []
```

Add `Transcription` and `detailed_transcription` to the `syncalong.transcribe` import.

- [ ] **Step 2: Run to verify failure** — `python -m pytest tests/test_core.py::TestTranscriptionDetail -q` → FAIL with `ImportError`.

- [ ] **Step 3: Implement**

- `Transcriber.transcribe_detailed()` takes over the current body of `transcribe()` (separation, options, model call, cleanup in `finally`) and returns `Transcription(words, language=language or result.get("language"), language_probability=None)`.
- `Transcriber.transcribe()` returns `self.transcribe_detailed(...).words` with the same arguments.
- `detailed_transcription()` decides on the object's **class**:

  ```python
  def _prefers_detailed(transcriber: object) -> bool:
      mro = type(transcriber).__mro__
      detailed = next((i for i, c in enumerate(mro) if "transcribe_detailed" in vars(c)), None)
      if detailed is None:
          return False
      plain = next((i for i, c in enumerate(mro) if "transcribe" in vars(c)), None)
      return plain is None or plain >= detailed  # False when transcribe() was overridden further down
  ```

  When it prefers detail, return `transcriber.transcribe_detailed(...)`; otherwise wrap `transcriber.transcribe(...)` as `Transcription(words, language=language)`.

- [ ] **Step 4: Run** — full suite and quality gate green. `test_transcribe_audio_delegates_to_transcriber` must still pass unchanged (`transcribe_audio()` keeps calling `.transcribe()`).

- [ ] **Step 5: Commit** — `feat(transcribe): add Transcription and transcribe_detailed()`

---

### Task 3: Language over the wire (`remote.py`, `server.py`)

**Files:**
- Modify: `src/syncalong/remote.py`, `src/syncalong/server.py`
- Test: `tests/test_remote.py`, `tests/test_server.py`

**Interfaces:**
- Consumes: `Transcription`, `detailed_transcription` (Task 2).
- Produces: `RemoteTranscriber.transcribe_detailed(audio_path, *, language=None, initial_prompt=None, separate_vocals=False) -> Transcription`; `/transcribe` JSON gains `"language": str | null` and `"language_probability": float | null`.

- [ ] **Step 1: Write the failing tests**

`tests/test_remote.py`, in `TestRemoteTranscriber` (uses the existing `_patch_urlopen`):

```python
    WORDS = [{"word": "hi", "raw": "Hi", "start": 0.1, "end": 0.4}]

    def test_detailed_reads_language_from_the_server(self, tmp_path, monkeypatch):
        audio = tmp_path / "s.mp3"
        audio.write_bytes(b"\x00")
        _patch_urlopen(monkeypatch, {"words": self.WORDS, "language": "es", "language_probability": 0.91}, {})
        out = RemoteTranscriber("http://gpu:8000").transcribe_detailed(audio)
        assert out == Transcription([WordTimestamp("hi", "Hi", 0.1, 0.4)], "es", 0.91)

    def test_detailed_against_an_old_server(self, tmp_path, monkeypatch):
        audio = tmp_path / "s.mp3"
        audio.write_bytes(b"\x00")
        _patch_urlopen(monkeypatch, {"words": self.WORDS}, {})
        tx = RemoteTranscriber("http://gpu:8000")
        assert tx.transcribe_detailed(audio).language is None
        out = tx.transcribe_detailed(audio, language="en")
        assert (out.language, out.language_probability) == ("en", None)
```

`tests/test_server.py`, in `TestTranscribeEndpoint`:

```python
    def test_reports_callers_language_for_a_plain_transcriber(self):
        body = _client().post(
            "/transcribe", files={"audio": ("s.mp3", b"\x00")}, data={"language": "en"}
        ).json()
        assert (body["language"], body["language_probability"]) == ("en", None)

    def test_language_keys_are_null_when_unknown(self):
        body = _client().post("/transcribe", files={"audio": ("s.mp3", b"\x00")}).json()
        assert body["language"] is None and body["language_probability"] is None

    def test_reports_detected_language(self):
        class _Detailed(_FakeTranscriber):
            def transcribe_detailed(self, audio_path, *, language=None, initial_prompt=None, separate_vocals=False):
                return Transcription(self.transcribe(audio_path), "es", 0.91)

        body = TestClient(create_app(_Detailed())).post(
            "/transcribe", files={"audio": ("s.mp3", b"\x00")}
        ).json()
        assert (body["language"], body["language_probability"]) == ("es", 0.91)
        assert body["words"][0]["word"] == "hello"
```

- [ ] **Step 2: Run to verify failure** — the five new tests fail (`AttributeError` / `KeyError: 'language'`).

- [ ] **Step 3: Implement**

- `remote.py`: `transcribe_detailed()` takes over the HTTP body of `transcribe()` and returns `Transcription(words, payload.get("language") or language, payload.get("language_probability"))`. `transcribe()` returns `self.transcribe_detailed(...).words`.
- `server.py`: the endpoint calls `detailed_transcription(_get_transcriber(), tmp_path, language=..., initial_prompt=..., separate_vocals=...)` and adds the two keys to the response. The `ModuleNotFoundError` → HTTP 400 mapping stays.

- [ ] **Step 4: Run** — full suite and quality gate green; all pre-existing server and remote tests unchanged.

- [ ] **Step 5: Commit** — `feat(server,remote): carry the transcription language over the wire`

---

### Task 4: Truthful `AlignmentResult`

**Files:**
- Modify: `src/syncalong/pipeline.py`, `src/syncalong/__init__.py`
- Test: `tests/test_core.py` (`TestAlignFacade`, `TestPublicAPI`)

**Interfaces:**
- Consumes: `align_lines`, `TimedLine` (Task 1); `detailed_transcription` (Task 2).
- Produces:
  ```python
  @dataclass
  class AlignmentResult:
      timed_lines: list[tuple[LyricLine, float | None]]
      lrc: str
      matched: int                    # lines with a timestamp, including estimated ones
      total: int
      lines: list[TimedLine] = field(default_factory=list)
      measured: int = 0               # sung lines with source == "matched"
      estimated: int = 0              # sung lines interpolated or extrapolated
      sung: int = 0                   # lines with is_blank False
      word_coverage: float = 0.0      # matched lyric words / lyric words; 0.0 when there are none
      language: str | None = None

  def build_result(lines: list[TimedLine], *, language: str | None = None) -> AlignmentResult
  ```
  `build_result` lives in `syncalong.pipeline` (not exported from the root); Tasks 5 and 6 use it. `syncalong.__all__` gains `TimedLine`, `align_lines`, `Transcription` (18 names).

- [ ] **Step 1: Write the failing tests**

In `TestAlignFacade`:

```python
    def _six_line_result(self, **kwargs):
        words = [
            {"word": w, "start": s, "end": e} for w, s, e in TestAlignLines.TRANSCRIPT
        ]
        model = _FakeModel({"segments": [{"words": words}], "language": "fr"})
        return align(TestAlignLines.LYRICS, "s.mp3", transcriber=Transcriber(model=model), **kwargs)

    def test_result_separates_measured_from_estimated(self):
        res = self._six_line_result()
        assert (res.sung, res.measured, res.estimated) == (5, 2, 3)
        assert res.word_coverage == pytest.approx(0.4)
        assert (res.matched, res.total) == (5, 6)  # unchanged meaning
        assert [t.source for t in res.lines] == [
            "extrapolated", "matched", None, "interpolated", "matched", "extrapolated",
        ]
        assert res.timed_lines == [(t.line, t.timestamp) for t in res.lines]

    def test_result_reports_language(self):
        assert self._six_line_result().language == "fr"
        assert self._six_line_result(language="en").language == "en"

    def test_old_constructor_still_works(self):
        res = AlignmentResult(timed_lines=[], lrc="", matched=0, total=0)
        assert (res.lines, res.measured, res.estimated, res.sung) == ([], 0, 0, 0)
        assert (res.word_coverage, res.language) == (0.0, None)

    def test_build_result_without_words_has_zero_coverage(self):
        assert build_result([]).word_coverage == 0.0
        header_only = align_lines(parse_lyrics_text("[Chorus]\n\n"), [])
        res = build_result(header_only)
        assert (res.sung, res.word_coverage, res.total) == (0, 0.0, 2)
```

In `TestPublicAPI.test_top_level_exports_present`, add `"TimedLine"`, `"align_lines"`, `"Transcription"` to the list, and add:

```python
    def test_all_has_eighteen_names(self):
        import syncalong

        assert len(syncalong.__all__) == 18
```

Add `build_result` to the `syncalong.pipeline` import.

- [ ] **Step 2: Run to verify failure** — new tests fail on `ImportError: build_result`.

- [ ] **Step 3: Implement**

`build_result()` derives every field from `lines` (`timed_lines` as the tuple view, `lrc` via `format_lrc`, `matched` = lines with a timestamp, `total = len(lines)`). `align()` calls `detailed_transcription(transcriber, audio_path, ...)`, then `align_lines(...)`, then `build_result(lines, language=transcription.language)`. Update the `AlignmentResult` docstring: `matched` is "lines that received a timestamp, including estimated ones — see `measured`". Re-export the three names in `__init__.py`.

- [ ] **Step 4: Run** — full suite and quality gate green (`test_forwards_separate_vocals_to_transcriber`, whose transcriber has only `.transcribe()`, passes unchanged).

- [ ] **Step 5: Commit** — `feat(pipeline): report measured vs estimated lines, word coverage and language`

---

### Task 5: CLI summary and low-coverage warning

**Files:**
- Modify: `src/syncalong/cli.py`
- Test: `tests/test_core.py` (new class `TestCliSummary`, after `TestCliRemote`)

**Interfaces:**
- Consumes: `Transcriber`, `Transcription`, `detailed_transcription` (Task 2); `align_lines` (Task 1); `AlignmentResult`, `build_result` (Task 4).
- Produces: `cli.LOW_COVERAGE_THRESHOLD = 0.70`; `cli._summary_lines(result: AlignmentResult, transcription: Transcription, *, language_given: bool) -> list[str]`.

Exact stderr copy (the spec fixes the shape; this wording is the plan's decision):

| Case | Line |
|---|---|
| language given with `-l` | `Language: en (given)` |
| language voted | `Language: en (detected, p=0.97)` |
| language known, no probability, not given | `Language: en` |
| language unknown | *(no language line)* |
| always | `Done — 30 of 33 sung lines measured, 3 estimated.` |
| some sung lines have no timestamp | `Done — 0 of 33 sung lines measured, 0 estimated, 33 without a timestamp.` |
| `sung > 0` and `word_coverage < 0.70` | `WARNING: only 41% of the lyric words were found in the audio; the timestamps are probably unreliable.` then `Try a larger model (-m), an explicit language (-l), or --separate-vocals.` |

- [ ] **Step 1: Write the failing tests**

```python
class TestCliSummary:
    WARNING = (
        "WARNING: only 41% of the lyric words were found in the audio; "
        "the timestamps are probably unreliable."
    )
    HINT = "Try a larger model (-m), an explicit language (-l), or --separate-vocals."

    def _result(self, measured=30, estimated=3, sung=33, coverage=0.9):
        return AlignmentResult(
            timed_lines=[], lrc="", matched=measured + estimated, total=sung,
            measured=measured, estimated=estimated, sung=sung, word_coverage=coverage,
        )

    def test_detected_language_and_counts(self):
        from syncalong.cli import _summary_lines

        lines = _summary_lines(self._result(), Transcription([], "en", 0.97), language_given=False)
        assert lines == [
            "Language: en (detected, p=0.97)",
            "Done — 30 of 33 sung lines measured, 3 estimated.",
        ]

    def test_language_line_variants(self):
        from syncalong.cli import _summary_lines

        res = self._result()
        assert _summary_lines(res, Transcription([], "en"), language_given=True)[0] == "Language: en (given)"
        assert _summary_lines(res, Transcription([], "en"), language_given=False)[0] == "Language: en"
        assert _summary_lines(res, Transcription([]), language_given=False) == [
            "Done — 30 of 33 sung lines measured, 3 estimated."
        ]

    def test_low_coverage_warns(self):
        from syncalong.cli import _summary_lines

        lines = _summary_lines(self._result(coverage=0.41), Transcription([]), language_given=False)
        assert lines[1:] == [self.WARNING, self.HINT]

    def test_threshold_is_exclusive(self):
        from syncalong.cli import _summary_lines

        assert len(_summary_lines(self._result(coverage=0.70), Transcription([]), language_given=False)) == 1

    def test_nothing_matched(self):
        from syncalong.cli import _summary_lines

        lines = _summary_lines(self._result(0, 0, 33, 0.0), Transcription([]), language_given=False)
        assert lines[0] == "Done — 0 of 33 sung lines measured, 0 estimated, 33 without a timestamp."
        assert lines[1].startswith("WARNING: only 0%")

    def test_no_sung_lines_does_not_warn(self):
        from syncalong.cli import _summary_lines

        assert _summary_lines(self._result(0, 0, 0, 0.0), Transcription([]), language_given=False) == [
            "Done — 0 of 0 sung lines measured, 0 estimated."
        ]

    def _run(self, tmp_path, monkeypatch, capsys, words, argv_extra=(), language="en", probability=0.97):
        from syncalong import cli

        lyr = tmp_path / "l.txt"
        lyr.write_text("hello world\ngoodbye moon\n", encoding="utf-8")
        aud = tmp_path / "a.mp3"
        aud.write_bytes(b"\x00")

        class FakeTranscriber:
            def __init__(self, model_name):
                pass

            def transcribe_detailed(self, audio_path, *, language=None, initial_prompt=None, separate_vocals=False):
                return Transcription(words, language, probability)

        monkeypatch.setattr(cli, "_whisper_available", lambda: True)
        monkeypatch.setattr(cli, "Transcriber", FakeTranscriber)
        cli.main([str(lyr), str(aud), *argv_extra])
        return capsys.readouterr()

    def test_local_run_prints_summary_and_clean_lrc(self, tmp_path, monkeypatch, capsys):
        words = [
            WordTimestamp("hello", "hello", 1.0, 1.5), WordTimestamp("world", "world", 2.0, 2.5),
            WordTimestamp("goodbye", "goodbye", 4.0, 4.5), WordTimestamp("moon", "moon", 5.0, 5.5),
        ]
        captured = self._run(tmp_path, monkeypatch, capsys, words)
        assert captured.out == "[00:01.00] hello world\n[00:04.00] goodbye moon\n"
        assert "Language: en (detected, p=0.97)" in captured.err
        assert "Done — 2 of 2 sung lines measured, 0 estimated." in captured.err
        assert "WARNING" not in captured.err

    def test_low_coverage_run_still_writes_lrc_and_exits_zero(self, tmp_path, monkeypatch, capsys):
        captured = self._run(tmp_path, monkeypatch, capsys, [WordTimestamp("hello", "hello", 1.0, 1.5)])
        assert captured.out.startswith("[00:01.00] hello world\n")
        assert "WARNING: only 25% of the lyric words" in captured.err

    def test_unmatched_song_writes_untimed_lrc_and_warns(self, tmp_path, monkeypatch, capsys):
        captured = self._run(tmp_path, monkeypatch, capsys, [WordTimestamp("zzzz", "zzzz", 1.0, 1.5)])
        assert captured.out == "hello world\ngoodbye moon\n"
        assert "2 without a timestamp." in captured.err
        assert "WARNING: only 0%" in captured.err
```

- [ ] **Step 2: Run to verify failure** — `ImportError: _summary_lines`.

- [ ] **Step 3: Implement in `src/syncalong/cli.py`**

- Module-level imports become `Transcriber`, `Transcription`, `detailed_transcription` from `syncalong.transcribe`, `align_lines` from `syncalong.align`, `AlignmentResult`, `build_result` from `syncalong.pipeline` (replacing `transcribe_audio`, `align_lyrics_to_transcript`, `format_lrc`).
- Remote path: `transcription = detailed_transcription(transcriber, args.audio, language=..., initial_prompt=prompt, separate_vocals=...)` inside the existing `try/except RuntimeError`. Local path: `Transcriber(args.model).transcribe_detailed(audio_path, language=args.language, initial_prompt=prompt)` after the unchanged `resolve_audio_path()`. The "Whisper returned no words" exit and the "Got N words" line stay.
- `result = build_result(align_lines(lyric_lines, transcription.words, threshold=args.threshold), language=transcription.language)`; write `result.lrc` to stdout; print `"\n" + "\n".join(_summary_lines(result, transcription, language_given=args.language is not None))` to stderr.
- Percentages are formatted with `f"{coverage:.0%}"`, probabilities with `f"{p:.2f}"`.

- [ ] **Step 4: Run** — full suite and quality gate green; `TestCliRemote` (fakes with only `.transcribe()`) passes unchanged.

- [ ] **Step 5: Commit** — `feat(cli): report measured and estimated lines, language, and warn on low coverage`

---

### Task 6: Accuracy benchmark — scoring core

**Files:**
- Create: `benchmarks/accuracy.py`, `tests/test_accuracy_benchmark.py`

**Interfaces:**
- Consumes: `TimedLine`, `align_lines` (Task 1).
- Produces (all in `benchmarks/accuracy.py`; module top-level imports are stdlib + `syncalong` only):
  ```python
  REVISION = "de188c963fd4539bc769b3feb83582e5a9595e36"
  BASE_URL = "https://huggingface.co/datasets/jamendolyrics/jamendolyrics/resolve"
  LANGUAGE_CODES = {"English": "en", "German": "de", "Spanish": "es", "French": "fr"}
  PCO_TOLERANCE_S = 0.3
  GROSS_ERROR_S = 2.0
  BAD_SONG_SHARE = 0.25

  @dataclass(frozen=True)
  class Song:
      stem: str        # Filepath column minus ".mp3"
      language: str    # en | de | es | fr

  def read_index(csv_path: Path) -> list[Song]
  def remote_paths(song: Song) -> dict[str, str]     # keys "audio", "lyrics", "lines"
  def read_reference(lines_csv: Path) -> list[float] # start_time column
  def pair_lines(lines: list[TimedLine], reference: list[float]) -> list[tuple[TimedLine, float]] | None

  @dataclass
  class SongScore:
      stem: str
      language: str
      detected: str | None
      sung: int
      timed: int
      mean_ae: float | None      # None when timed == 0
      median_ae: float | None
      pco: float                 # errors <= 0.3 s / sung
      gross: float               # (errors > 2.0 s + untimed lines) / sung
      measured: float            # lines with source "matched" / sung
      word_coverage: float

  def score_song(song: Song, pairs: list[tuple[TimedLine, float]], *, detected: str | None) -> SongScore

  @dataclass
  class Summary:
      model: str
      mode: str                  # "auto" | "true"
      songs: int
      failed: int                # songs with timed == 0
      mean_ae: float | None      # mean over songs with timed > 0
      median_ae: float | None
      pco: float                 # mean over all songs
      gross: float
      bad_songs: int             # songs with gross > 0.25
      measured: float
      word_coverage: float
      wrong_language: int | None # None in "true" mode

  def summarize(model: str, mode: str, scores: list[SongScore]) -> Summary
  def render_markdown(summaries: list[Summary]) -> str
  ```

The test file loads the script by path, since `benchmarks/` is not a package:

```python
_SPEC = importlib.util.spec_from_file_location(
    "accuracy_benchmark", Path(__file__).parent.parent / "benchmarks" / "accuracy.py"
)
accuracy = importlib.util.module_from_spec(_SPEC)
sys.modules["accuracy_benchmark"] = accuracy
_SPEC.loader.exec_module(accuracy)
```

- [ ] **Step 1: Write the failing tests**

```python
def _timed(text, timestamp, source="matched", matched_words=None):
    line = parse_lyrics_text(text)[0]
    if timestamp is None:
        source = None
    if matched_words is None:
        matched_words = len(line.words) if source == "matched" else 0
    return TimedLine(line, timestamp, source, matched_words)


class TestIndexAndPaths:
    def test_read_index_and_remote_paths(self, tmp_path):
        index = tmp_path / "JamendoLyrics.csv"
        index.write_text(
            "Filepath,Artist,Language,LicenseType\n"
            "A_-_One.mp3,A,English,by\nB_-_Zwei.mp3,B,German,by-nc\n",
            encoding="utf-8",
        )
        songs = accuracy.read_index(index)
        assert songs == [accuracy.Song("A_-_One", "en"), accuracy.Song("B_-_Zwei", "de")]
        assert accuracy.remote_paths(songs[1]) == {
            "audio": "subsets/de/mp3/B_-_Zwei.mp3",
            "lyrics": "lyrics/B_-_Zwei.txt",
            "lines": "annotations/lines/B_-_Zwei.csv",
        }

    def test_read_reference(self, tmp_path):
        ref = tmp_path / "x.csv"
        ref.write_text("start_time,end_time,lyrics_line\n1.5,2.5,hello\n10.25,12.0,\"a, b\"\n", encoding="utf-8")
        assert accuracy.read_reference(ref) == [1.5, 10.25]


class TestPairLines:
    def test_pairs_sung_lines_in_order_skipping_blanks(self):
        lines = [_timed("one", 1.0), _timed("[Chorus]", None), _timed("two", 5.0)]
        pairs = accuracy.pair_lines(lines, [1.2, 5.5])
        assert [(t.line.raw, ref) for t, ref in pairs] == [("one", 1.2), ("two", 5.5)]

    def test_count_mismatch_returns_none(self):
        assert accuracy.pair_lines([_timed("one", 1.0)], [1.0, 2.0]) is None


class TestScoreSong:
    SONG = accuracy.Song("s", "en")

    def test_metrics(self):
        pairs = [
            (_timed("a b", 1.1), 1.0),                       # error 0.1
            (_timed("c d", 5.5, "interpolated"), 5.0),       # error 0.5
            (_timed("e f", 13.0), 10.0),                     # error 3.0
            (_timed("g h", None), 15.0),                     # untimed
        ]
        s = accuracy.score_song(self.SONG, pairs, detected="en")
        assert (s.sung, s.timed) == (4, 3)
        assert s.mean_ae == pytest.approx(1.2)
        assert s.median_ae == pytest.approx(0.5)
        assert s.pco == pytest.approx(0.25)
        assert s.gross == pytest.approx(0.5)
        assert s.measured == pytest.approx(0.5)
        assert s.word_coverage == pytest.approx(0.5)

    def test_thresholds(self):
        s = accuracy.score_song(self.SONG, [(_timed("a", 1.25), 1.0), (_timed("b", 4.0), 2.0)], detected=None)
        # 0.25 s is within 0.3 s; exactly 2.0 s off is not a gross error (> 2.0 only)
        assert (s.pco, s.gross) == (pytest.approx(0.5), pytest.approx(0.0))

    def test_song_without_output_is_a_failure_not_a_crash(self):
        s = accuracy.score_song(self.SONG, [(_timed("a", None), 1.0), (_timed("b", None), 2.0)], detected="en")
        assert (s.timed, s.mean_ae, s.median_ae) == (0, None, None)
        assert (s.pco, s.gross, s.measured, s.word_coverage) == (0.0, 1.0, 0.0, 0.0)


class TestSummarize:
    def _score(self, **kw):
        base = dict(stem="s", language="en", detected="en", sung=10, timed=10, mean_ae=1.0,
                    median_ae=0.5, pco=0.5, gross=0.1, measured=0.9, word_coverage=0.8)
        base.update(kw)
        return accuracy.SongScore(**base)

    def test_means_over_songs(self):
        scores = [
            self._score(),
            self._score(language="de", detected="en", mean_ae=3.0, median_ae=1.5, pco=0.25,
                        gross=0.5, measured=0.7, word_coverage=0.6),
            self._score(language="de", detected="de", timed=0, mean_ae=None, median_ae=None,
                        pco=0.0, gross=1.0, measured=0.0, word_coverage=0.0),
        ]
        s = accuracy.summarize("medium", "auto", scores)
        assert (s.songs, s.failed, s.bad_songs, s.wrong_language) == (3, 1, 2, 1)
        assert s.mean_ae == pytest.approx(2.0)
        assert s.median_ae == pytest.approx(1.0)
        assert s.pco == pytest.approx(0.25)
        assert s.gross == pytest.approx(1.6 / 3)
        assert accuracy.summarize("medium", "true", scores).wrong_language is None

    def test_markdown_has_one_row_per_summary(self):
        table = accuracy.render_markdown([accuracy.summarize("medium", "auto", [self._score()])])
        rows = table.strip().splitlines()
        assert rows[0].startswith("| Model | Language | Songs | Failed | Mean AE | Median AE |")
        assert rows[2].startswith("| `medium` | auto | 1 | 0 | 1.00 s | 0.50 s | 50% | 10% |")
```

- [ ] **Step 2: Run to verify failure** — `python -m pytest tests/test_accuracy_benchmark.py -q` → FAIL (`FileNotFoundError` loading the script).

- [ ] **Step 3: Implement the functions above in `benchmarks/accuracy.py`**

Markdown columns, in order: `Model | Language | Songs | Failed | Mean AE | Median AE | ≤ 0.3 s | > 2 s | Songs > 25% bad | Measured | Word coverage | Wrong language`; seconds as `f"{x:.2f} s"`, shares as `f"{x:.0%}"`, `None` as `–`. `score_song` takes `word_coverage` from the pairs (`sum(matched_words) / sum(len(line.words))`, `0.0` when there are no words). The module docstring states the licensing rule (data stays outside the repository) and gives a usage example.

- [ ] **Step 4: Run** — new tests pass; quality gate green (ruff's docstring rules apply to `benchmarks/`).

- [ ] **Step 5: Commit** — `feat(benchmarks): accuracy benchmark scoring core`

---

### Task 7: Accuracy benchmark — data, cache, CLI, and the 2.0.1 baseline

**Files:**
- Modify: `benchmarks/accuracy.py`, `tests/test_accuracy_benchmark.py`

**Interfaces:**
- Consumes: Task 6; `Transcriber.transcribe_detailed`, `Transcription` (Task 2); `lyrics_prompt`, `parse_lyrics`.
- Produces:
  ```python
  DEFAULT_MODELS = ["tiny", "base", "small", "medium", "turbo", "large-v2", "large-v3"]

  def default_data_dir() -> Path      # ~/.cache/syncalong/jamendolyrics/<REVISION>
  def fetch(data_dir: Path, rel_path: str) -> Path
  def cache_key(*, model: str, language: str | None, separate_vocals: bool) -> str
  def main(argv: list[str] | None = None) -> None
  ```
  Command line: `python benchmarks/accuracy.py [--models M ...] [--languages en de es fr] [--limit N] [--language auto|true] [--device DEV] [--separate-vocals] [--data-dir DIR] [--markdown FILE] [--json FILE] [--no-cache]`.

Decisions:
- Local files mirror the remote layout: `data_dir / rel_path`. `fetch()` returns the local path, downloading only when it is missing: URL `f"{BASE_URL}/{REVISION}/{urllib.parse.quote(rel_path)}"`, written to `<name>.part` and renamed on success, three attempts, urllib's default headers. Songs are fetched with a small thread pool (4 workers).
- Transcript cache: `data_dir / "transcripts" / model / f"{stem}.{key}.json"` holding `{"words": [...WordTimestamp.to_dict()], "language": ..., "language_probability": ...}`. `cache_key` is the first 16 hex chars of a SHA-256 over the model name, the language passed to the transcriber (`None` in auto mode), `separate_vocals`, the bytes of `syncalong/transcribe.py` and `syncalong/vocal_separator.py`, and `importlib.metadata.version("openai-whisper")` (`"none"` if absent). Any change to transcription code therefore invalidates the cache; aligner changes do not.
- Per song: parse the lyrics, transcribe with the lyrics prompt on (as the CLI does), `align_lines`, `pair_lines`; on `None` print `warning: <stem>: lyric and annotation line counts differ; skipped` to stderr and leave the song out. `--limit N` keeps the first N songs after `--languages` filtering.
- `Transcriber` is imported at module level (`from syncalong.transcribe import Transcriber` is light; Whisper loads inside its constructor), and the script uses `time.sleep` between download attempts — the tests replace both.
- One `Transcriber(model, device=device)` per model, created only when a song misses the cache. Progress lines go to stderr; the Markdown table goes to stdout and to `--markdown`; `--json` writes `{"revision": ..., "runs": [{"model", "mode", "summary": asdict(Summary), "songs": [asdict(SongScore), ...]}]}`.

- [ ] **Step 1: Write the failing tests**

```python
class TestFetch:
    def test_existing_file_is_not_downloaded(self, tmp_path, monkeypatch):
        (tmp_path / "lyrics").mkdir()
        (tmp_path / "lyrics" / "x.txt").write_text("hi", encoding="utf-8")
        monkeypatch.setattr(accuracy.urllib.request, "urlopen", lambda *a, **k: pytest.fail("network"))
        assert accuracy.fetch(tmp_path, "lyrics/x.txt") == tmp_path / "lyrics" / "x.txt"

    def test_downloads_from_the_pinned_revision(self, tmp_path, monkeypatch):
        seen = []

        def fake_urlopen(url, timeout=None):
            seen.append(url if isinstance(url, str) else url.full_url)
            return io.BytesIO(b"data")

        monkeypatch.setattr(accuracy.urllib.request, "urlopen", fake_urlopen)
        path = accuracy.fetch(tmp_path, "lyrics/a b.txt")
        assert path.read_bytes() == b"data"
        assert seen == [f"{accuracy.BASE_URL}/{accuracy.REVISION}/lyrics/a%20b.txt"]

    def test_failed_download_leaves_no_file(self, tmp_path, monkeypatch):
        def boom(url, timeout=None):
            raise urllib.error.URLError("down")

        monkeypatch.setattr(accuracy.urllib.request, "urlopen", boom)
        monkeypatch.setattr(accuracy.time, "sleep", lambda s: None)
        with pytest.raises(urllib.error.URLError):
            accuracy.fetch(tmp_path, "lyrics/x.txt")
        assert list(tmp_path.rglob("*.txt")) == [] and list(tmp_path.rglob("*.part")) == []


class TestCacheKey:
    def test_key_depends_on_options(self):
        base = accuracy.cache_key(model="base", language=None, separate_vocals=False)
        assert base == accuracy.cache_key(model="base", language=None, separate_vocals=False)
        assert len(base) == 16
        assert len({
            base,
            accuracy.cache_key(model="small", language=None, separate_vocals=False),
            accuracy.cache_key(model="base", language="en", separate_vocals=False),
            accuracy.cache_key(model="base", language=None, separate_vocals=True),
        }) == 4


class TestMain:
    def _dataset(self, root, lines_csv="start_time,end_time,lyrics_line\n1.0,2.0,hello world\n4.2,5.0,goodbye moon\n"):
        (root / "JamendoLyrics.csv").write_text("Filepath,Language\nSong.mp3,English\n", encoding="utf-8")
        for rel, text in {
            "lyrics/Song.txt": "hello world\n\ngoodbye moon\n",
            "annotations/lines/Song.csv": lines_csv,
        }.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8")
        audio = root / "subsets" / "en" / "mp3" / "Song.mp3"
        audio.parent.mkdir(parents=True)
        audio.write_bytes(b"\x00")

    def _fake_transcriber(self, monkeypatch, calls):
        class Fake:
            def __init__(self, model_name, *, device=None):
                pass

            def transcribe_detailed(self, audio_path, *, language=None, initial_prompt=None, separate_vocals=False):
                calls.append((language, initial_prompt))
                words = [("hello", 1.0), ("world", 1.5), ("goodbye", 4.0), ("moon", 4.5)]
                return Transcription([WordTimestamp(w, w, s, s + 0.4) for w, s in words], "en", 0.9)

        monkeypatch.setattr(accuracy, "Transcriber", Fake)
        monkeypatch.setattr(accuracy.urllib.request, "urlopen", lambda *a, **k: pytest.fail("network"))

    def test_end_to_end_with_cache(self, tmp_path, monkeypatch, capsys):
        self._dataset(tmp_path)
        calls = []
        self._fake_transcriber(monkeypatch, calls)
        out_json = tmp_path / "out.json"
        argv = ["--data-dir", str(tmp_path), "--models", "fake", "--json", str(out_json)]
        accuracy.main(argv)
        accuracy.main(argv)  # second run is served from the transcript cache
        assert calls == [(None, "hello world goodbye moon")]
        run = json.loads(out_json.read_text())["runs"][0]
        assert (run["model"], run["mode"]) == ("fake", "auto")
        assert run["summary"]["songs"] == 1 and run["summary"]["wrong_language"] == 0
        assert run["songs"][0]["mean_ae"] == pytest.approx(0.1)
        assert "| `fake` | auto | 1 | 0 |" in capsys.readouterr().out

    def test_true_language_mode_pins_the_dataset_language(self, tmp_path, monkeypatch):
        self._dataset(tmp_path)
        calls = []
        self._fake_transcriber(monkeypatch, calls)
        accuracy.main(["--data-dir", str(tmp_path), "--models", "fake", "--language", "true", "--no-cache"])
        assert calls[0][0] == "en"

    def test_line_count_mismatch_skips_the_song(self, tmp_path, monkeypatch, capsys):
        self._dataset(tmp_path, lines_csv="start_time,end_time,lyrics_line\n1.0,2.0,hello world\n")
        self._fake_transcriber(monkeypatch, [])
        accuracy.main(["--data-dir", str(tmp_path), "--models", "fake"])
        captured = capsys.readouterr()
        assert "Song: lyric and annotation line counts differ; skipped" in captured.err
        assert "| `fake` | auto | 0 |" in captured.out
```

- [ ] **Step 2: Run to verify failure** — the new classes fail with `AttributeError` on `accuracy.fetch` / `cache_key` / `main`.

- [ ] **Step 3: Implement** the functions above, plus an `if __name__ == "__main__": main()` guard. `summarize()` on an empty score list must return zeros and `None` means rather than raise (the mismatch test exercises it).

- [ ] **Step 4: Run** — full suite and quality gate green.

- [ ] **Step 5: Record the 2.0.1 baseline (real run, GPU)**

This must happen before Task 8 changes language detection.

```bash
python benchmarks/accuracy.py --device cuda \
    --markdown ~/.cache/syncalong/jamendolyrics/results/first30s.md \
    --json     ~/.cache/syncalong/jamendolyrics/results/first30s.json
```

Expected: 79 songs per model, no skipped songs, and numbers close to the spec's "first 30 s (2.0.1)" rows (e.g. `medium`: median AE near 1.9 s, about 13 wrong-language songs; small differences are expected because failed songs now count as misses). A large disagreement means the script, not the spec, is suspect — investigate before continuing. The results directory is outside the repository; nothing from it is committed.

- [ ] **Step 6: Commit** — `feat(benchmarks): dataset download, transcript cache and CLI for the accuracy benchmark`

---

### Task 8: Whole-song language vote

**Files:**
- Modify: `src/syncalong/transcribe.py`
- Create: `tests/test_language_vote.py`

**Interfaces:**
- Consumes: `Transcriber.transcribe_detailed` (Task 2).
- Produces (private to `syncalong.transcribe`):
  ```python
  MAX_LANGUAGE_WINDOWS = 8

  def _window_starts(content_frames: int, window_frames: int) -> list[int]
  def _spaced_indices(count: int, limit: int) -> list[int]
  def _vote(window_probs: list[dict[str, float]]) -> tuple[str, float]
  def _language_window_probs(model: Any, audio_path: Path) -> list[dict[str, float]]
  ```
  Behaviour of `transcribe_detailed()` when `language is None`: an English-only model (`getattr(model, "is_multilingual", None) is False`) decodes with `en` (probability `None`); a model with a callable `detect_language` decodes with the vote's winner and reports the averaged probability; any other model object is called exactly as before.

- [ ] **Step 1: Write the failing tests**

```python
class _Model:
    is_multilingual = True

    def __init__(self):
        self.calls = []

    def transcribe(self, audio, **opts):
        self.calls.append((audio, opts))
        return {"segments": [], "language": opts.get("language", "xx")}

    def detect_language(self, mel):  # presence enables the vote; never called here
        raise AssertionError("tests replace _language_window_probs")


class TestWindowing:
    def test_window_starts(self):
        assert tr._window_starts(7000, 3000) == [0, 3000, 6000]   # a 10 s tail is kept
        assert tr._window_starts(6900, 3000) == [0, 3000]         # a shorter tail is dropped
        assert tr._window_starts(500, 3000) == [0]                # the only window is kept
        assert tr._window_starts(0, 3000) == [0]

    def test_spaced_indices(self):
        assert tr._spaced_indices(5, 8) == [0, 1, 2, 3, 4]
        assert tr._spaced_indices(8, 8) == list(range(8))
        assert tr._spaced_indices(9, 8) == [0, 1, 2, 3, 5, 6, 7, 8]
        assert tr._spaced_indices(20, 8) == [0, 3, 5, 8, 11, 14, 16, 19]


class TestVote:
    def test_averages_probabilities(self):
        lang, p = tr._vote([{"en": 0.4, "es": 0.6}, {"en": 0.9, "es": 0.1}, {"en": 0.7, "es": 0.3}])
        assert lang == "en" and p == pytest.approx(2.0 / 3)

    def test_average_beats_majority(self):
        lang, p = tr._vote([{"en": 0.45, "de": 0.55}, {"en": 0.45, "de": 0.55}, {"en": 0.99, "de": 0.01}])
        assert lang == "en" and p == pytest.approx(0.63)

    def test_language_missing_from_a_window_counts_as_zero(self):
        lang, p = tr._vote([{"en": 0.6}, {"es": 0.9}, {"en": 0.6}])
        assert lang == "en" and p == pytest.approx(0.4)


class TestTranscriberVote:
    def test_vote_winner_is_passed_to_whisper(self, monkeypatch):
        seen = []
        monkeypatch.setattr(
            tr, "_language_window_probs",
            lambda model, path: seen.append(path) or [{"en": 0.2, "es": 0.8}, {"en": 0.3, "es": 0.7}],
        )
        model = _Model()
        out = tr.Transcriber(model=model).transcribe_detailed(Path("s.mp3"))
        assert model.calls[0][1]["language"] == "es"
        assert out.language == "es" and out.language_probability == pytest.approx(0.75)
        assert seen == [Path("s.mp3")]

    def test_explicit_language_skips_the_vote(self, monkeypatch):
        monkeypatch.setattr(tr, "_language_window_probs", lambda *a: pytest.fail("vote ran"))
        model = _Model()
        out = tr.Transcriber(model=model).transcribe_detailed(Path("s.mp3"), language="de")
        assert model.calls[0][1]["language"] == "de"
        assert (out.language, out.language_probability) == ("de", None)

    def test_english_only_model_uses_en_without_voting(self, monkeypatch):
        monkeypatch.setattr(tr, "_language_window_probs", lambda *a: pytest.fail("vote ran"))
        model = _Model()
        model.is_multilingual = False
        out = tr.Transcriber(model=model).transcribe_detailed(Path("s.mp3"))
        assert model.calls[0][1]["language"] == "en"
        assert (out.language, out.language_probability) == ("en", None)

    def test_model_without_detect_language_is_called_as_before(self):
        class Plain:
            def __init__(self):
                self.calls = []

            def transcribe(self, audio, **opts):
                self.calls.append(opts)
                return {"segments": []}

        model = Plain()
        tr.Transcriber(model=model).transcribe_detailed(Path("s.mp3"))
        assert "language" not in model.calls[0]

    def test_vote_runs_on_the_separated_vocals(self, monkeypatch):
        import importlib.util
        import types

        monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
        fake_vs = types.ModuleType("syncalong.vocal_separator")
        setattr(fake_vs, "separate", lambda p: Path("/tmp/vocals.wav"))  # noqa: B010
        setattr(fake_vs, "cleanup_separation", lambda p: None)  # noqa: B010
        monkeypatch.setitem(sys.modules, "syncalong.vocal_separator", fake_vs)
        seen = []
        monkeypatch.setattr(tr, "_language_window_probs", lambda model, path: seen.append(path) or [{"en": 1.0}])
        tr.Transcriber(model=_Model()).transcribe_detailed(Path("s.mp3"), separate_vocals=True)
        assert seen == [Path("/tmp/vocals.wav")]
```

(`import syncalong.transcribe as tr` at the top of the file.)

- [ ] **Step 2: Run to verify failure** — `AttributeError: module 'syncalong.transcribe' has no attribute '_window_starts'`.

- [ ] **Step 3: Implement**

- `_window_starts`: starts `0, window, 2·window, …` below `max(1, content_frames)`; a start `k > 0` whose remaining content `content_frames - k` is less than `window_frames // 3` ends the list.
- `_spaced_indices`: all indices when `count <= limit`, else `round(i * (count - 1) / (limit - 1))` for `i` in `range(limit)`.
- `_vote`: sum each language's probability over the windows, divide by the number of windows, return the top language and its average.
- `_language_window_probs` is the only whisper-touching piece (lazy imports inside the function):

  ```python
  import whisper  # type: ignore[import-not-found]
  from whisper.audio import (  # type: ignore[import-not-found]
      N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim,
  )

  audio = whisper.load_audio(str(audio_path))
  mel = log_mel_spectrogram(audio, model.dims.n_mels, padding=N_SAMPLES)
  starts = _window_starts(mel.shape[-1] - N_FRAMES, N_FRAMES)
  probs = []
  for i in _spaced_indices(len(starts), MAX_LANGUAGE_WINDOWS):
      segment = pad_or_trim(mel[:, starts[i] : starts[i] + N_FRAMES], N_FRAMES)
      _, window_probs = model.detect_language(segment.to(model.device))
      probs.append(window_probs)
  return probs
  ```

- In `transcribe_detailed()`, after vocal separation and before building the options, resolve the language as described under Interfaces; `model.transcribe` is still called with the path string.

- [ ] **Step 4: Run** — full suite and quality gate green; every pre-existing `TestTranscriber` test passes unchanged.

- [ ] **Step 5: Verify against real Whisper (GPU)**

```bash
python benchmarks/accuracy.py --device cuda \
    --markdown ~/.cache/syncalong/jamendolyrics/results/vote.md \
    --json     ~/.cache/syncalong/jamendolyrics/results/vote.json
python benchmarks/accuracy.py --device cuda --models medium --separate-vocals \
    --json     ~/.cache/syncalong/jamendolyrics/results/vote-stems-medium.json
```

Expected, against `first30s.md`: wrong-language songs drop to at most 2 for `base` and at most 1 for every larger model; median AE drops for every model (`medium` to about 0.4 s). **Stem rule (from the spec):** if `medium` with `--separate-vocals` has more wrong-language songs than `medium` on the mix, change `transcribe_detailed()` to run the vote on the original audio path before separation, flip `test_vote_runs_on_the_separated_vocals` to expect `Path("s.mp3")`, and re-run the gate. Record which way it went in the commit message.

- [ ] **Step 6: Commit** — `feat(transcribe): detect language by a whole-song probability vote`

---

### Task 9: Default model `medium`

**Files:**
- Modify: `src/syncalong/transcribe.py`, `src/syncalong/pipeline.py`, `src/syncalong/server.py`, `src/syncalong/cli.py`
- Test: `tests/test_core.py` (new class `TestDefaultModel`)

**Interfaces:**
- Produces: `syncalong.transcribe.DEFAULT_MODEL = "medium"`, used for every declared default: `Transcriber(model_name=)`, `transcribe_audio(model_name=)`, `align(model_name=)`, `create_app(model_name=)`, `syncalong -m`, `syncalong-serve -m`. Not exported from the package root.

- [ ] **Step 1: Write the failing test**

```python
class TestDefaultModel:
    def test_every_default_is_medium(self):
        import inspect

        import syncalong.transcribe as tr
        from syncalong import cli, server

        assert tr.DEFAULT_MODEL == "medium"
        for func in (tr.Transcriber.__init__, tr.transcribe_audio, align, server.create_app):
            assert inspect.signature(func).parameters["model_name"].default == "medium"
        assert cli.build_parser().parse_args(["l.txt", "a.mp3"]).model == "medium"
        assert "(default: medium)" in cli.build_parser().format_help()

    def test_serve_defaults_to_medium(self, monkeypatch):
        import uvicorn

        import syncalong.server as server
        import syncalong.transcribe as tr
        from syncalong import cli

        seen = {}

        class FakeTranscriber:
            def __init__(self, model_name, *, device=None):
                seen["model"] = model_name

        monkeypatch.setattr(tr, "Transcriber", FakeTranscriber)
        monkeypatch.setattr(server, "create_app", lambda *a, **k: object())
        monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
        cli.serve_main([])
        assert seen["model"] == "medium"

    def test_remote_mode_note_only_for_a_non_default_model(self, tmp_path, monkeypatch, capsys):
        import syncalong.remote as remote
        from syncalong import cli

        lyr = tmp_path / "l.txt"
        lyr.write_text("hello\n", encoding="utf-8")
        aud = tmp_path / "a.mp3"
        aud.write_bytes(b"\x00")

        class FakeRemote:
            def __init__(self, base_url, *, token=None, timeout=300.0):
                pass

            def transcribe(self, *a, **k):
                return [WordTimestamp("hello", "hello", 1.0, 1.5)]

        monkeypatch.setattr(remote, "RemoteTranscriber", FakeRemote)
        cli.main([str(lyr), str(aud), "--server", "http://x"])
        assert "is ignored in remote mode" not in capsys.readouterr().err
        cli.main([str(lyr), str(aud), "--server", "http://x", "-m", "base"])
        assert "is ignored in remote mode" in capsys.readouterr().err
```

- [ ] **Step 2: Run to verify failure** — `AttributeError: DEFAULT_MODEL`.

- [ ] **Step 3: Implement** — add the constant; replace the six `"base"` default literals, the two `(default: base)` help strings, and the remote-mode `args.model != "base"` check. Docstrings that name the default follow.

- [ ] **Step 4: Run** — full suite and quality gate green.

- [ ] **Step 5: Commit** — `feat!: make medium the default Whisper model`

---

### Task 10: Speed benchmark — drop the match-count outputs

**Files:**
- Modify: `benchmarks/benchmark.py`, `benchmarks/README.md`

`benchmark.py` imports torch and whisper at module level and has no tests; verification is a real run.

- [ ] **Step 1: Edit `benchmarks/benchmark.py`** — remove `Result.matched` / `Result.total`, the `match_rate()` function, the `Matched` table column and the `match N/M` progress text, and the per-model match table in the separation report (the separation timing table stays). The `lyrics` argument remains: it still feeds the lyrics prompt; its help text loses "(match rate)". Update the module docstring, which promises "the resulting lyric-line match rate"; point to `accuracy.py` for accuracy.

- [ ] **Step 2: Verify**

```bash
python benchmarks/benchmark.py --help
python benchmarks/benchmark.py <a local audio file under test/> <its lyrics file> --models tiny --devices cuda
```

Expected: help prints; the run prints a table whose header is `| Model | Device | Load (s) | Transcribe (s) | Speed | Peak VRAM |`. Then `ruff check . && black --check .`.

- [ ] **Step 3: Update `benchmarks/README.md`** — remove the **Matched** metric; add an "Accuracy benchmark" section for `accuracy.py`: what it measures (line-start error against JamendoLyrics ground truth), the command line from Task 7, the metric definitions from the spec, where data is cached, the licensing rule (audio and lyrics are per-song Creative Commons, mostly NonCommercial — never commit them), and the transcript cache.

- [ ] **Step 4: Commit** — `refactor(benchmarks): remove the uninformative match count from the speed benchmark`

---

### Task 11: Published numbers and documentation

**Files:**
- Modify: `docs/benchmarks.md`, `docs/how-it-works.md`, `docs/cli.md`, `docs/library.md`, `docs/remote.md`, `README.md`, `CLAUDE.md`, `CHANGELOG.md`, `src/syncalong/vocal_separator.py` (module docstring only)

- [ ] **Step 1: Produce the published table (real run, GPU)**

```bash
python benchmarks/accuracy.py --device cuda \
    --markdown ~/.cache/syncalong/jamendolyrics/results/release.md \
    --json     ~/.cache/syncalong/jamendolyrics/results/release.json
```

Served from the transcript cache where Task 8's run already covered a model. This table, together with `first30s.md` from Task 7, is the source for every number written below. If `large-v2` beats `medium` clearly on both median AE and share within 0.3 s, the docs recommend it for GPU users; the default stays `medium` either way.

- [ ] **Step 2: `docs/benchmarks.md`** — delete "Does separation improve alignment?" (heading, table, paragraph; keep the torchcodec admonition) and the "Accuracy note"; add an "Accuracy" section: method (JamendoLyrics, 79 songs, four languages, line starts, the metric definitions), the per-model table for 2.1 with the 2.0.1 first-30 s rows beside it, the observation about each model's early timing bias only as far as the numbers show it, the statement that line-level numbers are not comparable with published word-level results, and the reproduce command. Fix the sentence calling `turbo` "the sweet spot" so it speaks of speed only.

- [ ] **Step 3: Remaining pages**

| File | Change |
|---|---|
| `docs/how-it-works.md` | the lyrics prompt conditions only the first 30 s window; the whole-song language vote; measured vs estimated lines and why estimated ones are unreliable |
| `docs/cli.md` | default model `medium` (cost: 1.5 GB download, about 5 GB VRAM, roughly eleven times `base` on CPU; `-m small` is the fast CPU choice); the new summary and warning text; when to pass `-l` |
| `docs/library.md` | default model; `AlignmentResult` fields `lines`, `measured`, `estimated`, `sung`, `word_coverage`, `language`; `matched` documented precisely; `TimedLine`, `align_lines`, `Transcription`, `transcribe_detailed()`; examples use `measured` instead of `matched` |
| `docs/remote.md` | `/transcribe` response fields `language`, `language_probability` |
| `README.md` | default model in the options table and examples; result fields; the how-it-works summary |
| `src/syncalong/vocal_separator.py` | docstring: replace "dramatically improves alignment accuracy" with "helps on some material; measure it with `benchmarks/accuracy.py`" |
| `CLAUDE.md` | 18 public names; new fields and functions per module; `benchmarks/accuracy.py`; default model; new test classes and files |
| `CHANGELOG.md` | under `[Unreleased]`, a 2.1.0 entry — Added: accuracy benchmark, result fields, `TimedLine`/`align_lines`/`Transcription`, `transcribe_detailed()`, server response fields, low-coverage warning. Changed: language detection (whole-song vote), default model `medium`, CLI summary text. Fixed: documentation claims based on the match count |

- [ ] **Step 4: Verify**

```bash
python -m pytest tests/ -q && ruff check . && black --check . && pyright src
mkdocs build --strict
python -c "import syncalong, sys; assert not {'whisper','torch','fastapi','numpy'} & set(sys.modules)"
git status --short   # nothing under ~/.cache, no audio, no lyrics, no result JSON
```

All green; `git grep -n '"base"' src/` shows no remaining default.

- [ ] **Step 5: Commit** — `docs: accuracy benchmark results and 2.1 behaviour`
