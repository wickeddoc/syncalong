"""Tests for lyrics parsing, alignment, and LRC formatting.

These tests don't require Whisper or audio files — they exercise the
text-processing pipeline with synthetic WordTimestamp data.

Run with: python -m pytest tests/
"""

from __future__ import annotations

import tempfile
import textwrap
from pathlib import Path

import pytest

from syncalong.align import (
    _dp_align,
    _word_score,
    align_lines,
    align_lyrics_to_transcript,
)
from syncalong.formatter import _seconds_to_lrc, format_lrc
from syncalong.lyrics import LyricLine, lyrics_prompt, parse_lyrics, parse_lyrics_text
from syncalong.pipeline import AlignmentResult, align, align_to_lrc, build_result
from syncalong.textnorm import normalize
from syncalong.transcribe import (
    Transcriber,
    Transcription,
    WordTimestamp,
    _build_transcribe_options,
    detailed_transcription,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_lyrics_file(text: str) -> Path:
    """Write text to a temp file and return its path."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(textwrap.dedent(text))
    return Path(tmp.name)


def _make_transcript(
    words_and_times: list[tuple[str, float, float]],
) -> list[WordTimestamp]:
    """Build a list of WordTimestamp from (word, start, end) tuples."""
    return [
        WordTimestamp(word=w.lower(), raw=w, start=s, end=e)
        for w, s, e in words_and_times
    ]


class _FakeModel:
    """Stand-in for a loaded Whisper model; records calls, returns canned result."""

    def __init__(self, result):
        self._result = result
        self.calls = []

    def transcribe(self, audio, **opts):
        self.calls.append((audio, opts))
        return self._result


# ---------------------------------------------------------------------------
# Lyrics parsing
# ---------------------------------------------------------------------------


class TestParseLyrics:
    def test_basic(self):
        path = _make_lyrics_file("Hello world\nGoodbye moon\n")
        lines = parse_lyrics(path)
        assert len(lines) == 2
        assert lines[0].words == ["hello", "world"]
        assert lines[1].words == ["goodbye", "moon"]
        assert not lines[0].is_blank

    def test_blank_lines(self):
        path = _make_lyrics_file("Line one\n\nLine three\n")
        lines = parse_lyrics(path)
        assert len(lines) == 3
        assert lines[1].is_blank
        assert lines[1].words == []

    def test_section_headers(self):
        path = _make_lyrics_file("[Chorus]\nLa la la\n(Bridge)\nDum dum\n")
        lines = parse_lyrics(path)
        assert lines[0].is_blank  # [Chorus] treated as blank
        assert lines[0].raw == "[Chorus]"
        assert lines[2].is_blank  # (Bridge) treated as blank
        assert lines[1].words == ["la", "la", "la"]

    def test_normalize_strips_accents_and_case(self):
        assert normalize("Café déjà") == "cafe deja"

    def test_normalize_splits_hyphenated_words(self):
        # Whisper emits "deja vu" as two words — hyphens must become
        # word boundaries, not be deleted.
        assert normalize("déjà-vu") == "deja vu"

    def test_normalize_keeps_contractions_joined(self):
        assert normalize("don't") == "dont"
        assert normalize("don’t") == "dont"  # curly apostrophe

    def test_punctuation_stripping(self):
        path = _make_lyrics_file("Don't stop, believin'!\n")
        lines = parse_lyrics(path)
        # Punctuation is removed in normalized words
        assert "dont" in lines[0].words
        assert "stop" in lines[0].words
        assert "believin" in lines[0].words


class TestParseLyricsText:
    def test_parses_text_without_a_file(self):
        lines = parse_lyrics_text("Hello world\nGoodbye moon\n")
        assert [ln.words for ln in lines] == [["hello", "world"], ["goodbye", "moon"]]
        assert not lines[0].is_blank

    def test_matches_parse_lyrics_on_same_content(self):
        text = "[Chorus]\nLa la la\n\nDon’t stop\n"
        path = _make_lyrics_file(text)
        from_file = [(ln.raw, ln.words, ln.is_blank) for ln in parse_lyrics(path)]
        from_text = [(ln.raw, ln.words, ln.is_blank) for ln in parse_lyrics_text(text)]
        assert from_file == from_text


# ---------------------------------------------------------------------------
# Lyrics prompt for Whisper biasing
# ---------------------------------------------------------------------------


class TestLyricsPrompt:
    def test_joins_non_blank_lines_with_original_text(self):
        path = _make_lyrics_file("[Verse 1]\nHello world\n\nDon't stop\n")
        lines = parse_lyrics(path)
        prompt = lyrics_prompt(lines)
        # Original text, blanks and section headers excluded
        assert prompt == "Hello world Don't stop"

    def test_truncates_at_word_boundary(self):
        path = _make_lyrics_file("alpha beta gamma delta\n")
        lines = parse_lyrics(path)
        prompt = lyrics_prompt(lines, max_chars=12)
        assert prompt == "alpha beta"

    def test_empty_lyrics_give_empty_prompt(self):
        path = _make_lyrics_file("\n\n")
        lines = parse_lyrics(path)
        assert lyrics_prompt(lines) == ""


# ---------------------------------------------------------------------------
# Whisper transcription options
# ---------------------------------------------------------------------------


class TestTranscribeOptions:
    def test_defaults_disable_conditioning(self):
        opts = _build_transcribe_options(language=None, initial_prompt=None)
        assert opts["word_timestamps"] is True
        assert opts["condition_on_previous_text"] is False
        assert "language" not in opts
        assert "initial_prompt" not in opts

    def test_language_and_prompt_passthrough(self):
        opts = _build_transcribe_options(language="de", initial_prompt="Hallo Welt")
        assert opts["language"] == "de"
        assert opts["initial_prompt"] == "Hallo Welt"

    def test_parser_accepts_all_whisper_model_names(self):
        from syncalong.cli import build_parser

        parser = build_parser()
        for model in ["turbo", "small.en", "large-v3", "base"]:
            args = parser.parse_args(["l.txt", "a.mp3", "-m", model])
            assert args.model == model

    def test_cli_flag_disables_lyrics_prompt(self):
        from syncalong.cli import build_parser

        parser = build_parser()
        assert parser.parse_args(["l.txt", "a.mp3"]).no_lyrics_prompt is False
        assert (
            parser.parse_args(["l.txt", "a.mp3", "--no-lyrics-prompt"]).no_lyrics_prompt
            is True
        )


# ---------------------------------------------------------------------------
# Transcriber class
# ---------------------------------------------------------------------------


class TestTranscriber:
    def test_injected_model_extracts_words_and_forwards_options(self):
        result = {
            "segments": [
                {
                    "words": [
                        {"word": " Hello", "start": 1.0, "end": 1.5},
                        {"word": " world", "start": 2.0, "end": 2.5},
                    ]
                }
            ]
        }
        fake = _FakeModel(result)
        tx = Transcriber(model=fake)
        words = tx.transcribe(Path("song.mp3"), language="en", initial_prompt="hi")
        assert [w.word for w in words] == ["hello", "world"]
        assert [w.start for w in words] == [1.0, 2.0]
        _, opts = fake.calls[0]
        assert opts["word_timestamps"] is True
        assert opts["condition_on_previous_text"] is False
        assert opts["language"] == "en"
        assert opts["initial_prompt"] == "hi"

    def test_reuses_same_model_across_calls(self):
        fake = _FakeModel({"segments": []})
        tx = Transcriber(model=fake)
        tx.transcribe(Path("a.mp3"))
        tx.transcribe(Path("b.mp3"))
        assert len(fake.calls) == 2

    def test_model_name_retained_on_load_path(self, monkeypatch):
        import sys
        import types

        import syncalong.transcribe as tr

        fake = _FakeModel({"segments": []})
        fake_whisper = types.ModuleType("whisper")
        # setattr (not attribute assignment) keeps type checkers happy about
        # adding a member to a ModuleType instance.
        setattr(fake_whisper, "load_model", lambda name: fake)  # noqa: B010
        monkeypatch.setitem(sys.modules, "whisper", fake_whisper)
        tx = tr.Transcriber("medium")
        assert tx.model_name == "medium"
        assert tx._model is fake

    def test_model_name_none_when_model_injected(self):
        tx = Transcriber(model=_FakeModel({"segments": []}))
        assert tx.model_name is None

    def test_transcribe_audio_delegates_to_transcriber(self, monkeypatch):
        import syncalong.transcribe as tr

        captured = {}

        class FakeTranscriber:
            def __init__(self, model_name="base", *, model=None):
                captured["model_name"] = model_name

            def transcribe(
                self,
                audio_path,
                *,
                language=None,
                initial_prompt=None,
                separate_vocals=False,
            ):
                captured["args"] = (
                    audio_path,
                    language,
                    initial_prompt,
                    separate_vocals,
                )
                return [WordTimestamp("hi", "hi", 0.0, 0.5)]

        monkeypatch.setattr(tr, "Transcriber", FakeTranscriber)
        words = tr.transcribe_audio(
            Path("s.mp3"), model_name="small", language="de", initial_prompt="x"
        )
        assert captured["model_name"] == "small"
        assert captured["args"] == (Path("s.mp3"), "de", "x", False)
        assert words[0].word == "hi"

    def test_device_forwarded_to_load_model(self, monkeypatch):
        import sys
        import types

        import syncalong.transcribe as tr

        captured = {}
        fake = _FakeModel({"segments": []})
        fake_whisper = types.ModuleType("whisper")

        def load_model(name, device=None):
            captured["name"] = name
            captured["device"] = device
            return fake

        setattr(fake_whisper, "load_model", load_model)  # noqa: B010
        monkeypatch.setitem(sys.modules, "whisper", fake_whisper)
        tr.Transcriber("small", device="cuda")
        assert captured == {"name": "small", "device": "cuda"}

    def test_separate_vocals_missing_demucs_raises(self, monkeypatch):
        import importlib.util

        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
        tx = Transcriber(model=_FakeModel({"segments": []}))
        with pytest.raises(ModuleNotFoundError):
            tx.transcribe(Path("song.mp3"), separate_vocals=True)

    def test_separate_vocals_runs_demucs_then_transcribes(self, monkeypatch):
        import importlib.util

        import syncalong.transcribe as tr

        monkeypatch.setattr(
            importlib.util, "find_spec", lambda name: object()
        )  # pretend demucs is installed
        fake_vs = __import__("types").ModuleType("syncalong.vocal_separator")
        setattr(fake_vs, "separate", lambda p: Path("/tmp/vocals.wav"))  # noqa: B010
        setattr(fake_vs, "cleanup_separation", lambda p: None)  # noqa: B010
        monkeypatch.setitem(
            __import__("sys").modules, "syncalong.vocal_separator", fake_vs
        )
        fake = _FakeModel({"segments": []})
        tx = tr.Transcriber(model=fake)
        tx.transcribe(Path("song.mp3"), separate_vocals=True)
        assert fake.calls[0][0] == "/tmp/vocals.wav"  # transcribed the vocals path

    def _fake_vocal_separator(self, monkeypatch, vocals=Path("/tmp/vocals.wav")):
        """Install a fake vocal_separator module; return its cleanup call log."""
        import importlib.util
        import sys
        import types

        monkeypatch.setattr(
            importlib.util, "find_spec", lambda name: object()
        )  # pretend demucs is installed
        cleaned = []
        fake_vs = types.ModuleType("syncalong.vocal_separator")
        setattr(fake_vs, "separate", lambda p: vocals)  # noqa: B010
        setattr(fake_vs, "cleanup_separation", cleaned.append)  # noqa: B010
        monkeypatch.setitem(sys.modules, "syncalong.vocal_separator", fake_vs)
        return cleaned

    def test_separate_vocals_cleans_up_after_transcription(self, monkeypatch):
        # The server keeps one Transcriber alive for weeks; per-request demucs
        # output must be reclaimed per call, not left for atexit.
        cleaned = self._fake_vocal_separator(monkeypatch)
        tx = Transcriber(model=_FakeModel({"segments": []}))
        tx.transcribe(Path("song.mp3"), separate_vocals=True)
        assert cleaned == [Path("/tmp/vocals.wav")]

    def test_separate_vocals_cleans_up_when_transcription_fails(self, monkeypatch):
        cleaned = self._fake_vocal_separator(monkeypatch)

        class ExplodingModel:
            def transcribe(self, audio_path, **opts):
                raise RuntimeError("boom")

        tx = Transcriber(model=ExplodingModel())
        with pytest.raises(RuntimeError):
            tx.transcribe(Path("song.mp3"), separate_vocals=True)
        assert cleaned == [Path("/tmp/vocals.wav")]


class TestTranscriptionDetail:
    RESULT = {
        "language": "de",
        "segments": [{"words": [{"word": " Hallo", "start": 1.0, "end": 1.5}]}],
    }

    def test_reports_the_models_language(self):
        tx = Transcriber(model=_FakeModel(self.RESULT))
        out = tx.transcribe_detailed(Path("s.mp3"))
        assert isinstance(out, Transcription)
        assert [w.word for w in out.words] == ["hallo"]
        assert (out.language, out.language_probability) == ("de", None)

    def test_callers_language_wins(self):
        tx = Transcriber(model=_FakeModel(self.RESULT))
        assert tx.transcribe_detailed(Path("s.mp3"), language="en").language == "en"

    def test_language_unknown_is_none(self):
        tx = Transcriber(model=_FakeModel({"segments": []}))
        out = tx.transcribe_detailed(Path("s.mp3"))
        assert (out.words, out.language) == ([], None)

    def test_transcribe_returns_the_same_words(self):
        tx = Transcriber(model=_FakeModel(self.RESULT))
        detailed = tx.transcribe_detailed(Path("s.mp3")).words
        assert tx.transcribe(Path("s.mp3")) == detailed

    def test_helper_falls_back_to_plain_transcribe(self):
        class Plain:
            def transcribe(
                self,
                audio_path,
                *,
                language=None,
                initial_prompt=None,
                separate_vocals=False,
            ):
                return [WordTimestamp("hi", "hi", 0.0, 0.5)]

        out = detailed_transcription(Plain(), Path("s.mp3"), language="de")
        assert out == Transcription([WordTimestamp("hi", "hi", 0.0, 0.5)], "de", None)
        assert detailed_transcription(Plain(), Path("s.mp3")).language is None

    def test_helper_uses_transcribe_detailed_when_available(self):
        tx = Transcriber(model=_FakeModel(self.RESULT))
        assert detailed_transcription(tx, Path("s.mp3")).language == "de"

    def test_subclass_overriding_only_transcribe_is_honoured(self):
        class Custom(Transcriber):
            def transcribe(self, audio_path, **kwargs):
                return [WordTimestamp("mine", "mine", 0.0, 1.0)]

        tx = Custom(model=_FakeModel(self.RESULT))
        out = detailed_transcription(tx, Path("s.mp3"))
        assert [w.word for w in out.words] == ["mine"]

    def test_transcribe_patched_on_the_class_is_honoured(self, monkeypatch):
        def fake(self, audio_path, **kwargs):
            return [WordTimestamp("patched", "patched", 0.0, 1.0)]

        monkeypatch.setattr(Transcriber, "transcribe", fake)
        tx = Transcriber(model=_FakeModel(self.RESULT))
        out = detailed_transcription(tx, Path("s.mp3"))
        assert [w.word for w in out.words] == ["patched"]

    def test_transcribe_stubbed_on_the_instance_is_honoured(self):
        tx = Transcriber(model=_FakeModel(self.RESULT))
        stub = [WordTimestamp("stub", "stub", 0.0, 1.0)]
        setattr(tx, "transcribe", lambda audio_path, **kwargs: stub)  # noqa: B010
        assert detailed_transcription(tx, Path("s.mp3")).words == stub

    def test_remote_transcribe_patched_on_the_class_is_honoured(self, monkeypatch):
        from syncalong.remote import RemoteTranscriber

        def fake(self, audio_path, **kwargs):
            return [WordTimestamp("remote", "remote", 0.0, 1.0)]

        monkeypatch.setattr(RemoteTranscriber, "transcribe", fake)
        out = detailed_transcription(RemoteTranscriber("http://x"), Path("s.mp3"))
        assert [w.word for w in out.words] == ["remote"]

    def test_align_uses_a_mock_patched_transcribe(self):
        from unittest import mock

        tx = Transcriber(model=_FakeModel({"segments": []}))
        words = [WordTimestamp("hello", "hello", 1.0, 1.5)]
        with mock.patch.object(Transcriber, "transcribe", return_value=words) as m:
            res = align("hello\n", "s.mp3", transcriber=tx)
        assert m.called
        assert res.measured == 1

    def test_third_party_class_with_both_methods_gets_detail(self):
        class Own:
            def transcribe(self, audio_path, **kwargs):
                return self.transcribe_detailed(audio_path, **kwargs).words

            def transcribe_detailed(self, audio_path, **kwargs):
                return Transcription([], "pt", 0.8)

        assert detailed_transcription(Own(), Path("s.mp3")).language == "pt"

    def test_subclass_overriding_only_transcribe_detailed_is_honoured(self):
        class Custom(Transcriber):
            def transcribe_detailed(self, audio_path, **kwargs):
                return Transcription([], "xx", 0.5)

        tx = Custom(model=_FakeModel(self.RESULT))
        assert detailed_transcription(tx, Path("s.mp3")).language == "xx"
        assert tx.transcribe(Path("s.mp3")) == []


# ---------------------------------------------------------------------------
# WordTimestamp wire (de)serialization
# ---------------------------------------------------------------------------


class TestWordTimestampWire:
    def test_to_dict_shape(self):
        w = WordTimestamp(word="hi", raw="Hi", start=1.0, end=1.5)
        assert w.to_dict() == {"word": "hi", "raw": "Hi", "start": 1.0, "end": 1.5}

    def test_from_dict_rebuilds(self):
        d = {"word": "hi", "raw": "Hi", "start": "1.0", "end": "1.5"}
        w = WordTimestamp.from_dict(d)
        assert w == WordTimestamp(word="hi", raw="Hi", start=1.0, end=1.5)
        assert isinstance(w.start, float) and isinstance(w.end, float)

    def test_roundtrip(self):
        w = WordTimestamp(word="x", raw="X", start=0.25, end=0.75)
        assert WordTimestamp.from_dict(w.to_dict()) == w


# ---------------------------------------------------------------------------
# Word scoring
# ---------------------------------------------------------------------------


class TestWordScore:
    def test_identical(self):
        assert _word_score("hello", "hello") == 100.0

    def test_similar(self):
        score = _word_score("hello", "helo")
        assert score > 70.0

    def test_dissimilar(self):
        score = _word_score("hello", "xyz")
        assert score < 50.0


# ---------------------------------------------------------------------------
# DP alignment
# ---------------------------------------------------------------------------


class TestDPAlign:
    def test_exact_match(self):
        lyric = ["hello", "beautiful", "world"]
        transcript = _make_transcript(
            [
                ("hello", 1.0, 1.5),
                ("beautiful", 2.0, 2.5),
                ("world", 3.0, 3.5),
            ]
        )
        mapping = _dp_align(lyric, transcript, threshold=55.0)
        assert mapping == {0: 0, 1: 1, 2: 2}

    def test_extra_transcript_words(self):
        lyric = ["hello", "world"]
        transcript = _make_transcript(
            [
                ("um", 0.5, 0.8),
                ("hello", 1.0, 1.5),
                ("uh", 1.8, 2.0),
                ("world", 3.0, 3.5),
            ]
        )
        mapping = _dp_align(lyric, transcript, threshold=55.0)
        assert mapping[0] == 1  # "hello" → transcript[1]
        assert mapping[1] == 3  # "world" → transcript[3]

    def test_fuzzy_match(self):
        lyric = ["running", "through"]
        transcript = _make_transcript(
            [
                ("runnin", 1.0, 1.5),
                ("through", 2.0, 2.5),
            ]
        )
        mapping = _dp_align(lyric, transcript, threshold=55.0)
        assert 0 in mapping  # "running" ≈ "runnin"
        assert 1 in mapping

    def test_empty_inputs(self):
        assert _dp_align([], [], threshold=55.0) == {}
        transcript = _make_transcript([("hello", 1.0, 1.5)])
        assert _dp_align([], transcript, threshold=55.0) == {}


# ---------------------------------------------------------------------------
# Full alignment pipeline
# ---------------------------------------------------------------------------


class TestAlignLyricsToTranscript:
    def test_repeated_chorus_does_not_cross_match(self):
        # The same line sung twice must map to two different points in the
        # audio — monotonicity prevents the repeats from collapsing onto
        # the first occurrence.
        path = _make_lyrics_file("la la la\nsomething else\nla la la\n")
        lines = parse_lyrics(path)
        transcript = _make_transcript(
            [
                ("la", 1.0, 1.2),
                ("la", 1.3, 1.5),
                ("la", 1.6, 1.8),
                ("something", 5.0, 5.5),
                ("else", 5.6, 6.0),
                ("la", 10.0, 10.2),
                ("la", 10.3, 10.5),
                ("la", 10.6, 10.8),
            ]
        )
        result = align_lyrics_to_transcript(lines, transcript)
        assert result[0][1] == 1.0
        assert result[1][1] == 5.0
        assert result[2][1] == 10.0

    def test_unmatched_line_gets_interpolated_timestamp(self):
        path = _make_lyrics_file("hello world\nxylophone zebra\ngoodbye moon\n")
        lines = parse_lyrics(path)
        transcript = _make_transcript(
            [
                ("hello", 0.0, 0.5),
                ("world", 1.0, 1.5),
                # "xylophone zebra" never appears in the transcript
                ("goodbye", 10.0, 10.5),
                ("moon", 11.0, 11.5),
            ]
        )
        result = align_lyrics_to_transcript(lines, transcript)
        assert result[1][1] == pytest.approx(5.0)  # midpoint of 0.0 and 10.0

    def test_lines_before_first_match_are_extrapolated(self):
        path = _make_lyrics_file("xylophone zebra\nhello world\n")
        lines = parse_lyrics(path)
        transcript = _make_transcript(
            [
                # Unmatched audio before the first matched lyric line
                ("blah", 2.0, 2.5),
                ("hello", 6.0, 6.5),
                ("world", 7.0, 7.5),
            ]
        )
        result = align_lyrics_to_transcript(lines, transcript)
        # Halfway between transcript start (2.0) and the first anchor (6.0)
        assert result[0][1] == pytest.approx(4.0)
        assert result[1][1] == 6.0

    def test_lines_after_last_match_are_extrapolated(self):
        path = _make_lyrics_file("hello world\nxylophone zebra\n")
        lines = parse_lyrics(path)
        transcript = _make_transcript(
            [
                ("hello", 1.0, 1.5),
                ("world", 2.0, 2.5),
                ("blah", 9.5, 10.0),
            ]
        )
        result = align_lyrics_to_transcript(lines, transcript)
        assert result[0][1] == 1.0
        # Halfway between the last anchor (1.0) and transcript end (10.0)
        assert result[1][1] == pytest.approx(5.5)

    def test_no_matches_at_all_leaves_all_lines_untimed(self):
        path = _make_lyrics_file("xylophone zebra\n")
        lines = parse_lyrics(path)
        transcript = _make_transcript([("blah", 1.0, 1.5)])
        result = align_lyrics_to_transcript(lines, transcript)
        assert result[0][1] is None

    def test_simple_two_lines(self):
        path = _make_lyrics_file("hello world\ngoodbye moon\n")
        lines = parse_lyrics(path)
        transcript = _make_transcript(
            [
                ("hello", 1.0, 1.5),
                ("world", 2.0, 2.5),
                ("goodbye", 4.0, 4.5),
                ("moon", 5.0, 5.5),
            ]
        )
        result = align_lyrics_to_transcript(lines, transcript)
        assert len(result) == 2
        assert result[0][1] == 1.0  # First line starts at "hello"
        assert result[1][1] == 4.0  # Second line starts at "goodbye"


class TestAlignLines:
    LYRICS = "zzzz qqqq\nhello world\n\nxyzzy plugh\ngoodbye moon\nvvvv kkkk\n"
    TRANSCRIPT = [
        ("la", 2.0, 2.5),
        ("hello", 10.0, 10.5),
        ("world", 11.0, 11.5),
        ("goodbye", 20.0, 20.5),
        ("moon", 21.0, 21.5),
        ("yeah", 29.0, 30.0),
    ]

    def test_sources_and_matched_words(self):
        out = align_lines(
            parse_lyrics_text(self.LYRICS), _make_transcript(self.TRANSCRIPT)
        )
        assert [t.source for t in out] == [
            "extrapolated",
            "matched",
            None,
            "interpolated",
            "matched",
            "extrapolated",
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
        out = align_lines(
            parse_lyrics_text("hello world\ngoodbye moon\n"), _make_transcript(words)
        )
        assert [(t.timestamp, t.source, t.matched_words) for t in out] == [
            (None, None, 0)
        ] * 2


# ---------------------------------------------------------------------------
# Vocal separation (demucs faked — real runs need the optional extra)
# ---------------------------------------------------------------------------


class TestVocalSeparator:
    def _fake_run(self, returncode=0, make_vocals=True):
        import subprocess

        calls = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            if make_vocals:
                outdir = Path(cmd[cmd.index("-o") + 1])
                stem_dir = outdir / "htdemucs" / "song"
                stem_dir.mkdir(parents=True)
                (stem_dir / "vocals.wav").write_bytes(b"")
            return subprocess.CompletedProcess(cmd, returncode)

        return fake_run, calls

    def test_returns_vocals_path_and_registers_cleanup(self, monkeypatch):
        from syncalong import vocal_separator as vs

        registered = []
        monkeypatch.setattr(
            vs.atexit,
            "register",
            lambda fn, *a, **kw: registered.append((fn, a, kw)),
        )
        fake_run, calls = self._fake_run()
        monkeypatch.setattr(vs.subprocess, "run", fake_run)

        vocals = vs.separate(Path("song.mp3"))
        assert vocals.name == "vocals.wav"
        assert vocals.is_file()

        # Demucs output must not pollute stdout (reserved for LRC), and
        # must not be captured (progress should stream to the user).
        _, kwargs = calls[0]
        assert not kwargs.get("capture_output")

        # The registered cleanup removes the temp dir
        assert registered
        for fn, a, kw in registered:
            fn(*a, **kw)
        assert not vocals.exists()

    def test_raises_on_demucs_failure(self, monkeypatch):
        from syncalong import vocal_separator as vs

        monkeypatch.setattr(vs.atexit, "register", lambda *a, **kw: None)
        fake_run, _ = self._fake_run(returncode=1, make_vocals=False)
        monkeypatch.setattr(vs.subprocess, "run", fake_run)

        with pytest.raises(RuntimeError):
            vs.separate(Path("song.mp3"))

    def test_cleanup_separation_removes_outdir_immediately(self, monkeypatch):
        from syncalong import vocal_separator as vs

        registered = []
        monkeypatch.setattr(
            vs.atexit,
            "register",
            lambda fn, *a, **kw: registered.append((fn, a, kw)),
        )
        fake_run, calls = self._fake_run()
        monkeypatch.setattr(vs.subprocess, "run", fake_run)

        vocals = vs.separate(Path("song.mp3"))
        cmd, _ = calls[0]
        outdir = Path(cmd[cmd.index("-o") + 1])
        assert outdir.is_dir()

        # A long-running caller (the server) must be able to reclaim the
        # temp dir right after transcription, not at process exit.
        vs.cleanup_separation(vocals)
        assert not outdir.exists()

        # The atexit backstop must stay harmless after early cleanup.
        for fn, a, kw in registered:
            fn(*a, **kw)

    def test_cleanup_separation_unknown_path_is_noop(self):
        from syncalong import vocal_separator as vs

        vs.cleanup_separation(Path("/nonexistent/vocals.wav"))

    def test_demucs_failure_cleans_up_outdir(self, monkeypatch):
        from syncalong import vocal_separator as vs

        monkeypatch.setattr(vs.atexit, "register", lambda *a, **kw: None)
        fake_run, calls = self._fake_run(returncode=1, make_vocals=False)
        monkeypatch.setattr(vs.subprocess, "run", fake_run)

        with pytest.raises(RuntimeError):
            vs.separate(Path("song.mp3"))
        cmd, _ = calls[0]
        outdir = Path(cmd[cmd.index("-o") + 1])
        assert not outdir.exists()

    def test_missing_vocals_output_cleans_up_outdir(self, monkeypatch):
        from syncalong import vocal_separator as vs

        monkeypatch.setattr(vs.atexit, "register", lambda *a, **kw: None)
        fake_run, calls = self._fake_run(returncode=0, make_vocals=False)
        monkeypatch.setattr(vs.subprocess, "run", fake_run)

        with pytest.raises(FileNotFoundError):
            vs.separate(Path("song.mp3"))
        cmd, _ = calls[0]
        outdir = Path(cmd[cmd.index("-o") + 1])
        assert not outdir.exists()


# ---------------------------------------------------------------------------
# CLI vocal-separation guard
# ---------------------------------------------------------------------------


class TestResolveAudioPath:
    def test_passthrough_without_separation(self):
        from syncalong import cli

        audio = Path("song.mp3")
        assert cli.resolve_audio_path(audio, separate_vocals=False) is audio

    def test_missing_demucs_exits_with_install_hint(self, monkeypatch, capsys):
        from syncalong import cli

        monkeypatch.setattr(cli, "_demucs_available", lambda: False)
        with pytest.raises(SystemExit):
            cli.resolve_audio_path(Path("song.mp3"), separate_vocals=True)
        err = capsys.readouterr().err
        assert "vocal-separation" in err


class TestCliRemote:
    def _lyrics_and_audio(self, tmp_path):
        lyr = tmp_path / "l.txt"
        lyr.write_text("hello world\ngoodbye moon\n", encoding="utf-8")
        aud = tmp_path / "a.mp3"
        aud.write_bytes(b"\x00")
        return lyr, aud

    def test_server_flag_uses_remote_transcriber(self, tmp_path, monkeypatch):
        import syncalong.remote as remote
        from syncalong import cli

        lyr, aud = self._lyrics_and_audio(tmp_path)
        captured = {}

        class FakeRemote:
            def __init__(self, base_url, *, token=None, timeout=300.0):
                captured["base_url"] = base_url
                captured["token"] = token

            def transcribe(
                self,
                audio_path,
                *,
                language=None,
                initial_prompt=None,
                separate_vocals=False,
            ):
                captured["separate_vocals"] = separate_vocals
                return [
                    WordTimestamp("hello", "hello", 1.0, 1.5),
                    WordTimestamp("world", "world", 2.0, 2.5),
                    WordTimestamp("goodbye", "goodbye", 4.0, 4.5),
                    WordTimestamp("moon", "moon", 5.0, 5.5),
                ]

        monkeypatch.setattr(remote, "RemoteTranscriber", FakeRemote)
        cli.main(
            [
                str(lyr),
                str(aud),
                "--server",
                "http://gpu:8000",
                "--token",
                "t",
                "--separate-vocals",
            ]
        )
        assert captured["base_url"] == "http://gpu:8000"
        assert captured["token"] == "t"
        assert captured["separate_vocals"] is True

    def test_server_from_env(self, tmp_path, monkeypatch):
        import syncalong.remote as remote
        from syncalong import cli

        lyr, aud = self._lyrics_and_audio(tmp_path)
        captured = {}

        class FakeRemote:
            def __init__(self, base_url, *, token=None, timeout=300.0):
                captured["base_url"] = base_url

            def transcribe(self, *a, **k):
                return [WordTimestamp("hello", "hello", 1.0, 1.5)]

        monkeypatch.setattr(remote, "RemoteTranscriber", FakeRemote)
        monkeypatch.setenv("SYNCALONG_SERVER", "http://env:9000")
        cli.main([str(lyr), str(aud)])
        assert captured["base_url"] == "http://env:9000"

    def test_local_without_whisper_shows_hint(self, tmp_path, monkeypatch, capsys):
        from syncalong import cli

        lyr, aud = self._lyrics_and_audio(tmp_path)
        monkeypatch.delenv("SYNCALONG_SERVER", raising=False)
        monkeypatch.setattr(cli, "_whisper_available", lambda: False)
        with pytest.raises(SystemExit):
            cli.main([str(lyr), str(aud)])
        assert "syncalong[whisper]" in capsys.readouterr().err


class TestCliSummary:
    WARNING = (
        "WARNING: only 41% of the lyric words were found in the audio; "
        "the timestamps are probably unreliable."
    )
    HINT = "Try another model (-m), an explicit language (-l), or --separate-vocals."
    DONE = "Done — 30 of 33 sung lines measured, 3 estimated."

    def _result(self, measured=30, estimated=3, sung=33, coverage=0.9):
        return AlignmentResult(
            timed_lines=[],
            lrc="",
            matched=measured + estimated,
            total=sung,
            measured=measured,
            estimated=estimated,
            sung=sung,
            word_coverage=coverage,
        )

    def _lines(self, result, transcription, language_given=False):
        from syncalong.cli import _summary_lines

        return _summary_lines(result, transcription, language_given=language_given)

    def test_detected_language_and_counts(self):
        lines = self._lines(self._result(), Transcription([], "en", 0.97))
        assert lines == ["Language: en (detected, p=0.97)", self.DONE]

    def test_language_line_variants(self):
        res = self._result()
        given = self._lines(res, Transcription([], "en"), language_given=True)
        assert given[0] == "Language: en (given)"
        assert self._lines(res, Transcription([], "en"))[0] == "Language: en"
        assert self._lines(res, Transcription([])) == [self.DONE]

    def test_low_coverage_warns(self):
        lines = self._lines(self._result(coverage=0.41), Transcription([]))
        assert lines[1:] == [self.WARNING, self.HINT]

    def test_threshold_is_exclusive(self):
        assert self._lines(self._result(coverage=0.70), Transcription([])) == [
            self.DONE
        ]

    def test_nothing_matched(self):
        lines = self._lines(self._result(0, 0, 33, 0.0), Transcription([]))
        assert lines[0] == (
            "Done — 0 of 33 sung lines measured, 0 estimated, "
            "33 without a timestamp."
        )
        assert lines[1].startswith("WARNING: only 0%")

    def test_no_sung_lines_does_not_warn(self):
        assert self._lines(self._result(0, 0, 0, 0.0), Transcription([])) == [
            "Done — 0 of 0 sung lines measured, 0 estimated."
        ]

    def _run(self, tmp_path, monkeypatch, capsys, words):
        from syncalong import cli

        lyr = tmp_path / "l.txt"
        lyr.write_text("hello world\ngoodbye moon\n", encoding="utf-8")
        aud = tmp_path / "a.mp3"
        aud.write_bytes(b"\x00")

        class FakeTranscriber:
            def __init__(self, model_name):
                pass

            def transcribe_detailed(
                self,
                audio_path,
                *,
                language=None,
                initial_prompt=None,
                separate_vocals=False,
            ):
                return Transcription(words, "en", 0.97)

        monkeypatch.setattr(cli, "_whisper_available", lambda: True)
        monkeypatch.setattr(cli, "Transcriber", FakeTranscriber)
        cli.main([str(lyr), str(aud)])
        return capsys.readouterr()

    def test_local_run_prints_summary_and_clean_lrc(
        self, tmp_path, monkeypatch, capsys
    ):
        words = [
            WordTimestamp("hello", "hello", 1.0, 1.5),
            WordTimestamp("world", "world", 2.0, 2.5),
            WordTimestamp("goodbye", "goodbye", 4.0, 4.5),
            WordTimestamp("moon", "moon", 5.0, 5.5),
        ]
        captured = self._run(tmp_path, monkeypatch, capsys, words)
        assert captured.out == "[00:01.00] hello world\n[00:04.00] goodbye moon\n"
        assert "Language: en (detected, p=0.97)" in captured.err
        assert "Done — 2 of 2 sung lines measured, 0 estimated." in captured.err
        assert "WARNING" not in captured.err

    def test_low_coverage_run_still_writes_lrc_and_exits_zero(
        self, tmp_path, monkeypatch, capsys
    ):
        words = [WordTimestamp("hello", "hello", 1.0, 1.5)]
        captured = self._run(tmp_path, monkeypatch, capsys, words)
        assert captured.out.startswith("[00:01.00] hello world\n")
        assert "WARNING: only 25% of the lyric words" in captured.err

    def test_unmatched_song_writes_untimed_lrc_and_warns(
        self, tmp_path, monkeypatch, capsys
    ):
        words = [WordTimestamp("zzzz", "zzzz", 1.0, 1.5)]
        captured = self._run(tmp_path, monkeypatch, capsys, words)
        assert captured.out == "hello world\ngoodbye moon\n"
        assert "2 without a timestamp." in captured.err
        assert "WARNING: only 0%" in captured.err


class TestServeMain:
    def test_builds_app_and_runs_uvicorn(self, monkeypatch):
        import uvicorn

        import syncalong.server as server
        import syncalong.transcribe as tr
        from syncalong import cli

        recorded = {}

        class FakeTranscriber:
            def __init__(self, model_name="base", *, device=None):
                recorded["model"] = model_name
                recorded["device"] = device

        monkeypatch.setattr(tr, "Transcriber", FakeTranscriber)

        fake_app = object()

        def fake_create_app(transcriber, *, token=None, allow_vocal_separation=True):
            recorded["token"] = token
            recorded["allow_sep"] = allow_vocal_separation
            return fake_app

        monkeypatch.setattr(server, "create_app", fake_create_app)

        def fake_run(app, host=None, port=None):
            recorded["run"] = (app, host, port)

        monkeypatch.setattr(uvicorn, "run", fake_run)

        cli.serve_main(
            [
                "-m",
                "small",
                "--host",
                "0.0.0.0",
                "--port",
                "9000",
                "--token",
                "sek",
                "--no-vocal-separation",
            ]
        )
        assert recorded["model"] == "small"
        assert recorded["token"] == "sek"
        assert recorded["allow_sep"] is False
        assert recorded["run"] == (fake_app, "0.0.0.0", 9000)

    def test_an_empty_token_argument_cannot_remove_the_environments_token(
        self, monkeypatch
    ):
        # The container's start-up check relies on this: it only looks at
        # SYNCALONG_TOKEN, so no command-line argument may be able to unset it.
        import uvicorn

        import syncalong.server as server
        import syncalong.transcribe as tr
        from syncalong import cli

        seen = {}

        class FakeTranscriber:
            def __init__(self, model_name, *, device=None):
                pass

        def fake_create_app(transcriber, *, token=None, allow_vocal_separation=True):
            seen["token"] = token
            return object()

        monkeypatch.setattr(tr, "Transcriber", FakeTranscriber)
        monkeypatch.setattr(server, "create_app", fake_create_app)
        monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
        monkeypatch.setenv("SYNCALONG_TOKEN", "from-env")
        for argv in (["--token", ""], ["--token="], ["--token", "x", "--token", ""]):
            cli.serve_main(argv)
            assert seen["token"] == "from-env", argv

    def _serve(self, monkeypatch, capsys, argv):
        import uvicorn

        import syncalong.server as server
        import syncalong.transcribe as tr
        from syncalong import cli

        class FakeTranscriber:
            def __init__(self, model_name, *, device=None):
                pass

        monkeypatch.setattr(tr, "Transcriber", FakeTranscriber)
        monkeypatch.setattr(server, "create_app", lambda *a, **k: object())
        monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
        cli.serve_main(argv)
        return capsys.readouterr().err

    def test_warns_when_reachable_from_the_network_without_a_token(
        self, monkeypatch, capsys
    ):
        err = self._serve(monkeypatch, capsys, ["--host", "0.0.0.0", "--port", "9000"])
        assert "WARNING: no token set" in err
        assert "0.0.0.0:9000" in err
        assert "--token" in err and "SYNCALONG_TOKEN" in err

    def test_no_warning_with_a_token(self, monkeypatch, capsys):
        err = self._serve(monkeypatch, capsys, ["--host", "0.0.0.0", "--token", "sek"])
        assert "WARNING" not in err
        assert "Auth: bearer token required" in err
        assert "sek" not in err  # the secret itself is never printed

    def test_token_from_the_environment_counts(self, monkeypatch, capsys):
        monkeypatch.setenv("SYNCALONG_TOKEN", "envsek")
        err = self._serve(monkeypatch, capsys, ["--host", "0.0.0.0"])
        assert "WARNING" not in err
        assert "Auth: bearer token required" in err

    @pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "127.0.1.1"])
    def test_no_warning_on_loopback(self, monkeypatch, capsys, host):
        err = self._serve(monkeypatch, capsys, ["--host", host])
        assert "WARNING" not in err


class TestDefaultModel:
    def test_every_default_is_medium(self):
        import inspect

        import syncalong.transcribe as tr
        from syncalong import cli, server

        assert tr.DEFAULT_MODEL == "medium"
        for func in (
            tr.Transcriber.__init__,
            tr.transcribe_audio,
            align,
            server.create_app,
        ):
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

    def test_remote_mode_note_only_for_a_non_default_model(
        self, tmp_path, monkeypatch, capsys
    ):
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


# ---------------------------------------------------------------------------
# LRC formatting
# ---------------------------------------------------------------------------


class TestLRCFormatter:
    def test_seconds_to_lrc(self):
        assert _seconds_to_lrc(0.0) == "[00:00.00]"
        assert _seconds_to_lrc(73.456) == "[01:13.46]"
        assert _seconds_to_lrc(600.0) == "[10:00.00]"

    def test_seconds_to_lrc_rounding_carries_into_minutes(self):
        # 59.999s must round up to a whole minute, never "[00:60.00]"
        assert _seconds_to_lrc(59.999) == "[01:00.00]"
        assert _seconds_to_lrc(119.996) == "[02:00.00]"

    def test_format_lrc(self):
        line1 = LyricLine(index=0, raw="Hello world", words=["hello", "world"])
        line2 = LyricLine(index=1, raw="Goodbye moon", words=["goodbye", "moon"])
        timed: list[tuple[LyricLine, float | None]] = [(line1, 1.0), (line2, 4.5)]
        lrc = format_lrc(timed)
        assert "[00:01.00] Hello world" in lrc
        assert "[00:04.50] Goodbye moon" in lrc

    def test_none_timestamp(self):
        line = LyricLine(index=0, raw="Mystery line", words=["mystery", "line"])
        lrc = format_lrc([(line, None)])
        assert "Mystery line" in lrc
        assert "[" not in lrc.split("Mystery")[0]  # No tag


# ---------------------------------------------------------------------------
# High-level pipeline facade
# ---------------------------------------------------------------------------


class TestAlignFacade:
    def _fake_transcriber(self):
        result = {
            "segments": [
                {
                    "words": [
                        {"word": " hello", "start": 1.0, "end": 1.5},
                        {"word": " world", "start": 2.0, "end": 2.5},
                        {"word": " goodbye", "start": 4.0, "end": 4.5},
                        {"word": " moon", "start": 5.0, "end": 5.5},
                    ]
                }
            ]
        }
        return Transcriber(model=_FakeModel(result))

    def test_returns_result_with_counts_and_lrc(self):
        res = align(
            "hello world\ngoodbye moon\n",
            "song.mp3",
            transcriber=self._fake_transcriber(),
        )
        assert isinstance(res, AlignmentResult)
        assert (res.matched, res.total) == (2, 2)
        assert [ts for _, ts in res.timed_lines] == [1.0, 4.0]
        assert "[00:01.00] hello world" in res.lrc

    def test_accepts_str_path_and_lines(self, tmp_path):
        p = tmp_path / "lyr.txt"
        p.write_text("hello world\ngoodbye moon\n", encoding="utf-8")
        lines = parse_lyrics_text("hello world\ngoodbye moon\n")
        results = [
            align(
                "hello world\ngoodbye moon\n",
                "s.mp3",
                transcriber=self._fake_transcriber(),
            ),
            align(p, "s.mp3", transcriber=self._fake_transcriber()),
            align(lines, "s.mp3", transcriber=self._fake_transcriber()),
        ]
        for r in results:
            assert [ts for _, ts in r.timed_lines] == [1.0, 4.0]

    def test_align_to_lrc_equals_align_lrc(self):
        lyrics = "hello world\ngoodbye moon\n"
        a = align_to_lrc(lyrics, "s.mp3", transcriber=self._fake_transcriber())
        b = align(lyrics, "s.mp3", transcriber=self._fake_transcriber()).lrc
        assert a == b

    def test_use_lyrics_prompt_toggles_prompt(self):
        fake_on = _FakeModel({"segments": []})
        align(
            "hello world\n",
            "s.mp3",
            transcriber=Transcriber(model=fake_on),
            use_lyrics_prompt=True,
        )
        assert fake_on.calls[0][1].get("initial_prompt") == "hello world"

        fake_off = _FakeModel({"segments": []})
        align(
            "hello world\n",
            "s.mp3",
            transcriber=Transcriber(model=fake_off),
            use_lyrics_prompt=False,
        )
        assert "initial_prompt" not in fake_off.calls[0][1]

    def test_rejects_bad_lyrics_type(self):
        with pytest.raises(TypeError):
            # 123 is deliberately the wrong type — verify the runtime guard.
            align(123, "s.mp3", transcriber=self._fake_transcriber())  # type: ignore[arg-type]

    def test_separate_vocals_without_demucs_raises(self, monkeypatch):
        import importlib.util

        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
        with pytest.raises(ModuleNotFoundError):
            align(
                "hello world\n",
                "s.mp3",
                transcriber=self._fake_transcriber(),
                separate_vocals=True,
            )

    def _six_line_result(self, **kwargs):
        words = [
            {"word": w, "start": s, "end": e} for w, s, e in TestAlignLines.TRANSCRIPT
        ]
        model = _FakeModel({"segments": [{"words": words}], "language": "fr"})
        return align(
            TestAlignLines.LYRICS,
            "s.mp3",
            transcriber=Transcriber(model=model),
            **kwargs,
        )

    def test_result_separates_measured_from_estimated(self):
        res = self._six_line_result()
        assert (res.sung, res.measured, res.estimated) == (5, 2, 3)
        assert res.word_coverage == pytest.approx(0.4)
        assert (res.matched, res.total) == (5, 6)  # unchanged meaning
        assert [t.source for t in res.lines] == [
            "extrapolated",
            "matched",
            None,
            "interpolated",
            "matched",
            "extrapolated",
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

    def test_forwards_separate_vocals_to_transcriber(self):
        captured = {}

        class RecordingTranscriber:
            def transcribe(
                self,
                audio_path,
                *,
                language=None,
                initial_prompt=None,
                separate_vocals=False,
            ):
                captured["separate_vocals"] = separate_vocals
                return [WordTimestamp("hello", "hello", 1.0, 1.5)]

        align(
            "hello\n", "s.mp3", transcriber=RecordingTranscriber(), separate_vocals=True
        )
        assert captured["separate_vocals"] is True


class TestPublicAPI:
    def test_top_level_exports_present(self):
        import syncalong

        for name in [
            "align",
            "align_to_lrc",
            "AlignmentResult",
            "Transcriber",
            "RemoteTranscriber",
            "transcribe_audio",
            "WordTimestamp",
            "parse_lyrics",
            "parse_lyrics_text",
            "lyrics_prompt",
            "LyricLine",
            "align_lyrics_to_transcript",
            "format_lrc",
            "separate",
            "__version__",
            "TimedLine",
            "align_lines",
            "Transcription",
        ]:
            assert name in syncalong.__all__, f"{name} missing from __all__"
            assert hasattr(syncalong, name), f"{name} not importable"

    def test_all_has_eighteen_names(self):
        import syncalong

        assert len(syncalong.__all__) == 18

    def test_importing_syncalong_does_not_load_whisper(self):
        import subprocess
        import sys

        subprocess.run(
            [
                sys.executable,
                "-c",
                "import syncalong, sys; "
                "assert 'whisper' not in sys.modules; "
                "assert 'fastapi' not in sys.modules",
            ],
            check=True,
        )


class TestPackaging:
    def test_py_typed_marker_present(self):
        import pathlib

        import syncalong

        marker = pathlib.Path(syncalong.__file__).parent / "py.typed"
        assert marker.is_file()
