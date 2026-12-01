"""Tests for whole-song language detection (no Whisper, no torch)."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

import syncalong.transcribe as tr


class _Model:
    """Stand-in for a multilingual Whisper model that can detect languages."""

    is_multilingual = True

    def __init__(self):
        self.calls = []

    def transcribe(self, audio, **opts):
        self.calls.append((audio, opts))
        return {"segments": [], "language": opts.get("language", "xx")}

    def detect_language(self, mel):  # presence enables the vote; never called here
        raise AssertionError("tests replace _language_window_probs")


def _vote_must_not_run(*args):
    pytest.fail("the language vote ran")


class TestWindowing:
    def test_window_starts(self):
        assert tr._window_starts(7000, 3000) == [0, 3000, 6000]  # a 10 s tail is kept
        assert tr._window_starts(6900, 3000) == [0, 3000]  # a shorter tail is dropped
        assert tr._window_starts(500, 3000) == [0]  # the only window is kept
        assert tr._window_starts(0, 3000) == [0]

    def test_spaced_indices(self):
        assert tr._spaced_indices(1, 8) == [0]
        assert tr._spaced_indices(5, 8) == [0, 1, 2, 3, 4]
        assert tr._spaced_indices(8, 8) == list(range(8))
        assert tr._spaced_indices(9, 8) == [0, 1, 2, 3, 5, 6, 7, 8]
        assert tr._spaced_indices(20, 8) == [0, 3, 5, 8, 11, 14, 16, 19]


class TestVote:
    def test_averages_probabilities(self):
        windows = [
            {"en": 0.4, "es": 0.6},
            {"en": 0.9, "es": 0.1},
            {"en": 0.7, "es": 0.3},
        ]
        lang, p = tr._vote(windows)
        assert lang == "en" and p == pytest.approx(2.0 / 3)

    def test_average_beats_majority(self):
        windows = [
            {"en": 0.45, "de": 0.55},
            {"en": 0.45, "de": 0.55},
            {"en": 0.99, "de": 0.01},
        ]
        lang, p = tr._vote(windows)
        assert lang == "en" and p == pytest.approx(0.63)

    def test_language_missing_from_a_window_counts_as_zero(self):
        lang, p = tr._vote([{"en": 0.6}, {"es": 0.9}, {"en": 0.6}])
        assert lang == "en" and p == pytest.approx(0.4)


class TestTranscriberVote:
    def test_vote_winner_is_passed_to_whisper(self, monkeypatch):
        seen = []

        def probs(model, path):
            seen.append(path)
            return [{"en": 0.2, "es": 0.8}, {"en": 0.3, "es": 0.7}]

        monkeypatch.setattr(tr, "_language_window_probs", probs)
        model = _Model()
        out = tr.Transcriber(model=model).transcribe_detailed(Path("s.mp3"))
        assert model.calls[0][1]["language"] == "es"
        assert out.language == "es"
        assert out.language_probability == pytest.approx(0.75)
        assert seen == [Path("s.mp3")]

    def test_explicit_language_skips_the_vote(self, monkeypatch):
        monkeypatch.setattr(tr, "_language_window_probs", _vote_must_not_run)
        model = _Model()
        out = tr.Transcriber(model=model).transcribe_detailed(
            Path("s.mp3"), language="de"
        )
        assert model.calls[0][1]["language"] == "de"
        assert (out.language, out.language_probability) == ("de", None)

    def test_english_only_model_uses_en_without_voting(self, monkeypatch):
        monkeypatch.setattr(tr, "_language_window_probs", _vote_must_not_run)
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
        out = tr.Transcriber(model=model).transcribe_detailed(Path("s.mp3"))
        assert "language" not in model.calls[0]
        assert (out.language, out.language_probability) == (None, None)

    def test_mock_model_does_not_trigger_the_vote(self, monkeypatch):
        # A MagicMock has every attribute, detect_language included; an injected
        # test double must still never reach Whisper.
        from unittest.mock import MagicMock

        monkeypatch.setattr(tr, "_language_window_probs", _vote_must_not_run)
        model = MagicMock()
        model.transcribe.return_value = {
            "segments": [{"words": [{"word": " hi", "start": 0.0, "end": 0.5}]}]
        }
        words = tr.Transcriber(model=model).transcribe(Path("s.mp3"))
        assert [w.word for w in words] == ["hi"]
        assert "language" not in model.transcribe.call_args.kwargs

    def test_vote_runs_on_the_separated_vocals(self, monkeypatch):
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
        fake_vs = types.ModuleType("syncalong.vocal_separator")
        setattr(fake_vs, "separate", lambda p: Path("/tmp/vocals.wav"))  # noqa: B010
        setattr(fake_vs, "cleanup_separation", lambda p: None)  # noqa: B010
        monkeypatch.setitem(sys.modules, "syncalong.vocal_separator", fake_vs)
        seen = []

        def probs(model, path):
            seen.append(path)
            return [{"en": 1.0}]

        monkeypatch.setattr(tr, "_language_window_probs", probs)
        tx = tr.Transcriber(model=_Model())
        tx.transcribe_detailed(Path("s.mp3"), separate_vocals=True)
        assert seen == [Path("/tmp/vocals.wav")]
