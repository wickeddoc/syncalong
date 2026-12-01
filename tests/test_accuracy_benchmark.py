"""Tests for the JamendoLyrics accuracy benchmark (no audio, no Whisper).

The benchmark lives in ``benchmarks/accuracy.py``, which is a script rather
than a package module, so it is loaded by path.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from syncalong.align import TimedLine
from syncalong.lyrics import parse_lyrics_text

_SCRIPT = Path(__file__).parent.parent / "benchmarks" / "accuracy.py"
_SPEC = importlib.util.spec_from_file_location("accuracy_benchmark", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
accuracy = importlib.util.module_from_spec(_SPEC)
sys.modules["accuracy_benchmark"] = accuracy
_SPEC.loader.exec_module(accuracy)


def _timed(text, timestamp, source="matched", matched_words=None):
    """Build a TimedLine for one lyric line."""
    line = parse_lyrics_text(text)[0]
    if timestamp is None:
        source = None
    if matched_words is None:
        matched_words = len(line.words) if source == "matched" else 0
    return TimedLine(line, timestamp, source, matched_words)


# ---------------------------------------------------------------------------
# Dataset index and reference annotations
# ---------------------------------------------------------------------------


class TestIndexAndPaths:
    def test_read_index_and_remote_paths(self, tmp_path):
        index = tmp_path / "JamendoLyrics.csv"
        index.write_text(
            "Filepath,Artist,Language,LicenseType\n"
            "A_-_One.mp3,A,English,by\n"
            "B_-_Zwei.mp3,B,German,by-nc\n",
            encoding="utf-8",
        )
        songs = accuracy.read_index(index)
        assert songs == [
            accuracy.Song("A_-_One", "en"),
            accuracy.Song("B_-_Zwei", "de"),
        ]
        assert accuracy.remote_paths(songs[1]) == {
            "audio": "subsets/de/mp3/B_-_Zwei.mp3",
            "lyrics": "lyrics/B_-_Zwei.txt",
            "lines": "annotations/lines/B_-_Zwei.csv",
        }

    def test_read_reference(self, tmp_path):
        ref = tmp_path / "x.csv"
        ref.write_text(
            'start_time,end_time,lyrics_line\n1.5,2.5,hello\n10.25,12.0,"a, b"\n',
            encoding="utf-8",
        )
        assert accuracy.read_reference(ref) == [1.5, 10.25]


class TestPairLines:
    def test_pairs_sung_lines_in_order_skipping_blanks(self):
        lines = [_timed("one", 1.0), _timed("[Chorus]", None), _timed("two", 5.0)]
        pairs = accuracy.pair_lines(lines, [1.2, 5.5])
        assert [(t.line.raw, ref) for t, ref in pairs] == [("one", 1.2), ("two", 5.5)]

    def test_count_mismatch_returns_none(self):
        assert accuracy.pair_lines([_timed("one", 1.0)], [1.0, 2.0]) is None


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


class TestScoreSong:
    SONG = accuracy.Song("s", "en")

    def test_metrics(self):
        pairs = [
            (_timed("a b", 1.1), 1.0),  # error 0.1
            (_timed("c d", 5.5, "interpolated"), 5.0),  # error 0.5
            (_timed("e f", 13.0), 10.0),  # error 3.0
            (_timed("g h", None), 15.0),  # untimed
        ]
        s = accuracy.score_song(self.SONG, pairs, detected="en")
        assert (s.stem, s.language, s.detected) == ("s", "en", "en")
        assert (s.sung, s.timed) == (4, 3)
        assert s.mean_ae == pytest.approx(1.2)
        assert s.median_ae == pytest.approx(0.5)
        assert s.pco == pytest.approx(0.25)
        assert s.gross == pytest.approx(0.5)
        assert s.measured == pytest.approx(0.5)
        assert s.word_coverage == pytest.approx(0.5)

    def test_thresholds(self):
        pairs = [(_timed("a", 1.25), 1.0), (_timed("b", 4.0), 2.0)]
        s = accuracy.score_song(self.SONG, pairs, detected=None)
        # 0.25 s is within 0.3 s; exactly 2.0 s off is not a gross error (> 2.0 only)
        assert (s.pco, s.gross) == (pytest.approx(0.5), pytest.approx(0.0))

    def test_song_without_output_is_a_failure_not_a_crash(self):
        pairs = [(_timed("a", None), 1.0), (_timed("b", None), 2.0)]
        s = accuracy.score_song(self.SONG, pairs, detected="en")
        assert (s.timed, s.mean_ae, s.median_ae) == (0, None, None)
        assert (s.pco, s.gross, s.measured, s.word_coverage) == (0.0, 1.0, 0.0, 0.0)


class TestSummarize:
    def _score(self, **overrides):
        values = {
            "stem": "s",
            "language": "en",
            "detected": "en",
            "sung": 10,
            "timed": 10,
            "mean_ae": 1.0,
            "median_ae": 0.5,
            "pco": 0.5,
            "gross": 0.1,
            "measured": 0.9,
            "word_coverage": 0.8,
        }
        values.update(overrides)
        return accuracy.SongScore(**values)

    def test_means_over_songs(self):
        scores = [
            self._score(),
            self._score(
                language="de",
                detected="en",
                mean_ae=3.0,
                median_ae=1.5,
                pco=0.25,
                gross=0.5,
                measured=0.7,
                word_coverage=0.6,
            ),
            self._score(
                language="de",
                detected="de",
                timed=0,
                mean_ae=None,
                median_ae=None,
                pco=0.0,
                gross=1.0,
                measured=0.0,
                word_coverage=0.0,
            ),
        ]
        s = accuracy.summarize("medium", "auto", scores)
        assert (s.songs, s.failed, s.bad_songs, s.wrong_language) == (3, 1, 2, 1)
        assert s.mean_ae == pytest.approx(2.0)
        assert s.median_ae == pytest.approx(1.0)
        assert s.pco == pytest.approx(0.25)
        assert s.gross == pytest.approx(1.6 / 3)
        assert s.measured == pytest.approx(1.6 / 3)
        assert s.word_coverage == pytest.approx(1.4 / 3)
        assert accuracy.summarize("medium", "true", scores).wrong_language is None

    def test_markdown_has_one_row_per_summary(self):
        summary = accuracy.summarize("medium", "auto", [self._score()])
        rows = accuracy.render_markdown([summary]).strip().splitlines()
        assert rows[0].startswith(
            "| Model | Language | Songs | Failed | Mean AE | Median AE |"
        )
        assert rows[2].startswith(
            "| `medium` | auto | 1 | 0 | 1.00 s | 0.50 s | 50% | 10% |"
        )
        assert len(rows) == 3
