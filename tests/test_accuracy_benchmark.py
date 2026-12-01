"""Tests for the JamendoLyrics accuracy benchmark (no audio, no Whisper).

The benchmark lives in ``benchmarks/accuracy.py``, which is a script rather
than a package module, so it is loaded by path.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

from syncalong.align import TimedLine
from syncalong.lyrics import parse_lyrics_text
from syncalong.transcribe import Transcription, WordTimestamp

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
        assert s.typical_ae == pytest.approx(1.0)
        assert s.pco == pytest.approx(0.25)
        assert s.gross == pytest.approx(1.6 / 3)
        assert s.measured == pytest.approx(1.6 / 3)
        assert s.word_coverage == pytest.approx(1.4 / 3)
        assert accuracy.summarize("medium", "true", scores).wrong_language is None

    def test_typical_song_ignores_a_few_disastrous_songs(self):
        # Per-song medians 0.2, 0.3, 0.4 and one failed song at 40 s: the mean
        # is dragged to 10 s, the typical (median) song stays at 0.35 s.
        scores = [self._score(median_ae=m) for m in (0.2, 0.3, 0.4, 40.0)]
        s = accuracy.summarize("medium", "auto", scores)
        assert s.median_ae == pytest.approx(10.225)
        assert s.typical_ae == pytest.approx(0.35)

    def test_markdown_has_one_row_per_summary(self):
        summary = accuracy.summarize("medium", "auto", [self._score()])
        rows = accuracy.render_markdown([summary]).strip().splitlines()
        assert rows[0].startswith(
            "| Model | Language | Songs | Failed | Mean AE | Median AE | Typical song |"
        )
        assert rows[2].startswith(
            "| `medium` | auto | 1 | 0 | 1.00 s | 0.50 s | 0.50 s | 50% | 10% |"
        )
        assert len(rows) == 3


# ---------------------------------------------------------------------------
# Download, transcript cache and command line
# ---------------------------------------------------------------------------


def _no_network(*args, **kwargs):
    pytest.fail("unexpected network access")


class TestFetch:
    def test_existing_file_is_not_downloaded(self, tmp_path, monkeypatch):
        (tmp_path / "lyrics").mkdir()
        (tmp_path / "lyrics" / "x.txt").write_text("hi", encoding="utf-8")
        monkeypatch.setattr(accuracy.urllib.request, "urlopen", _no_network)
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
        attempts = []

        def boom(url, timeout=None):
            attempts.append(url)
            raise urllib.error.URLError("down")

        monkeypatch.setattr(accuracy.urllib.request, "urlopen", boom)
        monkeypatch.setattr(accuracy.time, "sleep", lambda seconds: None)
        with pytest.raises(urllib.error.URLError):
            accuracy.fetch(tmp_path, "lyrics/x.txt")
        assert len(attempts) == 3
        assert [p for p in tmp_path.rglob("*") if p.is_file()] == []

    def test_interrupted_download_leaves_no_complete_looking_file(
        self, tmp_path, monkeypatch
    ):
        class Truncated(io.BytesIO):
            def read(self, *args):
                raise ConnectionResetError("dropped mid-transfer")

        monkeypatch.setattr(
            accuracy.urllib.request, "urlopen", lambda url, timeout=None: Truncated()
        )
        monkeypatch.setattr(accuracy.time, "sleep", lambda seconds: None)
        with pytest.raises(ConnectionResetError):
            accuracy.fetch(tmp_path, "subsets/en/mp3/x.mp3")
        assert not (tmp_path / "subsets" / "en" / "mp3" / "x.mp3").exists()


class _Response(io.BytesIO):
    """A urlopen() result that announces a Content-Length."""

    def __init__(self, body, announced):
        super().__init__(body)
        self.headers = {"Content-Length": str(announced)}


class TestFetchLength:
    def test_short_download_is_not_accepted(self, tmp_path, monkeypatch):
        # The server announces 1000 bytes and closes after 10: a short read is
        # silent, so only the length check can catch it.
        attempts = []

        def truncated(url, timeout=None):
            attempts.append(url)
            return _Response(b"only ten b", announced=1000)

        monkeypatch.setattr(accuracy.urllib.request, "urlopen", truncated)
        monkeypatch.setattr(accuracy.time, "sleep", lambda seconds: None)
        with pytest.raises(OSError, match="incomplete"):
            accuracy.fetch(tmp_path, "subsets/en/mp3/x.mp3")
        assert len(attempts) == 3
        assert [p for p in tmp_path.rglob("*") if p.is_file()] == []

    def test_download_of_the_announced_size_is_accepted(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            accuracy.urllib.request,
            "urlopen",
            lambda url, timeout=None: _Response(b"data", announced=4),
        )
        assert accuracy.fetch(tmp_path, "lyrics/x.txt").read_bytes() == b"data"

    def test_protocol_errors_are_retried(self, tmp_path, monkeypatch):
        import http.client

        calls = []

        def flaky(url, timeout=None):
            calls.append(url)
            if len(calls) == 1:
                raise http.client.IncompleteRead(b"par")
            return _Response(b"data", announced=4)

        monkeypatch.setattr(accuracy.urllib.request, "urlopen", flaky)
        monkeypatch.setattr(accuracy.time, "sleep", lambda seconds: None)
        assert accuracy.fetch(tmp_path, "lyrics/x.txt").read_bytes() == b"data"
        assert len(calls) == 2


class TestCacheKey:
    def test_key_depends_on_options(self):
        base = accuracy.cache_key(model="base", language=None, separate_vocals=False)
        again = accuracy.cache_key(model="base", language=None, separate_vocals=False)
        assert base == again
        assert len(base) == 16
        others = {
            accuracy.cache_key(model="small", language=None, separate_vocals=False),
            accuracy.cache_key(model="base", language="en", separate_vocals=False),
            accuracy.cache_key(model="base", language=None, separate_vocals=True),
        }
        assert len(others | {base}) == 4

    def test_key_is_fixed_to_the_code_loaded_at_import(self, monkeypatch):
        # Editing syncalong while a long run is in flight must not make the
        # still-running old code store transcripts under the new code's key.
        before = accuracy.cache_key(model="base", language=None, separate_vocals=False)
        monkeypatch.setattr(accuracy.Path, "read_bytes", lambda self: b"edited")
        after = accuracy.cache_key(model="base", language=None, separate_vocals=False)
        assert after == before


class TestMain:
    LINES_CSV = (
        "start_time,end_time,lyrics_line\n"
        "1.0,2.0,hello world\n"
        "4.2,5.0,goodbye moon\n"
    )

    def _dataset(self, root, lines_csv=LINES_CSV):
        (root / "JamendoLyrics.csv").write_text(
            "Filepath,Language\nSong.mp3,English\n", encoding="utf-8"
        )
        files = {
            "lyrics/Song.txt": "hello world\n\ngoodbye moon\n",
            "annotations/lines/Song.csv": lines_csv,
        }
        for rel, text in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8")
        audio = root / "subsets" / "en" / "mp3" / "Song.mp3"
        audio.parent.mkdir(parents=True)
        audio.write_bytes(b"\x00")

    def _fake_transcriber(self, monkeypatch, calls, words=None):
        if words is None:
            words = [("hello", 1.0), ("world", 1.5), ("goodbye", 4.0), ("moon", 4.5)]

        class Fake:
            def __init__(self, model_name, *, device=None):
                pass

            def transcribe_detailed(
                self,
                audio_path,
                *,
                language=None,
                initial_prompt=None,
                separate_vocals=False,
            ):
                calls.append((language, initial_prompt))
                stamped = [WordTimestamp(w, w, s, s + 0.4) for w, s in words]
                return Transcription(stamped, "en", 0.9)

        monkeypatch.setattr(accuracy, "Transcriber", Fake)
        monkeypatch.setattr(accuracy.urllib.request, "urlopen", _no_network)

    def test_end_to_end_with_cache(self, tmp_path, monkeypatch, capsys):
        self._dataset(tmp_path)
        calls = []
        self._fake_transcriber(monkeypatch, calls)
        out_json = tmp_path / "out.json"
        out_md = tmp_path / "out.md"
        argv = ["--data-dir", str(tmp_path), "--models", "fake"]
        argv += ["--json", str(out_json), "--markdown", str(out_md)]
        accuracy.main(argv)
        accuracy.main(argv)  # second run is served from the transcript cache
        assert calls == [(None, "hello world goodbye moon")]
        report = json.loads(out_json.read_text(encoding="utf-8"))
        assert report["revision"] == accuracy.REVISION
        run = report["runs"][0]
        assert (run["model"], run["mode"]) == ("fake", "auto")
        assert run["summary"]["songs"] == 1
        assert run["summary"]["wrong_language"] == 0
        assert run["songs"][0]["mean_ae"] == pytest.approx(0.1)
        stdout = capsys.readouterr().out
        assert "| `fake` | auto | 1 | 0 |" in stdout
        assert "| `fake` | auto | 1 | 0 |" in out_md.read_text(encoding="utf-8")

    def test_true_language_mode_pins_the_dataset_language(self, tmp_path, monkeypatch):
        self._dataset(tmp_path)
        calls = []
        self._fake_transcriber(monkeypatch, calls)
        argv = ["--data-dir", str(tmp_path), "--models", "fake", "--no-cache"]
        accuracy.main([*argv, "--language", "true"])
        assert calls[0][0] == "en"

    def test_no_cache_transcribes_again(self, tmp_path, monkeypatch):
        self._dataset(tmp_path)
        calls = []
        self._fake_transcriber(monkeypatch, calls)
        argv = ["--data-dir", str(tmp_path), "--models", "fake"]
        accuracy.main(argv)
        accuracy.main([*argv, "--no-cache"])
        assert len(calls) == 2

    def test_line_count_mismatch_skips_the_song(self, tmp_path, monkeypatch, capsys):
        one_row = "start_time,end_time,lyrics_line\n1.0,2.0,hello world\n"
        self._dataset(tmp_path, lines_csv=one_row)
        self._fake_transcriber(monkeypatch, [])
        accuracy.main(["--data-dir", str(tmp_path), "--models", "fake"])
        captured = capsys.readouterr()
        assert "Song: lyric and annotation line counts differ; skipped" in captured.err
        assert "| `fake` | auto | 0 |" in captured.out

    def test_song_without_output_counts_as_failed(self, tmp_path, monkeypatch, capsys):
        self._dataset(tmp_path)
        self._fake_transcriber(monkeypatch, [], words=[])
        accuracy.main(["--data-dir", str(tmp_path), "--models", "fake"])
        assert "| `fake` | auto | 1 | 1 | – | – | – | 0% | 100% | 1 |" in (
            capsys.readouterr().out
        )

    def test_language_filter_and_limit(self, tmp_path, monkeypatch, capsys):
        self._dataset(tmp_path)
        self._fake_transcriber(monkeypatch, [])
        base = ["--data-dir", str(tmp_path), "--models", "fake"]
        accuracy.main([*base, "--languages", "de"])
        assert "| `fake` | auto | 0 |" in capsys.readouterr().out
        accuracy.main([*base, "--limit", "0"])
        assert "| `fake` | auto | 0 |" in capsys.readouterr().out
