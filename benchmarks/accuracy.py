r"""Measure syncalong's timing accuracy against human-annotated lyrics.

Runs the real syncalong pipeline over the JamendoLyrics MultiLang dataset
(79 songs in English, German, Spanish and French, each with hand-annotated
line start times) and reports how far the predicted line timestamps are from
the truth.

The dataset is downloaded on first use into a cache **outside the
repository** (``~/.cache/syncalong/jamendolyrics/<revision>/`` by default).
Its code and annotations are MIT-licensed, but the audio and lyrics are
per-song Creative Commons — most of them NonCommercial, many NoDerivatives —
so neither they nor anything derived from them may be committed. Only numeric
results are published.

Example:
    python benchmarks/accuracy.py --models small medium --device cuda \\
        --markdown results.md --json results.json
"""

from __future__ import annotations

import csv
import statistics
from dataclasses import dataclass
from pathlib import Path

from syncalong.align import TimedLine

REVISION = "de188c963fd4539bc769b3feb83582e5a9595e36"
BASE_URL = "https://huggingface.co/datasets/jamendolyrics/jamendolyrics/resolve"
LANGUAGE_CODES = {"English": "en", "German": "de", "Spanish": "es", "French": "fr"}

PCO_TOLERANCE_S = 0.3
"""A line counts as correct when its start is within this many seconds."""

GROSS_ERROR_S = 2.0
"""A line counts as a gross error when it is off by more than this."""

BAD_SONG_SHARE = 0.25
"""A song counts as bad when more than this share of its lines are gross errors."""


# ---------------------------------------------------------------------------
# Dataset index and reference annotations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Song:
    """One song of the dataset.

    Attributes:
        stem: File name without the ``.mp3`` extension.
        language: Language code of the song (``en``, ``de``, ``es`` or ``fr``).
    """

    stem: str
    language: str


def read_index(csv_path: Path) -> list[Song]:
    """Read the dataset's song index.

    Args:
        csv_path: Path to ``JamendoLyrics.csv``.

    Returns:
        The songs, in file order.
    """
    with open(csv_path, newline="", encoding="utf-8") as handle:
        return [
            Song(
                stem=row["Filepath"][: -len(".mp3")],
                language=LANGUAGE_CODES[row["Language"]],
            )
            for row in csv.DictReader(handle)
        ]


def remote_paths(song: Song) -> dict[str, str]:
    """Return a song's file paths inside the dataset repository.

    Args:
        song: The song.

    Returns:
        Repository-relative paths under the keys ``audio``, ``lyrics`` and
        ``lines`` (the line-level annotation).
    """
    return {
        "audio": f"subsets/{song.language}/mp3/{song.stem}.mp3",
        "lyrics": f"lyrics/{song.stem}.txt",
        "lines": f"annotations/lines/{song.stem}.csv",
    }


def read_reference(lines_csv: Path) -> list[float]:
    """Read the annotated line start times of one song.

    Args:
        lines_csv: Path to the song's ``annotations/lines`` CSV.

    Returns:
        The ``start_time`` of every annotated line, in seconds.
    """
    with open(lines_csv, newline="", encoding="utf-8") as handle:
        return [float(row["start_time"]) for row in csv.DictReader(handle)]


def pair_lines(
    lines: list[TimedLine], reference: list[float]
) -> list[tuple[TimedLine, float]] | None:
    """Pair each sung lyric line with its annotated start time.

    The i-th non-blank lyric line corresponds to the i-th annotation row.

    Args:
        lines: Alignment output for the song's lyrics.
        reference: Annotated line start times.

    Returns:
        ``(line, reference_start)`` pairs, or ``None`` when the number of
        sung lines differs from the number of annotation rows.
    """
    sung = [line for line in lines if not line.line.is_blank]
    if len(sung) != len(reference):
        return None
    return list(zip(sung, reference))


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


@dataclass
class SongScore:
    """Accuracy of one song under one model.

    Attributes:
        stem: The song's file stem.
        language: The song's true language.
        detected: Language the transcription was decoded with, if reported.
        sung: Number of sung lines.
        timed: Sung lines that received a timestamp.
        mean_ae: Mean absolute error of the timed lines in seconds; ``None``
            when no line was timed.
        median_ae: Median absolute error of the timed lines; ``None`` when no
            line was timed.
        pco: Share of sung lines within :data:`PCO_TOLERANCE_S` (an untimed
            line is a miss).
        gross: Share of sung lines off by more than :data:`GROSS_ERROR_S`
            (an untimed line counts).
        measured: Share of sung lines timed from their own matched words.
        word_coverage: Share of lyric words found in the transcript.
    """

    stem: str
    language: str
    detected: str | None
    sung: int
    timed: int
    mean_ae: float | None
    median_ae: float | None
    pco: float
    gross: float
    measured: float
    word_coverage: float


def score_song(
    song: Song, pairs: list[tuple[TimedLine, float]], *, detected: str | None
) -> SongScore:
    """Score one song's predicted line starts against the annotation.

    Args:
        song: The song.
        pairs: Output of :func:`pair_lines`.
        detected: Language the transcription was decoded with, if reported.

    Returns:
        The song's score.
    """
    sung = len(pairs)
    errors = [
        abs(line.timestamp - reference)
        for line, reference in pairs
        if line.timestamp is not None
    ]
    untimed = sung - len(errors)
    lyric_words = sum(len(line.line.words) for line, _ in pairs)
    matched_words = sum(line.matched_words for line, _ in pairs)

    def share(count: int) -> float:
        return count / sung if sung else 0.0

    return SongScore(
        stem=song.stem,
        language=song.language,
        detected=detected,
        sung=sung,
        timed=len(errors),
        mean_ae=statistics.fmean(errors) if errors else None,
        median_ae=statistics.median(errors) if errors else None,
        pco=share(sum(1 for error in errors if error <= PCO_TOLERANCE_S)),
        gross=share(sum(1 for error in errors if error > GROSS_ERROR_S) + untimed),
        measured=share(sum(1 for line, _ in pairs if line.source == "matched")),
        word_coverage=matched_words / lyric_words if lyric_words else 0.0,
    )


@dataclass
class Summary:
    """Accuracy of one model over all scored songs (means over songs).

    Attributes:
        model: Whisper model name.
        mode: ``"auto"`` (language detected) or ``"true"`` (language pinned
            to the dataset's).
        songs: Number of songs scored.
        failed: Songs in which no line received a timestamp.
        mean_ae: Mean over songs of the per-song mean absolute error
            (songs with no timed line are left out); ``None`` if there are
            none.
        median_ae: Mean over songs of the per-song median absolute error.
        pco: Mean over songs of the share of lines within
            :data:`PCO_TOLERANCE_S`.
        gross: Mean over songs of the share of gross errors.
        bad_songs: Songs with more than :data:`BAD_SONG_SHARE` gross errors.
        measured: Mean over songs of the share of measured lines.
        word_coverage: Mean over songs of the word coverage.
        wrong_language: Songs decoded in a language other than their own;
            ``None`` in ``"true"`` mode.
    """

    model: str
    mode: str
    songs: int
    failed: int
    mean_ae: float | None
    median_ae: float | None
    pco: float
    gross: float
    bad_songs: int
    measured: float
    word_coverage: float
    wrong_language: int | None


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def summarize(model: str, mode: str, scores: list[SongScore]) -> Summary:
    """Average per-song scores into one row.

    Args:
        model: Whisper model name.
        mode: ``"auto"`` or ``"true"``.
        scores: The per-song scores.

    Returns:
        The summary row.
    """
    mean_aes = [s.mean_ae for s in scores if s.mean_ae is not None]
    median_aes = [s.median_ae for s in scores if s.median_ae is not None]
    wrong_language = None
    if mode == "auto":
        wrong_language = sum(
            1 for s in scores if s.detected is not None and s.detected != s.language
        )
    return Summary(
        model=model,
        mode=mode,
        songs=len(scores),
        failed=sum(1 for s in scores if s.timed == 0),
        mean_ae=statistics.fmean(mean_aes) if mean_aes else None,
        median_ae=statistics.fmean(median_aes) if median_aes else None,
        pco=_mean([s.pco for s in scores]),
        gross=_mean([s.gross for s in scores]),
        bad_songs=sum(1 for s in scores if s.gross > BAD_SONG_SHARE),
        measured=_mean([s.measured for s in scores]),
        word_coverage=_mean([s.word_coverage for s in scores]),
        wrong_language=wrong_language,
    )


def render_markdown(summaries: list[Summary]) -> str:
    """Render summary rows as a Markdown table.

    Args:
        summaries: One row per model and mode.

    Returns:
        The table, newline-terminated.
    """

    def seconds(value: float | None) -> str:
        return "–" if value is None else f"{value:.2f} s"

    rows = [
        "| Model | Language | Songs | Failed | Mean AE | Median AE | ≤ 0.3 s | > 2 s "
        "| Songs > 25% bad | Measured | Word coverage | Wrong language |",
        "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for s in summaries:
        wrong = "–" if s.wrong_language is None else str(s.wrong_language)
        rows.append(
            f"| `{s.model}` | {s.mode} | {s.songs} | {s.failed} "
            f"| {seconds(s.mean_ae)} | {seconds(s.median_ae)} "
            f"| {s.pco:.0%} | {s.gross:.0%} | {s.bad_songs} "
            f"| {s.measured:.0%} | {s.word_coverage:.0%} | {wrong} |"
        )
    return "\n".join(rows) + "\n"
