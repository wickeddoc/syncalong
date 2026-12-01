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
        --markdown /tmp/accuracy.md --json /tmp/accuracy.json

Write result files outside the repository: the JSON lists every song by name.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
import shutil
import statistics
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import syncalong.lyrics
import syncalong.textnorm
import syncalong.transcribe
import syncalong.vocal_separator
from syncalong.align import TimedLine, align_lines
from syncalong.lyrics import lyrics_prompt, parse_lyrics
from syncalong.transcribe import Transcriber, Transcription, WordTimestamp

DEFAULT_MODELS = ["tiny", "base", "small", "medium", "turbo", "large-v2", "large-v3"]

REVISION = "de188c963fd4539bc769b3feb83582e5a9595e36"
BASE_URL = "https://huggingface.co/datasets/jamendolyrics/jamendolyrics/resolve"
LANGUAGE_CODES = {"English": "en", "German": "de", "Spanish": "es", "French": "fr"}

PCO_TOLERANCE_S = 0.3
"""A line counts as correct when its start is within this many seconds."""

GROSS_ERROR_S = 2.0
"""A line counts as a gross error when it is off by more than this."""

BAD_SONG_SHARE = 0.25
"""A song counts as bad when more than this share of its lines are gross errors."""

DOWNLOAD_ATTEMPTS = 3
DOWNLOAD_WORKERS = 4


def _code_fingerprint() -> str:
    digest = hashlib.sha256()
    for module in (
        syncalong.transcribe,
        syncalong.vocal_separator,
        syncalong.lyrics,
        syncalong.textnorm,
    ):
        digest.update(Path(str(module.__file__)).read_bytes())
    try:
        digest.update(version("openai-whisper").encode("utf-8"))
    except PackageNotFoundError:
        digest.update(b"none")
    return digest.hexdigest()


# Taken once, right after the imports above: it must describe the code this
# process is actually running, even if the files are edited during a long run.
_CODE_FINGERPRINT = _code_fingerprint()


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
    return list(zip(sung, reference, strict=True))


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
        typical_ae: Median over songs of the per-song median absolute error —
            the error on a typical song. Unlike the two means above, it is not
            moved by a handful of songs that fail outright.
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
    typical_ae: float | None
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
        typical_ae=statistics.median(median_aes) if median_aes else None,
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
        "| Model | Language | Songs | Failed | Mean AE | Median AE | Typical song "
        "| ≤ 0.3 s | > 2 s | Songs > 25% bad | Measured | Word coverage "
        "| Wrong language |",
        "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for s in summaries:
        wrong = "–" if s.wrong_language is None else str(s.wrong_language)
        rows.append(
            f"| `{s.model}` | {s.mode} | {s.songs} | {s.failed} "
            f"| {seconds(s.mean_ae)} | {seconds(s.median_ae)} "
            f"| {seconds(s.typical_ae)} "
            f"| {s.pco:.0%} | {s.gross:.0%} | {s.bad_songs} "
            f"| {s.measured:.0%} | {s.word_coverage:.0%} | {wrong} |"
        )
    return "\n".join(rows) + "\n"


# ---------------------------------------------------------------------------
# Dataset download
# ---------------------------------------------------------------------------


def default_data_dir() -> Path:
    """Return the default dataset cache directory.

    Returns:
        ``~/.cache/syncalong/jamendolyrics/<revision>`` — outside any
        repository, because the audio and lyrics must never be committed.
    """
    return Path.home() / ".cache" / "syncalong" / "jamendolyrics" / REVISION


def fetch(data_dir: Path, rel_path: str) -> Path:
    """Return the local copy of one dataset file, downloading it if missing.

    The file is written under a temporary name and renamed only once it is
    complete — and its size matches the ``Content-Length`` the server
    announced — so an interrupted or truncated download never leaves a file
    that looks whole.

    Args:
        data_dir: Dataset cache directory.
        rel_path: Path of the file inside the dataset repository.

    Returns:
        The local path, ``data_dir / rel_path``.

    Raises:
        OSError: If the download still fails, or is still incomplete, after
            :data:`DOWNLOAD_ATTEMPTS` attempts.
        http.client.HTTPException: If the server keeps breaking the HTTP
            exchange.
    """
    target = data_dir / rel_path
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/{REVISION}/{urllib.parse.quote(rel_path)}"
    part = target.with_name(target.name + ".part")
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            response = urllib.request.urlopen(url, timeout=60)
            with response, open(part, "wb") as out:
                shutil.copyfileobj(response, out)
            # A connection that closes early gives a short read, not an
            # error, so check the size against what the server announced.
            headers = getattr(response, "headers", None)
            announced = headers.get("Content-Length") if headers else None
            received = part.stat().st_size
            if announced is not None and received != int(announced):
                raise OSError(
                    f"incomplete download of {rel_path}: "
                    f"{received} of {announced} bytes"
                )
            part.replace(target)
            break
        except (OSError, http.client.HTTPException):
            part.unlink(missing_ok=True)
            if attempt == DOWNLOAD_ATTEMPTS:
                raise
            time.sleep(2 * attempt)
    return target


def _fetch_songs(data_dir: Path, songs: list[Song]) -> None:
    rel_paths = [path for song in songs for path in remote_paths(song).values()]
    missing = [path for path in rel_paths if not (data_dir / path).exists()]
    if not missing:
        return
    print(f"Downloading {len(missing)} dataset files to {data_dir} …", file=sys.stderr)
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        list(pool.map(lambda path: fetch(data_dir, path), missing))


# ---------------------------------------------------------------------------
# Transcript cache
# ---------------------------------------------------------------------------


def cache_key(*, model: str, language: str | None, separate_vocals: bool) -> str:
    """Return the cache key for one transcription configuration.

    The key covers the options and the code that produce a transcript — the
    transcription, vocal-separation, lyrics-prompt and text-normalisation
    modules and the installed Whisper version — so changing any of them
    invalidates cached transcripts, while changes to the aligner do not. The
    code is fingerprinted once, when this script is imported.

    Args:
        model: Whisper model name.
        language: Language passed to the transcriber (``None`` = detect).
        separate_vocals: Whether vocals are isolated first.

    Returns:
        A 16-character hexadecimal key.
    """
    options = json.dumps([model, language, separate_vocals, _CODE_FINGERPRINT])
    return hashlib.sha256(options.encode("utf-8")).hexdigest()[:16]


def _load_transcription(path: Path) -> Transcription | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return Transcription(
        words=[WordTimestamp.from_dict(word) for word in data["words"]],
        language=data.get("language"),
        language_probability=data.get("language_probability"),
    )


def _store_transcription(path: Path, transcription: Transcription) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "words": [word.to_dict() for word in transcription.words],
        "language": transcription.language,
        "language_probability": transcription.language_probability,
    }
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Running the benchmark
# ---------------------------------------------------------------------------


def evaluate(
    model: str,
    songs: list[Song],
    data_dir: Path,
    *,
    mode: str,
    device: str | None = None,
    separate_vocals: bool = False,
    use_cache: bool = True,
) -> list[SongScore]:
    """Score every song with one Whisper model.

    Args:
        model: Whisper model name.
        songs: Songs to score; their files must already be in ``data_dir``.
        data_dir: Dataset cache directory.
        mode: ``"auto"`` to let syncalong detect the language (what users
            get), or ``"true"`` to pin the dataset's language.
        device: Torch device for Whisper, or ``None`` for its default.
        separate_vocals: Isolate vocals with Demucs before transcribing.
        use_cache: Reuse cached transcripts; when ``False`` every song is
            transcribed again (and the cache refreshed).

    Returns:
        One score per song whose lyrics line up with its annotation.
    """
    transcriber = None
    scores: list[SongScore] = []
    for number, song in enumerate(songs, start=1):
        paths = {kind: data_dir / rel for kind, rel in remote_paths(song).items()}
        lyric_lines = parse_lyrics(paths["lyrics"])
        language = song.language if mode == "true" else None
        key = cache_key(model=model, language=language, separate_vocals=separate_vocals)
        cache_file = data_dir / "transcripts" / model / f"{song.stem}.{key}.json"

        transcription = _load_transcription(cache_file) if use_cache else None
        if transcription is None:
            if transcriber is None:
                print(f"Loading Whisper model '{model}' …", file=sys.stderr)
                transcriber = Transcriber(model, device=device)
            transcription = transcriber.transcribe_detailed(
                paths["audio"],
                language=language,
                initial_prompt=lyrics_prompt(lyric_lines),
                separate_vocals=separate_vocals,
            )
            _store_transcription(cache_file, transcription)

        lines = align_lines(lyric_lines, transcription.words)
        pairs = pair_lines(lines, read_reference(paths["lines"]))
        if pairs is None:
            print(
                f"warning: {song.stem}: lyric and annotation line counts differ; "
                "skipped",
                file=sys.stderr,
            )
            continue
        score = score_song(song, pairs, detected=transcription.language)
        scores.append(score)
        median = "–" if score.median_ae is None else f"{score.median_ae:.2f} s"
        print(
            f"[{model} {number}/{len(songs)}] {song.stem}: median {median}, "
            f"coverage {score.word_coverage:.0%}, language {score.detected}",
            file=sys.stderr,
        )
    return scores


def main(argv: list[str] | None = None) -> None:
    """Run the accuracy benchmark from the command line.

    Args:
        argv: Argument vector; defaults to ``sys.argv`` when ``None``.
    """
    parser = argparse.ArgumentParser(
        description="Measure syncalong's line-timing accuracy on JamendoLyrics."
    )
    parser.add_argument(
        "--models", nargs="+", default=DEFAULT_MODELS, help="Whisper models to score."
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        choices=sorted(LANGUAGE_CODES.values()),
        default=None,
        help="Only score songs in these languages (default: all four).",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Only score the first N songs."
    )
    parser.add_argument(
        "--language",
        choices=["auto", "true"],
        default="auto",
        help=(
            "auto: let syncalong detect the language, as users get it (default). "
            "true: pin the dataset's language, isolating alignment quality."
        ),
    )
    parser.add_argument(
        "--device", default=None, help="Torch device, e.g. 'cuda' (default: auto)."
    )
    parser.add_argument(
        "--separate-vocals",
        action="store_true",
        help="Isolate vocals with Demucs before transcribing.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Dataset cache directory (default: ~/.cache/syncalong/jamendolyrics/…).",
    )
    parser.add_argument(
        "--markdown", type=Path, default=None, help="Also write the table here."
    )
    parser.add_argument(
        "--json", type=Path, default=None, help="Write per-song results here."
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Transcribe again instead of reusing cached transcripts.",
    )
    args = parser.parse_args(argv)

    data_dir = args.data_dir or default_data_dir()
    songs = read_index(fetch(data_dir, "JamendoLyrics.csv"))
    if args.languages:
        songs = [song for song in songs if song.language in args.languages]
    if args.limit is not None:
        songs = songs[: args.limit]
    _fetch_songs(data_dir, songs)

    runs = []
    summaries = []
    for model in args.models:
        scores = evaluate(
            model,
            songs,
            data_dir,
            mode=args.language,
            device=args.device,
            separate_vocals=args.separate_vocals,
            use_cache=not args.no_cache,
        )
        summary = summarize(model, args.language, scores)
        summaries.append(summary)
        runs.append(
            {
                "model": model,
                "mode": args.language,
                "summary": asdict(summary),
                "songs": [asdict(score) for score in scores],
            }
        )

    table = render_markdown(summaries)
    sys.stdout.write(table)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(table, encoding="utf-8")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "revision": REVISION,
            "separate_vocals": args.separate_vocals,
            "runs": runs,
        }
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
