"""Transcribe audio with OpenAI Whisper and extract word-level timestamps."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from syncalong.textnorm import normalize


@dataclass
class WordTimestamp:
    """A single recognised word with its timing.

    Attributes:
        word: Normalized text (for matching).
        raw: Original text from Whisper.
        start: Start time in seconds.
        end: End time in seconds.
    """

    word: str
    raw: str
    start: float
    end: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dict for the transcription wire format.

        Returns:
            A mapping with ``word``, ``raw``, ``start``, and ``end`` keys.
        """
        return {
            "word": self.word,
            "raw": self.raw,
            "start": self.start,
            "end": self.end,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WordTimestamp:
        """Rebuild a :class:`WordTimestamp` from its serialized form.

        Args:
            data: A mapping with ``word``, ``raw``, ``start``, ``end`` keys.

        Returns:
            The reconstructed :class:`WordTimestamp`.
        """
        return cls(
            word=data["word"],
            raw=data["raw"],
            start=float(data["start"]),
            end=float(data["end"]),
        )


@dataclass
class Transcription:
    """The outcome of transcribing one audio file.

    Attributes:
        words: Every recognised word, in order, with start/end times.
        language: Language code the audio was decoded with — the caller's
            value when one was given, otherwise the detected one. ``None``
            when the transcriber could not report it.
        language_probability: Confidence of the detected language (0–1);
            ``None`` when the language was supplied by the caller or no
            probability is available.
    """

    words: list[WordTimestamp]
    language: str | None = None
    language_probability: float | None = None


def _build_transcribe_options(
    *,
    language: str | None,
    initial_prompt: str | None,
) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "word_timestamps": True,
        # Music is a classic trigger for Whisper's repetition/hallucination
        # loops, especially with repeated choruses — don't condition each
        # window on the previously decoded text.
        "condition_on_previous_text": False,
    }
    if language:
        opts["language"] = language
    if initial_prompt:
        opts["initial_prompt"] = initial_prompt
    return opts


def _extract_words(result: dict[str, Any]) -> list[WordTimestamp]:
    """Flatten Whisper's segmented result into word timestamps.

    Args:
        result: The dict returned by ``model.transcribe(...)``.

    Returns:
        Normalised word timestamps, in order; words that normalise to empty
        are skipped.
    """
    words: list[WordTimestamp] = []
    for segment in result.get("segments", []):
        for w in segment.get("words", []):
            raw = w.get("word", "").strip()
            if not raw:
                continue
            norm = normalize(raw)
            if not norm:
                continue
            words.append(
                WordTimestamp(word=norm, raw=raw, start=w["start"], end=w["end"])
            )
    return words


class Transcriber:
    """Reusable Whisper transcriber that loads its model once.

    Loading a Whisper model is expensive, so a long-running consumer (e.g. a
    jukebox processing many songs) should create one ``Transcriber`` and call
    :meth:`transcribe` repeatedly rather than calling
    :func:`transcribe_audio` per song.

    Args:
        model_name: Whisper model size or variant (``tiny``, ``base``,
            ``small``, ``medium``, ``large``, ``turbo``, ``small.en``,
            ``large-v3``, ...). Ignored when ``model`` is provided.
        model: A preloaded Whisper model object. When given it is used as-is
            and ``model_name`` is not loaded — useful for sharing an
            already-loaded model or injecting a test double.
        device: Torch device to load the model on (e.g. ``cuda``); ``None``
            lets Whisper choose. Ignored when ``model`` is provided.
    """

    def __init__(
        self, model_name: str = "base", *, model: Any = None, device: str | None = None
    ):
        """Initialize the transcriber, loading a Whisper model if none is given.

        Args:
            model_name: Whisper model size or variant to load when ``model`` is
                ``None``. See the class docstring for accepted values.
            model: A preloaded Whisper model to use as-is instead of loading one.
            device: Torch device to load the model on (e.g. ``cuda``); ``None``
                lets Whisper choose. Ignored when ``model`` is provided.
        """
        injected = model is not None
        if model is None:
            # Heavy import, kept lazy so `import syncalong` never pulls in
            # whisper/torch. It is also deliberately absent at type-check time
            # in CI, hence the ignore.
            import whisper  # type: ignore[import-not-found]

            if device is None:
                model = whisper.load_model(model_name)
            else:
                model = whisper.load_model(model_name, device=device)
        self.model_name = None if injected else model_name
        self._model: Any = model

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        initial_prompt: str | None = None,
        separate_vocals: bool = False,
    ) -> list[WordTimestamp]:
        """Transcribe one audio file into word-level timestamps.

        Args:
            audio_path: Audio file (any format ffmpeg can decode).
            language: BCP-47 language code, or ``None`` to auto-detect.
            initial_prompt: Text to bias the decoder with (e.g. the lyrics).
            separate_vocals: When ``True``, isolate vocals with Demucs first.

        Returns:
            Every recognised word, in order, with start/end times in seconds.

        Raises:
            ModuleNotFoundError: If ``separate_vocals`` is ``True`` but the
                optional ``demucs`` dependency is not installed.
        """
        return self.transcribe_detailed(
            audio_path,
            language=language,
            initial_prompt=initial_prompt,
            separate_vocals=separate_vocals,
        ).words

    def transcribe_detailed(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        initial_prompt: str | None = None,
        separate_vocals: bool = False,
    ) -> Transcription:
        """Transcribe one audio file and report the language that was used.

        Same arguments as :meth:`transcribe`, which returns just the words of
        this result.

        Args:
            audio_path: Audio file (any format ffmpeg can decode).
            language: BCP-47 language code, or ``None`` to auto-detect.
            initial_prompt: Text to bias the decoder with (e.g. the lyrics).
            separate_vocals: When ``True``, isolate vocals with Demucs first.

        Returns:
            The word timestamps together with the decoding language.

        Raises:
            ModuleNotFoundError: If ``separate_vocals`` is ``True`` but the
                optional ``demucs`` dependency is not installed.
        """
        separated: Path | None = None
        if separate_vocals:
            separated = self._separate_vocals(Path(audio_path))
            audio_path = separated
        try:
            opts = _build_transcribe_options(
                language=language, initial_prompt=initial_prompt
            )
            result = self._model.transcribe(str(audio_path), **opts)
            return Transcription(
                words=_extract_words(result),
                language=language or result.get("language"),
            )
        finally:
            if separated is not None:
                # Reclaim the demucs stems now — a long-running caller (the
                # server, a jukebox) must not wait for the atexit backstop.
                from syncalong.vocal_separator import cleanup_separation

                cleanup_separation(separated)

    @staticmethod
    def _separate_vocals(audio_path: Path) -> Path:
        import importlib.util

        if importlib.util.find_spec("demucs") is None:
            raise ModuleNotFoundError(
                "separate_vocals=True requires the optional 'demucs' dependency. "
                "Install it with: pip install syncalong[vocal-separation]"
            )
        from syncalong.vocal_separator import separate

        return separate(audio_path)


def _prefers_detailed(transcriber: object) -> bool:
    """Decide whether to call ``transcribe_detailed`` on a transcriber object.

    The answer is read off the object's class: ``transcribe_detailed`` must
    exist, and ``transcribe`` must not have been overridden further down the
    class hierarchy — a subclass that customises only ``transcribe()`` expects
    that method to be the one that runs.

    Args:
        transcriber: Any object implementing ``transcribe(...)``.

    Returns:
        ``True`` when ``transcribe_detailed`` should be used.
    """
    mro = type(transcriber).__mro__
    detailed = next(
        (i for i, cls in enumerate(mro) if "transcribe_detailed" in vars(cls)), None
    )
    if detailed is None:
        return False
    plain = next((i for i, cls in enumerate(mro) if "transcribe" in vars(cls)), None)
    return plain is None or plain >= detailed


def detailed_transcription(
    transcriber: Any,
    audio_path: Path,
    *,
    language: str | None = None,
    initial_prompt: str | None = None,
    separate_vocals: bool = False,
) -> Transcription:
    """Transcribe with any transcriber object, keeping language detail if it has it.

    Uses ``transcriber.transcribe_detailed(...)`` when the object's class
    provides it, and falls back to ``transcriber.transcribe(...)`` for objects
    that only implement the original interface (or subclasses that override
    only ``transcribe``). In the fallback case the language is the caller's
    value, or ``None``.

    Args:
        transcriber: A :class:`Transcriber`,
            :class:`~syncalong.remote.RemoteTranscriber`, or any object with a
            compatible ``transcribe`` method.
        audio_path: Audio file to transcribe.
        language: BCP-47 language code, or ``None`` to auto-detect.
        initial_prompt: Text to bias the decoder with (e.g. the lyrics).
        separate_vocals: When ``True``, isolate vocals with Demucs first.

    Returns:
        The transcription, with whatever language detail is available.
    """
    if _prefers_detailed(transcriber):
        return transcriber.transcribe_detailed(
            audio_path,
            language=language,
            initial_prompt=initial_prompt,
            separate_vocals=separate_vocals,
        )
    words = transcriber.transcribe(
        audio_path,
        language=language,
        initial_prompt=initial_prompt,
        separate_vocals=separate_vocals,
    )
    return Transcription(words=words, language=language)


def transcribe_audio(
    audio_path: Path,
    *,
    model_name: str = "base",
    language: str | None = None,
    initial_prompt: str | None = None,
    separate_vocals: bool = False,
) -> list[WordTimestamp]:
    """Transcribe one audio file, loading the model for this call only.

    Convenience wrapper around :class:`Transcriber` for one-shot use. A
    consumer that transcribes many files should instantiate a
    :class:`Transcriber` once and reuse it instead.

    Args:
        audio_path: Audio file (any format ffmpeg can decode).
        model_name: Whisper model size or variant.
        language: BCP-47 language code, or ``None`` to auto-detect.
        initial_prompt: Text to bias the decoder with (e.g. the lyrics).
        separate_vocals: When ``True``, isolate vocals with Demucs first.

    Returns:
        Ordered word timestamps.
    """
    return Transcriber(model_name).transcribe(
        audio_path,
        language=language,
        initial_prompt=initial_prompt,
        separate_vocals=separate_vocals,
    )
