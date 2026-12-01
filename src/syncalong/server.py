"""HTTP server exposing Whisper transcription for thin syncalong clients.

Run with the ``syncalong-serve`` console script (installed by the ``server``
extra) or ``uvicorn syncalong.server:app``. The heavy Whisper model is loaded
lazily on first use, so importing this module stays torch-free and testable
with an injected fake transcriber.

Access control is one shared bearer token (``--token`` / ``SYNCALONG_TOKEN``).
When one is set, every request except ``GET /health`` must carry it, and a
request without it is turned away *before* its body is read — an unauthorised
client cannot make the server receive, store or parse an upload.
"""

from __future__ import annotations

import hmac
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from starlette.middleware.base import RequestResponseEndpoint

from syncalong.transcribe import DEFAULT_MODEL, Transcriber, detailed_transcription

# The only path served without a token (and only for GET): a liveness probe
# has no way to carry one. Matched exactly — anything else, including
# look-alikes, needs the token.
_OPEN_PATHS = frozenset({"/health"})


def _route_path(scope: Any) -> str:
    """Return the path the router matches a request on.

    Read from the raw ASGI scope, never from ``request.url``: frameworks rebuild
    that URL from the client's ``Host`` header, so ``Host: x/health?`` could
    make ``POST /transcribe`` *look* like a request for ``/health``.

    Args:
        scope: The ASGI connection scope.

    Returns:
        ``scope["path"]`` relative to the prefix the app is mounted under
        (``root_path``), which is how the router sees it.
    """
    path: str = scope.get("path", "")
    root_path: str = scope.get("root_path", "")
    if root_path and path.startswith(root_path + "/"):
        return path[len(root_path) :]
    return path


def create_app(
    transcriber: Any = None,
    *,
    token: str | None = None,
    model_name: str = DEFAULT_MODEL,
    device: str | None = None,
    allow_vocal_separation: bool = True,
) -> FastAPI:
    """Build the FastAPI transcription application.

    Args:
        transcriber: A preloaded object implementing ``transcribe(...)`` (and
            optionally ``transcribe_detailed(...)``). When
            ``None``, a :class:`~syncalong.transcribe.Transcriber` is built
            lazily on the first request from ``model_name`` / ``device`` (or the
            ``SYNCALONG_MODEL`` / ``SYNCALONG_DEVICE`` env vars). Injecting a
            fake keeps tests torch-free.
        token: Optional shared token. When set (or ``SYNCALONG_TOKEN`` is set),
            every request except ``GET /health`` must send
            ``Authorization: Bearer <token>``; others get HTTP 401 before
            their body is read. With no token, the server is open to anyone
            who can reach it.
        model_name: Whisper model to load lazily when ``transcriber`` is None.
        device: Torch device for the lazily-loaded model (e.g. ``cuda``).
        allow_vocal_separation: When ``False``, reject ``separate_vocals``
            requests with HTTP 400.

    Returns:
        The configured :class:`fastapi.FastAPI` application.
    """
    app = FastAPI(title="syncalong transcription server")
    state: dict[str, Any] = {"transcriber": transcriber}

    def _get_transcriber() -> Any:
        if state["transcriber"] is None:
            state["transcriber"] = Transcriber(
                os.environ.get("SYNCALONG_MODEL", model_name),
                device=os.environ.get("SYNCALONG_DEVICE", device),
            )
        return state["transcriber"]

    def _authorized(authorization: str | None) -> bool:
        configured = token or os.environ.get("SYNCALONG_TOKEN")
        if not configured:
            return True
        expected = f"Bearer {configured}"
        return authorization is not None and hmac.compare_digest(
            authorization.encode("utf-8"), expected.encode("utf-8")
        )

    @app.middleware("http")
    async def require_token(
        request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        """Turn away requests without the token before anything reads them."""
        # A middleware rather than only a check inside the endpoint: FastAPI
        # receives and parses the whole upload before an endpoint (or its
        # dependencies) runs, which would let anyone make the server store
        # arbitrarily large files without ever presenting a token.
        is_open = request.method == "GET" and _route_path(request.scope) in _OPEN_PATHS
        if not is_open and not _authorized(request.headers.get("authorization")):
            return JSONResponse(
                {"detail": "invalid or missing token"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        return await call_next(request)

    def _require_token(request: Request) -> None:
        """Second, path-independent check on the endpoints that do the work."""
        if not _authorized(request.headers.get("authorization")):
            raise HTTPException(
                status_code=401,
                detail="invalid or missing token",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Report liveness and the configured model name."""
        return {
            "status": "ok",
            "model": getattr(state["transcriber"], "model_name", None),
        }

    @app.post("/transcribe", dependencies=[Depends(_require_token)])
    async def transcribe(
        audio: UploadFile = File(...),  # noqa: B008
        # Optional[...] (not `X | None`) is required here: FastAPI evaluates
        # these annotations at runtime via typing.get_type_hints() to build
        # its request model, and PEP 604's `X | None` runtime `|` operator on
        # types only exists on Python 3.10+, which would break this project's
        # declared `requires-python = ">=3.9"`.
        language: Optional[str] = Form(None),  # noqa: UP045
        initial_prompt: Optional[str] = Form(None),  # noqa: UP045
        separate_vocals: bool = Form(False),
    ) -> dict[str, Any]:
        """Transcribe an uploaded audio file into word timestamps.

        The response also carries the decoding ``language`` and, when it was
        detected, its ``language_probability`` (both ``null`` when unknown).
        """
        if separate_vocals and not allow_vocal_separation:
            raise HTTPException(
                status_code=400, detail="vocal separation is disabled on this server"
            )
        suffix = Path(audio.filename or "audio").suffix
        data = await audio.read()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        try:
            transcription = detailed_transcription(
                _get_transcriber(),
                tmp_path,
                language=language,
                initial_prompt=initial_prompt,
                separate_vocals=separate_vocals,
            )
        except ModuleNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            tmp_path.unlink(missing_ok=True)
        return {
            "words": [word.to_dict() for word in transcription.words],
            "model": getattr(state["transcriber"], "model_name", None),
            "language": transcription.language,
            "language_probability": transcription.language_probability,
        }

    return app


app = create_app()
