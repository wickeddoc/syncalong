"""Tests for the FastAPI transcription server (Whisper faked)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from syncalong.server import create_app
from syncalong.transcribe import Transcription, WordTimestamp


class _FakeTranscriber:
    model_name = "fake"

    def __init__(self):
        self.calls = []

    def transcribe(
        self, audio_path, *, language=None, initial_prompt=None, separate_vocals=False
    ):
        self.calls.append(
            {
                "language": language,
                "initial_prompt": initial_prompt,
                "separate_vocals": separate_vocals,
            }
        )
        return [WordTimestamp(word="hello", raw="Hello", start=1.0, end=1.5)]


def _client(**kwargs):
    return TestClient(create_app(_FakeTranscriber(), **kwargs))


class TestHealth:
    def test_ok(self):
        resp = _client().get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "model": "fake"}


class TestTranscribeEndpoint:
    def test_returns_serialized_words(self):
        resp = _client().post(
            "/transcribe",
            files={"audio": ("song.mp3", b"\x00\x01")},
            data={"language": "en", "initial_prompt": "hi"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["words"] == [
            {"word": "hello", "raw": "Hello", "start": 1.0, "end": 1.5}
        ]
        assert body["model"] == "fake"

    def test_forwards_options_to_transcriber(self):
        fake = _FakeTranscriber()
        TestClient(create_app(fake)).post(
            "/transcribe",
            files={"audio": ("song.mp3", b"\x00")},
            data={"language": "de", "initial_prompt": "x", "separate_vocals": "true"},
        )
        assert fake.calls[0] == {
            "language": "de",
            "initial_prompt": "x",
            "separate_vocals": True,
        }

    def test_reports_callers_language_for_a_plain_transcriber(self):
        body = (
            _client()
            .post(
                "/transcribe",
                files={"audio": ("s.mp3", b"\x00")},
                data={"language": "en"},
            )
            .json()
        )
        assert (body["language"], body["language_probability"]) == ("en", None)

    def test_language_keys_are_null_when_unknown(self):
        body = _client().post("/transcribe", files={"audio": ("s.mp3", b"\x00")}).json()
        assert body["language"] is None and body["language_probability"] is None

    def test_reports_detected_language(self):
        class _Detailed(_FakeTranscriber):
            def transcribe_detailed(
                self,
                audio_path,
                *,
                language=None,
                initial_prompt=None,
                separate_vocals=False,
            ):
                return Transcription(self.transcribe(audio_path), "es", 0.91)

        client = TestClient(create_app(_Detailed()))
        body = client.post("/transcribe", files={"audio": ("s.mp3", b"\x00")}).json()
        assert (body["language"], body["language_probability"]) == ("es", 0.91)
        assert body["words"][0]["word"] == "hello"


class TestAuth:
    def test_missing_token_rejected(self):
        resp = _client(token="secret").post(
            "/transcribe", files={"audio": ("s.mp3", b"\x00")}
        )
        assert resp.status_code == 401

    def test_correct_token_accepted(self):
        resp = _client(token="secret").post(
            "/transcribe",
            files={"audio": ("s.mp3", b"\x00")},
            headers={"Authorization": "Bearer secret"},
        )
        assert resp.status_code == 200

    def test_wrong_token_rejected(self):
        resp = _client(token="secret").post(
            "/transcribe",
            files={"audio": ("s.mp3", b"\x00")},
            headers={"Authorization": "Bearer wrong"},
        )
        assert resp.status_code == 401

    def test_no_token_configured_allows_all(self):
        resp = _client().post("/transcribe", files={"audio": ("s.mp3", b"\x00")})
        assert resp.status_code == 200

    def test_token_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("SYNCALONG_TOKEN", "envsecret")
        client = _client()
        upload = {"audio": ("s.mp3", b"\x00")}
        assert client.post("/transcribe", files=upload).status_code == 401
        headers = {"Authorization": "Bearer envsecret"}
        assert (
            client.post("/transcribe", files=upload, headers=headers).status_code == 200
        )

    def test_rejected_before_the_request_is_looked_at(self):
        # Without a valid token the server must not validate, parse or even
        # read what was sent: a request with no file, or with a garbage body,
        # gets the same 401 as any other.
        client = _client(token="secret")
        assert client.post("/transcribe").status_code == 401
        garbage = client.post(
            "/transcribe",
            content=b"garbage",
            headers={"Content-Type": "multipart/form-data; boundary=x"},
        )
        assert garbage.status_code == 401

    def test_upload_is_not_read_without_a_valid_token(self, monkeypatch):
        from starlette.requests import Request

        reads = []
        original = Request.form

        def spy(self, *args, **kwargs):
            reads.append(self.url.path)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Request, "form", spy)
        client = _client(token="secret")
        upload = {"audio": ("s.mp3", b"\x00")}
        assert client.post("/transcribe", files=upload).status_code == 401
        assert reads == []
        headers = {"Authorization": "Bearer secret"}
        assert (
            client.post("/transcribe", files=upload, headers=headers).status_code == 200
        )
        assert reads == ["/transcribe"]

    def test_rejection_names_the_scheme(self):
        resp = _client(token="secret").post("/transcribe")
        assert resp.headers["WWW-Authenticate"] == "Bearer"
        assert resp.json() == {"detail": "invalid or missing token"}

    def test_api_docs_require_the_token(self):
        client = _client(token="secret")
        headers = {"Authorization": "Bearer secret"}
        for path in ("/docs", "/openapi.json", "/redoc"):
            assert client.get(path).status_code == 401
            assert client.get(path, headers=headers).status_code == 200

    def test_health_never_requires_the_token(self):
        assert _client(token="secret").get("/health").status_code == 200

    def test_only_the_exact_health_path_is_open(self):
        client = _client(token="secret")
        for path in ("/health/", "//health", "/health/../transcribe", "/HEALTH"):
            assert client.get(path, follow_redirects=False).status_code == 401

    @pytest.mark.parametrize(
        "host", ["x/health?", "x/health#", "gpu-box:8000/health?x=", "/health?"]
    )
    def test_host_header_cannot_pose_as_the_open_path(self, host):
        # The framework rebuilds request.url from the client's Host header, so
        # "Host: x/health?" turns POST /transcribe into a URL whose *path* is
        # /health. The gate must look at the path the router uses instead.
        fake = _FakeTranscriber()
        client = TestClient(create_app(fake, token="secret"))
        upload = {"audio": ("s.mp3", b"\x00")}
        resp = client.post("/transcribe", files=upload, headers={"Host": host})
        assert resp.status_code == 401
        assert fake.calls == []

    def test_gate_does_not_trust_request_url(self, monkeypatch):
        # Version-independent form of the test above: make request.url report
        # what older frameworks compute for "Host: x/health?" and check the
        # gate still sees the real path. Fails if the gate ever goes back to
        # request.url.path, whatever the installed framework does.
        from starlette.datastructures import URL
        from starlette.requests import Request

        spoofed = property(lambda self: URL("http://x/health?/transcribe"))
        monkeypatch.setattr(Request, "url", spoofed)
        fake = _FakeTranscriber()
        client = TestClient(create_app(fake, token="secret"))
        upload = {"audio": ("s.mp3", b"\x00")}
        assert client.post("/transcribe", files=upload).status_code == 401
        assert fake.calls == []

    def test_only_get_is_open_on_the_health_path(self):
        client = _client(token="secret")
        assert client.get("/health").status_code == 200
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            assert client.request(method, "/health").status_code == 401

    def test_transcribe_checks_the_token_itself(self, monkeypatch):
        # Defence in depth: even if the middleware were bypassed or removed,
        # the endpoint must not transcribe without the token.
        import syncalong.server as server

        monkeypatch.setattr(
            server, "_OPEN_PATHS", frozenset({"/health", "/transcribe"})
        )
        fake = _FakeTranscriber()
        client = TestClient(create_app(fake, token="secret"))
        upload = {"audio": ("s.mp3", b"\x00")}
        assert client.post("/transcribe", files=upload).status_code == 401
        assert fake.calls == []
        headers = {"Authorization": "Bearer secret"}
        assert (
            client.post("/transcribe", files=upload, headers=headers).status_code == 200
        )

    def test_health_stays_open_when_the_app_is_mounted_under_a_prefix(self):
        from fastapi import FastAPI

        outer = FastAPI()
        outer.mount("/api", create_app(_FakeTranscriber(), token="secret"))
        client = TestClient(outer)
        assert client.get("/api/health").status_code == 200
        upload = {"audio": ("s.mp3", b"\x00")}
        assert client.post("/api/transcribe", files=upload).status_code == 401
        assert client.get("/api/docs").status_code == 401


class TestVocalSeparationErrors:
    def test_demucs_missing_returns_400(self):
        class _NoDemucs(_FakeTranscriber):
            def transcribe(
                self,
                audio_path,
                *,
                language=None,
                initial_prompt=None,
                separate_vocals=False,
            ):
                if separate_vocals:
                    raise ModuleNotFoundError(
                        "install syncalong[vocal-separation] on the server"
                    )
                return super().transcribe(
                    audio_path, language=language, initial_prompt=initial_prompt
                )

        resp = TestClient(create_app(_NoDemucs())).post(
            "/transcribe",
            files={"audio": ("s.mp3", b"\x00")},
            data={"separate_vocals": "true"},
        )
        assert resp.status_code == 400
        assert "vocal-separation" in resp.json()["detail"]

    def test_disabled_separation_returns_400(self):
        resp = _client(allow_vocal_separation=False).post(
            "/transcribe",
            files={"audio": ("s.mp3", b"\x00")},
            data={"separate_vocals": "true"},
        )
        assert resp.status_code == 400
