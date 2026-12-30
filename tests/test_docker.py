"""Tests for the server container's files (no Docker daemon needed).

The image itself can only be proven by building and running it; these tests
cover what can be checked without one: the entrypoint's behaviour (run with
stub executables), and that the Dockerfile, the pinned dependencies, the
publishing workflow and the Unraid template agree with each other.
"""

from __future__ import annotations

import http.server
import os
import re
import socket
import stat
import subprocess
import sys
import threading
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
DOCKER = ROOT / "docker"
ENTRYPOINT = DOCKER / "entrypoint.sh"
HEALTHCHECK = DOCKER / "healthcheck.sh"
IMAGE = "ghcr.io/wickeddoc/syncalong-server"
# Where Tailscale (Unraid's integration) keeps its state inside the container.
TAILSCALE_STATE = "/var/lib/syncalong-tailscale"

# Stands in for syncalong-serve: records the arguments it was started with,
# and where its home and cache are.
STUB_SERVER = """#!/bin/sh
for arg in "$@"; do printf '%s\\n' "$arg" >> "$STUB_LOG"; done
printf 'HOME=%s\\nXDG_CACHE_HOME=%s\\n' "$HOME" "$XDG_CACHE_HOME" > "$STUB_LOG.env"
printf 'started\\n' >> "$STUB_LOG.ran"
"""

# Stand in for chown and chmod, which the entrypoint only uses as root: they
# record the call (in order, together with setpriv) instead of doing it.
STUB_CHOWN = """#!/bin/sh
printf 'chown %s\\n' "$*" >> "$STUB_LOG.root"
[ "${STUB_CHOWN:-ok}" = ok ] || { echo "chown: Operation not permitted" >&2; exit 1; }
"""
STUB_CHMOD = """#!/bin/sh
printf 'chmod %s\\n' "$*" >> "$STUB_LOG.root"
"""

# Stands in for stat, which the entrypoint only uses as root, to look at the
# folders above Tailscale's state directory: owner and permissions of each.
STUB_STAT = """#!/bin/sh
echo "${STUB_STAT:-0:drwxr-xr-x}"
"""

# Stands in for python, which the entrypoint only uses for the GPU check.
STUB_PYTHON = """#!/bin/sh
printf 'checked\\n' >> "$STUB_LOG.gpu"
[ "${STUB_GPU:-ok}" = ok ] || { echo "torch.cuda.is_available() is False" >&2; exit 1; }
echo "GPU: Stub RTX" >&2
"""

# Stands in for id, so a test can pretend the container was started as root
# (STUB_UID=0). Without STUB_UID it is the real id.
STUB_ID = """#!/bin/sh
[ -n "${STUB_UID:-}" ] || exec /usr/bin/id "$@"
case "$1" in
-u) echo "$STUB_UID" ;;
-g) echo "${STUB_GID:-0}" ;;
esac
"""

# Stands in for setpriv: records how it was called, then runs the command as
# the user it was asked to become (which only the stub id can tell).
STUB_SETPRIV = """#!/bin/sh
printf '%s\\n' "$*" >> "$STUB_LOG.setpriv"
printf 'setpriv\\n' >> "$STUB_LOG.root"
[ "${STUB_SETPRIV:-ok}" = ok ] || { echo "setpriv: setresuid failed" >&2; exit 1; }
while [ "$#" -gt 0 ]; do
    case "$1" in
    --reuid=*) STUB_UID="${1#--reuid=}" ;;
    --regid=*) STUB_GID="${1#--regid=}" ;;
    --) shift; break ;;
    esac
    shift
done
export STUB_UID STUB_GID
exec "$@"
"""


class _Run:
    def __init__(self, completed, log: Path):
        self.returncode = completed.returncode
        self.stdout = completed.stdout
        self.stderr = completed.stderr
        self.args = log.read_text().splitlines() if log.exists() else []
        self.server_started = Path(f"{log}.ran").exists()
        self.gpu_checked = Path(f"{log}.gpu").exists()
        setpriv = Path(f"{log}.setpriv")
        self.setpriv = setpriv.read_text().splitlines() if setpriv.exists() else []
        # What ran as root, in order: chown …, chmod …, setpriv.
        root = Path(f"{log}.root")
        self.root = root.read_text().splitlines() if root.exists() else []
        env = Path(f"{log}.env")
        self.env = dict(
            line.split("=", 1)
            for line in (env.read_text().splitlines() if env.exists() else [])
        )


@pytest.fixture
def entrypoint(tmp_path):
    """Run docker/entrypoint.sh with stub executables on PATH."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (
        ("syncalong-serve", STUB_SERVER),
        ("python", STUB_PYTHON),
        ("id", STUB_ID),
        ("setpriv", STUB_SETPRIV),
        ("chown", STUB_CHOWN),
        ("chmod", STUB_CHMOD),
        ("stat", STUB_STAT),
    ):
        path = bin_dir / name
        path.write_text(body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    cache = tmp_path / "cache"
    cache.mkdir()
    log = tmp_path / "server-args.log"

    def run(*args: str, **env: str) -> _Run:
        environment = {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "STUB_LOG": str(log),
            "XDG_CACHE_HOME": str(cache),
            "SYNCALONG_TOKEN": "token-for-tests",
            **env,
        }
        # A value of None removes the variable.
        environment = {k: v for k, v in environment.items() if v is not None}
        completed = subprocess.run(
            ["/bin/sh", str(ENTRYPOINT), *args],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return _Run(completed, log)

    return run


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


class TestEntrypoint:
    def test_defaults_listen_on_all_interfaces_port_8000(self, entrypoint):
        run = entrypoint()
        assert run.returncode == 0, run.stderr
        # Model and device are left to syncalong-serve's own defaults.
        assert run.args == ["--host", "0.0.0.0", "--port", "8000"]

    def test_model_device_host_and_port_come_from_the_environment(self, entrypoint):
        run = entrypoint(
            SYNCALONG_MODEL="small",
            SYNCALONG_DEVICE="cpu",
            SYNCALONG_HOST="127.0.0.1",
            SYNCALONG_PORT="9000",
        )
        assert run.args == [
            "--host",
            "127.0.0.1",
            "--port",
            "9000",
            "--model",
            "small",
            "--device",
            "cpu",
        ]

    @pytest.mark.parametrize("value", ["false", "FALSE", "0", "no", "off"])
    def test_vocal_separation_can_be_switched_off(self, entrypoint, value):
        run = entrypoint(SYNCALONG_VOCAL_SEPARATION=value)
        assert run.args[-1] == "--no-vocal-separation"

    @pytest.mark.parametrize("value", ["true", "1", "yes", "on", ""])
    def test_vocal_separation_stays_on_otherwise(self, entrypoint, value):
        run = entrypoint(SYNCALONG_VOCAL_SEPARATION=value)
        assert "--no-vocal-separation" not in run.args

    def test_command_line_options_are_passed_on_and_come_last(self, entrypoint):
        # `docker run IMAGE --model tiny`: later options win in the server's
        # argument parser, so what the user typed overrides the environment.
        run = entrypoint("--model", "tiny", SYNCALONG_MODEL="small")
        assert run.args[-4:] == ["--model", "small", "--model", "tiny"]

    def test_another_command_runs_instead_of_the_server(self, entrypoint):
        run = entrypoint("echo", "hello from the container")
        assert run.stdout.strip() == "hello from the container"
        assert not run.server_started

    def test_home_and_caches_are_the_cache_volume(self, entrypoint, tmp_path):
        # Set by the entrypoint, not the image: see TestDockerfile.
        # Docker itself sets HOME to / for a uid without a passwd entry.
        run = entrypoint(HOME="/")
        cache = str(tmp_path / "cache")
        assert run.env == {"HOME": cache, "XDG_CACHE_HOME": cache}

    def test_the_cache_volume_is_cache_unless_told_otherwise(self, entrypoint):
        # /cache does not exist where the tests run, which is how we can tell.
        run = entrypoint(XDG_CACHE_HOME=None)
        assert run.returncode != 0 and not run.server_started
        assert "/cache is not writable" in run.stderr

    def test_token_is_left_to_the_server_and_never_printed(self, entrypoint):
        run = entrypoint(SYNCALONG_TOKEN="s3cret-value")
        assert run.server_started
        assert "s3cret-value" not in run.args
        assert "s3cret-value" not in run.stdout + run.stderr


class TestEntrypointRequiresAToken:
    """The image listens on all interfaces, so it must not start open by accident."""

    @pytest.mark.parametrize("token", [None, ""])
    def test_refuses_to_start_without_a_token(self, entrypoint, token):
        run = entrypoint(SYNCALONG_TOKEN=token)
        assert run.returncode != 0
        assert not run.server_started
        assert "SYNCALONG_TOKEN" in run.stderr
        assert "SYNCALONG_ALLOW_UNAUTHENTICATED" in run.stderr

    @pytest.mark.parametrize(
        "args",
        [
            ("--token", "from-args"),
            ("--token=from-args",),
            ("--token", ""),
            ("--token", "x", "--token="),
            ("--tok", "abbreviated"),
        ],
    )
    def test_command_line_arguments_cannot_satisfy_the_check(self, entrypoint, args):
        # The check does not interpret arguments at all: the server's parser
        # decides what they mean (last one wins, abbreviations, empty values),
        # and a second, slightly different reading here would be a way round.
        run = entrypoint(*args, SYNCALONG_TOKEN=None)
        assert run.returncode != 0
        assert not run.server_started

    def test_arguments_are_still_passed_on_when_the_token_is_set(self, entrypoint):
        run = entrypoint("--token", "", SYNCALONG_TOKEN="from-env")
        assert run.server_started and run.args[-2:] == ["--token", ""]

    @pytest.mark.parametrize("value", ["true", "TRUE", "1", "yes"])
    def test_running_open_needs_an_explicit_opt_in(self, entrypoint, value):
        run = entrypoint(SYNCALONG_TOKEN=None, SYNCALONG_ALLOW_UNAUTHENTICATED=value)
        assert run.server_started

    @pytest.mark.parametrize("value", ["false", "0", "", "maybe"])
    def test_anything_else_is_not_an_opt_in(self, entrypoint, value):
        run = entrypoint(SYNCALONG_TOKEN=None, SYNCALONG_ALLOW_UNAUTHENTICATED=value)
        assert not run.server_started

    @pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
    def test_a_loopback_address_is_no_exemption(self, entrypoint, host):
        # An argument could move the server to another address afterwards.
        run = entrypoint(SYNCALONG_TOKEN=None, SYNCALONG_HOST=host)
        assert not run.server_started

    def test_host_argument_cannot_open_a_loopback_configuration(self, entrypoint):
        run = entrypoint(
            "--host", "0.0.0.0", SYNCALONG_TOKEN=None, SYNCALONG_HOST="127.0.0.1"
        )
        assert run.returncode != 0
        assert not run.server_started

    def test_other_commands_do_not_need_a_token(self, entrypoint):
        run = entrypoint("echo", "ok", SYNCALONG_TOKEN=None)
        assert run.stdout.strip() == "ok"


class TestEntrypointStartedAsRoot:
    """How the image starts, and what Unraid's Tailscale integration needs.

    The integration's hook installs and starts Tailscale as root, then runs the
    image's entrypoint — still as root. The server itself must never be root.
    """

    USER = "--reuid=99 --regid=100 --clear-groups"

    def test_the_server_starts_as_the_unprivileged_user(self, entrypoint):
        run = entrypoint(STUB_UID="0")
        assert run.returncode == 0, run.stderr
        assert len(run.setpriv) == 1 and run.setpriv[0].startswith(f"{self.USER} -- ")
        assert run.server_started
        assert run.args == ["--host", "0.0.0.0", "--port", "8000"]

    def test_arguments_and_settings_survive_the_handover(self, entrypoint):
        run = entrypoint("--model", "tiny", STUB_UID="0", SYNCALONG_DEVICE="cpu")
        assert run.args[-4:] == ["--device", "cpu", "--model", "tiny"]

    def test_a_failed_handover_stops_the_container(self, entrypoint):
        # No CAP_SETUID, say (--cap-drop=ALL): never carry on as root instead.
        run = entrypoint(STUB_UID="0", STUB_SETPRIV="fail")
        assert run.returncode != 0
        assert not run.server_started

    def test_the_token_is_still_required(self, entrypoint):
        run = entrypoint(STUB_UID="0", SYNCALONG_TOKEN=None)
        assert run.returncode != 0
        assert not run.server_started

    def test_nothing_changes_when_not_started_as_root(self, entrypoint, tmp_path):
        state = tmp_path / "tailscale"
        state.mkdir()
        run = entrypoint(TAILSCALE_STATE_DIR=str(state))
        assert run.server_started and not run.setpriv and not run.root

    def test_the_server_gets_its_own_home_not_roots(self, entrypoint, tmp_path):
        # Docker starts a root container with HOME=/root.
        run = entrypoint(STUB_UID="0", HOME="/root")
        assert run.env["HOME"] == str(tmp_path / "cache")

    def test_tailscales_state_is_put_out_of_the_servers_reach_first(
        self, entrypoint, tmp_path
    ):
        # Unraid creates a mapped host folder for 99:100 — the server's user,
        # who could then swap the state of a service that runs as root.
        state = tmp_path / "tailscale"
        state.mkdir()
        run = entrypoint(STUB_UID="0", TAILSCALE_STATE_DIR=str(state))
        assert run.root == [f"chown 0:0 {state}", f"chmod 700 {state}", "setpriv"]
        assert run.server_started

    @pytest.mark.parametrize("state", [None, "", "/nonexistent/tailscale"])
    def test_without_a_state_directory_there_is_nothing_to_protect(
        self, entrypoint, state
    ):
        run = entrypoint(STUB_UID="0", TAILSCALE_STATE_DIR=state)
        assert run.root == ["setpriv"] and run.server_started

    def test_it_stops_when_the_state_cannot_be_protected(self, entrypoint, tmp_path):
        state = tmp_path / "tailscale"
        state.mkdir()
        run = entrypoint(
            STUB_UID="0", TAILSCALE_STATE_DIR=str(state), STUB_CHOWN="fail"
        )
        assert run.returncode != 0 and not run.server_started
        assert "setpriv" not in run.root
        assert str(state) in run.stderr

    @pytest.mark.parametrize(
        "folder_above",
        [
            "99:drwxr-xr-x",  # the server's own, like the model cache
            "0:drwxrwxr-x",  # writable by a group
            "0:drwxrwxrwx",  # … or by everyone
            "0:drwxrwxrwt",  # … even with the sticky bit
            "0:lrwxrwxrwx",  # a link, which may lead anywhere
        ],
    )
    def test_a_state_directory_the_server_could_swap_stops_the_container(
        self, entrypoint, tmp_path, folder_above
    ):
        # Someone set Unraid's "Tailscale State Directory" to a place inside
        # the model cache, say: making the directory itself root-only does
        # not help when the folder it is in belongs to the server's user.
        state = tmp_path / "tailscale"
        state.mkdir()
        run = entrypoint(
            STUB_UID="0", TAILSCALE_STATE_DIR=str(state), STUB_STAT=folder_above
        )
        assert run.returncode != 0 and not run.server_started
        assert not run.root
        assert str(state) in run.stderr and "/var/lib/syncalong-tailscale" in run.stderr

    def test_a_relative_state_directory_stops_the_container(self, entrypoint):
        run = entrypoint(STUB_UID="0", TAILSCALE_STATE_DIR="tailscale")
        assert run.returncode != 0 and not run.server_started
        assert not run.root

    def test_a_symbolic_link_in_its_place_stops_the_container(
        self, entrypoint, tmp_path
    ):
        # Nothing is changed through a link someone else may have planted.
        (tmp_path / "elsewhere").mkdir()
        state = tmp_path / "tailscale"
        state.symlink_to(tmp_path / "elsewhere")
        run = entrypoint(STUB_UID="0", TAILSCALE_STATE_DIR=str(state))
        assert run.returncode != 0 and not run.server_started
        assert not run.root
        assert "symbolic link" in run.stderr

    def test_another_command_is_not_run_as_root_either(self, entrypoint):
        # `docker run IMAGE sh`: nothing the entrypoint starts is root.
        # (`docker exec` and `--entrypoint` remain for a root shell.)
        run = entrypoint("echo", "hello", STUB_UID="0")
        assert run.stdout.strip() == "hello"
        assert len(run.setpriv) == 1 and run.setpriv[0].startswith(f"{self.USER} -- ")
        assert not run.server_started

    def test_it_is_the_user_who_owns_the_model_cache(self):
        dockerfile = (DOCKER / "Dockerfile").read_text(encoding="utf-8")
        owner = re.search(r"chown (\d+):(\d+) /cache\b", dockerfile)
        assert owner, "the Dockerfile gives /cache to the server's user"
        uid, gid = owner.groups()
        assert f"--reuid={uid} --regid={gid} --clear-groups" == self.USER
        assert self.USER in ENTRYPOINT.read_text()


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


class _HealthServer:
    """A stand-in for the server: answers 200 on /health, 404 elsewhere."""

    def __init__(self):
        self.paths: list[str] = []
        paths = self.paths

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                paths.append(self.path)
                self.send_response(200 if self.path == "/health" else 404)
                self.end_headers()

            def log_message(self, format, *args):
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = str(self._server.server_address[1])
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def health_server():
    server = _HealthServer()
    yield server
    server.close()


@pytest.fixture
def healthcheck(tmp_path):
    """Run docker/healthcheck.sh with a real python and stub id / setpriv."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (
        ("id", STUB_ID),
        ("setpriv", STUB_SETPRIV),
        ("python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n'),
    ):
        path = bin_dir / name
        path.write_text(body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "healthcheck.log"

    def run(cwd: Path | None = None, **env: str) -> _Run:
        completed = subprocess.run(
            ["/bin/sh", str(HEALTHCHECK)],
            env={"PATH": f"{bin_dir}:/usr/bin:/bin", "STUB_LOG": str(log), **env},
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return _Run(completed, log)

    return run


class TestHealthcheck:
    """Docker runs the health check as the container's user: root, by default.

    Like everything else the image starts, it must not stay root — it talks to
    the server, which is the part of the container that faces the network.
    """

    USER = TestEntrypointStartedAsRoot.USER

    def test_passes_when_the_server_answers_on_health(self, healthcheck, health_server):
        run = healthcheck(SYNCALONG_PORT=health_server.port)
        assert run.returncode == 0, run.stderr
        assert health_server.paths == ["/health"]

    def test_fails_when_nothing_answers(self, healthcheck):
        with socket.socket() as unused:
            unused.bind(("127.0.0.1", 0))
            port = str(unused.getsockname()[1])
        assert healthcheck(SYNCALONG_PORT=port).returncode != 0

    def test_asks_on_the_images_port_unless_told_otherwise(self):
        dockerfile = (DOCKER / "Dockerfile").read_text(encoding="utf-8")
        exposed = re.search(r"^EXPOSE (\d+)$", dockerfile, re.MULTILINE)
        assert exposed
        assert f"SYNCALONG_PORT', '{exposed.group(1)}'" in HEALTHCHECK.read_text()

    def test_started_as_root_it_asks_as_the_servers_user(
        self, healthcheck, health_server
    ):
        run = healthcheck(SYNCALONG_PORT=health_server.port, STUB_UID="0")
        assert run.returncode == 0, run.stderr
        assert len(run.setpriv) == 1 and run.setpriv[0].startswith(f"{self.USER} -- ")
        assert health_server.paths == ["/health"]

    def test_a_failed_handover_fails_the_check_and_asks_nothing(
        self, healthcheck, health_server
    ):
        run = healthcheck(
            SYNCALONG_PORT=health_server.port, STUB_UID="0", STUB_SETPRIV="fail"
        )
        assert run.returncode != 0
        assert health_server.paths == []

    def test_nothing_is_handed_over_when_not_root(self, healthcheck, health_server):
        # --user 99:100, or any other user: there is nothing to give up.
        run = healthcheck(SYNCALONG_PORT=health_server.port)
        assert run.returncode == 0 and not run.setpriv

    def test_python_takes_no_code_from_the_working_directory(
        self, healthcheck, health_server, tmp_path
    ):
        # `python -c` puts the working directory first on its module path; a
        # urllib.py planted there would otherwise run in the health check.
        planted = tmp_path / "workdir"
        planted.mkdir()
        (planted / "urllib.py").write_text("raise SystemExit('planted code ran')\n")
        run = healthcheck(cwd=planted, SYNCALONG_PORT=health_server.port)
        assert run.returncode == 0, run.stderr
        assert health_server.paths == ["/health"]


class TestEntrypointGpuCheck:
    def test_cpu_and_default_device_skip_the_check(self, entrypoint):
        assert not entrypoint().gpu_checked
        assert not entrypoint(SYNCALONG_DEVICE="cpu").gpu_checked

    @pytest.mark.parametrize("device", ["cuda", "cuda:0"])
    def test_cuda_is_checked_before_the_server_starts(self, entrypoint, device):
        run = entrypoint(SYNCALONG_DEVICE=device)
        assert run.gpu_checked and run.server_started
        assert run.args[-2:] == ["--device", device]

    def test_no_usable_gpu_stops_with_instructions(self, entrypoint):
        run = entrypoint(SYNCALONG_DEVICE="cuda", STUB_GPU="missing")
        assert run.returncode != 0
        assert not run.server_started
        for hint in (
            "--runtime=nvidia",
            "NVIDIA_VISIBLE_DEVICES",
            "SYNCALONG_DEVICE=cpu",
        ):
            assert hint in run.stderr


class TestEntrypointCacheCheck:
    @pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
    def test_unwritable_cache_stops_with_instructions(self, entrypoint, tmp_path):
        locked = tmp_path / "locked"
        locked.mkdir()
        locked.chmod(0o555)
        run = entrypoint(XDG_CACHE_HOME=str(locked))
        assert run.returncode != 0
        assert not run.server_started
        assert str(locked) in run.stderr and "not writable" in run.stderr


# ---------------------------------------------------------------------------
# Dockerfile and pinned dependencies
# ---------------------------------------------------------------------------


class TestDockerfile:
    TEXT = (DOCKER / "Dockerfile").read_text(encoding="utf-8")

    def test_built_on_debian_stable_python_3_13(self):
        assert re.search(r"^FROM python:3\.13-slim-trixie\b", self.TEXT, re.MULTILINE)

    def test_installs_the_requested_release_under_the_constraints(self):
        assert "ARG SYNCALONG_VERSION" in self.TEXT
        assert "constraints.txt" in self.TEXT
        assert "syncalong[server,vocal-separation]==${SYNCALONG_VERSION}" in self.TEXT

    def test_has_ffmpeg_a_port_a_cache_volume_and_a_healthcheck(self):
        assert re.search(r"apt-get install.*\bffmpeg\b", self.TEXT, re.DOTALL)
        assert re.search(r"^EXPOSE 8000$", self.TEXT, re.MULTILINE)
        assert re.search(r"^VOLUME \[?\"?/cache", self.TEXT, re.MULTILINE)
        assert "HEALTHCHECK" in self.TEXT and "/health" in HEALTHCHECK.read_text()

    def test_starts_as_root_and_leaves_the_handover_to_the_entrypoint(self):
        # Unraid's "Use Tailscale" hook takes the entrypoint's place and must
        # be root. It is with no USER here — and with no --user parameter to
        # remember: a container set up without one printed "No root
        # privileges!" and started without Tailscale. The entrypoint hands the
        # server over to 99:100 (TestEntrypointStartedAsRoot).
        assert not re.search(r"^USER\b", self.TEXT, re.MULTILINE)

    def test_the_health_check_is_the_script_that_gives_up_root(self):
        # Docker runs a health check as the container's user, which is root.
        assert re.search(
            r"^COPY --chmod=755 healthcheck\.sh /usr/local/bin/syncalong-healthcheck$",
            self.TEXT,
            re.MULTILINE,
        )
        assert re.search(
            r'^\s+CMD \["syncalong-healthcheck"\]$', self.TEXT, re.MULTILINE
        )

    def _env(self) -> dict[str, str]:
        """Every variable the Dockerfile's ENV instructions set."""
        pairs: dict[str, str] = {}
        joined = self.TEXT.replace("\\\n", " ")
        for line in re.findall(r"^ENV (.+)$", joined, re.MULTILINE):
            pairs.update(part.split("=", 1) for part in line.split())
        return pairs

    def test_the_user_has_a_name_although_it_has_no_passwd_entry(self):
        # uid 99 is not in the image's /etc/passwd, and neither is a uid given
        # with --user. PyTorch calls getpass.getuser() when Demucs saves its
        # stems; without one of these variables that raises "No username set
        # in the environment" and vocal separation fails with HTTP 500.
        env = self._env()
        assert env.get("LOGNAME"), "getpass.getuser() reads LOGNAME first"
        assert env.get("USER") == env["LOGNAME"]

    def test_unraids_tailscale_hook_is_told_where_to_keep_its_state(self):
        # The hook needs a persistent directory and only guesses /config and
        # /data, which this image does not have; finding none, it never starts
        # the server. TAILSCALE_STATE_DIR is the first place it looks.
        assert self._env().get("TAILSCALE_STATE_DIR") == TAILSCALE_STATE

    def test_tailscales_state_is_out_of_the_servers_reach(self):
        # Not in the cache volume, nor anywhere else uid 99 can write: the
        # service that loads it runs as root.
        assert not TAILSCALE_STATE.startswith("/cache")
        assert re.search(rf"chmod 700 {re.escape(TAILSCALE_STATE)}\b", self.TEXT)

    def test_root_is_not_given_a_home_the_server_can_write(self):
        # Unraid's Tailscale hook runs as root with the image's environment
        # (and reads ~/.wgetrc, for one). HOME and the cache location are set
        # by the entrypoint instead, after the handover to uid 99.
        env = self._env()
        assert "HOME" not in env and "XDG_CACHE_HOME" not in env

    def test_starts_through_the_entrypoint(self):
        assert re.search(r"^ENTRYPOINT \[.*entrypoint", self.TEXT, re.MULTILINE)


class TestConstraints:
    PINS = dict(
        re.findall(
            r"^([A-Za-z0-9_.-]+)==(\S+)",
            (DOCKER / "constraints.txt").read_text(),
            re.MULTILINE,
        )
    )

    def test_the_benchmarked_stack_is_pinned(self):
        for package in (
            "torch",
            "torchaudio",
            "torchcodec",
            "openai-whisper",
            "demucs",
            "numpy",
            "numba",
        ):
            assert package in self.PINS, f"{package} is not pinned"

    def test_syncalong_itself_is_not_pinned(self):
        # The image is built for whatever release SYNCALONG_VERSION names.
        assert "syncalong" not in self.PINS

    def test_inputs_and_lock_agree(self):
        wanted = re.findall(
            r"^([A-Za-z0-9_.-]+)==(\S+)$",
            (DOCKER / "requirements.in").read_text(),
            re.MULTILINE,
        )
        assert wanted
        for package, version in wanted:
            assert self.PINS[package] == version


# ---------------------------------------------------------------------------
# Publishing workflow
# ---------------------------------------------------------------------------


class TestWorkflow:
    TEXT = (ROOT / ".github" / "workflows" / "docker.yml").read_text(encoding="utf-8")
    RELEASE = (ROOT / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )

    def test_publishes_the_documented_image(self):
        assert "ghcr.io/${{ github.repository_owner }}/syncalong-server" in self.TEXT
        assert IMAGE == "ghcr.io/wickeddoc/syncalong-server"

    def test_builds_the_docker_directory_for_a_named_version(self):
        assert '--build-arg "SYNCALONG_VERSION=$VERSION"' in self.TEXT
        assert re.search(r'"\$@" docker$', self.TEXT, re.MULTILINE)

    def test_smoke_test_runs_before_anything_is_published(self):
        assert self.TEXT.index("docker/smoke-test.sh") < self.TEXT.index("docker push")

    def test_smoke_test_starts_the_image_as_root_and_as_the_servers_user(self):
        # As root is the image's default, and the server must not stay root;
        # --user 99:100 is for whoever wants no root in the container at all.
        smoke_test = (DOCKER / "smoke-test.sh").read_text(encoding="utf-8")
        assert "--user 99:100" in smoke_test and "--user 0:0" not in smoke_test
        assert "/proc/1/status" in smoke_test and "Uid: 99 99 99 99" in smoke_test
        # Docker lists the primary group among the supplementary ones for a
        # user given with --user (the first build that ran this check failed
        # on exactly that); after the handover from root there are none. Both
        # are "no extra groups".
        assert '"$user Groups:" | "$user Groups: 100"' in smoke_test
        # … and Tailscale's state directory must be root's alone.
        assert TAILSCALE_STATE in smoke_test and "0:0 700" in smoke_test
        # … and the image's own health check must pass, either way.
        assert 'docker exec "$container" syncalong-healthcheck' in smoke_test

    def test_pull_requests_never_publish(self):
        publish = self.TEXT[self.TEXT.index("- name: Publish") :]
        assert "github.event_name != 'pull_request'" in publish

    def test_only_the_default_branch_and_release_tags_publish(self):
        # A manual run from a feature branch builds and tests, nothing more.
        publish = self.TEXT[self.TEXT.index("- name: Publish") :]
        condition = publish[publish.index("if:") : publish.index("env:")]
        assert "github.event.repository.default_branch" in condition
        assert "startsWith(github.ref, 'refs/tags/v')" in condition

    def test_only_first_party_actions_run_next_to_the_registry_token(self):
        used = re.findall(r"^\s*-?\s*uses:\s*(\S+)", self.TEXT, re.MULTILINE)
        assert used and all(action.startswith("actions/") for action in used), used

    def test_inputs_reach_scripts_through_the_environment_only(self):
        # No ${{ ... }} expression inside a run: block (script injection).
        for block in re.findall(r"run: \|\n((?:\s{10,}.*\n|\n)+)", self.TEXT):
            assert "${{" not in block, block

    def test_release_workflow_builds_the_image_after_pypi(self):
        job = self.RELEASE[self.RELEASE.index("  docker-image:") :]
        job = job[: job.index("  github-release:")]
        assert "needs: publish-pypi" in job
        assert "uses: ./.github/workflows/docker.yml" in job
        assert "packages: write" in job


# ---------------------------------------------------------------------------
# Unraid template (Community Applications)
# ---------------------------------------------------------------------------

RAW = "https://raw.githubusercontent.com/wickeddoc/syncalong/master/"

# Top-level categories and sub-categories the Community Applications feed uses.
CATEGORIES = {
    "AI:", "Backup:", "Cloud:", "Crypto:", "Downloaders:", "Drivers:",
    "GameServers:", "HomeAutomation:", "Productivity:", "Security:", "Other:",
    "MediaApp:Books", "MediaApp:Music", "MediaApp:Photos", "MediaApp:Video",
    "MediaApp:Other", "MediaServer:Books", "MediaServer:Music",
    "MediaServer:Photos", "MediaServer:Video", "MediaServer:Other",
    "Network:DNS", "Network:FTP", "Network:Management", "Network:Messenger",
    "Network:Proxy", "Network:Voip", "Network:VPN", "Network:Privacy",
    "Network:Web", "Network:Other", "Tools:System", "Tools:Utilities",
}  # fmt: skip


def _local(url: str) -> Path:
    """Map a raw.githubusercontent.com URL of this repository to its file."""
    assert url.startswith(RAW), url
    return ROOT / url[len(RAW) :]


class TestUnraidTemplate:
    PATH = ROOT / "unraid" / "syncalong-server.xml"
    TREE = ET.parse(PATH).getroot()
    CONFIGS = {c.get("Target"): c for c in TREE.findall("Config")}

    def _text(self, tag: str) -> str:
        return (self.TREE.findtext(tag) or "").strip()

    def test_is_a_version_2_container_template(self):
        assert self.TREE.tag == "Container" and self.TREE.get("version") == "2"

    def test_points_at_the_published_image(self):
        assert self._text("Repository") == f"{IMAGE}:latest"
        assert self._text("Registry").endswith("/pkgs/container/syncalong-server")

    def test_store_metadata_is_complete(self):
        # What Community Applications requires or strongly recommends.
        assert self._text("Name") == "syncalong-server"
        assert self._text("Support").startswith("https://")
        assert self._text("Project") == "https://github.com/wickeddoc/syncalong"
        assert len(self._text("Overview")) > 150
        assert self._text("License") == "MIT"

    def test_template_url_is_the_raw_url_of_this_file(self):
        assert _local(self._text("TemplateURL")) == self.PATH

    def test_icon_is_a_png_in_this_repository(self):
        icon = _local(self._text("Icon"))
        assert icon.suffix == ".png" and icon.read_bytes().startswith(b"\x89PNG")

    def test_categories_are_ones_the_store_knows(self):
        tokens = self._text("Category").split()
        assert tokens and set(tokens) <= CATEGORIES

    def test_needs_no_user_parameter_for_the_tailscale_switch(self):
        # Unraid's "Use Tailscale" hook must be root when the container
        # starts. The image starts as root by itself (TestDockerfile) and the
        # entrypoint hands the server over to 99:100; a --user here could
        # only break the switch ("No root privileges!").
        assert self._text("ExtraParams") == "--runtime=nvidia"
        assert self._text("Privileged") == "false"

    def test_gpu_is_requested_the_way_the_nvidia_plugin_documents(self):
        assert "--runtime=nvidia" in self._text("ExtraParams").split()
        assert self._text("Privileged") == "false"
        gpus = self.CONFIGS["NVIDIA_VISIBLE_DEVICES"]
        assert gpus.get("Type") == "Variable" and gpus.text == "all"
        assert self.CONFIGS["NVIDIA_DRIVER_CAPABILITIES"].text == "compute,utility"
        assert "Nvidia Driver plugin" in self._text("Requires")

    def test_port_matches_the_image_and_the_webui_link(self):
        port = self.CONFIGS["8000"]
        assert port.get("Type") == "Port" and port.get("Mode") == "tcp"
        # The store drops templates whose WebUI port is not a declared port.
        assert self._text("WebUI") == "http://[IP]:[PORT:8000]/health"

    def test_model_cache_lives_on_the_appdata_share(self):
        cache = self.CONFIGS["/cache"]
        assert cache.get("Type") == "Path" and cache.get("Mode") == "rw"
        assert cache.get("Default") == "/mnt/user/appdata/syncalong-server"

    def test_tailscale_state_has_a_folder_of_its_own(self):
        state = self.CONFIGS[TAILSCALE_STATE]
        assert state.get("Type") == "Path" and state.get("Mode") == "rw"
        host = state.get("Default")
        assert host == state.text == "/mnt/user/appdata/syncalong-server-tailscale"
        # Not inside the model cache's folder: the server's user owns that
        # one and could replace anything in it.
        cache = self.CONFIGS["/cache"].get("Default")
        assert not f"{host}/".startswith(f"{cache}/")

    def test_token_is_required_and_masked(self):
        token = self.CONFIGS["SYNCALONG_TOKEN"]
        assert token.get("Required") == "true" and token.get("Mask") == "true"
        assert not (token.text or "").strip() and not token.get("Default")

    def test_gpu_is_mandatory_by_default(self):
        # "cuda" makes the container fail loudly without a GPU.
        assert self.CONFIGS["SYNCALONG_DEVICE"].text == "cuda"

    def test_dropdown_values_are_among_their_options(self):
        for config in self.CONFIGS.values():
            options = (config.get("Default") or "").split("|")
            if len(options) > 1:
                assert config.text in options, config.get("Name")

    def test_every_setting_is_one_the_container_understands(self):
        entrypoint = ENTRYPOINT.read_text()
        for target in self.CONFIGS:
            if target.startswith("SYNCALONG_"):
                assert target in entrypoint, f"{target} is not handled by the image"

    def test_every_config_is_fully_described(self):
        for config in self.CONFIGS.values():
            for attribute in ("Name", "Target", "Description", "Type", "Display"):
                assert config.get(attribute), (config.get("Target"), attribute)
            assert config.get("Type") in {"Path", "Port", "Variable", "Label", "Device"}
            assert config.get("Display") in {
                "always",
                "always-hide",
                "advanced",
                "advanced-hide",
            }

    def test_nothing_install_specific_or_forbidden(self):
        present = {child.tag for child in self.TREE}
        forbidden = {
            "DateInstalled", "MyIP", "MyMAC", "CPUset", "Memory", "PostArgs",
            "ExtraNetworks", "DonateText", "DonateLink",
        }  # fmt: skip
        assert not present & forbidden
        # Chaining commands after the run command gets a repository blacklisted.
        assert not re.search(r"[;&|`$]", self._text("ExtraParams"))


class TestCommunityApplicationsProfile:
    TREE = ET.parse(ROOT / "ca_profile.xml").getroot()

    def test_profile_is_present_and_not_empty(self):
        assert self.TREE.tag == "CommunityApplications"
        assert len((self.TREE.findtext("Profile") or "").strip()) > 60

    def test_links_resolve_to_this_repository(self):
        assert _local(self.TREE.findtext("Icon").strip()).is_file()
        assert (
            self.TREE.findtext("WebPage").strip()
            == "https://github.com/wickeddoc/syncalong"
        )

    def test_repository_meets_the_store_requirements(self):
        assert (ROOT / "LICENSE").is_file()  # an OSI licence at the root
        # The store expects one XML per app next to the profile. Hidden
        # folders (editor settings) and build output are not in the repository.
        skipped = {"site", "build", "dist"}
        templates = [
            path
            for path in ROOT.rglob("*.xml")
            if not any(
                part.startswith(".") or part in skipped
                for part in path.relative_to(ROOT).parts
            )
        ]
        assert sorted(p.name for p in templates) == [
            "ca_profile.xml",
            "syncalong-server.xml",
        ]


class TestImageDocumentation:
    DOCS = (ROOT / "docs" / "docker.md").read_text(encoding="utf-8")

    def test_documents_every_setting_of_the_image(self):
        for name in re.findall(r"SYNCALONG_[A-Z_]+", ENTRYPOINT.read_text()):
            assert name in self.DOCS, f"{name} is not documented"

    def test_tells_unraid_users_where_the_template_goes(self):
        assert f"{RAW}unraid/syncalong-server.xml" in self.DOCS
        assert "/boot/config/plugins/dockerMan/templates-user/" in self.DOCS

    def test_explains_tailscale_on_unraid(self):
        # Including the message Unraid prints when the container is not
        # started as root, and how to have no root in the container at all.
        for needed in ("Use Tailscale", "No root privileges", "--user 99:100"):
            assert needed in self.DOCS, needed
        # Nothing tells anyone to start the container as root by hand any more.
        assert "--user 0:0" not in self.DOCS
        # … and where Tailscale's state lives, in the container and on Unraid.
        assert TAILSCALE_STATE in self.DOCS
        assert "/mnt/user/appdata/syncalong-server-tailscale" in self.DOCS

    def test_explains_the_entrypoints_refusal_of_a_reachable_state_directory(self):
        entrypoint = ENTRYPOINT.read_text(encoding="utf-8")
        assert "is not root's alone" in entrypoint
        assert "is not root's alone" in self.DOCS
