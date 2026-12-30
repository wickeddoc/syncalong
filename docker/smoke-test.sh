#!/bin/sh
# End-to-end check of a syncalong server image, on the CPU.
#
#   docker/smoke-test.sh ghcr.io/wickeddoc/syncalong-server:2.1.0
#
# Starts the image with the smallest Whisper model, waits for it to come up,
# and checks what a deployment relies on: the health endpoint, that the token
# is enforced, a transcription, and a transcription with vocal separation
# (the path that exercises Demucs, torchcodec and ffmpeg together).
#
# The image is started twice: the way it starts by default — as root, which
# Unraid's Tailscale integration needs — and as the server's own user
# (--user 99:100), for a container that never has root. Either way the server
# must end up running as uid 99 / gid 100, with its model cache in /cache,
# Tailscale's state directory out of its reach and a passing health check.
#
# It needs no GPU, so CI runs it before publishing an image. To run the same
# checks against a server that is already running — a GPU deployment, say —
# set SMOKE_URL and SMOKE_TOKEN instead of passing an image:
#
#   SMOKE_URL=http://tower:8000 SMOKE_TOKEN=… docker/smoke-test.sh
set -eu

url="${SMOKE_URL:-}"
token="${SMOKE_TOKEN:-smoke-test-token}"
container=""
workdir="$(mktemp -d)"

cleanup() {
    status=$?
    if [ -n "$container" ]; then
        if [ "$status" -ne 0 ]; then
            echo "--- container log ---" >&2
            docker logs "$container" >&2 2>&1 || true
        fi
        docker rm -f "$container" >/dev/null 2>&1 || true
    fi
    rm -rf "$workdir"
    exit "$status"
}
trap cleanup EXIT INT TERM

fail() {
    echo "FAIL: $*" >&2
    exit 1
}

# Three seconds of a 440 Hz tone: enough to drive the whole pipeline. There is
# no speech in it, so the transcript is expected to be empty or nearly so.
python3 - "$workdir/tone.wav" <<'EOF'
import math, struct, sys, wave

rate = 16000
with wave.open(sys.argv[1], "wb") as out:
    out.setnchannels(1)
    out.setsampwidth(2)
    out.setframerate(rate)
    frames = (int(8000 * math.sin(2 * math.pi * 440 * n / rate)) for n in range(rate * 3))
    out.writeframes(b"".join(struct.pack("<h", f) for f in frames))
EOF

status() {
    # status METHOD-ARGS… → prints the HTTP status code of a curl request
    curl -sS -m 600 -o "$workdir/body.json" -w '%{http_code}' "$@"
}

check_transcript() {
    python3 - "$workdir/body.json" <<'EOF'
import json, sys

body = json.load(open(sys.argv[1]))
assert isinstance(body["words"], list), body
assert "model" in body and "language" in body, body
print("    model=%s language=%s words=%d" % (body["model"], body["language"], len(body["words"])))
EOF
}

check_server() {
    # check_server URL → health, token enforcement, transcription, separation
    echo "Waiting for $1/health (the first start downloads the model) …"
    tries=0
    until curl -fsS -m 5 "$1/health" >"$workdir/health.json" 2>/dev/null; do
        tries=$((tries + 1))
        [ "$tries" -lt 120 ] || fail "the server did not answer on /health within 6 minutes"
        if [ -n "$container" ] && [ "$(docker inspect -f '{{.State.Running}}' "$container")" != true ]; then
            fail "the container stopped during start-up"
        fi
        sleep 3
    done
    echo "  health: $(cat "$workdir/health.json")"

    code=$(status -F "audio=@$workdir/tone.wav" "$1/transcribe")
    [ "$code" = 401 ] || fail "a request without the token got HTTP $code, expected 401"
    echo "  without token: 401"

    code=$(status -H "Authorization: Bearer wrong-$token" -F "audio=@$workdir/tone.wav" "$1/transcribe")
    [ "$code" = 401 ] || fail "a request with a wrong token got HTTP $code, expected 401"
    echo "  wrong token: 401"

    code=$(status -H "Authorization: Bearer $token" -F "audio=@$workdir/tone.wav" "$1/transcribe")
    [ "$code" = 200 ] || fail "transcription got HTTP $code: $(cat "$workdir/body.json")"
    echo "  transcription: 200"
    check_transcript

    code=$(status -H "Authorization: Bearer $token" -F "audio=@$workdir/tone.wav" \
        -F separate_vocals=true "$1/transcribe")
    [ "$code" = 200 ] || fail "transcription with vocal separation got HTTP $code: $(cat "$workdir/body.json")"
    echo "  transcription with vocal separation: 200"
    check_transcript
}

check_container() {
    # The server is the container's process 1; whoever started the container,
    # it must be the image's unprivileged user by now.
    ids="$(docker exec "$container" grep -E '^(Uid|Gid|Groups):' /proc/1/status |
        tr -s '[:space:]' ' ' | sed 's/ $//')"
    # No group besides its own: Docker lists gid 100 among the supplementary
    # groups for a user given with --user, and after the handover from root
    # the list is empty.
    user="Uid: 99 99 99 99 Gid: 100 100 100 100"
    case "$ids" in
    "$user Groups:" | "$user Groups: 100") ;;
    *) fail "the server does not run as uid 99 / gid 100 without extra groups: $ids" ;;
    esac
    echo "  server process: uid 99, gid 100"

    # Its home is the cache volume, so that is where the model must be.
    docker exec "$container" test -s /cache/whisper/tiny.pt ||
        fail "the model was not downloaded into /cache"
    echo "  model cache: /cache"

    # Tailscale's state (Unraid's integration, a service running as root)
    # must be out of that user's reach.
    state="$(docker exec "$container" stat -c '%u:%g %a' /var/lib/syncalong-tailscale)"
    [ "$state" = "0:0 700" ] ||
        fail "/var/lib/syncalong-tailscale is not root's alone (owner and mode: $state)"
    echo "  Tailscale state directory: root only"

    # What Docker runs every 30 seconds, as the container's user.
    docker exec "$container" syncalong-healthcheck ||
        fail "the image's health check fails although the server answers"
    echo "  health check: passes"
}

if [ -n "$url" ]; then
    check_server "$url"
    echo "OK: $url passed the smoke test."
    exit 0
fi

[ "$#" -eq 1 ] || fail "usage: $0 IMAGE   (or set SMOKE_URL to test a running server)"
port="${SMOKE_PORT:-18000}"

for start in default user; do
    case "$start" in
    default) user_option="" how="the way it starts by default (as root)" ;;
    user) user_option="--user 99:100" how="as the server's user (--user 99:100)" ;;
    esac
    container="syncalong-smoke-$$-$start"
    echo "Starting $1 on the CPU with the tiny model, $how …"
    # $user_option is deliberately unquoted: it is empty or two words.
    # shellcheck disable=SC2086
    docker run -d --name "$container" -p "127.0.0.1:$port:8000" $user_option \
        -e SYNCALONG_TOKEN="$token" \
        -e SYNCALONG_MODEL=tiny \
        -e SYNCALONG_DEVICE=cpu \
        "$1" >/dev/null
    check_server "http://127.0.0.1:$port"
    check_container
    docker rm -f "$container" >/dev/null
    container=""
done

echo "OK: $1 passed the smoke test."
