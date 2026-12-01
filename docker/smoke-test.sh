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

if [ -z "$url" ]; then
    [ "$#" -eq 1 ] || fail "usage: $0 IMAGE   (or set SMOKE_URL to test a running server)"
    port="${SMOKE_PORT:-18000}"
    url="http://127.0.0.1:$port"
    container="syncalong-smoke-$$"
    echo "Starting $1 on the CPU with the tiny model …"
    docker run -d --name "$container" -p "127.0.0.1:$port:8000" \
        -e SYNCALONG_TOKEN="$token" \
        -e SYNCALONG_MODEL=tiny \
        -e SYNCALONG_DEVICE=cpu \
        "$1" >/dev/null
fi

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

echo "Waiting for $url/health (the first start downloads the model) …"
tries=0
until curl -fsS -m 5 "$url/health" >"$workdir/health.json" 2>/dev/null; do
    tries=$((tries + 1))
    [ "$tries" -lt 120 ] || fail "the server did not answer on /health within 6 minutes"
    if [ -n "$container" ] && [ "$(docker inspect -f '{{.State.Running}}' "$container")" != true ]; then
        fail "the container stopped during start-up"
    fi
    sleep 3
done
echo "  health: $(cat "$workdir/health.json")"

status() {
    # status METHOD-ARGS… → prints the HTTP status code of a curl request
    curl -sS -m 600 -o "$workdir/body.json" -w '%{http_code}' "$@"
}

code=$(status -F "audio=@$workdir/tone.wav" "$url/transcribe")
[ "$code" = 401 ] || fail "a request without the token got HTTP $code, expected 401"
echo "  without token: 401"

code=$(status -H "Authorization: Bearer wrong-$token" -F "audio=@$workdir/tone.wav" "$url/transcribe")
[ "$code" = 401 ] || fail "a request with a wrong token got HTTP $code, expected 401"
echo "  wrong token: 401"

check_transcript() {
    python3 - "$workdir/body.json" <<'EOF'
import json, sys

body = json.load(open(sys.argv[1]))
assert isinstance(body["words"], list), body
assert "model" in body and "language" in body, body
print("    model=%s language=%s words=%d" % (body["model"], body["language"], len(body["words"])))
EOF
}

code=$(status -H "Authorization: Bearer $token" -F "audio=@$workdir/tone.wav" "$url/transcribe")
[ "$code" = 200 ] || fail "transcription got HTTP $code: $(cat "$workdir/body.json")"
echo "  transcription: 200"
check_transcript

code=$(status -H "Authorization: Bearer $token" -F "audio=@$workdir/tone.wav" \
    -F separate_vocals=true "$url/transcribe")
[ "$code" = 200 ] || fail "transcription with vocal separation got HTTP $code: $(cat "$workdir/body.json")"
echo "  transcription with vocal separation: 200"
check_transcript

echo "OK: $url passed the smoke test."
