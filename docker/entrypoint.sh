#!/bin/sh
# Entrypoint of the syncalong server image.
#
# Starts `syncalong-serve`, configured through environment variables so the
# container can be set up from a form (Unraid, Portainer, compose) without
# touching its command line:
#
#   SYNCALONG_TOKEN             shared secret clients must send (read by the
#                               server itself; never printed here). Required:
#                               the container listens on every interface, so
#                               it refuses to start open unless
#   SYNCALONG_ALLOW_UNAUTHENTICATED=true says that is intended
#   SYNCALONG_MODEL             Whisper model (default: the server's, medium)
#   SYNCALONG_DEVICE            cuda | cpu (default: cuda if a GPU is visible)
#   SYNCALONG_VOCAL_SEPARATION  false to refuse Demucs requests (default: true)
#   SYNCALONG_HOST / _PORT      bind address and port (default: 0.0.0.0:8000)
#
# Arguments given to the container are passed on to syncalong-serve and win
# over the environment; a first argument that is not an option is run as a
# command instead (`docker run IMAGE sh`).
#
# Started as root (--user 0:0), it switches to uid 99 / gid 100 before it does
# anything else.
set -eu

# The image runs as 99:100, but a container can be started as root. Unraid's
# Tailscale integration needs that: its hook installs and starts Tailscale as
# root and then runs this script, still as root. Nothing here has any use for
# root, so hand over to the image's user and start again from the top: every
# check below, the server, and a command run in its place all get that user.
# If the handover fails the container stops — it never carries on as root.
if [ "$(id -u)" = 0 ]; then
    exec setpriv --reuid=99 --regid=100 --clear-groups -- "$0" "$@"
fi

if [ "$#" -gt 0 ] && [ "${1#-}" = "$1" ]; then
    exec "$@"
fi

# Fail closed: this image binds to every interface, and "anyone who can reach
# the port can use the GPU" must be a decision, never an oversight.
#
# The check looks at the environment only, on purpose. It does not try to
# read --token or --host out of the arguments: the server's own parser decides
# what those mean (the last one wins, options can be abbreviated, values can
# be empty), and a second, slightly different reading here would be a way
# round the check. That is sound because no argument can take the token away:
# syncalong-serve falls back to SYNCALONG_TOKEN whenever --token is empty.
# For the same reason a loopback bind address is no exemption — an argument
# could move the server to another address afterwards.
case "$(printf '%s' "${SYNCALONG_ALLOW_UNAUTHENTICATED:-}" | tr '[:upper:]' '[:lower:]')" in
true | 1 | yes | on) allow_open=true ;;
*) allow_open=false ;;
esac
if [ -z "${SYNCALONG_TOKEN:-}" ] && [ "$allow_open" = false ]; then
    cat >&2 <<EOF
ERROR: SYNCALONG_TOKEN is not set, so anyone who can reach this container's
port could use the server and its GPU.
  - Set the SYNCALONG_TOKEN environment variable to a long random secret;
    clients send the same value. Generate one with: openssl rand -hex 32
  - To run without a token on purpose, set SYNCALONG_ALLOW_UNAUTHENTICATED=true.
EOF
    exit 1
fi

# Model weights are downloaded on first use; without a writable cache every
# start would fail half-way through a large download.
cache_dir="${XDG_CACHE_HOME:-/cache}"
if ! [ -w "$cache_dir" ]; then
    cat >&2 <<EOF
ERROR: the model cache directory $cache_dir is not writable by this container
(running as uid $(id -u), gid $(id -g)).
  - Give the mounted folder to that user: chown -R $(id -u):$(id -g) <host folder>
  - or run the container as the folder's owner: --user <uid>:<gid>
EOF
    exit 1
fi

device="${SYNCALONG_DEVICE:-}"
case "$device" in
cuda*)
    # Asking for the GPU and not getting it would otherwise end in a long
    # PyTorch traceback; say what is wrong and how to fix it instead.
    if ! python -c '
import sys
import torch

if not torch.cuda.is_available():
    sys.exit("torch.cuda.is_available() is False (PyTorch %s)" % torch.__version__)
props = torch.cuda.get_device_properties(0)
print("GPU: %s, %.0f GB" % (props.name, props.total_memory / 2**30), file=sys.stderr)
'; then
        cat >&2 <<EOF
ERROR: SYNCALONG_DEVICE=$device, but no NVIDIA GPU is usable inside this container.
  - Start the container with the NVIDIA runtime: --runtime=nvidia
    (Unraid: "Extra Parameters"; plain Docker also accepts --gpus all).
  - Set NVIDIA_VISIBLE_DEVICES to "all" or to the GPU's UUID.
  - The host needs NVIDIA driver 580 or newer: this image's PyTorch is built
    for CUDA 13.
To run on the CPU instead (slow), set SYNCALONG_DEVICE=cpu.
EOF
        exit 1
    fi
    ;;
esac

set -- --host "${SYNCALONG_HOST:-0.0.0.0}" --port "${SYNCALONG_PORT:-8000}" \
    ${SYNCALONG_MODEL:+--model "$SYNCALONG_MODEL"} \
    ${device:+--device "$device"} \
    "$@"

case "$(printf '%s' "${SYNCALONG_VOCAL_SEPARATION:-true}" | tr '[:upper:]' '[:lower:]')" in
false | 0 | no | off) set -- "$@" --no-vocal-separation ;;
esac

exec syncalong-serve "$@"
