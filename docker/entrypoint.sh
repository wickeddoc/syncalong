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
# The container starts as root; this script switches to uid 99 / gid 100
# before it does anything else. Started as another user (--user), it stays
# that user.
set -eu

# The image starts as root because Unraid's Tailscale integration needs that:
# its hook takes this script's place, installs and starts Tailscale as root
# and then runs this script, still as root. Nothing here has any use for
# root, so hand over to the server's user and start again from the top: every
# check below, the server, and a command run in its place all get that user.
# If the handover fails the container stops — it never carries on as root.
if [ "$(id -u)" = 0 ]; then
    # Tailscale's service keeps running as root, so its state must be out of
    # the server's reach — and Unraid creates a mapped host folder for 99:100,
    # the very user the server runs as, who could otherwise swap the state a
    # root service loads on the next start. Make it root-only before anything
    # runs as that user. Nothing is changed through a symbolic link.
    state="${TAILSCALE_STATE_DIR:-}"
    case "$state" in
    "" | /*) ;;
    *)
        echo "ERROR: the Tailscale state directory '$state' is not an absolute path; not starting." >&2
        exit 1
        ;;
    esac
    if [ -n "$state" ] && [ -L "$state" ]; then
        echo "ERROR: the Tailscale state directory $state is a symbolic link; not starting." >&2
        exit 1
    fi
    if [ -n "$state" ] && [ -d "$state" ]; then
        # Root-only is worth nothing inside a folder someone else may change:
        # they could move the directory away and put their own in its place.
        # So every folder above it, up to /, must be root's and writable by
        # root alone (which a symbolic link is not).
        above="$state"
        while [ "$above" != / ]; do
            above="$(dirname "$above")"
            case "$(stat -c '%u:%A' "$above")" in
            0:d????-??-?) ;;
            *)
                cat >&2 <<EOF
ERROR: the Tailscale state directory $state is inside $above, which
is not root's alone — the server's user could swap what Tailscale, which runs
as root, loads. The model cache is such a place.
  - Use the image's own location, /var/lib/syncalong-tailscale: clear
    "Tailscale State Directory" in the container's Tailscale settings, and map
    a host folder to that path to keep the login across updates.
EOF
                exit 1
                ;;
            esac
        done
        if ! { chown 0:0 "$state" && chmod 700 "$state"; }; then
            cat >&2 <<EOF
ERROR: cannot make the Tailscale state directory $state accessible to root
only, so the server could change what Tailscale, which runs as root, loads.
  - Keep that folder on a file system that stores owners and permissions.
EOF
            exit 1
        fi
    fi
    exec setpriv --reuid=99 --regid=100 --clear-groups -- "$0" "$@"
fi

# Model weights, and whatever else libraries keep per user, go to the cache
# volume. This is set here and not in the image's environment on purpose:
# Unraid's Tailscale hook runs before this script, as root, and root must not
# take its home (~/.wgetrc and the like) from a folder the server's user can
# write.
: "${XDG_CACHE_HOME:=/cache}"
HOME="$XDG_CACHE_HOME"
export XDG_CACHE_HOME HOME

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
cache_dir="$XDG_CACHE_HOME"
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
