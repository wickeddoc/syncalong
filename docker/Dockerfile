# syncalong transcription server (Whisper + optional Demucs) for NVIDIA GPUs.
#
#   docker build --build-arg SYNCALONG_VERSION=2.1.0 -t syncalong-server docker/
#   docker run --rm --gpus all -p 8000:8000 \
#       -e SYNCALONG_TOKEN=change-me -v syncalong-cache:/cache syncalong-server
#
# The image installs a *released* syncalong from PyPI, so one Dockerfile can
# build an image for any version. No nvidia/cuda base image is needed: the
# PyTorch wheels bundle the CUDA libraries, and the NVIDIA container runtime
# on the host supplies the driver.

# Debian stable with its Python: the project's reference platform.
FROM python:3.13-slim-trixie

ARG SYNCALONG_VERSION

LABEL org.opencontainers.image.title="syncalong server" \
      org.opencontainers.image.description="Whisper transcription server for syncalong clients: aligns lyrics to audio on a GPU box." \
      org.opencontainers.image.source="https://github.com/wickeddoc/syncalong" \
      org.opencontainers.image.documentation="https://syncalong.readthedocs.io/en/latest/docker/" \
      org.opencontainers.image.licenses="MIT"

# ffmpeg decodes the uploaded audio (Whisper) and writes Demucs' stems
# (torchcodec links against its shared libraries).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# docker/constraints.txt pins the dependency versions the accuracy benchmarks
# were measured with, so rebuilding a release never changes what is inside.
COPY constraints.txt /tmp/constraints.txt
RUN test -n "${SYNCALONG_VERSION}" \
        || { echo "pass --build-arg SYNCALONG_VERSION=<release>, e.g. 2.1.0" >&2; exit 1; } \
    && pip install --no-cache-dir --disable-pip-version-check \
        --constraint /tmp/constraints.txt \
        "syncalong[server,vocal-separation]==${SYNCALONG_VERSION}" \
    && rm /tmp/constraints.txt

COPY --chmod=755 entrypoint.sh /usr/local/bin/syncalong-entrypoint
COPY --chmod=755 healthcheck.sh /usr/local/bin/syncalong-healthcheck

# Model weights (Whisper: 1.5 GB for `medium`; Demucs: 80 MB) are downloaded on
# first use into /cache — mount a volume there or they are fetched again for
# every new container. The entrypoint points HOME and XDG_CACHE_HOME there; it
# is not done with ENV here, because Unraid's Tailscale hook runs first, as
# root, and root must not take its home from a folder the server's user can
# write.
#
# The server runs as uid 99 / gid 100: nobody:users on Unraid, the owner of its
# appdata share. Use --user to run as someone else.
#
# Neither that uid nor one given with --user has an entry in /etc/passwd, so
# the user's name comes from the environment instead: PyTorch asks for it
# (getpass.getuser()) when Demucs saves its stems, and fails without one.
ENV NUMBA_CACHE_DIR=/tmp/numba-cache \
    LOGNAME=syncalong \
    USER=syncalong \
    PYTHONUNBUFFERED=1

# For Unraid's "Use Tailscale" switch, whose hook runs before the entrypoint,
# as root. The hook keeps Tailscale's login in a persistent directory and only
# guesses /config and /data, which this image does not have. Tailscale's
# service stays root, so the directory is root's alone and
# deliberately not in the cache volume; map a host folder here to keep the
# login across updates. Nothing else reads this variable.
ENV TAILSCALE_STATE_DIR=/var/lib/syncalong-tailscale

# What nvidia/cuda base images set: with --runtime=nvidia and neither variable,
# the NVIDIA runtime behaves like the plain one and exposes no GPU.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
RUN mkdir -p /cache /var/lib/syncalong-tailscale \
    && chown 99:100 /cache \
    && chmod 700 /var/lib/syncalong-tailscale
VOLUME ["/cache"]

# There is deliberately no USER instruction: the container starts as root and
# the entrypoint hands over to 99:100 as its first step, before it starts the
# server or anything else (and stops the container if it cannot). Starting as
# root is what Unraid's "Use Tailscale" switch needs — its hook takes the
# entrypoint's place and installs Tailscale as root — without anyone having to
# remember a --user parameter. `--user 99:100` gives a container that never
# has root at all.

EXPOSE 8000

# The first start downloads the model before the server listens, hence the
# long start period. Docker runs the check as root; the script gives that up
# before it asks the server, like the entrypoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10m --retries=3 \
    CMD ["syncalong-healthcheck"]

ENTRYPOINT ["syncalong-entrypoint"]
