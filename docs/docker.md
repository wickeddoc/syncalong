# Docker & Unraid

The **server** half of syncalong — Whisper, plus Demucs for vocal separation —
is available as a container image for machines with an NVIDIA GPU:

```
ghcr.io/wickeddoc/syncalong-server
```

It contains everything the server needs (Python 3.13 on Debian stable, PyTorch
with its CUDA libraries, ffmpeg, Demucs) and nothing of the client: lyrics
parsing and alignment stay on the machine that runs `syncalong --server …`.
See [Remote transcription](remote.md) for how the two halves work together.

## Requirements

- **An NVIDIA GPU from the GTX 16 / RTX 20 series or newer.** The image's
  PyTorch is built for CUDA 13, which no longer supports older cards
  (GTX 10 series and earlier).
- **NVIDIA driver 580 or newer** on the host, and the NVIDIA container runtime
  (on Unraid: the *Nvidia-Driver* plugin).
- **Disk:** the image is about 3 GB to download (PyTorch and its CUDA
  libraries make up nearly all of it) and several GB more once unpacked; the
  default models add 1.6 GB.
- VRAM: about 5 GB for the default `medium` model, 10 GB for `large`.

The image also runs without a GPU (`SYNCALONG_DEVICE=cpu`), but then it is
only useful with small models.

## Quick start

```bash
export SYNCALONG_TOKEN="$(openssl rand -hex 32)"   # generate once, keep it

docker run -d --name syncalong --restart unless-stopped \
    --gpus all \
    -p 8000:8000 \
    -e SYNCALONG_TOKEN \
    -e SYNCALONG_DEVICE=cuda \
    -v syncalong-cache:/cache \
    ghcr.io/wickeddoc/syncalong-server:latest
```

The first start downloads the Whisper model into `/cache` (1.5 GB for
`medium`), so give it a few minutes; `docker logs -f syncalong` shows the
progress and ends with `Serving on http://0.0.0.0:8000 …`. Then, from any
machine with the thin client (`pip install syncalong`):

```bash
export SYNCALONG_TOKEN="…the same value…"
syncalong song.txt song.mp3 --server http://gpu-box:8000 > song.lrc
```

A ready-made [`compose.yaml`](https://github.com/wickeddoc/syncalong/blob/master/docker/compose.yaml)
with the same settings is in the repository.

## Configuration

Everything is set through environment variables:

| Variable | Meaning | Default |
| --- | --- | --- |
| `SYNCALONG_TOKEN` | Shared secret that clients must send. **Required:** the container refuses to start unless this variable is set (a `--token` argument alone does not count). See [Auth & exposure](remote.md#auth-exposure). | none |
| `SYNCALONG_ALLOW_UNAUTHENTICATED` | `true` lets the container start without a token, open to anyone who can reach the port. Only for a network you fully trust. | `false` |
| `SYNCALONG_MODEL` | Whisper model: `medium`, `small`, `turbo`, `large-v2`, … See [Choosing a model](cli.md#choosing-a-model). | `medium` |
| `SYNCALONG_DEVICE` | `cuda` or `cpu`. With `cuda` the container refuses to start when no GPU is usable, and says why. | `cuda` if a GPU is visible, else `cpu` |
| `SYNCALONG_VOCAL_SEPARATION` | `false` makes the server reject requests for vocal separation (Demucs). | `true` |
| `SYNCALONG_PORT` | Port the server listens on inside the container. | `8000` |
| `SYNCALONG_HOST` | Address it binds to inside the container. | `0.0.0.0` |

Anything after the image name is passed to `syncalong-serve` and overrides the
environment, e.g. `docker run … ghcr.io/wickeddoc/syncalong-server --model small`.

| Path in the container | Purpose |
| --- | --- |
| `/cache` | Downloaded model weights. Mount a volume or a host folder here, or every new container downloads them again. |
| `/var/lib/syncalong-tailscale` | Only with [Unraid's Tailscale integration](#tailscale): Tailscale's login. Readable by root only. |

The server runs as uid 99 / gid 100 — `nobody:users`, the owner of Unraid's
appdata share. If you mount a host folder on `/cache`, it must be writable by
that user (or start the container with `--user <uid>:<gid>` of the folder's
owner); the container checks this at start-up and tells you if it is not.

The container itself starts as root and switches to that user before it runs
anything — the server, the health check, a command you run in the server's
place — and stops if it cannot. It starts as root because
[Unraid's Tailscale integration](#tailscale) has to set itself up as root.
If you do not use that and want a container that never has root at all, start
it with `--user 99:100`.

## Unraid

The repository ships an Unraid template for the image, with the GPU settings
filled in, a masked field for the access token, and the model cache on the
appdata share.

**Before you start:** install the **Nvidia Driver** plugin from the Apps tab
and pick a driver of version 580 or newer (the current production branch is).
The GPU can be shared with other containers such as Plex or Jellyfin; the
default model uses about 5 GB of VRAM.

**Install the template.** Until the app is listed in Community Applications,
add the template by hand. In the Unraid terminal:

```bash
wget -O /boot/config/plugins/dockerMan/templates-user/syncalong-server.xml \
    https://raw.githubusercontent.com/wickeddoc/syncalong/master/unraid/syncalong-server.xml
```

Then open **Docker → Add Container**, choose **syncalong-server** under
*User templates* in the *Template* drop-down, fill in the settings and press
**Apply**.

| Setting | What to enter |
| --- | --- |
| **Access token** | A long random secret; clients must send the same value. Generate one in the Unraid terminal with `openssl rand -hex 32`. |
| **Whisper model** | `medium` unless you have a reason; see [Choosing a model](cli.md#choosing-a-model). |
| **NVIDIA GPUs** | `all`, or the UUID of one card (shown under *Settings → Nvidia Driver*) if the server has several. |
| **API port** | The port clients connect to; `8000` unless it is taken. |
| **Model cache** | Leave it on the appdata share. Unraid creates the folder with the owner the container expects. |

The template adds `--runtime=nvidia` under *Extra Parameters*, which gives the
container the GPU; leave it there. Under *advanced view* you can also switch
vocal separation off or run on the CPU.

**First start.** The container downloads the Whisper model (1.5 GB for
`medium`) before it starts serving. Its log shows the progress, a line naming
the GPU it found, and finally `Serving on http://0.0.0.0:8000 …`. The WebUI
link in the Docker tab opens the health check, which answers
`{"status":"ok","model":"medium"}` once the server is up.

**Use it** from any machine with the thin client (`pip install syncalong`):

```bash
export SYNCALONG_TOKEN="…the access token…"
syncalong song.txt song.mp3 --server http://tower:8000 > song.lrc
```

If the container stops right after starting, its log says why — most often
the GPU is not visible to it, which the
[troubleshooting](#troubleshooting) section covers.

### Tailscale

Unraid 7 can put a container on your tailnet by itself: switch on **Use
Tailscale** in the container's settings and apply. Unraid then installs and
starts Tailscale inside the container each time it is created, before the
server starts. On the first start the container's log shows a link to sign the
new machine in to your tailnet, and the server starts once you have done that.
Clients reach it under the container's Tailscale name or address,
`--server http://<tailscale-name>:8000`, and still need the access token.

Two things make that work, and the template and image take care of both:

- **The container starts as root**, because Unraid sets Tailscale up as root.
  The image does that by itself; nothing has to be added under *Extra
  Parameters*. The server does not stay root: it switches to `nobody:users`
  before it starts. Only Tailscale's own service keeps running as root inside
  the container.
- **Tailscale's login is kept in a folder of its own**, so the machine stays
  signed in across updates: `/var/lib/syncalong-tailscale` in the container,
  `/mnt/user/appdata/syncalong-server-tailscale` on the server (*Tailscale
  state*, advanced view). It is deliberately not inside the model cache, and
  the container makes it readable by root only: Tailscale's service runs as
  root, and the server must not be able to change what it loads. Deleting that
  folder signs the machine out.

A container installed before this was added needs the current image
(**Apply** with an update, or *Check for Updates* in the Docker tab) and, to
stay signed in across updates, the folder for Tailscale's login: in advanced
view, *Add another Path, Port, Variable, Label or Device* → a **Path** with
container path `/var/lib/syncalong-tailscale` and host path
`/mnt/user/appdata/syncalong-server-tailscale`. Without the path the switch
still works, but the machine has to be signed in again whenever the container
is updated.

## Checking a deployment

`GET /health` needs no token and reports the loaded model:

```bash
curl http://gpu-box:8000/health
# {"status":"ok","model":"medium"}
```

The repository's [`docker/smoke-test.sh`](https://github.com/wickeddoc/syncalong/blob/master/docker/smoke-test.sh)
runs a full end-to-end check against a running server — health, that the token
is enforced, a transcription, and a transcription with vocal separation:

```bash
SMOKE_URL=http://gpu-box:8000 SMOKE_TOKEN="$SYNCALONG_TOKEN" docker/smoke-test.sh
```

## Troubleshooting

### "no NVIDIA GPU is usable inside this container"

The container was told to use the GPU (`SYNCALONG_DEVICE=cuda`) but cannot see
one. It needs three things: the NVIDIA runtime (`--runtime=nvidia` or
`--gpus all`), `NVIDIA_VISIBLE_DEVICES` set to `all` or to the GPU's UUID, and
a host driver of version 580 or newer — `nvidia-smi` on the host shows the
version.

### "the model cache directory /cache is not writable"

The folder mounted on `/cache` belongs to another user. Hand it to
uid 99 / gid 100 (`chown -R 99:100 <folder>`), or run the container as the
folder's owner with `--user`.

### "ERROR: No root privileges!" (Unraid, with Use Tailscale switched on)

Unraid's Tailscale set-up runs as root, and the container was not started as
root, so it carried on without Tailscale. Either the container still runs an
image from before the image started as root — update it — or it is started
with a `--user` parameter: remove that from *Extra Parameters* (advanced
view) and apply. See [Tailscale](#tailscale). The server itself still runs as
`nobody:users`.

### "the Tailscale state directory … is inside …, which is not root's alone"

Tailscale's service runs as root inside the container, so the folder with its
login must be somewhere the server's user cannot reach — which rules out the
model cache and anything else that user owns. The container stops rather than
run that way. Clear *Tailscale State Directory* in the container's Tailscale
settings (advanced view) so that the image's own location,
`/var/lib/syncalong-tailscale`, is used, and map a host folder to that path as
described under [Tailscale](#tailscale).

### "Unhealthy" or unreachable right after the first start

It is still downloading the model. Watch the log; the health check allows ten
minutes for the first start.

### Transcription works but is slow

Look for the `GPU: …` line the container prints at start-up. If it is missing,
the server is running on the CPU: set `SYNCALONG_DEVICE=cuda`, so that a
missing GPU becomes an error instead of a silent fallback.

## Versions and updates

Image tags follow syncalong's releases: `2.1.0` is exactly that release, `2.1`
moves with its patch releases, and `latest` is the newest release. The
dependencies inside are pinned (`docker/constraints.txt`) to the versions the
[accuracy benchmarks](benchmarks.md#accuracy) were measured with, so a rebuild
of the same tag does not change behaviour.

## Building the image yourself

```bash
docker build --build-arg SYNCALONG_VERSION=2.1.0 -t syncalong-server docker/
docker/smoke-test.sh syncalong-server     # optional: end-to-end check on the CPU
```

`SYNCALONG_VERSION` names the released version to install from PyPI. To change
the pinned dependencies — a newer PyTorch, say — edit `docker/requirements.in`
and regenerate `docker/constraints.txt` with the command in that file's header.
