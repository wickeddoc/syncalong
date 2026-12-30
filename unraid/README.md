# Unraid template

`syncalong-server.xml` is the Unraid template for the server container image
(`ghcr.io/wickeddoc/syncalong-server`, built from [`docker/`](../docker)), and
`syncalong.png` / `syncalong.svg` its icon. How to *use* the template is in the
[Docker & Unraid guide](https://syncalong.readthedocs.io/en/latest/docker/#unraid).
This file is for maintainers.

## Keeping it correct

`tests/test_docker.py` checks the template against the image: every
`SYNCALONG_*` setting must be one the entrypoint understands, the port and
cache path must match the Dockerfile, the token must be required and masked,
and the store's formal rules below must hold. Change the template and the
image together.

## Why the container starts as root

The image has no `USER` instruction, so a container starts as root, for one
reason: Unraid's **Use Tailscale** switch. Unraid swaps the image's entrypoint
for its own hook (`/usr/local/share/docker/tailscale_container_hook` on the
server), which installs and starts Tailscale and then runs the image's
entrypoint. The hook refuses to work unless it is root ("ERROR: No root
privileges!") and carries on without Tailscale.

The image is built for that: its entrypoint switches to uid 99 / gid 100
before it runs anything and stops the container if it cannot, so the server
is never root. The image's health check, which Docker also runs as root, does
the same. The hook also needs a persistent directory for Tailscale's login;
the image names one (`TAILSCALE_STATE_DIR=/var/lib/syncalong-tailscale`),
because the hook only guesses `/config` and `/data`.

Root is the image's default rather than a `--user 0:0` in the template's
*Extra Parameters* (which is how it was first done) because a parameter can be
missing: Unraid keeps its own copy of the settings of an installed container,
and one set up without the parameter printed "No root privileges!" however
often the image was updated. For the same reason the template must not carry
a `--user` parameter. Adding `--user 99:100` there is safe — the container
then never has root at all — but the Tailscale switch stops working.

### Keeping root's side away from the server's user

With the switch on, Tailscale's service keeps running as root inside the
container, next to a server that runs as uid 99. Whatever root reads must
therefore be out of uid 99's reach, or a compromised server could make itself
root on the next start. Three things see to that; keep them when changing the
image or the template:

- **The state directory is not in the model cache.** uid 99 owns `/cache` and
  could replace anything in it. That also rules out a host folder *inside*
  `appdata/syncalong-server`; the template uses the sibling
  `appdata/syncalong-server-tailscale`.
- **The entrypoint makes the state directory root-only** (`chown 0:0`,
  `chmod 700`) while it is still root. It has to: Unraid creates a mapped host
  folder for 99:100. It refuses to do that through a symbolic link.
- **The entrypoint refuses a state directory in the wrong place.** Unraid's
  *Tailscale State Directory* setting overrides the image's location; if every
  folder above the directory is not root's and writable by root alone, the
  container stops with instructions instead of starting.
- **`HOME` and `XDG_CACHE_HOME` are set by the entrypoint after the handover,
  not by `ENV` in the Dockerfile.** The hook runs as root with the image's
  environment, and tools it uses read files from `$HOME` (`wget` reads
  `~/.wgetrc`).

What remains is Unraid's own design: with the switch on, a root service runs
in the same container as the server.

## Publishing to Community Applications

The store takes submissions through <https://ca.unraid.net/submit> (sign in
with an Unraid account, enter this repository's URL, run *Validate and Scan*,
then submit for review). What it asks of the repository is already in place:

- the repository is public and has an OSI-approved `LICENSE` at its root;
- `ca_profile.xml` at the root describes the maintainer;
- the template has `Support`/`Project` links, a `TemplateURL` that is the raw
  URL of the file itself, an icon, and a WebUI link whose port is a declared
  port;
- nothing in the template runs extra commands or needs privileged mode.

Before submitting:

1. **Publish the image and make it public.** Run the *Docker image* workflow
   (Actions tab) for the current release, then check the package's visibility
   on GitHub (your profile → Packages → syncalong-server → Package settings):
   Unraid can only pull it without credentials if it is **Public**.
2. **Try the template on a real Unraid server** with the Nvidia Driver plugin,
   as described in the guide, including a transcription from a client.
3. **Turn on two-factor authentication** for the GitHub account; the store's
   policies require it of maintainers.

## Who can publish the image

The workflow publishes only from the default branch or a `v*` tag, so starting
it by hand from a feature branch cannot replace a released image. That guards
against accidents, not against someone with write access to the repository:
they could change the workflow itself. If the project ever gains collaborators,
protect the default branch and the `v*` tags, and consider moving the registry
credential into a protected GitHub environment.

Things that get a template removed later: renaming or transferring the
repository (the `TemplateURL` breaks), or moving this file without updating
its `TemplateURL`.
