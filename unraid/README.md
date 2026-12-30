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

## Why the template starts the container as root

*Extra Parameters* contain `--user 0:0` for one reason: Unraid's **Use
Tailscale** switch. Unraid swaps the image's entrypoint for its own hook
(`/usr/local/share/docker/tailscale_container_hook` on the server), which
installs and starts Tailscale and then runs the image's entrypoint. The hook
refuses to work unless it is root ("ERROR: No root privileges!") and carries
on without Tailscale.

The image is built for that: started as root, its entrypoint switches to
uid 99 / gid 100 before it runs anything and stops the container if it
cannot, so the server is never root. The hook also needs a persistent
directory for Tailscale's login; the image names one
(`TAILSCALE_STATE_DIR=/cache/.tailscale_state`), because the hook only guesses
`/config` and `/data`.

Removing `--user 0:0` is safe — the container then never has root at all — but
the Tailscale switch stops working.

What this does not change: with the switch on, Tailscale's service runs as
root inside the container, and its state directory sits in a folder the
server's user can write. That is how Unraid's integration works for every
container (its default is `/config/.tailscale_state`), not something this
image adds.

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
