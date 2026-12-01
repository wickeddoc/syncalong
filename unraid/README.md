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
