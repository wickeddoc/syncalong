#!/bin/sh
# Health check of the syncalong server image: /health must answer.
#
# /health is the one endpoint that needs no token. Docker runs a health check
# as the container's user, which is root unless --user says otherwise — and
# like the entrypoint, this has no use for root: it switches to uid 99 /
# gid 100 before it asks the server anything. If that fails, so does the check.
set -eu

if [ "$(id -u)" = 0 ]; then
    exec setpriv --reuid=99 --regid=100 --clear-groups -- "$0" "$@"
fi

# -I: take no code from the working directory or the environment.
exec python -I -c "
import os, urllib.request

port = os.environ.get('SYNCALONG_PORT', '8000')
urllib.request.urlopen('http://127.0.0.1:' + port + '/health', timeout=4)
"
