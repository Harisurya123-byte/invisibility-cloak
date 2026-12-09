#!/bin/sh
# Create the venv on first run, then launch the cloak.
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3.12 -m venv .venv || python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
fi
exec .venv/bin/python invisibility_cloak.py "$@"
