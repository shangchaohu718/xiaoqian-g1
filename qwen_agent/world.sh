#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
exec /usr/bin/python3 -E -s "$PWD/world.py" "$@"
