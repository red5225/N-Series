#!/bin/sh
set -eu
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"
sh scripts/build.sh
./build/nseries self-test
python3 -m unittest discover -s tests -v
