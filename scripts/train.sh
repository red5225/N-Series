#!/bin/sh
set -eu
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
CORPUS="${1:-$ROOT/data/sample.txt}"
EPOCHS="${2:-20}"
LR="${3:-0.03}"
"$ROOT/build/n_series" train "$CORPUS" "$EPOCHS" "$LR"
