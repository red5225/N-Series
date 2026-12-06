#!/bin/sh
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
CORPUS="${1:-$ROOT/data/sample.txt}"
EPOCHS="${2:-20}"
LR="${3:-0.03}"
OUT="$HOME/Documents/N-Series-Training/models"

case "$CORPUS" in
  /*) ;;
  *) CORPUS="$(pwd)/$CORPUS" ;;
esac

if [ ! -f "$CORPUS" ]; then
  echo "Corpus file not found: $CORPUS" >&2
  exit 1
fi
if [ ! -x "$ROOT/build/n_series" ]; then
  echo "Trainer not built. Run: sh scripts/build.sh" >&2
  exit 1
fi

mkdir -p "$OUT"
cd "$OUT"
echo "Training outputs: $OUT"
"$ROOT/build/n_series" train "$CORPUS" "$EPOCHS" "$LR"
