#!/bin/sh
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
CXX="$(xcrun --find clang++ 2>/dev/null || command -v clang++ || true)"

if [ -z "$CXX" ]; then
  echo "clang++ not found. Run: xcode-select --install" >&2
  exit 1
fi

mkdir -p "$ROOT/build"
"$CXX" -std=c++17 -O3 -DNDEBUG -march=native "$ROOT/src/main.cpp" -o "$ROOT/build/n_series"
echo "Built: $ROOT/build/n_series"
