#!/bin/sh
set -eu
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p build
CC_BIN="${CC:-clang}"
CXX_BIN="${CXX:-clang++}"
CFLAGS="${CFLAGS:--O2 -std=c11 -Wall -Wextra -Wpedantic}"
CXXFLAGS="${CXXFLAGS:--O2 -std=c++17 -Wall -Wextra -Wpedantic}"
"$CC_BIN" $CFLAGS -Iinclude -c engine/c/memory.c -o build/memory.o
"$CXX_BIN" $CXXFLAGS -Iinclude -c engine/cpp/tensor.cpp -o build/tensor.o
"$CXX_BIN" $CXXFLAGS -Iinclude -c engine/cpp/attention.cpp -o build/attention.o
"$CXX_BIN" $CXXFLAGS -Iinclude -c src/main.cpp -o build/main.o
"$CXX_BIN" $CXXFLAGS build/memory.o build/tensor.o build/attention.o build/main.o -o build/nseries
echo "Built $ROOT/build/nseries"
