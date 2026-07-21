#!/usr/bin/env bash
# Wave32 vs Wave64 comparison demo
# Runs the same kernel profiles against RDNA (wave32) and GCN/CDNA (wave64) configs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

BUILD_DIR="${GPU_MODEL_BUILD_DIR:-}"
if [[ -z "$BUILD_DIR" ]]; then
  if [[ -d "$REPO_ROOT/build-ninja" ]]; then
    BUILD_DIR="$REPO_ROOT/build-ninja"
  elif [[ -d "$REPO_ROOT/build" ]]; then
    BUILD_DIR="$REPO_ROOT/build"
  else
    echo "Error: no build directory found. Build first:" >&2
    echo "  cmake --preset dev-fast && cmake --build --preset dev-fast" >&2
    exit 1
  fi
fi

DEMO="$BUILD_DIR/gpu_model_wave32_vs_wave64_demo"
if [[ ! -x "$DEMO" ]]; then
  echo "Error: $DEMO not found. Build first:" >&2
  echo "  cmake --build --preset dev-fast --target gpu_model_wave32_vs_wave64_demo" >&2
  exit 1
fi

cd "$REPO_ROOT"

echo "=== Wave32 vs Wave64 Occupancy Comparison (text) ==="
"$DEMO"

echo ""
echo "=== Wave32 vs Wave64 Occupancy Comparison (JSON) ==="
"$DEMO" --json
