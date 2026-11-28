#!/usr/bin/env bash
set -euo pipefail

CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$CASE_DIR/../.." && pwd)"
source "$ROOT/examples/common.sh"

if [[ "${GPU_MODEL_EXAMPLE_BACKEND:-}" == "xcore" ]] || ! command -v hipcc >/dev/null 2>&1; then
  exec "$ROOT/examples/common/run_xcore_case.sh" atomic_reduction "$CASE_DIR"
fi

BUILD_DIR="$(gpu_model_detect_build_dir "$ROOT")"
OUT_DIR="$(gpu_model_detect_results_dir "$ROOT" "$CASE_DIR")"
mkdir -p "$OUT_DIR"

gpu_model_require_cmd hipcc
gpu_model_ensure_targets "$BUILD_DIR" gpu_model_hip_ld_preload

SO_PATH="$BUILD_DIR/libgpu_model_hip_ld_preload.so"
SRC="$CASE_DIR/atomic_reduction.hip"
EXE="$OUT_DIR/atomic_reduction.out"

gpu_model_compile_hip_source "$ROOT" "$SRC" -o "$EXE"

for mode in mt; do
  mode_dir="$(gpu_model_mode_dir "$OUT_DIR" "$mode")"
  gpu_model_run_interposed_mode "$SO_PATH" "$EXE" "$mode_dir" "$mode"
  gpu_model_assert_mode_success "$mode_dir" "atomic_reduction value=257 expected=257"
done
