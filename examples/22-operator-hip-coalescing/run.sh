#!/usr/bin/env bash
set -euo pipefail
CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$CASE_DIR/../.." && pwd)"
source "$ROOT/examples/common.sh"
BUILD_DIR="$(gpu_model_detect_build_dir "$ROOT")"
OUT_DIR="$(gpu_model_detect_results_dir "$ROOT" "$CASE_DIR")/cycle"
mkdir -p "$OUT_DIR"
gpu_model_require_cmd hipcc
gpu_model_ensure_targets "$BUILD_DIR" gpu_model_hip_ld_preload
SO_PATH="$BUILD_DIR/libgpu_model_hip_ld_preload.so"

echo "[22] Compiling bs=64..."
gpu_model_compile_hip_source "$ROOT" "$CASE_DIR/bs64.hip" -o "$OUT_DIR/bs64.out"
echo "[22] Compiling bs=256..."
gpu_model_compile_hip_source "$ROOT" "$CASE_DIR/bs256.hip" -o "$OUT_DIR/bs256.out"

echo "[22] Running bs=64..."
GPU_MODEL_EXECUTION_MODE=cycle GPU_MODEL_FUNCTIONAL_MODE=st \
  LD_PRELOAD="$SO_PATH" "$OUT_DIR/bs64.out" > "$OUT_DIR/stdout_bs64.txt" 2>&1 || true
echo "[22] Running bs=256..."
GPU_MODEL_EXECUTION_MODE=cycle GPU_MODEL_FUNCTIONAL_MODE=st \
  LD_PRELOAD="$SO_PATH" "$OUT_DIR/bs256.out" > "$OUT_DIR/stdout_bs256.txt" 2>&1 || true

gpu_model_assert_mode_success "$OUT_DIR" "vecadd bs=64 ok" "stdout_bs64.txt"
gpu_model_assert_mode_success "$OUT_DIR" "vecadd bs=256 ok" "stdout_bs256.txt"
echo "[22-operator-hip-coalescing] ok"
