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

for kind in memory compute; do
  echo "[23] Compiling $kind..."
  gpu_model_compile_hip_source "$ROOT" "$CASE_DIR/${kind}.hip" -o "$OUT_DIR/${kind}.out"
  echo "[23] Running $kind..."
  GPU_MODEL_EXECUTION_MODE=cycle GPU_MODEL_FUNCTIONAL_MODE=st \
    LD_PRELOAD="$SO_PATH" "$OUT_DIR/${kind}.out" > "$OUT_DIR/stdout_${kind}.txt" 2>&1 || true
done

gpu_model_assert_mode_success "$OUT_DIR" "memory-bound ok" "stdout_memory.txt"
gpu_model_assert_mode_success "$OUT_DIR" "compute-bound ok" "stdout_compute.txt"
echo "[23-operator-hip-tiling] ok"
