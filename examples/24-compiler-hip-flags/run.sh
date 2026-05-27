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
SRC="$CASE_DIR/vecadd.hip"

echo "[24] Compiling with -O0..."
gpu_model_compile_hip_source "$ROOT" "$SRC" -O0 -o "$OUT_DIR/vecadd_O0.out"
echo "[24] Compiling with -O3..."
gpu_model_compile_hip_source "$ROOT" "$SRC" -O3 -o "$OUT_DIR/vecadd_O3.out"

echo "[24] Running -O0..."
GPU_MODEL_EXECUTION_MODE=cycle GPU_MODEL_FUNCTIONAL_MODE=st \
  LD_PRELOAD="$SO_PATH" "$OUT_DIR/vecadd_O0.out" > "$OUT_DIR/stdout_O0.txt" 2>&1 || true

echo "[24] Running -O3..."
GPU_MODEL_EXECUTION_MODE=cycle GPU_MODEL_FUNCTIONAL_MODE=st \
  LD_PRELOAD="$SO_PATH" "$OUT_DIR/vecadd_O3.out" > "$OUT_DIR/stdout_O3.txt" 2>&1 || true

gpu_model_assert_mode_success "$OUT_DIR" "vecadd validation ok" "stdout_O0.txt"
gpu_model_assert_mode_success "$OUT_DIR" "vecadd validation ok" "stdout_O3.txt"

echo "[24] Comparing cycle results..."
for f in O0 O3; do
  echo "--- $f ---"
  grep -E "gpu_tot_sim_cycle|gpu_tot_sim_insn|gpu_tot_ipc" "$OUT_DIR/trace_${f}.txt" 2>/dev/null | head -3 || \
    grep -E "total_cycles|inst_count|ipc" "$OUT_DIR/stdout_${f}.txt" 2>/dev/null | head -3 || \
    echo "(check artifacts)"
done
echo "[24-compiler-hip-flags] ok"
