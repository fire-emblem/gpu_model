#!/usr/bin/env bash
# Build and run the C500 clock64 cycle-model calibration matrix.
#
# Requires mxcc, MACA_PATH and CUDA_PATH (the same toolchain used by the
# examples). Artifacts land in tools/cycle_calibration/results/<label>/.
#
#   MACA_VISIBLE_DEVICES=0 ./run_calibration.sh 2026-11-29-c500-gpu0
#
# An idle GPU matters: run-to-run clock noise is small on an idle card but
# large when another process shares the device.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$ROOT/tools/cycle_calibration"
LABEL="${1:-$(date +%Y-%m-%d)-c500}"
OUT="$HERE/results/$LABEL"
BUILD="$HERE/build"

if ! command -v mxcc >/dev/null 2>&1 || \
   [[ -z "${MACA_PATH:-}" ]] || [[ -z "${CUDA_PATH:-}" ]]; then
  echo "[cycle-calibration] mxcc/MACA_PATH/CUDA_PATH unavailable; skipping" >&2
  exit 0
fi

mkdir -p "$OUT" "$BUILD"
echo "[cycle-calibration] build microbench"
mxcc -O2 -offload-arch=xcore1000 \
  -I"$ROOT/examples/common" -I"$CUDA_PATH/include" \
  -L"$MACA_PATH/lib" -lruntime_cu \
  "$HERE/microbench.cu" -o "$BUILD/microbench"

echo "[cycle-calibration] build issue-cadence bench (inline asm)"
mxcc -O2 -offload-arch=xcore1000 \
  -I"$ROOT/examples/common" -I"$CUDA_PATH/include" \
  -I"$MACA_PATH/include/common" \
  -L"$MACA_PATH/lib" -lruntime_cu \
  "$HERE/issue_cadence_bench.cu" -o "$BUILD/issue_cadence_bench"

echo "[cycle-calibration] build memory-class and trace drivers"
mxcc -O2 -offload-arch=xcore1000 \
  -I"$ROOT/examples/common" -I"$CUDA_PATH/include" \
  -L"$MACA_PATH/lib" -lruntime_cu \
  "$HERE/mem_class_bench.cu" -o "$BUILD/mem_class_bench"
mxcc -O2 -offload-arch=xcore1000 \
  -I"$ROOT/examples/common" -I"$CUDA_PATH/include" \
  -L"$MACA_PATH/lib" -lruntime_cu \
  "$HERE/trace_mem_driver.cu" -o "$BUILD/trace_mem_driver"
mxcc -O2 -offload-arch=xcore1000 \
  -I"$ROOT/examples/common" -I"$CUDA_PATH/include" \
  -L"$MACA_PATH/lib" -lruntime_cu \
  "$HERE/class_share_bench.cu" -o "$BUILD/class_share_bench"

for mode in dep ind waves wavesreg share scalar mix alu lds bank gvm coalesce store barrier launch; do
  echo "[cycle-calibration] run $mode"
  MACA_VISIBLE_DEVICES="${MACA_VISIBLE_DEVICES:-0}" \
    "$BUILD/microbench" "$mode" | tee "$OUT/$mode.csv"
done

# Per-class issue cadence / dependent-chain sweeps (inline asm, fixed order).
for mode in valu sfu mma; do
  echo "[cycle-calibration] run issue-cadence $mode"
  MACA_VISIBLE_DEVICES="${MACA_VISIBLE_DEVICES:-0}" \
    "$BUILD/issue_cadence_bench" "$mode" | tee "$OUT/$mode.csv"
done

# LDS/GVM issue cadence and dependent intervals without loop-control bias.
for mode in ldsmem gvmmem ldumem; do
  echo "[cycle-calibration] run memory-class $mode"
  MACA_VISIBLE_DEVICES="${MACA_VISIBLE_DEVICES:-0}" \
    "$BUILD/mem_class_bench" "$mode" | tee "$OUT/$mode.csv"
done

# Per-class wave sharing (1/2/3/4 waves per PEU).
for mode in fma exp mma lds; do
  echo "[cycle-calibration] run class-sharing $mode"
  MACA_VISIBLE_DEVICES="${MACA_VISIBLE_DEVICES:-0}" \
    "$BUILD/class_share_bench" "$mode" 32 | tee "$OUT/classshare_$mode.csv"
done

echo "[cycle-calibration] results under $OUT"
