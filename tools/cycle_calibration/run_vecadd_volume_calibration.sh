#!/usr/bin/env bash
# Build and run the vecadd size/block-count calibration matrix on C500 and in
# the cycle model, then report percentage differences.
#
# The same timed device ELF is used for both sides: the host bench binary is
# compiled with mxcc, its embedded device ELF is extracted, and the model runs
# that ELF with matching launches.
#
#   MACA_VISIBLE_DEVICES=0 ./run_vecadd_volume_calibration.sh [label]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$ROOT/tools/cycle_calibration"
LABEL="${1:-$(date +%Y-%m-%d)-c500}"
OUT="$HERE/results/$LABEL"
BUILD="$HERE/build"

if ! command -v mxcc >/dev/null 2>&1 || \
   [[ -z "${MACA_PATH:-}" ]] || [[ -z "${CUDA_PATH:-}" ]]; then
  echo "[vecadd-volume] mxcc/MACA_PATH/CUDA_PATH unavailable; skipping" >&2
  exit 0
fi

BUILD_DIR="${GPU_MODEL_BUILD_DIR:-}"
if [[ -z "$BUILD_DIR" ]]; then
  for candidate in "$ROOT/build-ninja" "$ROOT/build"; do
    if [[ -f "$candidate/libgpu_model.so" ]]; then
      BUILD_DIR="$candidate"
      break
    fi
  done
fi
if [[ -z "$BUILD_DIR" || ! -f "$BUILD_DIR/libgpu_model.so" ]]; then
  echo "[vecadd-volume] libgpu_model.so not found; build the project first" >&2
  exit 1
fi

mkdir -p "$OUT" "$BUILD"
echo "[vecadd-volume] build hardware bench"
mxcc -O2 -offload-arch=xcore1000 \
  -I"$ROOT/examples/common" -I"$CUDA_PATH/include" \
  -L"$MACA_PATH/lib" -lruntime_cu \
  "$HERE/vecadd_volume_bench.cu" -o "$BUILD/vecadd_volume_bench"

echo "[vecadd-volume] extract the timed device ELF"
"$MACA_PATH/mxgpu_llvm/bin/mxobjdump-open" --extract-elf \
  "$BUILD/vecadd_volume_bench" >/dev/null
cp "$BUILD/vecadd_volume_bench.0.out" "$OUT/vecadd_volume.device.elf"

echo "[vecadd-volume] run C500 matrix"
MACA_VISIBLE_DEVICES="${MACA_VISIBLE_DEVICES:-0}" \
  "$BUILD/vecadd_volume_bench" > "$OUT/vecadd_volume_hw.csv"

echo "[vecadd-volume] build and run the model matrix"
g++ -std=c++20 -O1 -I"$ROOT/src" "$HERE/vecadd_volume_model.cpp" \
  -L"$BUILD_DIR" -lgpu_model -Wl,-rpath,"$BUILD_DIR" \
  -o "$BUILD/vecadd_volume_model"
"$BUILD/vecadd_volume_model" "$OUT/vecadd_volume.device.elf" \
  > "$OUT/vecadd_volume_model.csv"

echo "[vecadd-volume] compare"
python3 "$HERE/compare_vecadd_volume.py" "$OUT"

echo "[vecadd-volume] artifacts under $OUT"
