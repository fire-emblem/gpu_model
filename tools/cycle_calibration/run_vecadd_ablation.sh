#!/usr/bin/env bash
# Root-cause ablation for the vecadd cycle gap (model side only).
#
# Requires build/vecadd_volume_model (built by
# run_vecadd_volume_calibration.sh) and the device ELF. Runs the model with
# flat-latency and GVM coalescing/bandwidth overrides at grid=1/104/208,
# n=262144 and writes results/<label>/vecadd_ablation.csv.
#
#   ./run_vecadd_ablation.sh [label] [device-elf]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$ROOT/tools/cycle_calibration"
LABEL="${1:-$(date +%Y-%m-%d)-c500}"
ELF="${2:-$ROOT/tests/fixtures/xcore1000/vecadd_volume.device.elf}"
OUT="$HERE/results/$LABEL"
BIN="$HERE/build/vecadd_volume_model"
if [[ ! -x "$BIN" ]]; then
  echo "[vecadd-ablation] build/vecadd_volume_model missing; run run_vecadd_volume_calibration.sh first" >&2
  exit 1
fi
mkdir -p "$OUT"
OUTFILE="$OUT/vecadd_ablation.csv"
echo "variant,grid,n,cycles" > "$OUTFILE"
run() {
  local label="$1"; shift
  for cfg in 1,262144 104,262144 208,262144; do
    "$BIN" "$ELF" --label "$label" --single "$cfg" "$@" 2>/dev/null | tail -1 >> "$OUTFILE"
  done
}
run base
run l0 --latency 0
run l176 --latency 176
run l220 --latency 220
run l250 --latency 250
run l300 --latency 300
run nogvm_l390 --gvm off --latency 390
run nogvm_l0 --gvm off --latency 0
run bwmax_l390 --gvm-bw 10000 --store-bw 10000 --latency 390
run lbase20_l390 --load-base 20 --latency 390
cat "$OUTFILE"
