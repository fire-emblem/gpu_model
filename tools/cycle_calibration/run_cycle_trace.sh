#!/usr/bin/env bash
# Capture a MetaX C500 instruction-level cycle trace with the installed
# cycle-trace-ng.
#
# The driver only emits instruction tokens when the traced application runs in
# cycle-trace mode (MACA_EXT_FORCE_COMP_PERF_ENABLE / MACA_EXT_CYCLE_TRACE_MODE
# / CYCLE_TRACE_MODE); this script injects those through a wrapper.
#
# Requirements: an idle C500, /opt/maca/bin/cycle-trace-ng, and an application
# that launches enough blocks (>= 104) so the target AP has resident waves.
# The target PEU defaults to wave slot 0 (--target-peu 1).
#
#   MACA_VISIBLE_DEVICES=0 ./run_cycle_trace.sh ./microbench dep \
#       [target_ap=0] [label=dep]
#
# Output: results/<label>/{trace_dpc_0.json,wrap.sh}. Use --kernel-probe 0 when
# compiling the application to enable PC/asm mapping in newer tools.
# Caveat: dense kernels can drop/sample tokens (DPG drop_num); verify the event
# count against the expected instruction count, keep the default 64 MB DPG,
# and avoid --filter except when intentionally limiting the capture.
set -euo pipefail

APP="${1:?usage: run_cycle_trace.sh <app> [label] [target_ap]}"
LABEL="${2:-trace}"
TARGET_AP="${3:-0}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/results/$LABEL"
TRACER="${CYCLE_TRACE_NG:-/opt/maca/bin/cycle-trace-ng}"

if [[ ! -x "$TRACER" ]]; then
  echo "[cycle-trace] error: tracer not found: $TRACER" >&2
  exit 1
fi
mkdir -p "$OUT"
cat > "$OUT/wrap.sh" <<WRAP
#!/bin/bash
export MACA_EXT_FORCE_COMP_PERF_ENABLE=1
export MACA_EXT_CYCLE_TRACE_MODE=1
export CYCLE_TRACE_MODE=1
exec "$(realpath "$APP")" "\$@"
WRAP
chmod +x "$OUT/wrap.sh"

# The tracer applies --target-ap/--target-peu at capture time; keep the target
# PEU at its default slot-0 mask (1).
set -x
MACA_VISIBLE_DEVICES="${MACA_VISIBLE_DEVICES:-0}" \
  "$TRACER" "$OUT/wrap.sh" --sample-mode A --format json \
  --filename "$OUT/trace" --target-device "${TARGET_DEVICE:-0}" \
  --target-ap "$TARGET_AP"
set +x

echo "[cycle-trace] trace: $OUT/trace_dpc_0.json"
echo "[cycle-trace] summarize: python3 $HERE/analyze_trace.py $OUT/trace_dpc_0.json"
