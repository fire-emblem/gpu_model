#!/usr/bin/env bash
# MACA/xcore push gate (full): full gpu_model_tests suite, the model-backed
# mc_* API ctest suite, and the MACA examples 01-04 when the mxcc/C500
# toolchain is available. Runs on the dev-fast preset (Ninja). ROCm/HIP
# toolchains are not required; the model tests run without MACA_PATH as well.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

BUILD_DIR="${GPU_MODEL_GATE_BUILD_DIR:-${GPU_MODEL_BUILD_DIR:-$ROOT/build-ninja}}"
GATE_LOG_DIR="${GPU_MODEL_GATE_LOG_DIR:-$ROOT/results/push-gate}"
JOBS="${JOBS:-8}"
FULL_GTEST_FILTER="${GPU_MODEL_GATE_FULL_GTEST_FILTER:-}"
RUN_EXAMPLES="${GPU_MODEL_GATE_RUN_EXAMPLES:-1}"

MC_API_TARGETS=(
  gpu_model_mc_api_memory_test
  gpu_model_mc_api_moduleload_test
  gpu_model_mc_api_device_test
  gpu_model_mc_api_fatbin_module_test
  gpu_model_mc_api_implicit_vectoradd_test
  gpu_model_mc_api_streams_test
  gpu_model_mc_api_graph_test
)

# MACA-safe examples: real mxcc compile + C500 run when the toolchain is
# present, otherwise skipped (they are not required for a green gate).
MACA_EXAMPLES=(
  01-vecadd-basic
  02-fma-loop
  03-shared-reverse
  04-atomic-reduction
)

mkdir -p "$GATE_LOG_DIR"

trap 'echo "[push-gate] FAILED (logs under $GATE_LOG_DIR)" >&2' ERR

configure_build() {
  if [[ "$BUILD_DIR" == "$ROOT/build-ninja" ]]; then
    echo "[push-gate] configure dev-fast preset (Ninja)"
    (cd "$ROOT" && cmake --preset dev-fast) 2>&1 | tee "$GATE_LOG_DIR/configure.log"
  else
    echo "[push-gate] configure $BUILD_DIR (Ninja)"
    cmake -S "$ROOT" -B "$BUILD_DIR" -G Ninja -DCMAKE_BUILD_TYPE=Debug \
      2>&1 | tee "$GATE_LOG_DIR/configure.log"
  fi
}

target_exists() {
  cmake --build "$BUILD_DIR" --target help 2>/dev/null | grep -qE "(^|/)${1}: "
}

# Build gpu_model_tests plus the MC API ctest targets present in this build.
# MC API targets only exist when the MACA mc_runtime_api.h headers were found
# at configure time.
build_targets() {
  local targets=(gpu_model_tests)
  local mc_target
  for mc_target in "${MC_API_TARGETS[@]}"; do
    if target_exists "$mc_target"; then
      targets+=("$mc_target")
    fi
  done
  echo "[push-gate] build targets: ${targets[*]}"
  cmake --build "$BUILD_DIR" --target "${targets[@]}" -j "$JOBS" \
    2>&1 | tee "$GATE_LOG_DIR/build.log"
}

summarize_slowest_gtests() {
  local log_path="$1"
  local summary_path="$2"
  python3 - "$log_path" "$summary_path" <<'PY'
import re
import sys
from pathlib import Path

log_path = Path(sys.argv[1])
summary_path = Path(sys.argv[2])
pattern = re.compile(r'^\[\s*OK\s*\]\s+(.+?)\s+\((\d+)\s+ms\)$')
entries = []
for line in log_path.read_text(errors='ignore').splitlines():
    m = pattern.match(line.strip())
    if m:
        entries.append((int(m.group(2)), m.group(1)))
entries.sort(reverse=True)
with summary_path.open('w') as f:
    if not entries:
        f.write('no_gtest_timings_found\n')
    else:
        for duration, name in entries[:20]:
            f.write(f'{duration:8d} ms  {name}\n')
PY
}

run_unit_tests() {
  local gtest_args=()
  if [[ -n "$FULL_GTEST_FILTER" ]]; then
    gtest_args+=("--gtest_filter=$FULL_GTEST_FILTER")
  fi
  echo "[push-gate] run gpu_model_tests${FULL_GTEST_FILTER:+ filter=$FULL_GTEST_FILTER}"
  "$BUILD_DIR/tests/gpu_model_tests" "${gtest_args[@]}" \
    --gtest_output="xml:$GATE_LOG_DIR/gpu_model_tests.xml" \
    2>&1 | tee "$GATE_LOG_DIR/gpu_model_tests.log"
  summarize_slowest_gtests "$GATE_LOG_DIR/gpu_model_tests.log" \
    "$GATE_LOG_DIR/gpu_model_tests.slowest.txt"
}

mc_api_tests_registered() {
  ctest --test-dir "$BUILD_DIR" -N -R mc_api 2>/dev/null | grep -qE '^ *Test +#[0-9]+'
}

run_mc_api_tests() {
  if ! mc_api_tests_registered; then
    echo "[push-gate] skip mc_api ctest: no model-backed MC API tests registered"
    echo "[push-gate] (gpu_model_mc_runtime is only built when mcr/mc_runtime_api.h is available)"
    return 0
  fi
  echo "[push-gate] run mc_api ctest"
  ctest --test-dir "$BUILD_DIR" -R mc_api --output-on-failure \
    2>&1 | tee "$GATE_LOG_DIR/mc_api.ctest.log"
}

run_maca_examples() {
  if [[ "$RUN_EXAMPLES" != "1" ]]; then
    echo "[push-gate] skip examples: GPU_MODEL_GATE_RUN_EXAMPLES=$RUN_EXAMPLES"
    return 0
  fi
  if [[ -n "${MACA_PATH:-}" && -d "${MACA_PATH}/mxgpu_llvm/bin" ]]; then
    export PATH="${MACA_PATH}/mxgpu_llvm/bin:${PATH}"
  fi
  local missing=()
  [[ -n "${MACA_PATH:-}" ]] || missing+=("MACA_PATH")
  [[ -n "${CUDA_PATH:-}" ]] || missing+=("CUDA_PATH")
  command -v mxcc >/dev/null 2>&1 || missing+=("mxcc")
  command -v mxobjdump-open >/dev/null 2>&1 || missing+=("mxobjdump-open")
  if (( ${#missing[@]} > 0 )); then
    echo "[push-gate] skip MACA examples 01-04: missing ${missing[*]}"
    echo "[push-gate] (model unit tests do not need the C500 toolchain)"
    return 0
  fi
  local name
  for name in "${MACA_EXAMPLES[@]}"; do
    echo "[push-gate] example $name"
    GPU_MODEL_BUILD_DIR="$BUILD_DIR" "$ROOT/examples/$name/run.sh" \
      2>&1 | tee "$GATE_LOG_DIR/example_${name}.log"
  done
}

configure_build
build_targets
run_unit_tests
run_mc_api_tests
run_maca_examples

cat <<EOF
[push-gate] ok
- full gpu_model_tests suite passed
- mc_api ctest passed (skipped when no MC API tests are registered)
- MACA examples 01-04 passed (skipped when the mxcc/C500 toolchain is unavailable)
EOF
