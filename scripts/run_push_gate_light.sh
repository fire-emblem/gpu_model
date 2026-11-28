#!/usr/bin/env bash
# MACA/xcore push gate (light): xcore ISA + MACA runtime smoke tests and the
# model-backed mc_* API ctest suite on the dev-fast preset (Ninja). A MACA
# toolchain is not required; the model tests run without MACA_PATH as well.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

BUILD_DIR="${GPU_MODEL_GATE_BUILD_DIR:-${GPU_MODEL_BUILD_DIR:-$ROOT/build-ninja}}"
GATE_LOG_DIR="${GPU_MODEL_GATE_LOG_DIR:-$ROOT/results/push-gate-light}"
JOBS="${JOBS:-8}"
SMOKE_FILTER="${GPU_MODEL_GATE_LIGHT_GTEST_FILTER:-DecodeCoverageTest.*:ExecutionCoverageTest.*:OperandCoverageTest.*:VecaddTest.*:SharedMemoryTest.*:FmaTest.*:AtomicTest.*:CycleTimingTest.*:ExampleKernelsTest.*:GenericExecutionTest.*:MacaDeviceImageLoaderTest.*:MacaRuntimeTest.*}"

MC_API_TARGETS=(
  gpu_model_mc_api_memory_test
  gpu_model_mc_api_moduleload_test
  gpu_model_mc_api_device_test
  gpu_model_mc_api_fatbin_module_test
  gpu_model_mc_api_implicit_vectoradd_test
  gpu_model_mc_api_streams_test
  gpu_model_mc_api_graph_test
)

mkdir -p "$GATE_LOG_DIR"

trap 'echo "[push-gate-light] FAILED (logs under $GATE_LOG_DIR)" >&2' ERR

configure_build() {
  if [[ "$BUILD_DIR" == "$ROOT/build-ninja" ]]; then
    echo "[push-gate-light] configure dev-fast preset (Ninja)"
    (cd "$ROOT" && cmake --preset dev-fast) 2>&1 | tee "$GATE_LOG_DIR/configure.log"
  else
    echo "[push-gate-light] configure $BUILD_DIR (Ninja)"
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
  echo "[push-gate-light] build targets: ${targets[*]}"
  cmake --build "$BUILD_DIR" --target "${targets[@]}" -j "$JOBS" \
    2>&1 | tee "$GATE_LOG_DIR/build.log"
}

run_smoke_tests() {
  echo "[push-gate-light] run smoke filter=$SMOKE_FILTER"
  "$BUILD_DIR/tests/gpu_model_tests" \
    --gtest_filter="$SMOKE_FILTER" \
    --gtest_output="xml:$GATE_LOG_DIR/gpu_model_tests.smoke.xml" \
    2>&1 | tee "$GATE_LOG_DIR/gpu_model_tests.smoke.log"
}

mc_api_tests_registered() {
  ctest --test-dir "$BUILD_DIR" -N -R mc_api 2>/dev/null | grep -qE '^ *Test +#[0-9]+'
}

run_mc_api_tests() {
  if ! mc_api_tests_registered; then
    echo "[push-gate-light] skip mc_api ctest: no model-backed MC API tests registered"
    echo "[push-gate-light] (gpu_model_mc_runtime is only built when mcr/mc_runtime_api.h is available)"
    return 0
  fi
  echo "[push-gate-light] run mc_api ctest"
  ctest --test-dir "$BUILD_DIR" -R mc_api --output-on-failure \
    2>&1 | tee "$GATE_LOG_DIR/mc_api.ctest.log"
}

configure_build
build_targets
run_smoke_tests
run_mc_api_tests

cat <<EOF
[push-gate-light] ok
- xcore/MACA smoke tests passed
- mc_api ctest passed (skipped when no MC API tests are registered)
- full gate remains available via scripts/run_push_gate.sh
EOF
