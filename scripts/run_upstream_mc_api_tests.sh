#!/usr/bin/env bash
# Build and run the native mcruntime runtime_api tests against the model-backed
# MC runtime (gpu_model_mc_runtime). Tests are compiled with mxcc and executed
# with the shim preloaded, so compiler-generated <<<>>> launches are served by
# the functional model instead of C500 hardware.
#
# Usage:
#   scripts/run_upstream_mc_api_tests.sh [tests_dir]
# Env:
#   MCRUNTIME_TESTS_DIR   default: /data/cjxu/mcruntime/tests/runtime_api
#   GPU_MODEL_BUILD_DIR   default: <repo>/build-ninja
#   GPU_MODEL_MC_API_WORK_DIR  default: <build>/upstream-mc-api
#   GPU_MODEL_MC_API_TEST_TIMEOUT  per-test budget in seconds (default: 45)
#   JOBS                  default: 8
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TESTS_DIR="${1:-${MCRUNTIME_TESTS_DIR:-/data/cjxu/mcruntime/tests/runtime_api}}"
BUILD_DIR="${GPU_MODEL_BUILD_DIR:-$ROOT/build-ninja}"
WORK_DIR="${GPU_MODEL_MC_API_WORK_DIR:-$BUILD_DIR/upstream-mc-api}"
MACA_PATH="${MACA_PATH:?MACA_PATH is required}"
MXCC="${MXCC:-$MACA_PATH/mxgpu_llvm/bin/mxcc}"
SHIM="$BUILD_DIR/libgpu_model_mc_runtime.so"
SHADOW="$WORK_DIR/shadow"
RUN_CWD="$WORK_DIR/cwd"
LIB_PATH="$SHADOW:$BUILD_DIR:$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib"

if [[ ! -d "$TESTS_DIR" ]]; then
  echo "tests dir not found: $TESTS_DIR" >&2
  exit 1
fi

mkdir -p "$WORK_DIR" "$SHADOW" "$RUN_CWD"
cmake --build "$BUILD_DIR" --target gpu_model gpu_model_mc_runtime -j "${JOBS:-8}" >/dev/null
ln -sf "$SHIM" "$SHADOW/libmcruntime.so"
find "$TESTS_DIR" -maxdepth 1 -name '*.mcfb' -exec cp -f {} "$RUN_CWD/" \;

# Tests that fail to compile in upstream mcruntime (source bugs / missing deps).
BUILD_FAIL=(
  memory/testIpcMemHandle
  memory/testMalloc
  memory/testManaged
  rtc/link/link_demo
  stream/stream_parallel
)
# Model limitations (documented in docs/test-matrix.md).
UNSUPPORTED=(
  device/test_ipc_mem_client
  device/test_ipc_mem_server
  device_memory/test_device_memory
  graph/graph_conditional
  graph/mcMemcpyToFromSymbolAsync
  memory/testMallocManaged
  memory/testMemcpyDtoD
  memory/testMemsetKernel
  rtc/test_mcrtcGetLoweredName
  rtc/test_mcrtcGetTypeName
  rtc/test_saxpy
  rtc/test_saxpy_noinclude
  rtc/test_saxpy_pch
)
contains() { local needle="$1"; shift; local item; for item in "$@"; do [[ "$item" == "$needle" ]] && return 0; done; return 1; }

pass=0; unsupported=0; build_fail=0; regression=0
results=()

while IFS= read -r source; do
  relative="${source#$TESTS_DIR/}"
  relative="${relative%.cpp}"
  name="${relative//\//_}"
  binary="$WORK_DIR/$name"

  if ! timeout 180 "$MXCC" -g -x maca "$source" -o "$binary" --maca-path="$MACA_PATH" \
      >"$WORK_DIR/$name.build.log" 2>&1; then
    if contains "$relative" "${BUILD_FAIL[@]}"; then
      build_fail=$((build_fail + 1)); results+=("BUILD_FAIL  $relative")
    else
      regression=$((regression + 1)); results+=("BUILD_REGRESSION  $relative")
    fi
    continue
  fi

  set +e
  ( cd "$RUN_CWD" && LD_PRELOAD="$SHIM" LD_LIBRARY_PATH="$LIB_PATH" \
      timeout "${GPU_MODEL_MC_API_TEST_TIMEOUT:-45}" "$binary" >"$WORK_DIR/$name.run.log" 2>&1 )
  status=$?
  set -e
  failed_marker=0
  if grep -Eq "FAILED|Assertion .* failed|symbol lookup error|test FAIL" \
      "$WORK_DIR/$name.run.log"; then
    failed_marker=1
  fi

  if [[ $status -eq 0 && $failed_marker -eq 0 ]]; then
    pass=$((pass + 1)); results+=("PASS        $relative")
  elif contains "$relative" "${UNSUPPORTED[@]}"; then
    unsupported=$((unsupported + 1)); results+=("UNSUPPORTED $relative")
  else
    regression=$((regression + 1)); results+=("FAIL        $relative (rc=$status)")
  fi
done < <(find "$TESTS_DIR" -name '*.cpp' | sort)

printf '%s\n' "${results[@]}" | sort -k2
echo
echo "PASS=$pass UNSUPPORTED=$unsupported BUILD_FAIL=$build_fail REGRESSION=$regression"
exit $(( regression == 0 ? 0 : 1 ))
