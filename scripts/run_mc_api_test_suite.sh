#!/usr/bin/env bash
# Build and run the vendor MC_API_Test `runtimeApi` suite against the model.
#
# The tree is compiled with mxcc (it is HIP/cu-bridge style sources) and each
# executable is run with the model-backed `libgpu_model_mc_runtime.so`
# preloaded, so kernels and copies are served by the functional model.
#
# Usage:
#   scripts/run_mc_api_test_suite.sh [MC_API_TEST_DIR]
# Environment:
#   MC_API_TEST_DIR            default: /data/cjxu/MC_API_Test
#   GPU_MODEL_BUILD_DIR        default: <repo>/build-ninja
#   GPU_MODEL_MC_API_TEST_WORK_DIR  default: <build>/mc-api-test
#   JOBS                       default: 4
#
# Tests listed in scripts/mc_api_test_expected_pass.txt must pass; other
# Per-test budget defaults to 45s (model runs can be slower than hardware);
# override with GPU_MODEL_MC_API_TEST_TIMEOUT.
# failures are reported but do not fail the run (documented model limits).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MC_API_TEST_DIR="${1:-${MC_API_TEST_DIR:-/data/cjxu/MC_API_Test}}"
RUNTIME_DIR="$MC_API_TEST_DIR/runtime_api"
BUILD_DIR="${GPU_MODEL_BUILD_DIR:-$ROOT/build-ninja}"
WORK_DIR="${GPU_MODEL_MC_API_TEST_WORK_DIR:-$BUILD_DIR/mc-api-test}"
MACA_PATH="${MACA_PATH:?MACA_PATH is required}"
MXCC="${MXCC:-$MACA_PATH/mxgpu_llvm/bin/mxcc}"
SHIM="$BUILD_DIR/libgpu_model_mc_runtime.so"
SHADOW="$WORK_DIR/shadow"
RUN_CWD="$WORK_DIR/cwd"
LIB_PATH="$SHADOW:$BUILD_DIR:$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib"
EXPECTED="$ROOT/scripts/mc_api_test_expected_pass.txt"

if [[ ! -d "$RUNTIME_DIR/unit" ]]; then
  echo "MC_API_Test runtime_api tree not found under $MC_API_TEST_DIR" >&2
  exit 1
fi

cmake --build "$BUILD_DIR" --target gpu_model gpu_model_mc_runtime -j "${JOBS:-4}" >/dev/null
mkdir -p "$WORK_DIR/bin" "$WORK_DIR/log" "$WORK_DIR/obj" "$WORK_DIR/unit" \
         "$WORK_DIR/compat" "$SHADOW" "$RUN_CWD"
ln -sf "$SHIM" "$SHADOW/libmcruntime.so"
cp -f "$RUNTIME_DIR/unit/"* "$WORK_DIR/unit/"
cat > "$WORK_DIR/compat/mc_device_functions.h" <<'HDR'
#pragma once
#include "__clang_maca_device_functions.h"
HDR
cat > "$WORK_DIR/compat/mc_cooperative_groups.h" <<'HDR'
#pragma once
#include "maca_cooperative_groups.h"
HDR

export MACA_PATH WORK_DIR MXCC
FLAGS="-x maca -D MACA_PLATFORM -D USE_MC_HOST_AND_MC_DEVICE -D ENABLE_HIP_TO_MACA_ADAPTOR -D USE_MACAELF --maca-path=$MACA_PATH -I$WORK_DIR/compat"
export FLAGS

# Build the shared test helper library once.
(
  cd "$WORK_DIR/unit"
  "$MXCC" -fPIC -c $FLAGS -g test_common.cpp -o test_common.o
  "$MXCC" -fPIC -c -g timer.cpp -o timer.o
  "$MXCC" -shared -L"$MACA_PATH/lib" -o libcommon.so test_common.o timer.o
) >"$WORK_DIR/log/libcommon.build.log" 2>&1

cat > "$WORK_DIR/build_one.sh" <<'HELPER'
#!/usr/bin/env bash
src="$1"; name="$2"; dir="$3"
if grep -q "int main" "$src"; then
  if "$MXCC" $FLAGS -g -I"$dir" -I"$WORK_DIR/unit" -L"$WORK_DIR/unit" -lcommon \
      -Xlinker -rpath="$WORK_DIR/unit" "$src" -o "$WORK_DIR/bin/$name" \
      > "$WORK_DIR/log/$name.build.log" 2>&1; then
    echo "$name exe 0" >> "$WORK_DIR/build_status.txt"
  else
    echo "$name exe 1" >> "$WORK_DIR/build_status.txt"
  fi
else
  if "$MXCC" $FLAGS -g -I"$dir" -I"$WORK_DIR/unit" -c "$src" -o "$WORK_DIR/obj/$name.o" \
      > "$WORK_DIR/log/$name.build.log" 2>&1; then
    echo "$name obj 0" >> "$WORK_DIR/build_status.txt"
  else
    echo "$name obj 1" >> "$WORK_DIR/build_status.txt"
  fi
fi
HELPER
chmod +x "$WORK_DIR/build_one.sh"

: > "$WORK_DIR/build_status.txt"
: > "$WORK_DIR/jobs.txt"
for dir_name in cooperativeGrps device error event memory module multiThread \
                occupancy p2p stream streamOperations synchronization; do
  dir="$RUNTIME_DIR/src/runtimeApi/$dir_name"
  [[ -d "$dir" ]] || continue
  for src in "$dir"/*.cpp; do
    [[ -e "$src" ]] || continue
    echo "$src ${dir_name}_$(basename "$src" .cpp) $dir" >> "$WORK_DIR/jobs.txt"
  done
done
xargs -n 3 -P "${JOBS:-4}" "$WORK_DIR/build_one.sh" < "$WORK_DIR/jobs.txt" || true
sort -o "$WORK_DIR/build_status.txt" "$WORK_DIR/build_status.txt"

: > "$WORK_DIR/run_status.txt"
while IFS= read -r line; do
  name=$(awk '{print $1}' <<< "$line")
  [[ -x "$WORK_DIR/bin/$name" ]] || continue
  set +e
  ( cd "$RUN_CWD" && LD_PRELOAD="$SHIM" LD_LIBRARY_PATH="$LIB_PATH" \
      timeout "${GPU_MODEL_MC_API_TEST_TIMEOUT:-45}" "$WORK_DIR/bin/$name" > "$WORK_DIR/log/$name.run.log" 2>&1 )
  status=$?
  set -e
  marker=0
  if grep -Eq "FAILED|TEST FAILED|assertion .*failed|symbol lookup error|Aborted|Segmentation" \
      "$WORK_DIR/log/$name.run.log"; then
    marker=1
  fi
  echo "$name $status $marker" >> "$WORK_DIR/run_status.txt"
done < <(grep ' exe 0$' "$WORK_DIR/build_status.txt")

build_fail=$(awk '$3 != 0 {count++} END {print count + 0}' "$WORK_DIR/build_status.txt")
pass=0; fail=0; timeout_count=0; regression=0
declare -A result
while read -r name status marker; do
  if [[ "$status" == "0" && "$marker" == "0" ]]; then
    result["$name"]="PASS"; pass=$((pass + 1))
  else
    if [[ "$status" == "124" ]]; then
      timeout_count=$((timeout_count + 1))
    fi
    result["$name"]="FAIL"; fail=$((fail + 1))
  fi
done < "$WORK_DIR/run_status.txt"

if [[ -f "$EXPECTED" ]]; then
  while IFS= read -r expected; do
    [[ -z "$expected" || "$expected" == \#* ]] && continue
    if [[ "${result[$expected]:-MISSING}" != "PASS" ]]; then
      echo "REGRESSION: expected pass test failed: $expected" >&2
      regression=$((regression + 1))
    fi
  done < "$EXPECTED"
fi

printf '%s\n' "$(for name in "${!result[@]}"; do
  printf '%-12s %s\n' "${result[$name]}" "$name"
done | sort -k2)"
echo
echo "MC_API_Test runtimeApi: PASS=$pass FAIL=$fail (timeouts=$timeout_count) BUILD_FAIL=$build_fail REGRESSION=$regression"
exit $((regression == 0 ? 0 : 1))
