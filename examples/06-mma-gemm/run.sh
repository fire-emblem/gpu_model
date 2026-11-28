#!/usr/bin/env bash
set -euo pipefail
CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$CASE_DIR/../common/run_maca_example.sh" "$CASE_DIR" "mma_gemm out=4\.000000 expected=4\.000000" mma_gemm
