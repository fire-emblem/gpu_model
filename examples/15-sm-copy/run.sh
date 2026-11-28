#!/usr/bin/env bash
set -euo pipefail
CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$CASE_DIR/../common/run_maca_example.sh" "$CASE_DIR" "0 mismatches" sm_copy sm_copy_1d
