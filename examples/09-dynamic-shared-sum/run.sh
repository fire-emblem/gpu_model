#!/usr/bin/env bash
set -euo pipefail
CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$CASE_DIR/../common/run_maca_example.sh" "$CASE_DIR" "dynamic_shared_sum mismatches=0" dynamic_shared_sum
