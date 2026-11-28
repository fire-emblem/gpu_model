#!/usr/bin/env bash
set -euo pipefail
CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$CASE_DIR/../common/run_maca_example.sh" "$CASE_DIR" "validation ok" vecadd_direct vecadd_grid_stride vecadd_chunk2
