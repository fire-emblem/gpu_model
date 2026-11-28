#!/usr/bin/env bash
set -euo pipefail
CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$CASE_DIR/../common/run_mxcc_case.sh" atomic_reduction "$CASE_DIR"
