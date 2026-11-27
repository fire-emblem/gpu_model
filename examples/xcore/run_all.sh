#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for case in vecadd fma_loop shared_reverse atomic_reduction; do
  "$DIR/run_case.sh" "$case" "$DIR"
done
