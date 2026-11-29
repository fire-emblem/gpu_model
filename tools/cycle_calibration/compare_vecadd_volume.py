#!/usr/bin/env python3
"""Compare the C500 and model vecadd size/block matrices.

Inputs (produced by run_vecadd_volume_calibration.sh):
  vecadd_volume_hw.csv    kind,grid,n,rep,min_dur,median_dur,ap_span
  vecadd_volume_model.csv kind,grid,n,cycles

The hardware metric is the maximum per-AP span (blocks on one AP share a
clock domain), which is comparable to the model's total_cycles. The
per-block median duration is also reported for context.

Usage: compare_vecadd_volume.py <results-dir>
Writes vecadd_volume_compare.csv and prints a Markdown table + summary.
"""

import collections
import csv
import statistics
import sys


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    base = sys.argv[1].rstrip("/") + "/"
    hw = collections.defaultdict(lambda: {"span": [], "dur": []})
    with open(base + "vecadd_volume_hw.csv", newline="") as f:
        for row in csv.reader(f):
            if len(row) < 7 or row[0] != "vecadd_hw":
                continue
            n, grid = int(row[2]), int(row[1])
            hw[(n, grid)]["span"].append(int(row[6]))
            hw[(n, grid)]["dur"].append(int(row[5]))
    model = {}
    with open(base + "vecadd_volume_model.csv", newline="") as f:
        for row in csv.reader(f):
            if len(row) < 4 or row[0] != "vecadd_model":
                continue
            model[(int(row[2]), int(row[1]))] = int(row[3])

    rows = []
    for (n, grid), cycles in sorted(model.items()):
        span = statistics.median(hw[(n, grid)]["span"])
        dur = statistics.median(hw[(n, grid)]["dur"])
        rows.append(
            (n, grid, span, dur, cycles,
             100.0 * (cycles - span) / span,
             100.0 * (cycles - dur) / dur)
        )

    with open(base + "vecadd_volume_compare.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "grid", "hw_ap_span", "hw_block_dur",
                    "model_cycles", "delta_span_pct", "delta_dur_pct"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], r[3], r[4],
                        f"{r[5]:.1f}", f"{r[6]:.1f}"])

    print("| n | grid | hw AP span | hw block median | model | Δ span | Δ block |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for n, grid, span, dur, cycles, ds, dd in rows:
        print(f"| {n} | {grid} | {span} | {dur} | {cycles} | "
              f"{ds:+.1f}% | {dd:+.1f}% |")

    print()
    print("Single-block slope (n=4096->262144):")
    by_grid = collections.defaultdict(dict)
    for n, grid, span, dur, cycles, _, _ in rows:
        by_grid[grid][n] = (span, cycles)
    for grid in sorted(by_grid):
        pts = by_grid[grid]
        if 4096 in pts and 262144 in pts:
            hw_slope = (pts[262144][0] - pts[4096][0]) / (262144 - 4096)
            m_slope = (pts[262144][1] - pts[4096][1]) / (262144 - 4096)
            print(f"  grid={grid:3d}: hw {hw_slope:.3f}, "
                  f"model {m_slope:.3f} cycles/element "
                  f"({100.0 * (m_slope - hw_slope) / hw_slope:+.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
