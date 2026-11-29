#!/usr/bin/env python3
"""Summarize a MetaX cycle-trace JSON (cycle-trace / cycle-trace-ng output).

The tracer emits instruction-class tokens (MTE, MTE3 MMA, BSM, GVM Load,
STE, LDU, Branch, Synchronization, ...) with a per-event duration and a tid
that encodes (ap*256 + peu) << 16 | 0xffff.  This script reports the facts
needed to align the issue model:

  * class counts and event durations,
  * same-cycle co-issue (events sharing a tid+ts),
  * per-4-cycle window occupancy,
  * per-class issue intervals within a PEU/slot,
  * wave start/end spacing and counts.

Usage:
  python3 tools/cycle_calibration/analyze_trace.py /tmp/C500parse_dpc_0.json
No third-party packages are required.
"""
import collections
import json
import statistics
import sys


def median_or_none(values):
    return statistics.median(values) if values else None


def main(path):
    data = json.load(open(path))
    raw = data.get("traceEvents", [])
    events = [e for e in raw
              if e.get("ph") == "X" and "tid" in e and e.get("name") is not None]
    instructions = [e for e in events
                    if e.get("name") not in ("Wave start", "Wave end")]
    print(f"trace: {path}")
    print(f"events: {len(raw)} (X+tid: {len(events)}, instruction: {len(instructions)})")
    if not instructions:
        return

    def decode_tid(tid):
        packed = tid >> 16
        return packed // 256, packed % 256

    print("PEU tids:", sorted({(t, *decode_tid(t)) for t in {e["tid"] for e in events}}))

    names = collections.Counter(e.get("name") for e in instructions)
    durations = collections.defaultdict(list)
    for e in instructions:
        durations[e.get("name")].append(e.get("dur"))
    print("\nclass counts / durations:")
    for name, count in names.most_common():
        d = durations[name]
        print(f"  {name:16s} n={count:6d} dur min/med/max="
              f"{min(d)}/{median_or_none(d)}/{max(d)}")

    per_ts = collections.Counter((e["tid"], e["ts"]) for e in instructions)
    print(f"\nsame-cycle co-issue: max events per (tid,ts) = {max(per_ts.values())}; "
          f"timestamps={len(per_ts)}")
    print("  multiplicity:", collections.Counter(per_ts.values()).most_common(6))
    per_window = collections.Counter((e["tid"], e["ts"] // 4) for e in instructions)
    print(f"  per-4-cycle window: max={max(per_window.values())}; "
          f"distribution={collections.Counter(per_window.values()).most_common(6)}")

    phases = collections.Counter(e["ts"] % 4 for e in instructions)
    print("  ts mod 4:", phases.most_common())

    print("\nper-PEU class intervals (median / most common):")
    for tid in sorted({e["tid"] for e in instructions}):
        print(f"  tid {tid} (ap={decode_tid(tid)[0]}, peu={decode_tid(tid)[1]})")
        for name in names:
            stamps = sorted(e["ts"] for e in instructions
                            if e["tid"] == tid and e.get("name") == name)
            if len(stamps) < 4:
                continue
            intervals = [stamps[i + 1] - stamps[i] for i in range(len(stamps) - 1)]
            print(f"    {name:16s} n={len(stamps):5d} med={median_or_none(intervals)} "
                  f"common={collections.Counter(intervals).most_common(4)}")

    starts = sorted((e for e in events if e.get("name") == "Wave start"),
                    key=lambda e: e["ts"])
    ends = [e for e in events if e.get("name") == "Wave end"]
    print(f"\nwaves: starts={len(starts)} ends={len(ends)}")
    if starts:
        by_tid = collections.defaultdict(list)
        for e in starts:
            by_tid[e["tid"]].append(e["ts"])
        for tid, stamps in sorted(by_tid.items()):
            gaps = [stamps[i + 1] - stamps[i] for i in range(len(stamps) - 1)]
            print(f"  tid {tid}: starts={len(stamps)} spacing med="
                  f"{median_or_none(gaps)} min/max="
                  f"{min(gaps) if gaps else None}/{max(gaps) if gaps else None}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
