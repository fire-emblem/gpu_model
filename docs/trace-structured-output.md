# Trace Structured Output

This document captures the immutable trace contract that feeds the structured renderer described in the newer `trace.txt` adaptation. It builds on the runtime constraints laid out in `AGENTS.md` and `docs/runtime-layering.md` so the trace remains a consumer of producer-defined facts and a faithful reflection of modeled timing.

## Hard Constraints

- trace consumes producer-owned facts only
- trace must not infer wait/arrive/resume/business state
- trace `cycle` is modeled time, not physical hardware time
- `WaveResume` means ready/eligible, not issued
- `WaveStep` is the authoritative execution fact
- `GPU_MODEL_DISABLE_TRACE=1` must disable artifact generation without changing execution results

## Phase-1 Output Scope

- sectioned `trace.txt`
- enriched `trace.jsonl`
- unchanged `timeline.perfetto.json` semantics
- run/kernel/model/wave-init/summary snapshots
- structured `WaveStep` detail

## Document Sections

Recorder facts remain the shared protocol for all trace artifacts; text, JSON, and Perfetto outputs are consumer views built from those facts. The phase-1 renderer therefore emits a sectioned `trace.txt` so humans can navigate the statement of facts just like the reference template from `src/debug/ref/`, and no section attempts to reinterpret modeled-cycle counts as wall-clock time. Phase 1 intentionally omits extra config/display/resource sections and does not expect a populated `[WARNINGS]` section until producers supply dedicated `TraceWarningSnapshot` records in a later phase.

### Sectioned `trace.txt`

The structured text renderer will print ordered headers, snapshots, run/kernel/model summaries, a `[WAVE_INIT]` roster, `[EVENTS]` for typed events, and `[SUMMARY]`/`[WARNINGS]` tails. Every line is produced from recorder-held facts; the renderer never guesses ready/wait/issue transitions. This format keeps `cycle` as modeled time, consistent with the AGENTS/runtime-layering rules.

**Invocation Line:** The `[RUN]` section includes an `invocation` field that captures the full execution context: all `GPU_MODEL_*` environment variables followed by the command line. This enables reproducibility without needing separate documentation.

Example output:
```
GPU_MODEL TRACE
================

[RUN]
invocation=GPU_MODEL_EXECUTION_MODE=functional GPU_MODEL_DISABLE_TRACE=0 ./examples/01-vecadd-basic/run.sh
execution_model=cycle
trace_time_basis=modeled_cycle
trace_cycle_is_physical_time=false

[MODEL_CONFIG]
num_dpcs=8
num_aps_per_dpc=13
num_peus_per_ap=4
num_slots_per_peu=8
slot_model=resident_fixed

[KERNEL]
kernel_name=vecadd
grid_dim=30,1,1
block_dim=1024,1,1

[EVENTS]
... events ...

[SUMMARY]
kernel_status=PASS
gpu_tot_sim_cycle=704
...
```

### Enriched `trace.jsonl`

`trace.jsonl` serves as a typed serialization of the shared recorder facts: each entry reflects snapshots, event metadata, or `WaveStep` detail. Structured fields replace message parsing, and the JSON always references modeled-cycle counters (e.g., the `cycle` field continues to match the engine's internal time counter).

Example output:
```json
{"type":"run_snapshot","invocation":"GPU_MODEL_EXECUTION_MODE=functional GPU_MODEL_DISABLE_TRACE=0 ./run.sh","execution_model":"cycle","trace_time_basis":"modeled_cycle","trace_cycle_is_physical_time":false}
{"type":"model_config_snapshot","num_dpcs":8,"num_aps_per_dpc":13,...}
{"type":"kernel_snapshot","kernel_name":"vecadd","grid_dim":[30,1,1],...}
... events ...
{"type":"summary_snapshot","kernel_status":"PASS","gpu_tot_sim_cycle":704,...}
```

### `timeline.perfetto.json`

Perfetto exports continue to rely on the existing modeled-time semantics. The renderer will emit the same `timeline.perfetto.json` once the structured recorder flushes events, so Perfetto consumers do not perceive any new physical-time interpretation.

### Snapshots and WaveStep Detail

Run/kernel/model/wave-init/summary snapshots must live in the recorder before rendering, which allows `trace.txt` and `trace.jsonl` to write unambiguous sections and facts. Every `WaveStep` will embed structured detail (asm, operands, timing, state deltas) so the renderer can describe execution without re-deriving anything from natural-language `message` text. This keeps `WaveStep` as the authoritative execution fact and preserves the `WaveResume` semantics declared above. Warnings are produced by distinct producer-owned `TraceWarningSnapshot` records and remain deferred beyond phase 1, so the renderer does not invent `[WARNINGS]` content for the initial rollout.

## Implementation Status

### Phase 1: Formalize Producer Facts ✅

- `TraceRunSnapshot`, `TraceModelConfigSnapshot`, `TraceKernelSnapshot`
- `TraceWaveInitSnapshot`, `TraceSummarySnapshot`, `TraceWarningSnapshot`
- `TraceWaveStepDetail` for structured instruction execution facts
- Recorder extended to hold document-level snapshots
- TraceSink interface extended with snapshot methods
- ExecEngine feeds run/model/kernel/summary snapshots

### Phase 2: Formalize Artifact Contracts ✅

- Structured `trace.txt` renderer with sections
- Enriched `trace.jsonl` renderer with typed snapshot objects
- Tests migrated to new structured output contracts
- Examples updated to verify sectioned output

### Phase 3: Formalize Analysis Layer (Deferred)

- Richer warning families
- Richer utilization/resource sections
- Compare/replay/offline analysis capabilities
