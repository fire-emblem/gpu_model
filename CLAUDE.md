# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`gpu_model` is a lightweight C++ functional and naive cycle model for AMD/GCN-style GPU kernels. It enables execution and analysis of HIP kernels without real GPU hardware, supporting:
- Operator library optimization
- Compiler codegen comparison
- Hardware parameter evaluation
- HIP/AMDGPU kernel behavior verification

## Build Commands

```bash
# Recommended: using presets (faster, Ninja backend)
cmake --preset dev-fast
cmake --build --preset dev-fast

# Standard CMake flow
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
```

The `dev-fast` preset uses Ninja and outputs to `build-ninja/`. Examples and scripts auto-detect build dir (`build-ninja/` > `build/`, overridable via `GPU_MODEL_BUILD_DIR`).

### Build System Details

- **C++20** standard (`CMAKE_CXX_STANDARD 20`), extensions off
- **ASan** auto-enabled in Debug builds (`GPU_MODEL_ENABLE_ASAN`); set to OFF to disable
- **ccache** and **mold** auto-detected and used if available
- **googletest** fetched via CMake FetchContent (v1.15.2)
- `gpu_model_hip_ld_preload` shared library is built **only** when `/opt/rocm/include/hip/hip_runtime_api.h` exists
- Library targets compile with `-Wall -Wextra -Wpedantic -Werror`
- Test target (`gpu_model_tests`) compiles with warnings **without** `-Werror`

## Test Commands

```bash
# Run all tests (use build-ninja path if using preset)
./build-ninja/tests/gpu_model_tests

# Run full test matrix
GPU_MODEL_TEST_PROFILE=full ./build-ninja/tests/gpu_model_tests

# Run single test
./build-ninja/tests/gpu_model_tests --gtest_filter=HipRuntimeTest.LaunchesHipVecAddExecutableAndValidatesOutput

# Run specific test pattern
./build-ninja/tests/gpu_model_tests --gtest_filter=*waitcnt*

# Run by test category (see docs/test-matrix.md for full matrix)
./build-ninja/tests/gpu_model_tests --gtest_filter='CycleSmokeTest.*:AsyncMemoryCycleTest.*:SharedBarrierCycleTest.*'
./build-ninja/tests/gpu_model_tests --gtest_filter='HipLdPreloadTest.*:HipRuntimeTest.*:ExecEngineTest.*'
./build-ninja/tests/gpu_model_tests --gtest_filter='InstructionDecoderTest.*:EncodedGcnInstFormatTest.*'
```

## Examples

Examples 01-13 and 15 require `hipcc` (ROCm) to compile HIP kernel source. Examples 14 (chip-design-sweep) and 16 (occupancy-analysis) are **pure C++** — they build directly with CMake and run without HIP tools.

Non-comparison examples default to `mt` mode only; comparison/visualization examples explicitly run multiple modes.

```bash
# Run a HIP-based example
./examples/01-vecadd-basic/run.sh

# Disable hipcc compilation cache (enabled by default via tools/hipcc_cache.sh)
GPU_MODEL_USE_HIPCC_CACHE=0 ./examples/01-vecadd-basic/run.sh

# Pure C++ examples (no ROCm needed)
cmake --build --preset dev-fast --target gpu_model_chip_design_sweep_demo
./build-ninja/gpu_model_chip_design_sweep_demo

cmake --build --preset dev-fast --target occupancy_analysis_demo
./build-ninja/occupancy_analysis_demo
```

Key examples: 14-chip-design-sweep (hardware parameter sweep across AP count, SMEM size, DRAM latency), 16-occupancy-analysis (occupancy calculation with VGPR/SMEM/block-size sweeps, JSON export), 22-wave32-vs-wave64 (wave32/wave64 occupancy comparison across RDNA and GCN/CDNA configs, text and JSON output).

## Key Scripts

```bash
# Light push gate (fast smoke tests, recommended for daily use)
./scripts/run_push_gate_light.sh

# Full push gate (three parallel pipelines with independent build dirs)
./scripts/run_push_gate.sh

# Execution checks
./scripts/run_exec_checks.sh

# Shared-heavy regression
./scripts/run_shared_heavy_regression.sh

# Real HIP kernel regression
./scripts/run_real_hip_kernel_regression.sh

# ABI regression
./scripts/run_abi_regression.sh

# Scaling regression
./scripts/run_scaling_regression.sh

# Verify trace isolation (GPU_MODEL_DISABLE_TRACE=1)
./scripts/run_disable_trace_smoke.sh

# Quality checks (opt-in: jscpd, lizard, cppcheck; not part of push gate)
./scripts/run_quality_checks.sh

# Install quality tools (lizard, jscpd, cppcheck)
./scripts/install_quality_tools.sh

# Install git hooks (pre-push runs light gate)
./scripts/install_git_hooks.sh
```

### ISA Code Generation

```bash
# Generate GCN ISA opcode tables from definitions
python3 scripts/gen_gcn_full_opcode_table.py
python3 scripts/gen_gcn_isa_db.py

# Report current ISA coverage
python3 scripts/report_isa_coverage.py
```

## Architecture

The codebase follows a five-layer architecture:

```
runtime -> program -> instruction -> execution -> wave
```

The runtime layer itself has an internal structure:

```
HipRuntime (C ABI / LD_PRELOAD) -> ModelRuntime (core) -> ExecEngine (execution chain)
```

`ExecEngine` is part of `ModelRuntime`'s execution chain, not a peer layer. See `docs/runtime-layering.md` for the canonical reference.

### Source Directory Structure

```
src/
├── debug/         # Trace and debug output
│   ├── info/        # DebugInfo metadata
│   ├── recorder/    # Unified debug recorder (shared by st/mt/cycle)
│   ├── timeline/    # Cycle timeline, Perfetto, Google Trace
│   ├── trace/       # Trace events, sinks, formatting (text/jsonl)
│   └── ref/           # Trace format reference templates
├── execution/     # Execution engines (functional/cycle/encoded)
│   ├── functional/   # FunctionalExecEngine (st/mt modes)
│   ├── cycle/        # CycleExecEngine (tick-driven state machine)
│   ├── encoded/      # ProgramObjectExecEngine
│   ├── internal/     # Shared scheduling logic (block_schedule, wave_schedule, etc.)
│   └── stats/        # ProgramCycleStats, ProgramCycleTracker
├── gpu_arch/      # GPU architecture definitions
│   ├── chip_config/   # ArchRegistry, mac500_spec, arch_config JSON loader
│   ├── occupancy/     # OccupancyCalculator, OccupancyReport
│   ├── issue_config/  # Issue timing/limits configuration
│   ├── device/        # GpuArchSpec
│   ├── dpc/           # Data Path Controller definition
│   ├── peu/           # Processing Element Unit definition
│   ├── wave/          # Wave definition
│   └── memory/        # Memory hierarchy types (MemorySpace, MemoryRequest, etc.)
├── instruction/   # Instruction objects and semantic dispatch
│   ├── isa/         # GCN ISA opcode definitions
│   ├── decode/      # Binary decoding
│   ├── semantics/   # Instruction handlers (scalar, vector, memory, branch)
│   └── operand/     # Operand accessors
├── program/       # ProgramObject, ExecutableKernel, EncodedProgramObject
│   ├── encoded/      # Encoded code object representation
│   ├── executable/   # Launch-ready kernel
│   ├── loader/       # AMDGPU object / HIP artifact loading
│   └── program_object/  # Static program representation
├── runtime/
│   ├── config/      # Runtime-specific config (kernarg_packer, runtime_config)
│   ├── exec_engine/ # ExecEngine facade
│   ├── hip_runtime/ # HipRuntime (C ABI / LD_PRELOAD entry)
│   └── model_runtime/
│       ├── core/      # ModelRuntime facade
│       ├── compat/    # Compatibility layering (abi/launch/session)
│       └── module/    # Module loading
├── state/         # Runtime state
│   ├── ap/           # Array Processor state
│   ├── device/       # Device state
│   ├── dpc/          # Data Path Controller state
│   ├── memory/       # Memory state
│   ├── peu/          # Processing Element Unit state
│   ├── register/     # Register files
│   └── wave/         # Wave state
└── utils/         # Pure infrastructure (zero business dependencies)
    ├── config/      # Shared config types (LaunchConfig, KernelArgPack, LaunchRequest, Mapper)
    ├── logging/     # loguru wrapper + LOG macros
    └── math/        # FP conversion, bit operations
```

### Runtime Layer
- `HipRuntime`: HIP compatibility layer (C ABI entry, LD_PRELOAD interposition)
- `ModelRuntime`: Core implementation layer
- `ExecEngine`: Execution controller (part of ModelRuntime's chain, not a peer layer)

Key files:
- `src/runtime/hip_runtime/hip_ld_preload.cpp` - C ABI / LD_PRELOAD entry
- `src/runtime/model_runtime/core/` - ModelRuntime facade

### Program Layer
- `ProgramObject`: Static program representation (`src/program/program_object/`)
- `ExecutableKernel`: Launch-ready kernel (`src/program/executable/`)
- `EncodedProgramObject`: Encoded code object representation (`src/program/encoded/`)
- AMDGPU object / HIP artifact loading (`src/program/loader/`)

### Instruction Layer
- Instruction decoding (`src/instruction/decode/`) and semantic dispatch (`src/instruction/semantics/`)
- GCN encoding definitions (`src/instruction/isa/`)
- Operand accessors (`src/instruction/operand/`)

### Execution Layer
- `FunctionalExecEngine`: Functional execution (st/mt modes)
- `CycleExecEngine`: Naive cycle-level model
- `ProgramObjectExecEngine`: Encoded binary execution
- `WaveContext`: Wave-level execution state

Key files:
- `src/execution/functional_exec_engine.cpp`
- `src/execution/cycle_exec_engine.cpp`
- `src/execution/program_object_exec_engine.cpp`

### Architecture Layer
- `GpuArchSpec`: Architecture parameters (in `src/gpu_arch/device/`)
- `ArchRegistry`: Singleton registry mapping arch name to `GpuArchSpec`. Supports runtime registration via `ArchRegistry::Register(name, spec)`.
- `ArchConfig`: JSON-driven arch config (`src/gpu_arch/chip_config/arch_config/`). Call `RegisterArchConfig(name, spec)` to register a spec built from JSON.
- Device topology modeling
- `src/state/`: Runtime state objects (ap, device, dpc, memory, peu, register, wave)

#### Occupancy Analysis

The occupancy system computes theoretical GPU occupancy from kernel resource usage and arch spec.

Key types (all in `src/gpu_arch/occupancy/`):

| Type | Purpose |
|---|---|
| `KernelResourceUsage` | Input: vgpr/sgpr/agpr counts, shared_mem_bytes, block_size, uses_barrier |
| `OccupancyResult` | Output: max_waves_per_peu, max_blocks_per_ap, occupancy_ratio, wave/block limiting factors |
| `OccupancyLimits` | Per-dimension breakdown: vgpr, sgpr, shared_mem, barrier, hardware limits |
| `DeviceOccupancy` | Scaled-up: total_active_waves/blocks across all APs/PEUs |
| `OccupancyCalculator` | Compute occupancy, sweep VGPR/block-size/shared-memory |
| `OccupancyReport` | Format occupancy as human-readable text or JSON |

Occupancy is computed automatically at launch time when kernel metadata provides VGPR/SGPR counts. Results are emitted to trace output (`[OCCUPANCY]` section in trace.txt, `kernel_snapshot` in trace.jsonl).

#### Arch Config Override

`LaunchRequest::arch_spec_override` allows per-launch arch spec changes without modifying the global registry. This powers the chip-design-sweep example — each variant creates a temporary spec copy, modifies topology/memory/latency fields, and passes it via the override. The `ExecEngine` validates and uses the override transparently. Key fields to set when overriding: `shared_memory_per_ap_bytes`, `dpc_count`, `ap_per_dpc`, `cache_model.dram_latency`, `cycle_resources.resident_block_limit_per_ap`.

## Engineering Constraints (from AGENTS.md)

**Important:** See `AGENTS.md` for the complete engineering constraints. Key points:

### Trace vs Business Logic
- Trace only consumes events; it does NOT participate in business logic decisions
- Behavior must be identical with or without trace enabled
- Disable trace with: `GPU_MODEL_DISABLE_TRACE=1`
- Principle: state change first -> typed event -> trace consumes. Never reverse.

### Cycle Field Semantics
- The `cycle` field in trace outputs is **model time**, NOT real hardware time
- It represents relative ordering, wait intervals, and dependencies
- Do not interpret as physical execution time without calibration
- Functional `cycle` = virtual counter for ordering; Cycle `cycle` = model counter, still not physical time

### Runtime Layering
- `HipRuntime` -> `ModelRuntime` -> `ExecEngine` only
- No independent "interposer module" concept; `hip_interposer.cpp` is historical naming for C ABI entry
- `ModelRuntime` must never depend back on `HipRuntime`

### Functional vs Cycle Models
- Functional: allows st/mt host execution strategies
- Cycle: single unified timing model (no "cycle st" / "cycle mt" variants)
- Cycle model must be tick-driven state machine
- `global_cycle` is the single scheduling time; `wave_cycle` only tracks per-wave accumulation

### Resume / Ready Semantics
- `arrive_resume` = wave is eligible, NOT guaranteed to issue same cycle
- `WaveStep` = actual issue. Gap between resume and step is real scheduling delay
- Functional st: next issue quantum after resume. Functional mt: allows preemption

## Dependencies

Vendored in `third_party/`:
- `loguru` - Logging
- `marl` - Multithreading (fiber-based parallelism)
- `nlohmann/json` - JSON parsing (header-only, fetched via CMake FetchContent, used by arch config loader)
- `gem5` - Reference material (not linked)
- `miaow` - Reference material
- `llvm-project` - Reference material

## Config Files

Arch configs live in `configs/gpu_arch/` as JSON files. Load with `LoadArchConfig(path)` then `RegisterArchConfig(name, spec)`. Example: `configs/gpu_arch/mac500.json` (current default), `configs/gpu_arch/gfx90a.json` (MI250X reference).

## Output Files

- `trace.txt` / `trace.jsonl` - Execution traces with occupancy (kernel_snapshot in JSONL)
- `timeline.perfetto.json` - Timeline for Perfetto UI
- `launch_summary.txt` - Per-kernel cycle stats
- `cycle_report.md` / `cycle_report.json` - Chip design sweep output
- Results written to `results/` or `examples/*/results/`

## Environment Variables

- `GPU_MODEL_DISABLE_TRACE=1` - Disable trace output
- `GPU_MODEL_TEST_PROFILE=full` - Run full test matrix
- `GPU_MODEL_GATE_LIGHT_GTEST_FILTER=...` - Override push gate filter
- `GPU_MODEL_BUILD_DIR=...` - Override build directory detection
- `GPU_MODEL_USE_HIPCC_CACHE=0` - Disable hipcc compilation cache
- `GPU_MODEL_ROCM_PATH=...` - Custom ROCm installation path (default: `/opt/rocm`)
- `GPU_MODEL_QUALITY_STRICT=1` - Treat quality check warnings as gate failures

## Development Workflow

```bash
# Build + test loop (recommended)
cmake --preset dev-fast && cmake --build --preset dev-fast && ./build-ninja/tests/gpu_model_tests

# Light push gate before pushing (also available as pre-push hook via ./scripts/install_git_hooks.sh)
./scripts/run_push_gate_light.sh

# Check quality (not in push gate; requires tools installed via ./scripts/install_quality_tools.sh)
./scripts/run_quality_checks.sh
```

## Renamed Symbols (for reading old docs/code)

- `ModelRuntimeApi` -> `ModelRuntime`
- `RuntimeHooks` -> `HipRuntime`
- `HostRuntime` -> `ExecEngine`
- `HipInterposerState` -> deleted (merged into `HipRuntime`)
- `hip_interposer.cpp` -> `hip_ld_preload.cpp`

## Moved Files (for reading old docs/code)

- `src/arch/` -> removed (functionality split into `src/gpu_arch/` and `src/state/`)
- `src/loader/` -> `src/program/loader/`
- `src/memory/` -> split into `src/gpu_arch/memory/`, `src/state/memory/`, `src/instruction/semantics/memory/`
- `src/gpu_model/` -> removed
- `src/spec/` -> removed
- `runtime/config/launch_config.h` -> `utils/config/launch_config.h`
- `runtime/config/kernel_arg_pack.h` -> `utils/config/kernel_arg_pack.h`
- `runtime/config/launch_request.h` -> `utils/config/launch_request.h`
- `runtime/model_runtime/core/mapper.h` -> `utils/config/mapper.h`
- `runtime/model_runtime/stats/program_cycle_stats.h` -> `execution/stats/program_cycle_stats.h`
- `runtime/model_runtime/stats/program_cycle_tracker.h` -> `execution/stats/program_cycle_tracker.h`
