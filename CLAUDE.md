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

The `dev-fast` preset uses Ninja and outputs to `build-ninja/`. Examples and scripts auto-detect build dir (`build-ninja/` > `build/`, overridable via `GPU_MODEL_BUILD_DIR`). To use the repo's bundled toolchain (ROCm 6.2, hipcc, ccache, mold under `tools/`), run `source scripts/setup_env.sh` first.

### Build System Details

- **C++20** standard (`CMAKE_CXX_STANDARD 20`), extensions off
- `gpu_model` is built as a **shared library** (`libgpu_model.so`); tests and demos link it directly
- `gpu_model_mc_runtime` is a shared library implementing the MACA `mc_*` runtime API over the model; it is built when `<MACA_PATH>/include/mcr/mc_runtime_api.h` exists
- **ASan** auto-enabled in Debug builds (`GPU_MODEL_ENABLE_ASAN`); set to OFF to disable
- **ccache** and **mold** auto-detected and used if available (`GPU_MODEL_ENABLE_MOLD` toggles mold)
- **googletest** v1.15.2 and **nlohmann/json** v3.11.3 fetched via CMake FetchContent
- `gpu_model_hip_ld_preload` shared library is built **only** when `hip/hip_runtime_api.h` exists under `${ROCM_PATH:-/opt/rocm}` (CMake cache var `GPU_MODEL_ROCM_PATH`)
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

# Model-backed MACA runtime API tests (adapted from mcruntime runtime_api)
ctest --test-dir build-ninja -R mc_api --output-on-failure

# Run by test category (see docs/test-matrix.md for full matrix)
./build-ninja/tests/gpu_model_tests --gtest_filter='CycleSmokeTest.*:AsyncMemoryCycleTest.*:SharedBarrierCycleTest.*'
./build-ninja/tests/gpu_model_tests --gtest_filter='HipLdPreloadTest.*:HipRuntimeTest.*:ExecEngineTest.*'
./build-ninja/tests/gpu_model_tests --gtest_filter='InstructionDecoderTest.*:EncodedGcnInstFormatTest.*'
./build-ninja/tests/gpu_model_tests --gtest_filter='ArchConfigTest.*:WaveSizeComparison.*'
```

`GPU_MODEL_TEST_PROFILE=full` also accepts `all`/`1`/`true`; `compat`/`phase1-compat` selects the compatibility gate profile. The test binary defaults to functional `mt`, trace off, and loguru off (see `tests/test_main.cpp`); tests that need trace set `GPU_MODEL_DISABLE_TRACE=0` themselves.

## Examples

All HIP examples have been converted to MACA: examples 01-15 compile `.cu` sources with `mxcc` and run on C500. Examples 01-04 additionally extract the device `.text` and execute it in the functional model for `st`/`mt`/`cycle` with `trace.txt`/`trace.jsonl`/`timeline.perfetto.json`/`launch_summary.txt` under `results/<mode>/`; their original HIP validation strings are preserved. Examples 05-13 and 15 use the MACA runtime path (`examples/common/run_maca_example.sh`). Example 23 is an xcore/mxcc runtime-only saxpy case. Examples 14, 16-22 remain **pure C++** CMake targets.

Each `examples/*/run.sh` hard-codes the modes it exercises: most non-comparison examples run `mt`, example 01 currently runs `cycle`, examples 11-13 exercise multiple modes, and examples 15, 17-22 run `cycle` only.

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

# Examples 17-22 are pure C++ too; build targets first, then run their run.sh
cmake --build --preset dev-fast --target gpu_model_cycle_validation_kernels gpu_model_wave32_vs_wave64_demo
./examples/17-cycle-validation/run.sh
./examples/22-wave32-vs-wave64/run.sh
```

Key examples: 14-chip-design-sweep (hardware parameter sweep across AP count, SMEM size, DRAM latency), 16-occupancy-analysis (occupancy calculation with VGPR/SMEM/block-size sweeps, JSON export), 17-cycle-validation (six kernels with expected-cycle checks), 18-cycle-anti-patterns (good/bad kernel pairs), 19-operator-optimization (global-memory coalescing), 20-hardware-architecture-exploration (AP/SMEM/DRAM sweep), 21-compiler-optimization (waitcnt/FMA/loop-unroll), 22-wave32-vs-wave64 (wave32/wave64 occupancy comparison across RDNA and GCN/CDNA configs, text and JSON output).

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

# Full upstream mcruntime runtime_api matrix against the model (mxcc + LD_PRELOAD)
./scripts/run_upstream_mc_api_tests.sh

# Vendor MC_API_Test runtimeApi suite against the model (mxcc + LD_PRELOAD)
./scripts/run_mc_api_test_suite.sh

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

These scripts regenerate the checked-in tables under `src/instruction/decode/encoded/internal/` (`generated_encoded_gcn_full_opcode_table.*`, `generated_encoded_gcn_inst_db.*`); don't hand-edit those. Adding a new instruction means: update `encoded_gcn_encoding_def.cpp`, implement and register a semantic handler under `src/instruction/semantics/`, then add tests — see `.claude/skills/adding-gcn-instructions.md`.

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
│   ├── chip_config/   # ArchRegistry, xcore1000_spec, arch_config JSON loader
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
- `WaveContext`: Wave-level execution state (`src/state/wave/wave_runtime_state.h`)

Key files:
- `src/execution/functional/functional_exec_engine.cpp`
- `src/execution/cycle/cycle_exec_engine.cpp`
- `src/execution/encoded/program_object_exec_engine.cpp`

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

Wave size comes from `GpuArchSpec::wave_size` (default 64; RDNA configs use 32), and `waves_per_block = ceil(block_size / wave_size)`. Wave data structures are sized for `kMaxWaveSize = 64` (`src/gpu_arch/wave/wave_def.h`); `Mapper` rejects a spec with `wave_size > 64`. Wave32 coverage lives in `ArchConfigTest.*` / `WaveSizeComparison.*` tests and example 22.

Occupancy is computed automatically at launch time when kernel metadata provides VGPR/SGPR counts. Results are emitted to trace output (`[OCCUPANCY]` section in trace.txt, `kernel_snapshot` in trace.jsonl).

#### Arch Config Override

`LaunchRequest::arch_spec_override` allows per-launch arch spec changes without modifying the global registry. This powers the chip-design-sweep example — each variant creates a temporary spec copy, modifies topology/memory/latency fields, and passes it via the override. The `ExecEngine` validates and uses the override transparently. Key fields to set when overriding: `shared_memory_per_ap_bytes`, `dpc_count`, `ap_per_dpc`, `cache_model.dram_latency`, `cycle_resources.resident_block_limit_per_ap`.

#### MetaX xcore Family

`src/gpu_arch/xcore/` defines `XcoreGeneration` (`xcore1000`, `xcore1500`, `xcore1600`, `xcore2500`) and `XcoreArchProfile`. Only **xcore1000** (C500 / MAP500) is supported. `xcore1500` (C600), `xcore1600` (C600U), and `xcore2500` (C700) are registered with `supported == false`; they return no `GpuArchSpec` and no ISA table. Market aliases: `c500` -> xcore1000, `c600` -> xcore1500, `c600u` -> xcore1600, `c700` -> xcore2500.

The MAP500 golden ISA lives in `docs/architecture/xcore1000/map500_ISA_golden_v1.5.xlsx` (572 instructions, 11 encodings). Regenerate all checked-in artefacts with `python3 tools/xcore_isa/extract_map500_isa.py` and verify with `--check`. Outputs: `configs/isa/xcore1000/map500_isa_v1.5.json`, `map500_isa_coverage.json`, `map500_isa_index.csv`, `src/instruction/decode/xcore/internal/generated_xcore1000_isa_table.{h,cpp}`, and the readable reference under `docs/architecture/xcore1000/isa/` (including `opcode-classification.md` with operation/data-type/width/operand-schema details). See `docs/architecture/xcore1000/README.md` for the generation matrix, verified C500 device facts, and launch-ABI notes.

The compiler-visible view is cross-checked against the MetaXGPU LLVM backend for xcore1000 only. Regenerate with `python3 tools/xcore_isa/extract_metaxgpu_backend.py` and verify with `--check`; outputs are `configs/isa/xcore1000/metaxgpu_backend.json`, `metaxgpu_backend_isa.csv`, and `docs/architecture/xcore1000/llvm-metaxgpu-backend.md`. The extract reports 598 LLVM mnemonics vs 572 golden instructions (570 common, 0 opcode mismatches for common instructions) plus register/scheduler/async-counter facts. Later generations are intentionally left blank.

The native `gpu_model::xcore` decoder covers all 572 golden opcodes (`DecodeCoverageTest`), including GVM segment disambiguation and SHFL extension dwords. Operand variants (`streg`/`mtreg`/`inline`/`const`/`shuffle`) are covered by `OperandCoverageTest`, and every golden opcode has an execution path (`ExecutionCoverageTest`). Functional execution passes the xcore examples through the `MacaRuntime` path; verify with `./build-ninja/tests/gpu_model_tests --gtest_filter='DecodeCoverageTest.*:ExecutionCoverageTest.*:OperandCoverageTest.*:VecaddTest.*:ExampleKernelsTest.*:GenericExecutionTest.*:MacaDeviceImageLoaderTest.*:MacaRuntimeTest.*'` and `./build-ninja/gpu_model_examples_demo`.

`MacaDeviceImageLoader` parses `elf64-metaxgpu` `.text`, the MetaX `.note` (`macahca.version`, `.macahca_kernel` args/resources, `kd_symbol`) and the 64-byte `.kd` descriptor (`kernel_object_t`/`mxc.h` bitfields, including `enable_setup_of_stregs`). `MacaRuntime` mirrors `mcModuleGetFunction`/`mcFuncGetAttributes` and derives kernarg layout, hidden arguments, static shared memory and `max_block_size` validation from that metadata. The xcore functional backend supports 1D/2D/3D launches, HSA-style dispatch packets, multi-wave blocks with barrier rendezvous, dynamic shared memory and the xmsk/cmsk/smsk register aliases; `MacaDeviceImageLoaderTest`/`MacaRuntimeTest` cover the vecadd, shared-reverse, 2D sm_copy, conditional-multibarrier, dynamic-shared-sum and block-reduce kernels. Cycle execution remains a separate gap.

`examples/common/run_mxcc_pipeline.sh` compiles validated CUDA-style programs with real `mxcc`, runs them on C500, extracts `elf64-metaxgpu` device images, and executes four kernels through `MacaRuntime -> ModelRuntime -> ExecEngine -> XcoreFunctionalExecEngine` via `gpu_model_examples_demo --device-root`. It requires `MACA_PATH`, `CUDA_PATH`, `mxcc`, and `mxobjdump-open`.

`MacaDeviceImageLoader` also accepts `.mcfb` / `.mc_fatbin` Clang offload bundles and selects the `maca-mxc-metax-macahca--*` ELF entry. `gpu_model_mc_runtime` exposes the model through the real `mc_runtime_api` subset (memory, streams, `mcModuleLoad`/`mcModuleGetFunction`/`mcModuleLaunchKernel` with `MC_LAUNCH_PARAM_BUFFER`, device properties and attributes). It also serves compiler-generated `<<<>>>` launches: `__mcRegisterFatBinary`/`__mcRegisterFunction` capture the embedded fatbin, `__mcPush/PopCallConfiguration` carry grid/block/shared/stream, and `mcLaunchKernel(stub, ...)` resolves the host stub to the device kernel. Graphs and stream capture (`mcStreamBeginCapture`/`EndCapture`, manual graph nodes, `mcGraphInstantiate`/`Launch`) execute synchronously on the model. Because `libmccompiler.so` also exports the registration hooks, the CTest tests preload the shim with `LD_PRELOAD`. The adapted `mcruntime` memory, moduleload, device/attribute, fatbin-module, implicit vectoradd, stream and graph tests live under `tests/maca_api/` (`ctest -R mc_api`); `scripts/run_upstream_mc_api_tests.sh` builds and runs the full upstream `runtime_api` suite (28 PASS / 16 unsupported / 5 upstream build failures); `scripts/run_mc_api_test_suite.sh` covers the vendor `MC_API_Test` runtimeApi tree (57 PASS / 70 fail on model limits / 12 upstream build failures).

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

Arch configs live in `configs/gpu_arch/` as JSON files. Load with `LoadArchConfig(path)` (or `LoadArchConfigFromString`) then `RegisterArchConfig(name, spec)`; missing fields fall back to `GpuArchSpec` defaults. Available configs:
- `xcore1000.json` — current default, wave64; also registered as `xcore1000` and `c500` (verified MetaX C500 topology: 104 AP = 8 DPC × 13 AP, 4 PEU/AP)
- `gfx90a.json` — MI250X reference, wave64
- `gfx1100.json` — RDNA3, wave32
- `gfx1201.json` — RDNA4, wave32

## Output Files

- `trace.txt` / `trace.jsonl` - Execution traces with occupancy (kernel_snapshot in JSONL); `trace.txt` has `[RUN]` / `[KERNEL]` / `[EVENTS]` / `[SUMMARY]` sections, and `[RUN]` records the model env + command line for reproducibility
- `GPU_MODEL_TRACE_DIR` overrides the trace output directory (example runners set it per mode: `results/<mode>/`)
- `timeline.perfetto.json` - Timeline for Perfetto UI
- `launch_summary.txt` - Per-kernel cycle stats
- `cycle_report.md` / `cycle_report.json` - Chip design sweep output
- Results written to `results/` or `examples/*/results/`

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `GPU_MODEL_DISABLE_TRACE=1` | Disable trace output (test binary defaults to disabled) |
| `GPU_MODEL_TRACE_DIR=...` | Trace artifact output directory |
| `GPU_MODEL_EXECUTION_MODE=functional\|cycle` | Select execution engine |
| `GPU_MODEL_FUNCTIONAL_MODE=st\|mt` | Select functional execution strategy |
| `GPU_MODEL_FUNCTIONAL_WORKERS=N` | MT worker count (default: 90% of hardware threads) |
| `GPU_MODEL_TEST_PROFILE=full` | Run full test matrix (`all`/`1`/`true`; `compat` for compat profile) |
| `GPU_MODEL_GATE_LIGHT_GTEST_FILTER=...` | Override push gate filter |
| `GPU_MODEL_BUILD_DIR=...` | Override build directory detection |
| `GPU_MODEL_USE_HIPCC_CACHE=0` | Disable hipcc compilation cache |
| `GPU_MODEL_HIP_OFFLOAD_ARCH=...` | Offload arch for example HIP compilation (default: `gfx90a`) |
| `GPU_MODEL_ROCM_PATH=...` | Custom ROCm installation path (default: `/opt/rocm`) |
| `GPU_MODEL_EXAMPLE_MODES=...` | Override modes for the example 13 comparison |
| `GPU_MODEL_QUALITY_STRICT=1` | Treat quality check warnings as gate failures |
| `GPU_MODEL_DISABLE_LOGURU=0` / `GPU_MODEL_LOG_LEVEL=...` | Enable/configure loguru logging |

## Documentation

`docs/README.md` is the doc index; it distinguishes current specs from analysis snapshots. Key current docs:
- `docs/runtime-layering.md` — canonical runtime layering
- `docs/test-matrix.md` — test categories and gtest filters
- `docs/trace-structured-output.md` — trace.txt/jsonl section and field reference
- `docs/wave32-vs-wave64-research.md` — wave32 vs wave64 background and measurements

Completed plans, stage specs, and agent/tool logs are intentionally not kept in-repo; distill durable decisions into the current docs above.

## Project Guides

Reusable project-local guides in `.claude/skills/` (read directly):
- `building-and-testing.md` — build/test commands, outputs, environment variables
- `adding-gcn-instructions.md` — end-to-end workflow for adding GCN ISA instructions (encoding def → semantic handler → registry → tests)

## Development Workflow

```bash
# Optional: put the repo's bundled toolchain (ROCm 6.2, hipcc, ccache, mold) on PATH
source scripts/setup_env.sh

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
