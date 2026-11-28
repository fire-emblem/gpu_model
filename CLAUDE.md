# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`gpu_model` is a lightweight C++ functional and naive cycle model for MetaX MACA
(xcore1000 / C500 / MAP500) GPU kernels. It executes mxcc-compiled
`elf64-metaxgpu` device images without real GPU hardware, supporting:

- Operator library optimization
- Compiler codegen comparison
- Hardware parameter evaluation (topology, occupancy, cycle timing)
- MACA kernel behavior verification

The repository is **MACA-only**. The previous non-MACA backend (runtime, ISA
table, loaders, tests, examples, arch configs and build plumbing) was removed
in W7. Do not reintroduce it; new work targets the `mc_*` MC API and xcore1000.

## Build Commands

```bash
# Recommended: using presets (faster, Ninja backend)
cmake --preset dev-fast
cmake --build --preset dev-fast

# Standard CMake flow
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
```

The `dev-fast` preset uses Ninja and outputs to `build-ninja/`. Examples and
scripts auto-detect the build dir (`build-ninja/` > `build/`, overridable via
`GPU_MODEL_BUILD_DIR`). `source scripts/setup_env.sh` adds the repo-local
ccache/mold tools to `PATH` and reports `MACA_PATH`; it does not set up a
GPU-driver or compiler toolchain. The model and `gpu_model_tests` build and run
without `MACA_PATH`.

### Build System Details

- **C++20** standard (`CMAKE_CXX_STANDARD 20`), extensions off
- `gpu_model` is built as a **shared library** (`libgpu_model.so`); tests and demos link it directly
- `gpu_model_mc_runtime` is a shared library implementing the MACA `mc_*` runtime API over the model; it is built only when `<MACA_PATH>/include/mcr/mc_runtime_api.h` exists
- Demos: `occupancy_analysis_demo` (example 16) and `gpu_model_examples_demo` (examples 01-04 model runs)
- **ASan** auto-enabled in Debug builds (`GPU_MODEL_ENABLE_ASAN`); set to OFF to disable
- **ccache** and **mold** auto-detected and used if available (`GPU_MODEL_ENABLE_MOLD` toggles mold)
- **googletest** v1.15.2 and **nlohmann/json** v3.11.3 fetched via CMake FetchContent
- Library targets compile with `-Wall -Wextra -Wpedantic -Werror`
- Test target (`gpu_model_tests`) compiles with warnings **without** `-Werror`
- Current `gpu_model_tests`: **104 cases / 22 suites**

## Test Commands

```bash
# Run all tests (use build-ninja path if using preset)
./build-ninja/tests/gpu_model_tests

# Run the xcore ISA + MACA runtime subset
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='DecodeCoverageTest.*:ExecutionCoverageTest.*:OperandCoverageTest.*:VecaddTest.*:SharedMemoryTest.*:FmaTest.*:AtomicTest.*:CycleTimingTest.*:ExampleKernelsTest.*:GenericExecutionTest.*:MacaDeviceImageLoaderTest.*:MacaRuntimeTest.*'

# Run single suite / test
./build-ninja/tests/gpu_model_tests --gtest_filter=MacaRuntimeTest.*
./build-ninja/tests/gpu_model_tests --gtest_filter=DecodeCoverageTest.TableCoversEveryGoldenInstruction

# Model-backed MACA runtime API tests (mc_* ABI)
ctest --test-dir build-ninja -R mc_api --output-on-failure

# Light / full push gates
./scripts/run_push_gate_light.sh
./scripts/run_push_gate.sh
```

Test categories (see `docs/test-matrix.md` for the full matrix):

```bash
# xcore ISA decode/execution (12 suites / 44 cases)
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='DecodeCoverageTest.*:ExecutionCoverageTest.*:OperandCoverageTest.*:VecaddTest.*:SharedMemoryTest.*:FmaTest.*:AtomicTest.*:CycleTimingTest.*:ExampleKernelsTest.*:GenericExecutionTest.*:MacaDeviceImageLoaderTest.*:MacaRuntimeTest.*'
# arch + occupancy (5 + 3 suites / 14 + 30 cases)
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='ArchRegistryTest.*:ArchProfileTest.*:GenerationTest.*:GpuArchSpecTest.*:TopologyDefaultsTest.*:OccupancyCalculatorTest.*:ArchConfigTest.*:WaveSizeComparison.*'
# ISA table + mapper (1 + 1 suites / 12 + 4 cases)
./build-ninja/tests/gpu_model_tests --gtest_filter='IsaTableTest.*:MapperTest.*'
```

The test binary defaults to functional `mt`, trace off, and loguru off (see
`tests/test_main.cpp`); tests that need trace enable it themselves via
`GPU_MODEL_DISABLE_TRACE=0`.

## Examples

The remaining examples are MACA programs (01-10, 12, 13, 15, 23) plus one pure
C++ occupancy demo (16). Examples 11, 14 and 17-22 were removed together with
the previous backend.

- **01-04** (`run_mxcc_case.sh`): compile with `mxcc`, run on C500 when the
  toolchain is present, extract the device ELF, then execute the kernel in the
  model in `st`/`mt`/`cycle`; without `mxcc`/`MACA_PATH`/`CUDA_PATH` they fall
  back to the committed `.device.elf` fixtures. Artifacts:
  `results/<mode>/{stdout.txt,trace.txt,trace.jsonl,timeline.perfetto.json,launch_summary.txt}`.
- **05-10, 12, 13, 15, 23** (`run_maca_example.sh`): compile and run on C500;
  these require `MACA_PATH`, `CUDA_PATH` and `mxcc`. They do not produce model
  traces.
- **16**: pure C++ `occupancy_analysis_demo` (built-in xcore1000 spec or JSON config).

```bash
# MACA examples with model st/mt/cycle execution (01-04)
./examples/01-vecadd-basic/run.sh
./examples/02-fma-loop/run.sh
./examples/03-shared-reverse/run.sh
./examples/04-atomic-reduction/run.sh

# Compiled/run on C500 only (requires MACA toolchain)
./examples/05-softmax-reduction/run.sh
./examples/15-sm-copy/run.sh
./examples/23-saxpy/run.sh

# Pure C++ occupancy analysis
cmake --build --preset dev-fast --target occupancy_analysis_demo
./build-ninja/occupancy_analysis_demo --arch xcore1000
./examples/16-occupancy-analysis/run.sh

# Model demo over the committed 01-04 device fixtures
./build-ninja/gpu_model_examples_demo \
  [--case vecadd|fma_loop|shared_reverse|atomic_reduction|all] \
  [--mode st|mt|cycle] [--device-root DIR] [--trace-dir DIR]

# mxcc compile + C500 run + device-ELF extraction + model execution (01-04 and 23)
./examples/common/run_mxcc_pipeline.sh
```

`examples/common/run_mxcc_pipeline.sh` requires `MACA_PATH`, `CUDA_PATH`,
`mxcc` and `mxobjdump-open`; set `GPU_MODEL_DISABLE_RUNTIME=1` to force the
01-04 fixture fallback.

## Key Scripts

```bash
# Light push gate (recommended for daily use): xcore/MACA smoke + mc_api ctest
./scripts/run_push_gate_light.sh

# Full push gate: full gpu_model_tests + mc_api ctest + MACA examples 01-04
# (examples are skipped when the mxcc/C500 toolchain is unavailable)
./scripts/run_push_gate.sh

# Verify results are unchanged with trace disabled
./scripts/run_disable_trace_smoke.sh

# Full upstream mcruntime runtime_api matrix against the model (mxcc + model shim)
./scripts/run_upstream_mc_api_tests.sh

# Vendor MC_API_Test runtimeApi suite against the model (mxcc + LD_PRELOAD shim)
./scripts/run_mc_api_test_suite.sh

# Quality checks (opt-in: jscpd, lizard, cppcheck; not part of push gate)
./scripts/run_quality_checks.sh
./scripts/install_quality_tools.sh

# Install git hooks (pre-push runs the light gate)
./scripts/install_git_hooks.sh

# C500 clock64 cycle-model calibration (requires mxcc + an idle C500)
./tools/cycle_calibration/run_calibration.sh 2026-11-29-c500-gpu0
```

### ISA Code Generation

The xcore1000 golden ISA lives in
`docs/architecture/xcore1000/map500_ISA_golden_v1.5.xlsx` (572 instructions,
11 encodings). Regenerate all checked-in artifacts with:

```bash
python3 tools/xcore_isa/extract_map500_isa.py           # regenerate
python3 tools/xcore_isa/extract_map500_isa.py --check   # verify committed artifacts

python3 tools/xcore_isa/extract_metaxgpu_backend.py           # LLVM MetaXGPU view
python3 tools/xcore_isa/extract_metaxgpu_backend.py --check
```

Outputs: `configs/isa/xcore1000/map500_isa_v1.5.json`,
`map500_isa_coverage.json`, `map500_isa_index.csv`,
`src/instruction/decode/xcore/internal/generated_xcore1000_isa_table.{h,cpp}`,
`src/instruction/decode/xcore/generated_xcore1000_opcodes.{h,cpp}`, plus the
readable reference under `docs/architecture/xcore1000/isa/`.

Do not hand-edit the generated tables. Adding or changing an instruction means
updating the golden workbook, rerunning the extractors, and extending the
native execution path in `src/xcore/xcore_machine.cpp`; `DecodeCoverageTest`,
`ExecutionCoverageTest` and `OperandCoverageTest` are the coverage gates.

## Architecture

The repository follows a MACA-only pipeline:

```
mc_* MC API (gpu_model_mc_runtime, optional)
  -> MacaRuntime
  -> ModelRuntime
  -> ExecEngine
  -> XcoreFunctionalExecEngine -> xcore::Machine (functional st/mt or cycle)
```

`ExecEngine` is part of the execution chain invoked by `ModelRuntime`, not a
separate runtime facade. See `docs/runtime-layering.md` for the canonical
reference.

### Source Directory Structure

```
src/
├── debug/         # Trace and debug output
│   ├── ref/         # Trace format reference templates
│   ├── recorder/    # Unified debug recorder (functional/cycle)
│   ├── timeline/    # Cycle timeline, Perfetto, Google Trace
│   └── trace/       # Trace events, sinks, snapshot/artifact recording
├── execution/     # Execution backend
│   ├── xcore/       # XcoreFunctionalExecEngine (launch adapter)
│   ├── internal/    # Functional block worker pool, timing config
│   └── stats/       # ProgramCycleStats
├── gpu_arch/      # GPU architecture definitions
│   ├── chip_config/   # ArchRegistry, xcore1000_spec, arch_config JSON loader
│   ├── occupancy/     # OccupancyCalculator, OccupancyReport
│   ├── issue_config/  # Issue timing/limits configuration
│   ├── device/        # GpuArchSpec
│   ├── dpc/           # Data Path Controller definition
│   ├── peu/           # Processing Element Unit definition
│   ├── wave/          # Wave definition
│   ├── memory/        # Memory hierarchy types (pool, space, arrive kind)
│   └── xcore/         # XcoreGeneration / XcoreArchProfile
├── instruction/
│   └── decode/xcore/  # MAP500 ISA table + native binary decoder
├── program/       # MACA program representation
│   ├── loader/       # MacaDeviceImageLoader (elf64-metaxgpu / .mcfb)
│   └── maca/         # MacaKernel metadata
├── runtime/
│   ├── config/      # Runtime config + env overrides
│   ├── exec_engine/ # ExecEngine facade, occupancy/timing/trace orchestration
│   ├── maca_runtime/ # MacaRuntime facade + mc_* MC API entry
│   └── model_runtime/
│       └── core/      # ModelRuntime facade (memory/device/launch)
├── state/         # Runtime state
│   ├── device/       # Device runtime state
│   └── memory/       # MemorySystem (pools, mapped host memory)
├── utils/         # Pure infrastructure (zero business dependencies)
│   ├── config/      # LaunchConfig, KernelArgPack, Mapper, execution mode
│   ├── logging/     # loguru wrapper + LOG macros
│   └── math/        # FP conversion, bit operations
└── xcore/         # xcore::Machine: functional st/mt and tick-driven cycle
```

### Runtime Layer

- **MC API**: `src/runtime/maca_runtime/mc_runtime_api.cpp` implements the
  `mc_*` C ABI subset over `MacaRuntime`; built as the optional
  `gpu_model_mc_runtime` shim.
- **MacaRuntime**: `src/runtime/maca_runtime/maca_runtime.h` loads
  `elf64-metaxgpu` images, exposes mcModuleGetFunction/mcFuncGetAttributes
  equivalents, packs kernargs/hidden args/static shared memory, and launches.
- **ModelRuntime**: `src/runtime/model_runtime/core/` owns device state,
  memory, reset, and forwards launches to `ExecEngine`.
- **ExecEngine**: `src/runtime/exec_engine/` validates launches, resolves the
  xcore1000 spec, computes occupancy, emits trace snapshots/events, resolves
  cycle timing, and dispatches to the xcore execution backend.

### Program and Instruction Layers

- `MacaKernel` (`src/program/maca/maca_kernel.h`) carries kernel name,
  code address, kernarg layout, hidden-argument layout, and resource metadata.
- `MacaDeviceImageLoader` (`src/program/loader/`) parses `elf64-metaxgpu`
  `.text`, the MetaX `.note` (`macahca.version`, `.macahca_kernel`
  args/resources, `kd_symbol`) and the 64-byte `.kd` descriptor
  (`kernel_object_t`/`mxc.h` bitfields, including `enable_setup_of_stregs`).
  It also accepts `.mcfb` / `.mc_fatbin` bundles and selects the
  `maca-mxc-metax-macahca--*` ELF entry.
- The native xcore decoder (`src/instruction/decode/xcore/`) covers all 572
  golden opcodes, including GVM segment disambiguation and SHFL extension
  dwords. Operand variants (`streg`/`mtreg`/`inline`/`const`/`shuffle`) are
  covered by `OperandCoverageTest`; every golden opcode has an execution path
  (`ExecutionCoverageTest`).

### Execution Layer

`XcoreFunctionalExecEngine` (`src/execution/xcore/`) adapts a
`MacaLaunchRequest` and runs `xcore::Machine` (`src/xcore/xcore_machine.{h,cpp}`).

- **Functional st**: serial block loop; deterministic reference semantics.
- **Functional mt**: blocks are distributed over the shared
  `GlobalFunctionalWorkerPool`; results match st. Worker count comes from
  `GPU_MODEL_FUNCTIONAL_WORKERS` (default: 90% of hardware threads).
- **Cycle**: tick-driven, single global model cycle. Blocks are distributed
  round-robin over the APs (`block_id % ap_count`, 104 for xcore1000) and run
  AP-parallel with per-AP serial blocks; within a block, ready waves issue
  round-robin up to `issue_width`, with GVM/LDU/BSM latency queues, `ARRIVE`
  waits and `BARRIER` rendezvous. Per-class issue/result timing and a
  per-wave register scoreboard gate issue; the default issue cadence/result
  latencies are calibrated from C500 `clock64` runs (2026-11-29,
  `tools/cycle_calibration/`). Cycle values are **model time**, not physical
  time. See `docs/cycle-model.md` for the contract, the GCN-derived parameter
  audit and the calibration results. Trace events: `WaveLaunch`,
  `WaveStep`, `Barrier`, `WaveExit`.
- Kernels execute the **module-wide `.text`** at the symbol's entry offset, so
  non-inlined device functions reached with `get_pc`/`set_pc` work; zero words
  between functions are skipped as alignment padding by the decoder.

Static and dynamic shared memory, 1D/2D/3D launches, HSA-style dispatch
packets and the xmsk/cmsk/smsk register aliases are modeled.

### Architecture Layer

- `GpuArchSpec` (`src/gpu_arch/device/`) holds topology, resource limits,
  cache/timing and cycle-resource parameters.
- `ArchRegistry` maps names to specs. Only **xcore1000** is supported; `c500`
  is an alias. `xcore1500` (C600), `xcore1600` (C600U) and `xcore2500` (C700)
  are registered with `supported == false` and return no spec/ISA table.
- `ArchConfig` (`src/gpu_arch/chip_config/arch_config/`) loads JSON specs:
  `configs/gpu_arch/xcore1000.json` (verified C500 topology: 104 AP =
  8 DPC × 13 AP, 4 PEU/AP).
- `Mapper` (`src/utils/config/mapper.h`) places blocks on APs and waves on PEUs;
  wave size comes from `GpuArchSpec::wave_size` (xcore1000: 64).

#### Occupancy Analysis

The occupancy system computes theoretical GPU occupancy from kernel resource
usage and arch spec.

| Type | Purpose |
|---|---|
| `KernelResourceUsage` | Input: vgpr/sgpr/agpr counts, shared/private bytes, block size, barrier use |
| `OccupancyResult` | Output: max_waves_per_peu, max_blocks_per_ap, occupancy_ratio, limiting factors |
| `OccupancyLimits` | Per-dimension breakdown: vgpr, sgpr, shared_mem, barrier, hardware limits |
| `DeviceOccupancy` | Scaled-up: total active waves/blocks across APs/PEUs |
| `OccupancyCalculator` | Computes occupancy and sweeps VGPR/block-size/shared-memory |
| `OccupancyReport` | Text/JSON formatting |

`ExecEngine` derives resource usage from `MacaKernel` metadata
(`mtreg_count` → VGPR, `streg_count` → SGPR, shared/private bytes) and computes
occupancy at launch. Results are emitted to `[OCCUPANCY]` in `trace.txt` and to
`kernel_snapshot` in `trace.jsonl`. The calculator is wave-size generic and
synthetic wave32 specs are covered by `ArchConfigTest` / `WaveSizeComparison`.

### MetaX xcore Family

`src/gpu_arch/xcore/` defines `XcoreGeneration` (`xcore1000`, `xcore1500`,
`xcore1600`, `xcore2500`) and `XcoreArchProfile`. Only xcore1000 (C500 /
MAP500) is supported; later generations keep the interface but no spec/ISA
table. Market aliases: `c500` -> xcore1000, `c600` -> xcore1500,
`c600u` -> xcore1600, `c700` -> xcore2500.

The compiler-visible view is cross-checked against the MetaXGPU LLVM backend
for xcore1000 only (`tools/xcore_isa/extract_metaxgpu_backend.py`). It reports
598 LLVM mnemonics vs 572 golden instructions (570 common, 0 opcode mismatches
for common instructions) plus register/scheduler/async-counter facts. See
`docs/architecture/xcore1000/README.md` and
`docs/architecture/xcore1000/llvm-metaxgpu-backend.md`.

`gpu_model_mc_runtime` exposes the model through the real `mc_runtime_api`
subset (memory, streams, `mcModuleLoad`/`mcModuleGetFunction`/
`mcModuleLaunchKernel` with `MC_LAUNCH_PARAM_BUFFER`, device properties and
attributes). It also serves compiler-generated `<<<>>>` launches:
`__mcRegisterFatBinary`/`__mcRegisterFunction` capture the embedded fatbin,
`__mcPush/PopCallConfiguration` carry grid/block/shared/stream, and
`mcLaunchKernel(stub, ...)` resolves the host stub to the device kernel. Graphs
and stream capture execute synchronously on the model. Because
`libmccompiler.so` also exports the registration hooks, the CTest tests preload
the shim with `LD_PRELOAD`. The adapted tests live under `tests/maca_api/`
(`ctest -R mc_api`).

## Engineering Constraints (from AGENTS.md)

**Important:** See `AGENTS.md` for the complete engineering constraints. Key points:

### Trace vs Business Logic
- Trace only consumes typed events; it does NOT participate in business logic decisions
- Behavior must be identical with or without trace enabled
- Disable default trace with: `GPU_MODEL_DISABLE_TRACE=1`
- Principle: state change first -> typed event -> trace consumes. Never reverse.

### Cycle Field Semantics
- The `cycle` field in trace outputs is **model time**, NOT real hardware time
- It represents relative ordering, wait intervals, and dependencies
- Do not interpret as physical execution time without calibration
- Functional `cycle` = virtual counter for ordering; Cycle `cycle` = model counter, still not physical time

### Runtime Layering
- MC API -> MacaRuntime -> ModelRuntime -> ExecEngine only
- `ModelRuntime` must never depend back on `MacaRuntime` or the MC API shim
- No independent interposer/compatibility-layer concept beyond the MC API entry

### Functional vs Cycle Models
- Functional: allows st/mt host execution strategies
- Cycle: single unified timing model (no "cycle st" / "cycle mt" variants)
- Cycle model must be tick-driven
- Cycle mode serializes blocks; it is a naive timing model, not a calibrated hardware model

### Ready / Issue Semantics
- A wave becomes eligible when its `ready` cycle is reached; eligibility does NOT guarantee issue
- `WaveStep` is the authoritative issue fact; the gap between ready and issue is real model scheduling delay
- Functional st: serial block execution, deterministic. Functional mt: block-level parallelism over the worker pool

## Dependencies

Vendored / fetched:
- `loguru` - Logging
- `nlohmann/json` - JSON parsing (header-only, fetched via CMake FetchContent, used by arch config loader)
- `googletest` v1.15.2 - Tests (FetchContent)
- `gem5`, `miaow`, `llvm-project` - Reference material (not linked)
- `marl` - Vendored reference material (not linked by the current build)

## Config Files

Arch configs live in `configs/gpu_arch/` as JSON files. Load with
`LoadArchConfig(path)` (or `LoadArchConfigFromString`) then
`RegisterArchConfig(name, spec)`; missing fields fall back to `GpuArchSpec`
defaults.

- `xcore1000.json` — current default, wave64; also registered as `xcore1000`
  and `c500` (verified MetaX C500 topology: 104 AP = 8 DPC × 13 AP, 4 PEU/AP)

ISA data lives under `configs/isa/xcore1000/` (golden JSON, coverage, index CSV,
LLVM backend view).

## Output Files

- `trace.txt` / `trace.jsonl` - Execution traces with occupancy
  (`kernel_snapshot` in JSONL); `trace.txt` has `[RUN]` / `[MODEL_CONFIG]` /
  `[KERNEL]` / `[EVENTS]` / `[SUMMARY]` sections, and `[RUN]` records the model
  env + command line for reproducibility
- `GPU_MODEL_TRACE_DIR` overrides the trace output directory (example runners
  set it per mode: `results/<mode>/`)
- `timeline.perfetto.json` - Timeline for Perfetto UI
- `launch_summary.txt` - Per-kernel model-cycle stats
- Results written to `results/` or `examples/*/results/`

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `GPU_MODEL_DISABLE_TRACE=1` | Disable default trace output (test binary default); `=0` enables env-driven MC API trace with `GPU_MODEL_TRACE_DIR` |
| `GPU_MODEL_TRACE_DIR=...` | Trace artifact output directory |
| `GPU_MODEL_EXECUTION_MODE=functional\|cycle` | Select execution mode for MC API launches |
| `GPU_MODEL_FUNCTIONAL_MODE=st\|mt` | Select functional execution strategy |
| `GPU_MODEL_FUNCTIONAL_WORKERS=N` | MT worker count (default: 90% of hardware threads) |
| `GPU_MODEL_BUILD_DIR=...` | Override build directory detection |
| `GPU_MODEL_DISABLE_RUNTIME=1` | Make examples 01-04 use committed fixtures instead of mxcc/C500 |
| `GPU_MODEL_EXAMPLES_OUT=...` | Output dir for `run_mxcc_pipeline.sh` |
| `GPU_MODEL_DISABLE_LOGURU=0` / `GPU_MODEL_LOG_LEVEL=...` / `GPU_MODEL_LOG_FILE=...` / `GPU_MODEL_LOG_MODULES=...` | Loguru logging |
| `GPU_MODEL_QUALITY_STRICT=1` | Treat quality check warnings as gate failures |
| `GPU_MODEL_GATE_LIGHT_GTEST_FILTER=...` / `GPU_MODEL_GATE_FULL_GTEST_FILTER=...` / `GPU_MODEL_GATE_RUN_EXAMPLES=0` | Push-gate overrides |
| `MACA_PATH` / `CUDA_PATH` | MACA toolchain roots for mxcc-compiled tests and examples |

## Documentation

`docs/README.md` is the doc index; it distinguishes current MACA docs from
analysis snapshots. Key current docs:

- `docs/runtime-layering.md` — canonical runtime layering
- `docs/test-matrix.md` — test categories and gtest filters
- `docs/trace-structured-output.md` — trace.txt/jsonl section and field reference
- `docs/architecture/xcore1000/README.md` — xcore1000/C500 architecture, golden ISA and launch ABI
- `docs/architecture/xcore1000/llvm-metaxgpu-backend.md` — LLVM MetaXGPU backend cross-check
- `docs/maca-parity.md` — MACA migration record (W0-W7)

Completed plans, stage specs, and agent/tool logs are intentionally not kept in-repo; distill durable decisions into the current docs above.

## Development Workflow

```bash
# Optional: add repo-local ccache/mold and report MACA_PATH
source scripts/setup_env.sh

# Build + test loop (recommended)
cmake --preset dev-fast && cmake --build --preset dev-fast && ./build-ninja/tests/gpu_model_tests

# Light push gate before pushing (also available as pre-push hook via ./scripts/install_git_hooks.sh)
./scripts/run_push_gate_light.sh

# Check quality (not in push gate; requires tools installed via ./scripts/install_quality_tools.sh)
./scripts/run_quality_checks.sh
```
