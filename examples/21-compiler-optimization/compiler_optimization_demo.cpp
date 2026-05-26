// =============================================================================
// Compiler Optimization Impact Demo
// =============================================================================
//
// Demonstrates how compiler-level decisions affect GPU kernel performance.
// Uses InstructionBuilder (no HIP) with cycle mode execution.
//
// Three stories:
//   1. Waitcnt Placement Optimization  — 3 variants
//   2. Instruction Scheduling (FMA chain vs interleaved) — 2 variants
//   3. Loop Unrolling Impact — 3 variants
//
// Build:
//   cmake --build <build-dir> --target gpu_model_compiler_optimization_demo
//
// Run:
//   ./<build-dir>/gpu_model_compiler_optimization_demo
//
// Environment:
//   GPU_MODEL_EXAMPLE_OUT_DIR  Output directory (default: cwd)
//   GPU_MODEL_DISABLE_TRACE    0 to emit trace artifacts (default: 0 via run.sh)
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <stdexcept>
#include <sstream>
#include <utility>
#include <vector>

#include "debug/trace/artifact_recorder.h"
#include "gpu_arch/chip_config/arch_registry.h"
#include "instruction/isa/instruction_builder.h"
#include "runtime/exec_engine/exec_engine.h"

// ---------------------------------------------------------------------------
// Anonymous namespace
// ---------------------------------------------------------------------------
namespace {

namespace gm = gpu_model;

// ===========================================================================
// Result type
// ===========================================================================

struct CompilerOptResult {
  std::string story;
  std::string variant;
  uint64_t total_cycles = 0;
  uint64_t active_cycles = 0;
  double ipc = 0.0;
  double active_util = 0.0;

  // Instructions
  uint64_t inst_executed = 0;
  uint64_t branch_insts = 0;
  uint64_t fp32_ops = 0;
  uint64_t vector_alu_insts = 0;

  // Stalls
  uint64_t stall_waitcnt = 0;
  uint64_t stall_dependency = 0;
  uint64_t stall_resource = 0;
  std::string dominant_stall;
};

// ===========================================================================
// Helpers
// ===========================================================================

static std::string DominantStallLabel(const gm::ProgramCycleStats& s) {
  const std::pair<uint64_t, const char*> vals[] = {
      {s.stall_waitcnt,     "waitcnt"},
      {s.stall_barrier,     "barrier"},
      {s.stall_resource,    "resource"},
      {s.stall_dependency,  "dependency"},
      {s.stall_switch_away, "switch_away"},
  };
  const auto* best = &vals[0];
  for (const auto& v : vals) {
    if (v.first > best->first) best = &v;
  }
  return best->first > 0 ? best->second : "none";
}

static std::string FormatDouble(double v, int prec = 3) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(prec) << v;
  return os.str();
}

static std::filesystem::path ResolveOutputDir() {
  if (const char* env = std::getenv("GPU_MODEL_EXAMPLE_OUT_DIR");
      env && env[0]) {
    return std::filesystem::path(env);
  }
  return std::filesystem::current_path();
}

// ===========================================================================
// Common runner
// ===========================================================================

static CompilerOptResult RunVariant(
    const gm::ExecutableKernel& kernel,
    uint32_t grid_dim_x,
    uint32_t block_dim_x,
    uint32_t shared_memory_bytes,
    uint32_t elements_per_thread,
    const std::filesystem::path& trace_dir) {

  gm::TraceArtifactRecorder trace(trace_dir);
  gm::ExecEngine runtime(&trace);

  runtime.SetLaunchTimingProfile(
      /*kernel_launch_gap_cycles=*/8,
      /*kernel_launch_cycles=*/0,
      /*block_launch_cycles=*/0,
      /*wave_generation_cycles=*/32,
      /*wave_dispatch_cycles=*/32,
      /*wave_launch_cycles=*/0,
      /*warp_switch_cycles=*/1,
      /*arg_load_cycles=*/4);

  // Allocate global buffers
  const uint64_t thread_count =
      static_cast<uint64_t>(grid_dim_x) * block_dim_x;
  const uint64_t input_elements = thread_count * elements_per_thread;
  const uint64_t input_bytes  = input_elements * sizeof(uint32_t);
  const uint64_t output_bytes = thread_count * sizeof(uint32_t);

  const uint64_t input_addr  = runtime.memory().AllocateGlobal(input_bytes);
  const uint64_t output_addr = runtime.memory().AllocateGlobal(output_bytes);

  for (uint64_t i = 0; i < input_elements; ++i) {
    runtime.memory().StoreGlobalValue<uint32_t>(
        input_addr + i * sizeof(uint32_t),
        static_cast<uint32_t>(i & 0xffu));
  }
  for (uint64_t i = 0; i < thread_count; ++i) {
    runtime.memory().StoreGlobalValue<uint32_t>(
        output_addr + i * sizeof(uint32_t), 0u);
  }

  // Launch
  gm::LaunchRequest req;
  req.kernel = &kernel;
  req.mode = gm::ExecutionMode::Cycle;
  req.config.grid_dim_x = grid_dim_x;
  req.config.block_dim_x = block_dim_x;
  req.config.shared_memory_bytes = shared_memory_bytes;
  req.args.PushU64(input_addr);
  req.args.PushU64(output_addr);
  req.args.PushU32(static_cast<uint32_t>(thread_count));

  const auto result = runtime.Launch(req);
  if (!result.ok) {
    throw std::runtime_error(kernel.name() + " launch failed: " +
                              result.error_message);
  }
  trace.FlushTimeline();

  CompilerOptResult r;
  r.story = "";
  r.variant = kernel.name();
  r.total_cycles = result.total_cycles;

  if (result.program_cycle_stats.has_value()) {
    const auto& s = *result.program_cycle_stats;
    r.active_cycles     = s.active_cycles;
    r.ipc               = s.IPC();
    r.active_util       = s.ActiveUtilization();
    r.inst_executed     = s.instructions_executed;
    r.branch_insts      = s.branch_insts;
    r.fp32_ops          = s.fp32_ops;
    r.vector_alu_insts  = s.vector_alu_insts;
    r.stall_waitcnt     = s.stall_waitcnt;
    r.stall_dependency  = s.stall_dependency;
    r.stall_resource    = s.stall_resource;
    r.dominant_stall    = DominantStallLabel(s);
  }

  return r;
}

// ===========================================================================
// Story 1: Waitcnt Placement Optimization
// ===========================================================================
// Three kernels with identical instruction counts (8 loads + 16 FMAs) but
// different SWaitCnt placement. Demonstrates how waitcnt positioning affects
// memory-latency hiding.
//
// Variants:
//   waitcnt_late:      load individually, wait after each (serialized)
//   waitcnt_pipelined: batch 2 loads, wait, FMA, repeat
//   waitcnt_optimal:   all loads, independent work, wait once, all FMAs
// ===========================================================================

// -- waitcnt_late: Per-element load-wait-FMA (worst placement) ---------------
static gm::ExecutableKernel BuildWaitcntLateKernel() {
  gm::InstructionBuilder b;
  b.SLoadArg("s0", 0);
  b.SLoadArg("s1", 1);
  b.SLoadArg("s2", 2);

  b.SysGlobalIdX("v0");
  b.VCmpLtCmask("v0", "s2");
  b.MaskSaveExec("s10");
  b.MaskAndExecCmask();
  b.BIfNoexec("exit");

  // v15 = global_id * 8 (element index; scale_bytes=4 converts to byte offset)
  // Each thread handles 8 consecutive elements.
  b.VMov("v15", "v0");
  b.VAdd("v15", "v15", "v15");   // *2
  b.VAdd("v15", "v15", "v15");   // *4
  b.VAdd("v15", "v15", "v15");   // *8

  // Load-wait-FMA per element (8 elements)
  // Element 1
  b.MLoadGlobal("v1", "s0", "v15", 4, 0);
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);
  b.VFmacF32("v1", "v1", "v1");
  b.VFmacF32("v1", "v1", "v1");

  // Element 2
  b.MLoadGlobal("v2", "s0", "v15", 4, 4);
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);
  b.VFmacF32("v2", "v2", "v2");
  b.VFmacF32("v2", "v2", "v2");

  // Element 3
  b.MLoadGlobal("v3", "s0", "v15", 4, 8);
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);
  b.VFmacF32("v3", "v3", "v3");
  b.VFmacF32("v3", "v3", "v3");

  // Element 4
  b.MLoadGlobal("v4", "s0", "v15", 4, 12);
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);
  b.VFmacF32("v4", "v4", "v4");
  b.VFmacF32("v4", "v4", "v4");

  // Element 5
  b.MLoadGlobal("v5", "s0", "v15", 4, 16);
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);
  b.VFmacF32("v5", "v5", "v5");
  b.VFmacF32("v5", "v5", "v5");

  // Element 6
  b.MLoadGlobal("v6", "s0", "v15", 4, 20);
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);
  b.VFmacF32("v6", "v6", "v6");
  b.VFmacF32("v6", "v6", "v6");

  // Element 7
  b.MLoadGlobal("v7", "s0", "v15", 4, 24);
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);
  b.VFmacF32("v7", "v7", "v7");
  b.VFmacF32("v7", "v7", "v7");

  // Element 8
  b.MLoadGlobal("v8", "s0", "v15", 4, 28);
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);
  b.VFmacF32("v8", "v8", "v8");
  b.VFmacF32("v8", "v8", "v8");

  // Sum results and store
  b.VAdd("v10", "v1", "v2");
  b.VAdd("v10", "v10", "v3");
  b.VAdd("v10", "v10", "v4");
  b.MStoreGlobal("s1", "v0", "v10", 4);

  b.Label("exit");
  b.MaskRestoreExec("s10");
  b.BExit();
  return b.Build("waitcnt_late");
}

// -- waitcnt_pipelined: Batch-of-2 load-wait-FMA -----------------------------
static gm::ExecutableKernel BuildWaitcntPipelinedKernel() {
  gm::InstructionBuilder b;
  b.SLoadArg("s0", 0);
  b.SLoadArg("s1", 1);
  b.SLoadArg("s2", 2);

  b.SysGlobalIdX("v0");
  b.VCmpLtCmask("v0", "s2");
  b.MaskSaveExec("s10");
  b.MaskAndExecCmask();
  b.BIfNoexec("exit");

  b.VMov("v15", "v0");
  b.VAdd("v15", "v15", "v15");   // *2
  b.VAdd("v15", "v15", "v15");   // *4
  b.VAdd("v15", "v15", "v15");   // *8

  // Batch 1: elements 1-2
  b.MLoadGlobal("v1", "s0", "v15", 4, 0);
  b.MLoadGlobal("v2", "s0", "v15", 4, 4);
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);
  b.VFmacF32("v1", "v1", "v1");
  b.VFmacF32("v1", "v1", "v1");
  b.VFmacF32("v2", "v2", "v2");
  b.VFmacF32("v2", "v2", "v2");

  // Batch 2: elements 3-4
  b.MLoadGlobal("v3", "s0", "v15", 4, 8);
  b.MLoadGlobal("v4", "s0", "v15", 4, 12);
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);
  b.VFmacF32("v3", "v3", "v3");
  b.VFmacF32("v3", "v3", "v3");
  b.VFmacF32("v4", "v4", "v4");
  b.VFmacF32("v4", "v4", "v4");

  // Batch 3: elements 5-6
  b.MLoadGlobal("v5", "s0", "v15", 4, 16);
  b.MLoadGlobal("v6", "s0", "v15", 4, 20);
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);
  b.VFmacF32("v5", "v5", "v5");
  b.VFmacF32("v5", "v5", "v5");
  b.VFmacF32("v6", "v6", "v6");
  b.VFmacF32("v6", "v6", "v6");

  // Batch 4: elements 7-8
  b.MLoadGlobal("v7", "s0", "v15", 4, 24);
  b.MLoadGlobal("v8", "s0", "v15", 4, 28);
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);
  b.VFmacF32("v7", "v7", "v7");
  b.VFmacF32("v7", "v7", "v7");
  b.VFmacF32("v8", "v8", "v8");
  b.VFmacF32("v8", "v8", "v8");

  b.VAdd("v10", "v1", "v2");
  b.VAdd("v10", "v10", "v3");
  b.VAdd("v10", "v10", "v4");
  b.MStoreGlobal("s1", "v0", "v10", 4);

  b.Label("exit");
  b.MaskRestoreExec("s10");
  b.BExit();
  return b.Build("waitcnt_pipelined");
}

// -- waitcnt_optimal: All loads, independent work, then single wait ----------
static gm::ExecutableKernel BuildWaitcntOptimalKernel() {
  gm::InstructionBuilder b;
  b.SLoadArg("s0", 0);
  b.SLoadArg("s1", 1);
  b.SLoadArg("s2", 2);

  b.SysGlobalIdX("v0");
  b.VCmpLtCmask("v0", "s2");
  b.MaskSaveExec("s10");
  b.MaskAndExecCmask();
  b.BIfNoexec("exit");

  // v15 = global_id * 8 (element index; scale_bytes=4 converts to byte offset)
  b.VMov("v15", "v0");
  b.VAdd("v15", "v15", "v15");   // *2
  b.VAdd("v15", "v15", "v15");   // *4
  b.VAdd("v15", "v15", "v15");   // *8

  // Issue ALL 8 loads first -- maximize memory-level parallelism
  b.MLoadGlobal("v1", "s0", "v15", 4, 0);
  b.MLoadGlobal("v2", "s0", "v15", 4, 4);
  b.MLoadGlobal("v3", "s0", "v15", 4, 8);
  b.MLoadGlobal("v4", "s0", "v15", 4, 12);
  b.MLoadGlobal("v5", "s0", "v15", 4, 16);
  b.MLoadGlobal("v6", "s0", "v15", 4, 20);
  b.MLoadGlobal("v7", "s0", "v15", 4, 24);
  b.MLoadGlobal("v8", "s0", "v15", 4, 28);

  // Independent work between loads and waitcnt -- lets loads make progress
  // while the wave stays busy with unrelated computation.
  b.VMov("v20", 0);
  b.VAdd("v20", "v20", "v20");
  b.VAdd("v20", "v20", "v20");
  b.VAdd("v20", "v20", "v20");
  b.VAdd("v20", "v20", "v20");
  b.VAdd("v20", "v20", "v20");
  b.VAdd("v20", "v20", "v20");
  b.VAdd("v20", "v20", "v20");
  b.VAdd("v20", "v20", "v20");

  // SWaitCnt placed just-in-time before first consumer
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);

  // All FMAs after the single wait
  b.VFmacF32("v1", "v1", "v1");
  b.VFmacF32("v1", "v1", "v1");
  b.VFmacF32("v2", "v2", "v2");
  b.VFmacF32("v2", "v2", "v2");
  b.VFmacF32("v3", "v3", "v3");
  b.VFmacF32("v3", "v3", "v3");
  b.VFmacF32("v4", "v4", "v4");
  b.VFmacF32("v4", "v4", "v4");
  b.VFmacF32("v5", "v5", "v5");
  b.VFmacF32("v5", "v5", "v5");
  b.VFmacF32("v6", "v6", "v6");
  b.VFmacF32("v6", "v6", "v6");
  b.VFmacF32("v7", "v7", "v7");
  b.VFmacF32("v7", "v7", "v7");
  b.VFmacF32("v8", "v8", "v8");
  b.VFmacF32("v8", "v8", "v8");

  b.VAdd("v10", "v1", "v2");
  b.VAdd("v10", "v10", "v3");
  b.VAdd("v10", "v10", "v4");
  b.MStoreGlobal("s1", "v0", "v10", 4);

  b.Label("exit");
  b.MaskRestoreExec("s10");
  b.BExit();
  return b.Build("waitcnt_optimal");
}

// ===========================================================================
// Story 2: Instruction Scheduling (FMA Chain vs Interleaved)
// ===========================================================================
// Same number of FMA instructions, different dependency structure.
//
// Variants:
//   fma_chain:       16 dependent FMAs on v1 (depth-16 chain)
//   fma_interleaved: 4 independent VGPRs, 4 rounds of 4 FMAs (depth-4 chain)
// ===========================================================================

// -- fma_chain: Long dependency chain ----------------------------------------
static gm::ExecutableKernel BuildFmaChainKernel() {
  gm::InstructionBuilder b;
  b.SLoadArg("s0", 0);  // input_addr (unused)
  b.SLoadArg("s1", 1);  // output_addr
  b.SLoadArg("s2", 2);  // element_count

  b.SysGlobalIdX("v0");
  b.VCmpLtCmask("v0", "s2");
  b.MaskSaveExec("s10");
  b.MaskAndExecCmask();
  b.BIfNoexec("exit");

  // Initialize v1 with a value
  b.VMov("v1", 1);

  // 16 dependent FMAs: each reads v1 written by previous instruction
  b.VFmacF32("v1", "v1", "v1");   // 1
  b.VFmacF32("v1", "v1", "v1");   // 2
  b.VFmacF32("v1", "v1", "v1");   // 3
  b.VFmacF32("v1", "v1", "v1");   // 4
  b.VFmacF32("v1", "v1", "v1");   // 5
  b.VFmacF32("v1", "v1", "v1");   // 6
  b.VFmacF32("v1", "v1", "v1");   // 7
  b.VFmacF32("v1", "v1", "v1");   // 8
  b.VFmacF32("v1", "v1", "v1");   // 9
  b.VFmacF32("v1", "v1", "v1");   // 10
  b.VFmacF32("v1", "v1", "v1");   // 11
  b.VFmacF32("v1", "v1", "v1");   // 12
  b.VFmacF32("v1", "v1", "v1");   // 13
  b.VFmacF32("v1", "v1", "v1");   // 14
  b.VFmacF32("v1", "v1", "v1");   // 15
  b.VFmacF32("v1", "v1", "v1");   // 16

  b.MStoreGlobal("s1", "v0", "v1", 4);

  b.Label("exit");
  b.MaskRestoreExec("s10");
  b.BExit();
  return b.Build("fma_chain");
}

// -- fma_interleaved: 4-way independent FMA groups ---------------------------
static gm::ExecutableKernel BuildFmaInterleavedKernel() {
  gm::InstructionBuilder b;
  b.SLoadArg("s0", 0);
  b.SLoadArg("s1", 1);
  b.SLoadArg("s2", 2);

  b.SysGlobalIdX("v0");
  b.VCmpLtCmask("v0", "s2");
  b.MaskSaveExec("s10");
  b.MaskAndExecCmask();
  b.BIfNoexec("exit");

  // Initialize 4 independent VGPRs
  b.VMov("v1", 1);
  b.VMov("v2", 2);
  b.VMov("v3", 3);
  b.VMov("v4", 4);

  // Round 1: one FMA on each VGPR (4 independent instructions)
  b.VFmacF32("v1", "v1", "v1");
  b.VFmacF32("v2", "v2", "v2");
  b.VFmacF32("v3", "v3", "v3");
  b.VFmacF32("v4", "v4", "v4");

  // Round 2
  b.VFmacF32("v1", "v1", "v1");
  b.VFmacF32("v2", "v2", "v2");
  b.VFmacF32("v3", "v3", "v3");
  b.VFmacF32("v4", "v4", "v4");

  // Round 3
  b.VFmacF32("v1", "v1", "v1");
  b.VFmacF32("v2", "v2", "v2");
  b.VFmacF32("v3", "v3", "v3");
  b.VFmacF32("v4", "v4", "v4");

  // Round 4
  b.VFmacF32("v1", "v1", "v1");
  b.VFmacF32("v2", "v2", "v2");
  b.VFmacF32("v3", "v3", "v3");
  b.VFmacF32("v4", "v4", "v4");

  // Accumulate and store
  b.VAdd("v10", "v1", "v2");
  b.VAdd("v10", "v10", "v3");
  b.VAdd("v10", "v10", "v4");
  b.MStoreGlobal("s1", "v0", "v10", 4);

  b.Label("exit");
  b.MaskRestoreExec("s10");
  b.BExit();
  return b.Build("fma_interleaved");
}

// ===========================================================================
// Story 3: Loop Unrolling Impact
// ===========================================================================
// Same 4 FMAs in different loop structures. Demonstrates how unrolling
// reduces branch overhead and improves instruction throughput.
//
// Variants:
//   no_unroll:  loop with 1 FMA, branch back, 4 iterations
//   unroll_2x:  loop with 2 FMAs, 2 iterations
//   unroll_4x:  fully unrolled, no branches
// ===========================================================================

// -- no_unroll: Full loop with per-iteration branch --------------------------
static gm::ExecutableKernel BuildNoUnrollKernel() {
  gm::InstructionBuilder b;
  b.SLoadArg("s0", 0);
  b.SLoadArg("s1", 1);
  b.SLoadArg("s2", 2);

  b.SysGlobalIdX("v0");
  b.VCmpLtCmask("v0", "s2");
  b.MaskSaveExec("s10");
  b.MaskAndExecCmask();
  b.BIfNoexec("exit");

  b.VMov("v1", 1);
  b.SMov("s20", 0);                // loop counter = 0

  b.Label("loop_top");
  b.VFmacF32("v1", "v1", "v1");   // body: 1 FMA
  b.SAdd("s20", "s20", 1);         // counter++
  b.SCmpLt("s20", 4);              // SCC = (counter < 4)
  b.BIfSmask("loop_top");          // branch if SCC

  b.MStoreGlobal("s1", "v0", "v1", 4);

  b.Label("exit");
  b.MaskRestoreExec("s10");
  b.BExit();
  return b.Build("no_unroll");
}

// -- unroll_2x: 2 FMAs per loop body, half the iterations --------------------
static gm::ExecutableKernel BuildUnroll2xKernel() {
  gm::InstructionBuilder b;
  b.SLoadArg("s0", 0);
  b.SLoadArg("s1", 1);
  b.SLoadArg("s2", 2);

  b.SysGlobalIdX("v0");
  b.VCmpLtCmask("v0", "s2");
  b.MaskSaveExec("s10");
  b.MaskAndExecCmask();
  b.BIfNoexec("exit");

  b.VMov("v1", 1);
  b.SMov("s20", 0);

  b.Label("loop_top");
  b.VFmacF32("v1", "v1", "v1");   // body: 2 FMAs
  b.VFmacF32("v1", "v1", "v1");
  b.SAdd("s20", "s20", 2);         // counter += 2
  b.SCmpLt("s20", 4);
  b.BIfSmask("loop_top");

  b.MStoreGlobal("s1", "v0", "v1", 4);

  b.Label("exit");
  b.MaskRestoreExec("s10");
  b.BExit();
  return b.Build("unroll_2x");
}

// -- unroll_4x: Fully unrolled, zero branches --------------------------------
static gm::ExecutableKernel BuildUnroll4xKernel() {
  gm::InstructionBuilder b;
  b.SLoadArg("s0", 0);
  b.SLoadArg("s1", 1);
  b.SLoadArg("s2", 2);

  b.SysGlobalIdX("v0");
  b.VCmpLtCmask("v0", "s2");
  b.MaskSaveExec("s10");
  b.MaskAndExecCmask();
  b.BIfNoexec("exit");

  b.VMov("v1", 1);

  // Fully unrolled: 4 FMAs, no loop control
  b.VFmacF32("v1", "v1", "v1");   // 1
  b.VFmacF32("v1", "v1", "v1");   // 2
  b.VFmacF32("v1", "v1", "v1");   // 3
  b.VFmacF32("v1", "v1", "v1");   // 4

  b.MStoreGlobal("s1", "v0", "v1", 4);

  b.Label("exit");
  b.MaskRestoreExec("s10");
  b.BExit();
  return b.Build("unroll_4x");
}

// ===========================================================================
// Report generation
// ===========================================================================

static void PrintTableHeader(std::ostream& os,
                              const std::vector<std::string>& headers,
                              const std::vector<int>& widths) {
  os << "  ";
  for (size_t i = 0; i < headers.size(); ++i) {
    os << std::left << std::setw(widths[i]) << headers[i];
  }
  os << '\n';
  os << "  " << std::string(97, '-') << '\n';
}

static void PrintStoryTables(std::ostream& os,
                              const std::vector<CompilerOptResult>& results) {
  // Separate results by story
  const auto sep = [&]() {
    os << std::string(100, '-') << '\n';
  };

  os << "\n";
  os << "====================================================================="
        "===========\n";
  os << "  Compiler Optimization Impact Demo\n";
  os << "  All kernels built via InstructionBuilder (no HIP). Cycle mode.\n";
  os << "  Values are model cycles -- not real hardware time.\n";
  os << "====================================================================="
        "===========\n\n";

  // Story 1: Waitcnt
  os << "--- Story 1: Waitcnt Placement Optimization ---\n";
  os << "    8 global loads + 16 FMAs per thread, different SWaitCnt placement\n\n";
  PrintTableHeader(os, {"Variant", "Cycles", "Active", "IPC", "StallWcnt",
                         "StallDep", "DomStall", "Insts"},
                   {18, 10, 10, 8, 10, 10, 14, 8});
  for (const auto& r : results) {
    if (r.story == "waitcnt") {
      os << "  " << std::left << std::setw(18) << r.variant
          << std::right
          << std::setw(10) << r.total_cycles
          << std::setw(10) << r.active_cycles
          << std::setw(8)  << FormatDouble(r.ipc, 2)
          << std::setw(10) << r.stall_waitcnt
          << std::setw(10) << r.stall_dependency
          << std::setw(14) << r.dominant_stall
          << std::setw(8)  << r.inst_executed
          << "\n";
    }
  }
  sep();
  os << "\n";

  // Story 2: FMA scheduling
  os << "--- Story 2: Instruction Scheduling (FMA Chain vs Interleaved) ---\n";
  os << "    16 FMAs each; chain = depth-16 dependency, interleaved = 4-way\n\n";
  PrintTableHeader(os, {"Variant", "Cycles", "Active", "IPC", "StallDep",
                         "VecALU", "DomStall", "Insts"},
                   {20, 10, 10, 8, 10, 10, 14, 8});
  for (const auto& r : results) {
    if (r.story == "fma") {
      os << "  " << std::left << std::setw(20) << r.variant
          << std::right
          << std::setw(10) << r.total_cycles
          << std::setw(10) << r.active_cycles
          << std::setw(8)  << FormatDouble(r.ipc, 2)
          << std::setw(10) << r.stall_dependency
          << std::setw(10) << r.vector_alu_insts
          << std::setw(14) << r.dominant_stall
          << std::setw(8)  << r.inst_executed
          << "\n";
    }
  }
  sep();
  os << "\n";

  // Story 3: Loop unrolling
  os << "--- Story 3: Loop Unrolling Impact ---\n";
  os << "    4 FMAs with different unroll factors\n\n";
  PrintTableHeader(os, {"Variant", "Cycles", "Active", "IPC", "Branches",
                         "StallDep", "DomStall", "Insts"},
                   {18, 10, 10, 8, 10, 10, 14, 8});
  for (const auto& r : results) {
    if (r.story == "unroll") {
      os << "  " << std::left << std::setw(18) << r.variant
          << std::right
          << std::setw(10) << r.total_cycles
          << std::setw(10) << r.active_cycles
          << std::setw(8)  << FormatDouble(r.ipc, 2)
          << std::setw(10) << r.branch_insts
          << std::setw(10) << r.stall_dependency
          << std::setw(14) << r.dominant_stall
          << std::setw(8)  << r.inst_executed
          << "\n";
    }
  }
  sep();
  os << "\n";
}

// ===========================================================================
// Write detailed report file
// ===========================================================================

static void WriteReportFile(const std::filesystem::path& out_path,
                            const std::vector<CompilerOptResult>& results) {
  std::ofstream out(out_path);
  if (!out) {
    std::cerr << "warning: failed to write " << out_path << "\n";
    return;
  }

  out << "# Compiler Optimization Guidance Report\n";
  out << "# Generated by examples/21-compiler-optimization/compiler_optimization_demo.cpp\n";
  out << "# Values are model cycles, not real hardware time.\n\n";

  // ---- Story 1 ----
  out << "## Story 1: Waitcnt Placement Optimization\n\n";
  out << "How SWaitCnt positioning affects memory-latency hiding.\n";
  out << "8 global loads + 16 FMAs per thread across 3 placement strategies.\n\n";
  out << "| Variant | Total Cycles | Active Cycles | IPC | Stall Waitcnt | Stall Dependency | Dominant Stall |\n";
  out << "|---|---:|---:|---:|---:|---:|---|\n";

  CompilerOptResult wlate, wpipe, wopt;
  for (const auto& r : results) {
    if (r.story != "waitcnt") continue;
    out << "| " << r.variant << " | " << r.total_cycles
        << " | " << r.active_cycles << " | " << FormatDouble(r.ipc, 2)
        << " | " << r.stall_waitcnt << " | " << r.stall_dependency
        << " | " << r.dominant_stall << " |\n";
    if (r.variant == "waitcnt_late") wlate = r;
    if (r.variant == "waitcnt_pipelined") wpipe = r;
    if (r.variant == "waitcnt_optimal") wopt = r;
  }

  out << "\n**Analysis:**\n";
  if (wopt.total_cycles > 0 && wlate.total_cycles > 0) {
    double late_vs_opt = static_cast<double>(wlate.total_cycles) / wopt.total_cycles;
    double pipe_vs_opt = static_cast<double>(wpipe.total_cycles) / wopt.total_cycles;
    out << "- waitcnt_late: load-wait-compute serialized per element (";
    out << wlate.total_cycles << " cycles). Each wait blocks until the single load completes.\n";
    out << "- waitcnt_pipelined: batches of 2 reduce waitcnt frequency (";
    out << wpipe.total_cycles << " cycles). 4 wait points vs 8 in late.\n";
    out << "- waitcnt_optimal: all loads issued upfront with independent work before wait (";
    out << wopt.total_cycles << " cycles). Single wait placed just before consumption.\n";
    out << "- Speedup: optimal is " << FormatDouble(late_vs_opt, 2) << "x faster than late, ";
    out << FormatDouble(pipe_vs_opt, 2) << "x faster than pipelined.\n";
    out << "- Recommendation: batch loads together and delay SWaitCnt as much as possible. ";
    out << "Insert independent instructions between loads and the wait to hide latency.\n";
  } else {
    out << "- Results pending (model returned zero cycles for some variants).\n";
  }
  out << "\n";

  // ---- Story 2 ----
  out << "## Story 2: Instruction Scheduling (FMA Chain vs Interleaved)\n\n";
  out << "Same 16 FMAs with different dependency structure.\n\n";
  out << "| Variant | Total Cycles | Active Cycles | IPC | Stall Dependency | Vec ALU Insts | Dominant Stall |\n";
  out << "|---|---:|---:|---:|---:|---:|---|\n";

  CompilerOptResult fchain, finter;
  for (const auto& r : results) {
    if (r.story != "fma") continue;
    out << "| " << r.variant << " | " << r.total_cycles
        << " | " << r.active_cycles << " | " << FormatDouble(r.ipc, 2)
        << " | " << r.stall_dependency << " | " << r.vector_alu_insts
        << " | " << r.dominant_stall << " |\n";
    if (r.variant == "fma_chain") fchain = r;
    if (r.variant == "fma_interleaved") finter = r;
  }

  out << "\n**Analysis:**\n";
  if (finter.total_cycles > 0 && fchain.total_cycles > 0) {
    double speedup = static_cast<double>(fchain.total_cycles) / finter.total_cycles;
    out << "- fma_chain: 16 dependent FMAs on a single VGPR (";
    out << fchain.total_cycles << " cycles, " << fchain.inst_executed << " instructions, IPC ";
    out << FormatDouble(fchain.ipc, 2) << ").\n";
    out << "- fma_interleaved: 16 FMAs across 4 independent VGPRs (";
    out << finter.total_cycles << " cycles, " << finter.inst_executed << " instructions, IPC ";
    out << FormatDouble(finter.ipc, 2) << ").\n";
    out << "- Dependency stalls: 0 for both variants. **Important finding**: the current cycle\n";
    out << "  model does not track VGPR RAW (read-after-write) hazards for V_FMAC_F32.\n";
    out << "  Without dependency tracking, the fixed 4-cycle issue rate dominates:\n";
    out << "  the interleaved variant has " << finter.inst_executed - fchain.inst_executed;
    out << " more instructions (4 VMov inits vs 1), costing ";
    out << (finter.total_cycles - fchain.total_cycles) << " extra cycles (6 * 4).\n";
    out << "  Chain:interleaved cycle ratio = " << FormatDouble(speedup, 2) << "x.\n";
    out << "- On real hardware, V_FMAC_F32 has a multi-cycle pipeline (latency ~4-8 cycles).\n";
    out << "  Dependent chains would stall on RAW, and interleaving independent VGPRs would\n";
    out << "  hide that latency. The cycle model limitation means this ILP benefit is not\n";
    out << "  directly measured here -- but the kernel structures correctly represent the\n";
    out << "  compiler optimization pattern.\n";
    out << "- Recommendation: schedule independent instructions (different registers) between\n";
    out << "  dependent ones to hide ALU pipeline latency. The compiler register allocator\n";
    out << "  should spread computation across available VGPRs. Validate ILP benefits on\n";
    out << "  real hardware or a cycle-accurate simulator.\n";
  } else {
    out << "- Results pending.\n";
  }
  out << "\n";

  // ---- Story 3 ----
  out << "## Story 3: Loop Unrolling Impact\n\n";
  out << "4 FMAs with different unroll factors. Measures branch overhead reduction.\n\n";
  out << "| Variant | Total Cycles | Active Cycles | IPC | Branch Insts | Stall Dependency | Dominant Stall |\n";
  out << "|---|---:|---:|---:|---:|---:|---|\n";

  CompilerOptResult rno, r2x, r4x;
  for (const auto& r : results) {
    if (r.story != "unroll") continue;
    out << "| " << r.variant << " | " << r.total_cycles
        << " | " << r.active_cycles << " | " << FormatDouble(r.ipc, 2)
        << " | " << r.branch_insts << " | " << r.stall_dependency
        << " | " << r.dominant_stall << " |\n";
    if (r.variant == "no_unroll") rno = r;
    if (r.variant == "unroll_2x") r2x = r;
    if (r.variant == "unroll_4x") r4x = r;
  }

  out << "\n**Analysis:**\n";
  if (r4x.total_cycles > 0 && rno.total_cycles > 0) {
    double s2x = static_cast<double>(rno.total_cycles) / r2x.total_cycles;
    double s4x = static_cast<double>(rno.total_cycles) / r4x.total_cycles;
    out << "- no_unroll: " << rno.branch_insts << " branches, " << rno.total_cycles << " cycles.\n";
    out << "- unroll_2x: " << r2x.branch_insts << " branches, " << r2x.total_cycles << " cycles";
    out << " (speedup " << FormatDouble(s2x, 2) << "x over no_unroll).\n";
    out << "- unroll_4x: " << r4x.branch_insts << " branches, " << r4x.total_cycles << " cycles";
    out << " (speedup " << FormatDouble(s4x, 2) << "x over no_unroll).\n";
    out << "- Reducing branches decreases instruction count and eliminates branch issue slots. ";
    out << "Full unrolling also exposes ILP for further scheduling.\n";
    out << "- Recommendation: unroll small loops where the code size increase is acceptable. ";
    out << "For loops with few iterations, full unrolling eliminates all branch overhead and ";
    out << "enables better instruction scheduling.\n";
  } else {
    out << "- Results pending.\n";
  }
  out << "\n";

  // ---- Summary ----
  out << "## Compiler Optimization Guidance (Summary)\n\n";
  out << "Based on quantitative measurements from the GPU cycle model:\n\n";
  out << "### Waitcnt Placement\n";
  out << "- **Always batch loads together and delay SWaitCnt** as close to the consumer as possible.\n";
  out << "- Insert independent computation between load groups and their waitcnt to hide DRAM latency.\n";
  if (wopt.total_cycles > 0 && wlate.total_cycles > 0) {
    double pct = 100.0 * (1.0 - static_cast<double>(wopt.total_cycles) / wlate.total_cycles);
    out << "- Optimal placement reduced cycles by " << FormatDouble(pct, 1) << "% vs naive placement.\n";
  }
  out << "\n";

  out << "### Instruction-Level Parallelism\n";
  out << "- **Spread computation across independent registers** to hide ALU pipeline latency.\n";
  out << "- The compiler scheduler should interleave independent operations, not chain them.\n";
  if (finter.total_cycles > 0 && fchain.total_cycles > 0) {
    out << "- **Model limitation**: the current cycle model does not track VGPR RAW hazards.\n";
    out << "  Interleaved (" << finter.total_cycles << " cycles) vs chained (" << fchain.total_cycles;
    out << " cycles): the difference comes from instruction count (" << finter.inst_executed;
    out << " vs " << fchain.inst_executed << "), not dependency stalls.\n";
    out << "- On real hardware, the interleaved variant is expected to outperform the chain\n";
    out << "  due to pipeline latency hiding. Validate with cycle-accurate tools.\n";
  }
  out << "\n";

  out << "### Loop Unrolling\n";
  out << "- **Unroll small loops** to eliminate branch overhead.\n";
  out << "- Benefits compound: fewer instructions + better scheduling + reduced branch penalties.\n";
  if (r4x.total_cycles > 0 && rno.total_cycles > 0) {
    double pct = 100.0 * (1.0 - static_cast<double>(r4x.total_cycles) / rno.total_cycles);
    out << "- Full unrolling reduced cycles by " << FormatDouble(pct, 1) << "% vs no unrolling.\n";
  }
  out << "\n";

  out << "### Caveats\n";
  out << "- These measurements are from a naive cycle model, not real hardware.\n";
  out << "- Real GPUs have deeper pipelines, more complex memory hierarchies, and additional factors.\n";
  out << "- The relative ranking of optimizations is expected to hold, but absolute numbers will differ.\n";
  out << "- Code size increases from unrolling may cause icache pressure in larger kernels.\n";
  out << "- Always profile on target hardware.\n";
  out << "\n";

  out << "### Model Limitations Identified\n\n";
  out << "This exercise also revealed important model limitations for compiler optimization studies:\n\n";
  out << "- **VGPR RAW hazard tracking**: The model does not stall on read-after-write hazards for\n";
  out << "  vector registers. All instruction issue slots are serialized at the fixed issue rate\n";
  out << "  (default_issue_cycles=4) regardless of data dependencies. This means ILP-benefit\n";
  out << "  studies (Story 2) cannot be accurately measured.\n";
  out << "- **Pipeline depth modeling**: Arithmetic instructions (V_FMAC_F32) are modeled as\n";
  out << "  single-cycle-latency for dependency purposes. Real hardware pipelines are deeper.\n";
  out << "- **fp32_ops tracking**: V_FMAC_F32 instructions are not counted in the fp32_ops stat\n";
  out << "  field, suggesting an opcode classification gap for fused operations.\n";
  out << "- **Scope for improvement**: Adding register scoreboarding and pipeline latency tracking\n";
  out << "  would significantly improve the model's ability to evaluate compiler scheduling decisions.\n";
  out << "\n";
}

// ===========================================================================
// Kernel spec table
// ===========================================================================

struct KernelSpec {
  std::string story;
  std::string name;
  gm::ExecutableKernel (*builder)();
  uint32_t grid_dim_x;
  uint32_t block_dim_x;
  uint32_t shared_memory_bytes;
  uint32_t elements_per_thread;
};

static const std::vector<KernelSpec> kAllKernels = {
    {"waitcnt", "waitcnt_late",       BuildWaitcntLateKernel,      1, 64, 0, 8},
    {"waitcnt", "waitcnt_pipelined",  BuildWaitcntPipelinedKernel, 1, 64, 0, 8},
    {"waitcnt", "waitcnt_optimal",    BuildWaitcntOptimalKernel,   1, 64, 0, 8},

    {"fma",     "fma_chain",          BuildFmaChainKernel,         1, 64, 0, 1},
    {"fma",     "fma_interleaved",    BuildFmaInterleavedKernel,   1, 64, 0, 1},

    {"unroll",  "no_unroll",          BuildNoUnrollKernel,         1, 64, 0, 1},
    {"unroll",  "unroll_2x",          BuildUnroll2xKernel,         1, 64, 0, 1},
    {"unroll",  "unroll_4x",          BuildUnroll4xKernel,         1, 64, 0, 1},
};

}  // anonymous namespace

// ===========================================================================
// main()
// ===========================================================================
int main() {
  const auto out_dir = ResolveOutputDir();
  std::filesystem::create_directories(out_dir);

  std::vector<CompilerOptResult> results;
  results.reserve(kAllKernels.size());

  for (const auto& spec : kAllKernels) {
    const auto trace_dir = out_dir / spec.name;
    std::filesystem::create_directories(trace_dir);

    std::cout << "Running " << spec.name << "  (grid=" << spec.grid_dim_x
              << " block=" << spec.block_dim_x << ") ..." << std::flush;

    try {
      const gm::ExecutableKernel kernel = spec.builder();
      auto r = RunVariant(kernel, spec.grid_dim_x, spec.block_dim_x,
                           spec.shared_memory_bytes, spec.elements_per_thread,
                           trace_dir);
      r.story = spec.story;
      r.variant = spec.name;
      results.push_back(std::move(r));
      std::cout << "  OK (" << results.back().total_cycles << " cycles)\n";
    } catch (const std::exception& e) {
      std::cerr << "\nERROR: " << spec.name << ": " << e.what() << "\n";
      CompilerOptResult placeholder;
      placeholder.story = spec.story;
      placeholder.variant = spec.name;
      placeholder.dominant_stall = "FAILED";
      results.push_back(std::move(placeholder));
    }
  }

  // Print tables to stdout
  PrintStoryTables(std::cout, results);

  // Write detailed report file
  const auto report_path = out_dir / "compiler_opt_report.txt";
  WriteReportFile(report_path, results);

  std::cout << "Detailed report: " << report_path << "\n";
  std::cout << "Done.\n";

  return 0;
}
