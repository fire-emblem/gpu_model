// =============================================================================
// Cycle-Model Validation Kernel Suite
// =============================================================================
//
// Builds and runs 6 synthetic kernels via InstructionBuilder (no HIP
// dependency), collects ProgramCycleStats from each, and outputs a
// comparison table. Every kernel executes purely through the cycle model.
//
// Build:
//   cmake --build <build-dir> --target gpu_model_cycle_validation_kernels
//
// Run:
//   ./<build-dir>/gpu_model_cycle_validation_kernels
//
// Environment:
//   GPU_MODEL_EXAMPLE_OUT_DIR  Output directory (default: cwd)
//   GPU_MODEL_DISABLE_TRACE    0 to emit trace artifacts (default: 0 via run.sh)
//
// Kernels:
//
//   1. single_wave      1 block x 64 threads   (1 wave)
//      Minimal unit: load arg, add 1, store.
//
//   2. multi_wave       1 block x 256 threads  (4 waves)
//      Wave-level parallelism; each wave does independent load + 4 FMAs +
//      store. Tests concurrent wave scheduling on a single block.
//
//   3. shared_barrier   1 block x 256 threads  (4 waves, 1024 B shared)
//      shared store -> SWaitCnt -> SyncBarrier -> shared load.
//      Tests barrier synchronization and waitcnt stall behavior.
//
//   4. memory_bound     1 block x 64 threads   (1 wave)
//      8 back-to-back global loads then a single SWaitCnt.
//      Tests memory latency hiding and stall-waitcnt accumulation.
//
//   5. multi_block      4 blocks x 64 threads  (1 wave/block, 4 waves total)
//      Block-level parallelism. Same ISA as single_wave but placed on
//      separate APs by the scheduler.
//
//   6. occupancy_stress 32 blocks x 256 threads (4 waves/block, 128 waves)
//      Metadata vgpr_count=64, sgpr_count=32 to exercise the occupancy
//      calculation path. Tests scheduling of many waves through limited
//      hardware resources.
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
// Anonymous namespace: everything except main()
// ---------------------------------------------------------------------------
namespace {

namespace gm = gpu_model;
using gm::MetadataBlob;

// ===========================================================================
// Kernel builders
// ===========================================================================

// ---- Helper: simple load-add-store kernel (shared by single_wave,
//      multi_block, occupancy_stress with different metadata). ---------------
static gm::ExecutableKernel MakeSimpleKernel(std::string name,
                                              MetadataBlob metadata = {}) {
  gm::InstructionBuilder b;
  b.SLoadArg("s0", 0);              // input_addr
  b.SLoadArg("s1", 1);              // output_addr
  b.SLoadArg("s2", 2);              // element_count

  b.SysGlobalIdX("v0");
  b.VCmpLtCmask("v0", "s2");
  b.MaskSaveExec("s10");
  b.MaskAndExecCmask();
  b.BIfNoexec("exit");

  b.MLoadGlobal("v1", "s0", "v0", 4);         // v1 = input[global_id]
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);
  b.VMov("v2", 1);
  b.VAdd("v3", "v1", "v2");                    // v3 = input + 1
  b.MStoreGlobal("s1", "v0", "v3", 4);         // output[global_id] = v3

  b.Label("exit");
  b.MaskRestoreExec("s10");
  b.BExit();
  return b.Build(std::move(name), std::move(metadata));
}

static gm::ExecutableKernel BuildSingleWaveKernel() {
  return MakeSimpleKernel("single_wave");
}

static gm::ExecutableKernel BuildMultiBlockKernel() {
  return MakeSimpleKernel("multi_block");
}

static gm::ExecutableKernel BuildOccupancyStressKernel() {
  MetadataBlob md;
  md.values["vgpr_count"] = "64";
  md.values["sgpr_count"] = "32";
  return MakeSimpleKernel("occupancy_stress", std::move(md));
}

// ---- multi_wave : 1 block, 256 threads (4 waves), 4 FMAs per thread ------
static gm::ExecutableKernel BuildMultiWaveKernel() {
  gm::InstructionBuilder b;
  b.SLoadArg("s0", 0);
  b.SLoadArg("s1", 1);
  b.SLoadArg("s2", 2);

  b.SysGlobalIdX("v0");
  b.VCmpLtCmask("v0", "s2");
  b.MaskSaveExec("s10");
  b.MaskAndExecCmask();
  b.BIfNoexec("exit");

  b.MLoadGlobal("v1", "s0", "v0", 4);
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);

  // Unrolled FMAs -- extends compute portion so wave parallelism matters
  b.VFmacF32("v1", "v1", "v1");
  b.VFmacF32("v1", "v1", "v1");
  b.VFmacF32("v1", "v1", "v1");
  b.VFmacF32("v1", "v1", "v1");

  b.MStoreGlobal("s1", "v0", "v1", 4);

  b.Label("exit");
  b.MaskRestoreExec("s10");
  b.BExit();
  return b.Build("multi_wave");
}

// ---- shared_barrier : shared store, barrier, shared load -----------------
static gm::ExecutableKernel BuildSharedBarrierKernel() {
  gm::InstructionBuilder b;
  b.SLoadArg("s0", 0);
  b.SLoadArg("s1", 1);
  b.SLoadArg("s2", 2);

  b.SysGlobalIdX("v0");
  b.SysLocalIdX("v1");                        // local_id (0 .. block_dim-1)
  b.VCmpLtCmask("v0", "s2");
  b.MaskSaveExec("s10");
  b.MaskAndExecCmask();
  b.BIfNoexec("exit");

  // shared[local_id] = local_id + 1
  b.VMov("v2", 1);
  b.VAdd("v3", "v1", "v2");                   // v3 = local_id + 1
  b.MStoreShared("v1", "v3", 4);              // write to shared

  // Drain shared store before barrier
  b.SWaitCnt(UINT32_MAX, 0, UINT32_MAX, UINT32_MAX);

  // Synchronize all waves in the block
  b.SyncBarrier();

  // Read back: v4 = shared[local_id]
  b.MLoadShared("v4", "v1", 4);

  // Store to output[global_id]
  b.MStoreGlobal("s1", "v0", "v4", 4);

  b.Label("exit");
  b.MaskRestoreExec("s10");
  b.BExit();
  return b.Build("shared_barrier");
}

// ---- memory_bound : 8 global loads burst, single waitcnt -----------------
static gm::ExecutableKernel BuildMemoryBoundKernel() {
  gm::InstructionBuilder b;
  b.SLoadArg("s0", 0);
  b.SLoadArg("s1", 1);
  b.SLoadArg("s2", 2);

  b.SysGlobalIdX("v0");
  b.VCmpLtCmask("v0", "s2");
  b.MaskSaveExec("s10");
  b.MaskAndExecCmask();
  b.BIfNoexec("exit");

  // base = global_id * 8  (each thread handles a chunk of 8 elements)
  b.VMov("v15", "v0");
  b.VAdd("v15", "v15", "v15");  // *2
  b.VAdd("v15", "v15", "v15");  // *4
  b.VAdd("v15", "v15", "v15");  // *8

  // Issue 8 global loads -- each with a 4-byte offset stride
  b.MLoadGlobal("v1", "s0", "v15", 4, 0);
  b.MLoadGlobal("v2", "s0", "v15", 4, 4);
  b.MLoadGlobal("v3", "s0", "v15", 4, 8);
  b.MLoadGlobal("v4", "s0", "v15", 4, 12);
  b.MLoadGlobal("v5", "s0", "v15", 4, 16);
  b.MLoadGlobal("v6", "s0", "v15", 4, 20);
  b.MLoadGlobal("v7", "s0", "v15", 4, 24);
  b.MLoadGlobal("v8", "s0", "v15", 4, 28);

  // Wait for ALL global loads to retire
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);

  // Sum the 8 loaded values
  b.VAdd("v10", "v1", "v2");
  b.VAdd("v10", "v10", "v3");
  b.VAdd("v10", "v10", "v4");
  b.VAdd("v10", "v10", "v5");
  b.VAdd("v10", "v10", "v6");
  b.VAdd("v10", "v10", "v7");
  b.VAdd("v10", "v10", "v8");

  b.MStoreGlobal("s1", "v0", "v10", 4);

  b.Label("exit");
  b.MaskRestoreExec("s10");
  b.BExit();
  return b.Build("memory_bound");
}

// ===========================================================================
// Metadata struct for each kernel spec / result
// ===========================================================================

struct KernelSpec {
  std::string name;
  gm::ExecutableKernel (*builder)();
  uint32_t grid_dim_x;
  uint32_t block_dim_x;
  uint32_t shared_memory_bytes;
  uint32_t elements_per_thread;    // input buffer scale factor
};

struct KernelResult {
  std::string name;
  uint32_t grid_dim_x;
  uint32_t block_dim_x;
  uint32_t shared_memory_bytes;
  uint32_t waves_launched;
  uint32_t waves_completed;
  uint32_t max_concurrent_waves;

  // Timing
  uint64_t total_cycles;
  uint64_t active_cycles;
  uint64_t idle_cycles;
  double ipc;
  double active_utilization;

  // Instructions
  uint64_t instructions_executed;
  uint64_t global_loads;
  uint64_t global_stores;
  uint64_t shared_loads;
  uint64_t shared_stores;

  // Stalls
  uint64_t stall_waitcnt;
  uint64_t stall_barrier;
  uint64_t stall_resource;
  uint64_t stall_dependency;
  uint64_t stall_switch_away;
  std::string dominant_stall;
};

// ===========================================================================
// Helpers
// ===========================================================================

static std::string DominantStallLabel(const gm::ProgramCycleStats& s) {
  const std::pair<uint64_t, const char*> vals[] = {
      {s.stall_waitcnt,    "waitcnt"},
      {s.stall_barrier,    "barrier"},
      {s.stall_resource,   "resource"},
      {s.stall_dependency, "dependency"},
      {s.stall_switch_away,"switch_away"},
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
// Kernel runner
// ===========================================================================

static KernelResult RunKernel(const KernelSpec& spec,
                               const std::filesystem::path& trace_dir) {
  // -- Trace & runtime ------------------------------------------------------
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

  // -- Build kernel ---------------------------------------------------------
  const gm::ExecutableKernel kernel = spec.builder();

  // -- Allocate global buffers ----------------------------------------------
  const uint64_t thread_count =
      static_cast<uint64_t>(spec.grid_dim_x) * spec.block_dim_x;
  const uint64_t input_elements = thread_count * spec.elements_per_thread;
  const uint64_t input_bytes  = input_elements * sizeof(uint32_t);
  const uint64_t output_bytes = thread_count  * sizeof(uint32_t);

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

  // -- Launch ---------------------------------------------------------------
  gm::LaunchRequest req;
  req.kernel = &kernel;
  req.mode = gm::ExecutionMode::Cycle;
  req.config.grid_dim_x = spec.grid_dim_x;
  req.config.block_dim_x = spec.block_dim_x;
  req.config.shared_memory_bytes = spec.shared_memory_bytes;
  req.args.PushU64(input_addr);
  req.args.PushU64(output_addr);
  req.args.PushU32(static_cast<uint32_t>(thread_count));

  const auto result = runtime.Launch(req);
  if (!result.ok) {
    throw std::runtime_error(spec.name + " launch failed: " +
                              result.error_message);
  }
  trace.FlushTimeline();

  // -- Gather results -------------------------------------------------------
  KernelResult r;
  r.name               = spec.name;
  r.grid_dim_x         = spec.grid_dim_x;
  r.block_dim_x        = spec.block_dim_x;
  r.shared_memory_bytes = spec.shared_memory_bytes;

  if (result.program_cycle_stats.has_value()) {
    const auto& s = *result.program_cycle_stats;
    r.total_cycles          = s.total_cycles;
    r.active_cycles         = s.active_cycles;
    r.idle_cycles           = s.idle_cycles;
    r.ipc                   = s.IPC();
    r.active_utilization    = s.ActiveUtilization();
    r.instructions_executed = s.instructions_executed;
    r.global_loads          = s.global_loads;
    r.global_stores         = s.global_stores;
    r.shared_loads          = s.shared_loads;
    r.shared_stores         = s.shared_stores;
    r.stall_waitcnt         = s.stall_waitcnt;
    r.stall_barrier         = s.stall_barrier;
    r.stall_resource        = s.stall_resource;
    r.stall_dependency      = s.stall_dependency;
    r.stall_switch_away     = s.stall_switch_away;
    r.waves_launched        = s.waves_launched;
    r.waves_completed       = s.waves_completed;
    r.max_concurrent_waves  = s.max_concurrent_waves;
    r.dominant_stall        = DominantStallLabel(s);
  } else {
    // Fallback: no cycle stats available
    r.total_cycles  = result.total_cycles;
    r.active_cycles = result.total_cycles;
    r.idle_cycles   = 0;
    r.ipc           = 0;
    r.active_utilization = 1.0;
  }

  return r;
}

// ===========================================================================
// Output
// ===========================================================================

static void PrintComparisonTable(std::ostream& os,
                                  const std::vector<KernelResult>& results) {
  const auto sep = [&]() {
    os << std::string(130, '-') << '\n';
  };

  os << "\n";
  os << "========================================================================"
        "================\n";
  os << "  Cycle-Model Validation Kernel Suite\n";
  os << "========================================================================"
        "================\n";
  os << "  All kernels built via InstructionBuilder (no HIP dependency).\n";
  os << "  Values are model cycles -- not real hardware time.\n\n";

  sep();
  os << std::left;
  os << "  " << std::setw(18) << "Kernel"
      << std::right
      << std::setw(5)  << "Grid"
      << std::setw(6)  << "Block"
      << std::setw(6)  << "Smem"
      << std::setw(7)  << "WvLch"
      << std::setw(7)  << "WvMax"
      << std::setw(10) << "Cycles"
      << std::setw(10) << "Active"
      << std::setw(8)  << "IPC"
      << std::setw(7)  << "Util%"
      << std::setw(14) << "DomStall"
      << std::setw(9)  << "Waitcnt"
      << std::setw(9)  << "Barrier"
      << std::setw(10) << "Inst"
      << "\n";
  sep();

  for (const auto& r : results) {
    os << "  " << std::left << std::setw(18) << r.name
        << std::right
        << std::setw(5)  << r.grid_dim_x
        << std::setw(6)  << r.block_dim_x
        << std::setw(6)  << r.shared_memory_bytes
        << std::setw(7)  << r.waves_launched
        << std::setw(7)  << r.max_concurrent_waves
        << std::setw(10) << r.total_cycles
        << std::setw(10) << r.active_cycles
        << std::setw(8)  << FormatDouble(r.ipc, 2)
        << std::setw(7)  << FormatDouble(r.active_utilization * 100.0, 1)
        << std::setw(14) << r.dominant_stall
        << std::setw(9)  << r.stall_waitcnt
        << std::setw(9)  << r.stall_barrier
        << std::setw(10) << r.instructions_executed
        << "\n";
  }
  sep();
  os << "\n";
}

static void WriteDetailedReport(const std::filesystem::path& out_dir,
                                 const std::vector<KernelResult>& results) {
  std::ofstream out(out_dir / "validation_report.txt");
  if (!out) {
    std::cerr << "warning: failed to write validation_report.txt\n";
    return;
  }

  out << "# Cycle-Model Validation Report\n";
  out << "# Generated by examples/17-cycle-validation/cycle_validation_kernels.cpp\n";
  out << "# All values are model cycles, not real hardware time.\n\n";

  for (const auto& r : results) {
    out << "=== " << r.name << " ===\n";
    out << "  Launch:      " << r.grid_dim_x << " block(s) x "
        << r.block_dim_x << " threads"
        << "  smem=" << r.shared_memory_bytes << "\n";
    out << "  Waves:       launched=" << r.waves_launched
        << "  completed=" << r.waves_completed
        << "  max_concurrent=" << r.max_concurrent_waves << "\n";
    out << "  Timing:      total=" << r.total_cycles
        << "  active=" << r.active_cycles
        << "  idle=" << r.idle_cycles << "\n";
    out << "  IPC:         " << FormatDouble(r.ipc, 3) << "\n";
    out << "  Util:        " << FormatDouble(r.active_utilization * 100.0, 1) << "%\n";
    out << "  Instructions:" << r.instructions_executed
        << "  (global_load=" << r.global_loads
        << "  global_store=" << r.global_stores
        << "  shared_load=" << r.shared_loads
        << "  shared_store=" << r.shared_stores << ")\n";
    out << "  Stalls:      dominant=" << r.dominant_stall
        << "  waitcnt=" << r.stall_waitcnt
        << "  barrier=" << r.stall_barrier
        << "  resource=" << r.stall_resource
        << "  dependency=" << r.stall_dependency
        << "  switch_away=" << r.stall_switch_away << "\n";
    out << "\n";
  }
}

// ===========================================================================
// Top-level table of all kernels
// ===========================================================================

static const std::vector<KernelSpec> kAllKernels = {
    {"single_wave",        BuildSingleWaveKernel,       1,   64,    0, 1},
    {"multi_wave",         BuildMultiWaveKernel,        1,  256,    0, 1},
    {"shared_barrier",     BuildSharedBarrierKernel,    1,  256, 1024, 1},
    {"memory_bound",       BuildMemoryBoundKernel,      1,   64,    0, 8},
    {"multi_block",        BuildMultiBlockKernel,       4,   64,    0, 1},
    {"occupancy_stress",   BuildOccupancyStressKernel, 32,  256,    0, 1},
};

// ===========================================================================
// Expected behavior comments (for documentation / trace interpretation)
// ===========================================================================
//
// 1. single_wave  (1 wave, no contention)
//    - Lowest cycle count of all kernels.
//    - Zero stall_barrier, near-zero stall_waitcnt (just the one load
//      with nowhere to hide).
//    - IPC should be high since instructions retire without resource
//      contention from other waves.
//
// 2. multi_wave  (4 waves, 1 block)
//    - Waves mask global load latency: when wave A stalls on waitcnt,
//      the scheduler switches to wave B or C.
//    - stall_waitcnt per wave may be similar, but the active window
//      is better utilised -> higher active_utilization than single_wave.
//    - max_concurrent_waves should reach 4.
//
// 3. shared_barrier  (4 waves, barrier sync)
//    - stall_barrier is the dominant stall category.
//    - Waves arrive at SyncBarrier at different times; early arrivals
//      wait for the straggler.
//    - SWaitCnt before barrier adds a short waitcnt component.
//
// 4. memory_bound  (1 wave, 8 loads before waitcnt)
//    - stall_waitcnt is dominant.  The single wave has no sibling to
//      switch to, so it sits idle during the ~40-cycle DRAM round trip.
//    - total_cycles ~ 8 (issue) + 40 (latency) + compute + store.
//
// 5. multi_block  (4 blocks, 1 wave each)
//    - Block scheduler places blocks on different APs (subject to
//      resident_block_limit_per_ap and AP count).
//    - Total waves = 4, same as multi_wave, but spread across APs.
//    - If AP count > block count, each AP gets 1 wave -> no within-AP
//      contention; behavior similar to 4 independent single_wave runs.
//    - total_cycles should be close to single_wave (parallelism).
//
// 6. occupancy_stress  (32 blocks, 128 waves, vgpr_count=64)
//    - Occupancy calculation uses metadata to determine max waves/PEU.
//    - With the default xcore1000 spec:
//        vgpr_count_per_peu=256, vgpr_alloc_granule=8
//        -> waves per PEU = 256/64 = 4 (subject to granule rounding)
//    - If total PEU capacity < 128 waves, occupancy limiting appears
//      as serialised block dispatch and lower max_concurrent_waves.
// ===========================================================================

}  // anonymous namespace

// ===========================================================================
// main()
// ===========================================================================
int main() {
  const auto out_dir = ResolveOutputDir();
  std::filesystem::create_directories(out_dir);

  std::vector<KernelResult> results;
  results.reserve(kAllKernels.size());

  for (const auto& spec : kAllKernels) {
    const auto trace_dir = out_dir / spec.name;
    std::filesystem::create_directories(trace_dir);

    std::cout << "Running " << spec.name << "  (grid=" << spec.grid_dim_x
              << " block=" << spec.block_dim_x
              << " smem=" << spec.shared_memory_bytes << ") ..."
              << std::flush;

    try {
      auto result = RunKernel(spec, trace_dir);
      results.push_back(std::move(result));
      std::cout << "  OK\n";
    } catch (const std::exception& e) {
      std::cerr << "\nERROR: " << spec.name << ": " << e.what() << "\n";
      // Insert a placeholder result so the table stays aligned
      KernelResult placeholder;
      placeholder.name = spec.name;
      placeholder.grid_dim_x = spec.grid_dim_x;
      placeholder.block_dim_x = spec.block_dim_x;
      placeholder.dominant_stall = "FAILED";
      results.push_back(std::move(placeholder));
    }
  }

  PrintComparisonTable(std::cout, results);
  WriteDetailedReport(out_dir, results);

  std::cout << "Detailed report: " << (out_dir / "validation_report.txt")
            << "\n";
  std::cout << "Trace artifacts per kernel: " << out_dir << "/<kernel>/\n";

  return 0;
}
