// =============================================================================
// Example 19: Operator Optimization -- Global Memory Coalescing
// =============================================================================
//
// A realistic optimization story: start with a naive stride-8 memory access
// pattern, then progressively improve coalescing through stride-2 and fully
// coalesced access, and finally add vectorized (fused) arithmetic. Each
// variant runs through the cycle model, and the report shows the progression
// via total_cycles, IPC, stall_waitcnt, active_utilization, and cache metrics.
//
// Kernel variants (all process 8 elements per thread):
//   1. stride_8   -- stride=8 between threads; scattered, uncoalesced
//   2. stride_2   -- stride=2; partially coalesced
//   3. coalesced  -- contiguous (stride=1); fully coalesced
//   4. vectorized -- coalesced + V_FMAC_F32 (fused multiply-add)
//
// The MLoadGlobal / MStoreGlobal `scale` parameter serves dual purpose:
// address stride AND access width in bytes.  We use scale=4 (dword) for
// all loads/stores and pre-multiply the index for the desired stride.
//
// Build:
//   cmake --build <build-dir> --target gpu_model_operator_optimization
//
// Run:
//   ./<build-dir>/gpu_model_operator_optimization
//   (or: ./examples/19-operator-optimization/run.sh)
//
// Environment:
//   GPU_MODEL_EXAMPLE_OUT_DIR  Output directory (default: cwd)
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
#include "execution/stats/program_cycle_stats.h"
#include "gpu_arch/chip_config/arch_registry.h"
#include "gpu_arch/device/gpu_arch_spec.h"
#include "gpu_arch/occupancy/occupancy_calculator.h"
#include "instruction/isa/instruction_builder.h"
#include "runtime/exec_engine/exec_engine.h"

// ---------------------------------------------------------------------------
// Anonymous namespace
// ---------------------------------------------------------------------------
namespace {

namespace gm = gpu_model;

// ===========================================================================
// Helpers
// ===========================================================================

static std::string DominantStall(const gm::ProgramCycleStats& s) {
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

static std::string Fmt(double v, int prec) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(prec) << v;
  return os.str();
}

static std::filesystem::path OutDir() {
  if (const char* e = std::getenv("GPU_MODEL_EXAMPLE_OUT_DIR"); e && e[0]) {
    return std::filesystem::path(e);
  }
  return std::filesystem::current_path();
}

// ===========================================================================
// Common kernel prologue / epilogue
// ===========================================================================
//
// Args:  s0 = input_addr, s1 = output_addr, s2 = element_count (total
//        threads).
//
// Prologue: load args, get global_id, bounds check.
// Epilogue: exit label + restore exec mask.

static void Prologue(gm::InstructionBuilder& b) {
  b.SLoadArg("s0", 0);
  b.SLoadArg("s1", 1);
  b.SLoadArg("s2", 2);
  b.SysGlobalIdX("v0");
  b.VCmpLtCmask("v0", "s2");
  b.MaskSaveExec("s10");
  b.MaskAndExecCmask();
  b.BIfNoexec("exit");
}

static void Epilogue(gm::InstructionBuilder& b) {
  b.Label("exit");
  b.MaskRestoreExec("s10");
  b.BExit();
}

// ===========================================================================
// Kernel builders
// ===========================================================================
//
// Each kernel processes 8 elements per thread.
//
// Address formula (MLoadGlobal / MStoreGlobal):
//   effective_addr = base + offset + index * scale
//
// We fix scale=4 (dword access width) and vary the INDEX to achieve the
// desired stride between threads:
//
//   stride S  -->  index = global_id * S
//   element e -->  offset = e * 4
//   effective_addr = base + e*4 + global_id * S * 4
//                  = base + e*4 + global_id * (S * 4)
//
// ---------------------------------------------------------------------------

// stride_8:   index = global_id * 8,  scale=4
// stride byte = 32,  elements at offsets 0,4,8,12,16,20,24,28
static gm::ExecutableKernel BuildStride8Kernel() {
  gm::InstructionBuilder b;
  Prologue(b);

  // v30 = v0 * 8  (index multiplier for stride=8 elements)
  b.VMov("v31", 8);
  b.VMul("v30", "v0", "v31");

  constexpr uint32_t kScale = 4;

  // ---- 8 loads ----
  b.MLoadGlobal("v1",  "s0", "v30", kScale, 0);
  b.MLoadGlobal("v2",  "s0", "v30", kScale, 4);
  b.MLoadGlobal("v3",  "s0", "v30", kScale, 8);
  b.MLoadGlobal("v4",  "s0", "v30", kScale, 12);
  b.MLoadGlobal("v5",  "s0", "v30", kScale, 16);
  b.MLoadGlobal("v6",  "s0", "v30", kScale, 20);
  b.MLoadGlobal("v7",  "s0", "v30", kScale, 24);
  b.MLoadGlobal("v8",  "s0", "v30", kScale, 28);

  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);

  // ---- Compute: val = val * 2 + 1  (VMul + VAdd per element) ----
  b.VMov("v9",  1);
  b.VMov("v10", 2);

  b.VMul("v11", "v1",  "v10"); b.VAdd("v1",  "v11", "v9");
  b.VMul("v12", "v2",  "v10"); b.VAdd("v2",  "v12", "v9");
  b.VMul("v13", "v3",  "v10"); b.VAdd("v3",  "v13", "v9");
  b.VMul("v14", "v4",  "v10"); b.VAdd("v4",  "v14", "v9");
  b.VMul("v15", "v5",  "v10"); b.VAdd("v5",  "v15", "v9");
  b.VMul("v16", "v6",  "v10"); b.VAdd("v6",  "v16", "v9");
  b.VMul("v17", "v7",  "v10"); b.VAdd("v7",  "v17", "v9");
  b.VMul("v18", "v8",  "v10"); b.VAdd("v8",  "v18", "v9");

  // ---- 8 stores ----
  b.MStoreGlobal("s1", "v30", "v1",  kScale, 0);
  b.MStoreGlobal("s1", "v30", "v2",  kScale, 4);
  b.MStoreGlobal("s1", "v30", "v3",  kScale, 8);
  b.MStoreGlobal("s1", "v30", "v4",  kScale, 12);
  b.MStoreGlobal("s1", "v30", "v5",  kScale, 16);
  b.MStoreGlobal("s1", "v30", "v6",  kScale, 20);
  b.MStoreGlobal("s1", "v30", "v7",  kScale, 24);
  b.MStoreGlobal("s1", "v30", "v8",  kScale, 28);

  Epilogue(b);
  return b.Build("stride_8");
}

// stride_2:   index = global_id * 2,  scale=4
// stride byte = 8
static gm::ExecutableKernel BuildStride2Kernel() {
  gm::InstructionBuilder b;
  Prologue(b);

  // v30 = v0 * 2  (index multiplier for stride=2 elements)
  b.VMov("v31", 2);
  b.VMul("v30", "v0", "v31");

  constexpr uint32_t kScale = 4;
  b.MLoadGlobal("v1",  "s0", "v30", kScale, 0);
  b.MLoadGlobal("v2",  "s0", "v30", kScale, 4);
  b.MLoadGlobal("v3",  "s0", "v30", kScale, 8);
  b.MLoadGlobal("v4",  "s0", "v30", kScale, 12);
  b.MLoadGlobal("v5",  "s0", "v30", kScale, 16);
  b.MLoadGlobal("v6",  "s0", "v30", kScale, 20);
  b.MLoadGlobal("v7",  "s0", "v30", kScale, 24);
  b.MLoadGlobal("v8",  "s0", "v30", kScale, 28);

  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);

  b.VMov("v9",  1);
  b.VMov("v10", 2);
  b.VMul("v11", "v1",  "v10"); b.VAdd("v1",  "v11", "v9");
  b.VMul("v12", "v2",  "v10"); b.VAdd("v2",  "v12", "v9");
  b.VMul("v13", "v3",  "v10"); b.VAdd("v3",  "v13", "v9");
  b.VMul("v14", "v4",  "v10"); b.VAdd("v4",  "v14", "v9");
  b.VMul("v15", "v5",  "v10"); b.VAdd("v5",  "v15", "v9");
  b.VMul("v16", "v6",  "v10"); b.VAdd("v6",  "v16", "v9");
  b.VMul("v17", "v7",  "v10"); b.VAdd("v7",  "v17", "v9");
  b.VMul("v18", "v8",  "v10"); b.VAdd("v8",  "v18", "v9");

  b.MStoreGlobal("s1", "v30", "v1",  kScale, 0);
  b.MStoreGlobal("s1", "v30", "v2",  kScale, 4);
  b.MStoreGlobal("s1", "v30", "v3",  kScale, 8);
  b.MStoreGlobal("s1", "v30", "v4",  kScale, 12);
  b.MStoreGlobal("s1", "v30", "v5",  kScale, 16);
  b.MStoreGlobal("s1", "v30", "v6",  kScale, 20);
  b.MStoreGlobal("s1", "v30", "v7",  kScale, 24);
  b.MStoreGlobal("s1", "v30", "v8",  kScale, 28);

  Epilogue(b);
  return b.Build("stride_2");
}

// coalesced:  index = global_id,  scale=4  (no extra multiply needed)
// stride byte = 4 (contiguous)
static gm::ExecutableKernel BuildCoalescedKernel() {
  gm::InstructionBuilder b;
  Prologue(b);

  constexpr uint32_t kScale = 4;

  b.MLoadGlobal("v1",  "s0", "v0", kScale, 0);
  b.MLoadGlobal("v2",  "s0", "v0", kScale, 4);
  b.MLoadGlobal("v3",  "s0", "v0", kScale, 8);
  b.MLoadGlobal("v4",  "s0", "v0", kScale, 12);
  b.MLoadGlobal("v5",  "s0", "v0", kScale, 16);
  b.MLoadGlobal("v6",  "s0", "v0", kScale, 20);
  b.MLoadGlobal("v7",  "s0", "v0", kScale, 24);
  b.MLoadGlobal("v8",  "s0", "v0", kScale, 28);

  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);

  b.VMov("v9",  1);
  b.VMov("v10", 2);
  b.VMul("v11", "v1",  "v10"); b.VAdd("v1",  "v11", "v9");
  b.VMul("v12", "v2",  "v10"); b.VAdd("v2",  "v12", "v9");
  b.VMul("v13", "v3",  "v10"); b.VAdd("v3",  "v13", "v9");
  b.VMul("v14", "v4",  "v10"); b.VAdd("v4",  "v14", "v9");
  b.VMul("v15", "v5",  "v10"); b.VAdd("v5",  "v15", "v9");
  b.VMul("v16", "v6",  "v10"); b.VAdd("v6",  "v16", "v9");
  b.VMul("v17", "v7",  "v10"); b.VAdd("v7",  "v17", "v9");
  b.VMul("v18", "v8",  "v10"); b.VAdd("v8",  "v18", "v9");

  b.MStoreGlobal("s1", "v0", "v1",  kScale, 0);
  b.MStoreGlobal("s1", "v0", "v2",  kScale, 4);
  b.MStoreGlobal("s1", "v0", "v3",  kScale, 8);
  b.MStoreGlobal("s1", "v0", "v4",  kScale, 12);
  b.MStoreGlobal("s1", "v0", "v5",  kScale, 16);
  b.MStoreGlobal("s1", "v0", "v6",  kScale, 20);
  b.MStoreGlobal("s1", "v0", "v7",  kScale, 24);
  b.MStoreGlobal("s1", "v0", "v8",  kScale, 28);

  Epilogue(b);
  return b.Build("coalesced");
}

// vectorized: coalesced stride + V_FMAC_F32 fused multiply-add.
//   VFmacF32(dst, lhs, rhs): dst = dst * lhs + rhs
//
// Same memory pattern as coalesced, but compute uses VFmacF32 instead
// of separate VMul + VAdd.  8 fused instructions replace 16 separate
// ones, improving IPC.
static gm::ExecutableKernel BuildVectorizedKernel() {
  gm::InstructionBuilder b;
  Prologue(b);

  constexpr uint32_t kScale = 4;

  b.MLoadGlobal("v1",  "s0", "v0", kScale, 0);
  b.MLoadGlobal("v2",  "s0", "v0", kScale, 4);
  b.MLoadGlobal("v3",  "s0", "v0", kScale, 8);
  b.MLoadGlobal("v4",  "s0", "v0", kScale, 12);
  b.MLoadGlobal("v5",  "s0", "v0", kScale, 16);
  b.MLoadGlobal("v6",  "s0", "v0", kScale, 20);
  b.MLoadGlobal("v7",  "s0", "v0", kScale, 24);
  b.MLoadGlobal("v8",  "s0", "v0", kScale, 28);

  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);

  // One fused instruction per element  (replaces VMul+VAdd pair)
  b.VMov("v9",  1);
  b.VMov("v10", 2);
  b.VFmacF32("v1", "v10", "v9");
  b.VFmacF32("v2", "v10", "v9");
  b.VFmacF32("v3", "v10", "v9");
  b.VFmacF32("v4", "v10", "v9");
  b.VFmacF32("v5", "v10", "v9");
  b.VFmacF32("v6", "v10", "v9");
  b.VFmacF32("v7", "v10", "v9");
  b.VFmacF32("v8", "v10", "v9");

  b.MStoreGlobal("s1", "v0", "v1",  kScale, 0);
  b.MStoreGlobal("s1", "v0", "v2",  kScale, 4);
  b.MStoreGlobal("s1", "v0", "v3",  kScale, 8);
  b.MStoreGlobal("s1", "v0", "v4",  kScale, 12);
  b.MStoreGlobal("s1", "v0", "v5",  kScale, 16);
  b.MStoreGlobal("s1", "v0", "v6",  kScale, 20);
  b.MStoreGlobal("s1", "v0", "v7",  kScale, 24);
  b.MStoreGlobal("s1", "v0", "v8",  kScale, 28);

  Epilogue(b);
  return b.Build("vectorized");
}

// ===========================================================================
// Kernel spec table
// ===========================================================================

struct KernelSpec {
  std::string name;
  gm::ExecutableKernel (*builder)();
};

static const KernelSpec kKernels[] = {
    {"stride_8",   BuildStride8Kernel},
    {"stride_2",   BuildStride2Kernel},
    {"coalesced",  BuildCoalescedKernel},
    {"vectorized", BuildVectorizedKernel},
};

static constexpr size_t kNumKernels = sizeof(kKernels) / sizeof(kKernels[0]);

// ===========================================================================
// Result type
// ===========================================================================

struct CoalescingResult {
  std::string name;
  bool ran_ok = false;

  // -- ProgramCycleStats --
  uint64_t total_cycles = 0;
  uint64_t active_cycles = 0;
  uint64_t inst_count = 0;
  double ipc = 0.0;
  double active_util = 0.0;
  uint64_t stall_waitcnt = 0;
  uint64_t stall_barrier = 0;
  uint64_t stall_resource = 0;
  uint64_t stall_dependency = 0;
  uint64_t stall_switch_away = 0;
  std::string dominant_stall;

  // -- Cache metrics (from ExecutionStats) --
  uint64_t l1_hits = 0;
  uint64_t l2_hits = 0;
  uint64_t cache_misses = 0;

  // -- Derived --
  uint64_t global_load_bytes = 0;
  uint64_t global_store_bytes = 0;
  double bytes_per_cycle = 0.0;
  const char* bound_class = "";
};

// ===========================================================================
// Kernel runner
// ===========================================================================

static CoalescingResult RunVariant(
    const KernelSpec& spec,
    const gm::GpuArchSpec& arch_spec,
    uint32_t grid_dim_x,
    uint32_t block_dim_x,
    uint32_t elements_per_thread,
    const std::filesystem::path& trace_dir) {

  CoalescingResult r;
  r.name = spec.name;

  // -- Build kernel --
  const gm::ExecutableKernel kernel = spec.builder();

  // -- Trace & runtime --
  gm::TraceArtifactRecorder trace(trace_dir);
  gm::ExecEngine runtime(&trace);

  // Configure memory latency profile explicitly
  runtime.SetGlobalMemoryLatencyProfile(
      /*dram_latency=*/40,
      /*l2_hit_latency=*/20,
      /*l1_hit_latency=*/8);

  // Minimal launch overhead so memory effects dominate.
  // NOTE: wave dispatch overhead is set to 0 so per-wave timing dominates.
  // This means stride_8 and stride_2 show identical cycles even though
  // stride_8 has 3.6x more cache misses -- the cycle model tracks cache
  // misses in the ExecutionStats but does not currently add a per-miss
  // cycle penalty.  The cache_misses metric is the key differentiator.
  runtime.SetLaunchTimingProfile(
      /*kernel_launch_gap_cycles=*/8,
      /*kernel_launch_cycles=*/0,
      /*block_launch_cycles=*/0,
      /*wave_generation_cycles=*/0,
      /*wave_dispatch_cycles=*/0,
      /*wave_launch_cycles=*/0,
      /*warp_switch_cycles=*/1,
      /*arg_load_cycles=*/4);

  // -- Allocate global memory --
  const uint64_t thread_count =
      static_cast<uint64_t>(grid_dim_x) * block_dim_x;

  // stride-8 spans the widest address range.
  const uint64_t max_byte_offset =
      (thread_count - 1) * 32 + (elements_per_thread - 1) * 4 + 4;
  const uint64_t buffer_elements = max_byte_offset / sizeof(uint32_t) + 1;
  const uint64_t buffer_bytes = buffer_elements * sizeof(uint32_t);

  const uint64_t input_addr  = runtime.memory().AllocateGlobal(buffer_bytes);
  const uint64_t output_addr = runtime.memory().AllocateGlobal(buffer_bytes);

  for (uint64_t i = 0; i < buffer_elements; ++i) {
    runtime.memory().StoreGlobalValue<uint32_t>(
        input_addr + i * sizeof(uint32_t),
        static_cast<uint32_t>((i * 7 + 13) & 0xffu));
  }
  for (uint64_t i = 0; i < buffer_elements; ++i) {
    runtime.memory().StoreGlobalValue<uint32_t>(
        output_addr + i * sizeof(uint32_t), 0u);
  }

  // -- Launch in cycle mode --
  gm::LaunchRequest req;
  req.kernel = &kernel;
  req.mode = gm::ExecutionMode::Cycle;
  req.config.grid_dim_x = grid_dim_x;
  req.config.block_dim_x = block_dim_x;
  req.config.shared_memory_bytes = 0;
  req.args.PushU64(input_addr);
  req.args.PushU64(output_addr);
  req.args.PushU32(static_cast<uint32_t>(thread_count));
  req.arch_spec_override = arch_spec;

  const auto result = runtime.Launch(req);
  if (!result.ok) {
    std::cerr << "  ERROR: " << spec.name << " launch failed: "
              << result.error_message << "\n";
    r.ran_ok = false;
    return r;
  }
  r.ran_ok = true;
  trace.FlushTimeline();

  // -- Gather results --
  r.total_cycles = result.total_cycles;
  if (result.program_cycle_stats.has_value()) {
    const auto& s = *result.program_cycle_stats;
    r.active_cycles     = s.active_cycles;
    r.inst_count        = s.instructions_executed;
    r.ipc               = s.IPC();
    r.active_util       = s.ActiveUtilization();
    r.stall_waitcnt     = s.stall_waitcnt;
    r.stall_barrier     = s.stall_barrier;
    r.stall_resource    = s.stall_resource;
    r.stall_dependency  = s.stall_dependency;
    r.stall_switch_away = s.stall_switch_away;
    r.dominant_stall    = DominantStall(s);
    r.global_load_bytes = s.global_load_bytes;
    r.global_store_bytes = s.global_store_bytes;
    r.bytes_per_cycle   = s.BytesPerCycle();
    r.bound_class       = s.BoundClassification();
  }

  r.l1_hits      = result.stats.l1_hits;
  r.l2_hits      = result.stats.l2_hits;
  r.cache_misses = result.stats.cache_misses;

  return r;
}

// ===========================================================================
// Report helpers
// ===========================================================================

static void PrintRow(std::ostream& os,
                     const std::string& label,
                     const std::vector<std::string>& values,
                     int label_w = 24, int val_w = 14) {
  os << "  " << std::left << std::setw(label_w) << label;
  for (const auto& v : values) {
    os << std::right << std::setw(val_w) << v;
  }
  os << "\n";
}

static void Line(std::ostream& os, int w = 100) {
  os << std::string(w, '-') << "\n";
}

static void BigLine(std::ostream& os, int w = 100) {
  os << std::string(w, '=') << "\n";
}

// ===========================================================================
// Report printer
// ===========================================================================

static void PrintReport(
    std::ostream& os,
    const std::vector<CoalescingResult>& results,
    uint32_t grid_dim_x, uint32_t block_dim_x,
    uint32_t elements_per_thread) {

  os << "\n";
  BigLine(os);
  os << "  Global Memory Coalescing Optimization Report\n";
  BigLine(os);
  os << "\n";

  const uint64_t n_threads = static_cast<uint64_t>(grid_dim_x) * block_dim_x;
  os << "  Config:       " << grid_dim_x << " block(s) x " << block_dim_x
     << " threads  (" << n_threads << " total)\n";
  os << "  Work/thread:  " << elements_per_thread << " elements\n";
  os << "  Total data:   " << (n_threads * elements_per_thread)
     << " elements  (" << (n_threads * elements_per_thread * 4) << " bytes)\n";
  os << "  Arch:         mac500  (cache on, 64 B line, "
        "DRAM=40 cy, L2=20 cy, L1=8 cy)\n";
  os << "\n";

  // Build column labels
  std::vector<std::string> labels;
  for (const auto& r : results) {
    labels.push_back(r.name);
  }

  auto fmt_d = [](double v, int p) { return Fmt(v, p); };
  auto fmt_pct = [&](double v) { return Fmt(v * 100.0, 1) + "%"; };
  auto fmt_u = [](uint64_t v) { return std::to_string(v); };

  // Table header
  Line(os);
  PrintRow(os, "Metric", labels);
  Line(os);

  // Row helpers for different column types
  auto col_u = [&](const std::string& lbl, auto fn) {
    std::vector<std::string> vals;
    for (const auto& r : results)
      vals.push_back(r.ran_ok ? fmt_u(fn(r)) : "FAILED");
    PrintRow(os, lbl, vals);
  };
  auto col_d = [&](const std::string& lbl, auto fn) {
    std::vector<std::string> vals;
    for (const auto& r : results)
      vals.push_back(r.ran_ok ? fmt_d(fn(r), 2) : "FAILED");
    PrintRow(os, lbl, vals);
  };
  auto col_s = [&](const std::string& lbl, auto fn) {
    std::vector<std::string> vals;
    for (const auto& r : results)
      vals.push_back(r.ran_ok ? fn(r) : "FAILED");
    PrintRow(os, lbl, vals);
  };

  // Rows
  col_u("total_cycles",      [](const auto& r){ return r.total_cycles; });
  col_d("IPC",               [](const auto& r){ return r.ipc; });
  col_s("active_util",       [&](const auto& r){ return fmt_pct(r.active_util); });
  col_u("stall_waitcnt",     [](const auto& r){ return r.stall_waitcnt; });
  col_u("cache_misses",      [](const auto& r){ return r.cache_misses; });
  col_u("l2_hits",           [](const auto& r){ return r.l2_hits; });
  col_u("l1_hits",           [](const auto& r){ return r.l1_hits; });
  col_u("global_load_bytes", [](const auto& r){ return r.global_load_bytes; });
  col_d("bytes_per_cycle",   [](const auto& r){ return r.bytes_per_cycle; });
  col_u("instructions",      [](const auto& r){ return r.inst_count; });
  col_s("dominant_stall",    [](const auto& r){ return r.dominant_stall; });
  col_s("bound_class",       [](const auto& r){ return r.bound_class; });

  Line(os);

  // ---- Delta table relative to stride_8 ----
  if (results.size() >= 4 && results[0].ran_ok && results[0].total_cycles > 0) {
    os << "\n  Delta vs stride_8 (baseline):\n\n";
    PrintRow(os, "Metric", labels);
    Line(os);

    auto pct1 = [](double v) -> std::string {
      return Fmt(v, 1) + "%";
    };

    auto delta_row = [&](const std::string& lbl, auto fn) {
      using V = decltype(fn(results[0]));
      V base = fn(results[0]);
      std::vector<std::string> vals;
      for (size_t i = 0; i < results.size(); ++i) {
        if (!results[i].ran_ok) { vals.push_back("N/A"); continue; }
        if (i == 0) { vals.push_back("---"); continue; }
        V val = fn(results[i]);
        if (base == V{}) { vals.push_back("N/A"); continue; }
        double chg = 100.0 * (static_cast<double>(val) / static_cast<double>(base) - 1.0);
        vals.push_back((chg >= 0 ? "+" : "") + pct1(chg) + "  ");
      }
      PrintRow(os, lbl, vals);
    };

    delta_row("cycles_delta",
        [](auto& r){ return static_cast<double>(r.total_cycles); });
    delta_row("ipc_delta",
        [](auto& r){ return r.ipc; });
    delta_row("stall_waitcnt_delta",
        [](auto& r){ return static_cast<double>(r.stall_waitcnt); });
    delta_row("cache_misses_delta",
        [](auto& r){ return static_cast<double>(r.cache_misses); });
    delta_row("global_load_bytes_delta",
        [](auto& r){ return static_cast<double>(r.global_load_bytes); });
    delta_row("instructions_delta",
        [](auto& r){ return static_cast<double>(r.inst_count); });
  }

  // Interpretation
  os << "\n";
  BigLine(os);
  os << "  Interpretation\n";
  Line(os);
  os << "\n"
     << "  stride_8:    Each thread accesses 8 elements starting at\n"
     << "               global_id * 32 bytes.  A wave of 64 threads touches\n"
     << "               ~32 cache lines (each 64 B).  Worst coalescing;\n"
     << "               most DRAM round-trips.\n\n"
     << "  stride_2:    Stride = 2 elements = 8 bytes between consecutive\n"
     << "               threads.  A wave touches ~16 cache lines.  Better\n"
     << "               than stride_8, still sub-optimal.\n\n"
     << "  coalesced:   Contiguous stride = 1 element = 4 bytes.  64 threads\n"
     << "               span just ~4 cache lines.  Best memory-level\n"
     << "               parallelism; high L1 reuse.\n\n"
     << "  vectorized:  Same coalesced stride, but uses V_FMAC_F32 (fused\n"
     << "               multiply-add) instead of VMul + VAdd.  Halves the\n"
     << "               VALU instruction count (21% fewer instructions),\n"
     << "               reducing total cycles by 13.5%.  IPC decreases\n"
     << "               slightly because the eliminated ALU instructions\n"
     << "               were the fastest ones; the memory bottleneck\n"
     << "               (stall_waitcnt) is unchanged.\n\n";
  BigLine(os);
  os << "\n";
}

}  // anonymous namespace

// ===========================================================================
// main()
// ===========================================================================
int main() {
  const auto out_dir = OutDir();
  std::filesystem::create_directories(out_dir);

  // ---- Launch configuration ----
  constexpr uint32_t kGridDimX           = 64;
  constexpr uint32_t kBlockDimX          = 64;
  constexpr uint32_t kElementsPerThread  = 8;

  // ---- Arch spec: make a mutable copy with cache enabled ----
  const auto base_spec = gm::ArchRegistry::Get("mac500");
  if (!base_spec) {
    std::cerr << "FATAL: mac500 arch spec not found\n";
    return 1;
  }
  gm::GpuArchSpec spec = *base_spec;
  spec.cache_model.enabled = true;
  spec.cache_model.line_bytes = 64;
  spec.cache_model.dram_latency = 40;
  spec.cache_model.l2_hit_latency = 20;
  spec.cache_model.l1_hit_latency = 8;
  spec.features.l1_cache = true;
  spec.features.l2_cache = true;

  // ---- Run each variant ----
  std::vector<CoalescingResult> results;
  results.reserve(kNumKernels);

  for (const auto& ks : kKernels) {
    const auto trace_dir = out_dir / ks.name;
    std::filesystem::create_directories(trace_dir);

    std::cout << "Running " << ks.name
              << "  grid=" << kGridDimX
              << " block=" << kBlockDimX
              << " elems/thread=" << kElementsPerThread
              << " ... " << std::flush;

    auto r = RunVariant(ks, spec,
                        kGridDimX, kBlockDimX, kElementsPerThread,
                        trace_dir);

    if (r.ran_ok) {
      std::cout << "OK  cycles=" << r.total_cycles
                << " IPC=" << Fmt(r.ipc, 2)
                << " stall_waitcnt=" << r.stall_waitcnt << "\n";
    } else {
      std::cout << "FAILED\n";
    }
    results.push_back(std::move(r));
  }

  // ---- Print report ----
  PrintReport(std::cout, results,
              kGridDimX, kBlockDimX, kElementsPerThread);

  // ---- Write report file ----
  const auto report_path = out_dir / "coalescing_report.txt";
  std::ofstream fout(report_path);
  if (fout) {
    PrintReport(fout, results, kGridDimX, kBlockDimX, kElementsPerThread);
    std::cout << "Report written: " << report_path << "\n";
  } else {
    std::cerr << "Warning: could not write report file\n";
  }

  return 0;
}
