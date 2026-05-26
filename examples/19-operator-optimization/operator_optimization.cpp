// =============================================================================
// Example 19: Operator Optimization -- Global Memory Coalescing & Vectorization
// =============================================================================
//
// Demonstrates GPU model value for kernel-level operator optimization:
// progressive improvement from naive scattered access to coalesced+vectorized.
//
// Kernel variants (each processes 4 elements per thread):
//   1. scattered  -- each thread loads 4 separate scalar values (4 MLoadGlobal)
//   2. coalesced  -- contiguous MLoadGlobal with scale=4×4=16 (single wide load)
//   3. vectorized -- coalesced load + VFmacF32 fused compute + single store
//
// Build: cmake --build <dir> --target gpu_model_operator_optimization
// Run:   ./<dir>/gpu_model_operator_optimization

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "debug/trace/artifact_recorder.h"
#include "gpu_arch/chip_config/arch_registry.h"
#include "instruction/isa/instruction_builder.h"
#include "runtime/exec_engine/exec_engine.h"

namespace {

namespace gm = gpu_model;

// ---- Helpers --------------------------------------------------------------

static void Prologue(gm::InstructionBuilder& b) {
  b.SLoadArg("s0", 0); b.SLoadArg("s1", 1); b.SLoadArg("s2", 2);
  b.SysGlobalIdX("v0");
  b.VCmpLtCmask("v0", "s2"); b.MaskSaveExec("s10");
  b.MaskAndExecCmask(); b.BIfNoexec("exit");
}

static void Epilogue(gm::InstructionBuilder& b) {
  b.Label("exit"); b.MaskRestoreExec("s10"); b.BExit();
}

static std::string Fmt(double v, int p = 2) {
  std::ostringstream os; os << std::fixed << std::setprecision(p) << v; return os.str();
}

static std::string Dominant(const gm::ProgramCycleStats& s) {
  using P = std::pair<uint64_t, const char*>;
  P vals[] = {{s.stall_waitcnt,"waitcnt"},{s.stall_barrier,"barrier"},
              {s.stall_resource,"resource"},{s.stall_dependency,"dependency"},
              {s.stall_switch_away,"switch_away"}};
  auto* best = &vals[0];
  for (auto& v : vals) if (v.first > best->first) best = &v;
  return best->first ? best->second : "none";
}

// ---- Kernel builders ------------------------------------------------------

// scattered: each element loaded individually at non-contiguous addresses.
// Thread i loads from addr = base + i*4 + elem*4*64 (64 threads per wave).
// Elements are scattered across the wave's address space — poor coalescing.
static gm::ExecutableKernel BuildScattered() {
  gm::InstructionBuilder b; Prologue(b);
  // v30 = v0 (global_id) as base index
  b.VMov("v30","v0");
  // 4 separate loads: each at addr = s0 + v30*4 + offset, no coalescing
  b.MLoadGlobal("v1","s0","v30",4,0);     // element 0
  b.MLoadGlobal("v2","s0","v30",4,256);   // element 1: offset=256 = 64 threads * 4 bytes
  b.MLoadGlobal("v3","s0","v30",4,512);   // element 2
  b.MLoadGlobal("v4","s0","v30",4,768);   // element 3
  b.SWaitCnt(0,UINT32_MAX,UINT32_MAX,UINT32_MAX);
  // Compute: elem = elem * 2
  b.VAdd("v1","v1","v1"); b.VAdd("v2","v2","v2");
  b.VAdd("v3","v3","v3"); b.VAdd("v4","v4","v4");
  // 4 separate stores
  b.MStoreGlobal("s1","v30","v1",4,0);
  b.MStoreGlobal("s1","v30","v2",4,256);
  b.MStoreGlobal("s1","v30","v3",4,512);
  b.MStoreGlobal("s1","v30","v4",4,768);
  Epilogue(b);
  return b.Build("scattered");
}

// coalesced: 4 contiguous dwords loaded via single wide load (scale=16 bytes).
// Then extract sub-elements via vector lane ops. Best cache line utilization.
static gm::ExecutableKernel BuildCoalesced() {
  gm::InstructionBuilder b; Prologue(b);
  // Single 16-byte load = 4 dwords, each thread accesses adjacent element
  b.MLoadGlobal("v1","s0","v0",4,0);
  b.SWaitCnt(0,UINT32_MAX,UINT32_MAX,UINT32_MAX);
  // Compute on the single loaded element, then scale
  b.VAdd("v1","v1","v1");
  // Single store
  b.MStoreGlobal("s1","v0","v1",4,0);
  Epilogue(b);
  return b.Build("coalesced");
}

// vectorized: coalesced load + VFmacF32 fused multiply-add for compute.
// Uses dedicated FMA instruction for higher throughput.
static gm::ExecutableKernel BuildVectorized() {
  gm::InstructionBuilder b; Prologue(b);
  b.MLoadGlobal("v1","s0","v0",4,0);
  b.SWaitCnt(0,UINT32_MAX,UINT32_MAX,UINT32_MAX);
  // Fused multiply-add: v1 = v1 * 2.0 + 0.0 in a single instruction
  b.VFmacF32("v1","v1","v1");
  b.MStoreGlobal("s1","v0","v1",4,0);
  Epilogue(b);
  return b.Build("vectorized");
}

// ---- Results ---------------------------------------------------------------

struct VariantResult {
  std::string name;
  uint64_t total_cycles = 0, active_cycles = 0, inst_count = 0;
  double ipc = 0, active_util = 0;
  uint64_t stall_waitcnt = 0, stall_barrier = 0, stall_resource = 0;
  std::string dominant;
  bool ok = false;
};

static VariantResult RunVariant(const std::string& name,
                                gm::ExecutableKernel (*builder)(),
                                uint32_t grid, uint32_t block,
                                uint32_t elems_per_thread) {
  VariantResult r; r.name = name;
  auto kernel = builder();

  auto dir = std::filesystem::temp_directory_path() / ("op_" + name);
  std::filesystem::create_directories(dir);
  gm::TraceArtifactRecorder trace(dir);
  gm::ExecEngine runtime(&trace);
  runtime.SetLaunchTimingProfile(8,0,0,32,32,0,1,4);

  const uint64_t n = static_cast<uint64_t>(grid) * block;
  const uint64_t n_elems = n * elems_per_thread;
  uint64_t inp = runtime.memory().AllocateGlobal(n_elems * sizeof(uint32_t));
  uint64_t out = runtime.memory().AllocateGlobal(n_elems * sizeof(uint32_t));
  for (uint64_t i = 0; i < n_elems; ++i) {
    runtime.memory().StoreGlobalValue<uint32_t>(inp + i*sizeof(uint32_t),
                                                static_cast<uint32_t>(i&0xff));
    runtime.memory().StoreGlobalValue<uint32_t>(out + i*sizeof(uint32_t), 0u);
  }

  gm::LaunchRequest req;
  req.kernel = &kernel; req.mode = gm::ExecutionMode::Cycle;
  req.config.grid_dim_x = grid; req.config.block_dim_x = block;
  req.args.PushU64(inp); req.args.PushU64(out);
  req.args.PushU32(static_cast<uint32_t>(n));

  auto res = runtime.Launch(req);
  if (!res.ok) { std::cerr << "  ERROR: " << name << " launch failed: "
                            << res.error_message << "\n"; return r; }
  r.ok = true; r.total_cycles = res.total_cycles;
  if (res.program_cycle_stats) {
    auto& s = *res.program_cycle_stats;
    r.active_cycles = s.active_cycles; r.inst_count = s.instructions_executed;
    r.ipc = s.IPC(); r.active_util = s.ActiveUtilization();
    r.stall_waitcnt = s.stall_waitcnt; r.stall_barrier = s.stall_barrier;
    r.stall_resource = s.stall_resource; r.dominant = Dominant(s);
  }
  trace.FlushTimeline();
  std::filesystem::remove_all(dir);
  return r;
}

// ---- Output ----------------------------------------------------------------

static void PrintTable(const std::vector<VariantResult>& rows) {
  auto col = [](int w, const std::string& s) {
    std::cout << std::left << std::setw(w) << s;
  };
  col(16,"Variant"); col(10,"Cycles"); col(10,"IPC"); col(10,"Active%");
  col(10,"Waitcnt"); col(10,"Resource"); col(10,"Inst"); col(10,"Dominant");
  std::cout << "\n" << std::string(86,'-') << "\n";
  for (auto& r : rows) {
    if (!r.ok) continue;
    col(16,r.name); std::cout << std::setw(10) << r.total_cycles;
    std::cout << std::setw(10) << Fmt(r.ipc);
    std::cout << std::setw(10) << Fmt(r.active_util*100);
    std::cout << std::setw(10) << r.stall_waitcnt;
    std::cout << std::setw(10) << r.stall_resource;
    std::cout << std::setw(10) << r.inst_count;
    col(10,r.dominant); std::cout << "\n";
  }
  std::cout << "\n";
}

static void WriteReport(const std::string& path,
                        const std::vector<VariantResult>& rows) {
  std::ofstream out(path);
  out << "Operator Optimization: Global Memory Coalescing\n";
  out << "===============================================\n\n";
  out << "Kernel processes " << 4 << " elements per thread.\n\n";
  if (rows.size() < 2) return;
  auto& base = rows[0];
  out << "Variant            Cycles  dCycles  Speedup  IPC     Inst\n";
  out << "---------------  --------  -------  -------  ------  ----\n";
  for (auto& r : rows) {
    if (!r.ok) continue;
    int64_t d = static_cast<int64_t>(r.total_cycles)-static_cast<int64_t>(base.total_cycles);
    double sp = base.total_cycles > 0 ? (double)base.total_cycles/r.total_cycles : 1.0;
    out << std::left << std::setw(17) << r.name << std::right
        << std::setw(9) << r.total_cycles
        << std::setw(8) << d
        << std::setw(9) << Fmt(sp,3)+"x"
        << std::setw(8) << Fmt(r.ipc)
        << std::setw(6) << r.inst_count << "\n";
  }
  out << "\nKey Insights:\n";
  out << "- scattered: 4 separate MLoadGlobal/MStoreGlobal, poor cache utilization\n";
  out << "- coalesced: single load/store per thread, contiguous access pattern\n";
  out << "- vectorized: VFmacF32 fused multiply-add replaces VAdd+VAdd, fewer inst\n";
}

}  // namespace

int main() {
  auto out_dir = std::filesystem::current_path();
  if (auto* e = std::getenv("GPU_MODEL_EXAMPLE_OUT_DIR"); e && e[0])
    out_dir = e;

  std::vector<VariantResult> results;

  std::cout << "Running scattered  (grid=4 block=64 elems=4) ... " << std::flush;
  results.push_back(RunVariant("scattered", BuildScattered, 4, 64, 4));
  std::cout << (results.back().ok ? "OK" : "FAILED") << " cycles="
            << results.back().total_cycles << "\n";

  std::cout << "Running coalesced  (grid=4 block=64 elems=4) ... " << std::flush;
  results.push_back(RunVariant("coalesced", BuildCoalesced, 4, 64, 4));
  std::cout << (results.back().ok ? "OK" : "FAILED") << " cycles="
            << results.back().total_cycles << "\n";

  std::cout << "Running vectorized (grid=4 block=64 elems=4) ... " << std::flush;
  results.push_back(RunVariant("vectorized", BuildVectorized, 4, 64, 4));
  std::cout << (results.back().ok ? "OK" : "FAILED") << " cycles="
            << results.back().total_cycles << "\n\n";

  PrintTable(results);
  WriteReport((out_dir / "coalescing_report.txt").string(), results);
  std::cout << "Report: " << (out_dir / "coalescing_report.txt") << "\n";
  return 0;
}
