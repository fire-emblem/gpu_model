// Anti-pattern detection: 5 good/bad kernel pairs via InstructionBuilder (no
// HIP). Runs through cycle model and reports detection via occupancy, IPC,
// stalls, and cycle count.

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
#include "gpu_arch/occupancy/occupancy_calculator.h"
#include "instruction/isa/instruction_builder.h"
#include "runtime/exec_engine/exec_engine.h"

namespace {

namespace gm = gpu_model;
using gm::MetadataBlob;

// ---- Helpers --------------------------------------------------------------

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

static std::string Limiter(const gm::OccupancyResult& r) {
  if (!r.wave_limiting_factor.empty()) return r.wave_limiting_factor;
  if (!r.block_limiting_factor.empty()) return r.block_limiting_factor;
  return "none";
}

static std::filesystem::path OutDir() {
  if (const char* e = std::getenv("GPU_MODEL_EXAMPLE_OUT_DIR"); e && e[0]) {
    return std::filesystem::path(e);
  }
  return std::filesystem::current_path();
}

// ---- Builders -------------------------------------------------------------

static void Prologue(gm::InstructionBuilder& b) {
  b.SLoadArg("s0",0); b.SLoadArg("s1",1); b.SLoadArg("s2",2);
  b.SysGlobalIdX("v0");
  b.VCmpLtCmask("v0","s2"); b.MaskSaveExec("s10");
  b.MaskAndExecCmask(); b.BIfNoexec("exit");
}
static void Epilogue(gm::InstructionBuilder& b) {
  b.Label("exit"); b.MaskRestoreExec("s10"); b.BExit();
}

static gm::ExecutableKernel BuildVgprKernel(MetadataBlob md) {
  gm::InstructionBuilder b; Prologue(b);
  b.MLoadGlobal("v1", "s0", "v0", 4);
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);
  b.VFmacF32("v1", "v1", "v1"); b.VFmacF32("v1", "v1", "v1");
  b.VFmacF32("v1", "v1", "v1"); b.VFmacF32("v1", "v1", "v1");
  b.MStoreGlobal("s1", "v0", "v1", 4);
  Epilogue(b);
  return b.Build("vgpr", std::move(md));
}

// ----- Pair 2: Shared Memory Hog -------------------------------------------

static gm::ExecutableKernel BuildSmemGoodKernel() {
  gm::InstructionBuilder b; Prologue(b);
  b.MLoadGlobal("v2", "s0", "v0", 4);
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);
  b.VFmacF32("v2", "v2", "v2"); b.VFmacF32("v2", "v2", "v2");
  b.MStoreGlobal("s1", "v0", "v2", 4);
  Epilogue(b);
  return b.Build("smem_good");
}

static gm::ExecutableKernel BuildSmemBadKernel() {
  gm::InstructionBuilder b; Prologue(b); b.SysLocalIdX("v1");
  b.MLoadGlobal("v2", "s0", "v0", 4);
  b.SWaitCnt(0, UINT32_MAX, UINT32_MAX, UINT32_MAX);
  b.VAdd("v3", "v2", "v2");
  b.MStoreShared("v1", "v3", 4);
  b.SWaitCnt(UINT32_MAX, 0, UINT32_MAX, UINT32_MAX);
  b.SyncBarrier();
  b.MLoadShared("v4", "v1", 4);
  b.VAdd("v5", "v4", "v2");
  b.MStoreGlobal("s1", "v0", "v5", 4);
  Epilogue(b);
  return b.Build("smem_bad");
}

// ----- Pair 3: Memory Dependency Chain ------------------------------------

static gm::ExecutableKernel BuildMemDepGoodKernel() {
  gm::InstructionBuilder b; Prologue(b);
  b.VMov("v15", "v0"); b.VAdd("v15","v15","v15");
  b.VAdd("v15","v15","v15"); b.VAdd("v15","v15","v15");
  b.MLoadGlobal("v1","s0","v15",4,0); b.MLoadGlobal("v2","s0","v15",4,4);
  b.MLoadGlobal("v3","s0","v15",4,8); b.MLoadGlobal("v4","s0","v15",4,12);
  b.MLoadGlobal("v5","s0","v15",4,16); b.MLoadGlobal("v6","s0","v15",4,20);
  b.MLoadGlobal("v7","s0","v15",4,24); b.MLoadGlobal("v8","s0","v15",4,28);
  b.SWaitCnt(0,UINT32_MAX,UINT32_MAX,UINT32_MAX);
  b.VAdd("v10","v1","v2"); b.VAdd("v10","v10","v3");
  b.VAdd("v10","v10","v4"); b.VAdd("v10","v10","v5");
  b.VAdd("v10","v10","v6"); b.VAdd("v10","v10","v7");
  b.VAdd("v10","v10","v8");
  b.MStoreGlobal("s1","v0","v10",4);
  Epilogue(b);
  return b.Build("mem_dep_good");
}

static gm::ExecutableKernel BuildMemDepBadKernel() {
  gm::InstructionBuilder b; Prologue(b);
  b.VMov("v15","v0"); b.VAdd("v15","v15","v15");
  b.VAdd("v15","v15","v15"); b.VAdd("v15","v15","v15");
  b.MLoadGlobal("v1","s0","v15",4,0); b.SWaitCnt(0,UINT32_MAX,UINT32_MAX,UINT32_MAX);
  b.MLoadGlobal("v2","s0","v15",4,4); b.SWaitCnt(0,UINT32_MAX,UINT32_MAX,UINT32_MAX);
  b.MLoadGlobal("v3","s0","v15",4,8); b.SWaitCnt(0,UINT32_MAX,UINT32_MAX,UINT32_MAX);
  b.MLoadGlobal("v4","s0","v15",4,12); b.SWaitCnt(0,UINT32_MAX,UINT32_MAX,UINT32_MAX);
  b.MLoadGlobal("v5","s0","v15",4,16); b.SWaitCnt(0,UINT32_MAX,UINT32_MAX,UINT32_MAX);
  b.MLoadGlobal("v6","s0","v15",4,20); b.SWaitCnt(0,UINT32_MAX,UINT32_MAX,UINT32_MAX);
  b.MLoadGlobal("v7","s0","v15",4,24); b.SWaitCnt(0,UINT32_MAX,UINT32_MAX,UINT32_MAX);
  b.MLoadGlobal("v8","s0","v15",4,28); b.SWaitCnt(0,UINT32_MAX,UINT32_MAX,UINT32_MAX);
  b.VAdd("v10","v1","v2"); b.VAdd("v10","v10","v3");
  b.VAdd("v10","v10","v4"); b.VAdd("v10","v10","v5");
  b.VAdd("v10","v10","v6"); b.VAdd("v10","v10","v7");
  b.VAdd("v10","v10","v8");
  b.MStoreGlobal("s1","v0","v10",4);
  Epilogue(b);
  return b.Build("mem_dep_bad");
}

// ----- Pair 4: Excessive Barrier -----------------------------------------

static gm::ExecutableKernel BuildBarrierGoodKernel() {
  gm::InstructionBuilder b; Prologue(b); b.SysLocalIdX("v1");
  b.MLoadGlobal("v2","s0","v0",4);
  b.SWaitCnt(0,UINT32_MAX,UINT32_MAX,UINT32_MAX);
  b.VAdd("v3","v2","v2");
  b.MStoreShared("v1","v3",4);
  b.SWaitCnt(UINT32_MAX,0,UINT32_MAX,UINT32_MAX);
  b.SyncBarrier();
  b.MLoadShared("v4","v1",4);
  b.VAdd("v5","v4","v2");
  b.MStoreGlobal("s1","v0","v5",4);
  Epilogue(b);
  return b.Build("barrier_good");
}

static gm::ExecutableKernel BuildBarrierBadKernel() {
  gm::InstructionBuilder b; Prologue(b); b.SysLocalIdX("v1");
  b.MLoadGlobal("v2","s0","v0",4);
  b.SWaitCnt(0,UINT32_MAX,UINT32_MAX,UINT32_MAX);
  b.VAdd("v3","v2","v2");
  b.SMov("s20",4);
  b.Label("loop_top");
  b.MStoreShared("v1","v3",4);
  b.SWaitCnt(UINT32_MAX,0,UINT32_MAX,UINT32_MAX);
  b.SyncBarrier();
  b.MLoadShared("v5","v1",4);
  b.VAdd("v3","v5","v2");
  b.SSub("s20","s20",1);
  b.SCmpGt("s20",0);
  b.BIfSmask("loop_top");
  b.VAdd("v6","v5","v2");
  b.MStoreGlobal("s1","v0","v6",4);
  Epilogue(b);
  return b.Build("barrier_bad");
}

// ----- Pair 5: LDS Bank Conflict -----------------------------------------

static gm::ExecutableKernel BuildBankGoodKernel() {
  gm::InstructionBuilder b; Prologue(b); b.SysLaneId("v1");
  b.MLoadGlobal("v2","s0","v0",4);
  b.SWaitCnt(0,UINT32_MAX,UINT32_MAX,UINT32_MAX);
  b.VAdd("v3","v2","v2");
  b.MStoreShared("v1","v3",4);
  b.SWaitCnt(UINT32_MAX,0,UINT32_MAX,UINT32_MAX);
  b.MLoadShared("v4","v1",4);
  b.VAdd("v5","v4","v2");
  b.MStoreGlobal("s1","v0","v5",4);
  Epilogue(b);
  return b.Build("bank_good");
}

static gm::ExecutableKernel BuildBankBadKernel() {
  gm::InstructionBuilder b; Prologue(b); b.SysLaneId("v1");
  b.MLoadGlobal("v2","s0","v0",4);
  b.SWaitCnt(0,UINT32_MAX,UINT32_MAX,UINT32_MAX);
  b.VAdd("v3","v2","v2");
  b.VMov("v7",32);
  b.VMul("v6","v1","v7");
  b.MStoreShared("v6","v3",4);
  b.SWaitCnt(UINT32_MAX,0,UINT32_MAX,UINT32_MAX);
  b.MLoadShared("v4","v6",4);
  b.VAdd("v5","v4","v2");
  b.MStoreGlobal("s1","v0","v5",4);
  Epilogue(b);
  return b.Build("bank_bad");
}

// ---- Result type ---------------------------------------------------------

struct AntiPatResult {
  std::string pair_name;
  std::string kernel_name;
  bool is_good;
  gm::OccupancyResult occ;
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
  bool ran_ok = false;
};

// ---- Kernel runner -------------------------------------------------------

static AntiPatResult RunOne(const std::string& pair_name,
                            const gm::ExecutableKernel& kernel,
                            bool is_good,
                            gm::GpuArchSpec spec,
                            uint32_t gx, uint32_t bx, uint32_t smem,
                            uint32_t elements_per_thread,
                            const std::filesystem::path& trace_dir,
                            bool enable_bank_model) {
  AntiPatResult r;
  r.pair_name = pair_name;
  r.kernel_name = kernel.name();
  r.is_good = is_good;

  // ---- Occupancy ----
  gm::KernelResourceUsage kru;
  kru.block_size = bx;
  kru.shared_memory_bytes = smem;
  if (pair_name == "VGPR_Pressure" && !is_good) {
    kru.vgpr_count = 72; kru.sgpr_count = 40;
  } else if (pair_name == "VGPR_Pressure") {
    kru.vgpr_count = 16; kru.sgpr_count = 16;
  } else {
    kru.vgpr_count = 16; kru.sgpr_count = 16;
  }
  if (pair_name.find("Barrier") != std::string::npos) {
    kru.uses_barrier = true;
  }
  r.occ = gm::OccupancyCalculator(spec).Calculate(kru);

  // ---- Cycle model ----
  gm::TraceArtifactRecorder trace(trace_dir);
  gm::ExecEngine runtime(&trace);
  runtime.SetLaunchTimingProfile(8, 0, 0, 32, 32, 0, 1, 4);
  if (enable_bank_model) {
    spec.shared_bank_model.enabled = true;
    spec.shared_bank_model.bank_count = 32;
    spec.shared_bank_model.bank_width_bytes = 4;
    runtime.SetSharedBankConflictModel(32, 4);
  }

  const uint64_t n = static_cast<uint64_t>(gx) * bx;
  const uint64_t n_elems = n * elements_per_thread;
  const uint64_t inp = runtime.memory().AllocateGlobal(n_elems * sizeof(uint32_t));
  const uint64_t out = runtime.memory().AllocateGlobal(n * sizeof(uint32_t));
  for (uint64_t i = 0; i < n_elems; ++i) {
    runtime.memory().StoreGlobalValue<uint32_t>(
        inp + i * sizeof(uint32_t), static_cast<uint32_t>(i & 0xffu));
  }
  for (uint64_t i = 0; i < n; ++i) {
    runtime.memory().StoreGlobalValue<uint32_t>(
        out + i * sizeof(uint32_t), 0u);
  }

  gm::LaunchRequest req;
  req.kernel = &kernel;
  req.mode = gm::ExecutionMode::Cycle;
  req.config.grid_dim_x = gx;
  req.config.block_dim_x = bx;
  req.config.shared_memory_bytes = smem;
  req.args.PushU64(inp);
  req.args.PushU64(out);
  req.args.PushU32(static_cast<uint32_t>(n));
  req.arch_spec_override = spec;

  const auto res = runtime.Launch(req);
  if (!res.ok) {
    std::cerr << "  ERROR: " << kernel.name() << " launch failed: "
              << res.error_message << "\n";
    r.ran_ok = false;
    return r;
  }
  r.ran_ok = true;
  trace.FlushTimeline();
  r.total_cycles = res.total_cycles;
  if (res.program_cycle_stats.has_value()) {
    const auto& s = *res.program_cycle_stats;
    r.active_cycles = s.active_cycles;
    r.inst_count = s.instructions_executed;
    r.ipc = s.IPC();
    r.active_util = s.ActiveUtilization();
    r.stall_waitcnt = s.stall_waitcnt;
    r.stall_barrier = s.stall_barrier;
    r.stall_resource = s.stall_resource;
    r.stall_dependency = s.stall_dependency;
    r.stall_switch_away = s.stall_switch_away;
    r.dominant_stall = DominantStall(s);
  }
  return r;
}

// ---- Report --------------------------------------------------------------

static void PrintResults(std::ostream& os,
                         const std::vector<AntiPatResult>& results) {
  os << "\n"
     << "================================================================"
     "============\n"
     "  Anti-Pattern Detection Report\n"
     "================================================================"
     "============\n\n";

  for (size_t p = 0; p + 1 < results.size(); p += 2) {
    const auto& good = results[p];
    const auto& bad  = results[p + 1];
    if (!good.is_good || bad.is_good || !good.ran_ok) continue;

    os << "--- " << good.pair_name << " ---\n\n";

    const bool dc = (bad.total_cycles > good.total_cycles &&
                     bad.total_cycles - good.total_cycles > 5);
    const bool di = (good.ipc > bad.ipc + 0.01);
    const bool ds = (bad.stall_waitcnt > good.stall_waitcnt) ||
                    (bad.stall_barrier > good.stall_barrier);

    os << std::left
       << "  " << std::setw(22) << "Metric"
       << std::setw(14) << "Good"
       << std::setw(14) << "Bad"
       << "Model Detection?\n"
       << std::string(120, '-') << '\n';

    auto row_str = [&](const std::string& lbl, const std::string& g,
                       const std::string& b, bool d) {
      os << "  " << std::setw(22) << lbl
         << std::setw(14) << g
         << std::setw(14) << b
         << (d ? "YES" : "NO") << '\n';
    };
    auto row_u = [&](const std::string& lbl, uint64_t g, uint64_t b, bool d) {
      row_str(lbl, std::to_string(g), std::to_string(b), d);
    };
    auto row_d = [&](const std::string& lbl, double g, double b, bool d) {
      row_str(lbl, Fmt(g, 2), Fmt(b, 2), d);
    };

    row_u("total_cycles", good.total_cycles, bad.total_cycles, dc);
    row_d("IPC", good.ipc, bad.ipc, di);
    row_d("active_util", good.active_util, bad.active_util,
          good.active_util > bad.active_util + 0.01);
    row_u("stall_waitcnt", good.stall_waitcnt, bad.stall_waitcnt,
          bad.stall_waitcnt > good.stall_waitcnt);
    row_u("stall_barrier", good.stall_barrier, bad.stall_barrier,
          bad.stall_barrier > good.stall_barrier);
    row_u("stall_dependency", good.stall_dependency, bad.stall_dependency,
          bad.stall_dependency > good.stall_dependency &&
              bad.stall_dependency > 0);
    row_str("dominant_stall", good.dominant_stall, bad.dominant_stall,
            good.dominant_stall != bad.dominant_stall);
    row_d("occ_ratio", good.occ.occupancy_ratio, bad.occ.occupancy_ratio,
          good.occ.occupancy_ratio > bad.occ.occupancy_ratio + 0.01f);
    row_u("waves_per_peu", good.occ.max_waves_per_peu,
          bad.occ.max_waves_per_peu,
          good.occ.max_waves_per_peu > bad.occ.max_waves_per_peu);
    row_u("blocks_per_ap", good.occ.max_blocks_per_ap,
          bad.occ.max_blocks_per_ap,
          good.occ.max_blocks_per_ap > bad.occ.max_blocks_per_ap);
    row_str("limiting_factor", Limiter(good.occ), Limiter(bad.occ),
            Limiter(good.occ) != Limiter(bad.occ));

    const bool overall = dc || di || ds ||
        (good.occ.max_waves_per_peu > bad.occ.max_waves_per_peu) ||
        (good.occ.max_blocks_per_ap > bad.occ.max_blocks_per_ap);
    os << "\n  >> Overall Model Detection: "
       << (overall ? "YES" : "NO") << "\n\n";
  }
}

// ---- Pairs table ---------------------------------------------------------

struct PairSpec {
  std::string name;
  gm::ExecutableKernel (*good_builder)();
  gm::ExecutableKernel (*bad_builder)();
  uint32_t grid;
  uint32_t block;
  uint32_t smem_good;
  uint32_t smem_bad;
  uint32_t elements_per_thread;
  uint32_t dpc;
  uint32_t apd;
  uint32_t blk_limit;
  bool bank_model;
};

static const PairSpec kPairs[] = {
    // VGPR: large grid to saturate GPU, exposing occupancy bottleneck.
    // Good=16VGPR (32 waves/PEU→capped at 8hw). Bad=72VGPR (6 waves/PEU).
    {"VGPR_Pressure",
     []() { return BuildVgprKernel({{{"vgpr_count", "16"}, {"sgpr_count", "16"}}}); },
     []() { return BuildVgprKernel({{{"vgpr_count", "72"}, {"sgpr_count", "40"}}}); },
     320, 256, 0, 0, 1, 0, 0, 0, false},

    // Shared Mem: good=no smem + compute only; bad=shared store/load + barrier
    {"Shared_Mem_Hog",
     BuildSmemGoodKernel, BuildSmemBadKernel,
     16, 256, 0, 49152, 1, 1, 2, 2, false},

    // Mem Dep: independent loads vs dependent chain. Allocate 8 elem/thread.
    {"Mem_Dep_Chain",
     BuildMemDepGoodKernel, BuildMemDepBadKernel,
     1, 64, 0, 0, 8, 1, 1, 2, false},

    // Barrier: many blocks + narrow barrier slot pool → contention.
    // 32 blocks, 4 barrier slots/AP, 4 blocks/AP limit → blocks queue for slots.
    {"Excessive_Barrier",
     BuildBarrierGoodKernel, BuildBarrierBadKernel,
     32, 256, 2048, 2048, 1, 1, 4, 4, false},

    // LDS Bank: sequential vs strided. Bank model disabled due to known
    // deadlock when all threads hit same bank (cycle engine stalls without
    // pending events). Enable bank_model=true once the deadlock is fixed.
    {"LDS_Bank_Conflict",
     BuildBankGoodKernel, BuildBankBadKernel,
     1, 64, 16384, 16384, 1, 1, 1, 2, true},
};

}  // anonymous namespace

// ---- main() --------------------------------------------------------------

int main() {
  const auto out_dir = OutDir();
  std::filesystem::create_directories(out_dir);

  std::vector<AntiPatResult> results;
  results.reserve(10);

  for (const auto& pair : kPairs) {
    const auto base_spec = gm::ArchRegistry::Get("xcore1000");
    if (!base_spec) {
      std::cerr << "FATAL: xcore1000 arch spec not found\n";
      return 1;
    }

    for (int gi = 0; gi < 2; ++gi) {
      const bool is_good = (gi == 0);
      const gm::ExecutableKernel kernel =
          is_good ? pair.good_builder() : pair.bad_builder();
      const uint32_t smem = is_good ? pair.smem_good : pair.smem_bad;

      // Build spec (use defaults when dpc/apd are 0)
      gm::GpuArchSpec spec = *base_spec;
      if (pair.dpc > 0) spec.dpc_count = pair.dpc;
      if (pair.apd > 0) spec.ap_per_dpc = pair.apd;
      if (pair.blk_limit > 0) {
        spec.cycle_resources.resident_block_limit_per_ap = pair.blk_limit;
        spec.max_resident_blocks_per_ap = pair.blk_limit;
      }
      // Barrier test: narrow slot pool to create contention with many blocks
      if (std::string(pair.name).find("Barrier") != std::string::npos) {
        spec.cycle_resources.barrier_slots_per_ap = 2;
        spec.barrier_slot_capacity = 2;
      }

      const auto td = out_dir / (pair.name + (is_good ? "_good" : "_bad"));
      std::filesystem::create_directories(td);

      std::cout << "Running " << pair.name << (is_good ? " good" : " bad")
                << "  grid=" << pair.grid << " block=" << pair.block
                << " smem=" << smem << " ..." << std::flush;

      auto r = RunOne(pair.name, kernel, is_good, spec,
                      pair.grid, pair.block, smem,
                      pair.elements_per_thread, td, pair.bank_model);

      if (r.ran_ok) {
        std::cout << "  OK (cycles=" << r.total_cycles << ")\n";
      } else {
        std::cout << "  FAILED\n";
      }
      results.push_back(std::move(r));
    }
  }

  PrintResults(std::cout, results);

  std::ofstream fout(out_dir / "anti_pattern_report.txt");
  if (fout) {
    PrintResults(fout, results);
    std::cout << "Written: " << (out_dir / "anti_pattern_report.txt") << '\n';
  } else {
    std::cerr << "Warning: could not write report file\n";
  }
  return 0;
}
