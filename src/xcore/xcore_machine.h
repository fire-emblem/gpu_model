#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace gpu_model {

class MemorySystem;
class TraceSink;

namespace xcore {

struct LaunchConfig {
  uint32_t grid_dim_x = 1;
  uint32_t grid_dim_y = 1;
  uint32_t grid_dim_z = 1;
  uint32_t block_dim_x = 1;
  uint32_t block_dim_y = 1;
  uint32_t block_dim_z = 1;
  uint32_t shared_memory_bytes = 0;
  uint32_t private_segment_bytes = 0;
  /// STReg setup ABI from the kernel descriptor.
  uint32_t user_streg_count = 0;
  uint32_t enable_setup_of_stregs = 0;
  bool wgid_x_en = false;
  bool wgid_y_en = false;
  bool wgid_z_en = false;
};

struct KernelAddresses {
  uint64_t dispatch = 0;
  uint64_t kernarg = 0;
  /// Model address of the kernel's first instruction; get_pc returns
  /// addresses in this coordinate space (used for PC-relative data).
  uint64_t code_address = 0;
  /// Initial program counter within `text` (module-relative when the whole
  /// module text is passed).
  uint64_t entry_pc = 0;
  /// Treat zero words as inter-function padding instead of end-of-code.
  bool skip_zero_padding = false;
};

/// Per-class issue limits per model cycle (0 disables the class).
struct CycleIssueLimits {
  uint32_t branch = 1;
  uint32_t scalar = 1;
  uint32_t vector_alu = 1;
  uint32_t vector_memory = 1;
  uint32_t shared_memory = 1;
  uint32_t sfu = 1;
  uint32_t mma = 1;
  uint32_t special = 1;
};

/// Cycle-mode timing knobs (model cycles: relative ordering, not wall time).
///
/// Defaults marked "measured" come from the C500 (xcore1000) clock64
/// microbenchmarks documented in docs/cycle-model.md (2026-11-29). They are
/// single-wave, single-PEU figures; PEU-level wave sharing (2+ waves per PEU)
/// is not modeled here yet. Every value is model time, not physical time.
struct CycleTiming {
  /// Result latency of dependent GVM loads (LDG/GVM); measured ~390 cycles.
  uint64_t global_memory_latency = 390;
  /// Result latency of scalar/uniform loads (LDU). C500 live trace:
  /// dependent constant-memory chains show LDU tokens every 44 cycles
  /// (clock64 slope 45.5); independent LDU issue is 4 cycles.
  uint64_t scalar_load_latency = 44;
  /// Result latency of shared-memory loads (BSM). C500 inline-asm + cycle
  /// trace: dependent lds_b32 chains issue every 4 cycles (BSM tokens median
  /// 4); the old 72 was loop control + address math, which the model executes
  /// separately.
  uint64_t shared_memory_latency = 4;
  /// Extra cycles spent releasing a block-wide barrier; measured ~140 for one
  /// resident wave (~+4 per extra wave).
  uint64_t barrier_cycles = 140;
  /// Gap inserted between consecutively scheduled blocks on the same AP.
  uint64_t block_launch_cycles = 0;
  /// Instructions issued per block per model cycle.
  uint32_t issue_width = 1;
  /// Instructions a PEU may issue per model cycle.
  uint32_t peu_issue_width = 1;
  /// APs used for block-level parallelism in cycle mode. Blocks are assigned
  /// round-robin (block_id % ap_count, matching Mapper::Place) and each AP
  /// executes its blocks serially in this stage. 1 keeps the serial block
  /// loop used by direct xcore::Machine callers.
  uint32_t ap_count = 1;
  /// PEUs per AP used for wave placement (wave_id % peu_per_ap). 1 disables
  /// the shared-PEU issue penalty below.
  uint32_t peu_per_ap = 1;
  /// Maximum concurrently started waves per PEU; later waves wait for an
  /// earlier wave on the same PEU to exit. C500 measurement (short-loop wave
  /// probe): 3 active waves per PEU, the 4th starts after the first exits.
  /// 0 disables (all waves start at block launch). Disabled by default: C500
  /// measurements show 3-4 active waves depending on register pressure and
  /// run-to-run scheduler state, so the cap is opt-in.
  uint32_t max_active_waves_per_peu = 0;
  /// Extra issue interval (percent of the base cadence) per older active wave
  /// resident on the same PEU, split by shared class. C500 per-iteration
  /// decomposition (64 iters, first-wave overhead removed): vector ALU cadence
  /// x1.96 (2nd wave) / x2.85 (3rd); LDS cadence x1.5 (2nd). Scalar chains do
  /// not slow (both waves ~2790). 0 disables.
  uint32_t peu_vector_rank_step_percent = 100;
  uint32_t peu_memory_rank_step_percent = 50;
  /// C500 class-sharing probe (class_share_bench, 2 waves/PEU): SFU and f16
  /// MMA per-wave cost rises ~1.8x / ~1.5x, consistent with doubling their
  /// issue cadence for the second wave.
  uint32_t peu_sfu_rank_step_percent = 100;
  uint32_t peu_mma_rank_step_percent = 100;
  /// Minimum gap between two issues by the same wave, by instruction class.
  /// C500 inline-asm + cycle-trace calibration (2026-11-29): every vector
  /// ALU body instruction (FMA/FMKA/FMAC/MUL/ADD/bitwise/integer) issues on a
  /// 4-cycle grid. The 36/48-cycle figures in the compiler-loop
  /// microbenchmarks include the loop control (2 scalar + S_NOP + branch) and
  /// are not dependent latencies.
  uint64_t scalar_alu_issue_cycles = 4;
  uint64_t vector_alu_issue_cycles = 4;
  uint64_t vector_simple_issue_cycles = 4;
  uint64_t scalar_memory_issue_cycles = 4;
  uint64_t vector_memory_issue_cycles = 8;
  uint64_t shared_memory_issue_cycles = 4;
  uint64_t branch_issue_cycles = 4;
  uint64_t special_issue_cycles = 4;
  /// SFU / transcendental pipe (exp/log/sqrt/rcp/sin/cos and division).
  /// C500 inline-asm and cycle-trace: one SFU issue every 16 cycles per wave
  /// ("Transcendental Function" tokens at 16-cycle spacing).
  uint64_t sfu_issue_cycles = 16;
  uint64_t sfu_result_latency = 16;
  /// MTE3 tensor pipe issue cadence by input type (C500 inline-asm sweep):
  /// i8 8, f16/bf16/tf32 16, f32/f64/tf64 32. The dependent accumulator can
  /// be reused at the issue cadence, so result latency equals the cadence.
  uint64_t mma_i8_issue_cycles = 8;
  uint64_t mma_f16_issue_cycles = 16;
  uint64_t mma_tf32_issue_cycles = 16;
  uint64_t mma_f32_issue_cycles = 32;
  uint64_t mma_f64_issue_cycles = 32;
  /// Cycles from issue until an ALU result is readable by a dependent
  /// instruction. Inline-asm serial chains show the same 4-cycle interval as
  /// the issue cadence; 36/48 were loop-control artifacts.
  uint64_t scalar_alu_result_latency = 4;
  uint64_t vector_alu_result_latency = 4;
  uint64_t vector_simple_result_latency = 4;
  uint64_t branch_result_latency = 0;
  uint64_t special_result_latency = 1;
  /// Taken-branch redirect bubble measured from the cycle trace: the branch
  /// issues after the scalar compare and the next instruction of the wave
  /// appears 18 cycles later (loop boundary = last body op -> +36 cycles).
  uint64_t branch_taken_cycles = 18;
  /// Shared-memory bank-conflict model (C500 calibrated): lanes per bank
  /// served without replay and the replay cost per extra lane.
  bool shared_bank_model_enabled = false;
  uint32_t shared_bank_count = 32;
  uint32_t shared_bank_width_bytes = 4;
  uint32_t shared_bank_free_lanes = 6;
  uint32_t shared_bank_replay_cycles = 1;
  /// GVM coalescing/transaction model (C500 single-block fit): a load's issue
  /// interval is max(class cadence, base + per_line * distinct lines). At full
  /// occupancy the shared memory system is slower than this per-AP model.
  bool global_coalescing_model_enabled = false;
  uint32_t global_memory_line_bytes = 128;
  uint64_t global_load_base_issue_cycles = 41;
  uint64_t global_load_per_line_issue_cycles = 2;
  uint64_t global_shared_bandwidth_bytes_per_cycle = 168;
  uint64_t global_store_base_issue_cycles = 20;
  uint64_t global_store_per_line_milli_cycles = 1650;
  uint64_t global_store_shared_bandwidth_bytes_per_cycle = 84;
  /// Concurrently resident blocks used to cap aggregate GVM load throughput
  /// (min(grid blocks, AP count); injected by ExecEngine).
  uint32_t global_active_blocks = 1;
  /// Burst capacity of the per-block GVM request queue (MSHR-like). The
  /// bandwidth cap becomes a token bucket: accesses consume useful bytes and
  /// refill at shared_bandwidth / active_blocks; a burst up to this capacity
  /// is allowed without throttling, so low-outstanding streaming loops are
  /// not charged the saturated per-access cost.
  ///
  /// C500 knee (gvm_outstanding_bench, one 64-thread wave, cold broadcast
  /// lines): the latency is amortized through 8 independent loads and each
  /// extra load beyond 8 costs ~16.7 cycles. 2048 B = 8 x 256 B coalesced
  /// accesses. Multi-wave sharing and the store queue depth are not yet
  /// measured, so the burst stays per block and applies to both directions.
  uint64_t global_queue_depth_bytes = 2048;
  /// Per-class issue slots per model cycle.
  CycleIssueLimits issue_limits{};
};

/// Execution strategy for the machine.
struct RunOptions {
  /// > 1 runs independent blocks on the shared worker pool (functional mt);
  /// 1 keeps the serial block loop (functional st).
  uint32_t worker_threads = 1;
  /// Tick-driven cycle execution. When set, worker_threads is ignored: the
  /// machine runs one global model cycle counter and per-wave issue timing.
  bool cycle_mode = false;
  CycleTiming cycle{};
  /// Optional producer-side trace sink (events only; no business logic).
  TraceSink* trace = nullptr;
};

/// Per-launch execution counters (trace/occupancy/stats consumers).
struct MachineCounters {
  uint64_t memory_ops = 0;
  uint64_t global_loads = 0;
  uint64_t global_stores = 0;
  uint64_t shared_loads = 0;
  uint64_t shared_stores = 0;
  uint64_t scalar_loads = 0;
  uint64_t barriers = 0;
  uint64_t wave_exits = 0;

  void Add(const MachineCounters& other) {
    memory_ops += other.memory_ops;
    global_loads += other.global_loads;
    global_stores += other.global_stores;
    shared_loads += other.shared_loads;
    shared_stores += other.shared_stores;
    scalar_loads += other.scalar_loads;
    barriers += other.barriers;
    wave_exits += other.wave_exits;
  }
};

struct MachineResult {
  bool ok = true;
  std::string error;
  uint64_t instructions_executed = 0;
  /// Model cycles consumed by the last run (cycle_mode only).
  uint64_t cycles_executed = 0;
  MachineCounters counters;
};

/// Functional MAP500 kernel executor for the xcore1000 subset.
///
/// The machine implements the native xcore::Opcode decode path and a wave
/// execution model with s/r/xmsk state. It is the seed of the xcore-only
/// execution backend and currently supports the vecadd instruction subset.
class Machine {
 public:
  MachineResult Run(std::span<const std::byte> text,
                    const LaunchConfig& launch,
                    const KernelAddresses& addresses,
                    MemorySystem& memory,
                    RunOptions options = {}) const;
};

}  // namespace xcore
}  // namespace gpu_model
