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
  uint32_t special = 1;
};

/// Cycle-mode timing knobs (model cycles: relative ordering, not wall time).
struct CycleTiming {
  /// Latency of GVM loads/stores/atomics (LDG/STG/GVM) in model cycles.
  uint64_t global_memory_latency = 40;
  /// Latency of scalar/uniform loads (LDU).
  uint64_t scalar_load_latency = 8;
  /// Latency of shared-memory operations (BSM).
  uint64_t shared_memory_latency = 8;
  /// Extra cycles spent releasing a block-wide barrier.
  uint64_t barrier_cycles = 1;
  /// Gap inserted between consecutively scheduled blocks.
  uint64_t block_launch_cycles = 0;
  /// Instructions issued per block per model cycle.
  uint32_t issue_width = 1;
  /// Minimum gap between two issues by the same wave, by instruction class.
  uint64_t scalar_alu_issue_cycles = 1;
  uint64_t vector_alu_issue_cycles = 1;
  uint64_t scalar_memory_issue_cycles = 1;
  uint64_t vector_memory_issue_cycles = 1;
  uint64_t local_data_share_issue_cycles = 1;
  uint64_t branch_issue_cycles = 1;
  uint64_t special_issue_cycles = 1;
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
