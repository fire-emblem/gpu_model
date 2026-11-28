#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "gpu_arch/issue_config/issue_config.h"

namespace gpu_model {

struct FeatureFlags {
  bool sync = false;
  bool barrier = false;
  bool mma = false;
  bool l1_cache = false;
  bool l2_cache = false;
};

struct CacheModelSpec {
  bool enabled = false;
  uint64_t l1_hit_latency = 8;
  uint64_t l2_hit_latency = 20;
  uint64_t dram_latency = 40;
  uint32_t line_bytes = 64;
  uint32_t l1_line_capacity = 64;
  uint32_t l2_line_capacity = 256;
};

struct SharedBankModelSpec {
  bool enabled = false;
  uint32_t bank_count = 32;
  uint32_t bank_width_bytes = 4;
  /// Lanes per bank the pipeline serves without a replay. C500 measurements
  /// (64-lane wave, 8 independent loads): broadcast/stride-1/stride-2 patterns
  /// (up to 4 lanes per bank) run at the base cadence; each lane per bank
  /// beyond 6 adds one replay cycle per instruction.
  uint32_t free_lanes_per_bank = 6;
  uint32_t replay_cycles = 1;
};

/// Global-memory transaction/throughput model for cycle mode.
struct GlobalAccessModelSpec {
  bool enabled = false;
  /// Transaction granularity used for coalescing (C500 clock64 fit: 128 B).
  uint32_t line_bytes = 128;
  /// Per-instruction load issue floor: base + per_line * distinct lines.
  /// C500 single-block fit: 41 + 2 * lines (coalesced 45, fully scattered 166).
  uint64_t load_base_issue_cycles = 41;
  uint64_t load_per_line_issue_cycles = 2;
  /// Aggregate shared-memory-system bandwidth used to cap per-block load
  /// throughput at full occupancy. C500 fit: coalesced 64-lane loads go from
  /// 44 cycles/load (1 block) to 158 (104 blocks) -> 256 B * 104 / 158 ~= 168
  /// bytes per cycle across the GPU.
  uint64_t shared_bandwidth_bytes_per_cycle = 168;
  /// Store-side fit (C500 single block): coalesced 23 cycles, fully scattered
  /// 125; stores get less aggregate bandwidth than loads (coalesced 104-block
  /// 316 cycles/load -> ~84 B/cycle).
  uint64_t store_base_issue_cycles = 20;
  uint64_t store_per_line_milli_cycles = 1650;
  uint64_t store_shared_bandwidth_bytes_per_cycle = 84;
};

struct LaunchTimingSpec {
  uint64_t kernel_launch_gap_cycles = 8;
  uint64_t kernel_launch_cycles = 0;
  uint64_t block_launch_cycles = 0;
  uint64_t wave_generation_cycles = 0;
  uint64_t wave_dispatch_cycles = 0;
  uint64_t wave_launch_cycles = 0;
  uint64_t warp_switch_cycles = 1;
  uint64_t arg_load_cycles = 4;
};

struct IssueCycleClassOverridesSpec {
  std::optional<uint64_t> scalar_alu;
  std::optional<uint64_t> vector_alu;
  std::optional<uint64_t> vector_simple;
  std::optional<uint64_t> scalar_memory;
  std::optional<uint64_t> vector_memory;
  std::optional<uint64_t> local_data_share;
  std::optional<uint64_t> branch;
  std::optional<uint64_t> special;
  std::optional<uint64_t> sync_wait;
  std::optional<uint64_t> mask;
};

/// Optional per-class result-latency overrides for cycle mode.
struct IssueCycleLatencyOverridesSpec {
  std::optional<uint64_t> scalar_alu;
  std::optional<uint64_t> vector_alu;
  std::optional<uint64_t> vector_simple;
  std::optional<uint64_t> branch;
  std::optional<uint64_t> special;
};

struct IssueCycleOpOverridesSpec {
  std::optional<uint64_t> s_waitcnt;
  std::optional<uint64_t> s_buffer_load_dword;
  std::optional<uint64_t> buffer_load_dword;
  std::optional<uint64_t> buffer_store_dword;
  std::optional<uint64_t> buffer_atomic_add_u32;
  std::optional<uint64_t> ds_read_b32;
  std::optional<uint64_t> ds_write_b32;
  std::optional<uint64_t> ds_add_u32;
};

struct CycleResourceSpec {
  uint32_t resident_block_limit_per_ap = 2;
  uint32_t resident_wave_slots_per_peu = 0;
  uint32_t barrier_slots_per_ap = 0;
  ArchitecturalIssueLimits issue_limits{};
  ArchitecturalIssuePolicy issue_policy = DefaultArchitecturalIssuePolicy();
  EligibleWaveSelectionPolicy eligible_wave_selection_policy =
      EligibleWaveSelectionPolicy::RoundRobin;
};

struct GpuArchSpec {
  std::string name;
  uint32_t wave_size = 64;
  uint32_t dpc_count = 0;
  uint32_t ap_per_dpc = 0;
  uint32_t peu_per_ap = 0;
  uint32_t max_resident_waves_per_peu = 0;
  uint32_t max_issuable_waves_per_peu = 0;
  uint32_t vgpr_count_per_peu = 256;
  uint32_t sgpr_count_per_peu = 256;
  uint32_t agpr_count_per_peu = 256;
  uint32_t vgpr_alloc_granule = 8;
  uint32_t sgpr_alloc_granule = 8;
  uint32_t default_issue_cycles = 4;

  // ---- Architecture-definition fields (device topology) ----
  size_t shared_memory_per_ap_bytes = 64ull * 1024ull;
  size_t shared_mem_per_block = 64ull * 1024ull;
  size_t shared_mem_per_multiprocessor = 64ull * 1024ull;
  size_t max_shared_mem_per_multiprocessor = 64ull * 1024ull;
  uint32_t barrier_slot_capacity = 0;
  uint32_t max_resident_blocks_per_ap = 2;
  size_t private_memory_per_wave_bytes = 4096;
  float store_latency_multiplier = 2.0f;
  uint32_t shared_load_latency = 4;
  uint32_t shared_store_latency = 4;
  uint32_t scalar_load_latency = 8;
  uint32_t private_load_latency = 4;
  uint32_t private_store_latency = 4;
  FeatureFlags features;
  CacheModelSpec cache_model;
  SharedBankModelSpec shared_bank_model;
  GlobalAccessModelSpec global_access_model;

  // ---- Cycle-execution-only fields (not part of static architecture) ----
  // N.B. These model execution timing and scheduling policy, not physical
  // device parameters. Future refactor: extract into a separate
  // CycleExecutionConfig struct to decouple arch spec from exec config.
  LaunchTimingSpec launch_timing;
  IssueCycleClassOverridesSpec issue_cycle_class_overrides;
  IssueCycleOpOverridesSpec issue_cycle_op_overrides;
  CycleResourceSpec cycle_resources;

  [[nodiscard]] uint32_t total_ap_count() const { return dpc_count * ap_per_dpc; }
  [[nodiscard]] uint32_t total_peu_count() const { return total_ap_count() * peu_per_ap; }
};

}  // namespace gpu_model
