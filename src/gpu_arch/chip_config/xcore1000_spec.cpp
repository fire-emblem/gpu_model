#include "gpu_arch/device/gpu_arch_spec.h"
#include "gpu_arch/chip_config/arch_config/arch_config.h"
#include "gpu_arch/issue_config/issue_config.h"

#include <memory>

namespace gpu_model::detail {

std::shared_ptr<const GpuArchSpec> MakeXcore1000Spec() {
  auto spec = LoadArchConfig("configs/gpu_arch/xcore1000.json");
  if (spec) return spec;

  // Fallback: hardcoded spec if JSON file is not readable at init time
  auto fallback = std::make_shared<GpuArchSpec>();
  auto& s = *fallback;
  s.name = "xcore1000";
  s.wave_size = 64;
  s.dpc_count = 8;
  s.ap_per_dpc = 13;
  s.peu_per_ap = 4;
  s.max_resident_waves_per_peu = 8;
  s.max_issuable_waves_per_peu = 4;
  s.max_resident_blocks_per_ap = 32;
  s.vgpr_count_per_peu = 512;
  s.sgpr_count_per_peu = 800;
  s.agpr_count_per_peu = 256;
  s.vgpr_alloc_granule = 16;
  s.sgpr_alloc_granule = 8;
  s.barrier_slot_capacity = 16;
  s.private_memory_per_wave_bytes = 4096;
  s.shared_memory_per_ap_bytes = 65536;
  s.store_latency_multiplier = 2.0f;
  s.shared_load_latency = 72;
  s.shared_store_latency = 4;
  s.scalar_load_latency = 30;
  s.private_load_latency = 4;
  s.private_store_latency = 4;
  s.default_issue_cycles = 4;
  s.features.sync = true;
  s.features.barrier = true;
  s.features.mma = true;
  s.features.l1_cache = true;
  s.features.l2_cache = true;
  s.cache_model.enabled = true;
  s.cache_model.l1_hit_latency = 8;
  s.cache_model.l2_hit_latency = 20;
  s.cache_model.dram_latency = 390;
  s.cache_model.line_bytes = 64;
  s.cache_model.l1_line_capacity = 64;
  s.cache_model.l2_line_capacity = 256;
  s.shared_bank_model.enabled = true;
  s.shared_bank_model.bank_count = 32;
  s.shared_bank_model.bank_width_bytes = 4;
  s.shared_bank_model.free_lanes_per_bank = 6;
  s.shared_bank_model.replay_cycles = 1;
  s.global_access_model.enabled = true;
  s.global_access_model.line_bytes = 128;
  s.global_access_model.load_base_issue_cycles = 41;
  s.global_access_model.load_per_line_issue_cycles = 2;
  s.global_access_model.shared_bandwidth_bytes_per_cycle = 168;
  s.global_access_model.store_base_issue_cycles = 20;
  s.global_access_model.store_per_line_milli_cycles = 1650;
  s.global_access_model.store_shared_bandwidth_bytes_per_cycle = 84;
  s.launch_timing.kernel_launch_gap_cycles = 8;
  s.launch_timing.wave_generation_cycles = 128;
  s.launch_timing.wave_dispatch_cycles = 256;
  s.launch_timing.warp_switch_cycles = 1;
  s.launch_timing.arg_load_cycles = 4;
  s.cycle_resources.resident_wave_slots_per_peu = 8;
  s.cycle_resources.resident_block_limit_per_ap = 32;
  s.cycle_resources.barrier_slots_per_ap = 16;
  s.cycle_resources.issue_limits = DefaultArchitecturalIssueLimits();
  s.cycle_resources.issue_policy =
      ArchitecturalIssuePolicyFromLimits(s.cycle_resources.issue_limits);
  s.cycle_resources.issue_policy.type_to_group[6] = 0;
  s.cycle_resources.eligible_wave_selection_policy =
      EligibleWaveSelectionPolicy::RoundRobin;
  return fallback;
}

}  // namespace gpu_model::detail
