#pragma once

#include <cstdint>
#include <optional>

#include "execution/internal/execution_timing_config.h"

namespace gpu_model {

struct CycleTimingConfigOverrides {
  std::optional<uint64_t> flat_global_latency;
  std::optional<uint64_t> dram_latency;
  std::optional<uint64_t> l2_hit_latency;
  std::optional<uint64_t> l1_hit_latency;
  std::optional<uint32_t> shared_bank_count;
  std::optional<uint32_t> shared_bank_width_bytes;
  std::optional<GlobalAccessModelSpec> global_access_model;
  std::optional<uint64_t> block_launch_cycles;
  std::optional<IssueCycleClassOverridesSpec> issue_cycle_class_overrides;
  std::optional<IssueCycleLatencyOverridesSpec> issue_cycle_latency_overrides;
  std::optional<ArchitecturalIssueLimits> issue_limits;
  std::optional<ArchitecturalIssuePolicy> issue_policy;
  std::optional<EligibleWaveSelectionPolicy> eligible_wave_selection_policy;
  std::optional<uint32_t> issue_width;
  std::optional<uint32_t> max_active_waves_per_peu;
};

CycleTimingConfig ResolveCycleTimingConfigWithOverrides(
    const GpuArchSpec& spec,
    const CycleTimingConfigOverrides& overrides);

}  // namespace gpu_model
