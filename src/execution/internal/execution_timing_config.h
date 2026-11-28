#pragma once

#include <optional>

#include "gpu_arch/device/gpu_arch_spec.h"

namespace gpu_model {

struct CycleTimingConfig {
  CacheModelSpec cache_model;
  SharedBankModelSpec shared_bank_model;
  GlobalAccessModelSpec global_access_model;
  LaunchTimingSpec launch_timing;
  IssueCycleClassOverridesSpec issue_cycle_class_overrides;
  IssueCycleLatencyOverridesSpec issue_cycle_latency_overrides;
  IssueCycleOpOverridesSpec issue_cycle_op_overrides;
  ArchitecturalIssueLimits issue_limits;
  std::optional<ArchitecturalIssuePolicy> issue_policy;
  EligibleWaveSelectionPolicy eligible_wave_selection_policy =
      EligibleWaveSelectionPolicy::RoundRobin;
  /// Instructions a block may issue per model cycle (4 = one per PEU on the
  /// C500 xcore1000 AP).
  uint32_t issue_width = 4;
  /// Instructions a PEU may issue per model cycle.
  uint32_t peu_issue_width = 1;
  /// Concurrently started waves per PEU (0 = unlimited).
  uint32_t max_active_waves_per_peu = 0;
};

}  // namespace gpu_model
