#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "debug/trace/sink.h"
#include "gpu_arch/device/gpu_arch_spec.h"
#include "gpu_arch/occupancy/occupancy_calculator.h"
#include "runtime/exec_engine/launch_result.h"
#include "utils/config/launch_request.h"

namespace gpu_model {

class ProgramObject;

struct IssuePolicySummary {
  uint64_t theoretical_width = 0;
  uint64_t active_groups = 0;
  uint64_t max_group_width = 0;
  std::string eligible_wave_selection_policy;
};

void EmitLaunchTracePreamble(TraceSink& trace,
                             const LaunchRequest& request,
                             const GpuArchSpec& spec,
                             std::string_view kernel_name,
                             bool use_program_object_payload,
                             uint64_t submit_cycle,
                             const ProgramObject* program_object,
                             const PlacementMap& placement,
                             const std::optional<OccupancyResult>& occupancy = std::nullopt,
                             const KernelResourceUsage& resource_usage = {});

void EmitLaunchTraceSummary(TraceSink& trace,
                            const LaunchRequest& request,
                            const LaunchResult& result,
                            IssuePolicySummary issue_policy_summary = {},
                            const std::optional<OccupancyResult>& occupancy = std::nullopt);

}  // namespace gpu_model
