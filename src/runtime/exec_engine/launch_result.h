#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "execution/stats/program_cycle_stats.h"
#include "state/execution_stats.h"
#include "utils/config/mapper.h"

namespace gpu_model {

struct LaunchResult {
  bool ok = false;
  std::string error_message;
  uint64_t submit_cycle = 0;
  uint64_t begin_cycle = 0;
  uint64_t end_cycle = 0;
  uint64_t total_cycles = 0;
  PlacementMap placement;
  ExecutionStats stats;
  std::optional<ProgramCycleStats> program_cycle_stats;
};

}  // namespace gpu_model
