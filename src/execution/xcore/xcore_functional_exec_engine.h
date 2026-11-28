#pragma once

#include <cstdint>

#include "program/maca/maca_kernel.h"
#include "runtime/exec_engine/launch_result.h"
#include "utils/config/execution_mode.h"
#include "utils/config/launch_config.h"

namespace gpu_model {

class MemorySystem;
class TraceSink;

struct MacaKernelAddresses {
  uint64_t dispatch = 0;
  uint64_t kernarg = 0;
};

/// Model-cycle timing knobs for the xcore cycle engine.
struct MacaCycleTiming {
  uint64_t global_memory_latency = 40;
  uint64_t scalar_load_latency = 8;
  uint64_t shared_memory_latency = 8;
  uint64_t barrier_cycles = 1;
  uint64_t block_launch_cycles = 0;
  uint32_t issue_width = 1;
};

struct MacaLaunchRequest {
  const MacaKernel* kernel = nullptr;
  LaunchConfig config;
  MacaKernelAddresses addresses;
  ExecutionMode mode = ExecutionMode::Functional;
  FunctionalExecutionConfig functional;
  MacaCycleTiming cycle;
  TraceSink* trace = nullptr;
  uint64_t launch_index = 0;
};

/// Executes an mc device kernel through the native xcore functional machine.
class XcoreFunctionalExecEngine {
 public:
  LaunchResult Run(const MacaLaunchRequest& request, MemorySystem& memory) const;
};

}  // namespace gpu_model
