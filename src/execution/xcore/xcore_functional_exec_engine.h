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

struct MacaLaunchRequest {
  const MacaKernel* kernel = nullptr;
  LaunchConfig config;
  MacaKernelAddresses addresses;
  ExecutionMode mode = ExecutionMode::Functional;
  FunctionalExecutionConfig functional;
  TraceSink* trace = nullptr;
};

/// Executes an mc device kernel through the native xcore functional machine.
class XcoreFunctionalExecEngine {
 public:
  LaunchResult Run(const MacaLaunchRequest& request, MemorySystem& memory) const;
};

}  // namespace gpu_model
