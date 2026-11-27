#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "gpu_arch/device/gpu_arch_spec.h"
#include "utils/config/kernel_arg_pack.h"
#include "utils/config/launch_config.h"
#include "utils/config/runtime_submission_context.h"
#include "utils/config/execution_mode.h"

namespace gpu_model {

class ExecutableKernel;
class ProgramObject;
class TraceSink;
struct DeviceLoadResult;

struct LaunchRequest {
  std::string arch_name = "xcore1000";
  const ExecutableKernel* kernel = nullptr;
  const ProgramObject* program_object = nullptr;
  const DeviceLoadResult* device_load = nullptr;
  RuntimeSubmissionContext submission_context;
  LaunchConfig config;
  // Optional per-launch architecture override for design sweeps and validation.
  std::optional<GpuArchSpec> arch_spec_override;
  KernelArgPack args;
  ExecutionMode mode = ExecutionMode::Functional;
  TraceSink* trace = nullptr;
  // Launch context for trace output
  uint64_t launch_index = 0;
  std::string functional_mode;  // "st", "mt", or empty for cycle mode
};

}  // namespace gpu_model
