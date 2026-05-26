#pragma once

#include <atomic>

#include "debug/trace/sink.h"
#include "execution/cycle/cycle_timing_config.h"
#include "gpu_arch/device/gpu_arch_spec.h"
#include "state/memory/memory_system.h"
#include "program/program_object/program_object.h"
#include "utils/config/kernel_arg_pack.h"
#include "utils/config/launch_config.h"
#include "runtime/exec_engine/launch_result.h"
#include "utils/config/launch_request.h"
#include "utils/config/mapper.h"
#include "utils/config/execution_mode.h"

namespace gpu_model {

class ProgramObjectExecEngine {
 public:
  LaunchResult Run(const ProgramObject& image,
                   const GpuArchSpec& spec,
                   const CycleTimingConfig& timing_config,
                   const LaunchConfig& config,
                   ExecutionMode execution_mode,
                   FunctionalExecutionConfig functional_execution_config,
                   const KernelArgPack& args,
                   const DeviceLoadResult* device_load,
                   MemorySystem& memory,
                   TraceSink& trace,
                   std::atomic<uint64_t>* trace_flow_id_source) const;
};

}  // namespace gpu_model
