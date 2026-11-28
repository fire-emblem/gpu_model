#include "execution/xcore/xcore_functional_exec_engine.h"

#include <stdexcept>

#include "state/memory/memory_system.h"
#include "xcore/xcore_machine.h"

namespace gpu_model {

LaunchResult XcoreFunctionalExecEngine::Run(const MacaLaunchRequest& request,
                                         MemorySystem& memory) const {
  LaunchResult result;
  if (request.kernel == nullptr || request.kernel->text.empty()) {
    result.ok = false;
    result.error_message = "mc launch has no kernel text";
    return result;
  }
  (void)request.trace;

  const xcore::Machine machine;
  const xcore::MachineResult machine_result = machine.Run(
      request.kernel->text,
      xcore::LaunchConfig{
          .grid_dim_x = request.config.grid_dim_x,
          .block_dim_x = request.config.block_dim_x,
          .shared_memory_bytes = request.config.shared_memory_bytes,
      },
      xcore::KernelAddresses{
          .dispatch = request.addresses.dispatch,
          .kernarg = request.addresses.kernarg,
      },
      memory);

  result.ok = machine_result.ok;
  result.error_message = machine_result.error;
  result.total_cycles = machine_result.instructions_executed;
  result.end_cycle = result.begin_cycle + result.total_cycles;
  result.stats.instructions_issued = machine_result.instructions_executed;
  result.stats.wave_steps = machine_result.instructions_executed;
  result.stats.wave_exits = machine_result.instructions_executed == 0 ? 0 : 1;
  return result;
}

}  // namespace gpu_model
