#include "execution/xcore/xcore_functional_exec_engine.h"

#include <stdexcept>

#include "execution/internal/worker_pool.h"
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
  if (!request.kernel->descriptor.present) {
    result.ok = false;
    result.error_message = "mc kernel has no .kd descriptor";
    return result;
  }
  const MacaKernelDescriptor& descriptor = request.kernel->descriptor;
  // Kernels that read kernargs always set the kernarg_segment_ptr setup bit;
  // argumentless kernels (e.g. the __managed__ CTS smoke kernels) leave it
  // clear and never read the segment, so its absence is not an error.
  (void)request.trace;

  xcore::RunOptions run_options;
  if (request.mode == ExecutionMode::Cycle) {
    run_options.cycle_mode = true;
    run_options.cycle.global_memory_latency = request.cycle.global_memory_latency;
    run_options.cycle.scalar_load_latency = request.cycle.scalar_load_latency;
    run_options.cycle.shared_memory_latency = request.cycle.shared_memory_latency;
    run_options.cycle.barrier_cycles = request.cycle.barrier_cycles;
    run_options.cycle.block_launch_cycles = request.cycle.block_launch_cycles;
    run_options.cycle.issue_width = request.cycle.issue_width;
  } else if (request.functional.mode ==
             FunctionalExecutionMode::MultiThreaded) {
    run_options.worker_threads =
        request.functional.worker_threads == 0
            ? DefaultFunctionalParallelWorkerCount()
            : request.functional.worker_threads;
  }
  const xcore::Machine machine;
  const xcore::MachineResult machine_result = machine.Run(
      request.kernel->text,
      xcore::LaunchConfig{
          .grid_dim_x = request.config.grid_dim_x,
          .grid_dim_y = request.config.grid_dim_y,
          .grid_dim_z = request.config.grid_dim_z,
          .block_dim_x = request.config.block_dim_x,
          .block_dim_y = request.config.block_dim_y,
          .block_dim_z = request.config.block_dim_z,
          .shared_memory_bytes = request.config.shared_memory_bytes,
          .private_segment_bytes = request.kernel->metadata.private_memory_bytes,
          .user_streg_count = descriptor.resource2.user_streg_count,
          .enable_setup_of_stregs = descriptor.raw_enable_setup_of_stregs,
          .wgid_x_en = descriptor.resource2.streg_block_id_x_on,
          .wgid_y_en = descriptor.resource2.streg_block_id_y_on,
          .wgid_z_en = descriptor.resource2.streg_block_id_z_on,
      },
      xcore::KernelAddresses{
          .dispatch = request.addresses.dispatch,
          .kernarg = request.addresses.kernarg,
          .code_address = request.kernel->code_address,
      },
      memory, run_options);

  result.ok = machine_result.ok;
  result.error_message = machine_result.error;
  result.total_cycles = request.mode == ExecutionMode::Cycle
                            ? machine_result.cycles_executed
                            : machine_result.instructions_executed;
  result.end_cycle = result.begin_cycle + result.total_cycles;
  result.stats.instructions_issued = machine_result.instructions_executed;
  result.stats.wave_steps = machine_result.instructions_executed;
  result.stats.wave_exits = machine_result.instructions_executed == 0 ? 0 : 1;
  return result;
}

}  // namespace gpu_model
