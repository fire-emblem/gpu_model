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
  run_options.trace = request.trace;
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
  // Device functions are reached with get_pc/set_pc and may live outside the
  // kernel symbol's slice; only those kernels execute the module-wide .text
  // (the slice fast path keeps tight launch loops cheap).
  const bool use_module_text = request.kernel->uses_device_calls &&
                               !request.kernel->module_text.empty();
  const std::span<const std::byte> code =
      use_module_text
          ? std::span<const std::byte>(request.kernel->module_text)
          : std::span<const std::byte>(request.kernel->text);
  const xcore::Machine machine;
  const xcore::MachineResult machine_result = machine.Run(
      code,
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
          .code_address = use_module_text
                              ? request.kernel->module_code_address
                              : request.kernel->code_address,
          .entry_pc =
              use_module_text ? request.kernel->entry_offset : 0,
          .skip_zero_padding = use_module_text,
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
  result.stats.memory_ops = machine_result.counters.memory_ops;
  result.stats.global_loads = machine_result.counters.global_loads;
  result.stats.global_stores = machine_result.counters.global_stores;
  result.stats.shared_loads = machine_result.counters.shared_loads;
  result.stats.shared_stores = machine_result.counters.shared_stores;
  result.stats.constant_loads = machine_result.counters.scalar_loads;
  result.stats.barriers = machine_result.counters.barriers;
  result.stats.wave_exits = machine_result.counters.wave_exits;

  ProgramCycleStats program_stats;
  program_stats.total_cycles = result.total_cycles;
  program_stats.instructions_executed = machine_result.instructions_executed;
  program_stats.issued_instructions = machine_result.instructions_executed;
  program_stats.executed_instructions = machine_result.instructions_executed;
  program_stats.global_loads = machine_result.counters.global_loads;
  program_stats.global_stores = machine_result.counters.global_stores;
  program_stats.shared_loads = machine_result.counters.shared_loads;
  program_stats.shared_stores = machine_result.counters.shared_stores;
  program_stats.scalar_loads = machine_result.counters.scalar_loads;
  program_stats.sync_insts = machine_result.counters.barriers;
  const uint64_t blocks = static_cast<uint64_t>(request.config.grid_dim_x) *
                          request.config.grid_dim_y *
                          request.config.grid_dim_z;
  const uint64_t threads = static_cast<uint64_t>(request.config.block_dim_x) *
                           request.config.block_dim_y *
                           request.config.block_dim_z;
  const uint64_t waves_per_block = std::max<uint64_t>(1, (threads + 63u) / 64u);
  program_stats.waves_launched =
      static_cast<uint32_t>(blocks * waves_per_block);
  program_stats.waves_completed =
      result.ok ? program_stats.waves_launched : 0;
  result.program_cycle_stats = program_stats;
  return result;
}

}  // namespace gpu_model
