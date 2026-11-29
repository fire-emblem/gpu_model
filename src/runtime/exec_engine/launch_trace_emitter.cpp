#include "runtime/exec_engine/launch_trace_emitter.h"

#include <algorithm>
#include <sstream>
#include <string>

#include "debug/trace/event_factory.h"
#include "utils/config/invocation.h"
#include "utils/logging/log_macros.h"

namespace gpu_model {

namespace {

struct LaunchShapeSummary {
  uint64_t total_blocks = 0;
  uint64_t total_waves = 0;
  uint64_t max_waves_per_block = 0;

  double AverageWavesPerBlock() const {
    return total_blocks > 0 ? static_cast<double>(total_waves) / total_blocks : 0.0;
  }
};

struct WaveAccountingSummary {
  bool launch_stats_consistent = true;
  bool completion_stats_consistent = true;
  uint64_t placement_waves_not_launched = 0;
  uint64_t launched_waves_not_placed = 0;
  uint64_t launched_waves_not_completed = 0;
  uint64_t completed_waves_not_launched = 0;
};

uint64_t PositiveDifference(uint64_t lhs, uint64_t rhs) {
  return lhs > rhs ? lhs - rhs : 0;
}

LaunchShapeSummary SummarizeLaunchShape(const PlacementMap& placement) {
  LaunchShapeSummary summary;
  summary.total_blocks = placement.blocks.size();
  for (const auto& block : placement.blocks) {
    const uint64_t block_waves = block.waves.size();
    summary.total_waves += block_waves;
    summary.max_waves_per_block =
        std::max(summary.max_waves_per_block, block_waves);
  }
  return summary;
}

WaveAccountingSummary SummarizeWaveAccounting(
    const LaunchShapeSummary& launch_shape,
    const std::optional<ProgramCycleStats>& program_cycle_stats) {
  if (!program_cycle_stats.has_value()) {
    return {};
  }

  const uint64_t waves_launched = program_cycle_stats->waves_launched;
  const uint64_t waves_completed = program_cycle_stats->waves_completed;
  return WaveAccountingSummary{
      .launch_stats_consistent = launch_shape.total_waves == waves_launched,
      .completion_stats_consistent = waves_launched == waves_completed,
      .placement_waves_not_launched =
          PositiveDifference(launch_shape.total_waves, waves_launched),
      .launched_waves_not_placed =
          PositiveDifference(waves_launched, launch_shape.total_waves),
      .launched_waves_not_completed =
          PositiveDifference(waves_launched, waves_completed),
      .completed_waves_not_launched =
          PositiveDifference(waves_completed, waves_launched),
  };
}

}  // namespace

void EmitLaunchTracePreamble(TraceSink& trace,
                             const LaunchRequest& request,
                             const GpuArchSpec& spec,
                             std::string_view kernel_name,
                             uint64_t submit_cycle,
                             const PlacementMap& placement,
                             const std::optional<OccupancyResult>& occupancy,
                             const KernelResourceUsage& resource_usage) {
  TraceRunSnapshot run_snapshot{
      .invocation = CaptureInvocationLine(),
      .execution_model = request.mode == ExecutionMode::Cycle ? "cycle" : "functional",
      .functional_mode = request.functional_mode,
      .trace_time_basis = "modeled_cycle",
      .trace_cycle_is_physical_time = false,
  };
  trace.OnRunSnapshot(run_snapshot);

  TraceModelConfigSnapshot model_config_snapshot{
      .num_dpcs = spec.dpc_count,
      .num_aps_per_dpc = spec.ap_per_dpc,
      .num_peus_per_ap = spec.peu_per_ap,
      .num_slots_per_peu = spec.cycle_resources.resident_wave_slots_per_peu,
      .slot_model = "resident_fixed",
  };
  trace.OnModelConfigSnapshot(model_config_snapshot);

  TraceKernelSnapshot kernel_snapshot;
  kernel_snapshot.kernel_name = std::string(kernel_name);
  kernel_snapshot.launch_index = request.launch_index;
  kernel_snapshot.grid_dim_x = request.config.grid_dim_x;
  kernel_snapshot.grid_dim_y = request.config.grid_dim_y;
  kernel_snapshot.grid_dim_z = request.config.grid_dim_z;
  kernel_snapshot.block_dim_x = request.config.block_dim_x;
  kernel_snapshot.block_dim_y = request.config.block_dim_y;
  kernel_snapshot.block_dim_z = request.config.block_dim_z;
  if (occupancy.has_value()) {
    const auto& occ = *occupancy;
    kernel_snapshot.theoretical_max_waves_per_peu = occ.max_waves_per_peu;
    kernel_snapshot.theoretical_max_blocks_per_ap = occ.max_blocks_per_ap;
    kernel_snapshot.theoretical_occupancy_pct = occ.occupancy_ratio * 100.0f;
    kernel_snapshot.occupancy_wave_limiter = occ.wave_limiting_factor;
    kernel_snapshot.occupancy_block_limiter = occ.block_limiting_factor;
  }
  kernel_snapshot.kernel_mtreg_count = resource_usage.mtreg_count;
  kernel_snapshot.kernel_streg_count = resource_usage.streg_count;
  kernel_snapshot.kernel_shared_memory_bytes = resource_usage.shared_memory_bytes;
  trace.OnKernelSnapshot(kernel_snapshot);

  std::ostringstream launch_message;
  launch_message << "kernel=" << kernel_name << " arch=" << spec.name;
  trace.OnEvent(MakeTraceRuntimeLaunchEvent(submit_cycle, launch_message.str()));

  for (const auto& block : placement.blocks) {
    std::ostringstream message;
    message << "block=" << block.block_id << " block_xyz=(" << block.block_idx_x << ","
            << block.block_idx_y << "," << block.block_idx_z << ") dpc=" << block.dpc_id
            << " ap=" << block.ap_id << " waves=" << block.waves.size();
    trace.OnEvent(MakeTraceBlockPlacedEvent(block.dpc_id,
                                            block.ap_id,
                                            block.block_id,
                                            submit_cycle,
                                            message.str()));
  }
}

void EmitLaunchTraceSummary(TraceSink& trace,
                            const LaunchRequest& request,
                            const LaunchResult& result,
                            IssuePolicySummary issue_policy_summary,
                            const std::optional<OccupancyResult>& occupancy) {
  const auto& pcs = result.program_cycle_stats;
  (void)issue_policy_summary;
  const LaunchShapeSummary launch_shape = SummarizeLaunchShape(result.placement);
  const WaveAccountingSummary wave_accounting =
      SummarizeWaveAccounting(launch_shape, pcs);
  TraceSummarySnapshot summary_snapshot{
      .kernel_status = result.ok ? "PASS" : "FAIL",
      .launch_index = request.launch_index,
      .submit_cycle = result.submit_cycle,
      .begin_cycle = result.begin_cycle,
      .end_cycle = result.end_cycle,
      .gpu_tot_sim_cycle = result.total_cycles,
      .gpu_tot_sim_insn = pcs.has_value() ? pcs->instructions_executed : 0,
      .gpu_tot_ipc = pcs.has_value() && result.total_cycles > 0
                         ? static_cast<double>(pcs->instructions_executed) /
                               static_cast<double>(result.total_cycles)
                         : 0.0,
      .gpu_tot_wave_exits = pcs.has_value() ? pcs->waves_completed : 0,
      .program_cycle_stats_available = pcs.has_value(),
      .issued_instructions = pcs.has_value() ? pcs->issued_instructions : 0,
      .executed_instructions = pcs.has_value() ? pcs->executed_instructions : 0,
      .stall_waitcnt_global = pcs.has_value() ? pcs->stall_waitcnt : 0,
      .stall_waitcnt_shared = 0,
      .stall_waitcnt_private = 0,
      .stall_barrier_slot = pcs.has_value() ? pcs->stall_barrier : 0,
      .stall_other = pcs.has_value() ? pcs->stall_resource + pcs->stall_dependency : 0,
      .scalar_alu_insts = pcs.has_value() ? pcs->scalar_alu_insts : 0,
      .scalar_mem_insts = pcs.has_value() ? pcs->scalar_mem_insts : 0,
      .vector_alu_insts = pcs.has_value() ? pcs->vector_alu_insts : 0,
      .vector_mem_insts = pcs.has_value() ? pcs->vector_mem_insts : 0,
      .branch_insts = pcs.has_value() ? pcs->branch_insts : 0,
      .sync_insts = pcs.has_value() ? pcs->sync_insts : 0,
      .tensor_insts = pcs.has_value() ? pcs->tensor_insts : 0,
      .other_insts = pcs.has_value() ? pcs->other_insts : 0,
      .global_loads = pcs.has_value() ? pcs->global_loads : 0,
      .global_stores = pcs.has_value() ? pcs->global_stores : 0,
      .shared_loads = pcs.has_value() ? pcs->shared_loads : 0,
      .shared_stores = pcs.has_value() ? pcs->shared_stores : 0,
      .private_loads = pcs.has_value() ? pcs->private_loads : 0,
      .private_stores = pcs.has_value() ? pcs->private_stores : 0,
      .scalar_loads = pcs.has_value() ? pcs->scalar_loads : 0,
      .scalar_stores = pcs.has_value() ? pcs->scalar_stores : 0,
      .global_load_bytes = pcs.has_value() ? pcs->global_load_bytes : 0,
      .global_store_bytes = pcs.has_value() ? pcs->global_store_bytes : 0,
      .shared_load_bytes = pcs.has_value() ? pcs->shared_load_bytes : 0,
      .shared_store_bytes = pcs.has_value() ? pcs->shared_store_bytes : 0,
      .fp32_ops = pcs.has_value() ? pcs->fp32_ops : 0,
      .fp64_ops = pcs.has_value() ? pcs->fp64_ops : 0,
      .int32_ops = pcs.has_value() ? pcs->int32_ops : 0,
      .tensor_ops = pcs.has_value() ? pcs->tensor_ops : 0,
      .launch_total_blocks = launch_shape.total_blocks,
      .launch_total_waves = launch_shape.total_waves,
      .launch_max_waves_per_block = launch_shape.max_waves_per_block,
      .launch_average_waves_per_block = launch_shape.AverageWavesPerBlock(),
      .launch_wave_stats_consistent = wave_accounting.launch_stats_consistent,
      .wave_completion_stats_consistent =
          wave_accounting.completion_stats_consistent,
      .placement_waves_not_launched =
          wave_accounting.placement_waves_not_launched,
      .launched_waves_not_placed = wave_accounting.launched_waves_not_placed,
      .launched_waves_not_completed =
          wave_accounting.launched_waves_not_completed,
      .completed_waves_not_launched =
          wave_accounting.completed_waves_not_launched,
      .waves_launched = pcs.has_value() ? pcs->waves_launched : 0,
      .waves_completed = pcs.has_value() ? pcs->waves_completed : 0,
      .max_concurrent_waves = pcs.has_value() ? pcs->max_concurrent_waves : 0,
      .theoretical_max_waves_per_peu = occupancy.has_value() ? occupancy->max_waves_per_peu : 0,
      .theoretical_max_blocks_per_ap = occupancy.has_value() ? occupancy->max_blocks_per_ap : 0,
      .theoretical_occupancy_pct = occupancy.has_value() ? occupancy->occupancy_ratio * 100.0f : 0.0f,
      .occupancy_wave_limiter = occupancy.has_value() ? occupancy->wave_limiting_factor : "",
      .occupancy_block_limiter = occupancy.has_value() ? occupancy->block_limiting_factor : "",
      .active_utilization_pct = pcs.has_value() && result.total_cycles > 0
                                    ? pcs->ActiveUtilization() * 100.0
                                    : 0.0,
      .total_flops = pcs.has_value() ? pcs->TotalFLOPs() : 0,
      .total_bytes = pcs.has_value() ? pcs->TotalBytes() : 0,
      .arithmetic_intensity = pcs.has_value() ? pcs->ArithmeticIntensity() : 0.0,
      .bound_classification = pcs.has_value() ? pcs->BoundClassification() : "unknown",
      .bytes_per_cycle = pcs.has_value() && result.total_cycles > 0
                             ? pcs->BytesPerCycle() : 0.0,
      .flops_per_cycle = pcs.has_value() && result.total_cycles > 0
                             ? pcs->FLOPsPerCycle() : 0.0,
      .memory_intensity = pcs.has_value() ? pcs->MemoryIntensity() : 0.0,
      .compute_intensity = pcs.has_value() ? pcs->ComputeIntensity() : 0.0,
  };
  trace.OnSummarySnapshot(summary_snapshot);
}

}  // namespace gpu_model
