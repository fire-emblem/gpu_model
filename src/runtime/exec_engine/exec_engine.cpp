#include "runtime/exec_engine/exec_engine.h"

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>

#include "execution/xcore/xcore_functional_exec_engine.h"
#include "gpu_arch/chip_config/arch_registry.h"
#include "gpu_arch/occupancy/occupancy_calculator.h"
#include "runtime/exec_engine/cycle_timing_config_resolver.h"
#include "runtime/exec_engine/launch_trace_emitter.h"
#include "runtime/exec_engine/runtime_startup_config.h"
#include "runtime/exec_engine/trace_sink_resolver.h"
#include "utils/config/runtime_config.h"
#include "utils/logging/log_macros.h"

namespace gpu_model {

class ExecEngineImpl {
 public:
  explicit ExecEngineImpl(TraceSink* default_trace = nullptr);

  MemorySystem& memory() { return memory_; }
  const MemorySystem& memory() const { return memory_; }
  void SetFixedGlobalMemoryLatency(uint64_t latency);
  void SetGlobalMemoryLatencyProfile(uint64_t dram_latency,
                                     uint64_t l2_hit_latency,
                                     uint64_t l1_hit_latency);
  void SetSharedBankConflictModel(uint32_t bank_count, uint32_t bank_width_bytes);
  void SetLaunchTimingProfile(uint64_t kernel_launch_gap_cycles,
                              uint64_t kernel_launch_cycles,
                              uint64_t block_launch_cycles,
                              uint64_t wave_generation_cycles,
                              uint64_t wave_dispatch_cycles,
                              uint64_t wave_launch_cycles,
                              uint64_t warp_switch_cycles,
                              uint64_t arg_load_cycles);
  void SetIssueCycleClassOverrides(const IssueCycleClassOverridesSpec& overrides);
  void SetIssueCycleLatencyOverrides(
      const IssueCycleLatencyOverridesSpec& overrides) {
    cycle_timing_overrides_.issue_cycle_latency_overrides = overrides;
  }
  void SetIssueCycleOpOverrides(const IssueCycleOpOverridesSpec& overrides);
  void SetCycleIssueLimits(const ArchitecturalIssueLimits& limits) {
    cycle_timing_overrides_.issue_limits = limits;
  }
  void SetCycleIssuePolicy(const ArchitecturalIssuePolicy& policy) {
    cycle_timing_overrides_.issue_policy = policy;
  }
  void SetCycleEligibleWaveSelectionPolicy(EligibleWaveSelectionPolicy policy) {
    cycle_timing_overrides_.eligible_wave_selection_policy = policy;
  }
  void SetCycleIssueWidth(uint32_t issue_width);
  void SetCycleWaveResidencyLimit(uint32_t limit) {
    cycle_timing_overrides_.max_active_waves_per_peu = limit;
  }
  void SetFunctionalExecutionConfig(FunctionalExecutionConfig config) {
    functional_execution_config_ = config;
  }
  void SetFunctionalExecutionMode(FunctionalExecutionMode mode) {
    functional_execution_config_.mode = mode;
  }
  const FunctionalExecutionConfig& functional_execution_config() const {
    return functional_execution_config_;
  }
  LaunchResult LaunchMacaKernel(const MacaLaunchRequest& request);

 private:
  CycleTimingConfig ResolveCycleTimingConfig(const GpuArchSpec& spec) const;
  TraceSink& ResolveTraceSink(TraceSink* request_trace);

  MemorySystem memory_;
  NullTraceSink null_trace_sink_;
  TraceSink* default_trace_ = nullptr;
  CycleTimingConfigOverrides cycle_timing_overrides_;
  FunctionalExecutionConfig functional_execution_config_{};
  bool disable_trace_ = false;
};

ExecEngineImpl::ExecEngineImpl(TraceSink* default_trace) : default_trace_(default_trace) {
  logging::EnsureInitialized();
  const auto startup = ResolveExecEngineStartupConfig(GetRuntimeConfig());
  disable_trace_ = startup.disable_trace;
  functional_execution_config_ = startup.functional;
  if (startup.should_log_functional_config) {
    GPU_MODEL_LOG_INFO("runtime",
                       "functional_mode=%s workers=%u",
                       ToExecEngineFunctionalModeName(functional_execution_config_.mode),
                       functional_execution_config_.worker_threads);
  }
}

void ExecEngineImpl::SetFixedGlobalMemoryLatency(uint64_t latency) {
  cycle_timing_overrides_.flat_global_latency = latency;
  cycle_timing_overrides_.dram_latency.reset();
  cycle_timing_overrides_.l2_hit_latency.reset();
  cycle_timing_overrides_.l1_hit_latency.reset();
}

void ExecEngineImpl::SetGlobalMemoryLatencyProfile(uint64_t dram_latency,
                                                   uint64_t l2_hit_latency,
                                                   uint64_t l1_hit_latency) {
  cycle_timing_overrides_.flat_global_latency.reset();
  cycle_timing_overrides_.dram_latency = dram_latency;
  cycle_timing_overrides_.l2_hit_latency = l2_hit_latency;
  cycle_timing_overrides_.l1_hit_latency = l1_hit_latency;
}

void ExecEngineImpl::SetSharedBankConflictModel(uint32_t bank_count, uint32_t bank_width_bytes) {
  cycle_timing_overrides_.shared_bank_count = bank_count;
  cycle_timing_overrides_.shared_bank_width_bytes = bank_width_bytes;
}

void ExecEngineImpl::SetLaunchTimingProfile(uint64_t kernel_launch_gap_cycles,
                                            uint64_t kernel_launch_cycles,
                                            uint64_t block_launch_cycles,
                                            uint64_t wave_generation_cycles,
                                            uint64_t wave_dispatch_cycles,
                                            uint64_t wave_launch_cycles,
                                            uint64_t warp_switch_cycles,
                                            uint64_t arg_load_cycles) {
  cycle_timing_overrides_.kernel_launch_gap_cycles = kernel_launch_gap_cycles;
  cycle_timing_overrides_.kernel_launch_cycles = kernel_launch_cycles;
  cycle_timing_overrides_.block_launch_cycles = block_launch_cycles;
  cycle_timing_overrides_.wave_generation_cycles = wave_generation_cycles;
  cycle_timing_overrides_.wave_dispatch_cycles = wave_dispatch_cycles;
  cycle_timing_overrides_.wave_launch_cycles = wave_launch_cycles;
  cycle_timing_overrides_.warp_switch_cycles = warp_switch_cycles;
  cycle_timing_overrides_.arg_load_cycles = arg_load_cycles;
}

void ExecEngineImpl::SetIssueCycleClassOverrides(const IssueCycleClassOverridesSpec& overrides) {
  cycle_timing_overrides_.issue_cycle_class_overrides = overrides;
}

void ExecEngineImpl::SetCycleIssueWidth(uint32_t issue_width) {
  cycle_timing_overrides_.issue_width = issue_width;
}

void ExecEngineImpl::SetIssueCycleOpOverrides(const IssueCycleOpOverridesSpec& overrides) {
  cycle_timing_overrides_.issue_cycle_op_overrides = overrides;
}

void ExecEngine::SetCycleIssueLimits(const ArchitecturalIssueLimits& limits) {
  impl_->SetCycleIssueLimits(limits);
}

void ExecEngine::SetCycleIssuePolicy(const ArchitecturalIssuePolicy& policy) {
  impl_->SetCycleIssuePolicy(policy);
}

void ExecEngine::SetCycleEligibleWaveSelectionPolicy(EligibleWaveSelectionPolicy policy) {
  impl_->SetCycleEligibleWaveSelectionPolicy(policy);
}

void ExecEngine::SetCycleIssueWidth(uint32_t issue_width) {
  impl_->SetCycleIssueWidth(issue_width);
}

void ExecEngine::SetCycleWaveResidencyLimit(uint32_t max_active_waves_per_peu) {
  impl_->SetCycleWaveResidencyLimit(max_active_waves_per_peu);
}

LaunchResult ExecEngineImpl::LaunchMacaKernel(const MacaLaunchRequest& request) {
  LaunchResult result;
  if (request.kernel == nullptr) {
    result.error_message = "mc launch request has no kernel";
    return result;
  }
  if (request.mode != ExecutionMode::Functional &&
      request.mode != ExecutionMode::Cycle) {
    result.error_message = "unsupported mc execution mode";
    return result;
  }
  MacaLaunchRequest configured = request;
  configured.functional = functional_execution_config_;

  const auto spec = ArchRegistry::Get("xcore1000");
  std::optional<OccupancyResult> occupancy;
  KernelResourceUsage resource_usage;
  PlacementMap placement;
  if (spec) {
    resource_usage.block_size = request.config.block_dim_x *
                                request.config.block_dim_y *
                                request.config.block_dim_z;
    resource_usage.shared_memory_bytes =
        request.kernel->metadata.shared_memory_bytes +
        request.config.shared_memory_bytes;
    resource_usage.private_memory_bytes =
        request.kernel->metadata.private_memory_bytes;
    resource_usage.vgpr_count = request.kernel->metadata.mtreg_count;
    resource_usage.sgpr_count = request.kernel->metadata.streg_count;
    occupancy = OccupancyCalculator(*spec).Calculate(resource_usage);
    placement = Mapper::Place(*spec, request.config);
  }

  LaunchRequest trace_request;
  trace_request.mode = request.mode;
  trace_request.functional_mode =
      request.mode == ExecutionMode::Cycle
          ? ""
          : (functional_execution_config_.mode ==
                     FunctionalExecutionMode::MultiThreaded
                 ? "mt"
                 : "st");
  trace_request.config = request.config;
  trace_request.launch_index = request.launch_index;
  TraceSink& trace = ResolveTraceSink(request.trace);
  if (spec) {
    EmitLaunchTracePreamble(trace, trace_request, *spec, request.kernel->name,
                            /*submit_cycle=*/0, placement, occupancy,
                            resource_usage);
  }

  if (request.mode == ExecutionMode::Cycle) {
    if (spec) {
      const CycleTimingConfig timing = ResolveCycleTimingConfig(*spec);
      const IssueCycleClassOverridesSpec& classes =
          timing.issue_cycle_class_overrides;
      const IssueCycleLatencyOverridesSpec& latencies =
          timing.issue_cycle_latency_overrides;
      configured.cycle.global_memory_latency = timing.cache_model.dram_latency;
      configured.cycle.scalar_load_latency = spec->scalar_load_latency;
      configured.cycle.shared_memory_latency = spec->shared_load_latency;
      configured.cycle.block_launch_cycles =
          timing.launch_timing.block_launch_cycles;
      configured.cycle.issue_width = timing.issue_width;
      configured.cycle.peu_issue_width = timing.peu_issue_width;
      configured.cycle.max_active_waves_per_peu =
          timing.max_active_waves_per_peu;
      configured.cycle.ap_count = spec->total_ap_count();
      configured.cycle.peu_per_ap =
          std::max<uint32_t>(1, spec->peu_per_ap);
      configured.cycle.scalar_alu_issue_cycles =
          classes.scalar_alu.value_or(4);
      configured.cycle.vector_alu_issue_cycles =
          classes.vector_alu.value_or(8);
      configured.cycle.vector_simple_issue_cycles =
          classes.vector_simple.value_or(3);
      configured.cycle.scalar_memory_issue_cycles =
          classes.scalar_memory.value_or(8);
      configured.cycle.vector_memory_issue_cycles =
          classes.vector_memory.value_or(8);
      configured.cycle.local_data_share_issue_cycles =
          classes.local_data_share.value_or(28);
      configured.cycle.branch_issue_cycles = classes.branch.value_or(4);
      configured.cycle.special_issue_cycles = classes.special.value_or(4);
      configured.cycle.scalar_alu_result_latency =
          latencies.scalar_alu.value_or(20);
      configured.cycle.vector_alu_result_latency =
          latencies.vector_alu.value_or(36);
      configured.cycle.vector_simple_result_latency =
          latencies.vector_simple.value_or(8);
      configured.cycle.branch_result_latency = latencies.branch.value_or(0);
      configured.cycle.special_result_latency = latencies.special.value_or(1);
      configured.cycle.shared_bank_model_enabled =
          timing.shared_bank_model.enabled;
      configured.cycle.shared_bank_count = timing.shared_bank_model.bank_count;
      configured.cycle.shared_bank_width_bytes =
          timing.shared_bank_model.bank_width_bytes;
      configured.cycle.shared_bank_free_lanes =
          timing.shared_bank_model.free_lanes_per_bank;
      configured.cycle.shared_bank_replay_cycles =
          timing.shared_bank_model.replay_cycles;
      configured.cycle.global_coalescing_model_enabled =
          timing.global_access_model.enabled;
      configured.cycle.global_memory_line_bytes =
          timing.global_access_model.line_bytes;
      configured.cycle.global_load_base_issue_cycles =
          timing.global_access_model.load_base_issue_cycles;
      configured.cycle.global_load_per_line_issue_cycles =
          timing.global_access_model.load_per_line_issue_cycles;
      configured.cycle.global_shared_bandwidth_bytes_per_cycle =
          timing.global_access_model.shared_bandwidth_bytes_per_cycle;
      configured.cycle.global_store_base_issue_cycles =
          timing.global_access_model.store_base_issue_cycles;
      configured.cycle.global_store_per_line_milli_cycles =
          timing.global_access_model.store_per_line_milli_cycles;
      configured.cycle.global_store_shared_bandwidth_bytes_per_cycle =
          timing.global_access_model.store_shared_bandwidth_bytes_per_cycle;
      const uint64_t grid_blocks =
          static_cast<uint64_t>(request.config.grid_dim_x) *
          request.config.grid_dim_y * request.config.grid_dim_z;
      configured.cycle.global_active_blocks = static_cast<uint32_t>(
          std::min<uint64_t>(grid_blocks, spec->total_ap_count()));
      configured.cycle.issue_limits = xcore::CycleIssueLimits{
          .branch = timing.issue_limits.branch,
          .scalar = timing.issue_limits.scalar_alu_or_memory,
          .vector_alu = timing.issue_limits.vector_alu,
          .vector_memory = timing.issue_limits.vector_memory,
          .shared_memory = timing.issue_limits.local_data_share,
          .special = timing.issue_limits.special,
      };
    }
  }

  configured.trace = &trace;
  LaunchResult launched = XcoreFunctionalExecEngine{}.Run(configured, memory_);
  launched.placement = placement;
  if (spec) {
    EmitLaunchTraceSummary(trace, trace_request, launched,
                           IssuePolicySummary{}, occupancy);
  }
  return launched;
}

CycleTimingConfig ExecEngineImpl::ResolveCycleTimingConfig(const GpuArchSpec& spec) const {
  return ResolveCycleTimingConfigWithOverrides(spec, cycle_timing_overrides_);
}

TraceSink& ExecEngineImpl::ResolveTraceSink(TraceSink* request_trace) {
  return ResolveExecEngineTraceSink(request_trace, default_trace_, disable_trace_,
                                    null_trace_sink_);
}

ExecEngine::ExecEngine(TraceSink* default_trace)
    : impl_(std::make_unique<ExecEngineImpl>(default_trace)) {}

ExecEngine::~ExecEngine() = default;
ExecEngine::ExecEngine(ExecEngine&& other) noexcept = default;
ExecEngine& ExecEngine::operator=(ExecEngine&& other) noexcept = default;

MemorySystem& ExecEngine::memory() {
  return impl_->memory();
}

const MemorySystem& ExecEngine::memory() const {
  return impl_->memory();
}

void ExecEngine::SetFixedGlobalMemoryLatency(uint64_t latency) {
  impl_->SetFixedGlobalMemoryLatency(latency);
}

void ExecEngine::SetGlobalMemoryLatencyProfile(uint64_t dram_latency,
                                               uint64_t l2_hit_latency,
                                               uint64_t l1_hit_latency) {
  impl_->SetGlobalMemoryLatencyProfile(dram_latency, l2_hit_latency, l1_hit_latency);
}

void ExecEngine::SetSharedBankConflictModel(uint32_t bank_count, uint32_t bank_width_bytes) {
  impl_->SetSharedBankConflictModel(bank_count, bank_width_bytes);
}

void ExecEngine::SetLaunchTimingProfile(uint64_t kernel_launch_gap_cycles,
                                        uint64_t kernel_launch_cycles,
                                        uint64_t block_launch_cycles,
                                        uint64_t wave_launch_cycles,
                                        uint64_t warp_switch_cycles,
                                        uint64_t arg_load_cycles) {
  impl_->SetLaunchTimingProfile(kernel_launch_gap_cycles,
                                kernel_launch_cycles,
                                block_launch_cycles,
                                /*wave_generation_cycles=*/0,
                                /*wave_dispatch_cycles=*/0,
                                wave_launch_cycles,
                                warp_switch_cycles,
                                arg_load_cycles);
}

void ExecEngine::SetLaunchTimingProfile(uint64_t kernel_launch_gap_cycles,
                                        uint64_t kernel_launch_cycles,
                                        uint64_t block_launch_cycles,
                                        uint64_t wave_generation_cycles,
                                        uint64_t wave_dispatch_cycles,
                                        uint64_t wave_launch_cycles,
                                        uint64_t warp_switch_cycles,
                                        uint64_t arg_load_cycles) {
  impl_->SetLaunchTimingProfile(kernel_launch_gap_cycles,
                                kernel_launch_cycles,
                                block_launch_cycles,
                                wave_generation_cycles,
                                wave_dispatch_cycles,
                                wave_launch_cycles,
                                warp_switch_cycles,
                                arg_load_cycles);
}

void ExecEngine::SetIssueCycleClassOverrides(const IssueCycleClassOverridesSpec& overrides) {
  impl_->SetIssueCycleClassOverrides(overrides);
}

void ExecEngine::SetIssueCycleLatencyOverrides(
    const IssueCycleLatencyOverridesSpec& overrides) {
  impl_->SetIssueCycleLatencyOverrides(overrides);
}

void ExecEngine::SetIssueCycleOpOverrides(const IssueCycleOpOverridesSpec& overrides) {
  impl_->SetIssueCycleOpOverrides(overrides);
}

void ExecEngine::SetFunctionalExecutionConfig(FunctionalExecutionConfig config) {
  impl_->SetFunctionalExecutionConfig(config);
}

void ExecEngine::SetFunctionalExecutionMode(FunctionalExecutionMode mode) {
  impl_->SetFunctionalExecutionMode(mode);
}

const FunctionalExecutionConfig& ExecEngine::functional_execution_config() const {
  return impl_->functional_execution_config();
}

LaunchResult ExecEngine::LaunchMacaKernel(const MacaLaunchRequest& request) {
  return impl_->LaunchMacaKernel(request);
}

}  // namespace gpu_model
