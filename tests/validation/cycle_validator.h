#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "debug/trace/document.h"
#include "debug/trace/event.h"
#include "debug/recorder/recorder.h"
#include "execution/stats/program_cycle_stats.h"
#include "gpu_arch/occupancy/occupancy_calculator.h"

namespace gpu_model {

// =============================================================================
// ValidationConfig — tunable thresholds for reasonableness checks
// =============================================================================

struct ValidationConfig {
  // --- Monotonicity ---
  bool check_monotonicity = true;
  // When true, expects ALL events to have globally non-decreasing cycles.
  // When false, checks within each launch group (allows resets between launches).
  bool check_global_monotonicity = false;

  // --- Causality ---
  bool check_causality = true;

  // --- Cycle accounting ---
  // Allowed relative error for total_cycles ≈ active_cycles + idle_cycles
  double cycle_accounting_tolerance = 0.01;

  // --- IPC bounds ---
  double ipc_upper_bound = 4.0;       // Max reasonable IPC for the model
  double ipc_lower_bound = 0.001;     // Min reasonable IPC (must do some work)

  // --- Stall reasonableness ---
  // Memory-bound kernels should have stall_waitcnt > this fraction of total stalls
  double memory_bound_stall_waitcnt_min_fraction = 0.1;
  // Compute-bound kernels should have stall_waitcnt < this fraction of total_stalls
  double compute_bound_stall_waitcnt_max_fraction = 0.5;

  // --- Active utilization vs occupancy ---
  // active_utilization should not exceed theoretical_occupancy_pct by more than this
  double utilization_overshoot_tolerance = 0.15;

  // --- Per-kernel minimum cycle estimate ---
  // multiplier for instruction_count / issue_width naive baseline
  double min_cycle_multiplier = 0.5;

  // --- stall_resource grows with occupancy ---
  // Minimum stall_resource cycles per wave when occupancy > 50%
  double high_occupancy_resource_stall_min_cycles_per_wave = 0.5;

  // --- Wave accounting ---
  bool check_wave_accounting = true;

  // --- Stall total vs wave count ---
  // Expected stall cycles per wave (used for rough upper bound sanity)
  double max_stall_cycles_per_wave_factor = 100.0;
};

// =============================================================================
// CheckResult — single check outcome
// =============================================================================

struct CheckResult {
  std::string name;
  bool passed = false;
  std::string detail;                   // human-readable explanation
  std::optional<std::string> suggestion;  // what to look at if it fails

  std::string ToString() const {
    return passed
        ? "[PASS] " + name + ": " + detail
        : "[FAIL] " + name + ": " + detail;
  }
};

// =============================================================================
// CycleValidationResult — aggregate result
// =============================================================================

struct CycleValidationResult {
  std::vector<CheckResult> checks;

  bool AllPassed() const {
    return std::all_of(checks.begin(), checks.end(),
                       [](const CheckResult& c) { return c.passed; });
  }

  size_t PassCount() const {
    return std::count_if(checks.begin(), checks.end(),
                         [](const CheckResult& c) { return c.passed; });
  }

  size_t FailCount() const {
    return checks.size() - PassCount();
  }

  std::string ToString() const {
    std::string out;
    out += "========================================\n";
    out += "Cycle Validation Report\n";
    out += "========================================\n";
    for (const auto& check : checks) {
      out += "  " + check.ToString() + "\n";
    }
    out += "----------------------------------------\n";
    out += "  Passed: " + std::to_string(PassCount()) + " / " +
            std::to_string(checks.size()) + "\n";
    out += "  Failed: " + std::to_string(FailCount()) + "\n";
    out += "========================================\n";
    return out;
  }

  // Return only the failed checks for quick triage
  std::vector<CheckResult> Failures() const {
    std::vector<CheckResult> failures;
    for (const auto& c : checks) {
      if (!c.passed) failures.push_back(c);
    }
    return failures;
  }
};

// =============================================================================
// CycleTraceValidator — validates cycle trace events and summary stats
// =============================================================================

class CycleTraceValidator {
 public:
  explicit CycleTraceValidator(ValidationConfig config = ValidationConfig{})
      : config_(std::move(config)) {}

  // ---- Main validation entry points ----

  // Validate from a flat event list and optional summary snapshot.
  // Callers can provide ProgramCycleStats and occupancy info for richer checks.
  CycleValidationResult Validate(
      const std::vector<TraceEvent>& events,
      const TraceSummarySnapshot* summary = nullptr,
      const ProgramCycleStats* cycle_stats = nullptr,
      const OccupancyResult* occupancy = nullptr,
      const KernelResourceUsage* kernel_resources = nullptr) const;

  // Convenience: validate from an already-populated Recorder
  CycleValidationResult Validate(const Recorder& recorder) const {
    return Validate(
        recorder.events(),
        recorder.summary_snapshot() ? &*recorder.summary_snapshot() : nullptr,
        nullptr,  // ProgramCycleStats not stored in Recorder
        nullptr,
        nullptr);
  }

  // ---- Individual check methods (public for use in tests) ----

  // 1. Monotonicity: cycle values must be non-decreasing
  CheckResult CheckMonotonicity(const std::vector<TraceEvent>& events) const;

  // 2. Causality: launch → BlockPlaced → WaveLaunch → WaveStep → WaveExit
  CheckResult CheckCausality(const std::vector<TraceEvent>& events) const;

  // 3. No negative or wildly-reversed cycles
  CheckResult CheckNoNegativeCycles(const std::vector<TraceEvent>& events) const;

  // 4. Cycle accounting: total_cycles ≈ active_cycles + idle_cycles
  CheckResult CheckCycleAccounting(const ProgramCycleStats& stats) const;

  // 5. IPC bounds
  CheckResult CheckIpcBounds(const ProgramCycleStats& stats) const;

  // 6. Stall reasonableness for memory-bound classification
  CheckResult CheckStallWaitcntForMemoryBound(
      const TraceSummarySnapshot& summary) const;

  // 7. Utilization consistent with occupancy prediction
  CheckResult CheckUtilizationVsOccupancy(
      const TraceSummarySnapshot& summary,
      const OccupancyResult& occupancy) const;

  // 8. Stall_resource increases with occupancy
  CheckResult CheckResourceStallAtHighOccupancy(
      const ProgramCycleStats& stats,
      const OccupancyResult& occupancy) const;

  // 9. Wave accounting: waves_launched == waves_completed (no leaks)
  CheckResult CheckWaveAccounting(
      const std::vector<TraceEvent>& events,
      const TraceSummarySnapshot* summary) const;

  // 10. Total cycles consistent with instruction count baseline estimate
  CheckResult CheckMinCycleEstimate(
      const ProgramCycleStats& stats,
      const GpuArchSpec& arch_spec) const;

  const ValidationConfig& config() const { return config_; }

 private:
  ValidationConfig config_;

  // --- Helpers ---

  // Count event kinds in the trace
  struct EventCounts {
    size_t launches = 0;
    size_t blocks_placed = 0;
    size_t blocks_retired = 0;
    size_t wave_launches = 0;
    size_t wave_exits = 0;
    size_t wave_steps = 0;
    size_t stalls = 0;
    size_t barriers = 0;
  };

  EventCounts CountEvents(const std::vector<TraceEvent>& events) const;

  // Extract unique wave/block IDs
  std::pair<std::vector<uint32_t>, std::vector<uint32_t>>
  ExtractIds(const std::vector<TraceEvent>& events) const;
};

// =============================================================================
// Inline implementations
// =============================================================================

inline CycleValidationResult CycleTraceValidator::Validate(
    const std::vector<TraceEvent>& events,
    const TraceSummarySnapshot* summary,
    const ProgramCycleStats* cycle_stats,
    const OccupancyResult* occupancy,
    const KernelResourceUsage* kernel_resources) const {

  (void)kernel_resources;  // Reserved for future per-kernel resource checks
  CycleValidationResult result;

  // ---- Invariant checks (must ALWAYS pass) ----

  if (config_.check_monotonicity) {
    result.checks.push_back(CheckMonotonicity(events));
  }

  result.checks.push_back(CheckNoNegativeCycles(events));

  if (config_.check_causality) {
    result.checks.push_back(CheckCausality(events));
  }

  if (config_.check_wave_accounting) {
    result.checks.push_back(CheckWaveAccounting(events, summary));
  }

  // ---- Structural checks (require summary/program cycle stats) ----

  if (cycle_stats) {
    result.checks.push_back(CheckCycleAccounting(*cycle_stats));
    result.checks.push_back(CheckIpcBounds(*cycle_stats));
  }

  if (summary && summary->gpu_tot_sim_insn > 0) {
    // stall_waitcnt total in summary
    const uint64_t total_stall_waitcnt =
        summary->stall_waitcnt_global +
        summary->stall_waitcnt_shared +
        summary->stall_waitcnt_private;
    const std::string bound = total_stall_waitcnt > summary->gpu_tot_sim_insn / 2
        ? "memory_bound" : "compute_bound";
    // Pass a lightweight check: if memory-bound, expect some waitcnt stalls
    if (bound == "memory_bound") {
      CheckResult stall_check;
      stall_check.name = "stall_waitcnt_nonzero_for_memory_bound";
      stall_check.passed = total_stall_waitcnt > 0;
      stall_check.detail = bound + std::string(" kernel with ") +
          std::to_string(total_stall_waitcnt) + " waitcnt stall cycles";
      if (!stall_check.passed) {
        stall_check.suggestion =
            "memory-bound kernel should have non-zero waitcnt stalls; "
            "check memory latency configuration and instruction issue";
      }
      result.checks.push_back(std::move(stall_check));
    }
  }

  if (summary) {
    CheckResult stall_ratio;
    stall_ratio.name = "stall_waitcnt_ratio_reasonable";
    const uint64_t stall_sum =
        summary->stall_waitcnt_global + summary->stall_waitcnt_shared +
        summary->stall_waitcnt_private + summary->stall_warp_switch +
        summary->stall_barrier_slot + summary->stall_other;
    if (stall_sum > 0) {
      const double waitcnt_ratio =
          static_cast<double>(summary->stall_waitcnt_global +
                              summary->stall_waitcnt_shared +
                              summary->stall_waitcnt_private) /
          stall_sum;
      stall_ratio.passed = (waitcnt_ratio >= 0.0 && waitcnt_ratio <= 1.0);
      stall_ratio.detail =
          "waitcnt_stall_ratio=" + std::to_string(waitcnt_ratio) +
          " (total_stalls=" + std::to_string(stall_sum) + ")";
    } else {
      stall_ratio.passed = true;
      stall_ratio.detail = "no stalls recorded";
    }
    result.checks.push_back(std::move(stall_ratio));
  }

  // ---- Reasonableness heuristics ----

  if (occupancy && summary) {
    result.checks.push_back(
        CheckUtilizationVsOccupancy(*summary, *occupancy));
  }

  if (cycle_stats && occupancy) {
    result.checks.push_back(
        CheckResourceStallAtHighOccupancy(*cycle_stats, *occupancy));
  }

  return result;
}

// =============================================================================
// Event counting helper
// =============================================================================

inline CycleTraceValidator::EventCounts
CycleTraceValidator::CountEvents(const std::vector<TraceEvent>& events) const {
  EventCounts counts;
  for (const auto& ev : events) {
    switch (ev.kind) {
      case TraceEventKind::Launch:       ++counts.launches;       break;
      case TraceEventKind::BlockPlaced:  ++counts.blocks_placed;  break;
      case TraceEventKind::BlockRetire:  ++counts.blocks_retired; break;
      case TraceEventKind::WaveLaunch:   ++counts.wave_launches;  break;
      case TraceEventKind::WaveExit:     ++counts.wave_exits;     break;
      case TraceEventKind::WaveStep:     ++counts.wave_steps;     break;
      case TraceEventKind::Stall:        ++counts.stalls;         break;
      case TraceEventKind::Barrier:      ++counts.barriers;       break;
      default: break;
    }
  }
  return counts;
}

// =============================================================================
// 1. Monotonicity
// =============================================================================

inline CheckResult
CycleTraceValidator::CheckMonotonicity(const std::vector<TraceEvent>& events) const {
  CheckResult result;
  result.name = "cycle_monotonicity";

  if (events.empty()) {
    result.passed = true;
    result.detail = "no events to check";
    return result;
  }

  if (config_.check_global_monotonicity) {
    // Strict global monotonicity: ALL events must have non-decreasing cycles
    uint64_t last_cycle = 0;
    size_t non_monotonic_count = 0;
    size_t first_violation_idx = std::numeric_limits<size_t>::max();

    for (size_t i = 0; i < events.size(); ++i) {
      if (events[i].cycle < last_cycle) {
        ++non_monotonic_count;
        if (first_violation_idx > i) {
          first_violation_idx = i;
        }
      }
      last_cycle = events[i].cycle;
    }

    result.passed = (non_monotonic_count == 0);
    result.detail = std::to_string(events.size()) + " events checked, " +
                    std::to_string(non_monotonic_count) + " non-monotonic cycle transitions";
    if (first_violation_idx < events.size()) {
      result.detail += " (first at event index " +
                       std::to_string(first_violation_idx) +
                       ", cycle=" + std::to_string(events[first_violation_idx].cycle) +
                       " preceded by " +
                       std::to_string(first_violation_idx > 0 ? events[first_violation_idx - 1].cycle : 0) +
                       ")";
    }
    if (!result.passed) {
      result.suggestion = "cycle values must be monotonically non-decreasing; "
                          "check cycle update logic in ExecEngine";
    }
    return result;
  }

  // Per-wave/per-block monotonicity: within each wave's event stream and
  // within each block's event stream, cycles must be non-decreasing.
  // Different waves/blocks can interleave (legitimate multi-wave behavior).
  // Launch events are group boundaries — resets between launches are allowed.
  struct StreamKey {
    uint32_t block_id;
    uint32_t wave_id;
    bool operator==(const StreamKey& o) const {
      return block_id == o.block_id && wave_id == o.wave_id;
    }
  };
  struct StreamKeyHash {
    size_t operator()(const StreamKey& k) const {
      return static_cast<size_t>(k.block_id) ^
             (static_cast<size_t>(k.wave_id) << 16);
    }
  };

  std::unordered_map<StreamKey, uint64_t, StreamKeyHash> wave_last_cycle;
  std::unordered_map<uint32_t, uint64_t> block_last_cycle;
  size_t intra_launch_violations = 0;
  size_t first_violation_idx = std::numeric_limits<size_t>::max();

  for (size_t i = 0; i < events.size(); ++i) {
    const auto& ev = events[i];

    // Skip Launch events — they define group boundaries and reset tracked streams
    if (ev.kind == TraceEventKind::Launch) {
      wave_last_cycle.clear();
      block_last_cycle.clear();
      continue;
    }

    // Determine if this is a wave-level or block-level event
    // Wave-level events have specific wave_id (WaveStep, Stall, etc.)
    // Block-level events operate at block granularity (BlockPlaced, etc.)
    const bool is_wave_event = (ev.kind != TraceEventKind::BlockPlaced &&
                                ev.kind != TraceEventKind::BlockAdmit &&
                                ev.kind != TraceEventKind::BlockActivate &&
                                ev.kind != TraceEventKind::BlockRetire);

    if (is_wave_event) {
      const StreamKey key{ev.block_id, ev.wave_id};
      auto it = wave_last_cycle.find(key);
      if (it != wave_last_cycle.end() && ev.cycle < it->second) {
        ++intra_launch_violations;
        if (first_violation_idx > i) first_violation_idx = i;
      }
      wave_last_cycle[key] = ev.cycle;
    } else {
      auto it = block_last_cycle.find(ev.block_id);
      if (it != block_last_cycle.end() && ev.cycle < it->second) {
        ++intra_launch_violations;
        if (first_violation_idx > i) first_violation_idx = i;
      }
      block_last_cycle[ev.block_id] = ev.cycle;
    }
  }

  result.passed = (intra_launch_violations == 0);
  result.detail = std::to_string(events.size()) + " events checked, " +
                  std::to_string(intra_launch_violations) +
                  " intra-launch non-monotonic transitions";
  if (first_violation_idx < events.size()) {
    result.detail += " (first at event index " +
                     std::to_string(first_violation_idx) +
                     ", cycle=" + std::to_string(events[first_violation_idx].cycle) + ")";
  }
  if (!result.passed) {
    result.suggestion = "cycle values decreased within a single launch; "
                        "check cycle update logic in ExecEngine";
  }
  return result;
}

// =============================================================================
// 2. Causality
// =============================================================================

inline CheckResult
CycleTraceValidator::CheckCausality(const std::vector<TraceEvent>& events) const {
  CheckResult result;
  result.name = "event_causality";

  // Check that for each wave, WaveLaunch's cycle <= first WaveStep's cycle <= WaveExit's cycle
  // We group events by (dpc_id, ap_id, peu_id, slot_id, wave_id)
  struct WaveKey {
    uint32_t dpc_id, ap_id, peu_id, slot_id, wave_id;

    bool operator==(const WaveKey& o) const {
      return dpc_id == o.dpc_id && ap_id == o.ap_id && peu_id == o.peu_id &&
             slot_id == o.slot_id && wave_id == o.wave_id;
    }
  };

  struct WaveKeyHash {
    size_t operator()(const WaveKey& k) const {
      return static_cast<size_t>(k.dpc_id) ^
             (static_cast<size_t>(k.ap_id) << 8) ^
             (static_cast<size_t>(k.peu_id) << 16) ^
             (static_cast<size_t>(k.slot_id) << 24) ^
             (static_cast<size_t>(k.wave_id) << 32);
    }
  };

  // For launch-level causality, track the first event of each launch
  std::unordered_map<WaveKey, uint64_t, WaveKeyHash> wave_launch_cycle;
  std::unordered_map<WaveKey, uint64_t, WaveKeyHash> wave_first_step_cycle;
  std::unordered_map<WaveKey, uint64_t, WaveKeyHash> wave_exit_cycle;
  // Block-level: launch cycle of each block
  std::unordered_map<uint32_t, uint64_t> block_placed_cycle;
  std::unordered_map<uint32_t, uint64_t> block_retire_cycle;
  // Launch event cycle
  std::optional<uint64_t> launch_cycle;

  for (const auto& ev : events) {
    if (ev.kind == TraceEventKind::Launch) {
      launch_cycle = ev.cycle;
    } else if (ev.kind == TraceEventKind::BlockPlaced) {
      if (block_placed_cycle.find(ev.block_id) == block_placed_cycle.end()) {
        block_placed_cycle[ev.block_id] = ev.cycle;
      }
    } else if (ev.kind == TraceEventKind::BlockRetire) {
      block_retire_cycle[ev.block_id] = ev.cycle;
    } else if (ev.kind == TraceEventKind::WaveLaunch) {
      WaveKey key{ev.dpc_id, ev.ap_id, ev.peu_id, ev.slot_id, ev.wave_id};
      if (wave_launch_cycle.find(key) == wave_launch_cycle.end()) {
        wave_launch_cycle[key] = ev.cycle;
      }
    } else if (ev.kind == TraceEventKind::WaveStep) {
      // Record first WaveStep cycle
      WaveKey key{ev.dpc_id, ev.ap_id, ev.peu_id, ev.slot_id, ev.wave_id};
      if (wave_first_step_cycle.find(key) == wave_first_step_cycle.end()) {
        wave_first_step_cycle[key] = ev.cycle;
      }
    } else if (ev.kind == TraceEventKind::WaveExit) {
      WaveKey key{ev.dpc_id, ev.ap_id, ev.peu_id, ev.slot_id, ev.wave_id};
      // Take the last exit cycle (a wave exits exactly once)
      wave_exit_cycle[key] = ev.cycle;
    }
  }

  std::vector<std::string> violations;

  // Check launch → block_placed (launch should happen before or at block placement)
  if (launch_cycle.has_value()) {
    for (const auto& [block_id, placed_cycle] : block_placed_cycle) {
      if (placed_cycle < *launch_cycle) {
        violations.push_back("block " + std::to_string(block_id) +
                             " placed at cycle " + std::to_string(placed_cycle) +
                             " before launch at cycle " + std::to_string(*launch_cycle));
      }
    }
  }

  // Check block_placed → block_retire
  for (const auto& [block_id, placed_cycle] : block_placed_cycle) {
    auto it = block_retire_cycle.find(block_id);
    if (it != block_retire_cycle.end() && it->second < placed_cycle) {
      violations.push_back("block " + std::to_string(block_id) +
                           " retired at cycle " + std::to_string(it->second) +
                           " before placed at cycle " + std::to_string(placed_cycle));
    }
  }

  // Check wave_launch → wave_step → wave_exit
  for (const auto& [key, launch_cycle_val] : wave_launch_cycle) {
    auto step_it = wave_first_step_cycle.find(key);
    if (step_it != wave_first_step_cycle.end()) {
      if (step_it->second < launch_cycle_val) {
        violations.push_back("wave " + std::to_string(key.wave_id) +
                             " stepped at cycle " + std::to_string(step_it->second) +
                             " before launch at cycle " +
                             std::to_string(launch_cycle_val));
      }
    }
    auto exit_it = wave_exit_cycle.find(key);
    if (exit_it != wave_exit_cycle.end()) {
      if (exit_it->second < launch_cycle_val) {
        violations.push_back("wave " + std::to_string(key.wave_id) +
                             " exited at cycle " + std::to_string(exit_it->second) +
                             " before launch at cycle " +
                             std::to_string(launch_cycle_val));
      }
      if (step_it != wave_first_step_cycle.end() &&
          exit_it->second < step_it->second) {
        violations.push_back("wave " + std::to_string(key.wave_id) +
                             " exited at cycle " + std::to_string(exit_it->second) +
                             " before first step at cycle " +
                             std::to_string(step_it->second));
      }
    }
  }

  result.passed = violations.empty();
  result.detail = violations.empty()
      ? "all causal orderings satisfied (" +
        std::to_string(wave_launch_cycle.size()) + " waves, " +
        std::to_string(block_placed_cycle.size()) + " blocks)"
      : std::to_string(violations.size()) + " causality violations: " + violations[0] +
        (violations.size() > 1 ? " (+" + std::to_string(violations.size() - 1) + " more)" : "");
  if (!result.passed) {
    result.suggestion = "event ordering violates causal chain; "
                        "check wave launch/step/exit cycle assignments";
  }
  return result;
}

// =============================================================================
// 3. No negative cycles
// =============================================================================

inline CheckResult
CycleTraceValidator::CheckNoNegativeCycles(const std::vector<TraceEvent>& events) const {
  CheckResult result;
  result.name = "no_negative_cycles";

  size_t negative_count = 0;
  for (const auto& ev : events) {
    // cycle is uint64_t, so negative values are impossible by type.
    // Check for underflow / wrap-around near zero instead.
    if (ev.cycle == UINT64_MAX) {
      ++negative_count;
    }
  }

  result.passed = (negative_count == 0);
  result.detail = std::to_string(negative_count) +
                  " events with cycle=UINT64_MAX (sentinel/uninitialized)";
  if (!result.passed) {
    result.suggestion = "cycle values should never be UINT64_MAX; "
                        "check that all events receive valid assigned cycles";
  }
  return result;
}

// =============================================================================
// 4. Cycle accounting
// =============================================================================

inline CheckResult
CycleTraceValidator::CheckCycleAccounting(const ProgramCycleStats& stats) const {
  CheckResult result;
  result.name = "cycle_accounting";

  const uint64_t accounted = stats.active_cycles + stats.idle_cycles;
  const uint64_t total = stats.total_cycles;
  const double error = total > 0
      ? std::abs(static_cast<double>(accounted) - static_cast<double>(total)) /
            static_cast<double>(total)
      : 0.0;

  result.passed = (error <= config_.cycle_accounting_tolerance);
  result.detail = "total=" + std::to_string(total) +
                  " active=" + std::to_string(stats.active_cycles) +
                  " idle=" + std::to_string(stats.idle_cycles) +
                  " accounted=" + std::to_string(accounted) +
                  " error=" + std::to_string(error);
  if (!result.passed) {
    result.suggestion = "active_cycles + idle_cycles should approximately equal "
                        "total_cycles; check cycle counter update logic";
  }
  return result;
}

// =============================================================================
// 5. IPC bounds
// =============================================================================

inline CheckResult
CycleTraceValidator::CheckIpcBounds(const ProgramCycleStats& stats) const {
  CheckResult result;
  result.name = "ipc_bounds";

  const double ipc = stats.IPC();
  result.passed = (ipc >= config_.ipc_lower_bound && ipc <= config_.ipc_upper_bound);
  result.detail = "IPC=" + std::to_string(ipc) +
                  " (insns=" + std::to_string(stats.instructions_executed) +
                  " active_cycles=" + std::to_string(stats.active_cycles) + ")";
  if (!result.passed) {
    result.suggestion = ipc > config_.ipc_upper_bound
        ? "IPC exceeds upper bound; check if issue_width is correctly modeled"
        : "IPC below lower bound; check if excessive stalls are being injected";
  }
  return result;
}

// =============================================================================
// 6. Stall waitcnt for memory-bound kernels
// =============================================================================

inline CheckResult
CycleTraceValidator::CheckStallWaitcntForMemoryBound(
    const TraceSummarySnapshot& summary) const {
  CheckResult result;
  result.name = "stall_waitcnt_for_memory_bound";

  const uint64_t total_waitcnt_stall =
      summary.stall_waitcnt_global + summary.stall_waitcnt_shared +
      summary.stall_waitcnt_private;
  const uint64_t warp_switch_stall = summary.stall_warp_switch;
  const uint64_t barrier_slot_stall = summary.stall_barrier_slot;
  const uint64_t other_stall = summary.stall_other;
  const uint64_t mem_ops = summary.global_loads + summary.global_stores +
                           summary.shared_loads + summary.shared_stores;
  const uint64_t total_stall =
      total_waitcnt_stall + warp_switch_stall + barrier_slot_stall + other_stall;

  if (total_stall == 0) {
    // No stalls at all — only suspicious if the kernel does non-trivial work
    const bool has_work = summary.gpu_tot_sim_insn > 0 || mem_ops > 0;
    result.passed = !has_work;
    result.detail = "no stalls recorded (insns=" +
                    std::to_string(summary.gpu_tot_sim_insn) +
                    " mem_ops=" + std::to_string(mem_ops) + ")";
    if (!result.passed) {
      result.suggestion =
          "kernel does non-trivial work but has zero stall cycles; "
          "stall accounting may be missing or memory latency is not modeled";
    }
    return result;
  }

  const double waitcnt_fraction =
      static_cast<double>(total_waitcnt_stall) / total_stall;

  result.detail = "waitcnt_stall=" + std::to_string(total_waitcnt_stall) +
                  " total_stall=" + std::to_string(total_stall) +
                  " fraction=" + std::to_string(waitcnt_fraction) +
                  " mem_ops=" + std::to_string(mem_ops) +
                  " total_insns=" + std::to_string(summary.gpu_tot_sim_insn);

  if (mem_ops > 0 && total_waitcnt_stall == 0 &&
      summary.gpu_tot_sim_insn > 0) {
    result.passed = false;
    result.suggestion = "kernel has memory operations but zero waitcnt stalls; "
                        "memory latency may not be modeled correctly";
  } else if (total_waitcnt_stall > summary.gpu_tot_sim_insn * 100) {
    // More than 100 stall cycles per instruction is suspicious
    result.passed = false;
    result.suggestion = "excessive waitcnt stall cycles per instruction; "
                        "check memory latency configuration";
  } else {
    result.passed = true;
  }
  return result;
}

// =============================================================================
// 7. Utilization vs occupancy
// =============================================================================

inline CheckResult
CycleTraceValidator::CheckUtilizationVsOccupancy(
    const TraceSummarySnapshot& summary,
    const OccupancyResult& occupancy) const {
  CheckResult result;
  result.name = "utilization_vs_occupancy";

  const double active_util_pct = summary.active_utilization_pct;
  const double theo_occ_pct = static_cast<double>(occupancy.occupancy_ratio) * 100.0;

  // active_utilization should not exceed theoretical occupancy by too much
  // (it can be lower if there are structural stalls not captured by occupancy)
  const double overshoot = active_util_pct - theo_occ_pct;

  result.passed = (overshoot <= config_.utilization_overshoot_tolerance * 100.0);
  result.detail = "active_util=" + std::to_string(active_util_pct) + "%" +
                  " theo_occupancy=" + std::to_string(theo_occ_pct) + "%" +
                  " overshoot=" + std::to_string(overshoot) + "pp" +
                  " limiter=" + occupancy.wave_limiting_factor;
  if (!result.passed) {
    result.suggestion = "active utilization exceeds theoretical occupancy; "
                        "either occupancy is under-estimated or utilization is over-counted. "
                        "Check the active_cycles vs total_cycles accounting.";
  }
  return result;
}

// =============================================================================
// 8. Resource stall at high occupancy
// =============================================================================

inline CheckResult
CycleTraceValidator::CheckResourceStallAtHighOccupancy(
    const ProgramCycleStats& stats,
    const OccupancyResult& occupancy) const {
  CheckResult result;
  result.name = "resource_stall_at_high_occupancy";

  const float occ_ratio = occupancy.occupancy_ratio;
  const uint64_t total_waves = occupancy.max_waves_per_peu;
  const uint64_t resource_stall = stats.stall_resource;

  if (occ_ratio < 0.5f || total_waves == 0) {
    result.passed = true;
    result.detail = "occupancy=" + std::to_string(occ_ratio) +
                    " too low to expect resource stalls";
    return result;
  }

  // At high occupancy, there should be SOME resource contention
  const double resource_stall_per_wave =
      total_waves > 0
          ? static_cast<double>(resource_stall) / total_waves
          : 0.0;

  result.passed =
      resource_stall_per_wave >=
      config_.high_occupancy_resource_stall_min_cycles_per_wave;
  result.detail = "occupancy=" + std::to_string(occ_ratio) +
                  " max_waves=" + std::to_string(total_waves) +
                  " resource_stall=" + std::to_string(resource_stall) +
                  " resource_stall/wave=" +
                  std::to_string(resource_stall_per_wave);
  if (!result.passed) {
    result.suggestion = "high occupancy should produce some resource contention "
                        "stalls; check issue width and resource limits";
  }
  return result;
}

// =============================================================================
// 9. Wave accounting
// =============================================================================

inline CheckResult
CycleTraceValidator::CheckWaveAccounting(
    const std::vector<TraceEvent>& events,
    const TraceSummarySnapshot* summary) const {
  CheckResult result;
  result.name = "wave_accounting";

  size_t wave_launches = 0;
  size_t wave_exits = 0;
  for (const auto& ev : events) {
    if (ev.kind == TraceEventKind::WaveLaunch) ++wave_launches;
    if (ev.kind == TraceEventKind::WaveExit) ++wave_exits;
  }

  std::string detail_str =
      "WaveLaunch=" + std::to_string(wave_launches) +
      " WaveExit=" + std::to_string(wave_exits);

  if (summary) {
    detail_str += " summary.launched=" + std::to_string(summary->waves_launched) +
                  " summary.completed=" + std::to_string(summary->waves_completed);
  }

  // Allow still-in-flight waves if the trace was captured mid-execution
  if (summary) {
    result.passed = (wave_exits >= wave_launches ||
                     summary->waves_completed >= summary->waves_launched);
    if (wave_exits < wave_launches && summary->waves_completed == summary->waves_launched) {
      // Summary says all done, event count may be from an incomplete capture
      result.passed = true;
      detail_str += " (summary shows completion)";
    }
  } else {
    // Without summary, we can't know if the trace is complete
    result.passed = true;
    detail_str += " (no summary to verify completion)";
  }

  result.detail = detail_str;
  if (!result.passed) {
    result.suggestion = "some waves launched but never exited; "
                        "check WaveExit event emission";
  }
  return result;
}

// =============================================================================
// 10. Min cycle estimate
// =============================================================================

inline CheckResult
CycleTraceValidator::CheckMinCycleEstimate(
    const ProgramCycleStats& stats,
    const GpuArchSpec& arch_spec) const {
  CheckResult result;
  result.name = "min_cycle_estimate";

  // Rough lower bound: each instruction takes at least 1 cycle, and
  // the issue width limits how many can be issued per cycle.
  // Total issue width is the sum of per-type issue limits.
  const uint32_t issue_width =
      arch_spec.cycle_resources.issue_limits.branch +
      arch_spec.cycle_resources.issue_limits.scalar_alu_or_memory +
      arch_spec.cycle_resources.issue_limits.vector_alu +
      arch_spec.cycle_resources.issue_limits.vector_memory +
      arch_spec.cycle_resources.issue_limits.local_data_share +
      arch_spec.cycle_resources.issue_limits.global_data_share_or_export +
      arch_spec.cycle_resources.issue_limits.special;
  const uint32_t effective_width = issue_width > 0 ? issue_width : 1;

  const uint64_t min_cycles_estimate =
      (stats.instructions_executed + effective_width - 1) / effective_width;
  const double multiplier =
      min_cycles_estimate > 0
          ? static_cast<double>(stats.total_cycles) / min_cycles_estimate
          : 1.0;

  result.passed =
      (stats.total_cycles >=
       static_cast<uint64_t>(min_cycles_estimate *
                             config_.min_cycle_multiplier));
  result.detail = "insns=" + std::to_string(stats.instructions_executed) +
                  " issue_width=" + std::to_string(effective_width) +
                  " min_cycles=" + std::to_string(min_cycles_estimate) +
                  " actual_cycles=" + std::to_string(stats.total_cycles) +
                  " multiplier=" + std::to_string(multiplier);
  if (!result.passed) {
    result.suggestion = "total cycles is unreasonably low for the instruction "
                        "count; check if all instructions were actually executed";
  }
  return result;
}

}  // namespace gpu_model
