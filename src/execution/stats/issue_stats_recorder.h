#pragma once

#include <algorithm>
#include <span>

#include "execution/internal/issue_logic/issue_scheduler.h"
#include "execution/stats/program_cycle_stats.h"
#include "execution/stats/program_cycle_tracker.h"
#include "gpu_arch/issue_config/issue_config.h"

namespace gpu_model {

struct InstructionIssueClass {
  ExecutedStepClass step_class = ExecutedStepClass::Other;
  ArchitecturalIssueType issue_type = ArchitecturalIssueType::Special;
};

inline void IncrementIssuedTypeCounter(ProgramCycleStats& stats,
                                       ArchitecturalIssueType issue_type) {
  switch (issue_type) {
    case ArchitecturalIssueType::Branch:
      ++stats.issued_branch;
      return;
    case ArchitecturalIssueType::ScalarAluOrMemory:
      ++stats.issued_scalar_alu_or_memory;
      return;
    case ArchitecturalIssueType::VectorAlu:
      ++stats.issued_vector_alu;
      return;
    case ArchitecturalIssueType::VectorMemory:
      ++stats.issued_vector_memory;
      return;
    case ArchitecturalIssueType::LocalDataShare:
      ++stats.issued_local_data_share;
      return;
    case ArchitecturalIssueType::GlobalDataShareOrExport:
      ++stats.issued_global_data_share_or_export;
      return;
    case ArchitecturalIssueType::Special:
      ++stats.issued_special;
      return;
  }
}

inline void RecordIssueBundle(ProgramCycleStats& stats,
                              std::span<const InstructionIssueClass> selected_classes) {
  if (selected_classes.empty()) {
    return;
  }
  ++stats.issue_bundle_count;
  ++stats.issue_cycles;
  stats.selected_instructions += selected_classes.size();
  stats.sum_bundle_width += selected_classes.size();
  stats.max_bundle_width = std::max<uint64_t>(stats.max_bundle_width, selected_classes.size());
}

inline void RecordIssueSelectionRound(ProgramCycleStats& stats,
                                      uint64_t candidate_count,
                                      uint64_t ready_candidate_count,
                                      uint64_t selected_candidate_count,
                                      uint64_t ready_not_selected_same_wave = 0,
                                      uint64_t ready_not_selected_type_limit = 0,
                                      uint64_t ready_not_selected_group_limit = 0) {
  if (candidate_count == 0) {
    return;
  }
  const uint64_t clamped_ready_candidate_count =
      std::min(ready_candidate_count, candidate_count);
  const uint64_t clamped_selected_candidate_count =
      std::min({selected_candidate_count, ready_candidate_count, candidate_count});
  ++stats.issue_selection_rounds;
  if (clamped_ready_candidate_count > 0) {
    ++stats.issue_ready_selection_rounds;
  }
  if (clamped_selected_candidate_count > 0) {
    ++stats.issue_selected_selection_rounds;
  }
  stats.issue_candidate_count += candidate_count;
  stats.issue_ready_candidate_count += clamped_ready_candidate_count;
  stats.issue_selected_candidate_count += clamped_selected_candidate_count;
  stats.max_issue_candidates_per_selection_round =
      std::max(stats.max_issue_candidates_per_selection_round, candidate_count);
  stats.max_ready_candidates_per_selection_round =
      std::max(stats.max_ready_candidates_per_selection_round,
               clamped_ready_candidate_count);
  stats.max_selected_candidates_per_selection_round =
      std::max(stats.max_selected_candidates_per_selection_round,
               clamped_selected_candidate_count);
  stats.issue_ready_not_selected_same_wave += ready_not_selected_same_wave;
  stats.issue_ready_not_selected_type_limit += ready_not_selected_type_limit;
  stats.issue_ready_not_selected_group_limit += ready_not_selected_group_limit;
}

inline void IncrementIssueBlockedReasonCounter(ProgramCycleStats& stats,
                                               IssueBlockedReason reason) {
  switch (reason) {
    case IssueBlockedReason::None:
      return;
    case IssueBlockedReason::NotYetEligible:
      ++stats.issue_blocked_not_yet_eligible;
      return;
    case IssueBlockedReason::WaveWaiting:
      ++stats.issue_blocked_wave_waiting;
      return;
    case IssueBlockedReason::NoValidInstruction:
      ++stats.issue_blocked_no_valid_instruction;
      return;
    case IssueBlockedReason::BundleConflict:
      ++stats.issue_blocked_bundle_conflict;
      return;
    case IssueBlockedReason::SwitchPenalty:
      ++stats.issue_blocked_switch_penalty;
      return;
  }
}

inline void RecordIssueSelectionRound(
    ProgramCycleStats& stats,
    std::span<const IssueSchedulerCandidate> candidates,
    uint64_t selected_candidate_count) {
  uint64_t ready_candidate_count = 0;
  for (const auto& candidate : candidates) {
    if (candidate.ready) {
      ++ready_candidate_count;
      continue;
    }
    IncrementIssueBlockedReasonCounter(stats, candidate.blocked_reason);
  }
  RecordIssueSelectionRound(stats,
                            candidates.size(),
                            ready_candidate_count,
                            selected_candidate_count);
}

inline void RecordIssueSelectionRound(
    ProgramCycleStats& stats,
    std::span<const IssueSchedulerCandidate> candidates,
    const IssueSchedulerResult& result) {
  RecordIssueSelectionRound(stats, candidates, result.selected_candidate_indices.size());
  stats.issue_ready_not_selected_same_wave += result.ready_not_selected_same_wave;
  stats.issue_ready_not_selected_type_limit += result.ready_not_selected_type_limit;
  stats.issue_ready_not_selected_group_limit += result.ready_not_selected_group_limit;
}

inline void RecordIssuedInstruction(ProgramCycleStats& stats,
                                    const InstructionIssueClass& issue_class) {
  ++stats.issued_instructions;
  IncrementIssuedTypeCounter(stats, issue_class.issue_type);
}

inline void RecordExecutedInstruction(ProgramCycleStats& stats) {
  ++stats.executed_instructions;
  ++stats.instructions_executed;
}

inline ArchitecturalIssueType IssueTypeForExecutedStepClass(ExecutedStepClass step_class) {
  switch (step_class) {
    case ExecutedStepClass::ScalarAlu:
    case ExecutedStepClass::ScalarMem:
      return ArchitecturalIssueType::ScalarAluOrMemory;
    case ExecutedStepClass::VectorAlu:
    case ExecutedStepClass::Tensor:
      return ArchitecturalIssueType::VectorAlu;
    case ExecutedStepClass::VectorMem:
      return ArchitecturalIssueType::VectorMemory;
    case ExecutedStepClass::Branch:
      return ArchitecturalIssueType::Branch;
    case ExecutedStepClass::Sync:
    case ExecutedStepClass::Other:
      return ArchitecturalIssueType::Special;
  }
  return ArchitecturalIssueType::Special;
}

}  // namespace gpu_model
