#include <gtest/gtest.h>

#include "execution/internal/issue_logic/issue_scheduler.h"
#include "execution/stats/issue_stats_recorder.h"

namespace gpu_model {
namespace {

TEST(IssueSchedulerTest, AllowsAtMostOnePerIssueTypeByDefault) {
  const std::vector<IssueSchedulerCandidate> candidates{
      {.candidate_index = 0,
       .wave_id = 0,
       .issue_type = ArchitecturalIssueType::VectorAlu,
       .ready = true},
      {.candidate_index = 1,
       .wave_id = 1,
       .issue_type = ArchitecturalIssueType::VectorAlu,
       .ready = true},
      {.candidate_index = 2,
       .wave_id = 2,
       .issue_type = ArchitecturalIssueType::ScalarAluOrMemory,
       .ready = true},
  };

  const auto result = IssueScheduler::SelectIssueBundle(candidates, 0);
  ASSERT_EQ(result.selected_candidate_indices.size(), 2u);
  EXPECT_EQ(result.selected_candidate_indices[0], 0u);
  EXPECT_EQ(result.selected_candidate_indices[1], 2u);
}

TEST(IssueSchedulerTest, AllowsAtMostOneInstructionPerWavefront) {
  const std::vector<IssueSchedulerCandidate> candidates{
      {.candidate_index = 0,
       .wave_id = 7,
       .issue_type = ArchitecturalIssueType::ScalarAluOrMemory,
       .ready = true},
      {.candidate_index = 1,
       .wave_id = 7,
       .issue_type = ArchitecturalIssueType::VectorAlu,
       .ready = true},
      {.candidate_index = 2,
       .wave_id = 8,
       .issue_type = ArchitecturalIssueType::VectorMemory,
       .ready = true},
  };

  const auto result = IssueScheduler::SelectIssueBundle(candidates, 0);
  ASSERT_EQ(result.selected_candidate_indices.size(), 2u);
  EXPECT_EQ(result.selected_candidate_indices[0], 0u);
  EXPECT_EQ(result.selected_candidate_indices[1], 2u);
}

TEST(IssueSchedulerTest, RespectsRoundRobinStartIndex) {
  const std::vector<IssueSchedulerCandidate> candidates{
      {.candidate_index = 0,
       .wave_id = 0,
       .issue_type = ArchitecturalIssueType::ScalarAluOrMemory,
       .ready = true},
      {.candidate_index = 1,
       .wave_id = 1,
       .issue_type = ArchitecturalIssueType::VectorAlu,
       .ready = true},
      {.candidate_index = 2,
       .wave_id = 2,
       .issue_type = ArchitecturalIssueType::VectorMemory,
       .ready = true},
  };

  const auto result = IssueScheduler::SelectIssueBundle(candidates, 1);
  ASSERT_EQ(result.selected_candidate_indices.size(), 3u);
  EXPECT_EQ(result.selected_candidate_indices[0], 1u);
  EXPECT_EQ(result.selected_candidate_indices[1], 2u);
  EXPECT_EQ(result.selected_candidate_indices[2], 0u);
  EXPECT_EQ(result.next_round_robin_index, 2u);
}

TEST(IssueSchedulerTest, AllowsMixedPipeBundleWhenLimitsPermit) {
  const std::vector<IssueSchedulerCandidate> candidates{
      {.candidate_index = 0,
       .wave_id = 0,
       .issue_type = ArchitecturalIssueType::ScalarAluOrMemory,
       .ready = true},
      {.candidate_index = 1,
       .wave_id = 1,
       .issue_type = ArchitecturalIssueType::VectorAlu,
       .ready = true},
      {.candidate_index = 2,
       .wave_id = 2,
       .issue_type = ArchitecturalIssueType::VectorMemory,
       .ready = true},
      {.candidate_index = 3,
       .wave_id = 3,
       .issue_type = ArchitecturalIssueType::LocalDataShare,
       .ready = true},
      {.candidate_index = 4,
       .wave_id = 4,
       .issue_type = ArchitecturalIssueType::Special,
       .ready = true},
  };

  const auto result = IssueScheduler::SelectIssueBundle(candidates, 0);
  ASSERT_EQ(result.selected_candidate_indices.size(), 5u);
}

TEST(IssueSchedulerTest, RespectsPerPipeOverrideLimits) {
  const std::vector<IssueSchedulerCandidate> candidates{
      {.candidate_index = 0,
       .wave_id = 0,
       .issue_type = ArchitecturalIssueType::VectorAlu,
       .ready = true},
      {.candidate_index = 1,
       .wave_id = 1,
       .issue_type = ArchitecturalIssueType::VectorAlu,
       .ready = true},
      {.candidate_index = 2,
       .wave_id = 2,
       .issue_type = ArchitecturalIssueType::VectorAlu,
       .ready = true},
  };

  ArchitecturalIssueLimits limits = DefaultArchitecturalIssueLimits();
  limits.vector_alu = 2;
  const auto result = IssueScheduler::SelectIssueBundle(candidates, 0, limits);
  ASSERT_EQ(result.selected_candidate_indices.size(), 2u);
  EXPECT_EQ(result.selected_candidate_indices[0], 0u);
  EXPECT_EQ(result.selected_candidate_indices[1], 1u);
}

TEST(IssueSchedulerTest, KeepsSpecialPipeIndependentFromBranchPipe) {
  const std::vector<IssueSchedulerCandidate> candidates{
      {.candidate_index = 0,
       .wave_id = 0,
       .issue_type = ArchitecturalIssueType::Branch,
       .ready = true},
      {.candidate_index = 1,
       .wave_id = 1,
       .issue_type = ArchitecturalIssueType::Special,
       .ready = true},
  };

  const auto result = IssueScheduler::SelectIssueBundle(candidates, 0);
  ASSERT_EQ(result.selected_candidate_indices.size(), 2u);
}

TEST(IssueSchedulerTest, SharedIssueGroupCanMakeTwoTypesConflict) {
  const std::vector<IssueSchedulerCandidate> candidates{
      {.candidate_index = 0,
       .wave_id = 0,
       .issue_type = ArchitecturalIssueType::Branch,
       .ready = true},
      {.candidate_index = 1,
       .wave_id = 1,
       .issue_type = ArchitecturalIssueType::Special,
       .ready = true},
  };

  auto policy = DefaultArchitecturalIssuePolicy();
  policy.type_to_group[0] = 0;  // Branch
  policy.type_to_group[6] = 0;  // Special
  policy.group_limits[0] = 1;

  const auto result = IssueScheduler::SelectIssueBundle(candidates, 0, policy);
  ASSERT_EQ(result.selected_candidate_indices.size(), 1u);
  EXPECT_EQ(result.selected_candidate_indices[0], 0u);
}

TEST(IssueSchedulerTest, ReportsReadyNotSelectedConflictReasons) {
  const std::vector<IssueSchedulerCandidate> candidates{
      {.candidate_index = 0,
       .wave_id = 0,
       .issue_type = ArchitecturalIssueType::VectorAlu,
       .ready = true},
      {.candidate_index = 1,
       .wave_id = 0,
       .issue_type = ArchitecturalIssueType::ScalarAluOrMemory,
       .ready = true},
      {.candidate_index = 2,
       .wave_id = 1,
       .issue_type = ArchitecturalIssueType::VectorAlu,
       .ready = true},
      {.candidate_index = 3,
       .wave_id = 2,
       .issue_type = ArchitecturalIssueType::Special,
       .ready = true},
  };

  auto policy = DefaultArchitecturalIssuePolicy();
  policy.type_to_group[2] = 0;  // VectorAlu
  policy.type_to_group[6] = 0;  // Special
  policy.group_limits[0] = 1;

  const auto result = IssueScheduler::SelectIssueBundle(candidates, 0, policy);
  ASSERT_EQ(result.selected_candidate_indices.size(), 1u);
  EXPECT_EQ(result.selected_candidate_indices[0], 0u);
  EXPECT_EQ(result.ready_not_selected_same_wave, 1u);
  EXPECT_EQ(result.ready_not_selected_type_limit, 1u);
  EXPECT_EQ(result.ready_not_selected_group_limit, 1u);
  EXPECT_EQ(result.ReadyNotSelectedTotal(), 3u);
}

TEST(IssueSchedulerTest, ExplicitRoundRobinPolicyRespectsSelectionCursorOnUnrotatedCandidates) {
  const std::vector<IssueSchedulerCandidate> candidates{
      {.candidate_index = 0,
       .wave_id = 0,
       .age_order_key = 30,
       .issue_type = ArchitecturalIssueType::ScalarAluOrMemory,
       .ready = true},
      {.candidate_index = 1,
       .wave_id = 1,
       .age_order_key = 10,
       .issue_type = ArchitecturalIssueType::VectorAlu,
       .ready = true},
      {.candidate_index = 2,
       .wave_id = 2,
       .age_order_key = 20,
       .issue_type = ArchitecturalIssueType::VectorMemory,
       .ready = true},
  };

  const auto result = IssueScheduler::SelectIssueBundle(
      candidates, 1, EligibleWaveSelectionPolicy::RoundRobin, DefaultArchitecturalIssuePolicy());
  ASSERT_EQ(result.selected_candidate_indices.size(), 3u);
  EXPECT_EQ(result.selected_candidate_indices[0], 1u);
  EXPECT_EQ(result.selected_candidate_indices[1], 2u);
  EXPECT_EQ(result.selected_candidate_indices[2], 0u);
  EXPECT_EQ(result.next_round_robin_index, 2u);
}

TEST(IssueSchedulerTest, ExplicitOldestFirstPolicyUsesAgeOrderKeyInsteadOfSelectionCursor) {
  const std::vector<IssueSchedulerCandidate> candidates{
      {.candidate_index = 0,
       .wave_id = 0,
       .age_order_key = 30,
       .issue_type = ArchitecturalIssueType::ScalarAluOrMemory,
       .ready = true},
      {.candidate_index = 1,
       .wave_id = 1,
       .age_order_key = 10,
       .issue_type = ArchitecturalIssueType::VectorAlu,
       .ready = true},
      {.candidate_index = 2,
       .wave_id = 2,
       .age_order_key = 20,
       .issue_type = ArchitecturalIssueType::VectorMemory,
       .ready = true},
  };

  const auto result = IssueScheduler::SelectIssueBundle(
      candidates, 2, EligibleWaveSelectionPolicy::OldestFirst, DefaultArchitecturalIssuePolicy());
  ASSERT_EQ(result.selected_candidate_indices.size(), 3u);
  EXPECT_EQ(result.selected_candidate_indices[0], 1u);
  EXPECT_EQ(result.selected_candidate_indices[1], 2u);
  EXPECT_EQ(result.selected_candidate_indices[2], 0u);
  EXPECT_EQ(result.next_round_robin_index, 0u);
}

TEST(IssueStatsRecorderTest, RecordsSelectedBundleWidthAndIssuedTypeCounters) {
  ProgramCycleStats stats;
  const InstructionIssueClass selected[] = {
      {.step_class = ExecutedStepClass::ScalarAlu,
       .issue_type = ArchitecturalIssueType::ScalarAluOrMemory},
      {.step_class = ExecutedStepClass::VectorAlu,
       .issue_type = ArchitecturalIssueType::VectorAlu},
      {.step_class = ExecutedStepClass::VectorMem,
       .issue_type = ArchitecturalIssueType::VectorMemory},
  };

  RecordIssueBundle(stats, selected);
  for (const auto& issue_class : selected) {
    RecordIssuedInstruction(stats, issue_class);
  }

  EXPECT_EQ(stats.issue_bundle_count, 1u);
  EXPECT_EQ(stats.issue_cycles, 1u);
  EXPECT_EQ(stats.selected_instructions, 3u);
  EXPECT_EQ(stats.issued_instructions, 3u);
  EXPECT_EQ(stats.sum_bundle_width, 3u);
  EXPECT_EQ(stats.max_bundle_width, 3u);
  EXPECT_EQ(stats.issued_scalar_alu_or_memory, 1u);
  EXPECT_EQ(stats.issued_vector_alu, 1u);
  EXPECT_EQ(stats.issued_vector_memory, 1u);
}

TEST(IssueStatsRecorderTest, RecordsIssueSelectionRoundCandidateStats) {
  ProgramCycleStats stats;

  RecordIssueSelectionRound(stats,
                            /*candidate_count=*/5,
                            /*ready_candidate_count=*/3,
                            /*selected_candidate_count=*/2);
  RecordIssueSelectionRound(stats,
                            /*candidate_count=*/2,
                            /*ready_candidate_count=*/0,
                            /*selected_candidate_count=*/0);

  EXPECT_EQ(stats.issue_selection_rounds, 2u);
  EXPECT_EQ(stats.issue_ready_selection_rounds, 1u);
  EXPECT_EQ(stats.issue_selected_selection_rounds, 1u);
  EXPECT_EQ(stats.issue_candidate_count, 7u);
  EXPECT_EQ(stats.issue_ready_candidate_count, 3u);
  EXPECT_EQ(stats.issue_selected_candidate_count, 2u);
  EXPECT_EQ(stats.max_issue_candidates_per_selection_round, 5u);
  EXPECT_EQ(stats.max_ready_candidates_per_selection_round, 3u);
  EXPECT_EQ(stats.max_selected_candidates_per_selection_round, 2u);
  EXPECT_EQ(stats.IssueNotReadyCandidateCount(), 4u);
  EXPECT_EQ(stats.IssueReadyNotSelectedCount(), 1u);
  EXPECT_DOUBLE_EQ(stats.AverageIssueCandidatesPerSelectionRound(), 3.5);
  EXPECT_DOUBLE_EQ(stats.AverageReadyCandidatesPerSelectionRound(), 1.5);
  EXPECT_DOUBLE_EQ(stats.IssueRoundReadyRate(), 0.5);
  EXPECT_DOUBLE_EQ(stats.IssueRoundSelectedRate(), 0.5);
  EXPECT_DOUBLE_EQ(stats.IssueReadyRate(), 3.0 / 7.0);
  EXPECT_DOUBLE_EQ(stats.IssueSelectionRate(), 2.0 / 3.0);
}

TEST(IssueStatsRecorderTest, RecordsIssueBlockedReasonCounters) {
  ProgramCycleStats stats;
  const std::vector<IssueSchedulerCandidate> candidates{
      {.candidate_index = 0,
       .wave_id = 0,
       .issue_type = ArchitecturalIssueType::VectorAlu,
       .ready = true,
       .blocked_reason = IssueBlockedReason::None},
      {.candidate_index = 1,
       .wave_id = 1,
       .issue_type = ArchitecturalIssueType::VectorAlu,
       .ready = false,
       .blocked_reason = IssueBlockedReason::NotYetEligible},
      {.candidate_index = 2,
       .wave_id = 2,
       .issue_type = ArchitecturalIssueType::ScalarAluOrMemory,
       .ready = false,
       .blocked_reason = IssueBlockedReason::WaveWaiting},
      {.candidate_index = 3,
       .wave_id = 3,
       .issue_type = ArchitecturalIssueType::Special,
       .ready = false,
       .blocked_reason = IssueBlockedReason::NoValidInstruction},
  };

  RecordIssueSelectionRound(stats, candidates, /*selected_candidate_count=*/1);
  const InstructionIssueClass selected{.step_class = ExecutedStepClass::VectorAlu,
                                       .issue_type = ArchitecturalIssueType::VectorAlu};
  RecordIssueBundle(stats, std::span<const InstructionIssueClass>(&selected, 1));
  RecordIssuedInstruction(stats, selected);
  RecordExecutedInstruction(stats);

  EXPECT_EQ(stats.issue_selection_rounds, 1u);
  EXPECT_EQ(stats.issue_ready_selection_rounds, 1u);
  EXPECT_EQ(stats.issue_selected_selection_rounds, 1u);
  EXPECT_EQ(stats.issue_candidate_count, 4u);
  EXPECT_EQ(stats.issue_ready_candidate_count, 1u);
  EXPECT_EQ(stats.issue_selected_candidate_count, 1u);
  EXPECT_EQ(stats.max_issue_candidates_per_selection_round, 4u);
  EXPECT_EQ(stats.max_ready_candidates_per_selection_round, 1u);
  EXPECT_EQ(stats.max_selected_candidates_per_selection_round, 1u);
  EXPECT_EQ(stats.issue_blocked_not_yet_eligible, 1u);
  EXPECT_EQ(stats.issue_blocked_wave_waiting, 1u);
  EXPECT_EQ(stats.issue_blocked_no_valid_instruction, 1u);
  EXPECT_EQ(stats.issue_blocked_bundle_conflict, 0u);
  EXPECT_EQ(stats.issue_blocked_switch_penalty, 0u);
  EXPECT_EQ(stats.IssueBlockedReasonTotal(), stats.IssueNotReadyCandidateCount());
  EXPECT_TRUE(stats.IssueStatsSelfConsistent());
}

TEST(IssueStatsRecorderTest, RecordsExecutedInstructionWithLegacyCounter) {
  ProgramCycleStats stats;

  RecordExecutedInstruction(stats);
  RecordExecutedInstruction(stats);

  EXPECT_EQ(stats.executed_instructions, 2u);
  EXPECT_EQ(stats.instructions_executed, 2u);
}

}  // namespace
}  // namespace gpu_model
