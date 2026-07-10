#include <gtest/gtest.h>

#include <map>
#include <vector>

#include "execution/internal/issue_logic/cycle_issue_schedule.h"
#include "program/executable/executable_kernel.h"

namespace gpu_model {
namespace {

TEST(CycleIssueScheduleTest, ClassifiesMaskCandidateThroughModeledIssueClass) {
  const ExecutableKernel kernel(
      "mask_candidate",
      {Instruction{.opcode = Opcode::MaskSaveExec, .size_bytes = 4}},
      {});

  cycle_internal::ExecutableBlock block;
  block.global_ap_id = 0;
  block.waves.resize(1);
  cycle_internal::ScheduledWave& wave = block.waves.front();
  wave.block = &block;
  wave.dispatch_enabled = true;
  wave.wave.wave_id = 7;
  wave.wave.status = WaveStatus::Active;
  wave.wave.valid_entry = true;

  cycle_internal::PeuSlot slot;
  slot.resident_slots.push_back(cycle_internal::ResidentIssueSlot{
      .resident_wave = &wave,
      .active = true,
  });

  std::vector<cycle_internal::ResidentIssueSlot*> ordered_slots;
  const auto candidates = cycle_internal::BuildResidentIssueCandidates(
      slot, kernel, /*cycle=*/0, std::map<uint32_t, cycle_internal::ApResidentState>{},
      ordered_slots);

  ASSERT_EQ(candidates.size(), 1u);
  ASSERT_TRUE(candidates[0].ready);
  EXPECT_EQ(candidates[0].issue_type, ArchitecturalIssueType::Special);
}

}  // namespace
}  // namespace gpu_model
