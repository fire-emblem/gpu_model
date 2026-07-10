#include <gtest/gtest.h>

#include <string>

#include "execution/internal/issue_logic/instruction_issue_classification.h"
#include "instruction/decode/encoded/encoded_gcn_inst_format.h"
#include "instruction/isa/opcode.h"

namespace gpu_model {
namespace {

DecodedInstruction MakeDecoded(std::string mnemonic,
                               EncodedGcnInstFormatClass format_class) {
  DecodedInstruction decoded;
  decoded.mnemonic = std::move(mnemonic);
  decoded.format_class = format_class;
  return decoded;
}

TEST(InstructionIssueClassificationTest, ClassifiesModeledSyncBranchAndLds) {
  OpPlan wait_plan;
  wait_plan.wait_cnt = true;
  const auto wait_class =
      ClassifyModeledInstructionIssue(Instruction{.opcode = Opcode::SWaitCnt}, wait_plan);
  EXPECT_EQ(wait_class.step_class, ExecutedStepClass::Sync);
  EXPECT_EQ(wait_class.issue_type, ArchitecturalIssueType::Special);

  OpPlan branch_plan;
  const auto branch_class =
      ClassifyModeledInstructionIssue(Instruction{.opcode = Opcode::BBranch}, branch_plan);
  EXPECT_EQ(branch_class.step_class, ExecutedStepClass::Branch);
  EXPECT_EQ(branch_class.issue_type, ArchitecturalIssueType::Branch);

  OpPlan lds_plan;
  const auto lds_class =
      ClassifyModeledInstructionIssue(Instruction{.opcode = Opcode::MLoadShared}, lds_plan);
  EXPECT_EQ(lds_class.step_class, ExecutedStepClass::VectorMem);
  EXPECT_EQ(lds_class.issue_type, ArchitecturalIssueType::LocalDataShare);
}

TEST(InstructionIssueClassificationTest, ClassifiesModeledMaskAndExitAsSpecialOther) {
  OpPlan default_plan;
  const auto mask_class =
      ClassifyModeledInstructionIssue(Instruction{.opcode = Opcode::MaskSaveExec}, default_plan);
  EXPECT_EQ(mask_class.step_class, ExecutedStepClass::Other);
  EXPECT_EQ(mask_class.issue_type, ArchitecturalIssueType::Special);

  const auto exit_class =
      ClassifyModeledInstructionIssue(Instruction{.opcode = Opcode::BExit}, default_plan);
  EXPECT_EQ(exit_class.step_class, ExecutedStepClass::Other);
  EXPECT_EQ(exit_class.issue_type, ArchitecturalIssueType::Special);
}

TEST(InstructionIssueClassificationTest, ClassifiesEncodedInstructions) {
  const auto wait_class = ClassifyEncodedInstructionIssue(
      MakeDecoded("s_waitcnt", EncodedGcnInstFormatClass::Sopp),
      EncodedInstructionDescriptor{.category = EncodedInstructionCategory::Scalar});
  EXPECT_EQ(wait_class.step_class, ExecutedStepClass::Sync);
  EXPECT_EQ(wait_class.issue_type, ArchitecturalIssueType::Special);

  const auto branch_class = ClassifyEncodedInstructionIssue(
      MakeDecoded("s_branch", EncodedGcnInstFormatClass::Sopp),
      EncodedInstructionDescriptor{.category = EncodedInstructionCategory::Scalar});
  EXPECT_EQ(branch_class.step_class, ExecutedStepClass::Branch);
  EXPECT_EQ(branch_class.issue_type, ArchitecturalIssueType::Branch);

  const auto lds_class = ClassifyEncodedInstructionIssue(
      MakeDecoded("ds_read_b32", EncodedGcnInstFormatClass::Ds),
      EncodedInstructionDescriptor{.category = EncodedInstructionCategory::Memory});
  EXPECT_EQ(lds_class.step_class, ExecutedStepClass::VectorMem);
  EXPECT_EQ(lds_class.issue_type, ArchitecturalIssueType::LocalDataShare);

  const auto tensor_class = ClassifyEncodedInstructionIssue(
      MakeDecoded("v_mfma_f32_16x16x4f32", EncodedGcnInstFormatClass::Vop3p),
      EncodedInstructionDescriptor{.category = EncodedInstructionCategory::Vector});
  EXPECT_EQ(tensor_class.step_class, ExecutedStepClass::Tensor);
  EXPECT_EQ(tensor_class.issue_type, ArchitecturalIssueType::VectorAlu);
}

}  // namespace
}  // namespace gpu_model
