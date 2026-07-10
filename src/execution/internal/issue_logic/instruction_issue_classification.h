#pragma once

#include <string_view>

#include "execution/internal/cost_model/cycle_types.h"
#include "execution/internal/plan/op_plan.h"
#include "execution/stats/issue_stats_recorder.h"
#include "instruction/decode/encoded/decoded_instruction.h"
#include "instruction/decode/encoded/internal/encoded_instruction_descriptor.h"
#include "instruction/isa/instruction.h"
#include "instruction/isa/opcode_info.h"
#include "instruction/isa/tensor_isa_info.h"

namespace gpu_model {

inline bool IsEncodedBranchMnemonic(std::string_view mnemonic) {
  return mnemonic == "s_branch" || mnemonic.starts_with("s_cbranch");
}

inline bool IsEncodedMaskMnemonic(std::string_view mnemonic) {
  return mnemonic.find("exec") != std::string_view::npos;
}

inline ExecutedStepClass ClassifyEncodedInstructionStep(
    const DecodedInstruction& instruction,
    const EncodedInstructionDescriptor& descriptor) {
  const std::string_view mnemonic(instruction.mnemonic);

  if (mnemonic == "s_barrier" || mnemonic == "s_waitcnt") {
    return ExecutedStepClass::Sync;
  }
  if (IsEncodedBranchMnemonic(mnemonic)) {
    return ExecutedStepClass::Branch;
  }
  if (IsTensorMnemonic(mnemonic)) {
    return ExecutedStepClass::Tensor;
  }
  if (mnemonic == "s_endpgm" || mnemonic == "s_nop" || IsEncodedMaskMnemonic(mnemonic)) {
    return ExecutedStepClass::Other;
  }

  switch (descriptor.category) {
    case EncodedInstructionCategory::ScalarMemory:
      return ExecutedStepClass::ScalarMem;
    case EncodedInstructionCategory::Scalar:
      return ExecutedStepClass::ScalarAlu;
    case EncodedInstructionCategory::Vector:
      return ExecutedStepClass::VectorAlu;
    case EncodedInstructionCategory::Memory:
      return ExecutedStepClass::VectorMem;
    case EncodedInstructionCategory::Unknown:
      return ExecutedStepClass::Other;
  }
  return ExecutedStepClass::Other;
}

inline ArchitecturalIssueType ArchitecturalIssueTypeForEncodedInstruction(
    const DecodedInstruction& instruction,
    const EncodedInstructionDescriptor& descriptor) {
  const std::string_view mnemonic(instruction.mnemonic);

  if (mnemonic == "s_barrier" || mnemonic == "s_waitcnt") {
    return ArchitecturalIssueType::Special;
  }
  if (IsEncodedBranchMnemonic(mnemonic)) {
    return ArchitecturalIssueType::Branch;
  }

  switch (descriptor.category) {
    case EncodedInstructionCategory::ScalarMemory:
    case EncodedInstructionCategory::Scalar:
      return ArchitecturalIssueType::ScalarAluOrMemory;
    case EncodedInstructionCategory::Memory:
      return mnemonic.starts_with("ds_") ? ArchitecturalIssueType::LocalDataShare
                                         : ArchitecturalIssueType::VectorMemory;
    case EncodedInstructionCategory::Vector:
      return mnemonic.starts_with("ds_") ? ArchitecturalIssueType::LocalDataShare
                                         : ArchitecturalIssueType::VectorAlu;
    case EncodedInstructionCategory::Unknown:
      return ArchitecturalIssueType::Special;
  }
  return ArchitecturalIssueType::Special;
}

inline InstructionIssueClass ClassifyModeledInstructionIssue(const Instruction& instruction,
                                                             const OpPlan& plan) {
  const ExecutedStepClass step_class =
      cycle_internal::ClassifyCycleInstruction(instruction, plan)
          .value_or(ExecutedStepClass::Other);
  if (step_class == ExecutedStepClass::Other) {
    return InstructionIssueClass{
        .step_class = step_class,
        .issue_type = ArchitecturalIssueType::Special,
    };
  }
  return InstructionIssueClass{
      .step_class = step_class,
      .issue_type = ArchitecturalIssueTypeForOpcode(instruction.opcode)
                        .value_or(IssueTypeForExecutedStepClass(step_class)),
  };
}

inline InstructionIssueClass ClassifyEncodedInstructionIssue(
    const DecodedInstruction& instruction,
    const EncodedInstructionDescriptor& descriptor) {
  return InstructionIssueClass{
      .step_class = ClassifyEncodedInstructionStep(instruction, descriptor),
      .issue_type = ArchitecturalIssueTypeForEncodedInstruction(instruction, descriptor),
  };
}

}  // namespace gpu_model
