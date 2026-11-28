#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include "instruction/decode/xcore/generated_xcore1000_opcodes.h"
#include "instruction/decode/xcore/xcore_isa_table.h"

namespace gpu_model::xcore {

enum class DecodedOperandKind : uint8_t {
  ScalarReg,
  VectorReg,
  MaskReg,
  Immediate,
};

struct DecodedOperand {
  DecodedOperandKind kind = DecodedOperandKind::Immediate;
  uint32_t index = 0;
  uint64_t value = 0;
  uint8_t register_count = 1;
  /// Floating-point input modifiers (S0_MODIFIER ABS/NEG bits; MTE3 has its
  /// own bit positions). Applied as: first ABS, then NEG.
  bool abs_modifier = false;
  bool neg_modifier = false;

  static DecodedOperand ScalarReg(uint32_t index, uint8_t count = 1) {
    return DecodedOperand{
        .kind = DecodedOperandKind::ScalarReg,
        .index = index,
        .register_count = count,
    };
  }
  static DecodedOperand VectorReg(uint32_t index, uint8_t count = 1) {
    return DecodedOperand{
        .kind = DecodedOperandKind::VectorReg,
        .index = index,
        .register_count = count,
    };
  }
  static DecodedOperand MaskReg(uint32_t index, uint8_t count = 1) {
    return DecodedOperand{
        .kind = DecodedOperandKind::MaskReg,
        .index = index,
        .register_count = count,
    };
  }
  static DecodedOperand Immediate(uint64_t value) {
    return DecodedOperand{
        .kind = DecodedOperandKind::Immediate,
        .value = value,
    };
  }
};

struct DecodedInstruction {
  uint64_t pc = 0;
  uint32_t size_bytes = 8;
  uint8_t encoding_id = 0;
  uint16_t encoding_opcode = 0;
  Opcode opcode = Opcode::SMOV_B64;
  uint16_t instruction_index = 0;
  /// Complete golden-ISA definition/category for this opcode.
  const XcoreInstructionDef* definition = nullptr;
  const XcoreOpcodeInfoDef* info = nullptr;
  std::string_view mnemonic;
  std::vector<DecodedOperand> operands;
  int64_t branch_target_pc = -1;
  /// True when S0SEL selects a trailing SHFL dword; size_bytes becomes 16.
  bool has_shfl_extension = false;
  uint64_t shfl_word = 0;
  /// GVM atomics use the DEVC bit to select the return-value form.
  bool atomic_returns = false;
};

}  // namespace gpu_model::xcore
