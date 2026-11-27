#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include "instruction/decode/xcore/generated_xcore1000_opcodes.h"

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
  std::string_view mnemonic;
  std::vector<DecodedOperand> operands;
  int64_t branch_target_pc = -1;
};

}  // namespace gpu_model::xcore
