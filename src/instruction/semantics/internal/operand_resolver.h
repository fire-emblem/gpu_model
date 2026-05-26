#pragma once

#include <cstdint>
#include <stdexcept>

#include "instruction/decode/encoded/decoded_instruction.h"
#include "state/wave/wave_runtime_state.h"

namespace gpu_model {

// ResolveScalarPair resolves a 64-bit operand value from an instruction operand,
// reading two adjacent SGPRs when the operand is a scalar register pair.
// This is instruction-semantics logic that happens to read wave state.
inline uint64_t ResolveScalarPair(const DecodedInstructionOperand& operand,
                                   const WaveContext& wave,
                                   uint64_t vcc) {
  if (operand.kind == DecodedInstructionOperandKind::Immediate ||
      operand.kind == DecodedInstructionOperandKind::BranchTarget) {
    if (!operand.info.has_immediate) {
      throw std::invalid_argument("scalar pair immediate missing value");
    }
    return static_cast<uint64_t>(operand.info.immediate);
  }
  if (operand.kind == DecodedInstructionOperandKind::ScalarReg) {
    const uint32_t first = operand.info.reg_first;
    return static_cast<uint64_t>(wave.sgpr.Read(first)) |
           (static_cast<uint64_t>(wave.sgpr.Read(first + 1)) << 32u);
  }
  if (operand.kind == DecodedInstructionOperandKind::ScalarRegRange && operand.info.reg_count == 2) {
    const uint32_t first = operand.info.reg_first;
    return static_cast<uint64_t>(wave.sgpr.Read(first)) |
           (static_cast<uint64_t>(wave.sgpr.Read(first + 1)) << 32u);
  }
  if (operand.kind == DecodedInstructionOperandKind::SpecialReg &&
      operand.info.special_reg == GcnSpecialReg::Vcc) {
    return vcc;
  }
  if (operand.kind == DecodedInstructionOperandKind::SpecialReg &&
      operand.info.special_reg == GcnSpecialReg::Exec) {
    return wave.exec.to_ullong();
  }
  throw std::invalid_argument("unsupported scalar pair operand");
}

}  // namespace gpu_model
