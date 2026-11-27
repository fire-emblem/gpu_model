#include "instruction/decode/xcore/xcore_binary_decoder.h"

#include <cstdint>
#include <stdexcept>
#include <string>

#include "instruction/decode/xcore/xcore_isa_table.h"

namespace gpu_model::xcore {

namespace {

const XcoreIsaTable& RequireTable() {
  const XcoreIsaTable* table = FindXcoreIsaTable(XcoreGeneration::Xcore1000);
  if (table == nullptr) {
    throw std::runtime_error("xcore1000 ISA table is not available");
  }
  return *table;
}

int64_t SignExtend(uint64_t value, uint32_t bits) {
  const uint64_t sign = 1ull << (bits - 1);
  return static_cast<int64_t>((value ^ sign) - sign);
}

DecodedOperand DecodeSourceCode(uint32_t code, uint32_t literal, uint8_t selector) {
  if (selector == 1) {
    return DecodedOperand::Immediate(literal);
  }
  if (selector != 0) {
    throw std::runtime_error("xcore decoder: shuffle source selector is not supported yet");
  }
  if (code <= 103) {
    return DecodedOperand::ScalarReg(code);
  }
  if (code == 128) {
    return DecodedOperand::Immediate(0);
  }
  if (code <= 192) {
    return DecodedOperand::Immediate(code - 128);
  }
  if (code <= 208) {
    return DecodedOperand::Immediate(static_cast<uint64_t>(-static_cast<int64_t>(code - 192)));
  }
  if (code >= 256 && code <= 511) {
    return DecodedOperand::VectorReg(code - 256);
  }
  throw std::runtime_error("xcore decoder: unsupported source code " + std::to_string(code));
}

DecodedOperand DecodeScalarSource(uint32_t code, uint32_t literal, uint8_t selector) {
  DecodedOperand operand = DecodeSourceCode(code, literal, selector);
  if (operand.kind == DecodedOperandKind::VectorReg) {
    throw std::runtime_error("xcore decoder: expected scalar source");
  }
  return operand;
}

struct DecodedInstructionMatch {
  const XcoreInstructionDef* definition = nullptr;
  uint16_t index = 0;
};

DecodedInstructionMatch FindInstruction(const XcoreIsaTable& table,
                                        uint8_t encoding_id,
                                        uint16_t opcode,
                                        uint8_t segment) {
  const XcoreInstructionDef* fallback = nullptr;
  uint16_t fallback_index = 0;
  for (uint16_t index = 0; index < table.instructions.size(); ++index) {
    const XcoreInstructionDef& definition = table.instructions[index];
    if (definition.encoding_id != encoding_id || definition.opcode != opcode) {
      continue;
    }
    if (fallback == nullptr) {
      fallback = &definition;
      fallback_index = index;
    }
    if (encoding_id == 12) {
      const bool segment_matches =
          (segment == 0 && definition.segment == XcoreMemorySegment::Generic) ||
          (segment == 1 && definition.segment == XcoreMemorySegment::Private) ||
          (segment == 2 && definition.segment == XcoreMemorySegment::Global);
      if (segment_matches) {
        return {.definition = &definition, .index = index};
      }
    }
  }
  if (fallback == nullptr) {
    throw std::runtime_error("xcore decoder: unknown encoding/opcode " +
                             std::to_string(encoding_id) + "/" +
                             std::to_string(opcode));
  }
  return {.definition = fallback, .index = fallback_index};
}

}  // namespace

std::vector<DecodedInstruction> BinaryDecoder::Decode(std::span<const std::byte> text) const {
  const XcoreIsaTable& table = RequireTable();
  if (text.size() % 8 != 0) {
    throw std::runtime_error("xcore decoder: code size is not a multiple of 8");
  }

  std::vector<DecodedInstruction> instructions;
  instructions.reserve(text.size() / 8);
  for (size_t offset = 0; offset < text.size(); offset += 8) {
    uint64_t word = 0;
    for (size_t byte = 0; byte < 8; ++byte) {
      word |= static_cast<uint64_t>(std::to_integer<uint8_t>(text[offset + byte]))
              << (byte * 8);
    }
    if (word == 0) {
      break;  // trailing padding after ENDK
    }
    const uint32_t low = static_cast<uint32_t>(word & 0xffffffffu);
    const uint32_t high = static_cast<uint32_t>(word >> 32u);
    const uint8_t encoding_id = static_cast<uint8_t>(low & 0xfu);
    const uint16_t opcode_mask =
        encoding_id == 11 ? 0x7fu : (encoding_id == 8 ? 0x7u : 0x1ffu);
    const uint16_t encoding_opcode =
        static_cast<uint16_t>((low >> 4u) & opcode_mask);
    const uint8_t segment = static_cast<uint8_t>((low >> 27u) & 0x3u);
    const auto match = FindInstruction(table, encoding_id, encoding_opcode, segment);
    const std::string_view mnemonic = match.definition->mnemonic;

    DecodedInstruction instruction{
        .pc = offset,
        .size_bytes = 8,
        .encoding_id = encoding_id,
        .encoding_opcode = encoding_opcode,
        .opcode = static_cast<Opcode>(match.index),
        .mnemonic = mnemonic,
        .operands = {},
    };

    const uint8_t s0sel = static_cast<uint8_t>((low >> 13u) & 0x3u);
    const uint32_t scalar_src0 = high & 0xffu;

    if (mnemonic == "LDU_B32" || mnemonic == "LDU_B64" ||
        mnemonic == "LDU_B128" || mnemonic == "LDU_B256") {
      const uint8_t sdata = static_cast<uint8_t>((low >> 21u) & 0x7fu);
      const uint8_t sbase = static_cast<uint8_t>((low >> 14u) & 0x7fu);
      const int64_t offset_value = SignExtend(high & 0x1fffffu, 21);
      const uint8_t count = mnemonic == "LDU_B256" ? 8
                            : mnemonic == "LDU_B128" ? 4
                            : mnemonic == "LDU_B64" ? 2
                                                     : 1;
      instruction.operands = {
          DecodedOperand::ScalarReg(sdata, count),
          DecodedOperand::ScalarReg(sbase),
          DecodedOperand::Immediate(static_cast<uint64_t>(offset_value)),
      };
    } else if (mnemonic == "AND_B32" || mnemonic == "ADD_U32" ||
               mnemonic == "ADD_F32") {
      const uint8_t rdst = static_cast<uint8_t>((low >> 24u) & 0xffu);
      const uint32_t src1_code = (low >> 15u) & 0x1ffu;
      instruction.operands = {
          DecodedOperand::VectorReg(rdst),
          DecodeSourceCode(high & 0x1ffu, high, s0sel),
          DecodeSourceCode(src1_code, 0, 0),
      };
    } else if (mnemonic == "SAND_B32" || mnemonic == "SMUL_I32") {
      const uint8_t sdst = static_cast<uint8_t>((low >> 25u) & 0x7fu);
      const uint32_t ssrc1 = (low >> 17u) & 0xffu;
      instruction.operands = {
          DecodedOperand::ScalarReg(sdst),
          DecodeScalarSource(scalar_src0, high, s0sel),
          DecodeScalarSource(ssrc1, 0, 0),
      };
    } else if (mnemonic == "CMP_LT_I32") {
      const uint8_t sdst = static_cast<uint8_t>((low >> 24u) & 0x7fu);
      const uint32_t src1_code = (low >> 15u) & 0x1ffu;
      instruction.operands = {
          DecodedOperand::ScalarReg(sdst, 2),
          DecodeSourceCode(high & 0x1ffu, high, s0sel),
          DecodeSourceCode(src1_code, 0, 0),
      };
    } else if (mnemonic == "ARRIVE" || mnemonic == "SNOP") {
      instruction.operands = {DecodedOperand::Immediate(high)};
    } else if (mnemonic == "AND_XMSK") {
      const uint8_t sdst = static_cast<uint8_t>((low >> 15u) & 0x7fu);
      instruction.operands = {
          DecodedOperand::ScalarReg(sdst, 2),
          DecodeScalarSource(scalar_src0, high, s0sel),
      };
    } else if (mnemonic == "BRA_XMSKZ") {
      instruction.operands = {DecodedOperand::Immediate(high)};
      instruction.branch_target_pc =
          static_cast<int64_t>(instruction.pc) + 8 +
          static_cast<int64_t>(static_cast<int32_t>(high)) * 8;
    } else if (mnemonic == "MAD_I32") {
      const uint8_t rdst = static_cast<uint8_t>((low >> 16u) & 0xffu);
      const uint32_t src0_code = high & 0x1ffu;
      const uint32_t src1_code = (high >> 9u) & 0x1ffu;
      const uint32_t src2_code = (high >> 18u) & 0x1ffu;
      DecodedOperand src2 = DecodeSourceCode(src2_code, 0, 0);
      if (src2.kind == DecodedOperandKind::ScalarReg) {
        src2.register_count = 2;
      }
      instruction.operands = {
          DecodedOperand::VectorReg(rdst, 2),
          DecodeSourceCode(src0_code, 0, 0),
          DecodeSourceCode(src1_code, 0, 0),
          src2,
      };
    } else if (mnemonic == "ATOM_GLOBAL_ADD_I32" ||
               mnemonic == "ATOM_GLOBAL_ADD_U32") {
      const uint8_t rdst = static_cast<uint8_t>((high >> 23u) & 0xffu);
      const uint8_t saddr = static_cast<uint8_t>((high >> 16u) & 0x7fu);
      const uint8_t addr = static_cast<uint8_t>(high & 0xffu);
      const uint8_t data = static_cast<uint8_t>((high >> 8u) & 0xffu);
      const int64_t offset_value = SignExtend((low >> 13u) & 0x1fffu, 13);
      instruction.operands = {
          DecodedOperand::VectorReg(rdst),
          DecodedOperand::ScalarReg(saddr, 2),
          DecodedOperand::VectorReg(addr, 2),
          DecodedOperand::Immediate(static_cast<uint64_t>(offset_value)),
          DecodedOperand::VectorReg(data),
      };
    } else if (mnemonic == "LDG_B32" || mnemonic == "STG_B32") {
      const uint8_t data = static_cast<uint8_t>((high >> 8u) & 0xffu);
      const uint8_t addr = static_cast<uint8_t>(high & 0xffu);
      const uint8_t saddr = static_cast<uint8_t>((high >> 16u) & 0x7fu);
      const int64_t offset_value = SignExtend((low >> 13u) & 0x1fffu, 13);
      if (saddr != 0x7f) {
        throw std::runtime_error("xcore decoder: GVM scalar base is not supported yet");
      }
      if (mnemonic == "LDG_B32") {
        instruction.operands = {
            DecodedOperand::VectorReg(data),
            DecodedOperand::VectorReg(addr, 2),
            DecodedOperand::Immediate(static_cast<uint64_t>(offset_value)),
        };
      } else {
        instruction.operands = {
            DecodedOperand::VectorReg(addr, 2),
            DecodedOperand::Immediate(static_cast<uint64_t>(offset_value)),
            DecodedOperand::VectorReg(data),
        };
      }
    } else if (mnemonic == "MOV_B32") {
      const uint8_t rdst = static_cast<uint8_t>((low >> 15u) & 0xffu);
      instruction.operands = {
          DecodedOperand::VectorReg(rdst),
          DecodeSourceCode(high & 0x1ffu, high, s0sel),
      };
    } else if (mnemonic == "FMKA_F32") {
      const uint8_t rdst = static_cast<uint8_t>((low >> 24u) & 0xffu);
      const uint8_t rsrc1 = static_cast<uint8_t>((low >> 16u) & 0xffu);
      const uint8_t rsrc0 = static_cast<uint8_t>((low >> 8u) & 0xffu);
      instruction.operands = {
          DecodedOperand::VectorReg(rdst),
          DecodedOperand::VectorReg(rsrc0),
          DecodedOperand::Immediate(high),
          DecodedOperand::VectorReg(rsrc1),
      };
    } else if (mnemonic == "FMA_F32" || mnemonic == "SHL_ADD_U32" ||
               mnemonic == "XADD_U32") {
      const uint8_t rdst = static_cast<uint8_t>((low >> 16u) & 0xffu);
      const uint32_t src0_code = high & 0x1ffu;
      const uint32_t src1_code = (high >> 9u) & 0x1ffu;
      const uint32_t src2_code = (high >> 18u) & 0x1ffu;
      instruction.operands = {
          DecodedOperand::VectorReg(rdst),
          DecodeSourceCode(src0_code, 0, 0),
          DecodeSourceCode(src1_code, 0, 0),
          DecodeSourceCode(src2_code, 0, 0),
      };
    } else if (mnemonic == "FMAC_F32") {
      const uint8_t rdst = static_cast<uint8_t>((low >> 24u) & 0xffu);
      const uint32_t src1_code = (low >> 15u) & 0x1ffu;
      instruction.operands = {
          DecodedOperand::VectorReg(rdst),
          DecodeSourceCode(high & 0x1ffu, high, s0sel),
          DecodeSourceCode(src1_code, 0, 0),
      };
    } else if (mnemonic == "LDS_B32" || mnemonic == "STS_B32") {
      const uint8_t rdst = static_cast<uint8_t>((high >> 24u) & 0xffu);
      const uint8_t data0 = static_cast<uint8_t>((high >> 8u) & 0xffu);
      const uint8_t addr = static_cast<uint8_t>(high & 0xffu);
      const uint8_t offset0 = static_cast<uint8_t>((low >> 16u) & 0xffu);
      if (mnemonic == "LDS_B32") {
        instruction.operands = {
            DecodedOperand::VectorReg(rdst),
            DecodedOperand::VectorReg(addr),
            DecodedOperand::Immediate(offset0),
        };
      } else {
        instruction.operands = {
            DecodedOperand::VectorReg(addr),
            DecodedOperand::Immediate(offset0),
            DecodedOperand::VectorReg(data0),
        };
      }
    } else if (mnemonic == "BARRIER") {
      instruction.operands = {};
    } else if (mnemonic == "ENDK") {
      instruction.operands = {};
    } else {
      throw std::runtime_error("xcore decoder: unsupported mnemonic " +
                               std::string(mnemonic));
    }
    instructions.push_back(std::move(instruction));
  }
  return instructions;
}

}  // namespace gpu_model::xcore
