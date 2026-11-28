#include "instruction/decode/xcore/xcore_binary_decoder.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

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

uint64_t ReadWord(std::span<const std::byte> text, size_t offset) {
  if (offset + 8 > text.size()) {
    throw std::runtime_error("xcore decoder: truncated instruction");
  }
  uint64_t word = 0;
  for (size_t byte = 0; byte < 8; ++byte) {
    word |= static_cast<uint64_t>(std::to_integer<uint8_t>(text[offset + byte]))
            << (byte * 8);
  }
  return word;
}

uint32_t Field(uint64_t word, uint32_t high, uint32_t low) {
  const uint32_t width = high - low + 1;
  const uint64_t mask = width == 64 ? ~0ull : ((1ull << width) - 1ull);
  return static_cast<uint32_t>((word >> low) & mask);
}

int64_t SignExtend(uint64_t value, uint32_t bits) {
  const uint64_t sign = 1ull << (bits - 1);
  return static_cast<int64_t>((value ^ sign) - sign);
}

uint8_t Count(const XcoreOperandInfoDef& operand) {
  return std::max<uint8_t>(1, operand.register_count);
}

DecodedOperand Scalar(uint32_t index, const XcoreOperandInfoDef& operand) {
  return DecodedOperand::ScalarReg(index, Count(operand));
}

DecodedOperand Vector(uint32_t index, const XcoreOperandInfoDef& operand) {
  return DecodedOperand::VectorReg(index, Count(operand));
}

DecodedOperand Mask(uint32_t index, const XcoreOperandInfoDef& operand) {
  return DecodedOperand::MaskReg(index, Count(operand));
}

/// Decodes the MAP500 source-code space.  Reserved encodings decode to an
/// immediate zero so that every legal opcode remains structurally decodable.
DecodedOperand DecodeSourceCode(uint32_t code, uint64_t literal, uint8_t selector,
                                bool allow_vector, uint8_t register_count) {
  if (selector == 1) {
    return DecodedOperand{
        .kind = DecodedOperandKind::Immediate,
        .index = 0,
        .value = literal,
        .register_count = 1,
    };
  }
  if (code <= 103) {
    return DecodedOperand{
        .kind = DecodedOperandKind::ScalarReg,
        .index = code,
        .register_count = register_count,
    };
  }
  if (code == 104 || code == 105) {
    return DecodedOperand{
        .kind = DecodedOperandKind::ScalarReg,
        .index = code,
        .register_count = register_count,
    };
  }
  if (code == 106 || code == 107) {
    return DecodedOperand{
        .kind = DecodedOperandKind::MaskReg,
        .index = code,
        .register_count = 1,
    };
  }
  if (code >= 108 && code <= 123) {
    return DecodedOperand{
        .kind = DecodedOperandKind::ScalarReg,
        .index = code,
        .register_count = register_count,
    };
  }
  if (code == 124 || code == 125) {
    return DecodedOperand{
        .kind = DecodedOperandKind::MaskReg,
        .index = code,
        .register_count = 1,
    };
  }
  if (code == 126) {
    return DecodedOperand{
        .kind = DecodedOperandKind::ScalarReg,
        .index = code,
        .register_count = register_count,
    };
  }
  if (code == 128) {
    return DecodedOperand::Immediate(0);
  }
  if (code >= 129 && code <= 192) {
    return DecodedOperand::Immediate(code - 128);
  }
  if (code >= 193 && code <= 208) {
    return DecodedOperand::Immediate(static_cast<uint64_t>(
        -static_cast<int64_t>(code - 192)));
  }
  if (code >= 251 && code <= 253) {
    return DecodedOperand{
        .kind = DecodedOperandKind::MaskReg,
        .index = code,
        .register_count = 1,
    };
  }
  if (code >= 256 && code <= 511) {
    if (!allow_vector) {
      return DecodedOperand::Immediate(0);
    }
    return DecodedOperand{
        .kind = DecodedOperandKind::VectorReg,
        .index = code - 256,
        .register_count = register_count,
    };
  }
  // Reserved source codes (127, 209..250, 254..255) are structurally valid.
  return DecodedOperand::Immediate(0);
}

DecodedOperand DecodeSourceField(uint64_t word, uint32_t code,
                                 uint8_t selector, bool allow_vector,
                                 const XcoreOperandInfoDef& operand) {
  return DecodeSourceCode(code, word >> 32u, selector, allow_vector, Count(operand));
}

std::vector<DecodedOperand> DecodeSte1(uint64_t word,
                                       const XcoreOpcodeInfoDef& info) {
  const uint32_t low = static_cast<uint32_t>(word);
  const uint32_t sdst = Field(low, 21, 15);
  const uint8_t s0sel = static_cast<uint8_t>(Field(low, 14, 13));
  std::vector<DecodedOperand> operands;
  operands.reserve(info.operands.size());
  for (const XcoreOperandInfoDef& operand : info.operands) {
    if (operand.role == XcoreOperandRole::Dest) {
      operands.push_back(operand.kind == XcoreOperandKind::MaskReg
                             ? Mask(sdst, operand)
                             : Scalar(sdst, operand));
    } else if (operand.position == "S0") {
      if (operand.kind == XcoreOperandKind::Immediate ||
          operand.kind_name.starts_with("lconst")) {
        const uint64_t literal =
            operand.kind_name == "lconst[15:0]" ? (word >> 32u) & 0xffffu
                                                : word >> 32u;
        operands.push_back(DecodedOperand::Immediate(literal));
      } else {
        operands.push_back(DecodeSourceField(word, Field(word, 40, 32), s0sel,
                                             false, operand));
      }
    } else {
      operands.push_back(DecodedOperand::Immediate(0));
    }
  }
  return operands;
}

std::vector<DecodedOperand> DecodeSte2A(uint64_t word,
                                        const XcoreOpcodeInfoDef& info) {
  const uint32_t low = static_cast<uint32_t>(word);
  const uint32_t sdst = Field(low, 31, 25);
  const uint32_t ssrc1 = Field(low, 24, 17);
  const uint8_t s0sel = static_cast<uint8_t>(Field(low, 14, 13));
  std::vector<DecodedOperand> operands;
  operands.reserve(info.operands.size());
  for (const XcoreOperandInfoDef& operand : info.operands) {
    if (operand.role == XcoreOperandRole::Dest) {
      operands.push_back(operand.kind == XcoreOperandKind::MaskReg
                             ? Mask(sdst, operand)
                             : Scalar(sdst, operand));
    } else if (operand.position == "S0") {
      if (operand.kind == XcoreOperandKind::Immediate ||
          operand.kind_name.starts_with("lconst")) {
        const uint64_t literal =
            operand.kind_name == "lconst[15:0]" ? (word >> 32u) & 0xffffu
                                                : word >> 32u;
        operands.push_back(DecodedOperand::Immediate(literal));
      } else {
        operands.push_back(DecodeSourceField(word, Field(word, 40, 32), s0sel,
                                             false, operand));
      }
    } else if (operand.position == "S1") {
      operands.push_back(DecodeSourceCode(ssrc1, 0, 0, false, Count(operand)));
    } else {
      operands.push_back(DecodedOperand::Immediate(0));
    }
  }
  return operands;
}

std::vector<DecodedOperand> DecodeSte2B(uint64_t word,
                                        const XcoreOpcodeInfoDef& info) {
  const uint32_t low = static_cast<uint32_t>(word);
  const uint32_t ssrc1 = Field(low, 22, 15);
  const uint8_t s0sel = static_cast<uint8_t>(Field(low, 14, 13));
  std::vector<DecodedOperand> operands;
  operands.reserve(info.operands.size());
  for (const XcoreOperandInfoDef& operand : info.operands) {
    if (operand.position == "S0") {
      if (operand.kind == XcoreOperandKind::Immediate) {
        operands.push_back(DecodedOperand::Immediate(word >> 32u));
      } else {
        operands.push_back(DecodeSourceField(word, Field(word, 40, 32), s0sel,
                                             false, operand));
      }
    } else if (operand.position == "S1") {
      operands.push_back(DecodeSourceCode(ssrc1, 0, 0, false, Count(operand)));
    } else {
      operands.push_back(DecodedOperand::Immediate(0));
    }
  }
  return operands;
}

std::vector<DecodedOperand> DecodeMte1(uint64_t word,
                                       const XcoreOpcodeInfoDef& info) {
  const uint32_t low = static_cast<uint32_t>(word);
  const uint32_t rdst = Field(low, 22, 15);
  const uint8_t s0sel = static_cast<uint8_t>(Field(low, 14, 13));
  std::vector<DecodedOperand> operands;
  operands.reserve(info.operands.size());
  for (const XcoreOperandInfoDef& operand : info.operands) {
    if (operand.role == XcoreOperandRole::Dest) {
      operands.push_back(operand.kind == XcoreOperandKind::ScalarReg
                             ? Scalar(rdst, operand)
                             : Vector(rdst, operand));
    } else if (operand.position == "S0") {
      operands.push_back(DecodeSourceField(word, Field(word, 40, 32), s0sel,
                                           true, operand));
    } else {
      operands.push_back(DecodedOperand::Immediate(0));
    }
  }
  return operands;
}

std::vector<DecodedOperand> DecodeMte2A(uint64_t word,
                                        const XcoreOpcodeInfoDef& info) {
  const uint32_t low = static_cast<uint32_t>(word);
  const uint32_t rdst = Field(low, 31, 24);
  const uint32_t src1 = Field(low, 23, 15);
  const uint8_t s0sel = static_cast<uint8_t>(Field(low, 14, 13));
  std::vector<DecodedOperand> operands;
  operands.reserve(info.operands.size());
  for (const XcoreOperandInfoDef& operand : info.operands) {
    if (operand.role == XcoreOperandRole::Dest) {
      operands.push_back(operand.kind == XcoreOperandKind::ScalarReg
                             ? Scalar(rdst, operand)
                             : Vector(rdst, operand));
    } else if (operand.position == "S0") {
      operands.push_back(DecodeSourceField(word, Field(word, 40, 32), s0sel,
                                           true, operand));
    } else if (operand.position == "S1") {
      operands.push_back(DecodeSourceCode(src1, 0, 0, true, Count(operand)));
    } else {
      operands.push_back(DecodedOperand::Immediate(0));
    }
  }
  return operands;
}

std::vector<DecodedOperand> DecodeMte2B(uint64_t word,
                                        const XcoreOpcodeInfoDef& info) {
  const uint32_t low = static_cast<uint32_t>(word);
  const uint32_t sdst = Field(low, 30, 24);
  const uint32_t src1 = Field(low, 23, 15);
  const uint8_t s0sel = static_cast<uint8_t>(Field(low, 14, 13));
  std::vector<DecodedOperand> operands;
  operands.reserve(info.operands.size());
  for (const XcoreOperandInfoDef& operand : info.operands) {
    if (operand.role == XcoreOperandRole::Dest) {
      // The mask destination is kept in scalar-register form so the
      // functional machine can preserve its existing mask-register file view.
      operands.push_back(Scalar(sdst, operand));
    } else if (operand.position == "S0") {
      operands.push_back(DecodeSourceField(word, Field(word, 40, 32), s0sel,
                                           true, operand));
    } else if (operand.position == "S1") {
      operands.push_back(DecodeSourceCode(src1, 0, 0, true, Count(operand)));
    } else {
      operands.push_back(DecodedOperand::Immediate(0));
    }
  }
  return operands;
}

std::vector<DecodedOperand> DecodeMte2C(uint64_t word,
                                        std::string_view mnemonic) {
  const uint32_t low = static_cast<uint32_t>(word);
  const uint32_t rdst = Field(low, 31, 24);
  const uint32_t rsrc0 = Field(low, 15, 8);
  const uint32_t rsrc1 = Field(low, 23, 16);
  const uint64_t constant = word >> 32u;
  // FMAK places the literal last: rdst, src0, src1, K.
  // FMKA/FMKS place it before src1: rdst, src0, K, src1.
  const bool constant_second = mnemonic == "FMAK_F32";
  std::vector<DecodedOperand> operands = {
      DecodedOperand::VectorReg(rdst),
      DecodedOperand::VectorReg(rsrc0),
  };
  if (constant_second) {
    operands.push_back(DecodedOperand::VectorReg(rsrc1));
    operands.push_back(DecodedOperand::Immediate(constant));
  } else {
    operands.push_back(DecodedOperand::Immediate(constant));
    operands.push_back(DecodedOperand::VectorReg(rsrc1));
  }
  return operands;
}

std::vector<DecodedOperand> DecodeMte3(uint64_t word,
                                       const XcoreOpcodeInfoDef& info) {
  const uint32_t low = static_cast<uint32_t>(word);
  const uint32_t rdst = Field(low, 23, 16);
  std::vector<DecodedOperand> operands;
  operands.reserve(info.operands.size());
  for (const XcoreOperandInfoDef& operand : info.operands) {
    if (operand.role == XcoreOperandRole::Dest) {
      operands.push_back(Vector(rdst, operand));
    } else if (operand.position == "S0") {
      operands.push_back(
          DecodeSourceCode(Field(word, 40, 32), 0, 0, true, Count(operand)));
    } else if (operand.position == "S1") {
      operands.push_back(
          DecodeSourceCode(Field(word, 49, 41), 0, 0, true, Count(operand)));
    } else if (operand.position == "S2") {
      operands.push_back(
          DecodeSourceCode(Field(word, 58, 50), 0, 0, true, Count(operand)));
    } else {
      operands.push_back(DecodedOperand::Immediate(0));
    }
  }
  return operands;
}

std::vector<DecodedOperand> DecodeLdu(uint64_t word,
                                      const XcoreOpcodeInfoDef& info) {
  const uint32_t low = static_cast<uint32_t>(word);
  const uint32_t sdata = Field(low, 27, 21);
  const uint32_t sbase = Field(low, 20, 14);
  const int64_t offset = SignExtend(Field(word, 52, 32), 21);
  std::vector<DecodedOperand> operands;
  operands.reserve(info.operands.size());
  for (const XcoreOperandInfoDef& operand : info.operands) {
    if (operand.role == XcoreOperandRole::Dest) {
      operands.push_back(Scalar(sdata, operand));
    } else if (operand.position == "S0") {
      operands.push_back(Scalar(sbase, operand));
    } else if (operand.position == "S1") {
      operands.push_back(DecodedOperand::Immediate(
          static_cast<uint64_t>(offset)));
    } else {
      operands.push_back(DecodedOperand::Immediate(0));
    }
  }
  return operands;
}

std::vector<DecodedOperand> DecodeBsm(uint64_t word,
                                      const XcoreOpcodeInfoDef& info) {
  const uint32_t rdst = Field(word, 63, 56);
  const uint32_t data1 = Field(word, 55, 48);
  const uint32_t data0 = Field(word, 47, 40);
  const uint32_t addr = Field(word, 39, 32);
  const uint32_t offset1 = Field(word, 31, 24);
  const uint32_t offset0 = Field(word, 23, 16);
  const uint64_t offset16 = (static_cast<uint64_t>(offset1) << 8u) | offset0;

  std::vector<DecodedOperand> operands;
  operands.reserve(info.operands.size());
  size_t vector_sources = 0;
  size_t immediates = 0;
  for (const XcoreOperandInfoDef& operand : info.operands) {
    if (operand.role == XcoreOperandRole::Dest) {
      operands.push_back(Vector(rdst, operand));
      continue;
    }
    if (operand.kind == XcoreOperandKind::Immediate) {
      if (operand.kind_name == "imm8" || operand.data_type == "U8" ||
          operand.data_type == "I8") {
        operands.push_back(
            DecodedOperand::Immediate(immediates == 0 ? offset0 : offset1));
      } else {
        operands.push_back(DecodedOperand::Immediate(offset16));
      }
      ++immediates;
      continue;
    }
    if (vector_sources == 0) {
      operands.push_back(Vector(addr, operand));
    } else if (vector_sources == 1) {
      operands.push_back(Vector(data0, operand));
    } else {
      operands.push_back(Vector(data1, operand));
    }
    ++vector_sources;
  }
  return operands;
}

std::vector<DecodedOperand> DecodeGvm(uint64_t word,
                                      const XcoreOpcodeInfoDef& info) {
  const uint32_t rdst = Field(word, 62, 55);
  const uint32_t saddr = Field(word, 54, 48);
  // Global/generic GVM forms encode an even STReg pair index (1 -> s2);
  // private (`ldp/stp`) forms take a single 32-bit STReg scratch offset.
  const uint32_t saddr_reg = info.memory_segment == XcoreMemorySegment::Private
                                 ? saddr
                                 : saddr * 2u;
  const uint32_t data = Field(word, 47, 40);
  const uint32_t addr = Field(word, 39, 32);
  const int64_t offset = SignExtend(Field(word, 25, 13), 13);
  const bool saddr_enabled = saddr != 0x7f;

  uint8_t dest_count = 1;
  uint8_t addr_count = 2;
  uint8_t data_count = 1;
  uint8_t saddr_count = 2;
  bool have_dest = false;
  for (const XcoreOperandInfoDef& operand : info.operands) {
    if (operand.role == XcoreOperandRole::Dest && !have_dest) {
      dest_count = Count(operand);
      have_dest = true;
    }
    if (operand.kind == XcoreOperandKind::ScalarReg) {
      saddr_count = Count(operand);
    } else if (operand.kind == XcoreOperandKind::VectorReg &&
               (operand.data_type == "U64" || operand.data_type == "B64" ||
                operand.register_count > 1)) {
      if (operand.role == XcoreOperandRole::Source) {
        addr_count = Count(operand);
      }
    }
    if (operand.role == XcoreOperandRole::Source &&
        operand.kind == XcoreOperandKind::VectorReg &&
        (operand.data_type == "B32" || operand.data_type == "U32" ||
         operand.data_type == "I32" || operand.data_type == "F32" ||
         operand.data_type == "B64" || operand.data_type == "U64" ||
         operand.data_type == "I64" || operand.data_type == "F64")) {
      data_count = Count(operand);
    }
  }

  std::vector<DecodedOperand> operands;
  const std::string_view kind = info.memory_kind;
  if (kind == "Load") {
    operands.push_back(DecodedOperand::VectorReg(data, dest_count));
    if (saddr_enabled) {
      operands.push_back(DecodedOperand::ScalarReg(saddr_reg, saddr_count));
    }
    operands.push_back(DecodedOperand::VectorReg(addr, addr_count));
    operands.push_back(DecodedOperand::Immediate(
        static_cast<uint64_t>(offset)));
    return operands;
  }
  if (kind == "Store") {
    if (saddr_enabled) {
      operands.push_back(DecodedOperand::ScalarReg(saddr_reg, saddr_count));
    }
    operands.push_back(DecodedOperand::VectorReg(addr, addr_count));
    operands.push_back(DecodedOperand::Immediate(
        static_cast<uint64_t>(offset)));
    operands.push_back(DecodedOperand::VectorReg(data, data_count));
    return operands;
  }
  if (info.is_atomic) {
    const bool atomic_returns = ((word >> 29u) & 1u) != 0;
    if (atomic_returns) {
      operands.push_back(DecodedOperand::VectorReg(rdst, dest_count));
    }
    if (saddr_enabled) {
      operands.push_back(DecodedOperand::ScalarReg(saddr_reg, saddr_count));
    }
    operands.push_back(DecodedOperand::VectorReg(
        addr, saddr_enabled ? 1 : addr_count));
    operands.push_back(DecodedOperand::Immediate(
        static_cast<uint64_t>(offset)));
    operands.push_back(DecodedOperand::VectorReg(data, data_count));
    return operands;
  }

  // Cache-control and other GVM forms: preserve the schema order.
  for (const XcoreOperandInfoDef& operand : info.operands) {
    if (operand.role == XcoreOperandRole::Dest) {
      operands.push_back(operand.kind == XcoreOperandKind::ScalarReg
                             ? Scalar(rdst, operand)
                             : Vector(rdst, operand));
    } else if (operand.kind == XcoreOperandKind::ScalarReg) {
      if (saddr_enabled) {
        operands.push_back(DecodedOperand::ScalarReg(saddr_reg, saddr_count));
      }
    } else if (operand.kind == XcoreOperandKind::VectorReg) {
      operands.push_back(Vector(data, operand));
    } else {
      operands.push_back(DecodedOperand::Immediate(
          static_cast<uint64_t>(offset)));
    }
  }
  return operands;
}

/// Applies the golden ISA input modifiers (ABS/NEG) to source operands.
///
/// STE1/STE2A/STE2B/MTE1/MTE2A/MTE2B carry both sources' modifiers in the
/// 32-bit SRC0 word (S0_MODIFIER layout) when S0SEL selects a register; MTE3
/// has explicit ABS/NEG fields. Modifiers are IEEE sign-bit operations and
/// are only emitted by the compiler for floating-point instructions.
void ApplySourceModifiers(uint8_t encoding_id, uint64_t word,
                          const XcoreOpcodeInfoDef& info,
                          std::vector<DecodedOperand>& operands) {
  const uint32_t low = static_cast<uint32_t>(word);
  const uint32_t high = static_cast<uint32_t>(word >> 32u);
  bool abs_bits[3] = {false, false, false};
  bool neg_bits[3] = {false, false, false};
  const uint32_t s0sel = (low >> 13u) & 0x3u;
  const bool uses_s0_modifier = encoding_id == 0 || encoding_id == 1 ||
                                encoding_id == 2 || encoding_id == 5 ||
                                encoding_id == 6 || encoding_id == 7;
  if (uses_s0_modifier && s0sel == 0) {
    abs_bits[0] = ((high >> 30u) & 1u) != 0;
    abs_bits[1] = ((high >> 31u) & 1u) != 0;
    neg_bits[0] = ((high >> 28u) & 1u) != 0;
    neg_bits[1] = ((high >> 29u) & 1u) != 0;
  } else if (encoding_id == 9) {
    abs_bits[0] = ((low >> 24u) & 1u) != 0;
    abs_bits[1] = ((low >> 25u) & 1u) != 0;
    abs_bits[2] = ((low >> 26u) & 1u) != 0;
    neg_bits[0] = ((word >> 61u) & 1u) != 0;
    neg_bits[1] = ((word >> 62u) & 1u) != 0;
    neg_bits[2] = ((word >> 63u) & 1u) != 0;
  } else {
    return;
  }
  size_t source_ordinal = 0;
  for (size_t index = 0;
       index < operands.size() && index < info.operands.size(); ++index) {
    if (info.operands[index].role == XcoreOperandRole::Dest) {
      continue;
    }
    if (source_ordinal < 3) {
      operands[index].abs_modifier = abs_bits[source_ordinal];
      operands[index].neg_modifier = neg_bits[source_ordinal];
    }
    ++source_ordinal;
  }
}

std::vector<DecodedOperand> DecodeOperands(uint8_t encoding_id, uint64_t word,
                                           const XcoreOpcodeInfoDef& info,
                                           std::string_view mnemonic) {
  switch (encoding_id) {
    case 0:
      return DecodeSte1(word, info);
    case 1:
      return DecodeSte2A(word, info);
    case 2:
      return DecodeSte2B(word, info);
    case 4:
      return DecodeLdu(word, info);
    case 5:
      return DecodeMte1(word, info);
    case 6:
      return DecodeMte2A(word, info);
    case 7:
      return DecodeMte2B(word, info);
    case 8:
      return DecodeMte2C(word, mnemonic);
    case 9:
      return DecodeMte3(word, info);
    case 11:
      return DecodeBsm(word, info);
    case 12:
      return DecodeGvm(word, info);
    default:
      return {};
  }
}

XcoreMemorySegment SegmentFromBits(uint8_t encoding_id, uint8_t bits) {
  if (encoding_id != 12) {
    return XcoreMemorySegment::None;
  }
  switch (bits) {
    case 0:
      return XcoreMemorySegment::Generic;
    case 1:
      return XcoreMemorySegment::Private;
    case 2:
      return XcoreMemorySegment::Global;
    default:
      return XcoreMemorySegment::None;
  }
}

}  // namespace

std::vector<DecodedInstruction> BinaryDecoder::Decode(
    std::span<const std::byte> text, bool skip_zero_padding) const {
  const XcoreIsaTable& table = RequireTable();
  if (text.size() % 8 != 0) {
    throw std::runtime_error("xcore decoder: code size is not a multiple of 8");
  }

  std::vector<DecodedInstruction> instructions;
  instructions.reserve(text.size() / 8);
  size_t offset = 0;
  while (offset < text.size()) {
    const uint64_t word = ReadWord(text, offset);
    if (word == 0) {
      if (skip_zero_padding) {
        // Alignment padding between functions in a module-wide .text; skip it
        // so code after the gap still gets decoded. Executing a padding slot
        // remains invalid (no instruction is mapped there).
        offset += 8;
        continue;
      }
      break;  // trailing padding after ENDK
    }
    const uint32_t low = static_cast<uint32_t>(word);
    const uint64_t high = word >> 32u;
    const uint8_t encoding_id = static_cast<uint8_t>(low & 0xfu);
    const uint16_t opcode_mask =
        encoding_id == 11 ? 0x7fu : (encoding_id == 8 ? 0x7u : 0x1ffu);
    const uint16_t encoding_opcode =
        static_cast<uint16_t>((low >> 4u) & opcode_mask);
    const uint8_t segment_bits = static_cast<uint8_t>((low >> 27u) & 0x3u);
    const XcoreMemorySegment segment =
        SegmentFromBits(encoding_id, segment_bits);
    const XcoreInstructionDef* definition = FindXcoreInstructionByEncodingOpcode(
        table, encoding_id, encoding_opcode, segment);
    if (definition == nullptr) {
      throw std::runtime_error(
          "xcore decoder: unknown encoding/opcode " +
          std::to_string(encoding_id) + "/" + std::to_string(encoding_opcode));
    }
    const size_t index =
        static_cast<size_t>(definition - table.instructions.data());
    const XcoreOpcodeInfoDef* info = FindXcoreOpcodeInfoByIndex(table, index);
    if (info == nullptr) {
      throw std::runtime_error("xcore decoder: missing opcode metadata for " +
                               std::string(definition->mnemonic));
    }

    DecodedInstruction instruction{
        .pc = offset,
        .size_bytes = 8,
        .encoding_id = encoding_id,
        .encoding_opcode = encoding_opcode,
        .opcode = static_cast<Opcode>(index),
        .instruction_index = static_cast<uint16_t>(index),
        .definition = definition,
        .info = info,
        .mnemonic = definition->mnemonic,
        .operands = DecodeOperands(encoding_id, word, *info,
                                   definition->mnemonic),
        .branch_target_pc = -1,
    };
    ApplySourceModifiers(encoding_id, word, *info, instruction.operands);

    if (encoding_id == 12 && info->is_atomic) {
      instruction.atomic_returns = ((low >> 29u) & 1u) != 0;
    }
    const uint8_t s0sel = static_cast<uint8_t>((low >> 13u) & 0x3u);
    if ((encoding_id == 5 || encoding_id == 6 || encoding_id == 7) &&
        definition->can_follow_shfl && s0sel == 2u) {
      const uint64_t shfl_word = ReadWord(text, offset + 8);
      instruction.has_shfl_extension = true;
      instruction.shfl_word = shfl_word;
      instruction.size_bytes = 16;
    }

    if (info->is_branch || info->opcode_class == XcoreOpcodeClass::Branch ||
        info->opcode_class == XcoreOpcodeClass::Call) {
      instruction.branch_target_pc =
          static_cast<int64_t>(offset) + 8 +
          static_cast<int64_t>(static_cast<int32_t>(high)) * 8;
    }

    instructions.push_back(std::move(instruction));
    offset += instruction.size_bytes;
  }
  return instructions;
}

}  // namespace gpu_model::xcore
