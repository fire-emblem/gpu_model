#include "xcore/xcore_machine.h"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "instruction/decode/xcore/xcore_binary_decoder.h"
#include "state/memory/memory_system.h"
#include "utils/math/float_convert.h"

namespace gpu_model::xcore {

namespace {

constexpr uint32_t kMaxStepsPerWave = 1u << 20;

struct WaveState {
  std::array<uint64_t, 128> s{};
  std::array<std::array<uint64_t, 64>, 256> r{};
  std::bitset<64> xmsk;
  uint64_t smsk = 0;
  uint64_t cmsk = 0;
  uint32_t thread_count = 0;
  uint64_t pc = 0;
  bool exited = false;
};

uint64_t ReadLane(const DecodedOperand& operand, const WaveState& wave, uint32_t lane) {
  switch (operand.kind) {
    case DecodedOperandKind::ScalarReg:
      return wave.s.at(operand.index);
    case DecodedOperandKind::VectorReg:
      return wave.r.at(operand.index).at(lane);
    case DecodedOperandKind::Immediate:
      return operand.value;
    case DecodedOperandKind::MaskReg:
      break;
  }
  throw std::runtime_error("xcore machine: unsupported vector operand kind");
}

uint64_t ReadScalar(const DecodedOperand& operand, const WaveState& wave) {
  switch (operand.kind) {
    case DecodedOperandKind::ScalarReg:
      return wave.s.at(operand.index);
    case DecodedOperandKind::Immediate:
      return operand.value;
    case DecodedOperandKind::VectorReg:
    case DecodedOperandKind::MaskReg:
      break;
  }
  throw std::runtime_error("xcore machine: unsupported scalar operand kind");
}

std::array<std::byte, 256> ReadPoolBytes(MemorySystem& memory,
                                         uint64_t address,
                                         uint32_t bytes) {
  if (bytes == 0 || bytes > 256) {
    throw std::runtime_error("xcore machine: unsupported LDU width");
  }
  std::array<std::byte, 256> buffer{};
  for (const auto pool : {MemoryPoolKind::Kernarg, MemoryPoolKind::Constant,
                          MemoryPoolKind::RawData, MemoryPoolKind::Managed,
                          MemoryPoolKind::Global, MemoryPoolKind::Code}) {
    if (!memory.HasRange(pool, address, bytes)) {
      continue;
    }
    memory.Read(pool, address, std::span<std::byte>(buffer.data(), bytes));
    return buffer;
  }
  throw std::runtime_error("xcore machine: LDU address is not mapped");
}

uint32_t ReadGlobalU32(MemorySystem& memory, uint64_t address) {
  std::array<std::byte, 4> bytes{};
  memory.ReadGlobal(address, std::span<std::byte>(bytes.data(), bytes.size()));
  uint32_t value = 0;
  std::memcpy(&value, bytes.data(), sizeof(value));
  return value;
}

void WriteGlobalU32(MemorySystem& memory, uint64_t address, uint32_t value) {
  std::array<std::byte, 4> bytes{};
  std::memcpy(bytes.data(), &value, sizeof(value));
  memory.WriteGlobal(address, std::span<const std::byte>(bytes.data(), bytes.size()));
}

bool HasFloatType(const XcoreOpcodeInfoDef& info) {
  const uint32_t mask = static_cast<uint32_t>(info.data_type_mask);
  return (mask & (static_cast<uint32_t>(XcoreDataTypeMask::F16) |
                  static_cast<uint32_t>(XcoreDataTypeMask::F32) |
                  static_cast<uint32_t>(XcoreDataTypeMask::F64) |
                  static_cast<uint32_t>(XcoreDataTypeMask::BF16))) != 0;
}

bool HasSignedType(const XcoreOpcodeInfoDef& info) {
  const uint32_t mask = static_cast<uint32_t>(info.data_type_mask);
  return (mask & (static_cast<uint32_t>(XcoreDataTypeMask::I8) |
                  static_cast<uint32_t>(XcoreDataTypeMask::I16) |
                  static_cast<uint32_t>(XcoreDataTypeMask::I24) |
                  static_cast<uint32_t>(XcoreDataTypeMask::I32) |
                  static_cast<uint32_t>(XcoreDataTypeMask::I64))) != 0;
}

uint32_t ValueWidth(const XcoreOpcodeInfoDef& info) {
  if (info.element_width_bits != 0) {
    return info.element_width_bits;
  }
  if (info.width_bits != 0) {
    return info.width_bits;
  }
  return 32;
}

uint64_t WidthMask(uint32_t bits) {
  if (bits >= 64) {
    return ~0ull;
  }
  return (1ull << bits) - 1ull;
}

uint64_t ReadScalarValue(const DecodedOperand& operand, const WaveState& wave,
                         uint32_t bits) {
  if (operand.kind == DecodedOperandKind::Immediate) {
    return operand.value;
  }
  if (operand.kind == DecodedOperandKind::MaskReg) {
    if (operand.index == 124 || operand.index == 125) {
      return wave.xmsk.to_ullong();
    }
    return wave.smsk;
  }
  const uint32_t index = operand.index;
  if (bits <= 32) {
    return wave.s.at(index);
  }
  return wave.s.at(index) | (wave.s.at(index + 1) << 32u);
}

uint64_t ReadLaneValue(const DecodedOperand& operand, const WaveState& wave,
                       uint32_t lane, uint32_t bits) {
  if (operand.kind == DecodedOperandKind::ScalarReg ||
      operand.kind == DecodedOperandKind::Immediate ||
      operand.kind == DecodedOperandKind::MaskReg) {
    return ReadScalarValue(operand, wave, bits);
  }
  const uint32_t index = operand.index;
  if (bits <= 32) {
    return wave.r.at(index).at(lane);
  }
  return wave.r.at(index).at(lane) | (wave.r.at(index + 1).at(lane) << 32u);
}

void WriteScalarValue(WaveState& wave, uint32_t index, uint64_t value,
                      uint32_t bits) {
  if (bits <= 32) {
    wave.s.at(index) = value & WidthMask(bits);
    return;
  }
  wave.s.at(index) = value & 0xffffffffu;
  wave.s.at(index + 1) = value >> 32u;
}

void WriteLaneValue(WaveState& wave, uint32_t index, uint32_t lane,
                    uint64_t value, uint32_t bits) {
  if (bits <= 32) {
    wave.r.at(index).at(lane) = value & WidthMask(bits);
    return;
  }
  wave.r.at(index).at(lane) = value & 0xffffffffu;
  wave.r.at(index + 1).at(lane) = value >> 32u;
}

bool CompareValues(std::string_view predicate, bool is_float, bool is_signed,
                   uint64_t lhs, uint64_t rhs, uint32_t bits) {
  if (is_float) {
    double a = 0.0;
    double b = 0.0;
    if (bits == 64) {
      a = std::bit_cast<double>(lhs);
      b = std::bit_cast<double>(rhs);
    } else {
      a = static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(lhs)));
      b = static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(rhs)));
    }
    if (predicate == "EQ") {
      return a == b;
    }
    if (predicate == "NE" || predicate == "NEQ") {
      return a != b;
    }
    if (predicate == "LT" || predicate == "NGE") {
      return a < b;
    }
    if (predicate == "LE" || predicate == "NGT") {
      return a <= b;
    }
    if (predicate == "GT" || predicate == "NLE") {
      return a > b;
    }
    if (predicate == "GE" || predicate == "NLT") {
      return a >= b;
    }
    if (predicate == "LG" || predicate == "NLG") {
      return a < b || a > b;
    }
    if (predicate == "O") {
      return !std::isnan(a) && !std::isnan(b);
    }
    if (predicate == "U") {
      return std::isnan(a) || std::isnan(b);
    }
    if (predicate == "T") {
      return true;
    }
    if (predicate == "F") {
      return false;
    }
    return false;
  }
  int64_t signed_lhs =
      static_cast<int64_t>(bits < 64 ? static_cast<int64_t>(lhs << (64 - bits)) >> (64 - bits)
                                     : lhs);
  int64_t signed_rhs =
      static_cast<int64_t>(bits < 64 ? static_cast<int64_t>(rhs << (64 - bits)) >> (64 - bits)
                                     : rhs);
  if (predicate == "EQ") {
    return lhs == rhs;
  }
  if (predicate == "NE" || predicate == "NEQ") {
    return lhs != rhs;
  }
  if (predicate == "LT") {
    return is_signed ? signed_lhs < signed_rhs : lhs < rhs;
  }
  if (predicate == "LE") {
    return is_signed ? signed_lhs <= signed_rhs : lhs <= rhs;
  }
  if (predicate == "GT") {
    return is_signed ? signed_lhs > signed_rhs : lhs > rhs;
  }
  if (predicate == "GE") {
    return is_signed ? signed_lhs >= signed_rhs : lhs >= rhs;
  }
  if (predicate == "LG" || predicate == "NLG") {
    return lhs != rhs;
  }
  return false;
}

uint16_t FloatToHalf(float value) {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t sign = (bits >> 16u) & 0x8000u;
  const int32_t exponent = static_cast<int32_t>((bits >> 23u) & 0xffu) - 127 + 15;
  const uint32_t mantissa = bits & 0x7fffffu;
  if (exponent <= 0) {
    if (exponent < -10) {
      return static_cast<uint16_t>(sign);
    }
    const uint32_t shifted = (mantissa | 0x800000u) >> (1 - exponent);
    return static_cast<uint16_t>(sign | (shifted >> 13u));
  }
  if (exponent >= 31) {
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
      return static_cast<uint16_t>(sign | 0x7e00u);
    }
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10u) |
                               (mantissa >> 13u));
}

bool ApplyConversion(std::string_view operation, uint64_t a, uint64_t& result) {
  if (operation == "ConvertI32ToF32" || operation == "ConvertU32ToF32") {
    const float value = operation == "ConvertI32ToF32"
                            ? static_cast<float>(static_cast<int32_t>(a))
                            : static_cast<float>(static_cast<uint32_t>(a));
    result = std::bit_cast<uint32_t>(value);
    return true;
  }
  if (operation == "ConvertF32ToI32") {
    result = static_cast<uint64_t>(static_cast<int32_t>(
        std::bit_cast<float>(static_cast<uint32_t>(a))));
    return true;
  }
  if (operation == "ConvertF32ToU32") {
    result = static_cast<uint64_t>(static_cast<uint32_t>(
        std::bit_cast<float>(static_cast<uint32_t>(a))));
    return true;
  }
  if (operation == "ConvertF32ToU8") {
    result = static_cast<uint64_t>(static_cast<uint8_t>(
        std::bit_cast<float>(static_cast<uint32_t>(a))));
    return true;
  }
  if (operation == "ConvertF16ToF32") {
    result = std::bit_cast<uint32_t>(
        HalfToFloat(static_cast<uint16_t>(a)));
    return true;
  }
  if (operation == "ConvertF32ToF16") {
    result = FloatToHalf(std::bit_cast<float>(static_cast<uint32_t>(a)));
    return true;
  }
  if (operation == "ConvertI16ToF16") {
    result = FloatToHalf(static_cast<float>(static_cast<int16_t>(a)));
    return true;
  }
  if (operation == "ConvertU16ToF16") {
    result = FloatToHalf(static_cast<float>(static_cast<uint16_t>(a)));
    return true;
  }
  if (operation == "ConvertF16ToI16") {
    result = static_cast<uint64_t>(
        static_cast<int16_t>(HalfToFloat(static_cast<uint16_t>(a))));
    return true;
  }
  if (operation == "ConvertF16ToU16") {
    result = static_cast<uint64_t>(
        static_cast<uint16_t>(HalfToFloat(static_cast<uint16_t>(a))));
    return true;
  }
  if (operation == "ConvertB0ToF32") {
    result = std::bit_cast<uint32_t>(
        static_cast<float>(static_cast<uint8_t>(a & 0xffu)));
    return true;
  }
  if (operation == "ConvertB1ToF32") {
    result = std::bit_cast<uint32_t>(
        static_cast<float>(static_cast<uint8_t>((a >> 8u) & 0xffu)));
    return true;
  }
  if (operation == "ConvertB2ToF32") {
    result = std::bit_cast<uint32_t>(
        static_cast<float>(static_cast<uint8_t>((a >> 16u) & 0xffu)));
    return true;
  }
  if (operation == "ConvertB3ToF32") {
    result = std::bit_cast<uint32_t>(
        static_cast<float>(static_cast<uint8_t>((a >> 24u) & 0xffu)));
    return true;
  }
  return false;
}

bool ApplyOperation(std::string_view operation, bool is_float,
                    bool is_signed, uint32_t bits, uint64_t a, uint64_t b,
                    uint64_t c, uint64_t& result) {
  if (operation.starts_with("Convert")) {
    return ApplyConversion(operation, a, result);
  }
  const uint64_t mask = WidthMask(bits);
  if (is_float) {
    if (bits == 64) {
      const double lhs = std::bit_cast<double>(a);
      const double rhs = std::bit_cast<double>(b);
      const double third = std::bit_cast<double>(c);
      double value = 0.0;
      if (operation == "Move") {
        value = lhs;
      } else if (operation == "Add") {
        value = lhs + rhs;
      } else if (operation == "Sub") {
        value = lhs - rhs;
      } else if (operation == "Mul") {
        value = lhs * rhs;
      } else if (operation == "Fma" || operation == "Mad") {
        value = lhs * rhs + third;
      } else if (operation == "Min") {
        value = std::min(lhs, rhs);
      } else if (operation == "Max") {
        value = std::max(lhs, rhs);
      } else if (operation == "Sqrt") {
        value = std::sqrt(lhs);
      } else if (operation == "Rcp" || operation == "RcpI") {
        value = 1.0 / lhs;
      } else if (operation == "Rsq") {
        value = 1.0 / std::sqrt(lhs);
      } else if (operation == "Exp") {
        value = std::exp2(lhs);
      } else if (operation == "Log") {
        value = std::log2(lhs);
      } else if (operation == "Sin") {
        value = std::sin(lhs);
      } else if (operation == "Cos") {
        value = std::cos(lhs);
      } else if (operation == "Floor") {
        value = std::floor(lhs);
      } else if (operation == "Ceil") {
        value = std::ceil(lhs);
      } else if (operation == "Truncate") {
        value = std::trunc(lhs);
      } else if (operation == "RoundNearest") {
        value = std::nearbyint(lhs);
      } else if (operation == "Fract") {
        value = lhs - std::floor(lhs);
      } else {
        return false;
      }
      result = std::bit_cast<uint64_t>(value);
      return true;
    }
    if (bits == 32) {
      const float lhs = std::bit_cast<float>(static_cast<uint32_t>(a));
      const float rhs = std::bit_cast<float>(static_cast<uint32_t>(b));
      const float third = std::bit_cast<float>(static_cast<uint32_t>(c));
      float value = 0.0f;
      if (operation == "Move") {
        value = lhs;
      } else if (operation == "Add") {
        value = lhs + rhs;
      } else if (operation == "Sub") {
        value = lhs - rhs;
      } else if (operation == "Mul") {
        value = lhs * rhs;
      } else if (operation == "Fma" || operation == "Mad") {
        value = lhs * rhs + third;
      } else if (operation == "Min") {
        value = std::min(lhs, rhs);
      } else if (operation == "Max") {
        value = std::max(lhs, rhs);
      } else if (operation == "Sqrt") {
        value = std::sqrt(lhs);
      } else if (operation == "Rcp" || operation == "RcpI") {
        value = 1.0f / lhs;
      } else if (operation == "Rsq") {
        value = 1.0f / std::sqrt(lhs);
      } else if (operation == "Exp") {
        value = std::exp2(lhs);
      } else if (operation == "Log") {
        value = std::log2(lhs);
      } else if (operation == "Sin") {
        value = std::sin(lhs);
      } else if (operation == "Cos") {
        value = std::cos(lhs);
      } else if (operation == "Floor") {
        value = std::floor(lhs);
      } else if (operation == "Ceil") {
        value = std::ceil(lhs);
      } else if (operation == "Truncate") {
        value = std::trunc(lhs);
      } else if (operation == "RoundNearest") {
        value = std::nearbyint(lhs);
      } else if (operation == "Fract") {
        value = lhs - std::floor(lhs);
      } else {
        return false;
      }
      result = std::bit_cast<uint32_t>(value);
      return true;
    }
    return false;
  }

  const uint64_t lhs = a & mask;
  const uint64_t rhs = b & mask;
  const uint64_t third = c & mask;
  if (operation == "Move") {
    result = lhs;
  } else if (operation == "Add" || operation == "AddCarry") {
    result = lhs + rhs;
  } else if (operation == "Sub" || operation == "SubBorrow") {
    result = lhs - rhs;
  } else if (operation == "Mul") {
    result = lhs * rhs;
  } else if (operation == "And") {
    result = lhs & rhs;
  } else if (operation == "Or") {
    result = lhs | rhs;
  } else if (operation == "Xor") {
    result = lhs ^ rhs;
  } else if (operation == "Nand") {
    result = ~(lhs & rhs);
  } else if (operation == "Nor") {
    result = ~(lhs | rhs);
  } else if (operation == "Xnor") {
    result = ~(lhs ^ rhs);
  } else if (operation == "Not") {
    result = ~lhs;
  } else if (operation == "ShiftLeft") {
    result = lhs << (rhs & (bits - 1));
  } else if (operation == "ShiftRight") {
    result = is_signed
                 ? static_cast<uint64_t>(static_cast<int64_t>(lhs << (64 - bits)) >>
                                         ((rhs & (bits - 1)) + (64 - bits)))
                 : lhs >> (rhs & (bits - 1));
  } else if (operation == "ArithmeticShiftRight") {
    result = static_cast<uint64_t>(static_cast<int64_t>(lhs << (64 - bits)) >>
                                   ((rhs & (bits - 1)) + (64 - bits)));
  } else if (operation == "Min") {
    if (is_signed) {
      const int64_t slhs = static_cast<int64_t>(lhs << (64 - bits)) >> (64 - bits);
      const int64_t srhs = static_cast<int64_t>(rhs << (64 - bits)) >> (64 - bits);
      result = static_cast<uint64_t>(std::min(slhs, srhs));
    } else {
      result = std::min(lhs, rhs);
    }
  } else if (operation == "Max") {
    if (is_signed) {
      const int64_t slhs = static_cast<int64_t>(lhs << (64 - bits)) >> (64 - bits);
      const int64_t srhs = static_cast<int64_t>(rhs << (64 - bits)) >> (64 - bits);
      result = static_cast<uint64_t>(std::max(slhs, srhs));
    } else {
      result = std::max(lhs, rhs);
    }
  } else if (operation == "MulHigh") {
    if (bits == 32) {
      result = (static_cast<uint64_t>(lhs) * static_cast<uint64_t>(rhs)) >> 32u;
    } else if (bits == 16) {
      result = (static_cast<uint64_t>(lhs) * static_cast<uint64_t>(rhs)) >> 16u;
    } else {
      return false;
    }
  } else if (operation == "Fma" || operation == "Mad") {
    result = lhs * rhs + third;
  } else if (operation == "Select" || operation == "ConditionalMove") {
    result = lhs != 0 ? rhs : third;
  } else if (operation == "CountOne" || operation == "BitCount") {
    result = std::popcount(lhs);
  } else if (operation == "CountZero") {
    result = bits - std::popcount(lhs);
  } else if (operation == "MaskedBitCount") {
    result = std::popcount(lhs & rhs);
  } else if (operation == "ReverseBits") {
    uint64_t reversed = 0;
    for (uint32_t index = 0; index < bits; ++index) {
      reversed = (reversed << 1u) | ((lhs >> index) & 1u);
    }
    result = reversed;
  } else if (operation == "CountLeadingZero") {
    result = bits == 64
                 ? std::countl_zero(lhs)
                 : std::countl_zero(static_cast<uint32_t>(lhs & mask)) -
                       static_cast<int>(32 - bits);
  } else if (operation == "CountLeadingOne") {
    result = bits == 64
                 ? std::countl_one(lhs)
                 : std::countl_one(static_cast<uint32_t>(lhs << (32 - bits)));
  } else if (operation == "FindFirstSet") {
    result = std::countr_zero(static_cast<uint32_t>(lhs & mask));
  } else if (operation == "FindFirstZero") {
    result = std::countr_zero(static_cast<uint32_t>(~lhs) & mask);
  } else {
    return false;
  }
  result &= mask;
  return true;
}

bool TryExecuteCompare(const DecodedInstruction& instruction, WaveState& wave,
                       uint64_t& executed) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  if (!info.is_compare || instruction.operands.empty()) {
    return false;
  }
  const std::string_view predicate = info.compare_predicate;
  if (predicate == "Classify" || predicate == "Zero" || predicate == "Set") {
    return false;
  }
  const bool is_float = HasFloatType(info);
  const bool is_signed = HasSignedType(info);
  const uint32_t bits = ValueWidth(info);
  std::vector<const DecodedOperand*> sources;
  for (size_t index = 1; index < instruction.operands.size(); ++index) {
    sources.push_back(&instruction.operands[index]);
  }
  if (sources.size() < 2) {
    return false;
  }
  const bool has_destination = !instruction.operands.empty() &&
                               instruction.operands[0].kind !=
                                   DecodedOperandKind::Immediate;
  uint64_t mask = 0;
  if (info.is_vector) {
    for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
      if (!wave.xmsk.test(lane)) {
        continue;
      }
      const uint64_t lhs = ReadLaneValue(*sources[0], wave, lane, bits);
      const uint64_t rhs = ReadLaneValue(*sources[1], wave, lane, bits);
      if (CompareValues(predicate, is_float, is_signed, lhs, rhs, bits)) {
        mask |= (1ull << lane);
      }
    }
  } else {
    const uint64_t lhs = ReadScalarValue(*sources[0], wave, bits);
    const uint64_t rhs = ReadScalarValue(*sources[1], wave, bits);
    mask = CompareValues(predicate, is_float, is_signed, lhs, rhs, bits)
               ? ~0ull
               : 0ull;
  }
  if (has_destination) {
    const DecodedOperand& destination = instruction.operands[0];
    if (destination.kind == DecodedOperandKind::VectorReg) {
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        wave.r.at(destination.index).at(lane) = (mask >> lane) & 1u;
      }
    } else {
      wave.s.at(destination.index) = mask;
      if (destination.index < 2) {
        wave.cmsk = mask;
      }
    }
  } else {
    wave.smsk = mask;
  }
  ++executed;
  wave.pc += instruction.size_bytes;
  return true;
}

bool TryExecuteMaskOperation(const DecodedInstruction& instruction,
                             WaveState& wave, uint64_t& executed) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  if (info.opcode_class != XcoreOpcodeClass::Mask ||
      instruction.operands.size() < 2) {
    return false;
  }
  const std::string_view operation = info.operation;
  const uint64_t old_mask = wave.xmsk.to_ullong();
  const uint64_t source = ReadScalarValue(instruction.operands[1], wave, 64);
  uint64_t next = old_mask;
  if (operation == "XmskAnd") {
    next &= source;
  } else if (operation == "XmskOr") {
    next |= source;
  } else if (operation == "XmskXor" || operation == "Xmsk") {
    next ^= source;
  } else if (operation == "XmskNand") {
    next = ~(old_mask & source);
  } else if (operation == "XmskNor") {
    next = ~(old_mask | source);
  } else if (operation == "XmskXnor") {
    next = ~(old_mask ^ source);
  } else if (operation == "XmskAndn" || operation == "XmskAndn1") {
    next = old_mask & ~source;
  } else if (operation == "XmskOrn") {
    next = old_mask | ~source;
  } else {
    return false;
  }
  wave.s.at(instruction.operands[0].index) = old_mask;
  wave.xmsk = std::bitset<64>(next);
  ++executed;
  wave.pc += instruction.size_bytes;
  return true;
}

bool TryExecuteAlu(const DecodedInstruction& instruction, WaveState& wave,
                   uint64_t& executed) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  if (info.is_memory || info.is_branch || info.is_tensor ||
      instruction.operands.empty()) {
    return false;
  }
  if (TryExecuteCompare(instruction, wave, executed)) {
    return true;
  }
  if (TryExecuteMaskOperation(instruction, wave, executed)) {
    return true;
  }
  const bool is_float = HasFloatType(info);
  const bool is_signed = HasSignedType(info);
  const uint32_t bits = ValueWidth(info);
  std::vector<const DecodedOperand*> sources;
  for (size_t index = 1; index < instruction.operands.size(); ++index) {
    sources.push_back(&instruction.operands[index]);
  }
  if (sources.empty()) {
    return false;
  }
  const DecodedOperand& destination = instruction.operands[0];
  const uint64_t a = ReadLaneValue(*sources[0], wave, 0, bits);
  const uint64_t b =
      sources.size() > 1 ? ReadLaneValue(*sources[1], wave, 0, bits) : 0;
  const uint64_t c =
      sources.size() > 2 ? ReadLaneValue(*sources[2], wave, 0, bits) : 0;
  if (destination.kind == DecodedOperandKind::VectorReg) {
    for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
      if (!wave.xmsk.test(lane)) {
        continue;
      }
      const uint64_t lane_a = ReadLaneValue(*sources[0], wave, lane, bits);
      const uint64_t lane_b =
          sources.size() > 1 ? ReadLaneValue(*sources[1], wave, lane, bits) : 0;
      const uint64_t lane_c =
          sources.size() > 2 ? ReadLaneValue(*sources[2], wave, lane, bits) : 0;
      uint64_t value = 0;
      if (!ApplyOperation(info.operation, is_float, is_signed, bits, lane_a,
                          lane_b, lane_c, value)) {
        return false;
      }
      WriteLaneValue(wave, destination.index, lane, value, bits);
    }
  } else {
    uint64_t value = 0;
    if (!ApplyOperation(info.operation, is_float, is_signed, bits, a, b, c,
                        value)) {
      return false;
    }
    WriteScalarValue(wave, destination.index, value, bits);
  }
  ++executed;
  wave.pc += instruction.size_bytes;
  return true;
}

std::array<std::byte, 32> ReadGlobalBytes(MemorySystem& memory,
                                          uint64_t address, uint32_t bytes) {
  std::array<std::byte, 32> buffer{};
  memory.ReadGlobal(address, std::span<std::byte>(buffer.data(), bytes));
  return buffer;
}

void WriteGlobalBytes(MemorySystem& memory, uint64_t address,
                      std::span<const std::byte> bytes) {
  memory.WriteGlobal(address, bytes);
}

void WriteVectorBytes(WaveState& wave, uint32_t reg, uint32_t lane,
                      std::span<const std::byte> bytes) {
  for (size_t offset = 0; offset < bytes.size(); offset += 4) {
    std::array<std::byte, 4> chunk{};
    const size_t count = std::min<size_t>(4, bytes.size() - offset);
    std::memcpy(chunk.data(), bytes.data() + offset, count);
    uint32_t value = 0;
    std::memcpy(&value, chunk.data(), sizeof(value));
    wave.r.at(reg + static_cast<uint32_t>(offset / 4)).at(lane) = value;
  }
}

void ReadVectorBytes(const WaveState& wave, uint32_t reg, uint32_t lane,
                     uint32_t bytes, std::span<std::byte> out) {
  for (size_t offset = 0; offset < bytes; offset += 4) {
    const uint32_t value =
        static_cast<uint32_t>(wave.r.at(reg + static_cast<uint32_t>(offset / 4))
                                  .at(lane));
    const size_t count = std::min<size_t>(4, bytes - offset);
    std::memcpy(out.data() + offset, &value, count);
  }
}

bool TryExecuteMemory(const DecodedInstruction& instruction, WaveState& wave,
                      MemorySystem& memory,
                      std::span<std::byte> shared_memory, uint64_t& executed) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  if (!info.is_memory || info.is_atomic || instruction.operands.size() < 3) {
    return false;
  }
  const uint32_t bits = ValueWidth(info);
  const uint32_t bytes = std::min<uint32_t>((bits + 7u) / 8u, 32u);
  if (bytes == 0) {
    return false;
  }
  const std::string_view kind = info.memory_kind;
  if (kind != "Load" && kind != "Store") {
    return false;
  }

  if (instruction.encoding_id == 11) {
    if (shared_memory.empty()) {
      throw std::runtime_error("xcore machine: no shared memory allocated");
    }
    if (instruction.operands.size() != 3) {
      return false;
    }
    const bool is_load = kind == "Load";
    const uint32_t address_reg = is_load ? instruction.operands[1].index
                                         : instruction.operands[0].index;
    const uint64_t offset = is_load ? instruction.operands[2].value
                                    : instruction.operands[1].value;
    const uint32_t data_reg = is_load ? instruction.operands[0].index
                                      : instruction.operands[2].index;
    for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
      if (!wave.xmsk.test(lane)) {
        continue;
      }
      const uint64_t address =
          static_cast<uint32_t>(wave.r.at(address_reg).at(lane)) + offset;
      if (address + bytes > shared_memory.size()) {
        throw std::runtime_error("xcore machine: shared access out of range");
      }
      if (is_load) {
        std::array<std::byte, 32> value{};
        std::memcpy(value.data(), shared_memory.data() + address, bytes);
        WriteVectorBytes(wave, data_reg, lane,
                         std::span<const std::byte>(value.data(), bytes));
      } else {
        std::array<std::byte, 32> value{};
        ReadVectorBytes(wave, data_reg, lane, bytes, value);
        std::memcpy(shared_memory.data() + address, value.data(), bytes);
      }
    }
    ++executed;
    wave.pc += instruction.size_bytes;
    return true;
  }

  if (instruction.encoding_id != 12) {
    return false;
  }
  const bool is_load = kind == "Load";
  const bool has_saddr =
      instruction.operands.size() >= 4 &&
      instruction.operands[is_load ? 1 : 0].kind ==
          DecodedOperandKind::ScalarReg;
  const uint64_t shared_base =
      has_saddr ? (wave.s.at(instruction.operands[is_load ? 1 : 0].index) |
                   (wave.s.at(instruction.operands[is_load ? 1 : 0].index + 1)
                    << 32u))
                : 0;
  const uint32_t address_reg =
      is_load ? instruction.operands[has_saddr ? 2 : 1].index
              : instruction.operands[has_saddr ? 1 : 0].index;
  const uint64_t offset = is_load
                              ? instruction.operands[has_saddr ? 3 : 2].value
                              : instruction.operands[has_saddr ? 2 : 1].value;
  const uint32_t data_reg = is_load ? instruction.operands[0].index
                                    : instruction.operands.back().index;
  for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
    if (!wave.xmsk.test(lane)) {
      continue;
    }
    const uint64_t vector_address =
        wave.r.at(address_reg).at(lane) |
        (wave.r.at(address_reg + 1).at(lane) << 32u);
    const uint64_t address = shared_base + vector_address + offset;
    if (is_load) {
      const auto value = ReadGlobalBytes(memory, address, bytes);
      WriteVectorBytes(wave, data_reg, lane,
                       std::span<const std::byte>(value.data(), bytes));
    } else {
      std::array<std::byte, 32> value{};
      ReadVectorBytes(wave, data_reg, lane, bytes, value);
      WriteGlobalBytes(memory, address,
                       std::span<const std::byte>(value.data(), bytes));
    }
  }
  ++executed;
  wave.pc += instruction.size_bytes;
  return true;
}

bool TryExecuteAtomic(const DecodedInstruction& instruction, WaveState& wave,
                      MemorySystem& memory, std::span<std::byte> shared_memory,
                      uint64_t& executed) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  if (!info.is_atomic || instruction.operands.size() < 3) {
    return false;
  }
  const uint32_t bits = ValueWidth(info);
  if (bits != 32 && bits != 64) {
    return false;
  }
  const uint32_t bytes = bits / 8u;
  if (instruction.encoding_id != 11 && instruction.encoding_id != 12) {
    return false;
  }

  const bool shared_segment = instruction.encoding_id == 11;
  const bool has_return = info.atomic_return;
  const auto& operands = instruction.operands;
  uint32_t address_index = 0;
  uint32_t offset_index = 1;
  uint32_t data_index = static_cast<uint32_t>(operands.size() - 1);
  uint32_t destination_index = 0;
  bool has_scalar_base = false;
  uint32_t scalar_base_index = 0;
  if (shared_segment) {
    if (has_return) {
      destination_index = 0;
      address_index = 1;
      offset_index = 2;
    } else {
      address_index = 0;
      offset_index = 1;
    }
  } else {
    destination_index = 0;
    has_scalar_base = operands.size() == 5;
    address_index = has_scalar_base ? 2u : 1u;
    offset_index = has_scalar_base ? 3u : 2u;
    scalar_base_index = has_scalar_base ? 1u : 0u;
  }

  const std::string_view operation = info.atomic_op;
  bool is_float = operation.find("F32") != std::string_view::npos ||
                  operation.find("F64") != std::string_view::npos;
  bool is_signed = operation.find("I32") != std::string_view::npos ||
                   operation.find("I64") != std::string_view::npos;
  bool cmpswap = operation.starts_with("Cmpswap");
  bool supported = cmpswap || operation.starts_with("Add") ||
                   operation.starts_with("Sub") || operation.starts_with("And") ||
                   operation.starts_with("Or") || operation.starts_with("Xor") ||
                   operation.starts_with("Min") || operation.starts_with("Max") ||
                   operation.starts_with("Swap") || operation.starts_with("Inc") ||
                   operation.starts_with("Dec");
  if (!supported || (cmpswap && (bits != 32 || shared_segment))) {
    return false;
  }

  for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
    if (!wave.xmsk.test(lane)) {
      continue;
    }
    const uint64_t scalar_base =
        has_scalar_base
            ? (wave.s.at(operands[scalar_base_index].index) |
               (wave.s.at(operands[scalar_base_index].index + 1) << 32u))
            : 0;
    const uint32_t address_reg = operands[address_index].index;
    const uint64_t vector_address =
        wave.r.at(address_reg).at(lane) |
        (wave.r.at(address_reg + 1).at(lane) << 32u);
    const uint64_t address = scalar_base + vector_address +
                             static_cast<uint64_t>(operands[offset_index].value);
    if (shared_segment) {
      if (shared_memory.empty() || address + bytes > shared_memory.size()) {
        throw std::runtime_error("xcore machine: shared atomic out of range");
      }
    }

    std::array<std::byte, 32> buffer{};
    if (shared_segment) {
      std::memcpy(buffer.data(), shared_memory.data() + address, bytes);
    } else {
      buffer = ReadGlobalBytes(memory, address, bytes);
    }
    uint64_t old_value = 0;
    std::memcpy(&old_value, buffer.data(), bytes);
    const uint64_t data =
        ReadLaneValue(operands[data_index], wave, lane, bits);

    uint64_t new_value = old_value;
    if (is_float) {
      if (bits != 32) {
        return false;
      }
      const float lhs = std::bit_cast<float>(static_cast<uint32_t>(old_value));
      const float rhs = std::bit_cast<float>(static_cast<uint32_t>(data));
      if (operation.starts_with("Add")) {
        new_value = std::bit_cast<uint32_t>(lhs + rhs);
      } else if (operation.starts_with("Max")) {
        new_value = std::bit_cast<uint32_t>(std::max(lhs, rhs));
      } else if (operation.starts_with("Min")) {
        new_value = std::bit_cast<uint32_t>(std::min(lhs, rhs));
      } else {
        return false;
      }
    } else if (cmpswap) {
      const uint64_t compare =
          ReadLaneValue(operands[data_index], wave, lane, 32);
      const uint64_t replacement =
          operands.size() > data_index + 1
              ? ReadLaneValue(operands[data_index + 1], wave, lane, 32)
              : 0;
      new_value = old_value == compare ? replacement : old_value;
    } else if (operation.starts_with("Add")) {
      new_value = old_value + data;
    } else if (operation.starts_with("Sub")) {
      new_value = old_value - data;
    } else if (operation.starts_with("And")) {
      new_value = old_value & data;
    } else if (operation.starts_with("Or")) {
      new_value = old_value | data;
    } else if (operation.starts_with("Xor")) {
      new_value = old_value ^ data;
    } else if (operation.starts_with("Swap")) {
      new_value = data;
    } else if (operation.starts_with("Inc")) {
      new_value = old_value + 1u;
    } else if (operation.starts_with("Dec")) {
      new_value = old_value - 1u;
    } else if (operation.starts_with("Min")) {
      if (is_signed) {
        const int64_t lhs = static_cast<int64_t>(
            bits == 64 ? old_value
                       : static_cast<int32_t>(static_cast<uint32_t>(old_value)));
        const int64_t rhs = static_cast<int64_t>(
            bits == 64 ? data
                       : static_cast<int32_t>(static_cast<uint32_t>(data)));
        new_value = static_cast<uint64_t>(std::min(lhs, rhs));
      } else {
        new_value = std::min(old_value, data);
      }
    } else if (operation.starts_with("Max")) {
      if (is_signed) {
        const int64_t lhs = static_cast<int64_t>(
            bits == 64 ? old_value
                       : static_cast<int32_t>(static_cast<uint32_t>(old_value)));
        const int64_t rhs = static_cast<int64_t>(
            bits == 64 ? data
                       : static_cast<int32_t>(static_cast<uint32_t>(data)));
        new_value = static_cast<uint64_t>(std::max(lhs, rhs));
      } else {
        new_value = std::max(old_value, data);
      }
    } else {
      return false;
    }

    const uint64_t width_mask = WidthMask(bits);
    new_value &= width_mask;
    std::memcpy(buffer.data(), &new_value, bytes);
    if (shared_segment) {
      std::memcpy(shared_memory.data() + address, buffer.data(), bytes);
    } else {
      WriteGlobalBytes(memory, address, std::span<const std::byte>(buffer.data(), bytes));
    }
    if (has_return) {
      WriteLaneValue(wave, destination_index, lane, old_value, bits);
    }
  }
  ++executed;
  wave.pc += instruction.size_bytes;
  return true;
}

bool TryExecuteControl(const DecodedInstruction& instruction, WaveState& wave,
                       uint64_t& executed) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  if (info.is_branch) {
    const std::string_view mnemonic = instruction.mnemonic;
    bool take = true;
    if (mnemonic.find("XMSKZ") != std::string_view::npos) {
      take = wave.xmsk.none();
    } else if (mnemonic.find("XMSKNZ") != std::string_view::npos) {
      take = wave.xmsk.any();
    } else if (mnemonic.find("CMSKZ") != std::string_view::npos) {
      take = wave.cmsk == 0;
    } else if (mnemonic.find("SMSKZ") != std::string_view::npos) {
      take = wave.smsk == 0;
    } else if (mnemonic.find("CMSKNZ") != std::string_view::npos) {
      take = wave.cmsk != 0;
    } else if (mnemonic.find("SMSKNZ") != std::string_view::npos) {
      take = wave.smsk != 0;
    }
    if (take) {
      if (instruction.branch_target_pc < 0) {
        throw std::runtime_error("xcore machine: branch target is invalid");
      }
      wave.pc = static_cast<uint64_t>(instruction.branch_target_pc);
    } else {
      wave.pc += instruction.size_bytes;
    }
    ++executed;
    return true;
  }
  if (info.is_sync || info.opcode_class == XcoreOpcodeClass::Barrier ||
      info.opcode_class == XcoreOpcodeClass::Arrive ||
      info.opcode_class == XcoreOpcodeClass::Control ||
      info.opcode_class == XcoreOpcodeClass::Special ||
      info.opcode_class == XcoreOpcodeClass::Timer ||
      info.opcode_class == XcoreOpcodeClass::CacheControl) {
    ++executed;
    wave.pc += instruction.size_bytes;
    return true;
  }
  return false;
}

void ExecuteInstruction(const DecodedInstruction& instruction,
                        WaveState& wave,
                        MemorySystem& memory,
                        std::span<std::byte> shared_memory,
                        uint64_t& executed) {
  const auto& operands = instruction.operands;
  switch (instruction.opcode) {
    case Opcode::LDU_B32:
    case Opcode::LDU_B64:
    case Opcode::LDU_B128:
    case Opcode::LDU_B256: {
      if (operands.size() < 3) {
        throw std::runtime_error("xcore machine: malformed LDU");
      }
      const uint32_t dest = operands.at(0).index;
      const uint32_t base = operands.at(1).index;
      const int64_t offset = static_cast<int64_t>(operands.at(2).value);
      const uint32_t bytes = instruction.opcode == Opcode::LDU_B256 ? 32u
                            : instruction.opcode == Opcode::LDU_B128 ? 16u
                            : instruction.opcode == Opcode::LDU_B64 ? 8u
                                                                    : 4u;
      const uint64_t address = wave.s.at(base) + static_cast<uint64_t>(offset);
      const auto buffer = ReadPoolBytes(memory, address, bytes);
      for (uint32_t index = 0; index < bytes / 4; ++index) {
        uint32_t value = 0;
        std::memcpy(&value, buffer.data() + index * 4, sizeof(value));
        wave.s.at(dest + index) = value;
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::AND_B32: {
      const uint32_t dest = operands.at(0).index;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        wave.r.at(dest).at(lane) =
            ReadLane(operands.at(1), wave, lane) & ReadLane(operands.at(2), wave, lane);
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::ADD_U32: {
      const uint32_t dest = operands.at(0).index;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const uint32_t lhs =
            static_cast<uint32_t>(ReadLane(operands.at(1), wave, lane));
        const uint32_t rhs =
            static_cast<uint32_t>(ReadLane(operands.at(2), wave, lane));
        wave.r.at(dest).at(lane) = lhs + rhs;
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::ADD_F32: {
      const uint32_t dest = operands.at(0).index;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const float lhs = std::bit_cast<float>(
            static_cast<uint32_t>(ReadLane(operands.at(1), wave, lane)));
        const float rhs = std::bit_cast<float>(
            static_cast<uint32_t>(ReadLane(operands.at(2), wave, lane)));
        wave.r.at(dest).at(lane) = std::bit_cast<uint32_t>(lhs + rhs);
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::SAND_B32:
    case Opcode::SMUL_I32: {
      const uint32_t dest = operands.at(0).index;
      const uint64_t lhs = ReadScalar(operands.at(1), wave);
      const uint64_t rhs = ReadScalar(operands.at(2), wave);
      if (instruction.opcode == Opcode::SAND_B32) {
        wave.s.at(dest) = lhs & rhs;
      } else {
        wave.s.at(dest) = static_cast<uint32_t>(
            static_cast<int32_t>(static_cast<uint32_t>(lhs)) *
            static_cast<int32_t>(static_cast<uint32_t>(rhs)));
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::CMP_LT_I32: {
      const uint32_t dest = operands.at(0).index;
      uint64_t mask = 0;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const int32_t lhs =
            static_cast<int32_t>(ReadLane(operands.at(1), wave, lane));
        const int32_t rhs =
            static_cast<int32_t>(ReadLane(operands.at(2), wave, lane));
        if (lhs < rhs) {
          mask |= (1ull << lane);
        }
      }
      wave.s.at(dest) = mask;
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::AND_XMSK: {
      const uint32_t dest = operands.at(0).index;
      const uint32_t src = operands.at(1).index;
      const uint64_t previous = wave.xmsk.to_ullong();
      wave.s.at(dest) = previous;
      wave.xmsk &= std::bitset<64>(wave.s.at(src));
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::BRA_XMSKZ: {
      ++executed;
      if (wave.xmsk.none()) {
        wave.pc = static_cast<uint64_t>(instruction.branch_target_pc);
      } else {
        wave.pc += instruction.size_bytes;
      }
      return;
    }
    case Opcode::MAD_I32: {
      const uint32_t dest = operands.at(0).index;
      const uint32_t acc_index = operands.at(3).index;
      const uint64_t accumulator =
          wave.s.at(acc_index) | (wave.s.at(acc_index + 1) << 32u);
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const int32_t lhs =
            static_cast<int32_t>(ReadLane(operands.at(1), wave, lane));
        const int32_t rhs =
            static_cast<int32_t>(ReadLane(operands.at(2), wave, lane));
        const int64_t value = static_cast<int64_t>(lhs) * rhs +
                              static_cast<int64_t>(accumulator);
        wave.r.at(dest).at(lane) =
            static_cast<uint32_t>(static_cast<uint64_t>(value) & 0xffffffffu);
        wave.r.at(dest + 1).at(lane) =
            static_cast<uint32_t>(static_cast<uint64_t>(value) >> 32u);
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::LDG_B32: {
      const uint32_t dest = operands.at(0).index;
      const uint32_t address_reg = operands.at(1).index;
      const int64_t offset = static_cast<int64_t>(operands.at(2).value);
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const uint64_t address = (wave.r.at(address_reg).at(lane) |
                                  (wave.r.at(address_reg + 1).at(lane) << 32u)) +
                                 static_cast<uint64_t>(offset);
        wave.r.at(dest).at(lane) = ReadGlobalU32(memory, address);
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::STG_B32: {
      const uint32_t address_reg = operands.at(0).index;
      const int64_t offset = static_cast<int64_t>(operands.at(1).value);
      const uint32_t data = operands.at(2).index;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const uint64_t address = (wave.r.at(address_reg).at(lane) |
                                  (wave.r.at(address_reg + 1).at(lane) << 32u)) +
                                 static_cast<uint64_t>(offset);
        WriteGlobalU32(memory, address,
                       static_cast<uint32_t>(wave.r.at(data).at(lane)));
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::MOV_B32: {
      const uint32_t dest = operands.at(0).index;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        wave.r.at(dest).at(lane) = ReadLane(operands.at(1), wave, lane);
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::FMKA_F32: {
      const uint32_t dest = operands.at(0).index;
      const uint32_t lhs_reg = operands.at(1).index;
      const uint32_t rhs_reg = operands.at(3).index;
      const float constant = std::bit_cast<float>(static_cast<uint32_t>(operands.at(2).value));
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const float lhs = std::bit_cast<float>(
            static_cast<uint32_t>(wave.r.at(lhs_reg).at(lane)));
        const float rhs = std::bit_cast<float>(
            static_cast<uint32_t>(wave.r.at(rhs_reg).at(lane)));
        wave.r.at(dest).at(lane) = std::bit_cast<uint32_t>(lhs * constant + rhs);
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::FMA_F32: {
      const uint32_t dest = operands.at(0).index;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const float src0 = std::bit_cast<float>(
            static_cast<uint32_t>(ReadLane(operands.at(1), wave, lane)));
        const float src1 = std::bit_cast<float>(
            static_cast<uint32_t>(ReadLane(operands.at(2), wave, lane)));
        const float src2 = std::bit_cast<float>(
            static_cast<uint32_t>(ReadLane(operands.at(3), wave, lane)));
        wave.r.at(dest).at(lane) = std::bit_cast<uint32_t>(src0 * src1 + src2);
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::FMAC_F32: {
      const uint32_t dest = operands.at(0).index;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const float accumulator = std::bit_cast<float>(
            static_cast<uint32_t>(wave.r.at(dest).at(lane)));
        const float src0 = std::bit_cast<float>(
            static_cast<uint32_t>(ReadLane(operands.at(1), wave, lane)));
        const float src1 = std::bit_cast<float>(
            static_cast<uint32_t>(ReadLane(operands.at(2), wave, lane)));
        wave.r.at(dest).at(lane) = std::bit_cast<uint32_t>(src0 * src1 + accumulator);
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::SHL_ADD_U32:
    case Opcode::XADD_U32: {
      const uint32_t dest = operands.at(0).index;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const uint32_t src0 = static_cast<uint32_t>(
            ReadLane(operands.at(1), wave, lane));
        const uint32_t src1 = static_cast<uint32_t>(
            ReadLane(operands.at(2), wave, lane));
        const uint32_t src2 = static_cast<uint32_t>(
            ReadLane(operands.at(3), wave, lane));
        if (instruction.opcode == Opcode::SHL_ADD_U32) {
          wave.r.at(dest).at(lane) = (src1 << (src0 & 31u)) + src2;
        } else {
          wave.r.at(dest).at(lane) = (src0 ^ src1) + src2;
        }
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::ATOM_GLOBAL_ADD_I32:
    case Opcode::ATOM_GLOBAL_ADD_U32: {
      const uint32_t rdst = operands.at(0).index;
      const uint32_t saddr = operands.at(1).index;
      const uint32_t addr_reg = operands.at(2).index;
      const int64_t offset = static_cast<int64_t>(operands.at(3).value);
      const uint32_t data_reg = operands.at(4).index;
      const uint64_t scalar_base =
          wave.s.at(saddr) | (wave.s.at(saddr + 1) << 32u);
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const uint64_t vector_offset =
            wave.r.at(addr_reg).at(lane) |
            (wave.r.at(addr_reg + 1).at(lane) << 32u);
        const uint64_t address =
            scalar_base + vector_offset + static_cast<uint64_t>(offset);
        const uint32_t old_value = ReadGlobalU32(memory, address);
        const uint32_t data = static_cast<uint32_t>(wave.r.at(data_reg).at(lane));
        WriteGlobalU32(memory, address, old_value + data);
        wave.r.at(rdst).at(lane) = old_value;
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::LDS_B32:
    case Opcode::STS_B32: {
      if (shared_memory.empty()) {
        throw std::runtime_error("xcore machine: no shared memory allocated");
      }
      if (instruction.opcode == Opcode::LDS_B32) {
        const uint32_t dest = operands.at(0).index;
        const uint32_t addr_reg = operands.at(1).index;
        const uint32_t offset = static_cast<uint32_t>(operands.at(2).value);
        for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
          if (!wave.xmsk.test(lane)) {
            continue;
          }
          const uint64_t address =
              static_cast<uint32_t>(wave.r.at(addr_reg).at(lane)) + offset;
          if (address + 4 > shared_memory.size()) {
            throw std::runtime_error("xcore machine: shared load out of range");
          }
          uint32_t value = 0;
          std::memcpy(&value, shared_memory.data() + address, sizeof(value));
          wave.r.at(dest).at(lane) = value;
        }
      } else {
        const uint32_t addr_reg = operands.at(0).index;
        const uint32_t offset = static_cast<uint32_t>(operands.at(1).value);
        const uint32_t data_reg = operands.at(2).index;
        for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
          if (!wave.xmsk.test(lane)) {
            continue;
          }
          const uint64_t address =
              static_cast<uint32_t>(wave.r.at(addr_reg).at(lane)) + offset;
          if (address + 4 > shared_memory.size()) {
            throw std::runtime_error("xcore machine: shared store out of range");
          }
          const uint32_t value = static_cast<uint32_t>(wave.r.at(data_reg).at(lane));
          std::memcpy(shared_memory.data() + address, &value, sizeof(value));
        }
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::BARRIER:
    case Opcode::SNOP:
    case Opcode::ARRIVE: {
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::ENDK: {
      ++executed;
      wave.exited = true;
      return;
    }
    default:
      if (TryExecuteAlu(instruction, wave, executed)) {
        return;
      }
      if (TryExecuteAtomic(instruction, wave, memory, shared_memory, executed)) {
        return;
      }
      if (TryExecuteMemory(instruction, wave, memory, shared_memory, executed)) {
        return;
      }
      if (TryExecuteControl(instruction, wave, executed)) {
        return;
      }
      throw std::runtime_error("xcore machine: unsupported native opcode " +
                               std::string(instruction.mnemonic));
  }
}

}  // namespace

MachineResult Machine::Run(std::span<const std::byte> text,
                           const LaunchConfig& launch,
                           const KernelAddresses& addresses,
                           MemorySystem& memory) const {
  MachineResult result;
  try {
    const BinaryDecoder decoder;
    const auto instructions = decoder.Decode(text);
    if (instructions.empty()) {
      throw std::runtime_error("xcore machine: empty code image");
    }
    const uint32_t waves_per_block =
        (launch.block_dim_x + 63u) / 64u;
    for (uint32_t block = 0; block < launch.grid_dim_x; ++block) {
      std::vector<std::byte> shared_memory(launch.shared_memory_bytes);
      for (uint32_t wave_id = 0; wave_id < waves_per_block; ++wave_id) {
        WaveState wave;
        const uint32_t first_thread = wave_id * 64u;
        wave.thread_count = launch.block_dim_x > first_thread
                                ? std::min<uint32_t>(64u, launch.block_dim_x - first_thread)
                                : 0u;
        if (wave.thread_count == 0) {
          break;
        }
        for (uint32_t lane = 0; lane < wave.thread_count; ++lane) {
          wave.xmsk.set(lane);
          wave.r.at(0).at(lane) = first_thread + lane;
        }
        wave.s.at(0) = addresses.dispatch;
        wave.s.at(2) = addresses.kernarg;
        wave.s.at(6) = block;
        wave.pc = 0;
        uint32_t steps = 0;
        while (!wave.exited) {
          if (wave.pc % 8 != 0) {
            throw std::runtime_error("xcore machine: misaligned pc");
          }
          const size_t index = static_cast<size_t>(wave.pc / 8);
          if (index >= instructions.size()) {
            throw std::runtime_error("xcore machine: pc out of range");
          }
          if (++steps > kMaxStepsPerWave) {
            throw std::runtime_error("xcore machine: instruction step limit");
          }
          ExecuteInstruction(instructions[index], wave, memory,
                             std::span<std::byte>(shared_memory.data(),
                                                  shared_memory.size()),
                             result.instructions_executed);
        }
      }
    }
  } catch (const std::exception& error) {
    result.ok = false;
    result.error = error.what();
  }
  return result;
}

}  // namespace gpu_model::xcore
