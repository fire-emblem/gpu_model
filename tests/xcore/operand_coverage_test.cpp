#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "instruction/decode/xcore/xcore_binary_decoder.h"
#include "instruction/decode/xcore/xcore_isa_table.h"
#include "state/memory/memory_system.h"
#include "xcore/xcore_machine.h"

namespace gpu_model::xcore {
namespace {

enum class OperandClass { Streg, Mtreg, Inline, Const, Shuffle };

const char* ClassName(OperandClass operand_class) {
  switch (operand_class) {
    case OperandClass::Streg:
      return "streg";
    case OperandClass::Mtreg:
      return "mtreg";
    case OperandClass::Inline:
      return "inline";
    case OperandClass::Const:
      return "const";
    case OperandClass::Shuffle:
      return "shuffle";
  }
  return "unknown";
}

uint16_t OpcodeMask(uint8_t encoding_id) {
  if (encoding_id == 11) {
    return 0x7f;
  }
  if (encoding_id == 8) {
    return 0x7;
  }
  return 0x1ff;
}

uint8_t SegmentBits(XcoreMemorySegment segment) {
  switch (segment) {
    case XcoreMemorySegment::Generic:
      return 0;
    case XcoreMemorySegment::Private:
      return 1;
    case XcoreMemorySegment::Global:
      return 2;
    default:
      return 0;
  }
}

uint32_t SourceCode(OperandClass operand_class) {
  switch (operand_class) {
    case OperandClass::Streg:
      return 7;
    case OperandClass::Mtreg:
      return 263;  // r7
    case OperandClass::Inline:
      return 135;  // inline 7
    case OperandClass::Const:
      return 7;
    case OperandClass::Shuffle:
      return 7;
  }
  return 7;
}

constexpr uint64_t kConstLiteral = 0x89abcdefull;

std::optional<std::vector<std::byte>> BuildVariant(
    const XcoreInstructionDef& definition, OperandClass operand_class) {
  if (operand_class == OperandClass::Shuffle &&
      !definition.can_follow_shfl) {
    return std::nullopt;
  }
  uint64_t low = definition.encoding_id;
  low |= static_cast<uint64_t>(definition.opcode &
                               OpcodeMask(definition.encoding_id))
          << 4u;
  uint64_t high = 0;
  const uint8_t s0sel = operand_class == OperandClass::Const
                            ? 1
                            : (operand_class == OperandClass::Shuffle ? 2 : 0);
  const uint32_t source = SourceCode(operand_class);
  const uint64_t direct_register =
      operand_class == OperandClass::Mtreg ? 7u : 7u;

  switch (definition.encoding_id) {
    case 0:  // STE1
      low |= 7u << 15u;
      low |= static_cast<uint64_t>(s0sel) << 13u;
      high = operand_class == OperandClass::Const ? kConstLiteral : source;
      break;
    case 1:  // STE2A
      low |= 7u << 25u;
      low |= static_cast<uint64_t>(source) << 17u;
      low |= static_cast<uint64_t>(s0sel) << 13u;
      high = operand_class == OperandClass::Const ? kConstLiteral : source;
      break;
    case 2:  // STE2B
      low |= static_cast<uint64_t>(source) << 15u;
      low |= static_cast<uint64_t>(s0sel) << 13u;
      high = operand_class == OperandClass::Const ? kConstLiteral : source;
      break;
    case 4:  // LDU
      low |= 7u << 21u;
      low |= 7u << 14u;
      high = operand_class == OperandClass::Const ? 0x123u : 7u;
      break;
    case 5:  // MTE1
      low |= 7u << 15u;
      low |= static_cast<uint64_t>(s0sel) << 13u;
      high = operand_class == OperandClass::Const ? kConstLiteral : source;
      break;
    case 6:  // MTE2A
      low |= 7u << 24u;
      low |= static_cast<uint64_t>(source) << 15u;
      low |= static_cast<uint64_t>(s0sel) << 13u;
      high = operand_class == OperandClass::Const ? kConstLiteral : source;
      break;
    case 7:  // MTE2B
      low |= 7u << 24u;
      low |= static_cast<uint64_t>(source) << 15u;
      low |= static_cast<uint64_t>(s0sel) << 13u;
      high = operand_class == OperandClass::Const ? kConstLiteral : source;
      break;
    case 8:  // MTE2C
      low |= direct_register << 24u;
      low |= direct_register << 16u;
      low |= direct_register << 8u;
      high = operand_class == OperandClass::Const ? kConstLiteral : 7u;
      break;
    case 9:  // MTE3
      low |= 7u << 16u;
      high |= static_cast<uint64_t>(source) << 0u;
      high |= static_cast<uint64_t>(source) << 9u;
      high |= static_cast<uint64_t>(source) << 18u;
      break;
    case 11:  // BSM
      high |= 7u << 24u;
      high |= 7u << 16u;
      high |= 7u << 8u;
      high |= 7u << 0u;
      low |= static_cast<uint64_t>(operand_class == OperandClass::Const ? 0x12u
                                                                       : 7u)
             << 16u;
      break;
    case 12:  // GVM
      low |= static_cast<uint64_t>(operand_class == OperandClass::Const ? 0x12u
                                                                       : 7u)
             << 13u;
      low |= static_cast<uint64_t>(SegmentBits(definition.segment)) << 27u;
      high |= 7u << 23u;
      high |= 7u << 16u;
      high |= 7u << 8u;
      high |= 7u << 0u;
      break;
    default:
      return std::nullopt;
  }

  std::vector<std::byte> text;
  auto append = [&](uint64_t word) {
    for (uint32_t index = 0; index < 8; ++index) {
      text.push_back(static_cast<std::byte>((word >> (index * 8)) & 0xffu));
    }
  };
  append(low | (high << 32u));
  if (operand_class == OperandClass::Shuffle) {
    const uint64_t shfl = (0x140ull << 9u) | 7ull | (0xfull << 22u) |
                          (0xfull << 18u) | (1ull << 26u);
    append(shfl);
  }
  return text;
}

void ProbeExecution(const XcoreInstructionDef& definition,
                    const std::vector<std::byte>& variant,
                    OperandClass operand_class) {
  std::vector<std::byte> program = variant;
  const uint64_t endk = 0x330u;
  for (uint32_t index = 0; index < 8; ++index) {
    program.push_back(
        static_cast<std::byte>((endk >> (index * 8u)) & 0xffu));
  }
  MemorySystem memory;
  const uint64_t dispatch = memory.Allocate(MemoryPoolKind::Constant, 64);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Constant, dispatch + 4, 64);
  const uint64_t kernarg = memory.Allocate(MemoryPoolKind::Kernarg, 112);
  memory.AllocateGlobal(4096);
  const Machine machine;
  const MachineResult result = machine.Run(
      program,
      LaunchConfig{.grid_dim_x = 1,
                   .block_dim_x = 64,
                   .shared_memory_bytes = 65536,
                   .user_streg_count = 6,
                   .enable_setup_of_stregs = 0x0au,
                   .wgid_x_en = true},
      KernelAddresses{.dispatch = dispatch, .kernarg = kernarg}, memory);
  if (!result.ok) {
    EXPECT_EQ(result.error.find("unsupported native opcode"),
              std::string::npos)
        << definition.mnemonic << " / " << ClassName(operand_class) << ": "
        << result.error;
  }
}

bool MatchesClass(const DecodedInstruction& instruction,
                  OperandClass operand_class) {
  if (operand_class == OperandClass::Shuffle) {
    return instruction.has_shfl_extension && instruction.size_bytes == 16;
  }
  for (const DecodedOperand& operand : instruction.operands) {
    if (operand_class == OperandClass::Streg &&
        operand.kind == DecodedOperandKind::ScalarReg && operand.index == 7) {
      return true;
    }
    if (operand_class == OperandClass::Mtreg &&
        operand.kind == DecodedOperandKind::VectorReg && operand.index == 7) {
      return true;
    }
    if (operand_class == OperandClass::Inline &&
        operand.kind == DecodedOperandKind::Immediate && operand.value == 7) {
      return true;
    }
    if (operand_class == OperandClass::Const &&
        operand.kind == DecodedOperandKind::Immediate &&
        (operand.value == kConstLiteral || operand.value == 0x123u ||
         operand.value == 0x12u)) {
      return true;
    }
  }
  return false;
}

TEST(OperandCoverageTest, CoversAllOperandClassesForEveryOpcode) {
  const XcoreIsaTable* table = FindXcoreIsaTable(XcoreGeneration::Xcore1000);
  ASSERT_NE(table, nullptr);
  const BinaryDecoder decoder;
  const std::array<OperandClass, 5> classes = {
      OperandClass::Streg, OperandClass::Mtreg, OperandClass::Inline,
      OperandClass::Const, OperandClass::Shuffle};
  size_t instructions_with_operands = 0;
  size_t covered_instructions = 0;
  std::array<size_t, 5> class_hits{};

  for (const XcoreInstructionDef& definition : table->instructions) {
    const XcoreOpcodeInfoDef* info =
        FindXcoreOpcodeInfo(*table, definition.mnemonic);
    ASSERT_NE(info, nullptr);
    if (info->operands.empty()) {
      continue;
    }
    ++instructions_with_operands;
    bool instruction_covered = false;
    for (size_t class_index = 0; class_index < classes.size(); ++class_index) {
      const OperandClass operand_class = classes[class_index];
      const auto text = BuildVariant(definition, operand_class);
      if (!text) {
        continue;
      }
      SCOPED_TRACE(std::string(definition.mnemonic) + " / " +
                   ClassName(operand_class));
      const auto decoded =
          decoder.Decode(std::span<const std::byte>(text->data(), text->size()));
      ASSERT_EQ(decoded.size(), 1u);
      ProbeExecution(definition, *text, operand_class);
      if (MatchesClass(decoded.front(), operand_class)) {
        ++class_hits[class_index];
        instruction_covered = true;
      }
    }
    if (instruction_covered) {
      ++covered_instructions;
    } else {
      ADD_FAILURE() << "no operand-class variant covered " << definition.mnemonic
                    << " (" << definition.encoding_id << "/"
                    << definition.opcode << ")";
    }
  }

  EXPECT_EQ(instructions_with_operands, covered_instructions);
  for (size_t index = 0; index < classes.size(); ++index) {
    EXPECT_GT(class_hits[index], 0u)
        << "operand class " << ClassName(classes[index]) << " not covered";
  }
  EXPECT_GT(class_hits[static_cast<size_t>(OperandClass::Shuffle)], 0u);
}

}  // namespace
}  // namespace gpu_model::xcore
