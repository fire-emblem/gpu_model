#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "instruction/decode/xcore/xcore_binary_decoder.h"
#include "instruction/decode/xcore/xcore_isa_table.h"

namespace gpu_model::xcore {
namespace {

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

std::array<std::byte, 8> MakeInstruction(uint8_t encoding_id, uint16_t opcode,
                                         XcoreMemorySegment segment,
                                         uint8_t s0sel = 0) {
  uint32_t low = encoding_id;
  low |= static_cast<uint32_t>(opcode & OpcodeMask(encoding_id)) << 4u;
  low |= static_cast<uint32_t>(s0sel & 0x3u) << 13u;
  if (encoding_id == 12) {
    low |= static_cast<uint32_t>(SegmentBits(segment)) << 27u;
  }
  std::array<std::byte, 8> bytes{};
  for (uint32_t index = 0; index < 4; ++index) {
    bytes[index] = static_cast<std::byte>((low >> (index * 8)) & 0xffu);
  }
  return bytes;
}

std::vector<std::byte> ToBytes(const std::array<std::byte, 8>& first,
                               const std::array<std::byte, 8>& second) {
  std::vector<std::byte> bytes(first.begin(), first.end());
  bytes.insert(bytes.end(), second.begin(), second.end());
  return bytes;
}

TEST(DecodeCoverageTest, TableCoversEveryGoldenInstruction) {
  const XcoreIsaTable* table = FindXcoreIsaTable(XcoreGeneration::Xcore1000);
  ASSERT_NE(table, nullptr);
  EXPECT_EQ(table->isa_name, "MAP500");
  EXPECT_EQ(table->version.major, 1u);
  EXPECT_EQ(table->version.minor, 5u);
  EXPECT_EQ(table->encodings.size(), 11u);
  EXPECT_EQ(table->instructions.size(), 572u);
  EXPECT_EQ(table->opcode_info.size(), 572u);
  EXPECT_EQ(table->opcode_ranges.size(), 5u);
}

TEST(DecodeCoverageTest, EveryOpcodeDecodesWithMetadata) {
  const XcoreIsaTable* table = FindXcoreIsaTable(XcoreGeneration::Xcore1000);
  ASSERT_NE(table, nullptr);
  const BinaryDecoder decoder;

  std::map<std::tuple<uint8_t, uint16_t, XcoreMemorySegment>, std::set<std::string>>
      names_by_key;
  for (const XcoreInstructionDef& definition : table->instructions) {
    names_by_key[{definition.encoding_id, definition.opcode, definition.segment}]
        .insert(std::string(definition.mnemonic));
  }

  size_t decoded_count = 0;
  for (size_t index = 0; index < table->instructions.size(); ++index) {
    const XcoreInstructionDef& definition = table->instructions[index];
    const auto word =
        MakeInstruction(definition.encoding_id, definition.opcode,
                        definition.segment);
    const auto instructions =
        decoder.Decode(std::span<const std::byte>(word.data(), word.size()));
    ASSERT_EQ(instructions.size(), 1u)
        << definition.mnemonic << " (" << definition.encoding_id << "/"
        << definition.opcode << ")";
    const DecodedInstruction& instruction = instructions.front();
    EXPECT_EQ(instruction.encoding_id, definition.encoding_id);
    EXPECT_EQ(instruction.encoding_opcode, definition.opcode);
    EXPECT_NE(instruction.definition, nullptr);
    EXPECT_NE(instruction.info, nullptr);
    const auto key = std::make_tuple(definition.encoding_id, definition.opcode,
                                     definition.segment);
    EXPECT_TRUE(names_by_key[key].count(std::string(instruction.mnemonic)) == 1)
        << definition.mnemonic << " decoded as " << instruction.mnemonic;
    const XcoreOpcodeInfoDef* by_index =
        FindXcoreOpcodeInfoByIndex(*table, instruction.instruction_index);
    EXPECT_EQ(by_index, instruction.info);
    ++decoded_count;
  }
  EXPECT_EQ(decoded_count, table->instructions.size());
}

TEST(DecodeCoverageTest, GvmSegmentSelectsTheCorrectDefinition) {
  const XcoreIsaTable* table = FindXcoreIsaTable(XcoreGeneration::Xcore1000);
  ASSERT_NE(table, nullptr);
  const XcoreInstructionDef* global =
      FindXcoreInstructionByEncodingOpcode(*table, 12, 4,
                                           XcoreMemorySegment::Global);
  const XcoreInstructionDef* private_ =
      FindXcoreInstructionByEncodingOpcode(*table, 12, 4,
                                           XcoreMemorySegment::Private);
  const XcoreInstructionDef* generic =
      FindXcoreInstructionByEncodingOpcode(*table, 12, 4,
                                           XcoreMemorySegment::Generic);
  ASSERT_NE(global, nullptr);
  ASSERT_NE(private_, nullptr);
  ASSERT_NE(generic, nullptr);
  EXPECT_EQ(global->mnemonic, "LDG_B32");
  EXPECT_EQ(private_->mnemonic, "LDP_B32");
  EXPECT_EQ(generic->mnemonic, "LDX_B32");
}

TEST(DecodeCoverageTest, ShflExtensionProducesSixteenByteInstruction) {
  const XcoreIsaTable* table = FindXcoreIsaTable(XcoreGeneration::Xcore1000);
  ASSERT_NE(table, nullptr);
  const XcoreInstructionDef* add =
      FindXcoreInstructionByName(*table, "ADD_U32");
  ASSERT_NE(add, nullptr);
  ASSERT_TRUE(add->can_follow_shfl);

  const auto base =
      MakeInstruction(add->encoding_id, add->opcode, add->segment,
                      /*s0sel=*/2);
  const std::array<std::byte, 8> shfl_word{};
  const auto bytes = ToBytes(base, shfl_word);

  const BinaryDecoder decoder;
  const auto instructions =
      decoder.Decode(std::span<const std::byte>(bytes.data(), bytes.size()));
  ASSERT_EQ(instructions.size(), 1u);
  EXPECT_EQ(instructions[0].mnemonic, "ADD_U32");
  EXPECT_TRUE(instructions[0].has_shfl_extension);
  EXPECT_EQ(instructions[0].size_bytes, 16u);
  EXPECT_EQ(instructions[0].shfl_word, 0u);
}

TEST(DecodeCoverageTest, SkipsZeroPaddingBetweenCodeRegionsWhenRequested) {
  std::vector<std::byte> text;
  const auto endk = MakeInstruction(0, 51, XcoreMemorySegment::None);
  text.insert(text.end(), endk.begin(), endk.end());
  text.insert(text.end(), 8, std::byte{0});  // inter-function padding
  text.insert(text.end(), endk.begin(), endk.end());

  const BinaryDecoder decoder;
  EXPECT_EQ(decoder.Decode(text).size(), 1u);
  const auto padded = decoder.Decode(text, /*skip_zero_padding=*/true);
  ASSERT_EQ(padded.size(), 2u);
  EXPECT_EQ(padded[0].pc, 0u);
  EXPECT_EQ(padded[1].pc, 16u);
}

}  // namespace
}  // namespace gpu_model::xcore
