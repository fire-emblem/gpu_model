#include <gtest/gtest.h>

#include <string_view>

#include "instruction/decode/xcore/xcore_isa_table.h"

namespace gpu_model {
namespace {

const XcoreIsaTable& RequireXcore1000Table() {
  const XcoreIsaTable* table = FindXcoreIsaTable(XcoreGeneration::Xcore1000);
  EXPECT_NE(table, nullptr);
  return *table;
}

const XcoreFieldDef* FindField(const XcoreEncodingDef& encoding,
                               std::string_view name) {
  for (const XcoreFieldDef& field : encoding.fields) {
    if (field.name == name) {
      return &field;
    }
  }
  return nullptr;
}

TEST(XcoreIsaTableTest, LoadsXcore1000GoldenTable) {
  const XcoreIsaTable& table = RequireXcore1000Table();
  EXPECT_EQ(table.isa_name, "MAP500");
  EXPECT_EQ(table.version.major, 1u);
  EXPECT_EQ(table.version.minor, 5u);
  EXPECT_EQ(table.encodings.size(), 11u);
  EXPECT_EQ(table.instructions.size(), 572u);
}

TEST(XcoreIsaTableTest, EncodingIdsMatchGoldenLowNibbles) {
  const XcoreIsaTable& table = RequireXcore1000Table();
  const std::pair<std::string_view, uint8_t> expected[] = {
      {"STE1", 0},  {"STE2A", 1}, {"STE2B", 2}, {"LDU", 4}, {"MTE1", 5},
      {"MTE2A", 6}, {"MTE2B", 7}, {"MTE2C", 8}, {"MTE3", 9}, {"BSM", 11},
      {"GVM", 12},
  };
  for (const auto& [name, id] : expected) {
    const XcoreEncodingDef* encoding = FindXcoreEncodingById(table, id);
    ASSERT_NE(encoding, nullptr) << name;
    EXPECT_EQ(encoding->name, name);
  }
}

TEST(XcoreIsaTableTest, KnownInstructionsCarryGoldenOpcodes) {
  const XcoreIsaTable& table = RequireXcore1000Table();

  const XcoreInstructionDef* ldu_b32 = FindXcoreInstructionByName(table, "LDU_B32");
  ASSERT_NE(ldu_b32, nullptr);
  EXPECT_EQ(ldu_b32->encoding_id, 4u);
  EXPECT_EQ(ldu_b32->opcode, 0u);
  EXPECT_EQ(ldu_b32->size_bytes, 8u);

  const XcoreInstructionDef* add_f32 = FindXcoreInstructionByName(table, "ADD_F32");
  ASSERT_NE(add_f32, nullptr);
  EXPECT_EQ(add_f32->encoding_id, 6u);
  EXPECT_EQ(add_f32->opcode, 54u);

  const XcoreInstructionDef* and_xmsk = FindXcoreInstructionByName(table, "AND_XMSK");
  ASSERT_NE(and_xmsk, nullptr);
  EXPECT_EQ(and_xmsk->encoding_id, 0u);
  EXPECT_EQ(and_xmsk->opcode, 30u);

  const XcoreInstructionDef* endk = FindXcoreInstructionByName(table, "ENDK");
  ASSERT_NE(endk, nullptr);
  EXPECT_EQ(endk->encoding_id, 0u);
  EXPECT_EQ(endk->opcode, 51u);

  const XcoreInstructionDef* stg_b32 = FindXcoreInstructionByName(table, "STG_B32");
  ASSERT_NE(stg_b32, nullptr);
  EXPECT_EQ(stg_b32->encoding_id, 12u);
  EXPECT_EQ(stg_b32->opcode, 10u);
}

TEST(XcoreIsaTableTest, EncodingBitfieldsMatchGoldenWorkbook) {
  const XcoreIsaTable& table = RequireXcore1000Table();
  const XcoreEncodingDef* mte2a = FindXcoreEncodingById(table, 6);
  ASSERT_NE(mte2a, nullptr);

  const XcoreFieldDef* opcode = FindField(*mte2a, "OPCODE");
  ASSERT_NE(opcode, nullptr);
  EXPECT_EQ(opcode->lo, 4u);
  EXPECT_EQ(opcode->hi, 12u);

  const XcoreFieldDef* encoding = FindField(*mte2a, "ENCODING");
  ASSERT_NE(encoding, nullptr);
  EXPECT_EQ(encoding->lo, 0u);
  EXPECT_EQ(encoding->hi, 3u);

  const XcoreFieldDef* rdst = FindField(*mte2a, "RDST");
  ASSERT_NE(rdst, nullptr);
  EXPECT_EQ(rdst->lo, 24u);
  EXPECT_EQ(rdst->hi, 31u);
}

TEST(XcoreIsaTableTest, ReservedGenerationsHaveNoTable) {
  EXPECT_EQ(FindXcoreIsaTable(XcoreGeneration::Xcore1500), nullptr);
  EXPECT_EQ(FindXcoreIsaTable(XcoreGeneration::Xcore1600), nullptr);
  EXPECT_EQ(FindXcoreIsaTable(XcoreGeneration::Xcore2500), nullptr);
}

TEST(XcoreIsaTableTest, SemanticFamiliesAndMemorySegmentsAreClassified) {
  const XcoreIsaTable& table = RequireXcore1000Table();
  struct Expectation {
    const char* mnemonic;
    XcoreSemanticFamily family;
    XcoreMemorySegment segment;
  };
  const Expectation expectations[] = {
      {"SMUL_I32", XcoreSemanticFamily::ScalarAlu, XcoreMemorySegment::None},
      {"SCMP_LT_U32", XcoreSemanticFamily::ScalarCompare, XcoreMemorySegment::None},
      {"LDU_B32", XcoreSemanticFamily::ScalarMemory, XcoreMemorySegment::None},
      {"ADD_F32", XcoreSemanticFamily::VectorAlu, XcoreMemorySegment::None},
      {"CMP_LT_I32", XcoreSemanticFamily::VectorCompare, XcoreMemorySegment::None},
      {"LDG_B32", XcoreSemanticFamily::VectorMemory, XcoreMemorySegment::Global},
      {"LDP_B32", XcoreSemanticFamily::VectorMemory, XcoreMemorySegment::Private},
      {"LDX_B32", XcoreSemanticFamily::VectorMemory, XcoreMemorySegment::Generic},
      {"ATOM_GENERIC_ADD_U32", XcoreSemanticFamily::VectorMemory,
       XcoreMemorySegment::Generic},
      {"ATOM_GLOBAL_ADD_U32", XcoreSemanticFamily::VectorMemory,
       XcoreMemorySegment::Global},
      {"LDS_B32", XcoreSemanticFamily::LocalDataShare, XcoreMemorySegment::None},
      {"AND_XMSK", XcoreSemanticFamily::Mask, XcoreMemorySegment::None},
      {"BRA", XcoreSemanticFamily::Branch, XcoreMemorySegment::None},
      {"BARRIER", XcoreSemanticFamily::Sync, XcoreMemorySegment::None},
      {"ENDK", XcoreSemanticFamily::Special, XcoreMemorySegment::None},
      {"MMA_16X16X4F32", XcoreSemanticFamily::Tensor, XcoreMemorySegment::None},
  };
  for (const Expectation& expectation : expectations) {
    const XcoreInstructionDef* instruction =
        FindXcoreInstructionByName(table, expectation.mnemonic);
    ASSERT_NE(instruction, nullptr) << expectation.mnemonic;
    EXPECT_EQ(instruction->semantic_family, expectation.family)
        << expectation.mnemonic;
    EXPECT_EQ(instruction->segment, expectation.segment) << expectation.mnemonic;
  }
}

TEST(XcoreIsaTableTest, FieldValueTablesAndOpcodeRangesAreExposed) {
  const XcoreIsaTable& table = RequireXcore1000Table();
  EXPECT_EQ(table.opcode_ranges.size(), 5u);

  const XcoreEncodingDef* ste1 = FindXcoreEncodingById(table, 0);
  ASSERT_NE(ste1, nullptr);
  const XcoreFieldDef* ssrc0 = FindField(*ste1, "SSRC0");
  ASSERT_NE(ssrc0, nullptr);
  EXPECT_EQ(ssrc0->values.size(), 18u);
  EXPECT_EQ(ssrc0->values.front().code, "0 - 103");
  EXPECT_EQ(ssrc0->values_ref, "");

  const XcoreEncodingDef* mte2a = FindXcoreEncodingById(table, 6);
  ASSERT_NE(mte2a, nullptr);
  const XcoreFieldDef* mte2a_src0 = FindField(*mte2a, "SRC0");
  ASSERT_NE(mte2a_src0, nullptr);
  EXPECT_EQ(mte2a_src0->values.size(), 19u);
  const XcoreFieldDef* mte2a_src1 = FindField(*mte2a, "SRC1");
  ASSERT_NE(mte2a_src1, nullptr);
  EXPECT_EQ(mte2a_src1->values_ref, "MTREG");

  const XcoreEncodingDef* ste2a = FindXcoreEncodingById(table, 1);
  ASSERT_NE(ste2a, nullptr);
  const XcoreFieldDef* ste2a_ssrc1 = FindField(*ste2a, "SSRC1");
  ASSERT_NE(ste2a_ssrc1, nullptr);
  EXPECT_EQ(ste2a_ssrc1->values_ref, "SSRC0");

  const XcoreEncodingDef* mte3 = FindXcoreEncodingById(table, 9);
  ASSERT_NE(mte3, nullptr);
  const XcoreFieldDef* mte3_src1 = FindField(*mte3, "SRC1");
  ASSERT_NE(mte3_src1, nullptr);
  EXPECT_EQ(mte3_src1->values_ref, "SRC0");

  const XcoreEncodingDef* mte2c = FindXcoreEncodingById(table, 8);
  ASSERT_NE(mte2c, nullptr);
  const XcoreFieldDef* mte2c_opcode = FindField(*mte2c, "OPCODE");
  ASSERT_NE(mte2c_opcode, nullptr);
  EXPECT_EQ(mte2c_opcode->lo, 4u);
  EXPECT_EQ(mte2c_opcode->hi, 6u);

  const XcoreOpcodeRangeDef* mte2a_range = nullptr;
  const XcoreOpcodeRangeDef* mte2b_range = nullptr;
  for (const XcoreOpcodeRangeDef& range : table.opcode_ranges) {
    if (range.encoding_id == 6) {
      mte2a_range = &range;
    } else if (range.encoding_id == 7) {
      mte2b_range = &range;
    }
  }
  ASSERT_NE(mte2a_range, nullptr);
  EXPECT_EQ(mte2a_range->base, 96u);
  EXPECT_EQ(mte2a_range->min_global, 96u);
  EXPECT_EQ(mte2a_range->max_global, 383u);
  ASSERT_NE(mte2b_range, nullptr);
  EXPECT_EQ(mte2b_range->base, 768u);
}

TEST(XcoreIsaTableTest, EveryInstructionIsClassifiedAndInsideOpcodeRanges) {
  const XcoreIsaTable& table = RequireXcore1000Table();
  for (const XcoreInstructionDef& instruction : table.instructions) {
    EXPECT_FALSE(instruction.mnemonic.empty());
    EXPECT_FALSE(instruction.syntax.empty());
    EXPECT_EQ(instruction.size_bytes, 8u);
    EXPECT_NE(instruction.semantic_family, XcoreSemanticFamily::Unknown)
        << instruction.mnemonic;

    for (const XcoreOpcodeRangeDef& range : table.opcode_ranges) {
      if (range.encoding_id != instruction.encoding_id) {
        continue;
      }
      const uint32_t global_opcode = range.base + instruction.opcode;
      EXPECT_GE(global_opcode, range.min_global) << instruction.mnemonic;
      EXPECT_LE(global_opcode, range.max_global) << instruction.mnemonic;
    }
  }
}

TEST(XcoreIsaTableTest, ShflCompatibilityIsMarked) {
  const XcoreIsaTable& table = RequireXcore1000Table();
  const XcoreInstructionDef* add_f32 = FindXcoreInstructionByName(table, "ADD_F32");
  const XcoreInstructionDef* cmp_lt_i32 =
      FindXcoreInstructionByName(table, "CMP_LT_I32");
  const XcoreInstructionDef* mov_b32 = FindXcoreInstructionByName(table, "MOV_B32");
  const XcoreInstructionDef* endk = FindXcoreInstructionByName(table, "ENDK");
  const XcoreInstructionDef* lds_b32 = FindXcoreInstructionByName(table, "LDS_B32");
  ASSERT_NE(add_f32, nullptr);
  ASSERT_NE(cmp_lt_i32, nullptr);
  ASSERT_NE(mov_b32, nullptr);
  ASSERT_NE(endk, nullptr);
  ASSERT_NE(lds_b32, nullptr);
  EXPECT_TRUE(add_f32->can_follow_shfl);
  EXPECT_TRUE(cmp_lt_i32->can_follow_shfl);
  EXPECT_TRUE(mov_b32->can_follow_shfl);
  EXPECT_FALSE(endk->can_follow_shfl);
  EXPECT_FALSE(lds_b32->can_follow_shfl);
}

}  // namespace
}  // namespace gpu_model
