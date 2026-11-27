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

TEST(XcoreIsaTableTest, OpcodeInfoExposesDetailedClassification) {
  const XcoreIsaTable& table = RequireXcore1000Table();

  const XcoreOpcodeInfoDef* add_f32 = FindXcoreOpcodeInfo(table, "ADD_F32");
  ASSERT_NE(add_f32, nullptr);
  EXPECT_EQ(add_f32->opcode_class, XcoreOpcodeClass::Arithmetic);
  EXPECT_EQ(add_f32->operation, "Add");
  EXPECT_EQ(add_f32->element_width_bits, 32u);
  EXPECT_EQ(add_f32->width_bits, 32u);
  EXPECT_EQ(add_f32->operand_count, 3u);
  EXPECT_EQ(add_f32->destination_count, 1u);
  EXPECT_EQ(add_f32->source_count, 2u);
  EXPECT_TRUE(add_f32->is_vector);
  EXPECT_FALSE(add_f32->is_scalar);
  EXPECT_NE(static_cast<uint32_t>(add_f32->data_type_mask) & (1u << 18), 0u);
  ASSERT_EQ(add_f32->operands.size(), 3u);
  EXPECT_EQ(add_f32->operands[0].role, XcoreOperandRole::Dest);
  EXPECT_EQ(add_f32->operands[0].kind, XcoreOperandKind::VectorReg);
  EXPECT_EQ(add_f32->operands[0].position, "D0");
  EXPECT_EQ(add_f32->operands[0].data_type, "F32");

  const XcoreOpcodeInfoDef* ldg_b32 = FindXcoreOpcodeInfo(table, "LDG_B32");
  ASSERT_NE(ldg_b32, nullptr);
  EXPECT_EQ(ldg_b32->opcode_class, XcoreOpcodeClass::Load);
  EXPECT_EQ(ldg_b32->operation, "Load");
  EXPECT_EQ(ldg_b32->memory_segment, XcoreMemorySegment::Global);
  EXPECT_EQ(ldg_b32->memory_kind, "Load");
  EXPECT_TRUE(ldg_b32->is_memory);
  EXPECT_EQ(ldg_b32->width_bits, 32u);
  EXPECT_EQ(ldg_b32->operand_count, 4u);
  ASSERT_EQ(ldg_b32->operands.size(), 4u);
  EXPECT_EQ(ldg_b32->operands[1].kind, XcoreOperandKind::ScalarReg);
  EXPECT_EQ(ldg_b32->operands[2].kind, XcoreOperandKind::VectorReg);

  const XcoreOpcodeInfoDef* atom =
      FindXcoreOpcodeInfo(table, "ATOM_GLOBAL_ADD_U32");
  ASSERT_NE(atom, nullptr);
  EXPECT_EQ(atom->opcode_class, XcoreOpcodeClass::Atomic);
  EXPECT_EQ(atom->operation, "AtomicAddU32");
  EXPECT_EQ(atom->atomic_op, "AddU32");
  EXPECT_TRUE(atom->atomic_return);
  EXPECT_TRUE(atom->is_atomic);
  EXPECT_EQ(atom->memory_segment, XcoreMemorySegment::Global);
  EXPECT_EQ(atom->memory_kind, "Atomic");

  const XcoreOpcodeInfoDef* mma = FindXcoreOpcodeInfo(table, "MMA_16X16X4F32");
  ASSERT_NE(mma, nullptr);
  EXPECT_EQ(mma->opcode_class, XcoreOpcodeClass::Mma);
  EXPECT_EQ(mma->operation, "Mma16x16x4F32");
  EXPECT_TRUE(mma->is_tensor);
  EXPECT_EQ(mma->mma_shape, "16x16x4");
  EXPECT_EQ(mma->mma_input_type, "F32");
  EXPECT_EQ(mma->mma_accum_type, "F32");
  EXPECT_EQ(mma->width_bits, 32u);
  ASSERT_EQ(mma->operands.size(), 4u);
  EXPECT_EQ(mma->operands[0].register_count, 4u);

  const XcoreOpcodeInfoDef* cmp = FindXcoreOpcodeInfo(table, "CMP_LT_I32");
  ASSERT_NE(cmp, nullptr);
  EXPECT_EQ(cmp->opcode_class, XcoreOpcodeClass::Compare);
  EXPECT_EQ(cmp->operation, "CompareLt");
  EXPECT_TRUE(cmp->is_compare);
  EXPECT_EQ(cmp->compare_predicate, "LT");
  EXPECT_EQ(cmp->compare_type, "I32");
  ASSERT_EQ(cmp->operands.size(), 3u);
  EXPECT_EQ(cmp->operands[0].kind, XcoreOperandKind::MaskReg);

  const XcoreOpcodeInfoDef* cvt = FindXcoreOpcodeInfo(table, "CVT_I32TOF32");
  ASSERT_NE(cvt, nullptr);
  EXPECT_EQ(cvt->opcode_class, XcoreOpcodeClass::Conversion);
  EXPECT_EQ(cvt->operation, "ConvertI32ToF32");
  EXPECT_TRUE(cvt->is_conversion);
  EXPECT_EQ(cvt->conversion, "ConvertI32ToF32");

  const XcoreOpcodeInfoDef* branch = FindXcoreOpcodeInfo(table, "BRA_XMSKZ");
  ASSERT_NE(branch, nullptr);
  EXPECT_EQ(branch->opcode_class, XcoreOpcodeClass::Branch);
  EXPECT_EQ(branch->operation, "BranchXmskZero");
  EXPECT_TRUE(branch->is_branch);
  EXPECT_EQ(branch->branch_kind, "XmskZero");
  EXPECT_EQ(branch->width_bits, 0u);
  EXPECT_EQ(branch->operand_count, 1u);

  const XcoreOpcodeInfoDef* barrier = FindXcoreOpcodeInfo(table, "BARRIER");
  ASSERT_NE(barrier, nullptr);
  EXPECT_EQ(barrier->opcode_class, XcoreOpcodeClass::Barrier);
  EXPECT_TRUE(barrier->is_sync);
  EXPECT_EQ(barrier->sync_kind, "Barrier");

  const XcoreOpcodeInfoDef* snop = FindXcoreOpcodeInfo(table, "SNOP");
  ASSERT_NE(snop, nullptr);
  EXPECT_EQ(snop->opcode_class, XcoreOpcodeClass::Control);
  EXPECT_EQ(snop->control_kind, "Nop");
  EXPECT_EQ(snop->width_bits, 0u);

  const XcoreOpcodeInfoDef* pk_fma = FindXcoreOpcodeInfo(table, "PK_FMA_F32");
  ASSERT_NE(pk_fma, nullptr);
  EXPECT_EQ(pk_fma->opcode_class, XcoreOpcodeClass::Arithmetic);
  EXPECT_EQ(pk_fma->operation, "PackedFma");
  EXPECT_EQ(pk_fma->packed_count, 2u);
  EXPECT_EQ(pk_fma->width_bits, 64u);

  const XcoreOpcodeInfoDef* ldu = FindXcoreOpcodeInfo(table, "LDU_B256");
  ASSERT_NE(ldu, nullptr);
  EXPECT_EQ(ldu->opcode_class, XcoreOpcodeClass::Load);
  EXPECT_EQ(ldu->memory_segment, XcoreMemorySegment::Scalar);
  EXPECT_EQ(ldu->width_bits, 256u);

  const XcoreOpcodeInfoDef* lds = FindXcoreOpcodeInfo(table, "LDS_B32X2");
  ASSERT_NE(lds, nullptr);
  EXPECT_EQ(lds->opcode_class, XcoreOpcodeClass::Load);
  EXPECT_EQ(lds->memory_segment, XcoreMemorySegment::Shared);
  EXPECT_EQ(lds->packed_count, 2u);
  EXPECT_EQ(lds->width_bits, 64u);
}

TEST(XcoreIsaTableTest, OpcodeInfoCoversEveryInstructionInOrder) {
  const XcoreIsaTable& table = RequireXcore1000Table();
  ASSERT_EQ(table.opcode_info.size(), table.instructions.size());
  for (size_t index = 0; index < table.instructions.size(); ++index) {
    const XcoreOpcodeInfoDef& info = table.opcode_info[index];
    EXPECT_EQ(info.instruction_index, index);
    EXPECT_FALSE(table.instructions[index].mnemonic.empty());
    EXPECT_NE(info.opcode_class, XcoreOpcodeClass::Other)
        << table.instructions[index].mnemonic;
    EXPECT_FALSE(info.operation.empty()) << table.instructions[index].mnemonic;
    EXPECT_LE(info.operands.size(), info.operand_count);
    EXPECT_LE(info.destination_count + info.source_count, info.operand_count);
  }
}

TEST(XcoreIsaTableTest, UnknownOpcodeInfoIsRejected) {
  const XcoreIsaTable& table = RequireXcore1000Table();
  EXPECT_EQ(FindXcoreOpcodeInfo(table, "NOT_AN_INSTRUCTION"), nullptr);
}

}  // namespace
}  // namespace gpu_model
