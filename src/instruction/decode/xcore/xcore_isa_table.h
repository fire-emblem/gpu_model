#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include "gpu_arch/xcore/xcore_generation.h"

namespace gpu_model {

struct XcoreIsaVersion {
  uint32_t major = 0;
  uint32_t minor = 0;
};

/// High-level family used by decode/lowering and coverage reporting.
enum class XcoreSemanticFamily : uint8_t {
  Unknown,
  ScalarAlu,
  ScalarCompare,
  ScalarMemory,
  VectorAlu,
  VectorCompare,
  VectorMemory,
  LocalDataShare,
  Mask,
  Branch,
  Sync,
  Special,
  Tensor,
};

/// MAP500 memory segment selector carried by GVM instructions.
enum class XcoreMemorySegment : uint8_t {
  None,
  Generic,
  Private,
  Global,
  Shared,
  Scalar,
};

/// Functional classification of one MAP500 opcode.
enum class XcoreOpcodeClass : uint8_t {
  Other,
  Move,
  Arithmetic,
  MinMax,
  Bitwise,
  Shift,
  Bitfield,
  BitManip,
  Conversion,
  Rounding,
  UnaryMath,
  Division,
  Select,
  Permute,
  Compare,
  Load,
  Store,
  Atomic,
  CacheControl,
  Branch,
  Call,
  Control,
  Special,
  Barrier,
  Arrive,
  Mask,
  Timer,
  Mma,
};

/// Data-type bitmask for opcode metadata.
enum class XcoreDataTypeMask : uint32_t {
  None = 0,
  B8 = 1u << 0,
  B16 = 1u << 1,
  B32 = 1u << 2,
  B64 = 1u << 3,
  B96 = 1u << 4,
  B128 = 1u << 5,
  B256 = 1u << 6,
  U8 = 1u << 7,
  U16 = 1u << 8,
  U24 = 1u << 9,
  U32 = 1u << 10,
  U64 = 1u << 11,
  I8 = 1u << 12,
  I16 = 1u << 13,
  I24 = 1u << 14,
  I32 = 1u << 15,
  I64 = 1u << 16,
  F16 = 1u << 17,
  F32 = 1u << 18,
  F64 = 1u << 19,
  BF16 = 1u << 20,
  TF32 = 1u << 21,
  TF64 = 1u << 22,
  U12 = 1u << 23,
  I12 = 1u << 24,
  U13 = 1u << 25,
  I13 = 1u << 26,
  U21 = 1u << 27,
  I21 = 1u << 28,
};

enum class XcoreOperandRole : uint8_t {
  Dest,
  Source,
  Constant,
};

enum class XcoreOperandKind : uint8_t {
  Unknown,
  ScalarReg,
  VectorReg,
  MaskReg,
  SpecialReg,
  Immediate,
  Predicate,
};

/// Structured operand extracted from the workbook's D0/S0/S1/K schema lines.
struct XcoreOperandInfoDef {
  XcoreOperandRole role = XcoreOperandRole::Source;
  XcoreOperandKind kind = XcoreOperandKind::Unknown;
  uint8_t register_count = 1;
  uint16_t element_width_bits = 0;
  std::string_view position;
  std::string_view kind_name;
  std::string_view data_type;
};

/// One value of a bitfield enumeration (source-register code, inline constant,
/// condition code, ...).
struct XcoreFieldValueDef {
  std::string_view code;
  std::string_view description;
};

/// One bitfield of an instruction encoding, e.g. OPCODE [12:4].
struct XcoreFieldDef {
  std::string_view name;
  uint8_t lo = 0;
  uint8_t hi = 0;
  /// Non-empty when this field reuses another field's value table
  /// (for example "SSRC0", "SRC0", or "MTREG").
  std::string_view values_ref;
  std::span<const XcoreFieldValueDef> values;
};

/// Encoding family from the golden ISA workbook (STE1, MTE2A, GVM, ...).
struct XcoreEncodingDef {
  uint8_t id = 0xFF;
  std::string_view name;
  std::span<const XcoreFieldDef> fields;
};

/// One instruction definition from the golden ISA workbook.
struct XcoreInstructionDef {
  uint8_t encoding_id = 0xFF;
  uint16_t opcode = 0;
  uint8_t size_bytes = 8;
  XcoreSemanticFamily semantic_family = XcoreSemanticFamily::Unknown;
  XcoreMemorySegment segment = XcoreMemorySegment::None;
  bool can_follow_shfl = false;
  std::string_view mnemonic;
  std::string_view syntax;
};

/// Global opcode namespace entry from the workbook's offset/range table.
/// `global_opcode = base + local opcode` for encodings listed here.
struct XcoreOpcodeRangeDef {
  uint8_t encoding_id = 0xFF;
  uint16_t base = 0;
  uint16_t min_global = 0;
  uint16_t max_global = 0;
};

/// Detailed opcode metadata generated from the workbook syntax/pseudocode.
///
/// `instruction_index` indexes XcoreIsaTable::instructions; the two arrays are
/// generated in the same sorted order.
struct XcoreOpcodeInfoDef {
  uint16_t instruction_index = 0;
  XcoreOpcodeClass opcode_class = XcoreOpcodeClass::Other;
  std::string_view operation;
  XcoreDataTypeMask data_type_mask = XcoreDataTypeMask::None;
  uint16_t element_width_bits = 0;
  uint16_t width_bits = 0;
  uint8_t operand_count = 0;
  uint8_t destination_count = 0;
  uint8_t source_count = 0;
  uint8_t packed_count = 1;
  bool is_memory = false;
  bool is_atomic = false;
  bool is_branch = false;
  bool is_sync = false;
  bool is_tensor = false;
  bool is_conversion = false;
  bool is_compare = false;
  bool is_scalar = false;
  bool is_vector = false;
  bool has_immediate = false;
  bool has_literal = false;
  bool has_mask_operand = false;
  XcoreMemorySegment memory_segment = XcoreMemorySegment::None;
  std::string_view memory_kind;
  bool atomic_return = false;
  std::string_view atomic_op;
  std::string_view branch_kind;
  std::string_view sync_kind;
  std::string_view mask_kind;
  std::string_view mma_shape;
  std::string_view mma_input_type;
  std::string_view mma_accum_type;
  std::string_view conversion;
  std::string_view compare_predicate;
  std::string_view compare_type;
  std::string_view control_kind;
  std::string_view special_kind;
  std::string_view timer_kind;
  std::span<const XcoreOperandInfoDef> operands;
};

struct XcoreIsaTable {
  std::string_view isa_name;
  XcoreIsaVersion version;
  std::span<const XcoreEncodingDef> encodings;
  std::span<const XcoreInstructionDef> instructions;
  std::span<const XcoreOpcodeRangeDef> opcode_ranges;
  std::span<const XcoreOpcodeInfoDef> opcode_info;
};

/// Returns nullptr when the generation is reserved but has no ISA table yet.
const XcoreIsaTable* FindXcoreIsaTable(XcoreGeneration generation);

const XcoreEncodingDef* FindXcoreEncodingById(const XcoreIsaTable& table,
                                              uint8_t encoding_id);

const XcoreInstructionDef* FindXcoreInstructionByName(const XcoreIsaTable& table,
                                                      std::string_view mnemonic);

/// Finds one instruction definition by its native encoding/opcode pair.
///
/// GVM aliases three memory segments on the same opcode; pass the segment
/// decoded from SEG[28:27] to disambiguate.  For non-GVM encodings the segment
/// is ignored.  When a GVM segment is supplied but no exact match exists, the
/// first definition with the same encoding/opcode is returned.
const XcoreInstructionDef* FindXcoreInstructionByEncodingOpcode(
    const XcoreIsaTable& table, uint8_t encoding_id, uint16_t opcode,
    XcoreMemorySegment segment = XcoreMemorySegment::None);

const XcoreOpcodeInfoDef* FindXcoreOpcodeInfo(const XcoreIsaTable& table,
                                              std::string_view mnemonic);

const XcoreOpcodeInfoDef* FindXcoreOpcodeInfoByIndex(
    const XcoreIsaTable& table, size_t instruction_index);

std::string_view ToString(XcoreSemanticFamily family);
std::string_view ToString(XcoreMemorySegment segment);
std::string_view ToString(XcoreOpcodeClass opcode_class);
std::string_view ToString(XcoreOperandKind kind);

}  // namespace gpu_model
