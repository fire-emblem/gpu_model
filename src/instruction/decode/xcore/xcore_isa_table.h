#pragma once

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

struct XcoreIsaTable {
  std::string_view isa_name;
  XcoreIsaVersion version;
  std::span<const XcoreEncodingDef> encodings;
  std::span<const XcoreInstructionDef> instructions;
  std::span<const XcoreOpcodeRangeDef> opcode_ranges;
};

/// Returns nullptr when the generation is reserved but has no ISA table yet.
const XcoreIsaTable* FindXcoreIsaTable(XcoreGeneration generation);

const XcoreEncodingDef* FindXcoreEncodingById(const XcoreIsaTable& table,
                                              uint8_t encoding_id);

const XcoreInstructionDef* FindXcoreInstructionByName(const XcoreIsaTable& table,
                                                      std::string_view mnemonic);

std::string_view ToString(XcoreSemanticFamily family);
std::string_view ToString(XcoreMemorySegment segment);

}  // namespace gpu_model
