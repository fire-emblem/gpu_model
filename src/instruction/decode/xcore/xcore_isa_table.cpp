#include "instruction/decode/xcore/xcore_isa_table.h"

#include <algorithm>

#include "instruction/decode/xcore/internal/generated_xcore1000_isa_table.h"

namespace gpu_model {

const XcoreIsaTable* FindXcoreIsaTable(XcoreGeneration generation) {
  switch (generation) {
    case XcoreGeneration::Xcore1000:
      return &GetXcore1000IsaTable();
    case XcoreGeneration::Xcore1500:
    case XcoreGeneration::Xcore1600:
    case XcoreGeneration::Xcore2500:
      return nullptr;
  }
  return nullptr;
}

const XcoreEncodingDef* FindXcoreEncodingById(const XcoreIsaTable& table,
                                              uint8_t encoding_id) {
  for (const XcoreEncodingDef& encoding : table.encodings) {
    if (encoding.id == encoding_id) {
      return &encoding;
    }
  }
  return nullptr;
}

const XcoreInstructionDef* FindXcoreInstructionByName(const XcoreIsaTable& table,
                                                      std::string_view mnemonic) {
  for (const XcoreInstructionDef& instruction : table.instructions) {
    if (instruction.mnemonic == mnemonic) {
      return &instruction;
    }
  }
  return nullptr;
}

const XcoreInstructionDef* FindXcoreInstructionByEncodingOpcode(
    const XcoreIsaTable& table, uint8_t encoding_id, uint16_t opcode,
    XcoreMemorySegment segment) {
  const XcoreInstructionDef* fallback = nullptr;
  for (const XcoreInstructionDef& instruction : table.instructions) {
    if (instruction.encoding_id != encoding_id || instruction.opcode != opcode) {
      continue;
    }
    if (fallback == nullptr) {
      fallback = &instruction;
    }
    if (segment != XcoreMemorySegment::None &&
        instruction.segment == segment) {
      return &instruction;
    }
  }
  return fallback;
}

const XcoreOpcodeInfoDef* FindXcoreOpcodeInfo(const XcoreIsaTable& table,
                                              std::string_view mnemonic) {
  const size_t count = std::min(table.instructions.size(), table.opcode_info.size());
  for (size_t index = 0; index < count; ++index) {
    if (table.instructions[index].mnemonic == mnemonic) {
      return &table.opcode_info[index];
    }
  }
  return nullptr;
}

const XcoreOpcodeInfoDef* FindXcoreOpcodeInfoByIndex(
    const XcoreIsaTable& table, size_t instruction_index) {
  if (instruction_index >= table.opcode_info.size()) {
    return nullptr;
  }
  return &table.opcode_info[instruction_index];
}

std::string_view ToString(XcoreSemanticFamily family) {
  switch (family) {
    case XcoreSemanticFamily::Unknown:
      return "Unknown";
    case XcoreSemanticFamily::ScalarAlu:
      return "ScalarAlu";
    case XcoreSemanticFamily::ScalarCompare:
      return "ScalarCompare";
    case XcoreSemanticFamily::ScalarMemory:
      return "ScalarMemory";
    case XcoreSemanticFamily::VectorAlu:
      return "VectorAlu";
    case XcoreSemanticFamily::VectorCompare:
      return "VectorCompare";
    case XcoreSemanticFamily::VectorMemory:
      return "VectorMemory";
    case XcoreSemanticFamily::LocalDataShare:
      return "LocalDataShare";
    case XcoreSemanticFamily::Mask:
      return "Mask";
    case XcoreSemanticFamily::Branch:
      return "Branch";
    case XcoreSemanticFamily::Sync:
      return "Sync";
    case XcoreSemanticFamily::Special:
      return "Special";
    case XcoreSemanticFamily::Tensor:
      return "Tensor";
  }
  return "Unknown";
}

std::string_view ToString(XcoreMemorySegment segment) {
  switch (segment) {
    case XcoreMemorySegment::None:
      return "None";
    case XcoreMemorySegment::Generic:
      return "Generic";
    case XcoreMemorySegment::Private:
      return "Private";
    case XcoreMemorySegment::Global:
      return "Global";
    case XcoreMemorySegment::Shared:
      return "Shared";
    case XcoreMemorySegment::Scalar:
      return "Scalar";
  }
  return "None";
}

std::string_view ToString(XcoreOpcodeClass opcode_class) {
  switch (opcode_class) {
    case XcoreOpcodeClass::Other:
      return "Other";
    case XcoreOpcodeClass::Move:
      return "Move";
    case XcoreOpcodeClass::Arithmetic:
      return "Arithmetic";
    case XcoreOpcodeClass::MinMax:
      return "MinMax";
    case XcoreOpcodeClass::Bitwise:
      return "Bitwise";
    case XcoreOpcodeClass::Shift:
      return "Shift";
    case XcoreOpcodeClass::Bitfield:
      return "Bitfield";
    case XcoreOpcodeClass::BitManip:
      return "BitManip";
    case XcoreOpcodeClass::Conversion:
      return "Conversion";
    case XcoreOpcodeClass::Rounding:
      return "Rounding";
    case XcoreOpcodeClass::UnaryMath:
      return "UnaryMath";
    case XcoreOpcodeClass::Division:
      return "Division";
    case XcoreOpcodeClass::Select:
      return "Select";
    case XcoreOpcodeClass::Permute:
      return "Permute";
    case XcoreOpcodeClass::Compare:
      return "Compare";
    case XcoreOpcodeClass::Load:
      return "Load";
    case XcoreOpcodeClass::Store:
      return "Store";
    case XcoreOpcodeClass::Atomic:
      return "Atomic";
    case XcoreOpcodeClass::CacheControl:
      return "CacheControl";
    case XcoreOpcodeClass::Branch:
      return "Branch";
    case XcoreOpcodeClass::Call:
      return "Call";
    case XcoreOpcodeClass::Control:
      return "Control";
    case XcoreOpcodeClass::Special:
      return "Special";
    case XcoreOpcodeClass::Barrier:
      return "Barrier";
    case XcoreOpcodeClass::Arrive:
      return "Arrive";
    case XcoreOpcodeClass::Mask:
      return "Mask";
    case XcoreOpcodeClass::Timer:
      return "Timer";
    case XcoreOpcodeClass::Mma:
      return "Mma";
  }
  return "Other";
}

std::string_view ToString(XcoreOperandKind kind) {
  switch (kind) {
    case XcoreOperandKind::Unknown:
      return "Unknown";
    case XcoreOperandKind::ScalarReg:
      return "ScalarReg";
    case XcoreOperandKind::VectorReg:
      return "VectorReg";
    case XcoreOperandKind::MaskReg:
      return "MaskReg";
    case XcoreOperandKind::SpecialReg:
      return "SpecialReg";
    case XcoreOperandKind::Immediate:
      return "Immediate";
    case XcoreOperandKind::Predicate:
      return "Predicate";
  }
  return "Unknown";
}

}  // namespace gpu_model
