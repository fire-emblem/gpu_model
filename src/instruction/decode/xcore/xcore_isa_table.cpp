#include "instruction/decode/xcore/xcore_isa_table.h"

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
  }
  return "None";
}

}  // namespace gpu_model
