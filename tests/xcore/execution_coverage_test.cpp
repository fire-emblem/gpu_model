#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "instruction/decode/xcore/xcore_isa_table.h"
#include "state/memory/memory_system.h"
#include "xcore/xcore_machine.h"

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

uint64_t MakeWord(uint8_t encoding_id, uint16_t opcode,
                  XcoreMemorySegment segment) {
  uint32_t low = encoding_id;
  low |= static_cast<uint32_t>(opcode & OpcodeMask(encoding_id)) << 4u;
  if (encoding_id == 12) {
    low |= static_cast<uint32_t>(SegmentBits(segment)) << 27u;
  }
  return low;
}

void AppendWord(std::vector<std::byte>& text, uint64_t word) {
  for (uint32_t index = 0; index < 8; ++index) {
    text.push_back(static_cast<std::byte>((word >> (index * 8)) & 0xffu));
  }
}

TEST(ExecutionCoverageTest, EveryGoldenOpcodeHasAnExecutionPath) {
  const XcoreIsaTable* table = FindXcoreIsaTable(XcoreGeneration::Xcore1000);
  ASSERT_NE(table, nullptr);
  ASSERT_EQ(table->instructions.size(), 572u);

  size_t executed_count = 0;
  for (const XcoreInstructionDef& definition : table->instructions) {
    SCOPED_TRACE(definition.mnemonic);
    std::vector<std::byte> text;
    AppendWord(text, MakeWord(definition.encoding_id, definition.opcode,
                              definition.segment));
    AppendWord(text, 0x330u);  // ENDK

    MemorySystem memory;
    const uint64_t dispatch = memory.Allocate(MemoryPoolKind::Constant, 64);
    memory.StoreValue<uint32_t>(MemoryPoolKind::Constant, dispatch + 4, 64);
    const uint64_t kernarg = memory.Allocate(MemoryPoolKind::Kernarg, 112);
    memory.AllocateGlobal(4096);

    const Machine machine;
    const MachineResult result = machine.Run(
        text,
        LaunchConfig{.grid_dim_x = 1,
                     .block_dim_x = 64,
                     .shared_memory_bytes = 65536,
                     .user_streg_count = 6,
                     .enable_setup_of_stregs = 0x0au,
                     .wgid_x_en = true},
        KernelAddresses{.dispatch = dispatch, .kernarg = kernarg},
        memory);
    if (!result.ok) {
      EXPECT_EQ(result.error.find("unsupported native opcode"),
                std::string::npos)
          << definition.mnemonic << " (" << definition.encoding_id << "/"
          << definition.opcode << "): " << result.error;
    }
    ++executed_count;
  }
  EXPECT_EQ(executed_count, table->instructions.size());
}

}  // namespace
}  // namespace gpu_model::xcore
