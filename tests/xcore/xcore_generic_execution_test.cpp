#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include "state/memory/memory_system.h"
#include "xcore/xcore_machine.h"

namespace gpu_model::xcore {
namespace {

void AppendWord(std::vector<std::byte>& text, uint64_t word) {
  for (uint32_t index = 0; index < 8; ++index) {
    text.push_back(static_cast<std::byte>((word >> (index * 8)) & 0xffu));
  }
}

TEST(XcoreGenericExecutionTest, ExecutesGenericVectorAluAndWideGlobalStore) {
  std::vector<std::byte> text;
  // ldu_b64 s4, s2, 0
  AppendWord(text, 4u | (1u << 4u) | (2u << 14u) | (4u << 21u));
  // mov_b32 r2, s4
  AppendWord(text, 5u | (2u << 15u) | (4ull << 32u));
  // mov_b32 r3, s5
  AppendWord(text, 5u | (3u << 15u) | (5ull << 32u));
  // mul_u32 r4, 2, 3  (MTE2A opcode 57, generic ALU path)
  AppendWord(text, 6u | (57u << 4u) | (131u << 15u) | (4u << 24u) |
                       (130ull << 32u));
  // stg_b64 r2, 0, r4  (GVM global opcode 11, width 64)
  AppendWord(text, 12u | (11u << 4u) | (2u << 27u) |
                       (static_cast<uint64_t>((0x7fu << 16u) | (4u << 8u) | 2u)
                        << 32u));
  // endk
  AppendWord(text, 0x330u);

  MemorySystem memory;
  const uint64_t out = memory.AllocateGlobal(sizeof(uint64_t));
  const uint64_t kernarg = memory.Allocate(MemoryPoolKind::Kernarg, 8);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, kernarg, out);
  const uint64_t dispatch = memory.Allocate(MemoryPoolKind::Constant, 64);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Constant, dispatch + 4, 64);

  const Machine machine;
  const MachineResult result = machine.Run(
      text,
      LaunchConfig{.grid_dim_x = 1, .block_dim_x = 64},
      KernelAddresses{.dispatch = dispatch, .kernarg = kernarg},
      memory);
  ASSERT_TRUE(result.ok) << result.error;
  EXPECT_EQ(memory.LoadGlobalValue<uint64_t>(out), 6u);
}

}  // namespace
}  // namespace gpu_model::xcore
