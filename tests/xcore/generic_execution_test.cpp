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

TEST(GenericExecutionTest, ExecutesGenericVectorAluAndWideGlobalStore) {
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
      LaunchConfig{.grid_dim_x = 1,
                   .block_dim_x = 64,
                   .user_streg_count = 6,
                   .enable_setup_of_stregs = 0x0au,
                   .wgid_x_en = true},
      KernelAddresses{.dispatch = dispatch, .kernarg = kernarg},
      memory);
  ASSERT_TRUE(result.ok) << result.error;
  EXPECT_EQ(memory.LoadGlobalValue<uint64_t>(out), 6u);
}

TEST(GenericExecutionTest, ExecutesShflMirrorOperandMode) {
  std::vector<std::byte> text;
  // ldu_b64 s4, s2, 0
  AppendWord(text, 4u | (1u << 4u) | (2u << 14u) | (4u << 21u));
  // mov_b32 r1, r0
  AppendWord(text, 5u | (1u << 15u) | (256ull << 32u));
  // mov_b32 r4, s4
  AppendWord(text, 5u | (4u << 15u) | (4ull << 32u));
  // mov_b32 r5, s5
  AppendWord(text, 5u | (5u << 15u) | (5ull << 32u));
  // mul_u32 r6, r0, 4
  AppendWord(text, 6u | (57u << 4u) | (132u << 15u) | (6u << 24u) |
                       (256ull << 32u));
  // add_u32 r4, r4, r6
  AppendWord(text, 6u | (7u << 4u) | (262u << 15u) | (4u << 24u) |
                       (260ull << 32u));
  // add_u32 r2, <shfl r1>, 0 with S0SEL=2 and mirror mode
  AppendWord(text, 6u | (7u << 4u) | (128u << 15u) | (2u << 13u) |
                       (2u << 24u));
  const uint64_t shfl = (0x140ull << 9u) | 1ull | (0xfull << 22u) |
                        (0xfull << 18u) | (1ull << 26u);
  AppendWord(text, shfl);
  // stg_b32 r4, 0, r2
  AppendWord(text, 12u | (10u << 4u) | (2u << 27u) |
                       (static_cast<uint64_t>((0x7fu << 16u) | (2u << 8u) | 4u)
                        << 32u));
  // endk
  AppendWord(text, 0x330u);

  MemorySystem memory;
  constexpr uint32_t kLanes = 64;
  const uint64_t out = memory.AllocateGlobal(kLanes * sizeof(uint32_t));
  const uint64_t kernarg = memory.Allocate(MemoryPoolKind::Kernarg, 8);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, kernarg, out);
  const uint64_t dispatch = memory.Allocate(MemoryPoolKind::Constant, 64);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Constant, dispatch + 4, kLanes);

  const Machine machine;
  const MachineResult result = machine.Run(
      text,
      LaunchConfig{.grid_dim_x = 1,
                   .block_dim_x = kLanes,
                   .user_streg_count = 6,
                   .enable_setup_of_stregs = 0x0au,
                   .wgid_x_en = true},
      KernelAddresses{.dispatch = dispatch, .kernarg = kernarg},
      memory);
  ASSERT_TRUE(result.ok) << result.error;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    EXPECT_EQ(memory.LoadGlobalValue<uint32_t>(out + lane * sizeof(uint32_t)),
              lane ^ 0xfu)
        << "lane=" << lane;
  }
}

TEST(GenericExecutionTest, ExecutesConstAndInlineOperandModes) {
  std::vector<std::byte> text;
  // ldu_b64 s4, s2, 0
  AppendWord(text, 4u | (1u << 4u) | (2u << 14u) | (4u << 21u));
  // mov_b32 r4, s4 / r5, s5
  AppendWord(text, 5u | (4u << 15u) | (4ull << 32u));
  AppendWord(text, 5u | (5u << 15u) | (5ull << 32u));
  // mul_u32 r6, r0, 4 / add_u32 r4, r4, r6
  AppendWord(text, 6u | (57u << 4u) | (132u << 15u) | (6u << 24u) |
                       (256ull << 32u));
  AppendWord(text, 6u | (7u << 4u) | (262u << 15u) | (4u << 24u) |
                       (260ull << 32u));
  // add_u32 r1, const 1, inline 2
  AppendWord(text, 6u | (7u << 4u) | (130u << 15u) | (1u << 13u) |
                       (1u << 24u) | (1ull << 32u));
  // stg_b32 r4, 0, r1
  AppendWord(text, 12u | (10u << 4u) | (2u << 27u) |
                       (static_cast<uint64_t>((0x7fu << 16u) | (1u << 8u) | 4u)
                        << 32u));
  // endk
  AppendWord(text, 0x330u);

  MemorySystem memory;
  constexpr uint32_t kLanes = 64;
  const uint64_t out = memory.AllocateGlobal(kLanes * sizeof(uint32_t));
  const uint64_t kernarg = memory.Allocate(MemoryPoolKind::Kernarg, 8);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, kernarg, out);
  const uint64_t dispatch = memory.Allocate(MemoryPoolKind::Constant, 64);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Constant, dispatch + 4, kLanes);

  const Machine machine;
  const MachineResult result = machine.Run(
      text,
      LaunchConfig{.grid_dim_x = 1,
                   .block_dim_x = kLanes,
                   .user_streg_count = 6,
                   .enable_setup_of_stregs = 0x0au,
                   .wgid_x_en = true},
      KernelAddresses{.dispatch = dispatch, .kernarg = kernarg},
      memory);
  ASSERT_TRUE(result.ok) << result.error;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    EXPECT_EQ(memory.LoadGlobalValue<uint32_t>(out + lane * sizeof(uint32_t)),
              3u)
        << "lane=" << lane;
  }
}

TEST(GenericExecutionTest, ExecutesStregAndMtregOperandModes) {
  std::vector<std::byte> text;
  // ldu_b64 s4, s2, 0
  AppendWord(text, 4u | (1u << 4u) | (2u << 14u) | (4u << 21u));
  // mov_b32 r4, s4 / r5, s5
  AppendWord(text, 5u | (4u << 15u) | (4ull << 32u));
  AppendWord(text, 5u | (5u << 15u) | (5ull << 32u));
  // mul_u32 r6, r0, 4 / add_u32 r4, r4, r6
  AppendWord(text, 6u | (57u << 4u) | (132u << 15u) | (6u << 24u) |
                       (256ull << 32u));
  AppendWord(text, 6u | (7u << 4u) | (262u << 15u) | (4u << 24u) |
                       (260ull << 32u));
  // smul_i32 s6, inline 2, inline 3
  AppendWord(text, 1u | (40u << 4u) | (131u << 17u) | (6u << 25u) |
                       (130ull << 32u));
  // mov_b32 r1, s6
  AppendWord(text, 5u | (1u << 15u) | (6ull << 32u));
  // stg_b32 r4, 0, r1
  AppendWord(text, 12u | (10u << 4u) | (2u << 27u) |
                       (static_cast<uint64_t>((0x7fu << 16u) | (1u << 8u) | 4u)
                        << 32u));
  // endk
  AppendWord(text, 0x330u);

  MemorySystem memory;
  constexpr uint32_t kLanes = 64;
  const uint64_t out = memory.AllocateGlobal(kLanes * sizeof(uint32_t));
  const uint64_t kernarg = memory.Allocate(MemoryPoolKind::Kernarg, 8);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, kernarg, out);
  const uint64_t dispatch = memory.Allocate(MemoryPoolKind::Constant, 64);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Constant, dispatch + 4, kLanes);

  const Machine machine;
  const MachineResult result = machine.Run(
      text,
      LaunchConfig{.grid_dim_x = 1,
                   .block_dim_x = kLanes,
                   .user_streg_count = 6,
                   .enable_setup_of_stregs = 0x0au,
                   .wgid_x_en = true},
      KernelAddresses{.dispatch = dispatch, .kernarg = kernarg},
      memory);
  ASSERT_TRUE(result.ok) << result.error;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    EXPECT_EQ(memory.LoadGlobalValue<uint32_t>(out + lane * sizeof(uint32_t)),
              6u)
        << "lane=" << lane;
  }
}

}  // namespace
}  // namespace gpu_model::xcore
