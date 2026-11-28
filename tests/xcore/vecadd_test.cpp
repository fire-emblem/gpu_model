#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

#include "instruction/decode/xcore/xcore_binary_decoder.h"
#include "state/memory/memory_system.h"
#include "xcore/xcore_machine.h"

namespace gpu_model::xcore {
namespace {

std::vector<std::byte> LoadVecaddText() {
  const std::filesystem::path path =
      std::filesystem::path(GPU_MODEL_TEST_REPO_ROOT) /
      "tests/fixtures/xcore1000/vecadd.text";
  std::ifstream input(path, std::ios::binary);
  EXPECT_TRUE(input.good()) << path;
  const std::vector<char> chars((std::istreambuf_iterator<char>(input)),
                                std::istreambuf_iterator<char>());
  std::vector<std::byte> bytes(chars.size());
  if (!chars.empty()) {
    std::memcpy(bytes.data(), chars.data(), chars.size());
  }
  return bytes;
}

TEST(VecaddTest, DecodesRealKernelText) {
  const auto text = LoadVecaddText();
  ASSERT_EQ(text.size(), 200u);

  const BinaryDecoder decoder;
  const auto instructions = decoder.Decode(text);
  ASSERT_EQ(instructions.size(), 25u);

  EXPECT_EQ(instructions[0].opcode, Opcode::LDU_B32);
  EXPECT_EQ(ToString(instructions[0].opcode), "LDU_B32");
  ASSERT_EQ(instructions[0].operands.size(), 3u);
  EXPECT_EQ(instructions[0].operands[0].kind, DecodedOperandKind::ScalarReg);
  EXPECT_EQ(instructions[0].operands[0].index, 0u);
  EXPECT_EQ(instructions[0].operands[1].index, 0u);
  EXPECT_EQ(instructions[0].operands[2].value, 4u);

  EXPECT_EQ(instructions[11].opcode, Opcode::BRA_XMSKZ);
  EXPECT_EQ(instructions[11].branch_target_pc, 184);
  EXPECT_EQ(instructions[24].opcode, Opcode::ENDK);
}

TEST(VecaddTest, RunsFunctionalVecadd) {
  const auto text = LoadVecaddText();
  constexpr uint32_t kElementCount = 16;
  constexpr uint32_t kBlockSize = 256;

  MemorySystem memory;
  const uint64_t a = memory.AllocateGlobal(kElementCount * sizeof(float));
  const uint64_t b = memory.AllocateGlobal(kElementCount * sizeof(float));
  const uint64_t c = memory.AllocateGlobal(kElementCount * sizeof(float));
  for (uint32_t index = 0; index < kElementCount; ++index) {
    memory.StoreGlobalValue<float>(a + index * sizeof(float), static_cast<float>(index));
    memory.StoreGlobalValue<float>(b + index * sizeof(float), static_cast<float>(index * 2));
  }

  const uint64_t dispatch = memory.Allocate(MemoryPoolKind::Constant, 64);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Constant, dispatch + 4, kBlockSize);

  const uint64_t kernarg = memory.Allocate(MemoryPoolKind::Kernarg, 112);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, kernarg + 0, a);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, kernarg + 8, b);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, kernarg + 16, c);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Kernarg, kernarg + 24, kElementCount);

  const Machine machine;
  const MachineResult result = machine.Run(
      text,
      LaunchConfig{.grid_dim_x = 1,
                   .block_dim_x = kBlockSize,
                   .user_streg_count = 6,
                   .enable_setup_of_stregs = 0x0au,
                   .wgid_x_en = true},
      KernelAddresses{.dispatch = dispatch, .kernarg = kernarg},
      memory);
  ASSERT_TRUE(result.ok) << result.error;

  for (uint32_t index = 0; index < kElementCount; ++index) {
    const float value = memory.LoadGlobalValue<float>(c + index * sizeof(float));
    EXPECT_FLOAT_EQ(value, static_cast<float>(index * 3)) << "index=" << index;
  }
}

}  // namespace
}  // namespace gpu_model::xcore
