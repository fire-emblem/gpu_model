#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

#include "state/memory/memory_system.h"
#include "xcore/xcore_machine.h"

namespace gpu_model::xcore {
namespace {

std::vector<std::byte> LoadExampleText(const char* relative_path) {
  const std::filesystem::path path =
      std::filesystem::path(GPU_MODEL_TEST_REPO_ROOT) / relative_path;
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

struct LaunchBuffers {
  MemorySystem memory;
  uint64_t dispatch = 0;
  uint64_t kernarg = 0;
};

LaunchBuffers MakeLaunchBuffers(uint32_t block_size,
                                uint32_t kernarg_size = 112) {
  LaunchBuffers buffers;
  buffers.dispatch = buffers.memory.Allocate(MemoryPoolKind::Constant, 64);
  buffers.memory.StoreValue<uint32_t>(MemoryPoolKind::Constant,
                                      buffers.dispatch + 4, block_size);
  buffers.kernarg = buffers.memory.Allocate(MemoryPoolKind::Kernarg, kernarg_size);
  return buffers;
}

TEST(XcoreExampleKernelsTest, FmaLoopProducesExpectedValues) {
  const auto text = LoadExampleText("examples/xcore/02-fma-loop/fma_loop.text");
  ASSERT_EQ(text.size(), 256u);
  constexpr uint32_t kBlockSize = 64;
  constexpr uint32_t kElementCount = 64;

  LaunchBuffers buffers = MakeLaunchBuffers(kBlockSize);
  MemorySystem& memory = buffers.memory;
  const uint64_t out = memory.AllocateGlobal(kElementCount * sizeof(float));
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 0, out);
  memory.StoreValue<float>(MemoryPoolKind::Kernarg, buffers.kernarg + 8, 2.0f);
  memory.StoreValue<float>(MemoryPoolKind::Kernarg, buffers.kernarg + 12, 3.0f);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 16,
                              kElementCount);

  const Machine machine;
  const MachineResult result = machine.Run(
      text,
      LaunchConfig{.grid_dim_x = 1, .block_dim_x = kBlockSize},
      KernelAddresses{.dispatch = buffers.dispatch, .kernarg = buffers.kernarg},
      memory);
  ASSERT_TRUE(result.ok) << result.error;

  for (uint32_t index = 0; index < kElementCount; ++index) {
    EXPECT_FLOAT_EQ(memory.LoadGlobalValue<float>(out + index * sizeof(float)), 45.0f)
        << "index=" << index;
  }
}

TEST(XcoreExampleKernelsTest, SharedReverseProducesReversedValues) {
  const auto text =
      LoadExampleText("examples/xcore/03-shared-reverse/shared_reverse.text");
  ASSERT_EQ(text.size(), 512u);
  constexpr uint32_t kBlockSize = 64;
  constexpr uint32_t kElementCount = 64;
  constexpr uint32_t kSharedBytes = kElementCount * sizeof(float);

  LaunchBuffers buffers = MakeLaunchBuffers(kBlockSize);
  MemorySystem& memory = buffers.memory;
  const uint64_t out = memory.AllocateGlobal(kElementCount * sizeof(float));
  const uint64_t in = memory.AllocateGlobal(kElementCount * sizeof(float));
  for (uint32_t index = 0; index < kElementCount; ++index) {
    memory.StoreGlobalValue<float>(in + index * sizeof(float),
                                   static_cast<float>(index));
  }
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 0, out);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 8, in);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 16,
                              kElementCount);

  const Machine machine;
  const MachineResult result = machine.Run(
      text,
      LaunchConfig{.grid_dim_x = 1, .block_dim_x = kBlockSize,
                   .shared_memory_bytes = kSharedBytes},
      KernelAddresses{.dispatch = buffers.dispatch, .kernarg = buffers.kernarg},
      memory);
  ASSERT_TRUE(result.ok) << result.error;

  for (uint32_t index = 0; index < kElementCount; ++index) {
    EXPECT_FLOAT_EQ(memory.LoadGlobalValue<float>(out + index * sizeof(float)),
                    static_cast<float>(kElementCount - 1 - index))
        << "index=" << index;
  }
}

TEST(XcoreExampleKernelsTest, AtomicReductionSumsAllValues) {
  const auto text =
      LoadExampleText("examples/xcore/04-atomic-reduction/atomic_reduction.text");
  ASSERT_EQ(text.size(), 256u);
  constexpr uint32_t kBlockSize = 64;
  constexpr uint32_t kElementCount = 64;

  LaunchBuffers buffers = MakeLaunchBuffers(kBlockSize);
  MemorySystem& memory = buffers.memory;
  const uint64_t out = memory.AllocateGlobal(sizeof(uint32_t));
  const uint64_t in = memory.AllocateGlobal(kElementCount * sizeof(uint32_t));
  memory.StoreGlobalValue<uint32_t>(out, 0);
  for (uint32_t index = 0; index < kElementCount; ++index) {
    memory.StoreGlobalValue<uint32_t>(in + index * sizeof(uint32_t), index);
  }
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 0, out);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 8, in);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 16,
                              kElementCount);

  const Machine machine;
  const MachineResult result = machine.Run(
      text,
      LaunchConfig{.grid_dim_x = 1, .block_dim_x = kBlockSize},
      KernelAddresses{.dispatch = buffers.dispatch, .kernarg = buffers.kernarg},
      memory);
  ASSERT_TRUE(result.ok) << result.error;
  EXPECT_EQ(memory.LoadGlobalValue<uint32_t>(out),
            kElementCount * (kElementCount - 1) / 2);
}

}  // namespace
}  // namespace gpu_model::xcore
