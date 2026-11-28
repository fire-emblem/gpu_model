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

TEST(ExampleKernelsTest, FmaLoopProducesExpectedValues) {
  const auto text = LoadExampleText("examples/02-fma-loop/fma_loop.text");
  ASSERT_EQ(text.size(), 512u);
  constexpr uint32_t kBlockSize = 128;
  constexpr uint32_t kElementCount = 257;
  constexpr uint32_t kGridSize = 3;
  constexpr uint32_t kIterations = 7;

  LaunchBuffers buffers = MakeLaunchBuffers(kBlockSize);
  MemorySystem& memory = buffers.memory;
  const uint64_t a = memory.AllocateGlobal(kElementCount * sizeof(float));
  const uint64_t b = memory.AllocateGlobal(kElementCount * sizeof(float));
  const uint64_t c = memory.AllocateGlobal(kElementCount * sizeof(float));
  for (uint32_t index = 0; index < kElementCount; ++index) {
    memory.StoreGlobalValue<float>(a + index * sizeof(float),
                                   1.0f + 0.001f * static_cast<float>(index));
    memory.StoreGlobalValue<float>(b + index * sizeof(float),
                                   2.0f + 0.002f * static_cast<float>(index));
    memory.StoreGlobalValue<float>(c + index * sizeof(float), -1.0f);
  }
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 0, a);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 8, b);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 16, c);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 24,
                              kElementCount);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 28,
                              kIterations);

  const Machine machine;
  const MachineResult result = machine.Run(
      text,
      LaunchConfig{.grid_dim_x = kGridSize,
                   .block_dim_x = kBlockSize,
                   .user_streg_count = 6,
                   .enable_setup_of_stregs = 0x0au,
                   .wgid_x_en = true},
      KernelAddresses{.dispatch = buffers.dispatch, .kernarg = buffers.kernarg},
      memory);
  ASSERT_TRUE(result.ok) << result.error;

  for (uint32_t index = 0; index < kElementCount; ++index) {
    const float x = 1.0f + 0.001f * static_cast<float>(index);
    const float y = 2.0f + 0.002f * static_cast<float>(index);
    float expected = 0.0f;
    for (uint32_t iteration = 0; iteration < kIterations; ++iteration) {
      expected = expected * x + y;
    }
    EXPECT_NEAR(memory.LoadGlobalValue<float>(c + index * sizeof(float)),
                expected, 1e-5f)
        << "index=" << index;
  }
}

TEST(ExampleKernelsTest, SharedReverseProducesReversedValues) {
  const auto text =
      LoadExampleText("examples/03-shared-reverse/shared_reverse.text");
  ASSERT_EQ(text.size(), 512u);
  constexpr uint32_t kBlockSize = 64;
  constexpr uint32_t kElementCount = 128;
  constexpr uint32_t kGridSize = 2;

  LaunchBuffers buffers = MakeLaunchBuffers(kBlockSize);
  MemorySystem& memory = buffers.memory;
  const uint64_t out = memory.AllocateGlobal(kElementCount * sizeof(int32_t));
  const uint64_t in = memory.AllocateGlobal(kElementCount * sizeof(int32_t));
  for (uint32_t index = 0; index < kElementCount; ++index) {
    memory.StoreGlobalValue<int32_t>(in + index * sizeof(int32_t),
                                     static_cast<int32_t>(index + 1));
    memory.StoreGlobalValue<int32_t>(out + index * sizeof(int32_t), -1);
  }
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 0, in);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 8, out);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 16,
                              kElementCount);

  const Machine machine;
  const MachineResult result = machine.Run(
      text,
      LaunchConfig{.grid_dim_x = kGridSize,
                   .block_dim_x = kBlockSize,
                   .shared_memory_bytes = kBlockSize * sizeof(int32_t),
                   .user_streg_count = 6,
                   .enable_setup_of_stregs = 0x0au,
                   .wgid_x_en = true},
      KernelAddresses{.dispatch = buffers.dispatch, .kernarg = buffers.kernarg},
      memory);
  ASSERT_TRUE(result.ok) << result.error;

  for (uint32_t block = 0; block < kGridSize; ++block) {
    const uint32_t base = block * kBlockSize;
    for (uint32_t lane = 0; lane < kBlockSize; ++lane) {
      const int32_t expected = static_cast<int32_t>(base + (63 - lane) + 1);
      EXPECT_EQ(memory.LoadGlobalValue<int32_t>(
                    out + (base + lane) * sizeof(int32_t)),
                expected)
          << "index=" << (base + lane);
    }
  }
}

TEST(ExampleKernelsTest, AtomicReductionCountsAllThreads) {
  const auto text =
      LoadExampleText("examples/04-atomic-reduction/atomic_reduction.text");
  ASSERT_EQ(text.size(), 256u);
  constexpr uint32_t kBlockSize = 128;
  constexpr uint32_t kElementCount = 257;
  constexpr uint32_t kGridSize = 3;

  LaunchBuffers buffers = MakeLaunchBuffers(kBlockSize);
  MemorySystem& memory = buffers.memory;
  const uint64_t out = memory.AllocateGlobal(sizeof(uint32_t));
  memory.StoreGlobalValue<uint32_t>(out, 0);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 0, out);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 8,
                              kElementCount);

  const Machine machine;
  const MachineResult result = machine.Run(
      text,
      LaunchConfig{.grid_dim_x = kGridSize,
                   .block_dim_x = kBlockSize,
                   .user_streg_count = 6,
                   .enable_setup_of_stregs = 0x0au,
                   .wgid_x_en = true},
      KernelAddresses{.dispatch = buffers.dispatch, .kernarg = buffers.kernarg},
      memory);
  ASSERT_TRUE(result.ok) << result.error;
  EXPECT_EQ(memory.LoadGlobalValue<uint32_t>(out), kElementCount);
}

}  // namespace
}  // namespace gpu_model::xcore
