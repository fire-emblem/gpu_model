#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "state/memory/memory_system.h"
#include "xcore/xcore_machine.h"

namespace {

using gpu_model::MemoryPoolKind;
using gpu_model::MemorySystem;
using gpu_model::xcore::KernelAddresses;
using gpu_model::xcore::LaunchConfig;
using gpu_model::xcore::Machine;

std::filesystem::path g_text_root = GPU_MODEL_EXAMPLES_DIR;

std::vector<std::byte> LoadText(const std::string& relative_path) {
  const std::filesystem::path path = g_text_root / relative_path;
  std::ifstream input(path, std::ios::binary);
  if (!input.good()) {
    throw std::runtime_error("cannot open " + path.string());
  }
  const std::vector<char> chars((std::istreambuf_iterator<char>(input)),
                                std::istreambuf_iterator<char>());
  std::vector<std::byte> bytes(chars.size());
  if (!chars.empty()) {
    std::memcpy(bytes.data(), chars.data(), chars.size());
  }
  return bytes;
}

struct Buffers {
  MemorySystem memory;
  uint64_t dispatch = 0;
  uint64_t kernarg = 0;
};

Buffers MakeBuffers(uint32_t block_size) {
  Buffers buffers;
  buffers.dispatch = buffers.memory.Allocate(MemoryPoolKind::Constant, 64);
  buffers.memory.StoreValue<uint32_t>(MemoryPoolKind::Constant,
                                      buffers.dispatch + 4, block_size);
  buffers.kernarg = buffers.memory.Allocate(MemoryPoolKind::Kernarg, 112);
  return buffers;
}

bool RunVecadd() {
  constexpr uint32_t kBlockSize = 256;
  constexpr uint32_t kElementCount = 16;
  Buffers buffers = MakeBuffers(kBlockSize);
  MemorySystem& memory = buffers.memory;
  const uint64_t a = memory.AllocateGlobal(kElementCount * sizeof(float));
  const uint64_t b = memory.AllocateGlobal(kElementCount * sizeof(float));
  const uint64_t c = memory.AllocateGlobal(kElementCount * sizeof(float));
  for (uint32_t index = 0; index < kElementCount; ++index) {
    memory.StoreGlobalValue<float>(a + index * sizeof(float), static_cast<float>(index));
    memory.StoreGlobalValue<float>(b + index * sizeof(float),
                                   static_cast<float>(index * 2));
  }
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 0, a);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 8, b);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 16, c);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 24,
                              kElementCount);

  const Machine machine;
  const auto result = machine.Run(
      LoadText("01-vecadd-basic/vecadd.text"),
      LaunchConfig{.grid_dim_x = 1, .block_dim_x = kBlockSize},
      KernelAddresses{.dispatch = buffers.dispatch, .kernarg = buffers.kernarg},
      memory);
  if (!result.ok) {
    std::cerr << "vecadd: " << result.error << "\n";
    return false;
  }
  for (uint32_t index = 0; index < kElementCount; ++index) {
    const float value = memory.LoadGlobalValue<float>(c + index * sizeof(float));
    if (value != static_cast<float>(index * 3)) {
      std::cerr << "vecadd mismatch at " << index << ": " << value << "\n";
      return false;
    }
  }
  return true;
}

bool RunFmaLoop() {
  constexpr uint32_t kBlockSize = 64;
  constexpr uint32_t kElementCount = 64;
  Buffers buffers = MakeBuffers(kBlockSize);
  MemorySystem& memory = buffers.memory;
  const uint64_t out = memory.AllocateGlobal(kElementCount * sizeof(float));
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 0, out);
  memory.StoreValue<float>(MemoryPoolKind::Kernarg, buffers.kernarg + 8, 2.0f);
  memory.StoreValue<float>(MemoryPoolKind::Kernarg, buffers.kernarg + 12, 3.0f);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 16,
                              kElementCount);

  const Machine machine;
  const auto result = machine.Run(
      LoadText("02-fma-loop/fma_loop.text"),
      LaunchConfig{.grid_dim_x = 1, .block_dim_x = kBlockSize},
      KernelAddresses{.dispatch = buffers.dispatch, .kernarg = buffers.kernarg},
      memory);
  if (!result.ok) {
    std::cerr << "fma_loop: " << result.error << "\n";
    return false;
  }
  for (uint32_t index = 0; index < kElementCount; ++index) {
    const float value = memory.LoadGlobalValue<float>(out + index * sizeof(float));
    if (value != 45.0f) {
      std::cerr << "fma_loop mismatch at " << index << ": " << value << "\n";
      return false;
    }
  }
  return true;
}

bool RunSharedReverse() {
  constexpr uint32_t kBlockSize = 64;
  constexpr uint32_t kElementCount = 64;
  Buffers buffers = MakeBuffers(kBlockSize);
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
  const auto result = machine.Run(
      LoadText("03-shared-reverse/shared_reverse.text"),
      LaunchConfig{.grid_dim_x = 1, .block_dim_x = kBlockSize,
                   .shared_memory_bytes = kElementCount * sizeof(float)},
      KernelAddresses{.dispatch = buffers.dispatch, .kernarg = buffers.kernarg},
      memory);
  if (!result.ok) {
    std::cerr << "shared_reverse: " << result.error << "\n";
    return false;
  }
  for (uint32_t index = 0; index < kElementCount; ++index) {
    const float value = memory.LoadGlobalValue<float>(out + index * sizeof(float));
    const float expected = static_cast<float>(kElementCount - 1 - index);
    if (value != expected) {
      std::cerr << "shared_reverse mismatch at " << index << ": " << value
                << " expected " << expected << "\n";
      return false;
    }
  }
  return true;
}

bool RunAtomicReduction() {
  constexpr uint32_t kBlockSize = 64;
  constexpr uint32_t kElementCount = 64;
  Buffers buffers = MakeBuffers(kBlockSize);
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
  const auto result = machine.Run(
      LoadText("04-atomic-reduction/atomic_reduction.text"),
      LaunchConfig{.grid_dim_x = 1, .block_dim_x = kBlockSize},
      KernelAddresses{.dispatch = buffers.dispatch, .kernarg = buffers.kernarg},
      memory);
  if (!result.ok) {
    std::cerr << "atomic_reduction: " << result.error << "\n";
    return false;
  }
  const uint32_t value = memory.LoadGlobalValue<uint32_t>(out);
  const uint32_t expected = kElementCount * (kElementCount - 1) / 2;
  if (value != expected) {
    std::cerr << "atomic_reduction mismatch: " << value << " expected " << expected
              << "\n";
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string selected = "all";
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--case" && index + 1 < argc) {
      selected = argv[++index];
    } else if (argument == "--text-dir" && index + 1 < argc) {
      g_text_root = argv[++index];
    }
  }

  struct Case {
    const char* name;
    bool (*run)();
  };
  const Case cases[] = {
      {"vecadd", &RunVecadd},
      {"fma_loop", &RunFmaLoop},
      {"shared_reverse", &RunSharedReverse},
      {"atomic_reduction", &RunAtomicReduction},
  };

  bool all_passed = true;
  for (const Case& test_case : cases) {
    if (selected != "all" && selected != test_case.name) {
      continue;
    }
    const bool passed = test_case.run();
    std::cout << "[xcore-example] case=" << test_case.name
              << " status=" << (passed ? "PASS" : "FAIL") << "\n";
    all_passed = all_passed && passed;
  }
  return all_passed ? 0 : 1;
}
