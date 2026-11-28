#include <gtest/gtest.h>

#include <array>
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

std::vector<std::byte> LoadHashTableText() {
  const std::filesystem::path path =
      std::filesystem::path(GPU_MODEL_TEST_REPO_ROOT) /
      "tests/fixtures/xcore1000/hash_table_atomic.text";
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

// Mirrors the CTS svm_fine_grain_memory_consistency_29 insertion kernel, but
// against a host-mapped (SVM-style) buffer at its real 64-bit address.
// Covers: atomicAdd's return register, the 64-bit MAD_U32 address step, and
// atom_global_cmpswap_u64 operand order.
TEST(AtomicTest, HashInsertionUsesFullWidthPointersAndReturnValues) {
  const auto text = LoadHashTableText();
  ASSERT_EQ(text.size(), 768u);

  const BinaryDecoder decoder;
  const auto instructions = decoder.Decode(text);
  bool has_atomic_add = false;
  bool has_cmpswap = false;
  bool has_mad_u32 = false;
  for (const DecodedInstruction& instruction : instructions) {
    has_atomic_add =
        has_atomic_add || instruction.opcode == Opcode::ATOM_GLOBAL_ADD_I32;
    has_cmpswap =
        has_cmpswap || instruction.opcode == Opcode::ATOM_GLOBAL_CMPSWAP_U64;
    has_mad_u32 = has_mad_u32 || instruction.opcode == Opcode::MAD_U32;
  }
  EXPECT_TRUE(has_atomic_add) << "fixture no longer uses atomicAdd's return";
  EXPECT_TRUE(has_cmpswap) << "fixture no longer uses 64-bit cmpswap";
  EXPECT_TRUE(has_mad_u32) << "fixture no longer uses MAD_U32";

  constexpr uint32_t kBlocks = 4;
  constexpr uint32_t kThreads = 256;
  constexpr uint32_t kPixels = kBlocks * kThreads;
  constexpr uint32_t kBins = 29;
  constexpr uint32_t kNodes = kBins + kPixels;
  constexpr size_t kStorageBytes = 16 + kNodes * 16 + kPixels * 4 + 16;

  alignas(16) std::array<std::byte, kStorageBytes> storage{};
  storage.fill(std::byte{0});
  const uint64_t base = reinterpret_cast<uint64_t>(storage.data());
  const uint64_t counter_address = base;
  const uint64_t nodes_address = base + 16;
  const uint64_t input_address = nodes_address + kNodes * 16;

  const uint32_t initial_counter = kBins;
  const int64_t zero = 0;
  std::memcpy(storage.data() + (counter_address - base), &initial_counter,
              sizeof(initial_counter));
  for (uint32_t bin = 0; bin < kBins; ++bin) {
    std::memcpy(storage.data() + (nodes_address - base) + bin * 16 + 8, &zero,
                sizeof(zero));
  }
  for (uint32_t index = 0; index < kPixels; ++index) {
    const uint32_t value = index + 1;
    std::memcpy(storage.data() + (input_address - base) + index * 4, &value,
                sizeof(value));
  }

  MemorySystem memory;
  memory.MapHostRange(base, storage.data(), storage.size());
  const uint64_t dispatch = memory.Allocate(MemoryPoolKind::Constant, 64);
  const uint64_t kernarg = memory.Allocate(MemoryPoolKind::Kernarg, 112);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, kernarg + 0,
                              input_address);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, kernarg + 8,
                              nodes_address);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, kernarg + 16,
                              counter_address);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Kernarg, kernarg + 24, kBins);

  const Machine machine;
  const MachineResult result = machine.Run(
      text,
      LaunchConfig{.grid_dim_x = kBlocks,
                   .block_dim_x = kThreads,
                   .user_streg_count = 6,
                   .enable_setup_of_stregs = 0x0au,
                   .wgid_x_en = true},
      KernelAddresses{.dispatch = dispatch, .kernarg = kernarg},
      memory);
  ASSERT_TRUE(result.ok) << result.error;

  uint32_t counter = 0;
  std::memcpy(&counter, storage.data() + (counter_address - base),
              sizeof(counter));
  EXPECT_EQ(counter, kBins + kPixels);

  std::vector<char> seen(kPixels + 1, 0);
  uint32_t found = 0;
  for (uint32_t bin = 0; bin < kBins; ++bin) {
    uint64_t next = 0;
    std::memcpy(&next, storage.data() + (nodes_address - base) + bin * 16 + 8,
                sizeof(next));
    while (next != 0) {
      ASSERT_LE(found, kPixels) << "list cycle in bin " << bin;
      const uint64_t entry = next;
      ASSERT_GE(entry, nodes_address);
      ASSERT_LT(entry, nodes_address + kNodes * 16);
      const size_t node_offset = static_cast<size_t>(entry - base);
      uint32_t value = 0;
      uint64_t node_next = 0;
      std::memcpy(&value, storage.data() + node_offset, sizeof(value));
      std::memcpy(&node_next, storage.data() + node_offset + 8,
                  sizeof(node_next));
      ASSERT_GE(value, 1u);
      ASSERT_LE(value, kPixels);
      EXPECT_EQ(value % kBins, bin);
      EXPECT_EQ(seen[value], 0) << "value " << value << " inserted twice";
      seen[value] = 1;
      ++found;
      next = node_next;
    }
  }
  EXPECT_EQ(found, kPixels);
}

}  // namespace
}  // namespace gpu_model::xcore
