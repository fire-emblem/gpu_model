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

std::vector<std::byte> LoadGenericPtrSharedText() {
  const std::filesystem::path path =
      std::filesystem::path(GPU_MODEL_TEST_REPO_ROOT) /
      "tests/fixtures/xcore1000/generic_ptr_shared.text";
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

bool IsScalarShiftAdd(const DecodedInstruction& instruction) {
  return instruction.opcode == Opcode::SSHL1_ADD_U32 ||
         instruction.opcode == Opcode::SSHL2_ADD_U32 ||
         instruction.opcode == Opcode::SSHL3_ADD_U32 ||
         instruction.opcode == Opcode::SSHL4_ADD_U32;
}

// Mirrors the CTS generic_address_space::generic_ptr_to_host_mem kernel: an
// extern __shared__ array indexed by the global work-item id, written by
// thread 0 and read by every thread after __syncthreads. The compiler lowers
// the global index through scalar shift-add (SSHL*_ADD_U32) instructions; if
// those drop the shift, the stores land in the wrong per-block shared window.
TEST(SharedMemoryTest, DynamicSharedIndexedByGlobalIdAcrossBlocks) {
  const auto text = LoadGenericPtrSharedText();
  ASSERT_EQ(text.size(), 768u);

  const BinaryDecoder decoder;
  const auto instructions = decoder.Decode(text);
  bool has_scalar_shift_add = false;
  for (const DecodedInstruction& instruction : instructions) {
    has_scalar_shift_add = has_scalar_shift_add || IsScalarShiftAdd(instruction);
  }
  EXPECT_TRUE(has_scalar_shift_add)
      << "fixture no longer lowers global shared indexing through SSHL*_ADD";

  constexpr uint32_t kBlocks = 4;
  constexpr uint32_t kBlockSize = 1024;
  constexpr uint32_t kElements = kBlocks * kBlockSize;

  MemorySystem memory;
  const uint64_t results = memory.AllocateGlobal(kElements * sizeof(uint32_t));
  for (uint32_t index = 0; index < kElements; ++index) {
    memory.StoreGlobalValue<uint32_t>(results + index * sizeof(uint32_t), 0);
  }
  const uint64_t dispatch = memory.Allocate(MemoryPoolKind::Constant, 64);
  const uint64_t kernarg = memory.Allocate(MemoryPoolKind::Kernarg, 112);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, kernarg, results);

  const Machine machine;
  const MachineResult result = machine.Run(
      text,
      LaunchConfig{.grid_dim_x = kBlocks,
                   .block_dim_x = kBlockSize,
                   .shared_memory_bytes = kElements * sizeof(uint32_t),
                   .user_streg_count = 6,
                   .enable_setup_of_stregs = 0x0au,
                   .wgid_x_en = true},
      KernelAddresses{.dispatch = dispatch, .kernarg = kernarg},
      memory);
  ASSERT_TRUE(result.ok) << result.error;

  for (uint32_t index = 0; index < kElements; ++index) {
    EXPECT_EQ(
        memory.LoadGlobalValue<uint32_t>(results + index * sizeof(uint32_t)),
        1u)
        << "index=" << index;
  }
}

}  // namespace
}  // namespace gpu_model::xcore
