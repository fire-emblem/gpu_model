#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <vector>

#include "instruction/decode/xcore/xcore_binary_decoder.h"
#include "state/memory/memory_system.h"
#include "xcore/xcore_machine.h"

namespace gpu_model::xcore {
namespace {

std::vector<std::byte> LoadRemquofText() {
  const std::filesystem::path path =
      std::filesystem::path(GPU_MODEL_TEST_REPO_ROOT) /
      "tests/fixtures/xcore1000/remquof.text";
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

// Reproduces the CTS math_func input sequence (MT19937 seed 0, values in
// [-1, 1]) so the remquof results can be compared bit-for-bit.
std::vector<float> MakeRemquofInputs(uint32_t count) {
  std::mt19937 generator(0);
  std::vector<float> values(count);
  for (float& value : values) {
    const uint32_t raw = generator();
    const float t = static_cast<float>(static_cast<double>(raw) /
                                       static_cast<double>(0xffffffffu));
    value = (1.0f - t) * (-1.0f) + t * (1.0f);
  }
  return values;
}

// The mxcc remquof software sequence relies on fused FMA_F32/FMAC_F32. When
// those were modeled with separate multiply/add roundings, ~2% of the CTS
// inputs differed from the host by a few ULP and math_func crashed in its
// own remquo(..., nullptr) diagnostic.
TEST(FmaTest, RemquofMatchesHostFusedSequence) {
  const auto text = LoadRemquofText();
  ASSERT_EQ(text.size(), 1024u);

  const BinaryDecoder decoder;
  const auto instructions = decoder.Decode(text);
  bool has_fma = false;
  bool has_fmac = false;
  for (const DecodedInstruction& instruction : instructions) {
    has_fma = has_fma || instruction.opcode == Opcode::FMA_F32;
    has_fmac = has_fmac || instruction.opcode == Opcode::FMAC_F32;
  }
  EXPECT_TRUE(has_fma) << "fixture no longer uses FMA_F32";
  EXPECT_TRUE(has_fmac) << "fixture no longer uses FMAC_F32";

  constexpr uint32_t kPairs = 2048;
  const std::vector<float> input = MakeRemquofInputs(kPairs * 2);

  MemorySystem memory;
  const uint64_t in = memory.AllocateGlobal(input.size() * sizeof(float));
  for (size_t index = 0; index < input.size(); ++index) {
    memory.StoreGlobalValue<float>(in + index * sizeof(float), input[index]);
  }
  const uint64_t out = memory.AllocateGlobal(kPairs * sizeof(float));
  const uint64_t dispatch = memory.Allocate(MemoryPoolKind::Constant, 64);
  const uint64_t kernarg = memory.Allocate(MemoryPoolKind::Kernarg, 112);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, kernarg, in);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, kernarg + 8, out);

  const Machine machine;
  const MachineResult result = machine.Run(
      text,
      LaunchConfig{.grid_dim_x = 4,
                   .block_dim_x = 512,
                   .user_streg_count = 6,
                   .enable_setup_of_stregs = 0x0au,
                   .wgid_x_en = true},
      KernelAddresses{.dispatch = dispatch, .kernarg = kernarg},
      memory);
  ASSERT_TRUE(result.ok) << result.error;

  for (uint32_t index = 0; index < kPairs; ++index) {
    int quotient = 0;
    const float expected =
        std::remquof(input[index * 2], input[index * 2 + 1], &quotient);
    const float actual =
        memory.LoadGlobalValue<float>(out + index * sizeof(float));
    uint32_t expected_bits = 0;
    uint32_t actual_bits = 0;
    std::memcpy(&expected_bits, &expected, sizeof(expected_bits));
    std::memcpy(&actual_bits, &actual, sizeof(actual_bits));
    EXPECT_EQ(actual_bits, expected_bits) << "index=" << index;
  }
}

}  // namespace
}  // namespace gpu_model::xcore
