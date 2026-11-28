#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

#include "gpu_arch/device/gpu_arch_spec.h"
#include "runtime/exec_engine/exec_engine.h"
#include "runtime/maca_runtime/maca_runtime.h"
#include "utils/config/kernel_arg_pack.h"

namespace gpu_model {
namespace {

std::filesystem::path FixturePath(const char* name) {
  return std::filesystem::path(GPU_MODEL_TEST_REPO_ROOT) /
         "tests/fixtures/xcore1000" / name;
}

struct KernelRun {
  uint64_t cycles = 0;
  std::vector<float> output;
};

KernelRun RunChainKernel(ExecEngine& engine, const char* fixture,
                         uint32_t block_size, uint32_t iterations,
                         ExecutionMode mode, uint32_t grid = 1) {
  MacaRuntime runtime(&engine);
  const std::vector<MacaKernel>& kernels =
      runtime.LoadModule(FixturePath(fixture));
  EXPECT_EQ(kernels.size(), 1u);
  const uint64_t element_count = static_cast<uint64_t>(grid) * block_size;
  const uint64_t out = runtime.Malloc(element_count * sizeof(float));
  std::vector<float> host(element_count, 1.0f);
  runtime.CopyToDevice(out, std::span<const float>(host));
  KernelArgPack args;
  args.PushU64(out);
  args.PushU32(iterations);
  const LaunchResult result = runtime.LaunchKernel(
      kernels.front(), LaunchConfig{.grid_dim_x = grid, .block_dim_x = block_size},
      args, mode);
  EXPECT_TRUE(result.ok) << result.error_message;
  runtime.CopyFromDevice(out, std::span<float>(host));
  return KernelRun{result.total_cycles, host};
}

TEST(CycleTimingTest, DependentChainScalesWithResultLatency) {
  ExecEngine engine;
  engine.SetIssueCycleClassOverrides(
      IssueCycleClassOverridesSpec{.vector_alu = 1});
  engine.SetIssueCycleLatencyOverrides(
      IssueCycleLatencyOverridesSpec{.vector_alu = 1});
  const KernelRun fast = RunChainKernel(engine, "dependent_chain.device.elf",
                                        64, 64, ExecutionMode::Cycle);
  engine.SetIssueCycleLatencyOverrides(
      IssueCycleLatencyOverridesSpec{.vector_alu = 8});
  const KernelRun slow = RunChainKernel(engine, "dependent_chain.device.elf",
                                        64, 64, ExecutionMode::Cycle);
  EXPECT_GT(fast.cycles, 0u);
  EXPECT_GT(slow.cycles, fast.cycles);
  EXPECT_EQ(fast.output, slow.output);
}

TEST(CycleTimingTest, IssueCadenceScalesIndependentWaves) {
  ExecEngine engine;
  engine.SetIssueCycleLatencyOverrides(
      IssueCycleLatencyOverridesSpec{.vector_alu = 1});
  engine.SetIssueCycleClassOverrides(
      IssueCycleClassOverridesSpec{.vector_alu = 1});
  const KernelRun fast = RunChainKernel(
      engine, "independent_chains.device.elf", 256, 32, ExecutionMode::Cycle);
  engine.SetIssueCycleClassOverrides(
      IssueCycleClassOverridesSpec{.vector_alu = 8});
  const KernelRun slow = RunChainKernel(
      engine, "independent_chains.device.elf", 256, 32, ExecutionMode::Cycle);
  EXPECT_GT(fast.cycles, 0u);
  EXPECT_GT(slow.cycles, fast.cycles);
  EXPECT_EQ(fast.output, slow.output);
}

TEST(CycleTimingTest, IssueWidthExploitsIndependentWaves) {
  ExecEngine engine;
  engine.SetIssueCycleClassOverrides(
      IssueCycleClassOverridesSpec{.vector_alu = 1});
  engine.SetIssueCycleLatencyOverrides(
      IssueCycleLatencyOverridesSpec{.vector_alu = 1});
  // One issue slot per class would serialize the four independent waves; the
  // per-class limit represents the PEU's VALU issue capacity.
  engine.SetCycleIssueLimits(ArchitecturalIssueLimits{.vector_alu = 4});
  engine.SetCycleIssueWidth(1);
  const KernelRun narrow = RunChainKernel(
      engine, "independent_chains.device.elf", 256, 32, ExecutionMode::Cycle);
  engine.SetCycleIssueWidth(4);
  const KernelRun wide = RunChainKernel(
      engine, "independent_chains.device.elf", 256, 32, ExecutionMode::Cycle);
  EXPECT_GT(narrow.cycles, 0u);
  EXPECT_LT(wide.cycles, narrow.cycles);
  EXPECT_EQ(narrow.output, wide.output);
}

TEST(CycleTimingTest, BlocksExecuteInParallelAcrossAps) {
  ExecEngine engine;
  const KernelRun single = RunChainKernel(
      engine, "dependent_chain.device.elf", 64, 16, ExecutionMode::Cycle, 1);
  const KernelRun multi = RunChainKernel(
      engine, "dependent_chain.device.elf", 64, 16, ExecutionMode::Cycle, 104);
  const KernelRun functional = RunChainKernel(
      engine, "dependent_chain.device.elf", 64, 16,
      ExecutionMode::Functional, 104);
  EXPECT_GT(single.cycles, 0u);
  // 104 blocks map one per AP and run concurrently, not 104x serially.
  EXPECT_LT(multi.cycles, single.cycles * 2);
  EXPECT_EQ(multi.output, functional.output);
}

TEST(CycleTimingTest, PeuWaveSharingSlowsLaterWaves) {
  ExecEngine engine;
  const KernelRun one_per_peu = RunChainKernel(
      engine, "independent_chains.device.elf", 256, 32, ExecutionMode::Cycle);
  const KernelRun shared = RunChainKernel(
      engine, "independent_chains.device.elf", 512, 32, ExecutionMode::Cycle);
  const KernelRun functional = RunChainKernel(
      engine, "independent_chains.device.elf", 512, 32,
      ExecutionMode::Functional);
  EXPECT_GT(one_per_peu.cycles, 0u);
  // A second wave on the same PEU issues more slowly than the first.
  EXPECT_GT(shared.cycles, one_per_peu.cycles);
  EXPECT_EQ(shared.output, functional.output);
}

TEST(CycleTimingTest, FunctionalAndCycleResultsMatch) {
  ExecEngine engine;
  const KernelRun functional = RunChainKernel(
      engine, "independent_chains.device.elf", 128, 16,
      ExecutionMode::Functional);
  const KernelRun cycle = RunChainKernel(
      engine, "independent_chains.device.elf", 128, 16, ExecutionMode::Cycle);
  EXPECT_EQ(functional.output, cycle.output);
}

}  // namespace
}  // namespace gpu_model
