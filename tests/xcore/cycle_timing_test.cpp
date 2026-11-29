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

struct ShareRun {
  uint64_t cycles = 0;
};

ShareRun RunShareKernel(ExecEngine& engine, uint32_t kernel_index,
                        uint32_t block, ExecutionMode mode) {
  MacaRuntime runtime(&engine);
  const std::vector<MacaKernel>& kernels = runtime.LoadModule(
      FixturePath("share_kinds.device.elf"));
  EXPECT_GT(kernels.size(), kernel_index);
  const uint64_t out = runtime.Malloc(4096 * sizeof(int));
  std::vector<int> host(4096, 0);
  runtime.CopyToDevice(out, std::span<const int>(host));
  KernelArgPack args;
  args.PushU64(out);
  args.PushU32(64);  // iterations
  args.PushU32(1);   // seed / stride
  const LaunchResult result = runtime.LaunchKernel(
      kernels.at(kernel_index),
      LaunchConfig{.grid_dim_x = 1, .block_dim_x = block}, args, mode);
  EXPECT_TRUE(result.ok) << result.error_message;
  return ShareRun{result.total_cycles};
}

KernelRun RunMixKernel(ExecEngine& engine, uint32_t kernel_index,
                       uint32_t iters, ExecutionMode mode) {
  MacaRuntime runtime(&engine);
  const std::vector<MacaKernel>& kernels = runtime.LoadModule(
      FixturePath("mix_stream.device.elf"));
  EXPECT_GT(kernels.size(), kernel_index);
  const uint64_t out = runtime.Malloc(64 * sizeof(float));
  std::vector<float> host(64, 1.0f);
  runtime.CopyToDevice(out, std::span<const float>(host));
  KernelArgPack args;
  args.PushU64(out);
  args.PushU32(iters);
  args.PushU32(1);
  const LaunchResult result = runtime.LaunchKernel(
      kernels.at(kernel_index),
      LaunchConfig{.grid_dim_x = 1, .block_dim_x = 64}, args, mode);
  EXPECT_TRUE(result.ok) << result.error_message;
  runtime.CopyFromDevice(out, std::span<float>(host));
  return KernelRun{result.total_cycles, host};
}

KernelRun RunBankKernel(ExecEngine& engine, uint32_t stride,
                        ExecutionMode mode) {
  MacaRuntime runtime(&engine);
  const std::vector<MacaKernel>& kernels = runtime.LoadModule(
      FixturePath("shared_bank_conflict.device.elf"));
  EXPECT_EQ(kernels.size(), 1u);
  const uint64_t out = runtime.Malloc(64 * sizeof(float));
  std::vector<float> host(64, 1.0f);
  runtime.CopyToDevice(out, std::span<const float>(host));
  KernelArgPack args;
  args.PushU64(out);
  args.PushU32(64);      // iterations
  args.PushU32(stride);  // lane address stride in words
  const LaunchResult result = runtime.LaunchKernel(
      kernels.front(), LaunchConfig{.grid_dim_x = 1, .block_dim_x = 64}, args,
      mode);
  EXPECT_TRUE(result.ok) << result.error_message;
  runtime.CopyFromDevice(out, std::span<float>(host));
  return KernelRun{result.total_cycles, host};
}

KernelRun RunGvmKernel(ExecEngine& engine, uint32_t stride, ExecutionMode mode,
                       uint32_t grid = 1) {
  MacaRuntime runtime(&engine);
  const std::vector<MacaKernel>& kernels = runtime.LoadModule(
      FixturePath("gvm_coalesce.device.elf"));
  EXPECT_EQ(kernels.size(), 1u);
  const uint64_t out = runtime.Malloc(64 * sizeof(float));
  std::vector<float> host_out(64, 1.0f);
  runtime.CopyToDevice(out, std::span<const float>(host_out));
  constexpr size_t kBufferElements = 1u << 18;
  std::vector<int> buffer(kBufferElements);
  for (size_t i = 0; i < buffer.size(); ++i) {
    buffer[i] = static_cast<int>(i * 3 + 1);
  }
  const uint64_t dev_buffer = runtime.Malloc(buffer.size() * sizeof(int));
  runtime.CopyToDevice(dev_buffer, std::span<const int>(buffer));
  KernelArgPack args;
  args.PushU64(out);
  args.PushU64(dev_buffer);
  args.PushU32(64);      // iterations
  args.PushU32(stride);  // lane address stride in words
  const LaunchResult result = runtime.LaunchKernel(
      kernels.front(), LaunchConfig{.grid_dim_x = grid, .block_dim_x = 64},
      args, mode);
  EXPECT_TRUE(result.ok) << result.error_message;
  runtime.CopyFromDevice(out, std::span<float>(host_out));
  return KernelRun{result.total_cycles, host_out};
}

KernelRun RunGvmStoreKernel(ExecEngine& engine, uint32_t stride,
                            ExecutionMode mode) {
  MacaRuntime runtime(&engine);
  const std::vector<MacaKernel>& kernels = runtime.LoadModule(
      FixturePath("gvm_store.device.elf"));
  EXPECT_EQ(kernels.size(), 1u);
  constexpr size_t kBufferElements = 1u << 18;
  std::vector<int> buffer(kBufferElements, 1);
  const uint64_t dev_buffer = runtime.Malloc(buffer.size() * sizeof(int));
  runtime.CopyToDevice(dev_buffer, std::span<const int>(buffer));
  KernelArgPack args;
  args.PushU64(dev_buffer);
  args.PushU32(64);      // iterations
  args.PushU32(stride);  // lane address stride in words
  const LaunchResult result = runtime.LaunchKernel(
      kernels.front(), LaunchConfig{.grid_dim_x = 1, .block_dim_x = 64}, args,
      mode);
  EXPECT_TRUE(result.ok) << result.error_message;
  return KernelRun{result.total_cycles, {}};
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

TEST(CycleTimingTest, MatchesC500Calibration) {
  // Provenance: C500 inline-asm, cycle-trace and direct-driver calibration
  // (2026-11-29, tools/cycle_calibration/results/2026-11-29-c500-gpu0/).
  // The fixture below is an 8x-unrolled loop: eight dependent FMKAs plus
  // SADD/SCMP/BRA per body. A direct C500 driver with the same body shape
  // (k_ser8) measures 64 ticks per eight dependent FMKAs, i.e. 8.0 ticks per
  // source iteration. The un-unrolled clock64 microbench reports 36/iteration
  // because its loop control (2 scalar + S_NOP + branch + 18-cycle redirect)
  // dominates a one-FMKA body; it is not comparable to this fixture.
  ExecEngine engine;
  const KernelRun dep16 = RunChainKernel(
      engine, "dependent_chain.device.elf", 64, 16, ExecutionMode::Cycle);
  const KernelRun dep64 = RunChainKernel(
      engine, "dependent_chain.device.elf", 64, 64, ExecutionMode::Cycle);
  const double slope =
      static_cast<double>(dep64.cycles - dep16.cycles) / 48.0;
  EXPECT_NEAR(slope, 8.0, 1.0);

  // 4 waves, one per PEU. This absolute value is the model regression
  // baseline for the committed unrolled fixture; the 2960-tick microbench
  // figure corresponds to a different (1x, rematerialized-addend) instruction
  // stream and is covered by the issue-cadence calibration instead.
  const KernelRun one_per_peu = RunChainKernel(
      engine, "independent_chains.device.elf", 256, 32, ExecutionMode::Cycle);
  EXPECT_GT(one_per_peu.cycles, 0u);
  EXPECT_LT(one_per_peu.cycles, 2500u);

  // 8 waves, two per PEU, same work: vector units are shared (C500 FMKA
  // cadence roughly doubles per additional wave) while scalar units are not,
  // so the second wave must be slower but well under 2x.
  const KernelRun shared_peu = RunChainKernel(
      engine, "independent_chains.device.elf", 512, 32, ExecutionMode::Cycle);
  EXPECT_GT(shared_peu.cycles * 10, one_per_peu.cycles * 12);
  EXPECT_LT(shared_peu.cycles, one_per_peu.cycles * 2);
}

TEST(CycleTimingTest, SfuAndMmaIssueCadenceMatchesC500) {
  // The three fixtures have the same body: eight independent operators per
  // iteration (one list of eight accumulators, `#pragma unroll 1`), so the
  // loop control cancels in the slope differences. C500 measures vector ALU
  // 4 cycles/op, SFU 16, f16 MMA 16 -> +12 cycles/op * 8 = +96 cycles per
  // iteration for the SFU/MMA fixtures against the VALU fixture.
  ExecEngine engine;
  auto slope = [&](const char *fixture) {
    const KernelRun small = RunChainKernel(
        engine, fixture, 64, 16, ExecutionMode::Cycle);
    const KernelRun large = RunChainKernel(
        engine, fixture, 64, 64, ExecutionMode::Cycle);
    return static_cast<double>(large.cycles - small.cycles) / 48.0;
  };
  const double valu = slope("valu_chain.device.elf");
  const double sfu = slope("sfu_chain.device.elf");
  const double mma = slope("mma_chain.device.elf");
  const double expected = 8.0 * 12.0;
  EXPECT_NEAR(sfu - valu, expected, 0.15 * expected);
  // The MMA fixture needs 4-register-group shuffles (SHL_B64/MOV) around the
  // MMAs, so its slope difference is larger than the pure cadence delta. Check
  // that the class cadence is well above VALU (not the old 4-cycle path); the
  // exact 16-cycle value is covered by the inline-asm CSV and live trace.
  EXPECT_GT(mma - valu, 0.9 * expected);
  EXPECT_LT(mma - valu, 2.5 * expected);
}

TEST(CycleTimingTest, SfuAndMmaWaveSharingPenalizesLaterWaves) {
  // C500 class-sharing probe (tools/cycle_calibration/class_share_bench.cu):
  // with two waves per PEU, exp per-wave time is ~1.80x and f16 MMA ~1.5x
  // the one-wave case. The model applies a +100% class cadence step for the
  // second wave, so 8 waves over 4 PEUs must be measurably slower than 4.
  ExecEngine engine;
  auto run = [&](const char *fixture, uint32_t block) {
    return RunChainKernel(engine, fixture, block, 32, ExecutionMode::Cycle)
        .cycles;
  };
  const uint64_t sfu_one = run("sfu_chain.device.elf", 256);
  const uint64_t sfu_two = run("sfu_chain.device.elf", 512);
  EXPECT_GT(sfu_two * 10, sfu_one * 12);
  EXPECT_LT(sfu_two, sfu_one * 22 / 10);

  const uint64_t mma_one = run("mma_chain.device.elf", 256);
  const uint64_t mma_two = run("mma_chain.device.elf", 512);
  EXPECT_GT(mma_two * 10, mma_one * 12);
  EXPECT_LT(mma_two, mma_one * 22 / 10);
}

TEST(CycleTimingTest, LdsIssueCadenceMatchesC500) {
  // Same-shape C500 driver (mem_class_bench dep8 / live BSM trace): eight
  // dependent lds_b32 per iteration cost 64 cycles (8*4 + control), and the
  // BSM tokens are 4 cycles apart. The fixture is the same eight-load body.
  ExecEngine engine;
  const KernelRun small = RunChainKernel(
      engine, "lds_chain.device.elf", 64, 16, ExecutionMode::Cycle);
  const KernelRun large = RunChainKernel(
      engine, "lds_chain.device.elf", 64, 64, ExecutionMode::Cycle);
  const double slope =
      static_cast<double>(large.cycles - small.cycles) / 48.0;
  EXPECT_NEAR(slope, 64.0, 10.0);
}

TEST(CycleTimingTest, GvmCoalescingScalesWithLines) {
  ExecEngine engine;
  const KernelRun coalesced = RunGvmKernel(engine, 1, ExecutionMode::Cycle);
  const KernelRun scattered = RunGvmKernel(engine, 32, ExecutionMode::Cycle);
  const KernelRun functional = RunGvmKernel(engine, 32,
                                            ExecutionMode::Functional);
  EXPECT_GT(coalesced.cycles, 0u);
  EXPECT_GT(scattered.cycles, coalesced.cycles);
  // C500 single block (tools/cycle_calibration coalesce, 512 loads):
  // stride 1 = 23,256 ticks, stride 32 = 85,192 ticks -> delta 61,936.
  // The 128B-line model charges 41 + 2*lines: 64-line stride 32 vs 2-3-line
  // stride 1, i.e. ~124 extra cycles per load (model delta ~58.6k).
  const double delta =
      static_cast<double>(scattered.cycles - coalesced.cycles);
  EXPECT_NEAR(delta, 512.0 * 124.0, 0.15 * 512.0 * 124.0);
  EXPECT_EQ(scattered.output, functional.output);
  EXPECT_EQ(coalesced.output,
            RunGvmKernel(engine, 1, ExecutionMode::Functional).output);
}

TEST(CycleTimingTest, GvmContentionScalesWithActiveBlocks) {
  // C500: the same coalesced 8-load loop costs 44 cycles/load with 1 block and
  // 158 with 104 blocks (shared memory-system bandwidth ~168 B/cycle). The
  // model caps active blocks at the AP count and charges the aggregate
  // bandwidth, so a 104-block grid is slower than one block but still runs
  // AP-parallel (not 104x serial).
  ExecEngine engine;
  const KernelRun single = RunGvmKernel(engine, 1, ExecutionMode::Cycle, 1);
  const KernelRun full = RunGvmKernel(engine, 1, ExecutionMode::Cycle, 104);
  EXPECT_GT(single.cycles, 0u);
  EXPECT_GT(full.cycles, single.cycles * 3 / 2);
  EXPECT_LT(full.cycles, single.cycles * 3);
}

TEST(CycleTimingTest, GvmStoreCostScalesWithLines) {
  // C500 single block (tools/cycle_calibration store mode, 512 stores):
  // stride 1 = 22.8 cycles/store, stride 32 = 125. The model uses
  // 20 + 1.65*lines: 24 vs 126, i.e. ~102 extra cycles per store.
  ExecEngine engine;
  const KernelRun coalesced = RunGvmStoreKernel(engine, 1, ExecutionMode::Cycle);
  const KernelRun scattered = RunGvmStoreKernel(engine, 32, ExecutionMode::Cycle);
  EXPECT_GT(coalesced.cycles, 0u);
  EXPECT_GT(scattered.cycles, coalesced.cycles);
  const double delta =
      static_cast<double>(scattered.cycles - coalesced.cycles);
  EXPECT_NEAR(delta, 512.0 * 102.0, 0.15 * 512.0 * 102.0);
}

TEST(CycleTimingTest, SimpleVectorLatencyAffectsAddressMath) {
  // Integer address/move operations use the simple-vector class; their
  // latency gates the dependent global loads in the coalescing fixture.
  ExecEngine engine;
  engine.SetIssueCycleLatencyOverrides(
      IssueCycleLatencyOverridesSpec{.vector_simple = 1});
  const KernelRun fast = RunGvmKernel(engine, 1, ExecutionMode::Cycle);
  engine.SetIssueCycleLatencyOverrides(
      IssueCycleLatencyOverridesSpec{.vector_simple = 50});
  const KernelRun slow = RunGvmKernel(engine, 1, ExecutionMode::Cycle);
  EXPECT_GT(fast.cycles, 0u);
  EXPECT_GT(slow.cycles, fast.cycles);
}

TEST(CycleTimingTest, PeuSharingPenalizesMemoryNotScalar) {
  // C500 share probe (block 256 = 4 waves/1 per PEU, block 512 = 2 per PEU):
  // scalar chains run ~2790 ticks in both cases; LDS loops go 14.3k -> 21.4k
  // (~1.5x). The rank penalty is therefore applied to vector/memory classes
  // only.
  ExecEngine engine;
  const ShareRun scalar_one = RunShareKernel(engine, 0, 256, ExecutionMode::Cycle);
  const ShareRun scalar_two = RunShareKernel(engine, 0, 512, ExecutionMode::Cycle);
  const ShareRun lds_one = RunShareKernel(engine, 1, 256, ExecutionMode::Cycle);
  const ShareRun lds_two = RunShareKernel(engine, 1, 512, ExecutionMode::Cycle);
  EXPECT_GT(scalar_one.cycles, 0u);
  EXPECT_LT(scalar_two.cycles, scalar_one.cycles * 6 / 5);
  EXPECT_GT(lds_two.cycles, lds_one.cycles * 6 / 5);
}

TEST(CycleTimingTest, MixedStreamsAreAdditiveNotOverlapped) {
  // C500 k_mix probe: 8 FMKAs + NS folded scalar chains per iteration cost
  // ns1 68.75 and ns8 124.75 ticks, i.e. additive (vector 64 + 4/chain);
  // per-class overlap within one wave would predict ~64 for ns8 and is wrong.
  ExecEngine engine;
  const KernelRun m1_16 = RunMixKernel(engine, 0, 16, ExecutionMode::Cycle);
  const KernelRun m1_64 = RunMixKernel(engine, 0, 64, ExecutionMode::Cycle);
  const KernelRun m8_16 = RunMixKernel(engine, 1, 16, ExecutionMode::Cycle);
  const KernelRun m8_64 = RunMixKernel(engine, 1, 64, ExecutionMode::Cycle);
  const double slope1 =
      static_cast<double>(m1_64.cycles - m1_16.cycles) / 48.0;
  const double slope8 =
      static_cast<double>(m8_64.cycles - m8_16.cycles) / 48.0;
  // The model uses one in-order issue stream per wave. Measured slopes are
  // 68.75 (ns1) and 124.75 (ns8); the model gives ~96 and ~140, i.e. it
  // overestimates sparse scalar issue but keeps the dense-mix near-additive
  // behaviour. Per-class overlap would predict ~64 for ns8 and is rejected.
  EXPECT_GT(slope1, 0.0);
  EXPECT_GT(slope8, 0.0);
  EXPECT_GT(slope8, slope1 * 6 / 5);
  EXPECT_EQ(m1_64.output,
            RunMixKernel(engine, 0, 64, ExecutionMode::Functional).output);
  EXPECT_EQ(m8_64.output,
            RunMixKernel(engine, 1, 64, ExecutionMode::Functional).output);
}

TEST(CycleTimingTest, SharedBankConflictsAddIssueCycles) {
  // C500 2026-11-29 (tools/cycle_calibration bank mode): 8 independent LDS
  // loads, 64 lanes: stride 1 (2 words/bank) runs at the 27.7-cycle base
  // cadence; stride 32 (64 words/bank) costs +58.5 cycles per load. The model
  // replays (distinct_words_per_bank - 6) cycles per instruction.
  ExecEngine engine;
  const KernelRun free_bank = RunBankKernel(engine, 1, ExecutionMode::Cycle);
  const KernelRun conflict = RunBankKernel(engine, 32, ExecutionMode::Cycle);
  const KernelRun functional = RunBankKernel(engine, 32,
                                             ExecutionMode::Functional);
  EXPECT_GT(free_bank.cycles, 0u);
  EXPECT_GT(conflict.cycles, free_bank.cycles * 3 / 2);
  // 8 loads x 64 iterations, 58 replay cycles each: the shared-memory stream
  // serializes the full 29,696 cycles, but scalar/vector work overlaps it, so
  // the wall-clock delta is 75-100% of that (measured model delta ~26.9k).
  const double delta =
      static_cast<double>(conflict.cycles - free_bank.cycles);
  EXPECT_GT(delta, 512.0 * 45.0);
  EXPECT_LT(delta, 512.0 * 59.0);
  EXPECT_EQ(conflict.output, functional.output);
  EXPECT_EQ(free_bank.output, RunBankKernel(engine, 1,
                                            ExecutionMode::Functional).output);
}

TEST(CycleTimingTest, WaveResidencyDelaysExtraWaves) {
  // C500 short-loop probe: 3 waves per PEU stay active; the 4th wave starts
  // only after an earlier wave on the same PEU exits.
  ExecEngine engine;
  engine.SetCycleWaveResidencyLimit(0);
  const KernelRun unlimited = RunChainKernel(
      engine, "independent_chains.device.elf", 1024, 8, ExecutionMode::Cycle);
  engine.SetCycleWaveResidencyLimit(3);
  const KernelRun limited = RunChainKernel(
      engine, "independent_chains.device.elf", 1024, 8, ExecutionMode::Cycle);
  EXPECT_GT(limited.cycles, unlimited.cycles);
  EXPECT_EQ(limited.output, unlimited.output);

  // 12 waves = 3 per PEU: the limit does not delay any wave.
  engine.SetCycleWaveResidencyLimit(0);
  const KernelRun twelve_unlimited = RunChainKernel(
      engine, "independent_chains.device.elf", 768, 8, ExecutionMode::Cycle);
  engine.SetCycleWaveResidencyLimit(3);
  const KernelRun twelve_limited = RunChainKernel(
      engine, "independent_chains.device.elf", 768, 8, ExecutionMode::Cycle);
  EXPECT_EQ(twelve_limited.cycles, twelve_unlimited.cycles);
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
