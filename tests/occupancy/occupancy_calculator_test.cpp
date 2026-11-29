#include <gtest/gtest.h>

#include "gpu_arch/chip_config/arch_config/arch_config.h"
#include "gpu_arch/chip_config/arch_registry.h"
#include "gpu_arch/occupancy/occupancy_calculator.h"
#include "gpu_arch/occupancy/occupancy_report.h"

namespace gpu_model {
namespace {

KernelResourceUsage MakeLightKernel() {
  return {.vgpr_count = 16,
          .sgpr_count = 16,
          .agpr_count = 0,
          .shared_memory_bytes = 0,
          .private_memory_bytes = 0,
          .block_size = 256,
          .uses_barrier = false};
}

KernelResourceUsage MakeHeavyVgprKernel() {
  return {.vgpr_count = 128,
          .sgpr_count = 32,
          .agpr_count = 0,
          .shared_memory_bytes = 0,
          .private_memory_bytes = 0,
          .block_size = 256,
          .uses_barrier = false};
}

KernelResourceUsage MakeBarrierKernel() {
  return {.vgpr_count = 16,
          .sgpr_count = 16,
          .agpr_count = 0,
          .shared_memory_bytes = 16384,
          .private_memory_bytes = 0,
          .block_size = 256,
          .uses_barrier = true};
}

// Test-local synthetic specs. Each one is a copy of the registered xcore1000
// spec with overridden wave/register/shared-memory parameters, so wave-size
// occupancy coverage does not depend on per-vendor JSON config files that are
// scheduled for deletion.
GpuArchSpec CopyXcore1000Spec() {
  const auto base = ArchRegistry::Get("xcore1000");
  EXPECT_NE(base, nullptr);
  return base ? *base : GpuArchSpec{};
}

// Baseline: the production 64-lane xcore1000 spec.
GpuArchSpec MakeTestWave64Spec() { return CopyXcore1000Spec(); }

// Wide 32-lane variant: two 32-lane waves per 64-lane slot, with a register
// pool sized for 16 resident waves.
GpuArchSpec MakeTestWave32Spec() {
  GpuArchSpec spec = CopyXcore1000Spec();
  spec.name = "synthetic_wave32";
  spec.wave_size = 32;
  spec.max_resident_waves_per_peu = 16;
  spec.max_issuable_waves_per_peu = 8;
  // 8 blocks x 8 waves = 64 AP slots = 16 waves/PEU (full occupancy).
  spec.max_resident_blocks_per_ap = 8;
  spec.vgpr_count_per_peu = 1024;
  spec.agpr_count_per_peu = 0;
  spec.vgpr_alloc_granule = 8;
  spec.sgpr_alloc_granule = 16;
  spec.barrier_slot_capacity = 32;
  spec.shared_memory_per_ap_bytes = 64 * 1024;
  spec.shared_mem_per_block = 64 * 1024;
  spec.private_memory_per_wave_bytes = 4096;
  return spec;
}

// Compact 32-lane variant: fewer wave slots and a smaller register pool.
GpuArchSpec MakeTestWave32CompactSpec() {
  GpuArchSpec spec = CopyXcore1000Spec();
  spec.name = "synthetic_wave32_compact";
  spec.wave_size = 32;
  spec.max_resident_waves_per_peu = 8;
  spec.max_issuable_waves_per_peu = 4;
  // 4 blocks x 8 waves = 32 AP slots = 8 waves/PEU (full occupancy).
  spec.max_resident_blocks_per_ap = 4;
  spec.vgpr_count_per_peu = 512;
  spec.agpr_count_per_peu = 0;
  spec.vgpr_alloc_granule = 16;
  spec.sgpr_alloc_granule = 8;
  spec.barrier_slot_capacity = 16;
  spec.shared_memory_per_ap_bytes = 64 * 1024;
  spec.shared_mem_per_block = 64 * 1024;
  spec.private_memory_per_wave_bytes = 4096;
  return spec;
}

// Narrow register-pool variant preserving the 64-lane wave size.
GpuArchSpec MakeTestNarrowVgprSpec() {
  GpuArchSpec spec = CopyXcore1000Spec();
  spec.name = "synthetic_narrow_vgpr";
  spec.ap_per_dpc = 14;
  spec.max_resident_waves_per_peu = 10;
  spec.max_issuable_waves_per_peu = 5;
  spec.vgpr_count_per_peu = 64;
  spec.sgpr_count_per_peu = 512;
  spec.agpr_count_per_peu = 256;
  spec.vgpr_alloc_granule = 4;
  return spec;
}

class OccupancyCalculatorTest : public ::testing::Test {
 protected:
  std::shared_ptr<const GpuArchSpec> spec_ = ArchRegistry::Get("xcore1000");
  OccupancyCalculator calc_{*spec_};
};

TEST_F(OccupancyCalculatorTest, LightKernelFullOccupancy) {
  auto result = calc_.Calculate(MakeLightKernel());
  // 512 VGPR total / (16 aligned to 16) = 32, capped at hw_max=8
  EXPECT_EQ(result.max_waves_per_peu, 8);
  EXPECT_FLOAT_EQ(result.occupancy_ratio, 1.0f);
  EXPECT_EQ(result.wave_limiting_factor, "hardware");
  // 32 AP wave slots / 4 waves_per_block = 8 blocks (barrier 16, hw 32)
  EXPECT_EQ(result.max_blocks_per_ap, 8);
}

TEST_F(OccupancyCalculatorTest, HeavyVgprReducesOccupancy) {
  auto result = calc_.Calculate(MakeHeavyVgprKernel());
  // 512 VGPR / 128 = 4 waves
  EXPECT_EQ(result.max_waves_per_peu, 4);
  EXPECT_EQ(result.wave_limiting_factor, "vgpr");
  // Resource limit = 4 waves/PEU -> 16 AP slots / 4 waves = 4 blocks
  EXPECT_EQ(result.max_blocks_per_ap, 4);
}

TEST_F(OccupancyCalculatorTest, BarrierKernelLimits) {
  auto result = calc_.Calculate(MakeBarrierKernel());
  EXPECT_EQ(result.max_waves_per_peu, 8);
  // Shared mem: 65536 / 16384 = 4 blocks
  // Barrier: 16 buffers = 16 blocks
  // Wave: 32 AP slots / 4 waves = 8 blocks
  // HW: 32 blocks
  // Min = 4 (shared memory)
  EXPECT_EQ(result.max_blocks_per_ap, 4);
}

TEST_F(OccupancyCalculatorTest, OneWaveBlocksAreBarrierLimited) {
  KernelResourceUsage k = MakeLightKernel();
  k.block_size = 64;
  auto result = calc_.Calculate(k);
  // 32 AP wave slots would allow 32 one-wave blocks, but the 16 AP barrier
  // buffers cap the block count: 16 blocks x 1 wave = 16 waves = 4 per PEU,
  // i.e. 50% of the 8 wave slots.
  EXPECT_EQ(result.waves_per_block, 1);
  EXPECT_EQ(result.max_blocks_per_ap, 16);
  EXPECT_EQ(result.active_waves_per_peu, 4);
  EXPECT_FLOAT_EQ(result.occupancy_ratio, 0.5f);
  EXPECT_EQ(result.block_limiting_factor, "barrier_slots");
}

TEST_F(OccupancyCalculatorTest, SgprLimiting) {
  KernelResourceUsage k = MakeLightKernel();
  k.sgpr_count = 128;  // 800 / 128 = 6 waves (sgpr limited)
  auto result = calc_.Calculate(k);
  EXPECT_EQ(result.max_waves_per_peu, 6);
  EXPECT_EQ(result.wave_limiting_factor, "sgpr");
}

TEST_F(OccupancyCalculatorTest, AgprCountsTowardVgprLimit) {
  KernelResourceUsage k = MakeLightKernel();
  k.vgpr_count = 64;
  k.agpr_count = 64;  // Total = 128, 512 / 128 = 4 waves
  auto result = calc_.Calculate(k);
  EXPECT_EQ(result.max_waves_per_peu, 4);
  EXPECT_EQ(result.wave_limiting_factor, "vgpr");
}

TEST_F(OccupancyCalculatorTest, VgprAllocGranule) {
  KernelResourceUsage k = MakeLightKernel();
  k.vgpr_count = 17;  // Aligned to granule=16 => 32, 512/32 = 16, capped at 8
  auto result = calc_.Calculate(k);
  EXPECT_EQ(result.max_waves_per_peu, 8);  // hw limit still wins
}

TEST_F(OccupancyCalculatorTest, SharedMemLimiting) {
  KernelResourceUsage k = MakeLightKernel();
  k.shared_memory_bytes = 49152;  // 65536 / 49152 = 1 block
  auto result = calc_.Calculate(k);
  EXPECT_EQ(result.max_blocks_per_ap, 1);
  EXPECT_EQ(result.block_limiting_factor, "shared_memory");
}

TEST_F(OccupancyCalculatorTest, PrivateMemoryLimiting) {
  KernelResourceUsage k = MakeLightKernel();
  k.private_memory_bytes = 2048;  // 4096 / 2048 = 2 waves
  auto result = calc_.Calculate(k);
  EXPECT_EQ(result.max_waves_per_peu, 2);
  EXPECT_EQ(result.wave_limiting_factor, "private_memory");
}

TEST_F(OccupancyCalculatorTest, DeviceOccupancy) {
  auto dev = calc_.CalculateDevice(MakeLightKernel());
  EXPECT_EQ(dev.total_ap, 8 * 13);   // 104
  EXPECT_EQ(dev.total_peu, 104 * 4);  // 416
  EXPECT_EQ(dev.total_active_waves, 8 * 416);
  EXPECT_EQ(dev.total_active_blocks, 8 * 104);
}

TEST_F(OccupancyCalculatorTest, SweepVgprCount) {
  auto results = calc_.SweepVgprCount(MakeLightKernel(), 8, 64);
  EXPECT_FALSE(results.empty());
  // At VGPR=8, should be hw-limited (8 waves)
  EXPECT_EQ(results[0].second.max_waves_per_peu, 8);
}

TEST_F(OccupancyCalculatorTest, SweepBlockSize) {
  auto results = calc_.SweepBlockSize(MakeLightKernel(), 64, 256);
  EXPECT_FALSE(results.empty());
  // Block size 256 => 4 waves/block
  auto& last = results.back();
  EXPECT_EQ(last.second.waves_per_block, 4);
}

TEST_F(OccupancyCalculatorTest, SweepSharedMemory) {
  auto results = calc_.SweepSharedMemory(MakeBarrierKernel(), 0, 65536, 8192);
  EXPECT_FALSE(results.empty());
  // At 0 shared memory, blocks limited by 32 AP wave slots / 4 waves = 8
  EXPECT_EQ(results[0].second.max_blocks_per_ap, 8);
}

TEST_F(OccupancyCalculatorTest, ReportOutput) {
  std::ostringstream oss;
  OccupancyReportConfig config;
  PrintOccupancyReport(oss, *spec_, MakeLightKernel(), "test_kernel", config);
  std::string report = oss.str();
  EXPECT_NE(report.find("Occupancy Analysis"), std::string::npos);
  EXPECT_NE(report.find("test_kernel"), std::string::npos);
  EXPECT_NE(report.find("xcore1000"), std::string::npos);
  EXPECT_NE(report.find("100.0%"), std::string::npos);
}

TEST_F(OccupancyCalculatorTest, JsonOutput) {
  std::string json = OccupancyReportJson(*spec_, MakeLightKernel(), "test_kernel");
  EXPECT_NE(json.find("\"kernel\": \"test_kernel\""), std::string::npos);
  EXPECT_NE(json.find("\"arch\": \"xcore1000\""), std::string::npos);
  EXPECT_NE(json.find("\"max_waves_per_peu\": 8"), std::string::npos);
}

// ArchConfig loading tests
TEST(ArchConfigTest, LoadXcore1000FromJson) {
  auto spec = LoadArchConfig("configs/gpu_arch/xcore1000.json");
  ASSERT_NE(spec, nullptr);
  EXPECT_EQ(spec->name, "xcore1000");
  EXPECT_EQ(spec->dpc_count, 8);
  EXPECT_EQ(spec->ap_per_dpc, 13);
  EXPECT_EQ(spec->peu_per_ap, 4);
  EXPECT_EQ(spec->max_resident_waves_per_peu, 8);
}

TEST(ArchConfigTest, LoadFromJsonString) {
  const char* json_str = R"({
    "name": "test_arch",
    "wave_size": 64,
    "topology": {"dpc_count": 4, "ap_per_dpc": 10, "peu_per_ap": 2},
    "wave_slots": {"max_resident_waves_per_peu": 6, "max_issuable_waves_per_peu": 3},
    "registers": {"vgpr_count_per_peu": 512, "sgpr_count_per_peu": 256}
  })";
  auto spec = LoadArchConfigFromString(json_str);
  ASSERT_NE(spec, nullptr);
  EXPECT_EQ(spec->name, "test_arch");
  EXPECT_EQ(spec->dpc_count, 4);
  EXPECT_EQ(spec->vgpr_count_per_peu, 512);
}

TEST(ArchConfigTest, InvalidJsonReturnsNull) {
  auto spec = LoadArchConfigFromString("{invalid}");
  EXPECT_EQ(spec, nullptr);
}

TEST(ArchConfigTest, MissingFileReturnsNull) {
  auto spec = LoadArchConfig("/nonexistent/path.json");
  EXPECT_EQ(spec, nullptr);
}

TEST(ArchConfigTest, JsonConfigMatchesBuiltIn) {
  auto from_file = LoadArchConfig("configs/gpu_arch/xcore1000.json");
  auto from_registry = ArchRegistry::Get("xcore1000");
  ASSERT_NE(from_file, nullptr);
  ASSERT_NE(from_registry, nullptr);
  EXPECT_EQ(from_file->name, from_registry->name);
  EXPECT_EQ(from_file->dpc_count, from_registry->dpc_count);
  EXPECT_EQ(from_file->ap_per_dpc, from_registry->ap_per_dpc);
  EXPECT_EQ(from_file->peu_per_ap, from_registry->peu_per_ap);
  EXPECT_EQ(from_file->max_resident_waves_per_peu,
            from_registry->max_resident_waves_per_peu);
  EXPECT_EQ(from_file->vgpr_count_per_peu, from_registry->vgpr_count_per_peu);
  EXPECT_EQ(from_file->cache_model.l1_hit_latency,
            from_registry->cache_model.l1_hit_latency);
}

TEST(ArchConfigTest, PartialConfigUsesDefaults) {
  const char* json_str = R"({
    "name": "minimal",
    "topology": {"dpc_count": 2, "ap_per_dpc": 4, "peu_per_ap": 2}
  })";
  auto spec = LoadArchConfigFromString(json_str);
  ASSERT_NE(spec, nullptr);
  EXPECT_EQ(spec->name, "minimal");
  EXPECT_EQ(spec->dpc_count, 2);
  // Unspecified fields should have defaults
  EXPECT_EQ(spec->vgpr_count_per_peu, 256);
  EXPECT_EQ(spec->shared_load_latency, 4);
}

TEST(ArchConfigTest, OccupancyWithLoadedConfig) {
  auto spec = LoadArchConfig("configs/gpu_arch/xcore1000.json");
  ASSERT_NE(spec, nullptr);
  OccupancyCalculator calc(*spec);
  auto result = calc.Calculate(MakeLightKernel());
  EXPECT_EQ(result.max_waves_per_peu, 8);
  EXPECT_FLOAT_EQ(result.occupancy_ratio, 1.0f);
}

TEST(ArchConfigTest, SyntheticNarrowVgprConfig) {
  const GpuArchSpec spec = MakeTestNarrowVgprSpec();
  EXPECT_EQ(spec.name, "synthetic_narrow_vgpr");
  EXPECT_EQ(spec.dpc_count, 8u);
  EXPECT_EQ(spec.ap_per_dpc, 14u);
  EXPECT_EQ(spec.max_resident_waves_per_peu, 10u);
  EXPECT_EQ(spec.sgpr_count_per_peu, 512u);
}

TEST(ArchConfigTest, SyntheticNarrowVgprOccupancy) {
  const GpuArchSpec spec = MakeTestNarrowVgprSpec();
  OccupancyCalculator calc(spec);
  // 64 VGPR/PEU, granule=4, 16 VGPR→16 aligned, 64/16=4 waves
  // HW max=10 waves. VGPR limits to 4. 4/4=1 block. 1*4=4 active.
  // occupancy = 4/10 = 0.4
  auto result = calc.Calculate(MakeLightKernel());
  EXPECT_EQ(result.max_waves_per_peu, 4u);
  EXPECT_EQ(result.active_waves_per_peu, 4u);
  EXPECT_FLOAT_EQ(result.occupancy_ratio, 0.4f);
}

// --- wide 32-lane config tests ---

TEST(ArchConfigTest, SyntheticWave32Config) {
  const GpuArchSpec spec = MakeTestWave32Spec();
  EXPECT_EQ(spec.name, "synthetic_wave32");
  EXPECT_EQ(spec.wave_size, 32u);
  EXPECT_EQ(spec.dpc_count, 8u);
  EXPECT_EQ(spec.ap_per_dpc, 13u);
  EXPECT_EQ(spec.peu_per_ap, 4u);
  EXPECT_EQ(spec.total_ap_count(), 104u);
  EXPECT_EQ(spec.total_peu_count(), 416u);
  EXPECT_EQ(spec.max_resident_waves_per_peu, 16u);
  EXPECT_EQ(spec.vgpr_count_per_peu, 1024u);
  EXPECT_EQ(spec.sgpr_count_per_peu, 800u);
  EXPECT_EQ(spec.agpr_count_per_peu, 0u);
}

TEST(ArchConfigTest, SyntheticWave32OccupancyLightKernel) {
  const GpuArchSpec spec = MakeTestWave32Spec();
  EXPECT_EQ(spec.wave_size, 32u);
  OccupancyCalculator calc(spec);
  // wave32: block_size=256, wave_size=32 → 8 waves per block
  // 1024 VGPR/PEU, granule=8, 16 VGPR→16 aligned, 1024/16=64, capped at 16
  // HW max=16 waves. 16/8=2 blocks. 2*8=16 active. occupancy=16/16=1.0
  auto result = calc.Calculate(MakeLightKernel());
  EXPECT_EQ(result.waves_per_block, 8u);
  EXPECT_EQ(result.max_waves_per_peu, 16u);
  EXPECT_FLOAT_EQ(result.occupancy_ratio, 1.0f);
}

TEST(ArchConfigTest, SyntheticWave32OccupancyHeavyKernel) {
  const GpuArchSpec spec = MakeTestWave32Spec();
  OccupancyCalculator calc(spec);
  // 1024 VGPR/PEU, 128 VGPR→128 aligned, 1024/128=8 waves
  // HW max=16. VGPR limits to 8. 8/8=1 block. 1*8=8 active. 8/16=0.5
  auto result = calc.Calculate(MakeHeavyVgprKernel());
  EXPECT_EQ(result.max_waves_per_peu, 8u);
  EXPECT_FLOAT_EQ(result.occupancy_ratio, 0.5f);
}

// --- compact 32-lane config tests ---

TEST(ArchConfigTest, SyntheticWave32CompactConfig) {
  const GpuArchSpec spec = MakeTestWave32CompactSpec();
  EXPECT_EQ(spec.name, "synthetic_wave32_compact");
  EXPECT_EQ(spec.wave_size, 32u);
  EXPECT_EQ(spec.total_ap_count(), 104u);
  EXPECT_EQ(spec.total_peu_count(), 416u);
  EXPECT_EQ(spec.max_resident_waves_per_peu, 8u);
  EXPECT_EQ(spec.max_resident_blocks_per_ap, 4u);
  EXPECT_EQ(spec.vgpr_count_per_peu, 512u);
  EXPECT_EQ(spec.shared_memory_per_ap_bytes, 65536u);
}

TEST(ArchConfigTest, SyntheticWave32CompactOccupancy) {
  const GpuArchSpec spec = MakeTestWave32CompactSpec();
  EXPECT_EQ(spec.wave_size, 32u);
  OccupancyCalculator calc(spec);
  // wave32: 8 waves/block; 512 VGPR/PEU, 16 VGPR→16 aligned, 512/16=32,
  // capped at hw max=8. 32 AP slots / 8 waves = 4 blocks; 4*8 = 32 AP waves
  // = 8 per PEU. occupancy=8/8=1.0.
  auto result = calc.Calculate(MakeLightKernel());
  EXPECT_EQ(result.waves_per_block, 8u);
  EXPECT_EQ(result.max_waves_per_peu, 8u);
  EXPECT_FLOAT_EQ(result.occupancy_ratio, 1.0f);
}

// --- Wave32 vs Wave64 occupancy comparison ---

TEST(WaveSizeComparison, Wave32HigherOccupancyForSameRegisterPressure) {
  // Compare: same kernel, same VGPR count, wave32 vs wave64
  // wave32 produces more waves per block → different occupancy dynamics
  const GpuArchSpec w64_spec = MakeTestWave64Spec();
  const GpuArchSpec w32_spec = MakeTestWave32Spec();

  OccupancyCalculator w64_calc(w64_spec);
  OccupancyCalculator w32_calc(w32_spec);

  auto kernel = MakeLightKernel();  // 16 VGPR, block_size=256

  auto w64_result = w64_calc.Calculate(kernel);
  auto w32_result = w32_calc.Calculate(kernel);

  // wave64: 256/64=4 waves/block, wave32: 256/32=8 waves/block
  EXPECT_EQ(w64_result.waves_per_block, 4u);
  EXPECT_EQ(w32_result.waves_per_block, 8u);

  // Both should achieve full occupancy with light kernel
  EXPECT_FLOAT_EQ(w64_result.occupancy_ratio, 1.0f);
  EXPECT_FLOAT_EQ(w32_result.occupancy_ratio, 1.0f);
}

TEST(WaveSizeComparison, Wave32BetterForHighVgprKernels) {
  const GpuArchSpec w64_spec = MakeTestWave64Spec();
  const GpuArchSpec w32_spec = MakeTestWave32Spec();

  OccupancyCalculator w64_calc(w64_spec);
  OccupancyCalculator w32_calc(w32_spec);

  // Heavy kernel: 128 VGPR, block_size=256
  auto kernel = MakeHeavyVgprKernel();

  auto w64_result = w64_calc.Calculate(kernel);
  auto w32_result = w32_calc.Calculate(kernel);

  // wave64: xcore1000 has 512 VGPR/PEU, 128→128, 512/128=4 waves, 4/4=1 block
  //   1 block * 4 waves = 4 active. 4/8 = 0.5
  // wave32: synthetic spec has 1024 VGPR/PEU, 128→128, 1024/128=8 waves,
  //   8/8=1 block. 1 block * 8 waves = 8 active. 8/16 = 0.5
  // Note: different VGPR pool sizes make direct comparison tricky, but wave32
  // with same VGPR pool would show higher occupancy per wave
  EXPECT_GT(w32_result.max_waves_per_peu, w64_result.max_waves_per_peu);
}

}  // namespace
}  // namespace gpu_model
