#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "program/loader/maca_device_image_loader.h"
#include "runtime/maca_runtime/maca_runtime.h"
#include "utils/config/kernel_arg_pack.h"

namespace gpu_model {
namespace {

std::filesystem::path FixturePath(std::string_view name) {
  return std::filesystem::path(GPU_MODEL_TEST_REPO_ROOT) /
         "tests/fixtures/xcore1000" / std::filesystem::path(name);
}

std::filesystem::path DeviceImagePath() { return FixturePath("vecadd.device.elf"); }

TEST(MacaDeviceImageLoaderTest, LoadsTextAndMacahcaKernelMetadata) {
  MacaDeviceImageLoader loader;
  const std::vector<MacaKernel> kernels = loader.Load(DeviceImagePath());
  ASSERT_EQ(kernels.size(), 1u);
  const MacaKernel& kernel = kernels.front();
  EXPECT_EQ(kernel.name, "_Z6vecAddPKfS0_Pfi");
  EXPECT_EQ(kernel.text.size(), 256u);
  EXPECT_EQ(kernel.metadata.max_block_size, 512u);
  EXPECT_EQ(kernel.metadata.kernarg_size_bytes, 112u);
  EXPECT_EQ(kernel.metadata.kernarg_align_bytes, 8u);
  EXPECT_EQ(kernel.metadata.mtreg_count, 8u);
  EXPECT_EQ(kernel.metadata.streg_count, 12u);
  EXPECT_EQ(kernel.metadata.version_major, 1u);
  EXPECT_EQ(kernel.metadata.version_minor, 0u);
  EXPECT_EQ(kernel.metadata.dcompcapab, 8u);
  EXPECT_EQ(kernel.metadata.kd_symbol, "_Z6vecAddPKfS0_Pfi.kd");
  ASSERT_GE(kernel.metadata.args.size(), 4u);
  EXPECT_EQ(kernel.metadata.VisibleArgCount(), 4u);
  EXPECT_EQ(kernel.metadata.args[0].offset_bytes, 0u);
  EXPECT_EQ(kernel.metadata.args[0].size_bytes, 8u);
  EXPECT_EQ(kernel.metadata.args[1].offset_bytes, 8u);
  EXPECT_EQ(kernel.metadata.args[2].offset_bytes, 16u);
  EXPECT_EQ(kernel.metadata.args[3].offset_bytes, 24u);
  EXPECT_EQ(kernel.metadata.args[3].size_bytes, 4u);

  ASSERT_TRUE(kernel.descriptor.present);
  EXPECT_EQ(kernel.descriptor.entry_offset_bytes, 0x6c0u);
  EXPECT_EQ(kernel.descriptor.resource1.mtreg_alloc_granules, 1u);
  EXPECT_EQ(kernel.descriptor.resource1.streg_alloc_granules, 1u);
  EXPECT_TRUE(kernel.descriptor.resource1.ieee_mode);
  EXPECT_EQ(kernel.descriptor.resource1.float_mode, 240u);
  EXPECT_EQ(kernel.descriptor.resource2.user_streg_count, 6u);
  EXPECT_TRUE(kernel.descriptor.resource2.streg_block_id_x_on);
  EXPECT_FALSE(kernel.descriptor.resource2.streg_block_id_y_on);
  EXPECT_FALSE(kernel.descriptor.resource2.streg_block_id_z_on);
  EXPECT_FALSE(kernel.descriptor.resource2.private_segment_on);
  EXPECT_EQ(kernel.descriptor.resource2.bsm_size_bytes(), 0u);
}

TEST(MacaDeviceImageLoaderTest, DecodesStaticSharedMemoryFromKernelDescriptor) {
  MacaDeviceImageLoader loader;
  const std::vector<MacaKernel> kernels =
      loader.Load(FixturePath("shared_reverse.device.elf"));
  ASSERT_EQ(kernels.size(), 1u);
  const MacaKernel& kernel = kernels.front();
  EXPECT_EQ(kernel.metadata.shared_memory_bytes, 256u);
  ASSERT_TRUE(kernel.descriptor.present);
  EXPECT_EQ(kernel.descriptor.entry_offset_bytes, 0x700u);
  EXPECT_EQ(kernel.descriptor.resource2.bsm_size_granules, 1u);
  EXPECT_EQ(kernel.descriptor.resource2.bsm_size_bytes(), 256u);
  EXPECT_EQ(kernel.descriptor.resource2.user_streg_count, 6u);
  EXPECT_TRUE(kernel.descriptor.resource2.streg_block_id_x_on);
}

TEST(MacaRuntimeTest, ReportsMcFuncAttributesFromMetadata) {
  MacaRuntime runtime;
  const std::vector<MacaKernel>& kernels = runtime.LoadModule(DeviceImagePath());
  ASSERT_EQ(kernels.size(), 1u);
  const MacaKernel& kernel = kernels.front();
  const RuntimeDeviceProperties device =
      runtime.model_runtime().GetDeviceProperties();
  const MacaFuncAttributes attributes = runtime.GetFuncAttributes(kernel);
  EXPECT_EQ(attributes.binary_version, 1);
  EXPECT_EQ(attributes.cache_mode_ca, 0);
  EXPECT_EQ(attributes.const_size_bytes, 0u);
  EXPECT_EQ(attributes.local_size_bytes, 0u);
  EXPECT_EQ(attributes.max_dynamic_shared_size_bytes,
            static_cast<int>(device.shared_mem_per_block));
  EXPECT_EQ(attributes.max_threads_per_block,
            std::min(512, device.max_threads_per_block));
  EXPECT_EQ(attributes.num_regs, 8);
  EXPECT_EQ(attributes.preferred_shmem_carveout, 50);
  EXPECT_EQ(attributes.ptx_version, 10);
  EXPECT_EQ(attributes.shared_size_bytes, 0u);

  const MacaKernel& shared_kernel =
      runtime.LoadModule(FixturePath("shared_reverse.device.elf")).front();
  const MacaFuncAttributes shared_attributes =
      runtime.GetFuncAttributes(shared_kernel);
  EXPECT_EQ(shared_attributes.shared_size_bytes, 256u);
  EXPECT_EQ(shared_attributes.max_dynamic_shared_size_bytes,
            static_cast<int>(device.shared_mem_per_block) - 256);
}

TEST(MacaRuntimeTest, FindsFunctionByMangledName) {
  MacaRuntime runtime;
  runtime.LoadModule(DeviceImagePath());
  const MacaKernel* kernel = runtime.GetFunction("_Z6vecAddPKfS0_Pfi");
  ASSERT_NE(kernel, nullptr);
  EXPECT_EQ(kernel->name, "_Z6vecAddPKfS0_Pfi");
  EXPECT_EQ(runtime.GetFunction("missing"), nullptr);
}

TEST(MacaRuntimeTest, LaunchesDeviceImageThroughModelRuntime) {
  constexpr uint32_t kElementCount = 4096;
  constexpr uint32_t kBlockSize = 256;
  constexpr uint32_t kGridSize = 16;

  MacaRuntime runtime;
  const std::vector<MacaKernel>& kernels = runtime.LoadModule(DeviceImagePath());
  ASSERT_EQ(kernels.size(), 1u);

  const uint64_t a = runtime.Malloc(kElementCount * sizeof(float));
  const uint64_t b = runtime.Malloc(kElementCount * sizeof(float));
  const uint64_t c = runtime.Malloc(kElementCount * sizeof(float));
  std::vector<float> host_a(kElementCount);
  std::vector<float> host_b(kElementCount);
  std::vector<float> host_c(kElementCount, -1.0f);
  for (uint32_t index = 0; index < kElementCount; ++index) {
    host_a[index] = static_cast<float>(index);
    host_b[index] = static_cast<float>(2 * index);
  }
  runtime.CopyToDevice(a, std::span<const float>(host_a));
  runtime.CopyToDevice(b, std::span<const float>(host_b));
  runtime.CopyToDevice(c, std::span<const float>(host_c));

  KernelArgPack args;
  args.PushU64(a);
  args.PushU64(b);
  args.PushU64(c);
  args.PushU32(kElementCount);

  for (const ExecutionMode mode :
       {ExecutionMode::Functional, ExecutionMode::Cycle}) {
    const LaunchResult result = runtime.LaunchKernel(
        kernels.front(),
        LaunchConfig{.grid_dim_x = kGridSize, .block_dim_x = kBlockSize},
        args, mode);
    ASSERT_TRUE(result.ok) << result.error_message;
    EXPECT_GT(result.total_cycles, 0u);
    runtime.CopyFromDevice(c, std::span<float>(host_c));
    for (uint32_t index = 0; index < kElementCount; ++index) {
      ASSERT_EQ(host_c[index], static_cast<float>(3 * index))
          << "mode=" << static_cast<int>(mode) << " index=" << index;
    }
  }
}

TEST(MacaRuntimeTest, LaunchesKernelWithStaticSharedMemoryFromMetadata) {
  constexpr uint32_t kBlockSize = 64;
  constexpr uint32_t kElementCount = 128;
  constexpr uint32_t kGridSize = 2;

  MacaRuntime runtime;
  const std::vector<MacaKernel>& kernels =
      runtime.LoadModule(FixturePath("shared_reverse.device.elf"));
  ASSERT_EQ(kernels.size(), 1u);
  const MacaKernel& kernel = kernels.front();
  ASSERT_EQ(kernel.metadata.shared_memory_bytes, 256u);

  const uint64_t in = runtime.Malloc(kElementCount * sizeof(int32_t));
  const uint64_t out = runtime.Malloc(kElementCount * sizeof(int32_t));
  std::vector<int32_t> host_in(kElementCount);
  std::vector<int32_t> host_out(kElementCount, -1);
  for (uint32_t index = 0; index < kElementCount; ++index) {
    host_in[index] = static_cast<int32_t>(index + 1);
  }
  runtime.CopyToDevice(in, std::span<const int32_t>(host_in));
  runtime.CopyToDevice(out, std::span<const int32_t>(host_out));

  KernelArgPack args;
  args.PushU64(in);
  args.PushU64(out);
  args.PushU32(kElementCount);

  const LaunchResult result = runtime.LaunchKernel(
      kernel,
      LaunchConfig{.grid_dim_x = kGridSize, .block_dim_x = kBlockSize}, args);
  ASSERT_TRUE(result.ok) << result.error_message;
  runtime.CopyFromDevice(out, std::span<int32_t>(host_out));
  for (uint32_t block = 0; block < kGridSize; ++block) {
    const uint32_t base = block * kBlockSize;
    for (uint32_t lane = 0; lane < kBlockSize; ++lane) {
      ASSERT_EQ(host_out[base + lane],
                static_cast<int32_t>(base + (63 - lane) + 1))
          << "block=" << block << " lane=" << lane;
    }
  }
}

TEST(MacaRuntimeTest, RejectsLaunchAboveMaxBlockSize) {
  MacaRuntime runtime;
  const std::vector<MacaKernel>& kernels = runtime.LoadModule(DeviceImagePath());
  ASSERT_EQ(kernels.size(), 1u);

  KernelArgPack args;
  const LaunchResult result = runtime.LaunchKernel(
      kernels.front(),
      LaunchConfig{.grid_dim_x = 1, .block_dim_x = 1024}, args);
  EXPECT_FALSE(result.ok);
  EXPECT_NE(result.error_message.find("max_block_size"), std::string::npos);
}

TEST(MacaRuntimeTest, RejectsUnsupportedMultidimensionalLaunch) {
  MacaRuntime runtime;
  const std::vector<MacaKernel>& kernels = runtime.LoadModule(DeviceImagePath());
  ASSERT_EQ(kernels.size(), 1u);

  KernelArgPack args;
  const LaunchResult result = runtime.LaunchKernel(
      kernels.front(),
      LaunchConfig{.grid_dim_x = 1, .block_dim_x = 64, .block_dim_y = 2}, args);
  EXPECT_FALSE(result.ok);
  EXPECT_NE(result.error_message.find("1-D"), std::string::npos);
}

TEST(MacaRuntimeTest, RejectsExtraVisibleArguments) {
  MacaRuntime runtime;
  const std::vector<MacaKernel>& kernels = runtime.LoadModule(DeviceImagePath());
  ASSERT_EQ(kernels.size(), 1u);

  KernelArgPack args;
  args.PushU64(0);
  args.PushU64(0);
  args.PushU64(0);
  args.PushU64(0);
  args.PushU64(0);
  const LaunchResult result = runtime.LaunchKernel(
      kernels.front(),
      LaunchConfig{.grid_dim_x = 1, .block_dim_x = 64}, args);
  EXPECT_FALSE(result.ok);
  EXPECT_NE(result.error_message.find("visible arguments"), std::string::npos);
}

TEST(MacaRuntimeTest, RejectsOversizedArgument) {
  MacaRuntime runtime;
  const std::vector<MacaKernel>& kernels = runtime.LoadModule(DeviceImagePath());
  ASSERT_EQ(kernels.size(), 1u);

  KernelArgPack args;
  args.PushU64(0);
  args.PushU64(0);
  args.PushU64(0);
  args.PushU64(0);  // N is a 4-byte argument in the metadata
  const LaunchResult result = runtime.LaunchKernel(
      kernels.front(),
      LaunchConfig{.grid_dim_x = 1, .block_dim_x = 64}, args);
  EXPECT_FALSE(result.ok);
  EXPECT_NE(result.error_message.find("metadata size"), std::string::npos);
}

}  // namespace
}  // namespace gpu_model
