#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "debug/trace/document.h"
#include "debug/trace/event.h"
#include "debug/trace/sink.h"
#include "program/loader/maca_device_image_loader.h"
#include "runtime/exec_engine/exec_engine.h"
#include "runtime/maca_runtime/maca_runtime.h"
#include "utils/config/kernel_arg_pack.h"

namespace gpu_model {
namespace {

std::filesystem::path FixturePath(std::string_view name) {
  return std::filesystem::path(GPU_MODEL_TEST_REPO_ROOT) /
         "tests/fixtures/xcore1000" / std::filesystem::path(name);
}

std::filesystem::path DeviceImagePath() { return FixturePath("vecadd.device.elf"); }

std::vector<std::byte> ReadFixtureBytes(std::string_view name) {
  const std::filesystem::path path = FixturePath(name);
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
  EXPECT_EQ(kernel.descriptor.raw_enable_setup_of_stregs, 0x0au);
  EXPECT_TRUE(kernel.descriptor.enable_setup.dispatch_ptr);
  EXPECT_TRUE(kernel.descriptor.enable_setup.kernarg_segment_ptr);
  EXPECT_EQ(kernel.descriptor.resource_limits.waves_per_dpc_limit, 416u);
  EXPECT_EQ(kernel.descriptor.resource_limits.workgroups_per_ap, 16u);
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
  EXPECT_EQ(kernel.descriptor.resource2.bsm_size_bytes(), 512u);
  EXPECT_EQ(kernel.descriptor.resource2.user_streg_count, 6u);
  EXPECT_TRUE(kernel.descriptor.resource2.streg_block_id_x_on);
}

TEST(MacaDeviceImageLoaderTest, DecodesHsaStyle2dKernelDescriptor) {
  MacaDeviceImageLoader loader;
  const std::vector<MacaKernel> kernels =
      loader.Load(FixturePath("sm_copy.device.elf"));
  ASSERT_EQ(kernels.size(), 1u);
  const MacaKernel& kernel = kernels.front();
  EXPECT_EQ(kernel.metadata.max_block_size, 512u);
  EXPECT_EQ(kernel.metadata.kernarg_size_bytes, 104u);
  EXPECT_EQ(kernel.metadata.shared_memory_bytes, 1088u);
  ASSERT_TRUE(kernel.descriptor.present);
  EXPECT_EQ(kernel.descriptor.entry_offset_bytes, 0x700u);
  // sm_copy uses only the kernarg setup, so it lands in s0:s1 and the
  // descriptor enables no dispatch-pointer STReg.
  EXPECT_EQ(kernel.descriptor.raw_enable_setup_of_stregs, 0x08u);
  EXPECT_FALSE(kernel.descriptor.enable_setup.dispatch_ptr);
  EXPECT_TRUE(kernel.descriptor.enable_setup.kernarg_segment_ptr);
  EXPECT_EQ(kernel.descriptor.resource2.user_streg_count, 4u);
  EXPECT_TRUE(kernel.descriptor.resource2.streg_block_id_x_on);
  EXPECT_TRUE(kernel.descriptor.resource2.streg_block_id_y_on);
  EXPECT_FALSE(kernel.descriptor.resource2.streg_block_id_z_on);
  EXPECT_EQ(kernel.descriptor.resource2.enable_mtreg_id, 1u);
  // 1088 B static shared rounds up to 3 x 512 B granules.
  EXPECT_EQ(kernel.descriptor.resource2.bsm_size_granules, 3u);
  EXPECT_EQ(kernel.descriptor.resource2.bsm_size_bytes(), 1536u);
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

TEST(MacaRuntimeTest, LaunchesNoinlineDeviceFunctionThroughModuleText) {
  constexpr uint32_t kElementCount = 64;

  MacaRuntime runtime;
  const std::vector<MacaKernel>& kernels =
      runtime.LoadModule(FixturePath("device_call.device.elf"));
  ASSERT_EQ(kernels.size(), 1u);
  // The kernel reaches its noinline helper at a lower .text address via
  // get_pc/set_pc, so the launch must execute the module-wide text.
  EXPECT_FALSE(kernels.front().module_text.empty());
  EXPECT_EQ(kernels.front().module_text_address, 0x1000u);
  EXPECT_EQ(kernels.front().entry_offset, 0x100u);

  const uint64_t in = runtime.Malloc(kElementCount * sizeof(int32_t));
  const uint64_t out = runtime.Malloc(kElementCount * sizeof(int32_t));
  std::vector<int32_t> host_in(kElementCount);
  std::vector<int32_t> host_out(kElementCount, -1);
  for (uint32_t index = 0; index < kElementCount; ++index) {
    host_in[index] = static_cast<int32_t>(index);
  }
  runtime.CopyToDevice(in, std::span<const int32_t>(host_in));
  runtime.CopyToDevice(out, std::span<const int32_t>(host_out));

  KernelArgPack args;
  args.PushU64(in);
  args.PushU64(out);
  args.PushU32(kElementCount);
  const LaunchResult result = runtime.LaunchKernel(
      kernels.front(), LaunchConfig{.grid_dim_x = 1, .block_dim_x = 64}, args);
  ASSERT_TRUE(result.ok) << result.error_message;
  runtime.CopyFromDevice(out, std::span<int32_t>(host_out));
  for (uint32_t index = 0; index < kElementCount; ++index) {
    EXPECT_EQ(host_out[index], static_cast<int32_t>(3 * index + 1))
        << "index=" << index;
  }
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

class RecordingTraceSink : public TraceSink {
 public:
  void OnEvent(const TraceEvent& event) override { events.push_back(event); }
  void OnKernelSnapshot(const TraceKernelSnapshot& snapshot) override {
    kernel = snapshot;
    has_kernel = true;
  }
  void OnSummarySnapshot(const TraceSummarySnapshot& snapshot) override {
    summary = snapshot;
    has_summary = true;
  }

  std::vector<TraceEvent> events;
  TraceKernelSnapshot kernel;
  TraceSummarySnapshot summary;
  bool has_kernel = false;
  bool has_summary = false;
};

TEST(MacaRuntimeTest, EmitsOccupancyAndTraceSummary) {
  constexpr uint32_t kElementCount = 1024;
  RecordingTraceSink sink;
  ExecEngine engine(&sink);
  MacaRuntime runtime(&engine);
  const std::vector<MacaKernel>& kernels = runtime.LoadModule(DeviceImagePath());
  ASSERT_EQ(kernels.size(), 1u);

  const uint64_t a = runtime.Malloc(kElementCount * sizeof(float));
  const uint64_t b = runtime.Malloc(kElementCount * sizeof(float));
  const uint64_t c = runtime.Malloc(kElementCount * sizeof(float));
  std::vector<float> host(kElementCount, 1.0f);
  runtime.CopyToDevice(a, std::span<const float>(host));
  runtime.CopyToDevice(b, std::span<const float>(host));

  KernelArgPack args;
  args.PushU64(a);
  args.PushU64(b);
  args.PushU64(c);
  args.PushU32(kElementCount);

  const LaunchResult result = runtime.LaunchKernel(
      kernels.front(),
      LaunchConfig{.grid_dim_x = 4, .block_dim_x = 256}, args,
      ExecutionMode::Functional);
  ASSERT_TRUE(result.ok) << result.error_message;

  ASSERT_TRUE(sink.has_kernel);
  EXPECT_EQ(sink.kernel.kernel_name, "_Z6vecAddPKfS0_Pfi");
  EXPECT_EQ(sink.kernel.grid_dim_x, 4u);
  EXPECT_EQ(sink.kernel.block_dim_x, 256u);
  EXPECT_EQ(sink.kernel.kernel_mtreg_count, 8u);
  EXPECT_EQ(sink.kernel.kernel_streg_count, 12u);
  EXPECT_GT(sink.kernel.theoretical_max_waves_per_peu, 0u);
  EXPECT_GT(sink.kernel.theoretical_max_blocks_per_ap, 0u);
  EXPECT_GE(sink.kernel.theoretical_occupancy_pct, 0.0f);

  ASSERT_TRUE(sink.has_summary);
  EXPECT_EQ(sink.summary.kernel_status, "PASS");
  EXPECT_GT(sink.summary.gpu_tot_sim_cycle, 0u);
  EXPECT_EQ(sink.summary.gpu_tot_sim_insn, result.stats.instructions_issued);

  bool saw_launch_event = false;
  bool saw_block_event = false;
  for (const TraceEvent& event : sink.events) {
    saw_launch_event = saw_launch_event || event.kind == TraceEventKind::Launch;
    saw_block_event = saw_block_event || event.kind == TraceEventKind::BlockPlaced;
  }
  EXPECT_TRUE(saw_launch_event);
  EXPECT_TRUE(saw_block_event);
  EXPECT_EQ(result.stats.memory_ops > 0, true);
  EXPECT_GT(result.stats.global_loads, 0u);
}

TEST(MacaRuntimeTest, FunctionalMtMatchesSt) {
  constexpr uint32_t kElementCount = 4096;
  ExecEngine engine;
  MacaRuntime runtime(&engine);
  const std::vector<MacaKernel>& kernels = runtime.LoadModule(DeviceImagePath());
  ASSERT_EQ(kernels.size(), 1u);

  const uint64_t a = runtime.Malloc(kElementCount * sizeof(float));
  const uint64_t b = runtime.Malloc(kElementCount * sizeof(float));
  const uint64_t c = runtime.Malloc(kElementCount * sizeof(float));
  std::vector<float> host_a(kElementCount);
  std::vector<float> host_b(kElementCount);
  for (uint32_t index = 0; index < kElementCount; ++index) {
    host_a[index] = static_cast<float>(index);
    host_b[index] = static_cast<float>(2 * index);
  }
  runtime.CopyToDevice(a, std::span<const float>(host_a));
  runtime.CopyToDevice(b, std::span<const float>(host_b));

  KernelArgPack args;
  args.PushU64(a);
  args.PushU64(b);
  args.PushU64(c);
  args.PushU32(kElementCount);

  const auto run = [&](FunctionalExecutionConfig config) {
    engine.SetFunctionalExecutionConfig(config);
    const LaunchResult result = runtime.LaunchKernel(
        kernels.front(),
        LaunchConfig{.grid_dim_x = 16, .block_dim_x = 256}, args,
        ExecutionMode::Functional);
    EXPECT_TRUE(result.ok) << result.error_message;
    std::vector<float> out(kElementCount);
    runtime.CopyFromDevice(c, std::span<float>(out));
    return out;
  };
  const std::vector<float> st = run(FunctionalExecutionConfig{
      .mode = FunctionalExecutionMode::SingleThreaded});
  const std::vector<float> mt = run(FunctionalExecutionConfig{
      .mode = FunctionalExecutionMode::MultiThreaded, .worker_threads = 4});
  ASSERT_EQ(st, mt);
  for (uint32_t index = 0; index < kElementCount; ++index) {
    ASSERT_EQ(st[index], static_cast<float>(3 * index)) << "index=" << index;
  }
}

TEST(MacaRuntimeTest, CycleSharedBarrierMatchesFunctional) {
  constexpr uint32_t kBlockSize = 64;
  constexpr uint32_t kElementCount = 128;
  constexpr uint32_t kGridSize = 2;

  MacaRuntime runtime;
  const std::vector<MacaKernel>& kernels =
      runtime.LoadModule(FixturePath("shared_reverse.device.elf"));
  ASSERT_EQ(kernels.size(), 1u);
  const MacaKernel& kernel = kernels.front();

  const uint64_t in = runtime.Malloc(kElementCount * sizeof(int32_t));
  const uint64_t out = runtime.Malloc(kElementCount * sizeof(int32_t));
  std::vector<int32_t> host_in(kElementCount);
  for (uint32_t index = 0; index < kElementCount; ++index) {
    host_in[index] = static_cast<int32_t>(index + 1);
  }
  runtime.CopyToDevice(in, std::span<const int32_t>(host_in));

  KernelArgPack args;
  args.PushU64(in);
  args.PushU64(out);
  args.PushU32(kElementCount);

  const auto run = [&](ExecutionMode mode) {
    const LaunchResult result = runtime.LaunchKernel(
        kernel,
        LaunchConfig{.grid_dim_x = kGridSize, .block_dim_x = kBlockSize}, args,
        mode);
    EXPECT_TRUE(result.ok) << result.error_message;
    std::vector<int32_t> host_out(kElementCount, -1);
    runtime.CopyFromDevice(out, std::span<int32_t>(host_out));
    return host_out;
  };
  const std::vector<int32_t> functional = run(ExecutionMode::Functional);
  const std::vector<int32_t> cycle = run(ExecutionMode::Cycle);
  ASSERT_EQ(functional, cycle);
  for (uint32_t block = 0; block < kGridSize; ++block) {
    const uint32_t base = block * kBlockSize;
    for (uint32_t lane = 0; lane < kBlockSize; ++lane) {
      ASSERT_EQ(cycle[base + lane],
                static_cast<int32_t>(base + (63 - lane) + 1));
    }
  }
}

TEST(MacaRuntimeTest, CycleModeHonorsMemoryLatencyModel) {
  constexpr uint32_t kElementCount = 1024;
  ExecEngine engine;
  MacaRuntime runtime(&engine);
  const std::vector<MacaKernel>& kernels = runtime.LoadModule(DeviceImagePath());
  ASSERT_EQ(kernels.size(), 1u);

  const uint64_t a = runtime.Malloc(kElementCount * sizeof(float));
  const uint64_t b = runtime.Malloc(kElementCount * sizeof(float));
  const uint64_t c = runtime.Malloc(kElementCount * sizeof(float));
  std::vector<float> host(kElementCount, 1.0f);
  runtime.CopyToDevice(a, std::span<const float>(host));
  runtime.CopyToDevice(b, std::span<const float>(host));

  KernelArgPack args;
  args.PushU64(a);
  args.PushU64(b);
  args.PushU64(c);
  args.PushU32(kElementCount);

  const auto launch = [&](uint64_t dram_latency) {
    engine.SetGlobalMemoryLatencyProfile(dram_latency, 20, 8);
    const LaunchResult result = runtime.LaunchKernel(
        kernels.front(),
        LaunchConfig{.grid_dim_x = 4, .block_dim_x = 256}, args,
        ExecutionMode::Cycle);
    EXPECT_TRUE(result.ok) << result.error_message;
    return result.total_cycles;
  };

  const uint64_t fast_cycles = launch(40);
  const uint64_t slow_cycles = launch(400);
  EXPECT_GT(fast_cycles, 0u);
  EXPECT_GT(slow_cycles, fast_cycles);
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

TEST(MacaRuntimeTest, RejectsLaunchAboveDeviceBlockLimit) {
  MacaRuntime runtime;
  const std::vector<MacaKernel>& kernels = runtime.LoadModule(DeviceImagePath());
  ASSERT_EQ(kernels.size(), 1u);

  // The real runtime recompiles kernels whose compiled max_block_size is
  // below the requested block size; the model accepts up to the device limit
  // and rejects anything larger.
  KernelArgPack args;
  const LaunchResult result = runtime.LaunchKernel(
      kernels.front(),
      LaunchConfig{.grid_dim_x = 1, .block_dim_x = 2048}, args);
  EXPECT_FALSE(result.ok);
  EXPECT_NE(result.error_message.find("device max block size"),
            std::string::npos);
}

std::vector<int32_t> ExpectedMultiBarrier(uint32_t grid_dim) {
  constexpr uint32_t kBlockDim = 128;
  std::vector<int32_t> expected(grid_dim * kBlockDim, 0);
  for (uint32_t block = 0; block < grid_dim; ++block) {
    const int32_t base = static_cast<int32_t>(block * kBlockDim);
    std::vector<int32_t> tile(kBlockDim, 0);
    for (uint32_t tid = 0; tid < kBlockDim; ++tid) {
      tile[tid] = base + static_cast<int32_t>(tid) + 3;
    }
    std::vector<int32_t> stage1(kBlockDim, 0);
    for (uint32_t tid = 0; tid < kBlockDim; ++tid) {
      stage1[tid] = tid < kBlockDim / 2
                        ? tile[tid] + tile[kBlockDim - 1 - tid]
                        : tile[tid] - tile[kBlockDim - 1 - tid];
    }
    for (uint32_t tid = 0; tid < kBlockDim; ++tid) {
      int32_t mixed = stage1[tid];
      if (tid < kBlockDim / 4) {
        mixed += 11;
      } else if (tid < 3 * kBlockDim / 4) {
        mixed -= 7;
      } else {
        mixed += 5;
      }
      if (tid < kBlockDim / 2) {
        mixed += stage1[(tid + 17) & (kBlockDim - 1)];
      } else {
        mixed -= stage1[(tid + 23) & (kBlockDim - 1)];
      }
      expected[block * kBlockDim + tid] = mixed;
    }
  }
  return expected;
}

TEST(MacaRuntimeTest, LaunchesHsaStyle2dKernelWithBarrier) {
  constexpr uint32_t kWidth = 32;
  constexpr uint32_t kHeight = 32;
  constexpr uint32_t kTile = 16;
  constexpr uint32_t kElementCount = kWidth * kHeight;

  MacaRuntime runtime;
  const std::vector<MacaKernel>& kernels =
      runtime.LoadModule(FixturePath("sm_copy.device.elf"));
  ASSERT_EQ(kernels.size(), 1u);
  const MacaKernel& kernel = kernels.front();
  ASSERT_EQ(kernel.metadata.shared_memory_bytes, 1088u);

  const uint64_t in = runtime.Malloc(kElementCount * sizeof(float));
  const uint64_t out = runtime.Malloc(kElementCount * sizeof(float));
  std::vector<float> host_in(kElementCount);
  std::vector<float> host_out(kElementCount, -1.0f);
  for (uint32_t index = 0; index < kElementCount; ++index) {
    host_in[index] = static_cast<float>(index);
  }
  runtime.CopyToDevice(in, std::span<const float>(host_in));
  runtime.CopyToDevice(out, std::span<const float>(host_out));

  KernelArgPack args;
  args.PushU64(in);
  args.PushU64(out);
  args.PushU32(kWidth);
  args.PushU32(kHeight);

  const LaunchResult result = runtime.LaunchKernel(
      kernel,
      LaunchConfig{.grid_dim_x = 2,
                   .grid_dim_y = 2,
                   .block_dim_x = kTile,
                   .block_dim_y = kTile,
                   .shared_memory_bytes = kTile * (kTile + 1) * sizeof(float)},
      args);
  ASSERT_TRUE(result.ok) << result.error_message;
  runtime.CopyFromDevice(out, std::span<float>(host_out));
  for (uint32_t index = 0; index < kElementCount; ++index) {
    ASSERT_EQ(host_out[index], host_in[index]) << "index=" << index;
  }
}

TEST(MacaRuntimeTest, LaunchesMultiWaveBarrierKernel) {
  constexpr uint32_t kGridDim = 8;
  constexpr uint32_t kBlockDim = 128;
  constexpr uint32_t kElementCount = kGridDim * kBlockDim;

  MacaRuntime runtime;
  const std::vector<MacaKernel>& kernels =
      runtime.LoadModule(FixturePath("conditional_multibarrier.device.elf"));
  ASSERT_EQ(kernels.size(), 1u);

  const uint64_t out = runtime.Malloc(kElementCount * sizeof(int32_t));
  std::vector<int32_t> host_out(kElementCount, -1);
  runtime.CopyToDevice(out, std::span<const int32_t>(host_out));

  KernelArgPack args;
  args.PushU64(out);
  const LaunchResult result = runtime.LaunchKernel(
      kernels.front(),
      LaunchConfig{.grid_dim_x = kGridDim, .block_dim_x = kBlockDim}, args);
  ASSERT_TRUE(result.ok) << result.error_message;
  runtime.CopyFromDevice(out, std::span<int32_t>(host_out));

  const std::vector<int32_t> expected = ExpectedMultiBarrier(kGridDim);
  uint32_t mismatches = 0;
  for (uint32_t index = 0; index < kElementCount; ++index) {
    if (host_out[index] != expected[index]) {
      if (mismatches < 24) {
        std::printf("MISMATCH index=%u got=%d expected=%d\n", index,
                    host_out[index], expected[index]);
      }
      ++mismatches;
    }
  }
  EXPECT_EQ(mismatches, 0u);
}

TEST(MacaRuntimeTest, LaunchesDynamicSharedKernel) {
  constexpr uint32_t kBlocks = 4;
  constexpr uint32_t kBlockDim = 64;

  MacaRuntime runtime;
  const std::vector<MacaKernel>& kernels =
      runtime.LoadModule(FixturePath("dynamic_shared_sum.device.elf"));
  ASSERT_EQ(kernels.size(), 1u);

  const uint64_t out = runtime.Malloc(kBlocks * sizeof(int32_t));
  std::vector<int32_t> host_out(kBlocks, -1);
  runtime.CopyToDevice(out, std::span<const int32_t>(host_out));

  KernelArgPack args;
  args.PushU64(out);
  const LaunchResult result = runtime.LaunchKernel(
      kernels.front(),
      LaunchConfig{.grid_dim_x = kBlocks,
                   .block_dim_x = kBlockDim,
                   .shared_memory_bytes = kBlockDim * sizeof(int32_t)},
      args);
  ASSERT_TRUE(result.ok) << result.error_message;
  runtime.CopyFromDevice(out, std::span<int32_t>(host_out));
  const int32_t expected =
      static_cast<int32_t>(kBlockDim * (kBlockDim + 1) / 2);
  for (uint32_t block = 0; block < kBlocks; ++block) {
    ASSERT_EQ(host_out[block], expected) << "block=" << block;
  }
}

TEST(MacaRuntimeTest, LaunchesBarrierLoopReductionKernel) {
  constexpr uint32_t kElementCount = 1024;
  constexpr uint32_t kGridDim = 4;
  constexpr uint32_t kBlockDim = 256;

  MacaRuntime runtime;
  const std::vector<MacaKernel>& kernels =
      runtime.LoadModule(FixturePath("block_reduce_sum.device.elf"));
  ASSERT_EQ(kernels.size(), 1u);

  const uint64_t in = runtime.Malloc(kElementCount * sizeof(float));
  const uint64_t out = runtime.Malloc(kGridDim * sizeof(float));
  std::vector<float> host_in(kElementCount, 1.0f);
  std::vector<float> host_out(kGridDim, -1.0f);
  runtime.CopyToDevice(in, std::span<const float>(host_in));
  runtime.CopyToDevice(out, std::span<const float>(host_out));

  KernelArgPack args;
  args.PushU64(in);
  args.PushU64(out);
  args.PushU32(kElementCount);
  const LaunchResult result = runtime.LaunchKernel(
      kernels.front(),
      LaunchConfig{.grid_dim_x = kGridDim, .block_dim_x = kBlockDim}, args);
  ASSERT_TRUE(result.ok) << result.error_message;
  runtime.CopyFromDevice(out, std::span<float>(host_out));
  for (uint32_t block = 0; block < kGridDim; ++block) {
    EXPECT_FLOAT_EQ(host_out[block],
                    static_cast<float>(kElementCount / kGridDim))
        << "block=" << block;
  }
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

TEST(MacaDeviceImageLoaderTest, RebasesDataRelocationsIntoModelMemory) {
  const std::vector<std::byte> bytes =
      ReadFixtureBytes("symbol_address.device.elf");
  ASSERT_FALSE(bytes.empty());

  MacaRuntime runtime;
  const MacaDeviceImage image = runtime.LoadImageFromBytes(bytes);
  ASSERT_EQ(image.relocations.size(), 1u);
  EXPECT_EQ(image.relocations.front().offset, 0x20a0u);
  EXPECT_EQ(image.relocations.front().symbol_value, 0x3000u);

  const auto symbol =
      std::find_if(image.symbols.begin(), image.symbols.end(),
                   [](const MacaImageSymbol& candidate) {
                     return candidate.name == "globalConst";
                   });
  ASSERT_NE(symbol, image.symbols.end());
  EXPECT_EQ(symbol->address, image.base + 0x3000u);

  uint64_t slot = 0;
  runtime.memory().ReadGlobal(
      image.base + 0x20a0u,
      std::span<std::byte>(reinterpret_cast<std::byte*>(&slot), sizeof(slot)));
  EXPECT_EQ(slot, symbol->address);
}

}  // namespace
}  // namespace gpu_model
