#include "runtime/maca_runtime/maca_runtime.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "program/loader/maca_device_image_loader.h"

namespace gpu_model {

namespace {

uint32_t MetadataKernargSize(const MacaKernel& kernel) {
  uint32_t size = kernel.metadata.kernarg_size_bytes;
  if (size == 0) {
    for (const MacaKernelArg& arg : kernel.metadata.args) {
      size = std::max<uint32_t>(size, arg.offset_bytes + arg.size_bytes);
    }
  }
  return size;
}

uint64_t AlignUp(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1u) & ~(alignment - 1u);
}

// C500 supports 1..1024 threads per block.
constexpr uint32_t kMaxDeviceThreadsPerBlock = 1024;

uint64_t ComputeMaxThreadsPerBlock(const MacaKernelMetadata& metadata,
                                   const RuntimeDeviceProperties& device) {
  const uint64_t device_limit = device.max_threads_per_block > 0
                                    ? static_cast<uint64_t>(device.max_threads_per_block)
                                    : 0;
  if (metadata.max_block_size == 0) {
    return device_limit;
  }
  if (device_limit == 0) {
    return metadata.max_block_size;
  }
  return std::min<uint64_t>(metadata.max_block_size, device_limit);
}

void WriteKernelValue(MemorySystem& memory, uint64_t kernarg, uint32_t offset,
                      uint32_t size_bytes, uint64_t value) {
  if (size_bytes >= sizeof(uint64_t)) {
    memory.Write(MemoryPoolKind::Kernarg, kernarg + offset,
                 std::span<const std::byte>(
                     reinterpret_cast<const std::byte*>(&value), sizeof(value)));
  } else if (size_bytes >= sizeof(uint32_t)) {
    const uint32_t value32 = static_cast<uint32_t>(value);
    memory.Write(MemoryPoolKind::Kernarg, kernarg + offset,
                 std::span<const std::byte>(
                     reinterpret_cast<const std::byte*>(&value32), sizeof(value32)));
  }
}

}  // namespace

MacaRuntime::MacaRuntime(ExecEngine* engine) : model_runtime_(engine) {}

uint64_t MacaRuntime::Malloc(size_t bytes) { return model_runtime_.Malloc(bytes); }

uint64_t MacaRuntime::MallocManaged(size_t bytes) {
  return model_runtime_.MallocManaged(bytes);
}

void MacaRuntime::Free(uint64_t address) { model_runtime_.Free(address); }

void MacaRuntime::MemsetD8(uint64_t address, uint8_t value, size_t bytes) {
  const std::vector<std::byte> fill(bytes, static_cast<std::byte>(value));
  memory().WriteGlobal(address, fill);
}

const std::vector<MacaKernel>& MacaRuntime::LoadModule(
    const std::filesystem::path& path) {
  kernels_ = LoadImage(path).kernels;
  return kernels_;
}

namespace {

constexpr uint64_t kDeviceImageAlignment = 65536;

/// Maps a parsed device image above everything already present in global
/// memory, preserving the ELF's relative layout. Kernel entry addresses and
/// data symbols are rebased so get_pc-relative code finds its data.
void MapDeviceImage(MemorySystem& memory, MacaDeviceImage& image) {
  uint64_t image_extent = 0;
  for (const MacaImageSegment& segment : image.segments) {
    image_extent = std::max(image_extent, segment.address + segment.size);
  }
  const uint64_t base =
      AlignUp(memory.global_memory_size(), kDeviceImageAlignment);
  if (image_extent != 0) {
    memory.EnsureGlobalSize(base + image_extent);
  }
  for (const MacaImageSegment& segment : image.segments) {
    if (!segment.bytes.empty()) {
      memory.WriteGlobal(base + segment.address, segment.bytes);
    }
  }
  image.base = base;
  for (MacaKernel& kernel : image.kernels) {
    kernel.code_address = base + kernel.text_address;
    if (!kernel.module_text.empty()) {
      kernel.module_code_address = base + kernel.module_text_address;
    }
  }
  for (MacaImageSymbol& symbol : image.symbols) {
    symbol.address += base;
  }
  // Rebase the image's 64-bit GOT/data slots now that the load base is known.
  for (const MacaImageRelocation& relocation : image.relocations) {
    const uint64_t value = base + relocation.symbol_value +
                           static_cast<uint64_t>(relocation.addend);
    memory.WriteGlobal(
        base + relocation.offset,
        std::span<const std::byte>(
            reinterpret_cast<const std::byte*>(&value), sizeof(value)));
  }
}

}  // namespace

MacaDeviceImage MacaRuntime::LoadImage(const std::filesystem::path& path) {
  MacaDeviceImageLoader loader;
  MacaDeviceImage image = loader.LoadImage(path);
  MapDeviceImage(memory(), image);
  return image;
}

MacaDeviceImage MacaRuntime::LoadImageFromBytes(std::span<const std::byte> bytes,
                                                std::string_view source_name) {
  MacaDeviceImageLoader loader;
  MacaDeviceImage image = loader.LoadImageFromBytes(bytes, source_name);
  MapDeviceImage(memory(), image);
  return image;
}

const MacaKernel* MacaRuntime::GetFunction(std::string_view name) const {
  for (const MacaKernel& kernel : kernels_) {
    if (kernel.name == name) {
      return &kernel;
    }
  }
  return nullptr;
}

MacaFuncAttributes MacaRuntime::GetFuncAttributes(
    const MacaKernel& kernel) const {
  const RuntimeDeviceProperties device = model_runtime_.GetDeviceProperties();
  MacaFuncAttributes attributes;
  // mcruntime maps mcc::Kernel::version to binaryVersion; the macahca metadata
  // exposes the same version at module scope.
  attributes.binary_version = static_cast<int>(kernel.metadata.version_major);
  attributes.cache_mode_ca = 0;
  attributes.const_size_bytes = 0;
  attributes.local_size_bytes = kernel.metadata.private_memory_bytes;
  const uint64_t shared_bytes = kernel.metadata.shared_memory_bytes;
  const uint64_t device_shared =
      static_cast<uint64_t>(device.shared_mem_per_block);
  attributes.max_dynamic_shared_size_bytes =
      shared_bytes >= device_shared
          ? 0
          : static_cast<int>(device_shared - shared_bytes);
  attributes.max_threads_per_block =
      static_cast<int>(ComputeMaxThreadsPerBlock(kernel.metadata, device));
  attributes.num_regs = static_cast<int>(kernel.metadata.mtreg_count);
  attributes.preferred_shmem_carveout = 50;
  attributes.ptx_version = 10;
  attributes.shared_size_bytes = static_cast<size_t>(shared_bytes);
  return attributes;
}

LaunchResult MacaRuntime::LaunchKernel(const MacaKernel& kernel,
                                     LaunchConfig config,
                                     const KernelArgPack& args,
                                     ExecutionMode mode, TraceSink* trace,
                                     uint64_t launch_index) {
  LaunchResult result;
  const RuntimeDeviceProperties device = model_runtime_.GetDeviceProperties();

  const uint64_t block_size = static_cast<uint64_t>(config.block_dim_x) *
                              config.block_dim_y * config.block_dim_z;
  // The real MACA runtime recompiles kernels whose compiled max_block_size is
  // below the requested block size; the model executes the same text, so the
  // launch only has to fit the device limit. mcFuncGetAttributes still reports
  // min(kernel max_block_size, device limit), matching mcruntime.
  const uint64_t device_max_threads =
      device.max_threads_per_block > 0
          ? static_cast<uint64_t>(device.max_threads_per_block)
          : static_cast<uint64_t>(kMaxDeviceThreadsPerBlock);
  if (device_max_threads != 0 && block_size > device_max_threads) {
    result.error_message = "block size " + std::to_string(block_size) +
                           " exceeds device max block size " +
                           std::to_string(device_max_threads);
    return result;
  }
  if (device.max_threads_dim[0] > 0 &&
      config.block_dim_x > static_cast<uint32_t>(device.max_threads_dim[0])) {
    result.error_message = "blockDim.x exceeds device limit";
    return result;
  }
  if (device.max_threads_dim[1] > 0 &&
      config.block_dim_y > static_cast<uint32_t>(device.max_threads_dim[1])) {
    result.error_message = "blockDim.y exceeds device limit";
    return result;
  }
  if (device.max_threads_dim[2] > 0 &&
      config.block_dim_z > static_cast<uint32_t>(device.max_threads_dim[2])) {
    result.error_message = "blockDim.z exceeds device limit";
    return result;
  }

  const size_t visible_args = kernel.metadata.VisibleArgCount();
  if (args.size() > visible_args) {
    result.error_message = "kernel " + kernel.name + " accepts " +
                           std::to_string(visible_args) +
                           " visible arguments, got " +
                           std::to_string(args.size());
    return result;
  }
  for (size_t index = 0; index < args.size(); ++index) {
    const MacaKernelArg& arg = kernel.metadata.args[index];
    const size_t provided = args.bytes(index).size();
    if (provided > arg.size_bytes) {
      result.error_message = "argument " + std::to_string(index) + " (" +
                             arg.name + ") is " + std::to_string(provided) +
                             " bytes, metadata size is " +
                             std::to_string(arg.size_bytes);
      return result;
    }
  }

  const uint64_t static_shared = kernel.metadata.shared_memory_bytes;
  const uint64_t total_shared = static_shared + config.shared_memory_bytes;
  if (total_shared > static_cast<uint64_t>(device.shared_mem_per_block)) {
    result.error_message = "shared memory " + std::to_string(total_shared) +
                           " bytes exceeds device limit " +
                           std::to_string(device.shared_mem_per_block);
    return result;
  }

  MemorySystem& memory_system = memory();
  const uint32_t kernarg_size =
      std::max<uint32_t>(1, MetadataKernargSize(kernel));
  const uint64_t alignment =
      std::max<uint64_t>(1, kernel.metadata.kernarg_align_bytes);
  const uint64_t kernarg_raw = memory_system.Allocate(
      MemoryPoolKind::Kernarg,
      static_cast<size_t>(kernarg_size) + static_cast<size_t>(alignment) - 1);
  const uint64_t kernarg = AlignUp(kernarg_raw, alignment);
  for (size_t index = 0; index < args.size(); ++index) {
    const MacaKernelArg& arg = kernel.metadata.args[index];
    const std::vector<std::byte>& bytes = args.bytes(index);
    if (!bytes.empty()) {
      memory_system.Write(MemoryPoolKind::Kernarg, kernarg + arg.offset_bytes,
                          std::span<const std::byte>(bytes.data(), bytes.size()));
    }
  }
  for (size_t index = visible_args; index < kernel.metadata.args.size();
       ++index) {
    const MacaKernelArg& arg = kernel.metadata.args[index];
    uint64_t value = 0;
    if (arg.param_pass == "hidden_global_offset_x") {
      value = config.global_offset_x;
    } else if (arg.param_pass == "hidden_global_offset_y") {
      value = config.global_offset_y;
    } else if (arg.param_pass == "hidden_global_offset_z") {
      value = config.global_offset_z;
    } else {
      continue;  // remaining hidden slots stay zero
    }
    WriteKernelValue(memory_system, kernarg, arg.offset_bytes, arg.size_bytes,
                     value);
  }
  config.shared_memory_bytes = static_cast<uint32_t>(total_shared);

  // The functional machine writes the HSA-style dispatch packet itself so
  // the device-visible layout has a single owner.
  const uint64_t dispatch = memory_system.Allocate(MemoryPoolKind::Constant, 64);

  MacaLaunchRequest request{
      .kernel = &kernel,
      .config = config,
      .addresses = MacaKernelAddresses{.dispatch = dispatch, .kernarg = kernarg},
      .mode = mode,
      .functional = FunctionalExecutionConfig{},
      .cycle = MacaCycleTiming{},
      .trace = trace,
      .launch_index = launch_index,
  };
  return model_runtime_.LaunchMacaKernel(request);
}

MemorySystem& MacaRuntime::memory() { return model_runtime_.memory(); }

const MemorySystem& MacaRuntime::memory() const { return model_runtime_.memory(); }

ModelRuntime& MacaRuntime::model_runtime() { return model_runtime_; }

}  // namespace gpu_model
