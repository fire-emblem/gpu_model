// Model-backed implementation of the MACA runtime API (mc_runtime_api).
//
// This shared library lets host programs written against the real MetaX
// `mc_runtime.h` execute on the functional model instead of C500 hardware.
// It implements the subset needed by the integrated mcruntime API tests:
// device queries, memory management/copies, streams (synchronous), module
// loading from `.mcfb`/device ELF images, function lookup and kernel launch
// (including the MC_LAUNCH_PARAM_BUFFER form).

#include "mc_runtime.h"

#include <elf.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <vector>

#include "program/loader/maca_device_image_loader.h"
#include "runtime/maca_runtime/maca_runtime.h"

namespace gpu_model::maca_api {
namespace {

struct McModuleHandle;
struct McFunctionHandle {
  McModuleHandle* module = nullptr;
  const MacaKernel* kernel = nullptr;
};

struct McModuleHandle {
  std::string path;
  std::vector<MacaKernel> kernels;
  std::vector<std::unique_ptr<McFunctionHandle>> functions;
};

struct McStreamHandle {
  int id = 0;
};

struct McFatbinHandle {
  struct Function {
    const void* stub = nullptr;
    std::string device_name;
  };
  std::vector<MacaKernel> kernels;
  std::vector<Function> functions;
};

struct CallConfiguration {
  dim3 grid{1, 1, 1};
  dim3 block{1, 1, 1};
  size_t shared = 0;
  mcStream_t stream = nullptr;
  bool valid = false;
};

struct ApiState {
  MacaRuntime runtime;
  mcError_t last_error = mcSuccess;
  std::vector<std::unique_ptr<McModuleHandle>> modules;
  std::vector<std::unique_ptr<McFatbinHandle>> fatbins;
  CallConfiguration call_config;
};

ApiState& State() {
  static ApiState state;
  return state;
}

mcError_t Fail(mcError_t error) {
  State().last_error = error;
  return error;
}

// Device pointers are model pool addresses with a tag bit flipped so the
// first global allocation (address 0) is not confused with a null pointer.
constexpr uint64_t kDevicePointerTag = 0x0000400000000000ull;

void* EncodeDevicePointer(uint64_t address) {
  return reinterpret_cast<void*>(address ^ kDevicePointerTag);
}

uint64_t DecodeDevicePointer(const void* pointer) {
  return reinterpret_cast<uint64_t>(pointer) ^ kDevicePointerTag;
}

bool IsDevicePointer(const void* pointer) {
  if (pointer == nullptr) {
    return false;
  }
  const uint64_t address = DecodeDevicePointer(pointer);
  MemorySystem& memory = State().runtime.memory();
  for (const MemoryPoolKind pool :
       {MemoryPoolKind::Global, MemoryPoolKind::Constant,
        MemoryPoolKind::Shared, MemoryPoolKind::Private,
        MemoryPoolKind::Managed, MemoryPoolKind::Kernarg,
        MemoryPoolKind::Code, MemoryPoolKind::RawData}) {
    if (memory.HasRange(pool, address, 1)) {
      return true;
    }
  }
  return false;
}

McFunctionHandle* FindFunction(const void* handle) {
  for (const auto& module : State().modules) {
    for (const auto& function : module->functions) {
      if (function.get() == handle) {
        return function.get();
      }
    }
  }
  return nullptr;
}

MacaFuncAttributes AttributesOf(const McFunctionHandle& function) {
  return State().runtime.GetFuncAttributes(*function.kernel);
}

mcError_t CopyHostToDevice(void* dst, const void* src, size_t count) {
  State().runtime.memory().WriteGlobal(
      DecodeDevicePointer(dst),
      std::span<const std::byte>(static_cast<const std::byte*>(src), count));
  return mcSuccess;
}

mcError_t CopyDeviceToHost(void* dst, const void* src, size_t count) {
  State().runtime.memory().ReadGlobal(
      DecodeDevicePointer(src),
      std::span<std::byte>(static_cast<std::byte*>(dst), count));
  return mcSuccess;
}

mcError_t CopyDeviceToDevice(void* dst, const void* src, size_t count) {
  std::vector<std::byte> buffer(count);
  State().runtime.memory().ReadGlobal(DecodeDevicePointer(src), buffer);
  State().runtime.memory().WriteGlobal(DecodeDevicePointer(dst), buffer);
  return mcSuccess;
}

void PushArgument(KernelArgPack* args, const MacaKernelArg& arg,
                   const void* data) {
  std::vector<std::byte> copy(arg.size_bytes);
  if (arg.size_bytes != 0 && data != nullptr) {
    std::memcpy(copy.data(), data, arg.size_bytes);
  }
  // Device buffer arguments arrive as tagged device pointers; the kernel
  // needs the raw model pool address.
  if (arg.param_pass == "global_buffer" && arg.size_bytes == sizeof(uint64_t)) {
    uint64_t value = 0;
    std::memcpy(&value, copy.data(), sizeof(value));
    value = DecodeDevicePointer(reinterpret_cast<const void*>(value));
    std::memcpy(copy.data(), &value, sizeof(value));
  }
  args->PushBytes(copy);
}

constexpr std::string_view kBundleMagic = "__CLANG_OFFLOAD_BUNDLE__";
constexpr size_t kMaxDeviceImageExtent = 256u * 1024u * 1024u;

size_t OffloadBundleExtent(const std::byte* bytes) {
  uint64_t count = 0;
  std::memcpy(&count, bytes + 24, sizeof(count));
  if (count > 1024) {
    return 0;
  }
  size_t offset = 32;
  size_t extent = 32;
  for (uint64_t index = 0; index < count; ++index) {
    uint64_t entry_offset = 0;
    uint64_t entry_size = 0;
    uint64_t name_size = 0;
    std::memcpy(&entry_offset, bytes + offset, sizeof(entry_offset));
    std::memcpy(&entry_size, bytes + offset + 8, sizeof(entry_size));
    std::memcpy(&name_size, bytes + offset + 16, sizeof(name_size));
    offset += 24 + static_cast<size_t>(name_size);
    extent = std::max<size_t>(extent, static_cast<size_t>(entry_offset + entry_size));
    if (extent > kMaxDeviceImageExtent || offset > kMaxDeviceImageExtent) {
      return 0;
    }
  }
  return extent;
}

size_t ElfImageExtent(const std::byte* bytes) {
  Elf64_Ehdr header{};
  std::memcpy(&header, bytes, sizeof(header));
  size_t extent = sizeof(Elf64_Ehdr);
  if (header.e_phoff != 0 && header.e_phnum != 0) {
    extent = std::max<size_t>(extent, header.e_phoff +
                                         static_cast<size_t>(header.e_phnum) *
                                             header.e_phentsize);
  }
  if (header.e_shoff != 0 && header.e_shnum != 0) {
    extent = std::max<size_t>(extent, header.e_shoff +
                                         static_cast<size_t>(header.e_shnum) *
                                             header.e_shentsize);
    for (uint16_t index = 0; index < header.e_shnum; ++index) {
      Elf64_Shdr section{};
      const size_t section_offset =
          static_cast<size_t>(header.e_shoff) +
          static_cast<size_t>(index) * header.e_shentsize;
      std::memcpy(&section, bytes + section_offset, sizeof(section));
      if (section.sh_type != SHT_NOBITS) {
        extent = std::max<size_t>(extent, static_cast<size_t>(section.sh_offset) +
                                              static_cast<size_t>(section.sh_size));
      }
    }
  }
  return extent;
}

size_t DeviceImageExtent(const void* image) {
  if (image == nullptr) {
    return 0;
  }
  const auto* bytes = static_cast<const std::byte*>(image);
  if (std::memcmp(bytes, kBundleMagic.data(), kBundleMagic.size()) == 0) {
    return OffloadBundleExtent(bytes);
  }
  if (bytes[0] == std::byte{0x7f} && bytes[1] == std::byte{'E'} &&
      bytes[2] == std::byte{'L'} && bytes[3] == std::byte{'F'}) {
    return ElfImageExtent(bytes);
  }
  return 0;
}

const MacaKernel* FindRegisteredKernel(const McFatbinHandle& fatbin,
                                       const std::string& name) {
  for (const MacaKernel& kernel : fatbin.kernels) {
    if (kernel.name == name) {
      return &kernel;
    }
  }
  for (const MacaKernel& kernel : fatbin.kernels) {
    if (!name.empty() && kernel.name.starts_with(name)) {
      return &kernel;
    }
  }
  return nullptr;
}

mcError_t LoadModuleFromImage(mcModule_t* module, const void* image) {
  if (module == nullptr || image == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  const size_t extent = DeviceImageExtent(image);
  if (extent == 0) {
    return Fail(mcErrorInvalidValue);
  }
  try {
    auto handle = std::make_unique<McModuleHandle>();
    MacaDeviceImageLoader loader;
    handle->kernels = loader.LoadFromBytes(
        std::span<const std::byte>(static_cast<const std::byte*>(image),
                                   extent),
        "<module-image>");
    *module = reinterpret_cast<mcModule_t>(handle.get());
    State().modules.push_back(std::move(handle));
  } catch (const std::exception&) {
    return Fail(mcErrorInvalidValue);
  }
  return mcSuccess;
}

bool TakeFromConfig(void** extra, void** buffer, size_t* buffer_size) {
  if (extra == nullptr) {
    return false;
  }
  for (void** option = extra; *option != MC_LAUNCH_PARAM_END; option += 2) {
    if (*option == MC_LAUNCH_PARAM_BUFFER_POINTER) {
      *buffer = option[1];
    } else if (*option == MC_LAUNCH_PARAM_BUFFER_SIZE) {
      *buffer_size = *reinterpret_cast<size_t*>(option[1]);
    } else {
      return false;
    }
  }
  return true;
}

mcError_t BuildArguments(const McFunctionHandle& function, void** kernel_params,
                         void** extra, KernelArgPack* args) {
  const MacaKernelMetadata& metadata = function.kernel->metadata;
  const size_t visible = metadata.VisibleArgCount();
  if (extra != nullptr) {
    void* buffer = nullptr;
    size_t buffer_size = 0;
    if (!TakeFromConfig(extra, &buffer, &buffer_size) || buffer == nullptr) {
      return mcErrorInvalidValue;
    }
    if (buffer_size == 0) {
      for (size_t index = 0; index < visible; ++index) {
        const MacaKernelArg& arg = metadata.args[index];
        buffer_size = std::max<size_t>(
            buffer_size,
            static_cast<size_t>(arg.offset_bytes) + arg.size_bytes);
      }
    }
    for (size_t index = 0; index < visible; ++index) {
      const MacaKernelArg& arg = metadata.args[index];
      const size_t end =
          static_cast<size_t>(arg.offset_bytes) + arg.size_bytes;
      if (end > buffer_size) {
        return mcErrorInvalidValue;
      }
      PushArgument(args, arg,
                   static_cast<const std::byte*>(buffer) + arg.offset_bytes);
    }
    return mcSuccess;
  }
  if (kernel_params != nullptr) {
    for (size_t index = 0; index < visible; ++index) {
      if (kernel_params[index] == nullptr) {
        return mcErrorInvalidValue;
      }
      PushArgument(args, metadata.args[index], kernel_params[index]);
    }
    return mcSuccess;
  }
  if (visible != 0) {
    return mcErrorInvalidValue;
  }
  return mcSuccess;
}

mcError_t LaunchFunction(const McFunctionHandle& function, unsigned int grid_x,
                         unsigned int grid_y, unsigned int grid_z,
                         unsigned int block_x, unsigned int block_y,
                         unsigned int block_z, unsigned int shared_bytes,
                         void** kernel_params, void** extra) {
  KernelArgPack args;
  const mcError_t packed =
      BuildArguments(function, kernel_params, extra, &args);
  if (packed != mcSuccess) {
    return Fail(packed);
  }
  const LaunchConfig config{
      .grid_dim_x = grid_x,
      .grid_dim_y = grid_y,
      .grid_dim_z = grid_z,
      .block_dim_x = block_x,
      .block_dim_y = block_y,
      .block_dim_z = block_z,
      .shared_memory_bytes = shared_bytes,
  };
  const LaunchResult result = State().runtime.LaunchKernel(
      *function.kernel, config, args, ExecutionMode::Functional);
  if (!result.ok) {
    std::fprintf(stderr, "mcLaunchKernel(%s) failed: %s\n",
                 function.kernel->name.c_str(), result.error_message.c_str());
    return Fail(mcErrorUnknown);
  }
  return mcSuccess;
}

}  // namespace
}  // namespace gpu_model::maca_api

using namespace gpu_model;
using namespace gpu_model::maca_api;

extern "C" {

mcError_t mcGetDeviceCount(int* count) {
  if (count == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *count = State().runtime.model_runtime().GetDeviceCount();
  return mcSuccess;
}

mcError_t mcGetDevice(int* device_id) {
  if (device_id == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *device_id = State().runtime.model_runtime().GetDevice();
  return mcSuccess;
}

mcError_t mcSetDevice(int device_id) {
  const int count = State().runtime.model_runtime().GetDeviceCount();
  if (device_id < 0 || device_id >= count ||
      !State().runtime.model_runtime().SetDevice(device_id)) {
    return Fail(mcErrorInvalidDevice);
  }
  return mcSuccess;
}

mcError_t mcGetDeviceProperties(mcDeviceProp_t* prop, int device_id) {
  if (prop == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  std::memset(prop, 0, sizeof(*prop));
  const RuntimeDeviceProperties props =
      State().runtime.model_runtime().GetDeviceProperties(device_id);
  std::snprintf(prop->name, sizeof(prop->name), "%s", props.name.c_str());
  prop->totalGlobalMem = props.total_global_mem;
  prop->sharedMemPerBlock = props.shared_mem_per_block;
  prop->sharedMemPerMultiprocessor = props.shared_mem_per_multiprocessor;
  prop->regsPerBlock = props.regs_per_block;
  prop->regsPerMultiprocessor = props.regs_per_multiprocessor;
  prop->warpSize = props.warp_size;
  prop->maxThreadsPerBlock = props.max_threads_per_block;
  for (int index = 0; index < 3; ++index) {
    prop->maxThreadsDim[index] = props.max_threads_dim[index];
    prop->maxGridSize[index] = props.max_grid_size[index];
  }
  prop->clockRate = props.clock_rate_khz;
  prop->memoryClockRate = props.memory_clock_rate_khz;
  prop->memoryBusWidth = props.memory_bus_width_bits;
  prop->multiProcessorCount = props.multi_processor_count;
  prop->l2CacheSize = props.l2_cache_size;
  prop->totalConstMem = props.total_const_mem;
  prop->major = props.compute_capability_major;
  prop->minor = props.compute_capability_minor;
  prop->integrated = props.integrated;
  prop->canMapHostMemory = props.can_map_host_memory;
  prop->concurrentKernels = props.concurrent_kernels;
  prop->unifiedAddressing = props.unified_addressing;
  prop->managedMemory = props.managed_memory;
  prop->concurrentManagedAccess = props.concurrent_managed_access;
  prop->cooperativeLaunch = props.cooperative_launch;
  prop->asyncEngineCount = props.async_engine_count;
  prop->maxThreadsPerMultiProcessor = props.max_threads_per_multiprocessor;
  prop->computeMode = 0;
  return mcSuccess;
}

mcError_t mcDeviceGetName(char* name, int len, mcDevice_t device) {
  if (name == nullptr || len <= 0) {
    return Fail(mcErrorInvalidValue);
  }
  const RuntimeDeviceProperties props =
      State().runtime.model_runtime().GetDeviceProperties(device);
  std::snprintf(name, static_cast<size_t>(len), "%s", props.name.c_str());
  return mcSuccess;
}

mcError_t mcDeviceGetAttribute(int* value, enum mcDeviceAttribute_t attr,
                               int device_id) {
  if (value == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  const RuntimeDeviceProperties props =
      State().runtime.model_runtime().GetDeviceProperties(device_id);
  switch (attr) {
    case mcDeviceAttributeWarpSize:
      *value = props.warp_size;
      break;
    case mcDeviceAttributeMaxThreadsPerBlock:
      *value = props.max_threads_per_block;
      break;
    case mcDeviceAttributeMaxBlockDimX:
      *value = props.max_threads_dim[0];
      break;
    case mcDeviceAttributeMaxBlockDimY:
      *value = props.max_threads_dim[1];
      break;
    case mcDeviceAttributeMaxBlockDimZ:
      *value = props.max_threads_dim[2];
      break;
    case mcDeviceAttributeMaxGridDimX:
      *value = props.max_grid_size[0];
      break;
    case mcDeviceAttributeMaxGridDimY:
      *value = props.max_grid_size[1];
      break;
    case mcDeviceAttributeMaxGridDimZ:
      *value = props.max_grid_size[2];
      break;
    case mcDeviceAttributeMaxSharedMemoryPerBlock:
      *value = static_cast<int>(props.shared_mem_per_block);
      break;
    case mcDeviceAttributeMaxSharedMemoryPerMultiprocessor:
      *value = static_cast<int>(props.max_shared_mem_per_multiprocessor);
      break;
    case mcDeviceAttributeTotalConstantMemory:
      *value = static_cast<int>(props.total_const_mem);
      break;
    case mcDeviceAttributeMaxRegistersPerBlock:
      *value = props.regs_per_block;
      break;
    case mcDeviceAttributeMaxRegistersPerMultiprocessor:
      *value = props.regs_per_multiprocessor;
      break;
    case mcDeviceAttributeClockRate:
      *value = props.clock_rate_khz;
      break;
    case mcDeviceAttributeMemoryClockRate:
      *value = props.memory_clock_rate_khz;
      break;
    case mcDeviceAttributeMemoryBusWidth:
      *value = props.memory_bus_width_bits;
      break;
    case mcDeviceAttributeL2CacheSize:
      *value = props.l2_cache_size;
      break;
    case mcDeviceAttributeMultiProcessorCount:
      *value = props.multi_processor_count;
      break;
    case mcDeviceAttributeMaxThreadsPerMultiProcessor:
      *value = props.max_threads_per_multiprocessor;
      break;
    case mcDeviceAttributeAsyncEngineCount:
      *value = props.async_engine_count;
      break;
    case mcDeviceAttributeIntegrated:
      *value = props.integrated;
      break;
    case mcDeviceAttributeCanMapHostMemory:
      *value = props.can_map_host_memory;
      break;
    case mcDeviceAttributeComputeMode:
      *value = 0;
      break;
    case mcDeviceAttributeConcurrentKernels:
      *value = props.concurrent_kernels;
      break;
    case mcDeviceAttributeEccEnabled:
      *value = 0;
      break;
    case mcDeviceAttributeUnifiedAddressing:
      *value = props.unified_addressing;
      break;
    case mcDeviceAttributeManagedMemory:
      *value = props.managed_memory;
      break;
    case mcDeviceAttributeConcurrentManagedAccess:
      *value = props.concurrent_managed_access;
      break;
    case mcDeviceAttributeCooperativeLaunch:
      *value = props.cooperative_launch;
      break;
    case mcDeviceAttributeComputeCapabilityMajor:
      *value = props.compute_capability_major;
      break;
    case mcDeviceAttributeComputeCapabilityMinor:
      *value = props.compute_capability_minor;
      break;
    case mcDeviceAttributeMaxPitch:
      *value = 0;
      break;
    default:
      return Fail(mcErrorInvalidValue);
  }
  return mcSuccess;
}

mcError_t mcMalloc(void** ptr, size_t bytesize) {
  if (ptr == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  try {
    *ptr = EncodeDevicePointer(State().runtime.Malloc(bytesize));
  } catch (const std::exception&) {
    return Fail(mcErrorMemoryAllocation);
  }
  return mcSuccess;
}

mcError_t mcFree(void* ptr) {
  if (ptr == nullptr) {
    return mcSuccess;
  }
  if (!IsDevicePointer(ptr)) {
    return Fail(mcErrorInvalidDevicePointer);
  }
  State().runtime.Free(DecodeDevicePointer(ptr));
  return mcSuccess;
}

mcError_t mcMallocManaged(void** dev_ptr, size_t size, unsigned int flags) {
  (void)flags;
  if (dev_ptr == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  try {
    *dev_ptr = EncodeDevicePointer(State().runtime.MallocManaged(size));
  } catch (const std::exception&) {
    return Fail(mcErrorMemoryAllocation);
  }
  return mcSuccess;
}

mcError_t mcMallocHost(void** ptr, size_t size, unsigned int flags) {
  (void)flags;
  if (ptr == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *ptr = std::malloc(size);
  if (*ptr == nullptr && size != 0) {
    return Fail(mcErrorMemoryAllocation);
  }
  return mcSuccess;
}

mcError_t mcFreeHost(void* ptr) {
  std::free(ptr);
  return mcSuccess;
}

mcError_t mcMemcpy(void* dst, const void* src, size_t count,
                   mcMemcpyKind kind) {
  if (count == 0) {
    return mcSuccess;
  }
  if (dst == nullptr || src == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  try {
    switch (kind) {
      case mcMemcpyHostToDevice:
        return CopyHostToDevice(dst, src, count);
      case mcMemcpyDeviceToHost:
        return CopyDeviceToHost(dst, src, count);
      case mcMemcpyDeviceToDevice:
        return CopyDeviceToDevice(dst, src, count);
      case mcMemcpyHostToHost:
        std::memcpy(dst, src, count);
        return mcSuccess;
      case mcMemcpyDefault: {
        const bool dst_device = IsDevicePointer(dst);
        const bool src_device = IsDevicePointer(src);
        if (dst_device && src_device) {
          return CopyDeviceToDevice(dst, src, count);
        }
        if (dst_device) {
          return CopyHostToDevice(dst, src, count);
        }
        if (src_device) {
          return CopyDeviceToHost(dst, src, count);
        }
        std::memcpy(dst, src, count);
        return mcSuccess;
      }
    }
  } catch (const std::exception&) {
    return Fail(mcErrorInvalidValue);
  }
  return Fail(mcErrorInvalidValue);
}

mcError_t mcMemcpyAsync(void* dst, const void* src, size_t count,
                        mcMemcpyKind kind, mcStream_t stream) {
  (void)stream;
  return mcMemcpy(dst, src, count, kind);
}

mcError_t mcMemset(void* dst, int value, size_t size_bytes) {
  if (size_bytes == 0) {
    return mcSuccess;
  }
  if (dst == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  if (!IsDevicePointer(dst)) {
    std::memset(dst, value, size_bytes);
    return mcSuccess;
  }
  try {
    const std::vector<std::byte> fill(size_bytes,
                                      static_cast<std::byte>(value & 0xff));
    State().runtime.memory().WriteGlobal(DecodeDevicePointer(dst), fill);
  } catch (const std::exception&) {
    return Fail(mcErrorInvalidValue);
  }
  return mcSuccess;
}

mcError_t mcMemsetAsync(void* dst, int value, size_t size_bytes,
                        mcStream_t stream) {
  (void)stream;
  return mcMemset(dst, value, size_bytes);
}

mcError_t mcStreamCreate(mcStream_t* stream) {
  if (stream == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *stream = reinterpret_cast<mcStream_t>(new McStreamHandle);
  return mcSuccess;
}

mcError_t mcStreamDestroy(mcStream_t stream) {
  delete reinterpret_cast<McStreamHandle*>(stream);
  return mcSuccess;
}

mcError_t mcStreamSynchronize(mcStream_t stream) {
  (void)stream;
  return mcSuccess;
}

mcError_t mcDeviceSynchronize(void) { return mcSuccess; }

mcError_t mcDeviceReset(void) {
  State().runtime.model_runtime().Reset();
  return mcSuccess;
}

mcError_t mcModuleLoad(mcModule_t* module, const char* fname) {
  if (module == nullptr || fname == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  try {
    MacaDeviceImageLoader loader;
    auto handle = std::make_unique<McModuleHandle>();
    handle->path = fname;
    handle->kernels = loader.Load(fname);
    *module = reinterpret_cast<mcModule_t>(handle.get());
    State().modules.push_back(std::move(handle));
  } catch (const std::exception&) {
    return Fail(mcErrorFileNotFound);
  }
  return mcSuccess;
}

mcError_t mcModuleLoadData(mcModule_t* module, const void* image) {
  return LoadModuleFromImage(module, image);
}

mcError_t mcModuleLoadFatBinary(mcModule_t* module, const void* fatbin) {
  return LoadModuleFromImage(module, fatbin);
}

mcError_t mcModuleUnload(mcModule_t module) {
  auto* handle = reinterpret_cast<McModuleHandle*>(module);
  auto& modules = State().modules;
  const auto it =
      std::find_if(modules.begin(), modules.end(),
                   [handle](const std::unique_ptr<McModuleHandle>& entry) {
                     return entry.get() == handle;
                   });
  if (it == modules.end()) {
    return Fail(mcErrorInvalidResourceHandle);
  }
  modules.erase(it);
  return mcSuccess;
}

mcError_t mcModuleGetFunction(mcFunction_t* function, mcModule_t module,
                              const char* kname) {
  if (function == nullptr || kname == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  auto* handle = reinterpret_cast<McModuleHandle*>(module);
  const auto it = std::find_if(
      State().modules.begin(), State().modules.end(),
      [handle](const std::unique_ptr<McModuleHandle>& entry) {
        return entry.get() == handle;
      });
  if (it == State().modules.end()) {
    return Fail(mcErrorInvalidResourceHandle);
  }
  for (const MacaKernel& kernel : (*it)->kernels) {
    if (kernel.name == kname) {
      auto fn = std::make_unique<McFunctionHandle>();
      fn->module = it->get();
      fn->kernel = &kernel;
      *function = reinterpret_cast<mcFunction_t>(fn.get());
      (*it)->functions.push_back(std::move(fn));
      return mcSuccess;
    }
  }
  return Fail(mcErrorSymbolNotFound);
}

mcError_t mcModuleLaunchKernel(mcFunction_t f, unsigned int gridDimX,
                               unsigned int gridDimY, unsigned int gridDimZ,
                               unsigned int blockDimX, unsigned int blockDimY,
                               unsigned int blockDimZ,
                               unsigned int sharedMemBytes, mcStream_t hStream,
                               void** kernelParams, void** extra) {
  (void)hStream;
  McFunctionHandle* function = FindFunction(f);
  if (function == nullptr) {
    return Fail(mcErrorInvalidDeviceFunction);
  }
  return LaunchFunction(*function, gridDimX, gridDimY, gridDimZ, blockDimX,
                        blockDimY, blockDimZ, sharedMemBytes, kernelParams,
                        extra);
}

mcError_t mcFuncGetAttributes(struct mcFuncAttributes* attr,
                              const void* func) {
  if (attr == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  McFunctionHandle* function = FindFunction(func);
  if (function == nullptr) {
    return Fail(mcErrorInvalidDeviceFunction);
  }
  const MacaFuncAttributes attributes = AttributesOf(*function);
  std::memset(attr, 0, sizeof(*attr));
  attr->binaryVersion = attributes.binary_version;
  attr->cacheModeCA = attributes.cache_mode_ca;
  attr->constSizeBytes = attributes.const_size_bytes;
  attr->localSizeBytes = attributes.local_size_bytes;
  attr->maxDynamicSharedSizeBytes = attributes.max_dynamic_shared_size_bytes;
  attr->maxThreadsPerBlock = attributes.max_threads_per_block;
  attr->numRegs = attributes.num_regs;
  attr->preferredShmemCarveout = attributes.preferred_shmem_carveout;
  attr->ptxVersion = attributes.ptx_version;
  attr->sharedSizeBytes = attributes.shared_size_bytes;
  return mcSuccess;
}

mcError_t mcFuncGetAttribute(int* value, mcFunction_attribute attrib,
                             mcFunction_t hfunc) {
  if (value == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  McFunctionHandle* function = FindFunction(hfunc);
  if (function == nullptr) {
    return Fail(mcErrorInvalidResourceHandle);
  }
  const MacaFuncAttributes attributes = AttributesOf(*function);
  switch (attrib) {
    case MC_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
      *value = attributes.max_threads_per_block;
      break;
    case MC_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:
      *value = static_cast<int>(attributes.shared_size_bytes);
      break;
    case MC_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:
      *value = static_cast<int>(attributes.const_size_bytes);
      break;
    case MC_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:
      *value = static_cast<int>(attributes.local_size_bytes);
      break;
    case MC_FUNC_ATTRIBUTE_NUM_REGS:
      *value = attributes.num_regs;
      break;
    case MC_FUNC_ATTRIBUTE_PTX_VERSION:
      *value = attributes.ptx_version;
      break;
    case MC_FUNC_ATTRIBUTE_BINARY_VERSION:
      *value = attributes.binary_version;
      break;
    case MC_FUNC_ATTRIBUTE_CACHE_MODE_CA:
      *value = attributes.cache_mode_ca;
      break;
    case MC_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES:
      *value = attributes.max_dynamic_shared_size_bytes;
      break;
    case MC_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT:
      *value = attributes.preferred_shmem_carveout;
      break;
    default:
      return Fail(mcErrorInvalidValue);
  }
  return mcSuccess;
}

mcError_t mcGetLastError(void) {
  const mcError_t error = State().last_error;
  State().last_error = mcSuccess;
  return error;
}

const char* mcGetErrorString(mcError_t error) {
  switch (error) {
    case mcSuccess:
      return "no error";
    case mcErrorInvalidValue:
      return "invalid value";
    case mcErrorMemoryAllocation:
      return "out of memory";
    case mcErrorInvalidDevicePointer:
      return "invalid device pointer";
    case mcErrorInvalidDeviceFunction:
      return "invalid device function";
    case mcErrorFileNotFound:
      return "file not found";
    case mcErrorInvalidResourceHandle:
      return "invalid resource handle";
    case mcErrorSymbolNotFound:
      return "symbol not found";
    default:
      return "unknown error";
  }
}


// --- Compiler implicit-launch hooks (kernel<<<...>>>) ---------------------

void** __mcRegisterFatBinary(void* wrapper) {
  auto handle = std::make_unique<McFatbinHandle>();
  const void* image = wrapper;
  uint32_t magic = 0;
  if (wrapper != nullptr) {
    std::memcpy(&magic, wrapper, sizeof(magic));
  }
  if (magic == 0x4d414341u) {  // "ACAM" fatbin wrapper
    uint64_t image_address = 0;
    std::memcpy(&image_address,
                static_cast<const std::byte*>(wrapper) + 8,
                sizeof(image_address));
    image = reinterpret_cast<const void*>(image_address);
  }
  const size_t extent = DeviceImageExtent(image);
  if (extent != 0) {
    try {
      MacaDeviceImageLoader loader;
      handle->kernels = loader.LoadFromBytes(
          std::span<const std::byte>(static_cast<const std::byte*>(image),
                                     extent),
          "<fatbin>");
    } catch (const std::exception&) {
      // Keep the handle empty; launches report symbol-not-found.
    }
  }
  McFatbinHandle* raw = handle.get();
  State().fatbins.push_back(std::move(handle));
  return reinterpret_cast<void**>(raw);
}

void __mcRegisterFunction(void** handle, const void* stub,
                          const char* device_name, const char* host_name,
                          unsigned int max_threads, void* options) {
  (void)host_name;
  (void)max_threads;
  (void)options;
  auto* fatbin = reinterpret_cast<McFatbinHandle*>(handle);
  if (fatbin == nullptr) {
    return;
  }
  McFatbinHandle::Function function;
  function.stub = stub;
  function.device_name = device_name != nullptr ? device_name : "";
  fatbin->functions.push_back(std::move(function));
}

void __mcRegisterVar(void** handle, const void* address, const char* name,
                     const char* device_name, unsigned int flags,
                     size_t size) {
  (void)handle;
  (void)address;
  (void)name;
  (void)device_name;
  (void)flags;
  (void)size;
}

void __mcUnregisterFatBinary(void** handle) {
  auto* fatbin = reinterpret_cast<McFatbinHandle*>(handle);
  auto& fatbins = State().fatbins;
  const auto it = std::find_if(
      fatbins.begin(), fatbins.end(),
      [fatbin](const std::unique_ptr<McFatbinHandle>& entry) {
        return entry.get() == fatbin;
      });
  if (it != fatbins.end()) {
    fatbins.erase(it);
  }
}

uint32_t __mcPushCallConfiguration(dim3 gridDim, dim3 blockDim,
                                   size_t sharedMem, mcStream_t stream) {
  CallConfiguration& config = State().call_config;
  config.grid = gridDim;
  config.block = blockDim;
  config.shared = sharedMem;
  config.stream = stream;
  config.valid = true;
  return 0;
}

uint32_t __mcPopCallConfiguration(dim3* gridDim, dim3* blockDim,
                                  size_t* sharedMem, mcStream_t* stream) {
  const CallConfiguration& config = State().call_config;
  if (gridDim != nullptr) {
    *gridDim = config.grid;
  }
  if (blockDim != nullptr) {
    *blockDim = config.block;
  }
  if (sharedMem != nullptr) {
    *sharedMem = config.shared;
  }
  if (stream != nullptr) {
    *stream = config.stream;
  }
  State().call_config.valid = false;
  return 0;
}

mcError_t mcLaunchKernel(const void* function_address, dim3 numBlocks,
                         dim3 dimBlocks, void** args, size_t sharedMemBytes,
                         mcStream_t stream) {
  (void)stream;
  if (sharedMemBytes > 0xffffffffu) {
    return Fail(mcErrorInvalidValue);
  }
  McFatbinHandle* fatbin = nullptr;
  std::string device_name;
  for (const auto& handle : State().fatbins) {
    for (const auto& function : handle->functions) {
      if (function.stub == function_address) {
        fatbin = handle.get();
        device_name = function.device_name;
        break;
      }
    }
    if (fatbin != nullptr) {
      break;
    }
  }
  if (fatbin == nullptr) {
    return Fail(mcErrorInvalidDeviceFunction);
  }
  const MacaKernel* kernel = FindRegisteredKernel(*fatbin, device_name);
  if (kernel == nullptr) {
    return Fail(mcErrorSymbolNotFound);
  }
  const size_t visible = kernel->metadata.VisibleArgCount();
  if (visible != 0 && args == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  KernelArgPack packed;
  for (size_t index = 0; index < visible; ++index) {
    PushArgument(&packed, kernel->metadata.args[index], args[index]);
  }
  const LaunchConfig config{
      .grid_dim_x = numBlocks.x,
      .grid_dim_y = numBlocks.y,
      .grid_dim_z = numBlocks.z,
      .block_dim_x = dimBlocks.x,
      .block_dim_y = dimBlocks.y,
      .block_dim_z = dimBlocks.z,
      .shared_memory_bytes = static_cast<uint32_t>(sharedMemBytes),
  };
  const LaunchResult result = State().runtime.LaunchKernel(
      *kernel, config, packed, ExecutionMode::Functional);
  if (!result.ok) {
    std::fprintf(stderr, "mcLaunchKernel(%s) failed: %s\n", kernel->name.c_str(),
                 result.error_message.c_str());
    return Fail(mcErrorUnknown);
  }
  return mcSuccess;
}

}  // extern "C"
