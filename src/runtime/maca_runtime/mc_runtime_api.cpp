// Model-backed implementation of the MACA runtime API (mc_runtime_api).
//
// This shared library lets host programs written against the real MetaX
// `mc_runtime.h` execute on the functional model instead of C500 hardware.
// It implements the subset needed by the integrated mcruntime API tests:
// device queries, memory management/copies, streams (synchronous), module
// loading from `.mcfb`/device ELF images, function lookup and kernel launch
// (including the MC_LAUNCH_PARAM_BUFFER form).

#include "mc_runtime.h"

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

struct ApiState {
  MacaRuntime runtime;
  mcError_t last_error = mcSuccess;
  std::vector<std::unique_ptr<McModuleHandle>> modules;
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
  if (!State().runtime.model_runtime().SetDevice(device_id)) {
    return Fail(mcErrorInvalidValue);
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

}  // extern "C"
