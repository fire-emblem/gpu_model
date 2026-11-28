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

#include <sys/mman.h>

#include <algorithm>
#include <fstream>
#include <set>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <vector>

#include "program/loader/maca_device_image_loader.h"
#include "debug/trace/artifact_recorder.h"
#include "runtime/maca_runtime/maca_runtime.h"
#include "utils/config/runtime_config.h"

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
  /// Model address of the mapped device image and its rebased data symbols.
  uint64_t image_base = 0;
  std::vector<MacaImageSymbol> symbols;
};

const MacaImageSymbol* FindImageSymbol(const McFatbinHandle* fatbin,
                                       std::string_view name) {
  if (fatbin == nullptr || name.empty()) {
    return nullptr;
  }
  for (const MacaImageSymbol& symbol : fatbin->symbols) {
    if (symbol.name == name) {
      return &symbol;
    }
  }
  return nullptr;
}

struct CallConfiguration {
  dim3 grid{1, 1, 1};
  dim3 block{1, 1, 1};
  size_t shared = 0;
  mcStream_t stream = nullptr;
  bool valid = false;
};

struct McEventHandle {
  uint64_t timestamp = 0;
  bool recorded = false;
};

struct AllocationRecord {
  void* pointer = nullptr;
  size_t size = 0;
  bool managed = false;
};

struct HostRegistration {
  void* pointer = nullptr;
  size_t size = 0;
};

struct SymbolRecord {
  const void* host_symbol = nullptr;
  uint64_t address = 0;
  size_t size = 0;
};

struct ManagedRegion {
  /// Host address of the compiler-emitted `.managed` pointer slot. Host code
  /// dereferences the slot, and mcruntime writes the allocation into it.
  void* slot = nullptr;
  /// Host allocation mapped into the device address space (`*slot`); kernels
  /// access it through the same address, so no copy-back is required.
  void* host = nullptr;
  size_t size = 0;
};

struct HostAllocation {
  void* pointer = nullptr;
  size_t size = 0;
};

// --- Graphs and stream capture --------------------------------------------

enum class McGraphNodeKind {
  Kernel,
  Memcpy1D,
  Memcpy3D,
  Memset,
  Host,
  Empty,
  SymbolTo,
  SymbolFrom,
};

struct McGraphNode;

struct McGraph {
  std::vector<std::unique_ptr<McGraphNode>> nodes;
};

struct McGraphNode {
  McGraphNodeKind kind = McGraphNodeKind::Empty;
  std::vector<McGraphNode*> dependencies;
  const MacaKernel* kernel = nullptr;
  KernelArgPack kernel_args;
  dim3 grid{1, 1, 1};
  dim3 block{1, 1, 1};
  unsigned int shared = 0;
  void* dst = nullptr;
  const void* src = nullptr;
  size_t count = 0;
  mcMemcpyKind memcpy_kind = mcMemcpyDefault;
  mcMemcpy3DParms copy3d{};
  mcMemsetParams memset_params{};
  mcHostNodeParams host_params{};
  const void* symbol = nullptr;
  size_t offset = 0;
  size_t size = 0;
};

struct McGraphExec {
  McGraph* graph = nullptr;
};

struct CaptureState {
  bool active = false;
  McGraph* graph = nullptr;
  mcStreamCaptureMode mode = mcStreamCaptureModeGlobal;
};


std::unique_ptr<TraceArtifactRecorder> CreateTraceArtifactRecorderFromEnv() {
  const char* disable_trace = std::getenv("GPU_MODEL_DISABLE_TRACE");
  if (disable_trace == nullptr || std::string_view(disable_trace) != "0") {
    return nullptr;
  }
  const char* trace_dir = std::getenv("GPU_MODEL_TRACE_DIR");
  if (trace_dir == nullptr || trace_dir[0] == '\0') {
    return nullptr;
  }
  return std::make_unique<TraceArtifactRecorder>(std::filesystem::path(trace_dir));
}

struct ApiState {
  struct TraceRuntime {
    std::unique_ptr<TraceArtifactRecorder> recorder;
    ExecEngine engine;
    MacaRuntime runtime;

    TraceRuntime()
        : recorder(CreateTraceArtifactRecorderFromEnv()),
          engine(recorder.get()),
          runtime(&engine) {}

    ~TraceRuntime() {
      if (recorder != nullptr) {
        try {
          recorder->FlushTimeline();
        } catch (...) {
        }
      }
    }
  };

  TraceRuntime trace_runtime;
  MacaRuntime& runtime = trace_runtime.runtime;
  uint64_t next_launch_index = 0;
  mcError_t last_error = mcSuccess;
  std::vector<std::unique_ptr<McModuleHandle>> modules;
  std::vector<std::unique_ptr<McFatbinHandle>> fatbins;
  CallConfiguration call_config;
  std::vector<AllocationRecord> allocations;
  std::vector<HostRegistration> host_registrations;
  std::vector<SymbolRecord> symbols;
  std::vector<ManagedRegion> managed_regions;
  std::vector<HostAllocation> host_allocations;
  uint64_t event_clock = 0;
  std::vector<std::unique_ptr<McGraph>> graphs;
  std::vector<std::unique_ptr<McGraphExec>> graph_execs;
  CaptureState capture;
};

ApiState& State() {
  static ApiState state;
  return state;
}

mcError_t Fail(mcError_t error) {
  State().last_error = error;
  return error;
}

/// Execution mode selected by GPU_MODEL_EXECUTION_MODE (functional default).
ExecutionMode ConfiguredExecutionMode() {
  return RuntimeConfigManager::Instance().config().execution_mode;
}

// Device pointers are model pool addresses with a tag bit flipped so the
// first global allocation (address 0) is not confused with a null pointer.
constexpr uint64_t kDevicePointerTag = 0x0000400000000000ull;

// Host-visible buffers (pinned/managed memory) are mmap'ed so they live in the
// high canonical address range. That keeps them disjoint from the model's low
// global-memory addresses, which device pointers from mcMalloc use; a brk-heap
// address could otherwise numerically collide with a model address and make
// the mapped-memory lookup ambiguous.
void* AllocateHostMapped(size_t size) {
  const size_t bytes = size == 0 ? 1 : size;
  void* memory = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (memory == MAP_FAILED) {
    return nullptr;
  }
  return memory;
}

void FreeHostMapped(void* pointer, size_t size) {
  if (pointer != nullptr) {
    munmap(pointer, size == 0 ? 1 : size);
  }
}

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
  if (memory.HasMappedRange(address, 1)) {
    return true;
  }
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

bool IsDeviceMemoryType(mcMemoryType type) {
  return type == mcMemoryTypeDevice || type == mcMemoryTypeManaged ||
         type == mcMemoryTypeUnified;
}

void RegisterAllocation(void* pointer, size_t size, bool managed) {
  State().allocations.push_back(AllocationRecord{pointer, size, managed});
}

void UnregisterAllocation(void* pointer) {
  auto& allocations = State().allocations;
  allocations.erase(
      std::remove_if(allocations.begin(), allocations.end(),
                     [pointer](const AllocationRecord& record) {
                       return record.pointer == pointer;
                     }),
      allocations.end());
}

const AllocationRecord* FindAllocation(const void* pointer) {
  const uintptr_t value = reinterpret_cast<uintptr_t>(pointer);
  for (const AllocationRecord& record : State().allocations) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(record.pointer);
    if (value >= base && value < base + record.size) {
      return &record;
    }
  }
  return nullptr;
}

uint64_t ResolveDeviceAddress(const void* pointer);

void ReadBytesFrom(const void* source, bool device, std::byte* destination,
                   size_t count) {
  if (device) {
    State().runtime.memory().ReadGlobal(
        ResolveDeviceAddress(source),
        std::span<std::byte>(destination, count));
  } else {
    std::memcpy(destination, source, count);
  }
}

void WriteBytesTo(void* destination, bool device, const std::byte* source,
                  size_t count) {
  if (device) {
    State().runtime.memory().WriteGlobal(
        ResolveDeviceAddress(destination),
        std::span<const std::byte>(source, count));
  } else {
    std::memcpy(destination, source, count);
  }
}

mcError_t Copy2D(void* dst, size_t dpitch, const void* src, size_t spitch,
                 size_t width, size_t height, bool dst_device,
                 bool src_device) {
  if (width == 0 || height == 0) {
    return mcSuccess;
  }
  try {
    std::vector<std::byte> row(width);
    for (size_t y = 0; y < height; ++y) {
      const auto* source = static_cast<const std::byte*>(src) + y * spitch;
      auto* destination = static_cast<std::byte*>(dst) + y * dpitch;
      ReadBytesFrom(source, src_device, row.data(), width);
      WriteBytesTo(destination, dst_device, row.data(), width);
    }
  } catch (const std::exception&) {
    return Fail(mcErrorInvalidValue);
  }
  return mcSuccess;
}

mcError_t Fill2D(void* dst, size_t dpitch, const std::vector<std::byte>& value,
                 size_t width, size_t height) {
  if (width == 0 || height == 0) {
    return mcSuccess;
  }
  try {
    std::vector<std::byte> row(width);
    for (size_t offset = 0; offset < width; offset += value.size()) {
      const size_t chunk = std::min(value.size(), width - offset);
      std::memcpy(row.data() + offset, value.data(), chunk);
    }
    for (size_t y = 0; y < height; ++y) {
      WriteBytesTo(static_cast<std::byte*>(dst) + y * dpitch, true, row.data(),
                   width);
    }
  } catch (const std::exception&) {
    return Fail(mcErrorInvalidValue);
  }
  return mcSuccess;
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

/// Model address behind a pointer argument: tagged pointers decode, plain
/// host pointers (host-mapped/SVM memory) are used as-is.
uint64_t ResolveDeviceAddress(const void* pointer) {
  return IsDevicePointer(pointer) ? DecodeDevicePointer(pointer)
                                  : reinterpret_cast<uint64_t>(pointer);
}

mcError_t CopyHostToDevice(void* dst, const void* src, size_t count) {
  const uint64_t address = ResolveDeviceAddress(dst);
  if (State().runtime.memory().HasMappedRange(address, count)) {
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(address)), src,
                count);
    return mcSuccess;
  }
  State().runtime.memory().WriteGlobal(
      address,
      std::span<const std::byte>(static_cast<const std::byte*>(src), count));
  return mcSuccess;
}

mcError_t CopyDeviceToHost(void* dst, const void* src, size_t count) {
  const uint64_t address = ResolveDeviceAddress(src);
  if (State().runtime.memory().HasMappedRange(address, count)) {
    std::memcpy(dst,
                reinterpret_cast<const void*>(static_cast<uintptr_t>(address)),
                count);
    return mcSuccess;
  }
  State().runtime.memory().ReadGlobal(
      address, std::span<std::byte>(static_cast<std::byte*>(dst), count));
  return mcSuccess;
}

mcError_t CopyDeviceToDevice(void* dst, const void* src, size_t count) {
  const uint64_t src_address = ResolveDeviceAddress(src);
  const uint64_t dst_address = ResolveDeviceAddress(dst);
  std::vector<std::byte> buffer(count);
  if (State().runtime.memory().HasMappedRange(src_address, count)) {
    std::memcpy(buffer.data(),
                reinterpret_cast<const void*>(static_cast<uintptr_t>(src_address)),
                count);
  } else {
    State().runtime.memory().ReadGlobal(src_address, buffer);
  }
  if (State().runtime.memory().HasMappedRange(dst_address, count)) {
    std::memcpy(
        reinterpret_cast<void*>(static_cast<uintptr_t>(dst_address)),
        buffer.data(), count);
  } else {
    State().runtime.memory().WriteGlobal(dst_address, buffer);
  }
  return mcSuccess;
}

void PushArgument(KernelArgPack* args, const MacaKernelArg& arg,
                   const void* data) {
  std::vector<std::byte> copy(arg.size_bytes);
  if (arg.size_bytes != 0 && data != nullptr) {
    std::memcpy(copy.data(), data, arg.size_bytes);
  }
  // Device pointers arrive tagged. Decode global_buffer arguments, and also
  // by-value 64-bit arguments whose tagged form resolves to model memory
  // (e.g. kernels taking a device address as uint64_t). Host-mapped memory
  // (SVM / pinned host allocations) is addressed directly on the device, so
  // those pointer values pass through unchanged.
  if (arg.size_bytes == sizeof(uint64_t)) {
    uint64_t value = 0;
    std::memcpy(&value, copy.data(), sizeof(value));
    MemorySystem& memory = State().runtime.memory();
    bool decode = arg.param_pass == "global_buffer";
    if (decode && memory.HasMappedRange(value, 1)) {
      decode = false;
    }
    if (!decode && (value & kDevicePointerTag) != 0) {
      const uint64_t candidate = value ^ kDevicePointerTag;
      if (memory.HasMappedRange(candidate, 1)) {
        decode = true;
      } else {
        for (const MemoryPoolKind pool :
             {MemoryPoolKind::Global, MemoryPoolKind::Constant,
              MemoryPoolKind::Shared, MemoryPoolKind::Private,
              MemoryPoolKind::Managed, MemoryPoolKind::Kernarg,
              MemoryPoolKind::Code, MemoryPoolKind::RawData}) {
          if (memory.HasRange(pool, candidate, 1)) {
            decode = true;
            break;
          }
        }
      }
    }
    if (decode) {
      value ^= kDevicePointerTag;
      std::memcpy(copy.data(), &value, sizeof(value));
    }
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
    if (offset + 24 > kMaxDeviceImageExtent) {
      return 0;
    }
    uint64_t entry_offset = 0;
    uint64_t entry_size = 0;
    uint64_t name_size = 0;
    std::memcpy(&entry_offset, bytes + offset, sizeof(entry_offset));
    std::memcpy(&entry_size, bytes + offset + 8, sizeof(entry_size));
    std::memcpy(&name_size, bytes + offset + 16, sizeof(name_size));
    if (entry_offset > kMaxDeviceImageExtent ||
        entry_size > kMaxDeviceImageExtent ||
        name_size > kMaxDeviceImageExtent) {
      return 0;
    }
    offset += 24 + static_cast<size_t>(name_size);
    extent = std::max<size_t>(
        extent, static_cast<size_t>(entry_offset + entry_size));
    if (extent > kMaxDeviceImageExtent || offset > kMaxDeviceImageExtent) {
      return 0;
    }
  }
  return extent;
}

size_t ElfImageExtent(const std::byte* bytes) {
  Elf64_Ehdr header{};
  std::memcpy(&header, bytes, sizeof(header));
  if (std::memcmp(header.e_ident, ELFMAG, SELFMAG) != 0 ||
      header.e_ident[EI_CLASS] != ELFCLASS64 ||
      header.e_ident[EI_DATA] != ELFDATA2LSB ||
      header.e_shentsize != sizeof(Elf64_Shdr) ||
      header.e_shnum > 8192) {
    return 0;
  }
  size_t extent = sizeof(Elf64_Ehdr);
  if (header.e_phoff != 0 && header.e_phnum != 0) {
    if (header.e_phoff > kMaxDeviceImageExtent ||
        header.e_phnum > 8192 || header.e_phentsize > 4096) {
      return 0;
    }
    extent = std::max<size_t>(extent, header.e_phoff +
                                         static_cast<size_t>(header.e_phnum) *
                                             header.e_phentsize);
  }
  if (header.e_shoff != 0 && header.e_shnum != 0) {
    extent = std::max<size_t>(extent, header.e_shoff +
                                         static_cast<size_t>(header.e_shnum) *
                                             header.e_shentsize);
    if (extent > kMaxDeviceImageExtent ||
        header.e_shoff > kMaxDeviceImageExtent) {
      return 0;
    }
    for (uint16_t index = 0; index < header.e_shnum; ++index) {
      Elf64_Shdr section{};
      const size_t section_offset =
          static_cast<size_t>(header.e_shoff) +
          static_cast<size_t>(index) * header.e_shentsize;
      std::memcpy(&section, bytes + section_offset, sizeof(section));
      if (section.sh_type != SHT_NOBITS) {
        if (section.sh_offset > kMaxDeviceImageExtent ||
            section.sh_size > kMaxDeviceImageExtent) {
          return 0;
        }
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
    handle->kernels = State()
                          .runtime.LoadImageFromBytes(
                              std::span<const std::byte>(
                                  static_cast<const std::byte*>(image), extent),
                              "<module-image>")
                          .kernels;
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
      *function.kernel, config, args, ConfiguredExecutionMode(), nullptr,
      State().next_launch_index++);
  if (!result.ok) {
    std::fprintf(stderr, "mcLaunchKernel(%s) failed: %s\n",
                 function.kernel->name.c_str(), result.error_message.c_str());
    return Fail(mcErrorUnknown);
  }
  return mcSuccess;
}

bool IsCapturing() {
  return State().capture.active && State().capture.graph != nullptr;
}

const MacaKernel* ResolveImplicitKernel(const void* stub,
                                        std::string* device_name) {
  for (const auto& handle : State().fatbins) {
    for (const auto& function : handle->functions) {
      if (function.stub == stub) {
        *device_name = function.device_name;
        return FindRegisteredKernel(*handle, function.device_name);
      }
    }
  }
  return nullptr;
}

McGraphNode* AddGraphNode(McGraph& graph, const mcGraphNode_t* dependencies,
                        size_t dependency_count, McGraphNodeKind kind) {
  auto node = std::make_unique<McGraphNode>();
  node->kind = kind;
  for (size_t index = 0; index < dependency_count; ++index) {
    if (dependencies != nullptr && dependencies[index] != nullptr) {
      node->dependencies.push_back(
          reinterpret_cast<McGraphNode*>(dependencies[index]));
    }
  }
  McGraphNode* raw = node.get();
  graph.nodes.push_back(std::move(node));
  return raw;
}

bool ExecuteGraphNode(McGraphNode& node) {
  switch (node.kind) {
    case McGraphNodeKind::Kernel: {
      if (node.kernel == nullptr) {
        return false;
      }
      const LaunchConfig config{
          .grid_dim_x = node.grid.x,
          .grid_dim_y = node.grid.y,
          .grid_dim_z = node.grid.z,
          .block_dim_x = node.block.x,
          .block_dim_y = node.block.y,
          .block_dim_z = node.block.z,
          .shared_memory_bytes = node.shared,
      };
      const LaunchResult result = State().runtime.LaunchKernel(
          *node.kernel, config, node.kernel_args, ConfiguredExecutionMode(),
          nullptr, State().next_launch_index++);
      if (!result.ok) {
        std::fprintf(stderr, "graph kernel %s failed: %s\n",
                     node.kernel->name.c_str(), result.error_message.c_str());
        return false;
      }
      return true;
    }
    case McGraphNodeKind::Memcpy1D:
      return mcMemcpy(node.dst, node.src, node.count, node.memcpy_kind) ==
             mcSuccess;
    case McGraphNodeKind::Memcpy3D:
      return mcMemcpy3D(&node.copy3d) == mcSuccess;
    case McGraphNodeKind::Memset: {
      const size_t element = node.memset_params.elementSize;
      if (element == 0 || element > 8) {
        return false;
      }
      std::vector<std::byte> pattern(element);
      const uint32_t value = node.memset_params.value;
      std::memcpy(pattern.data(), &value, element);
      return Fill2D(node.memset_params.dst, node.memset_params.pitch, pattern,
                    node.memset_params.width * element,
                    node.memset_params.height) == mcSuccess;
    }
    case McGraphNodeKind::Host:
      if (node.host_params.fn != nullptr) {
        node.host_params.fn(node.host_params.userData);
      }
      return true;
    case McGraphNodeKind::SymbolTo:
      return mcMemcpyToSymbol(node.symbol, node.src, node.size, node.offset,
                              node.memcpy_kind) == mcSuccess;
    case McGraphNodeKind::SymbolFrom:
      return mcMemcpyFromSymbol(node.dst, node.symbol, node.size, node.offset,
                                node.memcpy_kind) == mcSuccess;
    case McGraphNodeKind::Empty:
      return true;
  }
  return false;
}

bool RunGraphNode(McGraphNode& node, std::set<McGraphNode*>* done,
                  std::set<McGraphNode*>* visiting) {
  if (done->count(&node) != 0) {
    return true;
  }
  if (!visiting->insert(&node).second) {
    return false;  // dependency cycle
  }
  for (McGraphNode* dependency : node.dependencies) {
    if (dependency != nullptr && !RunGraphNode(*dependency, done, visiting)) {
      return false;
    }
  }
  visiting->erase(&node);
  if (!ExecuteGraphNode(node)) {
    return false;
  }
  done->insert(&node);
  return true;
}

bool RunGraph(McGraph& graph) {
  std::set<McGraphNode*> done;
  std::set<McGraphNode*> visiting;
  for (const auto& node : graph.nodes) {
    if (!RunGraphNode(*node, &done, &visiting)) {
      return false;
    }
  }
  return true;
}

McGraph* FindGraph(mcGraph_t graph) {
  auto* pointer = reinterpret_cast<McGraph*>(graph);
  for (const auto& entry : State().graphs) {
    if (entry.get() == pointer) {
      return entry.get();
    }
  }
  return nullptr;
}

McGraphExec* FindGraphExec(mcGraphExec_t exec) {
  auto* pointer = reinterpret_cast<McGraphExec*>(exec);
  for (const auto& entry : State().graph_execs) {
    if (entry.get() == pointer) {
      return entry.get();
    }
  }
  return nullptr;
}

mcError_t CaptureKernelNode(const MacaKernel& kernel, dim3 grid, dim3 block,
                            unsigned int shared, void** kernel_params,
                            void** extra) {
  KernelArgPack args;
  McFunctionHandle function;
  function.kernel = &kernel;
  const mcError_t packed =
      BuildArguments(function, kernel_params, extra, &args);
  if (packed != mcSuccess) {
    return Fail(packed);
  }
  McGraphNode* node = AddGraphNode(*State().capture.graph, nullptr, 0,
                                 McGraphNodeKind::Kernel);
  node->kernel = &kernel;
  node->kernel_args = std::move(args);
  node->grid = grid;
  node->block = block;
  node->shared = shared;
  return mcSuccess;
}

mcError_t CaptureMemcpyNode(void* dst, const void* src, size_t count,
                            mcMemcpyKind kind) {
  McGraphNode* node =
      AddGraphNode(*State().capture.graph, nullptr, 0, McGraphNodeKind::Memcpy1D);
  node->dst = dst;
  node->src = src;
  node->count = count;
  node->memcpy_kind = kind;
  return mcSuccess;
}

mcError_t CaptureSymbolNode(bool to_symbol, const void* symbol, void* dst,
                            const void* src, size_t size, size_t offset,
                            mcMemcpyKind kind) {
  McGraphNode* node = AddGraphNode(
      *State().capture.graph, nullptr, 0,
      to_symbol ? McGraphNodeKind::SymbolTo : McGraphNodeKind::SymbolFrom);
  node->symbol = symbol;
  node->dst = dst;
  node->src = src;
  node->size = size;
  node->offset = offset;
  node->memcpy_kind = kind;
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
    case mcDeviceAttributeKernelExecTimeout:
      // C500 compute kernels have no execution time limit.
      *value = 0;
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
    const uint64_t address = State().runtime.Malloc(bytesize);
    *ptr = EncodeDevicePointer(address);
    RegisterAllocation(*ptr, bytesize, false);
  } catch (const std::exception&) {
    return Fail(mcErrorMemoryAllocation);
  }
  return mcSuccess;
}

mcError_t ReleaseHostAllocation(void* ptr) {
  auto& allocations = State().host_allocations;
  const auto it = std::find_if(allocations.begin(), allocations.end(),
                               [ptr](const HostAllocation& record) {
                                 return record.pointer == ptr;
                               });
  if (it == allocations.end()) {
    return Fail(mcErrorInvalidDevicePointer);
  }
  State().runtime.memory().UnmapHostRange(
      reinterpret_cast<uintptr_t>(it->pointer));
  UnregisterAllocation(ptr);
  FreeHostMapped(it->pointer, it->size);
  allocations.erase(it);
  return mcSuccess;
}

mcError_t mcFree(void* ptr) {
  if (ptr == nullptr) {
    return mcSuccess;
  }
  // Managed and pinned host allocations are handed out as host pointers.
  for (const HostAllocation& record : State().host_allocations) {
    if (record.pointer == ptr) {
      return ReleaseHostAllocation(ptr);
    }
  }
  if (!IsDevicePointer(ptr)) {
    return Fail(mcErrorInvalidDevicePointer);
  }
  UnregisterAllocation(ptr);
  State().runtime.Free(DecodeDevicePointer(ptr));
  return mcSuccess;
}

mcError_t mcMallocManaged(void** dev_ptr, size_t size, unsigned int flags) {
  (void)flags;
  if (dev_ptr == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  // Managed memory is directly dereferenceable from both the host and the
  // device: map the (host) allocation into the model address space so device
  // code and host code share one address range (SVM semantics).
  const size_t bytes = size == 0 ? 1 : size;
  void* host = AllocateHostMapped(bytes);
  if (host == nullptr) {
    return Fail(mcErrorMemoryAllocation);
  }
  State().runtime.memory().MapHostRange(reinterpret_cast<uintptr_t>(host), host,
                                        bytes);
  *dev_ptr = host;
  State().host_allocations.push_back(HostAllocation{host, bytes});
  RegisterAllocation(host, bytes, true);
  return mcSuccess;
}

mcError_t mcMallocHost(void** ptr, size_t size, unsigned int flags) {
  (void)flags;
  if (ptr == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *ptr = AllocateHostMapped(size);
  if (*ptr == nullptr) {
    return Fail(mcErrorMemoryAllocation);
  }
  if (size != 0) {
    State().runtime.memory().MapHostRange(reinterpret_cast<uintptr_t>(*ptr),
                                          *ptr, size);
  }
  State().host_allocations.push_back(HostAllocation{*ptr, size});
  return mcSuccess;
}

mcError_t mcFreeHost(void* ptr) {
  if (ptr == nullptr) {
    return mcSuccess;
  }
  State().runtime.memory().UnmapHostRange(reinterpret_cast<uintptr_t>(ptr));
  auto& allocations = State().host_allocations;
  const auto it = std::find_if(allocations.begin(), allocations.end(),
                               [ptr](const HostAllocation& record) {
                                 return record.pointer == ptr;
                               });
  if (it == allocations.end()) {
    return Fail(mcErrorInvalidValue);
  }
  const size_t size = it->size;
  allocations.erase(it);
  UnregisterAllocation(ptr);
  FreeHostMapped(ptr, size);
  return mcSuccess;
}

mcError_t mcHostGetDevicePointer(void** device_ptr, void* host_ptr,
                                 unsigned int flags) {
  (void)flags;
  if (device_ptr == nullptr || host_ptr == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  // Host allocations are mapped into the device address space, so the same
  // memory is addressable by the device; expose it as a device pointer.
  if (State().runtime.memory().HasMappedRange(
          reinterpret_cast<uintptr_t>(host_ptr), 1)) {
    *device_ptr = EncodeDevicePointer(reinterpret_cast<uintptr_t>(host_ptr));
    return mcSuccess;
  }
  return Fail(mcErrorInvalidValue);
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
        // Some callers pass a device pointer with an explicit H2D kind;
        // handle it as a device-to-device copy.
        if (IsDevicePointer(src)) {
          return CopyDeviceToDevice(dst, src, count);
        }
        return CopyHostToDevice(dst, src, count);
      case mcMemcpyDeviceToHost:
        if (IsDevicePointer(dst)) {
          return CopyDeviceToDevice(dst, src, count);
        }
        return CopyDeviceToHost(dst, src, count);
      case mcMemcpyDeviceToDevice:
        return CopyDeviceToDevice(dst, src, count);
      case mcMemcpyHostToHost:
        std::memcpy(dst, src, count);
        return mcSuccess;
      case mcMemcpyDefault: {
        // Host-mapped memory (SVM/pinned host) is visible from both sides;
        // treat it as host memory so plain host copies happen directly.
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
  if (IsCapturing()) {
    return CaptureMemcpyNode(dst, src, count, kind);
  }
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
    auto handle = std::make_unique<McModuleHandle>();
    handle->path = fname;
    handle->kernels = State().runtime.LoadImage(fname).kernels;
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
  if (IsCapturing()) {
    return CaptureKernelNode(*function->kernel,
                             dim3{gridDimX, gridDimY, gridDimZ},
                             dim3{blockDimX, blockDimY, blockDimZ},
                             sharedMemBytes, kernelParams, extra);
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
      MacaDeviceImage mapped =
          State().runtime.LoadImageFromBytes(
              std::span<const std::byte>(static_cast<const std::byte*>(image),
                                         extent),
              "<fatbin>");
      handle->kernels = std::move(mapped.kernels);
      handle->image_base = mapped.base;
      handle->symbols = std::move(mapped.symbols);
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
  (void)flags;
  if (address == nullptr || size == 0) {
    return;
  }
  // mcruntime binds __device__/__constant__ shadows to the code object's
  // symbol; the mapped image already holds the initial contents at that
  // address, so no separate allocation is needed.
  auto* fatbin = reinterpret_cast<McFatbinHandle*>(handle);
  const char* symbol_name =
      device_name != nullptr && device_name[0] != '\0' ? device_name : name;
  if (const MacaImageSymbol* symbol = FindImageSymbol(fatbin, symbol_name);
      symbol != nullptr) {
    const size_t bound_size =
        symbol->size != 0 ? std::min<size_t>(size, symbol->size) : size;
    State().symbols.push_back(
        SymbolRecord{address, symbol->address, bound_size});
    return;
  }
  try {
    const uint64_t device_address = State().runtime.Malloc(size);
    std::vector<std::byte> data(size);
    std::memcpy(data.data(), address, size);
    State().runtime.memory().WriteGlobal(device_address, data);
    State().symbols.push_back(SymbolRecord{address, device_address, size});
  } catch (const std::exception&) {
  }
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
  std::string device_name;
  const MacaKernel* kernel =
      ResolveImplicitKernel(function_address, &device_name);
  if (kernel == nullptr) {
    std::fprintf(stderr, "mcLaunchKernel: unresolved stub %p (%s)\n",
                 function_address, device_name.c_str());
    return Fail(mcErrorInvalidDeviceFunction);
  }
  if (IsCapturing()) {
    return CaptureKernelNode(*kernel, numBlocks, dimBlocks,
                             static_cast<unsigned int>(sharedMemBytes), args,
                             nullptr);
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
  if (std::getenv("MC_API_DEBUG") != nullptr) {
    std::fprintf(stderr,
                 "mcLaunchKernel: stub=%p kernel=%s grid=(%u,%u,%u) "
                 "block=(%u,%u,%u) args=%zu\n",
                 function_address, kernel->name.c_str(), numBlocks.x,
                 numBlocks.y, numBlocks.z, dimBlocks.x, dimBlocks.y,
                 dimBlocks.z, visible);
  }
  const LaunchResult result = State().runtime.LaunchKernel(
      *kernel, config, packed, ConfiguredExecutionMode(), nullptr,
      State().next_launch_index++);
  if (!result.ok) {
    std::fprintf(stderr, "mcLaunchKernel(%s) failed: %s\n", kernel->name.c_str(),
                 result.error_message.c_str());
    return Fail(mcErrorUnknown);
  }
  return mcSuccess;
}


// --- Pitched / 2D / 3D memory ---------------------------------------------

mcError_t mcMallocPitch(void** ptr, size_t* pitch, size_t width, size_t height) {
  if (ptr == nullptr || pitch == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  try {
    const size_t aligned = (width + 255u) & ~size_t{255};
    const size_t total = aligned * height;
    const uint64_t address = State().runtime.Malloc(total == 0 ? 1 : total);
    *ptr = EncodeDevicePointer(address);
    *pitch = aligned;
    RegisterAllocation(*ptr, total, false);
  } catch (const std::exception&) {
    return Fail(mcErrorMemoryAllocation);
  }
  return mcSuccess;
}

mcError_t mcMalloc3D(struct mcPitchedPtr* pitched, struct mcExtent extent) {
  if (pitched == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  // MACA hands out host-accessible pitched allocations (the mcruntime tests
  // memset/copy the returned pointer directly); back them with mapped host
  // memory so both host code and kernels share the same address range.
  const size_t total = extent.width * extent.height * extent.depth;
  const size_t bytes = total == 0 ? 1 : total;
  void* host = AllocateHostMapped(bytes);
  if (host == nullptr) {
    return Fail(mcErrorMemoryAllocation);
  }
  State().runtime.memory().MapHostRange(reinterpret_cast<uintptr_t>(host), host,
                                        bytes);
  pitched->ptr = host;
  pitched->pitch = extent.width;
  pitched->xsize = extent.width;
  pitched->ysize = extent.height;
  State().host_allocations.push_back(HostAllocation{host, bytes});
  RegisterAllocation(host, bytes, false);
  return mcSuccess;
}

mcError_t mcMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch,
                     size_t width, size_t height, mcMemcpyKind kind) {
  bool dst_device = false;
  bool src_device = false;
  switch (kind) {
    case mcMemcpyHostToDevice:
      dst_device = true;
      break;
    case mcMemcpyDeviceToHost:
      src_device = true;
      break;
    case mcMemcpyDeviceToDevice:
      dst_device = true;
      src_device = true;
      break;
    case mcMemcpyHostToHost:
      break;
    case mcMemcpyDefault:
      dst_device = IsDevicePointer(dst);
      src_device = IsDevicePointer(src);
      break;
    default:
      return Fail(mcErrorInvalidValue);
  }
  return Copy2D(dst, dpitch, src, spitch, width, height, dst_device, src_device);
}

mcError_t mcMemcpy2DAsync(void* dst, size_t dpitch, const void* src,
                          size_t spitch, size_t width, size_t height,
                          mcMemcpyKind kind, mcStream_t stream) {
  (void)stream;
  return mcMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
}

mcError_t CopyParam2D(const mc_Memcpy2D* copy) {
  if (copy == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  const bool src_device = IsDeviceMemoryType(copy->srcMemoryType);
  const bool dst_device = IsDeviceMemoryType(copy->dstMemoryType);
  const void* src = src_device ? copy->srcDevice : copy->srcHost;
  void* dst = dst_device ? copy->dstDevice : copy->dstHost;
  if (src == nullptr || dst == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  const auto* src_base = static_cast<const std::byte*>(src) +
                         copy->srcY * copy->srcPitch + copy->srcXInBytes;
  auto* dst_base = static_cast<std::byte*>(dst) +
                   copy->dstY * copy->dstPitch + copy->dstXInBytes;
  return Copy2D(dst_base, copy->dstPitch, src_base, copy->srcPitch,
                copy->WidthInBytes, copy->Height, dst_device, src_device);
}

mcError_t mcMemcpyParam2D(const mc_Memcpy2D* copy) {
  return CopyParam2D(copy);
}

mcError_t mcMemcpyParam2DAsync(const mc_Memcpy2D* copy, mcStream_t stream) {
  (void)stream;
  return CopyParam2D(copy);
}

mcError_t mcMemcpy2DUnaligned(const mc_Memcpy2D* copy) {
  return CopyParam2D(copy);
}

mcError_t mcMemset2D(void* dst, size_t pitch, int value, size_t width,
                     size_t height) {
  const std::vector<std::byte> fill(1, static_cast<std::byte>(value & 0xff));
  return Fill2D(dst, pitch, fill, width, height);
}

mcError_t mcMemset2DAsync(void* dst, size_t pitch, int value, size_t width,
                          size_t height, mcStream_t stream) {
  (void)stream;
  return mcMemset2D(dst, pitch, value, width, height);
}

mcError_t MemsetRow(mcDeviceptr_t dst, size_t pitch, const void* value,
                    size_t value_size, size_t width, size_t height) {
  std::vector<std::byte> pattern(value_size);
  std::memcpy(pattern.data(), value, value_size);
  return Fill2D(dst, pitch, pattern, width * value_size, height);
}

mcError_t mcMemsetD2D8(mcDeviceptr_t dst, size_t pitch, unsigned char value,
                       size_t width, size_t height) {
  return MemsetRow(dst, pitch, &value, sizeof(value), width, height);
}

mcError_t mcMemsetD2D16(mcDeviceptr_t dst, size_t pitch, unsigned short value,
                        size_t width, size_t height) {
  return MemsetRow(dst, pitch, &value, sizeof(value), width, height);
}

mcError_t mcMemsetD2D32(mcDeviceptr_t dst, size_t pitch, unsigned int value,
                        size_t width, size_t height) {
  return MemsetRow(dst, pitch, &value, sizeof(value), width, height);
}

mcError_t mcMemsetD2D8Async(mcDeviceptr_t dst, size_t pitch,
                            unsigned char value, size_t width, size_t height,
                            mcStream_t stream) {
  (void)stream;
  return mcMemsetD2D8(dst, pitch, value, width, height);
}

mcError_t mcMemsetD2D16Async(mcDeviceptr_t dst, size_t pitch,
                             unsigned short value, size_t width, size_t height,
                             mcStream_t stream) {
  (void)stream;
  return mcMemsetD2D16(dst, pitch, value, width, height);
}

mcError_t mcMemsetD2D32Async(mcDeviceptr_t dst, size_t pitch,
                             unsigned int value, size_t width, size_t height,
                             mcStream_t stream) {
  (void)stream;
  return mcMemsetD2D32(dst, pitch, value, width, height);
}

mcError_t MemsetLinear(mcDeviceptr_t dst, const void* value, size_t value_size,
                       size_t count) {
  if (dst == nullptr || count == 0) {
    return mcSuccess;
  }
  std::vector<std::byte> bytes(count * value_size);
  for (size_t index = 0; index < count; ++index) {
    std::memcpy(bytes.data() + index * value_size, value, value_size);
  }
  return mcMemset(dst, 0, 0), [&]() {
    try {
      State().runtime.memory().WriteGlobal(DecodeDevicePointer(dst), bytes);
    } catch (const std::exception&) {
      return Fail(mcErrorInvalidValue);
    }
    return mcSuccess;
  }();
}

mcError_t mcMemsetD8(mcDeviceptr_t dst, unsigned char value, size_t count) {
  return MemsetLinear(dst, &value, sizeof(value), count);
}

mcError_t mcMemsetD16(mcDeviceptr_t dst, unsigned short value, size_t count) {
  return MemsetLinear(dst, &value, sizeof(value), count);
}

mcError_t mcMemsetD32(mcDeviceptr_t dst, unsigned int value, size_t count) {
  return MemsetLinear(dst, &value, sizeof(value), count);
}

mcError_t mcMemsetD8Async(mcDeviceptr_t dst, unsigned char value, size_t count,
                          mcStream_t stream) {
  (void)stream;
  return mcMemsetD8(dst, value, count);
}

mcError_t mcMemsetD16Async(mcDeviceptr_t dst, unsigned short value,
                           size_t count, mcStream_t stream) {
  (void)stream;
  return mcMemsetD16(dst, value, count);
}

mcError_t mcMemsetD32Async(mcDeviceptr_t dst, unsigned int value, size_t count,
                           mcStream_t stream) {
  (void)stream;
  return mcMemsetD32(dst, value, count);
}

mcError_t mcMemcpy3D(const struct mcMemcpy3DParms* copy) {
  if (copy == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  bool src_device = false;
  bool dst_device = false;
  switch (copy->kind) {
    case mcMemcpyHostToDevice:
      dst_device = true;
      break;
    case mcMemcpyDeviceToHost:
      src_device = true;
      break;
    case mcMemcpyDeviceToDevice:
      dst_device = true;
      src_device = true;
      break;
    case mcMemcpyHostToHost:
      break;
    case mcMemcpyDefault:
      dst_device = IsDevicePointer(copy->dstPtr.ptr);
      src_device = IsDevicePointer(copy->srcPtr.ptr);
      break;
    default:
      return Fail(mcErrorInvalidValue);
  }
  try {
    std::vector<std::byte> row(copy->extent.width);
    for (size_t z = 0; z < copy->extent.depth; ++z) {
      for (size_t y = 0; y < copy->extent.height; ++y) {
        const auto* src = static_cast<const std::byte*>(copy->srcPtr.ptr) +
                          (copy->srcPos.z + z) * copy->srcPtr.pitch *
                              copy->srcPtr.ysize +
                          (copy->srcPos.y + y) * copy->srcPtr.pitch +
                          copy->srcPos.x;
        auto* dst = static_cast<std::byte*>(copy->dstPtr.ptr) +
                    (copy->dstPos.z + z) * copy->dstPtr.pitch *
                        copy->dstPtr.ysize +
                    (copy->dstPos.y + y) * copy->dstPtr.pitch + copy->dstPos.x;
        ReadBytesFrom(src, src_device, row.data(), copy->extent.width);
        WriteBytesTo(dst, dst_device, row.data(), copy->extent.width);
      }
    }
  } catch (const std::exception&) {
    return Fail(mcErrorInvalidValue);
  }
  return mcSuccess;
}

mcError_t mcMemcpy3DAsync(const struct mcMemcpy3DParms* copy,
                          mcStream_t stream) {
  (void)stream;
  return mcMemcpy3D(copy);
}

mcError_t mcMemset3D(struct mcPitchedPtr pitched, int value,
                     struct mcExtent extent) {
  const std::vector<std::byte> fill(1, static_cast<std::byte>(value & 0xff));
  const size_t slice_stride = pitched.pitch * pitched.ysize;
  try {
    for (size_t z = 0; z < extent.depth; ++z) {
      auto* slice = static_cast<std::byte*>(pitched.ptr) + z * slice_stride;
      const mcError_t status =
          Fill2D(slice, pitched.pitch, fill, extent.width, extent.height);
      if (status != mcSuccess) {
        return status;
      }
    }
  } catch (const std::exception&) {
    return Fail(mcErrorInvalidValue);
  }
  return mcSuccess;
}

mcError_t mcMemset3DAsync(struct mcPitchedPtr pitched, int value,
                          struct mcExtent extent, mcStream_t stream) {
  (void)stream;
  return mcMemset3D(pitched, value, extent);
}

mcError_t mcMemcpyDtoD(mcDeviceptr_t dst, mcDeviceptr_t src, size_t count) {
  return mcMemcpy(dst, src, count, mcMemcpyDeviceToDevice);
}

mcError_t mcMemcpyDtoDAsync(mcDeviceptr_t dst, mcDeviceptr_t src, size_t count,
                            mcStream_t stream) {
  return mcMemcpyAsync(dst, src, count, mcMemcpyDeviceToDevice, stream);
}

mcError_t mcMemcpyDtoH(void* dst, mcDeviceptr_t src, size_t count) {
  return mcMemcpy(dst, src, count, mcMemcpyDeviceToHost);
}

mcError_t mcMemcpyDtoHAsync(void* dst, mcDeviceptr_t src, size_t count,
                            mcStream_t stream) {
  return mcMemcpyAsync(dst, src, count, mcMemcpyDeviceToHost, stream);
}

mcError_t mcMemcpyHtoD(mcDeviceptr_t dst, const void* src, size_t count) {
  return mcMemcpy(dst, src, count, mcMemcpyHostToDevice);
}

mcError_t mcMemcpyHtoDAsync(mcDeviceptr_t dst, const void* src, size_t count,
                            mcStream_t stream) {
  return mcMemcpyAsync(dst, src, count, mcMemcpyHostToDevice, stream);
}

mcError_t mcStreamCreateWithFlags(mcStream_t* stream, unsigned int flags) {
  (void)flags;
  return mcStreamCreate(stream);
}

mcError_t mcHostRegister(void* host_ptr, size_t size_bytes,
                         unsigned int flags) {
  (void)flags;
  if (host_ptr == nullptr || size_bytes == 0) {
    return Fail(mcErrorInvalidValue);
  }
  State().host_registrations.push_back(HostRegistration{host_ptr, size_bytes});
  return mcSuccess;
}

mcError_t mcHostUnregister(void* host_ptr) {
  auto& registrations = State().host_registrations;
  registrations.erase(
      std::remove_if(registrations.begin(), registrations.end(),
                     [host_ptr](const HostRegistration& record) {
                       return record.pointer == host_ptr;
                     }),
      registrations.end());
  return mcSuccess;
}

mcError_t mcMemMapIova(void** mapped_ptr, mcDeviceptr_t ptr, size_t size,
                       size_t offset, unsigned long long flags) {
  (void)size;
  (void)offset;
  (void)flags;
  if (mapped_ptr == nullptr || ptr == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  // The functional model has no separate IOVA space: device and mapped host
  // pointers are already valid device addresses, so the mapping is identity.
  *mapped_ptr = ptr;
  return mcSuccess;
}

mcError_t mcMemUnmapIova(void* ptr, size_t size) {
  (void)ptr;
  (void)size;
  return mcSuccess;
}

mcError_t mcMemGetAddressRange(mcDeviceptr_t* base, size_t* size,
                               mcDeviceptr_t ptr) {
  if (base == nullptr || size == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  const AllocationRecord* allocation = FindAllocation(ptr);
  if (allocation == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *base = allocation->pointer;
  *size = allocation->size;
  return mcSuccess;
}

void FillPointerAttributes(mcPointerAttribute_t* attributes, const void* ptr) {
  std::memset(attributes, 0, sizeof(*attributes));
  if (const AllocationRecord* allocation = FindAllocation(ptr)) {
    attributes->type = allocation->managed ? mcMemoryTypeHost
                                           : mcMemoryTypeDevice;
    attributes->memoryType = attributes->type;
    attributes->device = 0;
    attributes->devicePointer = const_cast<void*>(ptr);
    attributes->isManaged = allocation->managed;
    attributes->rangeStartAddr = allocation->pointer;
    attributes->rangeSize = allocation->size;
    attributes->isMapped = false;
    attributes->bufferID =
        static_cast<unsigned long>(reinterpret_cast<uintptr_t>(
            allocation->pointer));
    return;
  }
  for (const HostRegistration& registration : State().host_registrations) {
    const uintptr_t value = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t base = reinterpret_cast<uintptr_t>(registration.pointer);
    if (value >= base && value < base + registration.size) {
      attributes->type = mcMemoryTypeHost;
      attributes->memoryType = mcMemoryTypeHost;
      attributes->device = 0;
      attributes->hostPointer = registration.pointer;
      attributes->rangeStartAddr = registration.pointer;
      attributes->rangeSize = registration.size;
      attributes->isMapped = false;
      return;
    }
  }
  attributes->type = mcMemoryTypeUnregistered;
  attributes->memoryType = mcMemoryTypeUnregistered;
}

mcError_t mcPointerGetAttributes(mcPointerAttribute_t* attributes,
                                 const void* ptr) {
  if (attributes == nullptr || ptr == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  FillPointerAttributes(attributes, ptr);
  return mcSuccess;
}

mcError_t mcPointerGetAttribute(void* data,
                                mcPointerAttributeType_t attribute_type,
                                mcDeviceptr_t ptr) {
  if (data == nullptr || ptr == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  mcPointerAttribute_t attributes;
  FillPointerAttributes(&attributes, ptr);
  switch (attribute_type) {
    case mcPointerAttributeMemoryType:
      *static_cast<mcMemoryType*>(data) = attributes.type;
      break;
    case mcPointerAttributeDevice:
      *static_cast<int*>(data) = attributes.device;
      break;
    case mcPointerAttributeDevicePointer:
      *static_cast<void**>(data) = attributes.devicePointer;
      break;
    case mcPointerAttributeHostPointer:
      *static_cast<void**>(data) = attributes.hostPointer;
      break;
    case mcPointerAttributeSyncMemops:
      *static_cast<int*>(data) = 0;
      break;
    case mcPointerAttributeIsManaged:
      *static_cast<bool*>(data) = attributes.isManaged;
      break;
    case mcPointerAttributeAllocationFlags:
      *static_cast<unsigned*>(data) = attributes.allocationFlags;
      break;
    case mcPointerAttributeRangeStartAddr:
      *static_cast<void**>(data) = attributes.rangeStartAddr;
      break;
    case mcPointerAttributeRangeSize:
      *static_cast<size_t*>(data) = attributes.rangeSize;
      break;
    case mcPointerAttributeBufferID:
      *static_cast<unsigned long*>(data) = attributes.bufferID;
      break;
    case mcPointerAttributeMapped:
      *static_cast<bool*>(data) = attributes.isMapped;
      break;
    default:
      return Fail(mcErrorInvalidValue);
  }
  return mcSuccess;
}

const SymbolRecord* FindSymbol(const void* host_symbol) {
  for (const SymbolRecord& record : State().symbols) {
    if (record.host_symbol == host_symbol) {
      return &record;
    }
  }
  return nullptr;
}

mcError_t mcGetSymbolAddress(void** device_ptr, const void* symbol) {
  if (device_ptr == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  const SymbolRecord* record = FindSymbol(symbol);
  if (record == nullptr) {
    return Fail(mcErrorSymbolNotFound);
  }
  *device_ptr = EncodeDevicePointer(record->address);
  return mcSuccess;
}

mcError_t mcGetSymbolSize(size_t* size, const void* symbol) {
  if (size == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  const SymbolRecord* record = FindSymbol(symbol);
  if (record == nullptr) {
    return Fail(mcErrorSymbolNotFound);
  }
  *size = record->size;
  return mcSuccess;
}

mcError_t mcMemcpyToSymbol(const void* symbol, const void* src,
                           size_t size_bytes, size_t offset,
                           mcMemcpyKind kind) {
  const SymbolRecord* record = FindSymbol(symbol);
  if (record == nullptr || offset + size_bytes > record->size) {
    return Fail(mcErrorSymbolNotFound);
  }
  if (kind == mcMemcpyHostToDevice || kind == mcMemcpyDefault) {
    return mcMemcpy(EncodeDevicePointer(record->address + offset), src,
                    size_bytes, mcMemcpyHostToDevice);
  }
  return Fail(mcErrorInvalidValue);
}

mcError_t mcMemcpyFromSymbol(void* dst, const void* symbol, size_t size_bytes,
                             size_t offset, mcMemcpyKind kind) {
  const SymbolRecord* record = FindSymbol(symbol);
  if (record == nullptr || offset + size_bytes > record->size) {
    return Fail(mcErrorSymbolNotFound);
  }
  if (kind == mcMemcpyDeviceToHost || kind == mcMemcpyDefault) {
    return mcMemcpy(dst, EncodeDevicePointer(record->address + offset),
                    size_bytes, mcMemcpyDeviceToHost);
  }
  return Fail(mcErrorInvalidValue);
}

mcError_t mcMemcpyToSymbolAsync(const void* symbol, const void* src,
                                size_t size_bytes, size_t offset,
                                mcMemcpyKind kind, mcStream_t stream) {
  (void)stream;
  if (IsCapturing()) {
    return CaptureSymbolNode(true, symbol, nullptr, src, size_bytes, offset,
                             kind);
  }
  return mcMemcpyToSymbol(symbol, src, size_bytes, offset, kind);
}

mcError_t mcMemcpyFromSymbolAsync(void* dst, const void* symbol,
                                  size_t size_bytes, size_t offset,
                                  mcMemcpyKind kind, mcStream_t stream) {
  (void)stream;
  if (IsCapturing()) {
    return CaptureSymbolNode(false, symbol, dst, nullptr, size_bytes, offset,
                             kind);
  }
  return mcMemcpyFromSymbol(dst, symbol, size_bytes, offset, kind);
}

// --- Events ---------------------------------------------------------------

mcError_t mcEventCreate(mcEvent_t* event) {
  if (event == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *event = reinterpret_cast<mcEvent_t>(new McEventHandle);
  return mcSuccess;
}

mcError_t mcEventCreateWithFlags(mcEvent_t* event, unsigned int flags) {
  (void)flags;
  return mcEventCreate(event);
}

mcError_t mcEventRecord(mcEvent_t event, mcStream_t stream) {
  (void)stream;
  auto* handle = reinterpret_cast<McEventHandle*>(event);
  if (handle == nullptr) {
    return Fail(mcErrorInvalidResourceHandle);
  }
  handle->timestamp = ++State().event_clock;
  handle->recorded = true;
  return mcSuccess;
}

mcError_t mcEventRecordWithFlags(mcEvent_t event, mcStream_t stream,
                                 unsigned int flags) {
  (void)flags;
  return mcEventRecord(event, stream);
}

mcError_t mcEventSynchronize(mcEvent_t event) {
  (void)event;
  return mcSuccess;
}

mcError_t mcEventElapsedTime(float* ms, mcEvent_t start, mcEvent_t stop) {
  if (ms == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  const auto* start_handle = reinterpret_cast<const McEventHandle*>(start);
  const auto* stop_handle = reinterpret_cast<const McEventHandle*>(stop);
  if (start_handle == nullptr || stop_handle == nullptr) {
    return Fail(mcErrorInvalidResourceHandle);
  }
  *ms = static_cast<float>(stop_handle->timestamp - start_handle->timestamp) *
        0.001f;
  return mcSuccess;
}

mcError_t mcEventElapsedTimeWithFlags(float* ms, mcEvent_t start,
                                      mcEvent_t stop, unsigned int flags) {
  (void)flags;
  return mcEventElapsedTime(ms, start, stop);
}

mcError_t mcEventDestroy(mcEvent_t event) {
  delete reinterpret_cast<McEventHandle*>(event);
  return mcSuccess;
}


// --- Graph API ------------------------------------------------------------

mcError_t mcStreamBeginCapture(mcStream_t stream, mcStreamCaptureMode mode) {
  (void)stream;
  if (State().capture.active) {
    return Fail(mcErrorInvalidValue);
  }
  auto graph = std::make_unique<McGraph>();
  State().capture.active = true;
  State().capture.graph = graph.get();
  State().capture.mode = mode;
  State().graphs.push_back(std::move(graph));
  return mcSuccess;
}

mcError_t mcStreamEndCapture(mcStream_t stream, mcGraph_t* pGraph) {
  (void)stream;
  if (!State().capture.active || pGraph == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *pGraph = reinterpret_cast<mcGraph_t>(State().capture.graph);
  State().capture.active = false;
  State().capture.graph = nullptr;
  return mcSuccess;
}

mcError_t mcStreamWaitEvent(mcStream_t stream, mcEvent_t event,
                            unsigned int flags) {
  (void)stream;
  (void)event;
  (void)flags;
  return mcSuccess;
}

mcError_t mcGraphCreate(mcGraph_t* pGraph, unsigned int flags) {
  (void)flags;
  if (pGraph == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  auto graph = std::make_unique<McGraph>();
  *pGraph = reinterpret_cast<mcGraph_t>(graph.get());
  State().graphs.push_back(std::move(graph));
  return mcSuccess;
}

mcError_t mcGraphDestroy(mcGraph_t graph) {
  auto* pointer = reinterpret_cast<McGraph*>(graph);
  auto& graphs = State().graphs;
  graphs.erase(std::remove_if(graphs.begin(), graphs.end(),
                              [pointer](const std::unique_ptr<McGraph>& entry) {
                                return entry.get() == pointer;
                              }),
               graphs.end());
  return mcSuccess;
}

mcError_t mcGraphExecDestroy(mcGraphExec_t exec) {
  auto* pointer = reinterpret_cast<McGraphExec*>(exec);
  auto& execs = State().graph_execs;
  execs.erase(
      std::remove_if(execs.begin(), execs.end(),
                     [pointer](const std::unique_ptr<McGraphExec>& entry) {
                       return entry.get() == pointer;
                     }),
      execs.end());
  return mcSuccess;
}

mcError_t mcGraphAddKernelNode(mcGraphNode_t* pGraphNode, mcGraph_t graph,
                               const mcGraphNode_t* pDependencies,
                               size_t numDependencies,
                               const mcKernelNodeParams* pNodeParams) {
  McGraph* target = FindGraph(graph);
  if (target == nullptr || pNodeParams == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  std::string device_name;
  const MacaKernel* kernel =
      ResolveImplicitKernel(pNodeParams->func, &device_name);
  if (kernel == nullptr) {
    return Fail(mcErrorInvalidDeviceFunction);
  }
  KernelArgPack args;
  McFunctionHandle function;
  function.kernel = kernel;
  const mcError_t packed = BuildArguments(
      function, pNodeParams->kernelParams, pNodeParams->extra, &args);
  if (packed != mcSuccess) {
    return Fail(packed);
  }
  McGraphNode* node = AddGraphNode(*target, pDependencies, numDependencies,
                                 McGraphNodeKind::Kernel);
  node->kernel = kernel;
  node->kernel_args = std::move(args);
  node->grid = pNodeParams->gridDim;
  node->block = pNodeParams->blockDim;
  node->shared = pNodeParams->sharedMemBytes;
  if (pGraphNode != nullptr) {
    *pGraphNode = reinterpret_cast<mcGraphNode_t>(node);
  }
  return mcSuccess;
}

mcError_t mcGraphAddMemcpyNode1D(mcGraphNode_t* pGraphNode, mcGraph_t graph,
                                 const mcGraphNode_t* pDependencies,
                                 size_t numDependencies, void* dst,
                                 const void* src, size_t count,
                                 mcMemcpyKind kind) {
  McGraph* target = FindGraph(graph);
  if (target == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  McGraphNode* node = AddGraphNode(*target, pDependencies, numDependencies,
                                 McGraphNodeKind::Memcpy1D);
  node->dst = dst;
  node->src = src;
  node->count = count;
  node->memcpy_kind = kind;
  if (pGraphNode != nullptr) {
    *pGraphNode = reinterpret_cast<mcGraphNode_t>(node);
  }
  return mcSuccess;
}

mcError_t mcGraphAddMemcpyNode(mcGraphNode_t* pGraphNode, mcGraph_t graph,
                               const mcGraphNode_t* pDependencies,
                               size_t numDependencies,
                               const struct mcMemcpy3DParms* pCopyParams) {
  McGraph* target = FindGraph(graph);
  if (target == nullptr || pCopyParams == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  McGraphNode* node = AddGraphNode(*target, pDependencies, numDependencies,
                                 McGraphNodeKind::Memcpy3D);
  node->copy3d = *pCopyParams;
  if (pGraphNode != nullptr) {
    *pGraphNode = reinterpret_cast<mcGraphNode_t>(node);
  }
  return mcSuccess;
}

mcError_t mcGraphAddMemsetNode(mcGraphNode_t* pGraphNode, mcGraph_t graph,
                               const mcGraphNode_t* pDependencies,
                               size_t numDependencies,
                               const mcMemsetParams* pMemsetParams) {
  McGraph* target = FindGraph(graph);
  if (target == nullptr || pMemsetParams == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  McGraphNode* node = AddGraphNode(*target, pDependencies, numDependencies,
                                 McGraphNodeKind::Memset);
  node->memset_params = *pMemsetParams;
  if (pGraphNode != nullptr) {
    *pGraphNode = reinterpret_cast<mcGraphNode_t>(node);
  }
  return mcSuccess;
}

mcError_t mcGraphAddHostNode(mcGraphNode_t* pGraphNode, mcGraph_t graph,
                             const mcGraphNode_t* pDependencies,
                             size_t numDependencies,
                             const mcHostNodeParams* pNodeParams) {
  McGraph* target = FindGraph(graph);
  if (target == nullptr || pNodeParams == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  McGraphNode* node = AddGraphNode(*target, pDependencies, numDependencies,
                                 McGraphNodeKind::Host);
  node->host_params = *pNodeParams;
  if (pGraphNode != nullptr) {
    *pGraphNode = reinterpret_cast<mcGraphNode_t>(node);
  }
  return mcSuccess;
}

mcError_t mcGraphAddEmptyNode(mcGraphNode_t* pGraphNode, mcGraph_t graph,
                              const mcGraphNode_t* pDependencies,
                              size_t numDependencies) {
  McGraph* target = FindGraph(graph);
  if (target == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  McGraphNode* node = AddGraphNode(*target, pDependencies, numDependencies,
                                 McGraphNodeKind::Empty);
  if (pGraphNode != nullptr) {
    *pGraphNode = reinterpret_cast<mcGraphNode_t>(node);
  }
  return mcSuccess;
}

mcError_t mcGraphInstantiate(mcGraphExec_t* pGraphExec, mcGraph_t graph,
                             mcGraphNode_t* pErrorNode, char* pLogBuffer,
                             size_t bufferSize) {
  McGraph* target = FindGraph(graph);
  if (target == nullptr || pGraphExec == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  auto exec = std::make_unique<McGraphExec>();
  exec->graph = target;
  *pGraphExec = reinterpret_cast<mcGraphExec_t>(exec.get());
  State().graph_execs.push_back(std::move(exec));
  if (pErrorNode != nullptr) {
    *pErrorNode = nullptr;
  }
  if (pLogBuffer != nullptr && bufferSize != 0) {
    pLogBuffer[0] = '\0';
  }
  return mcSuccess;
}

mcError_t mcGraphLaunch(mcGraphExec_t graphExec, mcStream_t stream) {
  (void)stream;
  McGraphExec* exec = FindGraphExec(graphExec);
  if (exec == nullptr || exec->graph == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  return RunGraph(*exec->graph) ? mcSuccess : Fail(mcErrorUnknown);
}

mcError_t mcGraphGetNodes(mcGraph_t graph, mcGraphNode_t* nodes,
                          size_t* numNodes) {
  McGraph* target = FindGraph(graph);
  if (target == nullptr || numNodes == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  if (nodes == nullptr) {
    *numNodes = target->nodes.size();
    return mcSuccess;
  }
  const size_t count = std::min(*numNodes, target->nodes.size());
  for (size_t index = 0; index < count; ++index) {
    nodes[index] = reinterpret_cast<mcGraphNode_t>(target->nodes[index].get());
  }
  *numNodes = count;
  return mcSuccess;
}

mcError_t mcGraphGetRootNodes(mcGraph_t graph, mcGraphNode_t* rootNodes,
                              size_t* numRootNodes) {
  McGraph* target = FindGraph(graph);
  if (target == nullptr || numRootNodes == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  std::vector<McGraphNode*> roots;
  for (const auto& node : target->nodes) {
    if (node->dependencies.empty()) {
      roots.push_back(node.get());
    }
  }
  if (rootNodes == nullptr) {
    *numRootNodes = roots.size();
    return mcSuccess;
  }
  const size_t count = std::min(*numRootNodes, roots.size());
  for (size_t index = 0; index < count; ++index) {
    rootNodes[index] = reinterpret_cast<mcGraphNode_t>(roots[index]);
  }
  *numRootNodes = count;
  return mcSuccess;
}

mcError_t mcGraphDebugDotPrint(mcGraph_t graph, const char* path,
                               unsigned int flags) {
  (void)flags;
  McGraph* target = FindGraph(graph);
  if (target == nullptr || path == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  std::ofstream out(path);
  if (!out.good()) {
    return Fail(mcErrorInvalidValue);
  }
  out << "digraph graph {\n";
  for (const auto& node : target->nodes) {
    out << "  n" << reinterpret_cast<uintptr_t>(node.get()) << ";\n";
    for (McGraphNode* dependency : node->dependencies) {
      if (dependency != nullptr) {
        out << "  n" << reinterpret_cast<uintptr_t>(dependency) << " -> n"
            << reinterpret_cast<uintptr_t>(node.get()) << ";\n";
      }
    }
  }
  out << "}\n";
  return mcSuccess;
}


// --- Additional runtime API used by the MC_API_Test suite -----------------

namespace {
int OccupancyBlocks(const void* func, int block_size, size_t dynamic_smem,
                    unsigned int flags) {
  (void)func;
  (void)flags;
  if (block_size <= 0) {
    return 0;
  }
  const RuntimeDeviceProperties props =
      State().runtime.model_runtime().GetDeviceProperties();
  int blocks = props.max_threads_per_multiprocessor > 0
                   ? props.max_threads_per_multiprocessor / block_size
                   : 1;
  if (dynamic_smem > 0 && props.shared_mem_per_multiprocessor > 0) {
    const int smem_blocks = static_cast<int>(
        props.shared_mem_per_multiprocessor / dynamic_smem);
    blocks = std::min(blocks, std::max(1, smem_blocks));
  }
  return std::max(0, std::min(blocks, 32));
}
}  // namespace

mcError_t mcInit(unsigned int flags) {
  (void)flags;
  return mcSuccess;
}

mcError_t mcChooseDevice(int* device_id, const mcDeviceProp_t* prop) {
  (void)prop;
  if (device_id == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *device_id = 0;
  return mcSuccess;
}

mcError_t mcDeviceGetStreamPriorityRange(int* least_priority,
                                         int* greatest_priority) {
  if (least_priority != nullptr) {
    *least_priority = 0;
  }
  if (greatest_priority != nullptr) {
    *greatest_priority = 0;
  }
  return mcSuccess;
}

mcError_t mcSetDeviceFlags(unsigned int flag) {
  (void)flag;
  return mcSuccess;
}

mcError_t mcDeviceGet(mcDevice_t* device, int ordinal) {
  if (device == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  if (ordinal < 0 || ordinal >= State().runtime.model_runtime().GetDeviceCount()) {
    return Fail(mcErrorInvalidDevice);
  }
  *device = 0;
  return mcSuccess;
}

mcError_t mcStreamGetFlags(mcStream_t stream, unsigned int* flags) {
  (void)stream;
  if (flags == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *flags = 0;
  return mcSuccess;
}

mcError_t mcStreamAddCallback(mcStream_t stream, mcStreamCallback_t callback,
                              void* user_data, unsigned int flags) {
  (void)flags;
  if (callback != nullptr) {
    callback(stream, mcSuccess, user_data);
  }
  return mcSuccess;
}

mcError_t mcLaunchCooperativeKernel(const void* f, dim3 grid_dim,
                                    dim3 block_dim, void** kernel_params,
                                    unsigned int shared_mem_bytes,
                                    mcStream_t stream) {
  return mcLaunchKernel(f, grid_dim, block_dim, kernel_params,
                        shared_mem_bytes, stream);
}

mcError_t mcFuncSetAttribute(const void* func, mcFuncAttribute attr,
                             int value) {
  (void)func;
  (void)attr;
  (void)value;
  return mcSuccess;
}

mcError_t mcFuncSetCacheConfig(const void* func,
                               enum mcFuncCache_t cache_config) {
  (void)func;
  (void)cache_config;
  return mcSuccess;
}

mcError_t mcFuncSetSharedMemConfig(const void* func,
                                   enum mcSharedMemConfig config) {
  (void)func;
  (void)config;
  return mcSuccess;
}

mcError_t mcEventQuery(mcEvent_t event) {
  (void)event;
  return mcSuccess;
}

mcError_t mcOccupancyMaxActiveBlocksPerMultiprocessor(
    int* num_blocks, const void* func, int block_size,
    size_t dynamic_smem_size) {
  if (num_blocks == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *num_blocks = OccupancyBlocks(func, block_size, dynamic_smem_size, 0);
  return mcSuccess;
}

mcError_t mcOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* num_blocks, const void* func, int block_size,
    size_t dynamic_smem_size, unsigned int flags) {
  if (num_blocks == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *num_blocks = OccupancyBlocks(func, block_size, dynamic_smem_size, flags);
  return mcSuccess;
}

mcError_t mcOccupancyMaxPotentialBlockSize(int* grid_size, int* block_size,
                                           const void* func,
                                           size_t dyn_shared_per_block,
                                           int block_size_limit) {
  (void)func;
  (void)dyn_shared_per_block;
  if (grid_size == nullptr || block_size == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  const RuntimeDeviceProperties props =
      State().runtime.model_runtime().GetDeviceProperties();
  int limit = props.max_threads_per_block > 0 ? props.max_threads_per_block : 1024;
  if (block_size_limit > 0) {
    limit = std::min(limit, block_size_limit);
  }
  *block_size = limit;
  const int max_threads = props.max_threads_per_multiprocessor > 0
                              ? props.max_threads_per_multiprocessor
                              : limit;
  *grid_size = std::max(1, max_threads / limit);
  return mcSuccess;
}

mcError_t mcOccupancyMaxPotentialBlockSizeWithFlags(
    int* grid_size, int* block_size, const void* func,
    size_t dyn_shared_per_block, int block_size_limit, unsigned int flags) {
  (void)flags;
  return mcOccupancyMaxPotentialBlockSize(grid_size, block_size, func,
                                          dyn_shared_per_block,
                                          block_size_limit);
}

mcError_t mcRuntimeGetVersion(int* version) {
  if (version == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *version = 10000;
  return mcSuccess;
}

mcError_t mcDriverGetVersion(int* version) {
  if (version == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *version = 10000;
  return mcSuccess;
}

mcError_t mcPeekAtLastError(void) { return State().last_error; }

mcError_t mcHostGetFlags(unsigned int* flags, void* host_ptr) {
  (void)host_ptr;
  if (flags == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *flags = 0;
  return mcSuccess;
}

mcError_t mcMemcpyWithStream(void* dst, const void* src, size_t size_bytes,
                             mcMemcpyKind kind, mcStream_t stream) {
  return mcMemcpyAsync(dst, src, size_bytes, kind, stream);
}

mcError_t mcMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
  if (free_bytes == nullptr || total_bytes == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  const RuntimeDeviceProperties props =
      State().runtime.model_runtime().GetDeviceProperties();
  size_t used = 0;
  for (const AllocationRecord& record : State().allocations) {
    used += record.size;
  }
  *total_bytes = props.total_global_mem;
  *free_bytes = props.total_global_mem > used ? props.total_global_mem - used : 0;
  return mcSuccess;
}

mcError_t mcMemPtrGetInfo(void* ptr, size_t* size) {
  if (size == nullptr || ptr == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  const AllocationRecord* allocation = FindAllocation(ptr);
  if (allocation == nullptr) {
    return Fail(mcErrorInvalidDevicePointer);
  }
  *size = allocation->size;
  return mcSuccess;
}

mcError_t mcIpcGetMemHandle(mcIpcMemHandle_t* handle, void* dev_ptr) {
  (void)handle;
  (void)dev_ptr;
  return Fail(mcErrorNotSupported);
}

mcError_t mcExtLaunchMultiKernelMultiDevice(mcLaunchParams* launch_params_list,
                                            int num_devices,
                                            unsigned int flags) {
  (void)launch_params_list;
  (void)num_devices;
  (void)flags;
  return Fail(mcErrorNotSupported);
}

mcChannelFormatDesc mcCreateChannelDesc(int x, int y, int z, int w,
                                        mcChannelFormatKind format) {
  mcChannelFormatDesc desc{};
  desc.x = x;
  desc.y = y;
  desc.z = z;
  desc.w = w;
  desc.f = format;
  return desc;
}

mcError_t __mcRegisterManagedVar(void* mc_module, void** pointer,
                                 void* init_value, const char* name,
                                 size_t size, unsigned int alignment) {
  if (pointer == nullptr || size == 0) {
    return mcErrorInvalidValue;
  }
  // Mirrors mcRegisterManagedVarImpl/mcMallocManagedImpl in mcruntime:
  // `pointer` is the out-slot the compiler emits next to the __managed__
  // variable (`<var>.managed`), and the runtime allocates host-accessible
  // managed memory, initializes it from `init_value`, and writes the
  // allocation address into the slot. The allocation is mapped into the
  // device address space, so host and device share it (SVM semantics).
  // mmap gives page alignment, which covers the compiler's alignment request.
  (void)alignment;
  void* host = AllocateHostMapped(size);
  if (host == nullptr) {
    return Fail(mcErrorMemoryAllocation);
  }
  if (init_value != nullptr) {
    std::memcpy(host, init_value, size);
  } else {
    std::memset(host, 0, size);
  }
  const uintptr_t host_address = reinterpret_cast<uintptr_t>(host);
  State().runtime.memory().MapHostRange(host_address, host, size);
  *pointer = host;
  // Device code reads the variable through the code object's counterpart
  // slot in the image .bss. The host allocation is mapped into the device
  // address space, so the slot holds the same address the host sees. mxcc
  // passes the slot name itself ("<var>.managed"); accept the bare variable
  // name as a fallback.
  auto* fatbin = reinterpret_cast<McFatbinHandle*>(mc_module);
  const std::string var_name = name != nullptr ? name : "";
  const MacaImageSymbol* slot = FindImageSymbol(fatbin, var_name);
  if (slot == nullptr) {
    slot = FindImageSymbol(fatbin, var_name + ".managed");
  }
  if (slot != nullptr) {
    State().runtime.memory().StoreGlobalValue(slot->address, host_address);
  }
  // mcGetSymbolAddress/mcMemcpyToSymbol on a __managed__ variable use the
  // original symbol address the compiler passed as init_value.
  State().symbols.push_back(
      SymbolRecord{init_value != nullptr ? init_value : pointer, host_address,
                   size});
  State().managed_regions.push_back(ManagedRegion{pointer, host, size});
  return mcSuccess;
}

mcError_t __mcUnRegisterManagedVar(void* pointer) {
  // `pointer` is the address of the `.managed` slot (see
  // mcUnRegisterManagedVarImpl in mcruntime); the allocation to release is its
  // current value, never the slot itself.
  auto& regions = State().managed_regions;
  const auto region_it =
      std::find_if(regions.begin(), regions.end(),
                   [pointer](const ManagedRegion& region) {
                     return region.slot == pointer;
                   });
  if (region_it != regions.end()) {
    const uint64_t host_address =
        reinterpret_cast<uintptr_t>(region_it->host);
    auto& symbols = State().symbols;
    symbols.erase(std::remove_if(symbols.begin(), symbols.end(),
                                 [host_address](const SymbolRecord& record) {
                                   return record.address == host_address;
                                 }),
                  symbols.end());
    State().runtime.memory().UnmapHostRange(host_address);
    FreeHostMapped(region_it->host, region_it->size);
    regions.erase(region_it);
  }
  if (pointer != nullptr) {
    void** slot = static_cast<void**>(pointer);
    *slot = nullptr;
  }
  return mcSuccess;
}


mcError_t mcStreamCreateWithPriority(mcStream_t* stream, unsigned int flags,
                                     int priority) {
  (void)flags;
  (void)priority;
  return mcStreamCreate(stream);
}

mcError_t mcStreamGetPriority(mcStream_t stream, int* priority) {
  (void)stream;
  if (priority == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *priority = 0;
  return mcSuccess;
}

mcError_t mcGetDeviceFlags(unsigned int* flags) {
  if (flags == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *flags = 0;
  return mcSuccess;
}

mcError_t mcDeviceTotalMem(size_t* bytes, mcDevice_t device) {
  (void)device;
  if (bytes == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  *bytes = State().runtime.model_runtime().GetDeviceProperties().total_global_mem;
  return mcSuccess;
}

mcError_t mcDeviceComputeCapability(int* major, int* minor, mcDevice_t device) {
  (void)device;
  if (major == nullptr || minor == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  const RuntimeDeviceProperties props =
      State().runtime.model_runtime().GetDeviceProperties();
  *major = props.compute_capability_major;
  *minor = props.compute_capability_minor;
  return mcSuccess;
}

mcError_t mcIpcOpenMemHandle(void** dev_ptr, mcIpcMemHandle_t handle,
                             unsigned int flags) {
  (void)dev_ptr;
  (void)handle;
  (void)flags;
  return Fail(mcErrorNotSupported);
}

namespace {
size_t ChannelElementBytes(const mcChannelFormatDesc& desc) {
  const int bits = desc.x + desc.y + desc.z + desc.w;
  return bits > 0 ? static_cast<size_t>((bits + 7) / 8) : sizeof(int);
}

int ChannelCount(const mcChannelFormatDesc& desc) {
  return (desc.x > 0 ? 1 : 0) + (desc.y > 0 ? 1 : 0) +
         (desc.z > 0 ? 1 : 0) + (desc.w > 0 ? 1 : 0);
}

mcError_t CreateArray(mcArray** array, const mcChannelFormatDesc* desc,
                      size_t width, size_t height, size_t depth,
                      unsigned int flags) {
  (void)flags;
  if (array == nullptr || desc == nullptr || width == 0 || height == 0 ||
      depth == 0) {
    return Fail(mcErrorInvalidValue);
  }
  const size_t element_bytes = ChannelElementBytes(*desc);
  try {
    const uint64_t address =
        State().runtime.Malloc(width * height * depth * element_bytes);
    auto* created = new mcArray{};
    created->data = EncodeDevicePointer(address);
    created->desc = *desc;
    created->type = 0;
    created->width = static_cast<unsigned int>(width);
    created->height = static_cast<unsigned int>(height);
    created->depth = static_cast<unsigned int>(depth);
    created->Format = MC_AD_FORMAT_UNSIGNED_INT32;
    created->NumChannels = static_cast<unsigned int>(ChannelCount(*desc));
    created->isDrv = false;
    created->textureType = 0;
    RegisterAllocation(created->data, width * height * depth * element_bytes,
                       false);
    *array = created;
  } catch (const std::exception&) {
    return Fail(mcErrorMemoryAllocation);
  }
  return mcSuccess;
}
}  // namespace

mcError_t mcMallocArray(mcArray** array, const mcChannelFormatDesc* desc,
                        size_t width, size_t height, unsigned int flags) {
  return CreateArray(array, desc, width, height, 1, flags);
}

mcError_t mcMalloc3DArray(mcArray_t* array, const mcChannelFormatDesc* desc,
                          struct mcExtent extent, unsigned int flags) {
  return CreateArray(array, desc, extent.width, extent.height, extent.depth,
                     flags);
}

mcError_t mcFreeArray(mcArray* array) {
  if (array == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  UnregisterAllocation(array->data);
  State().runtime.Free(DecodeDevicePointer(array->data));
  delete array;
  return mcSuccess;
}

mcError_t mcMemcpyToArray(mcArray* dst, size_t w_offset, size_t h_offset,
                          const void* src, size_t count, mcMemcpyKind kind) {
  if (dst == nullptr || src == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  const size_t element_bytes = ChannelElementBytes(dst->desc);
  const size_t row_bytes = static_cast<size_t>(dst->width) * element_bytes;
  const size_t offset = h_offset * row_bytes + w_offset * element_bytes;
  return mcMemcpy(static_cast<std::byte*>(dst->data) + offset, src, count,
                  kind);
}

mcError_t mcMemcpy2DToArray(mcArray* dst, size_t w_offset, size_t h_offset,
                            const void* src, size_t spitch, size_t width,
                            size_t height, mcMemcpyKind kind) {
  if (dst == nullptr || src == nullptr) {
    return Fail(mcErrorInvalidValue);
  }
  const size_t element_bytes = ChannelElementBytes(dst->desc);
  const size_t row_bytes = static_cast<size_t>(dst->width) * element_bytes;
  auto* dst_base = static_cast<std::byte*>(dst->data) +
                   h_offset * row_bytes + w_offset * element_bytes;
  const bool src_device = kind == mcMemcpyDeviceToDevice ||
                          kind == mcMemcpyDeviceToHost ||
                          (kind == mcMemcpyDefault && IsDevicePointer(src));
  return Copy2D(dst_base, row_bytes, src, spitch, width, height, true,
                src_device);
}

}  // extern "C"
const char* mcGetErrorStringWrapper(mcError_t error) {
  return mcGetErrorString(error);
}

const char* mcGetErrorNameWrapper(mcError_t error) {
  return mcGetErrorString(error);
}
