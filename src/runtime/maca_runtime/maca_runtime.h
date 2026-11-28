#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

#include "execution/xcore/xcore_functional_exec_engine.h"
#include "program/maca/maca_kernel.h"
#include "runtime/model_runtime/core/model_runtime.h"
#include "utils/config/kernel_arg_pack.h"

namespace gpu_model {

/// Equivalent of MACA's `struct mcFuncAttributes`.
struct MacaFuncAttributes {
  int binary_version = 0;
  int cache_mode_ca = 0;
  size_t const_size_bytes = 0;
  size_t local_size_bytes = 0;
  int max_dynamic_shared_size_bytes = 0;
  int max_threads_per_block = 0;
  int num_regs = 0;
  int preferred_shmem_carveout = 0;
  int ptx_version = 0;
  size_t shared_size_bytes = 0;
};

/// MACA runtime facade for MACA/mxcc artifacts.
///
/// This is the first step of replacing the HIP-only runtime path: it loads
/// `elf64-metaxgpu` device images, uses ModelRuntime memory, and dispatches
/// kernels through ExecEngine -> XcoreFunctionalExecEngine. Launch resources
/// (kernarg layout, hidden arguments, static shared memory, max block size)
/// come from the `.macahca_kernel` / `.kd` metadata instead of the caller.
class MacaRuntime {
 public:
  explicit MacaRuntime(ExecEngine* engine = nullptr);

  uint64_t Malloc(size_t bytes);
  uint64_t MallocManaged(size_t bytes);
  void Free(uint64_t address);
  void MemsetD8(uint64_t address, uint8_t value, size_t bytes);

  template <typename T>
  void CopyToDevice(uint64_t address, std::span<const T> values) {
    model_runtime_.memory().WriteGlobal(address, std::as_bytes(values));
  }

  template <typename T>
  void CopyFromDevice(uint64_t address, std::span<T> values) const {
    model_runtime_.memory().ReadGlobal(address, std::as_writable_bytes(values));
  }

  /// Loads all kernels from an mxcc device image (`.out.0.out`).
  const std::vector<MacaKernel>& LoadModule(const std::filesystem::path& path);

  /// Parses a device image, maps its loadable data segments (.rodata/.data/
  /// .bss) into model memory at a fresh base, and returns the kernels with
  /// their `code_address` resolved plus the image symbols.
  MacaDeviceImage LoadImage(const std::filesystem::path& path);
  MacaDeviceImage LoadImageFromBytes(std::span<const std::byte> bytes,
                                     std::string_view source_name = {});

  /// Equivalent of `mcModuleGetFunction` for the currently loaded module.
  const MacaKernel* GetFunction(std::string_view name) const;

  /// Equivalent of `mcFuncGetAttributes` computed from the device image
  /// metadata plus the modeled C500 device limits.
  MacaFuncAttributes GetFuncAttributes(const MacaKernel& kernel) const;

  /// Launches a kernel loaded by LoadModule.
  ///
  /// The runtime allocates the dispatch block and kernarg segment, packs the
  /// visible KernelArgPack entries using the .macahca_kernel offsets, fills
  /// hidden arguments from LaunchConfig, adds the kernel's static shared
  /// memory, and forwards the launch through ModelRuntime -> ExecEngine.
  LaunchResult LaunchKernel(const MacaKernel& kernel, LaunchConfig config,
                            const KernelArgPack& args,
                            ExecutionMode mode = ExecutionMode::Functional,
                            TraceSink* trace = nullptr,
                            uint64_t launch_index = 0);

  MemorySystem& memory();
  const MemorySystem& memory() const;
  ModelRuntime& model_runtime();

 private:
  ModelRuntime model_runtime_;
  std::vector<MacaKernel> kernels_;
};

}  // namespace gpu_model
