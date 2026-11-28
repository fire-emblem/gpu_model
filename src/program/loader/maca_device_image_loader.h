#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

#include "program/maca/maca_kernel.h"

namespace gpu_model {

/// Loads `elf64-metaxgpu` device images produced by mxcc.
///
/// Parses .text, the symbol table and the MetaX note containing
/// `.macahca_kernel` metadata (kernel args, kernarg size, register counts,
/// max block size). Accepts either a raw device ELF (`.out.0.out`) or a
/// Clang offload bundle (`.mcfb`), selecting the
/// `maca-mxc-metax-macahca--map500` ELF entry.
class MacaDeviceImageLoader {
 public:
  std::vector<MacaKernel> Load(const std::filesystem::path& path) const;

  /// Loads from an in-memory image (raw ELF or offload bundle).
  std::vector<MacaKernel> LoadFromBytes(std::span<const std::byte> bytes,
                                        std::string_view source_name = {}) const;

  /// Loads the kernels plus the loadable data segments and data symbols
  /// (.rodata/.data/.bss, __device__/__constant__/__managed__ objects).
  MacaDeviceImage LoadImage(const std::filesystem::path& path) const;
  MacaDeviceImage LoadImageFromBytes(std::span<const std::byte> bytes,
                                     std::string_view source_name = {}) const;
};

}  // namespace gpu_model
