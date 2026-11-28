#pragma once

#include <filesystem>
#include <vector>

#include "program/maca/maca_kernel.h"

namespace gpu_model {

/// Loads `elf64-metaxgpu` device images produced by mxcc.
///
/// Parses .text, the symbol table and the MetaX note containing
/// `.macahca_kernel` metadata (kernel args, kernarg size, register counts,
/// max block size).
class MacaDeviceImageLoader {
 public:
  std::vector<MacaKernel> Load(const std::filesystem::path& path) const;
};

}  // namespace gpu_model
