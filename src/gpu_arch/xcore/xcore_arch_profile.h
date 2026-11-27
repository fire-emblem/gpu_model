#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>

#include "gpu_arch/device/gpu_arch_spec.h"
#include "gpu_arch/xcore/xcore_generation.h"

namespace gpu_model {

/// Vendor-specific compute data that does not belong in the generic GpuArchSpec.
///
/// Only fields with a verified source are populated today (macainfo / mx-smi for
/// xcore1000). The remaining fields are reserved for maca_kernel_doctor,
/// tilefoundry, and cycle-trace calibration; they stay empty until measured.
struct MetaXComputeProfile {
  std::optional<uint32_t> clock_mhz;
  std::optional<uint64_t> memory_capacity_bytes;
  std::optional<uint32_t> cacheline_bytes;

  // Reserved compute ceilings; populate from device calibration, not guesses.
  std::optional<double> fp32_tflops;
  std::optional<double> fp16_tflops;
  std::optional<double> bf16_tflops;
  std::optional<double> int8_tops;
  std::optional<double> fp8_tops;
  std::optional<double> hbm_bandwidth_gbps;
};

/// One MetaX architecture generation.
///
/// `supported == false` means the generation is registered for interface
/// stability but has no ISA table, no GpuArchSpec, and no execution support yet.
struct XcoreArchProfile {
  XcoreGeneration generation = XcoreGeneration::Xcore1000;
  std::string_view canonical_name;
  std::span<const std::string_view> aliases;
  bool supported = false;
  std::string_view unsupported_reason;
  std::string_view isa_name;
  std::string_view isa_version;
  std::string_view arch_config_name;
  MetaXComputeProfile compute;
};

/// Looks up a generation by canonical name or market alias (case-insensitive).
/// Returns nullptr only for names that are not part of the MetaX family.
const XcoreArchProfile* FindXcoreArchProfile(std::string_view name);

/// Loads the GpuArchSpec for a supported generation. Returns nullptr for
/// reserved generations and unknown names.
std::shared_ptr<const GpuArchSpec> LoadXcoreArchSpec(std::string_view name);

}  // namespace gpu_model
