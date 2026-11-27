#include "gpu_arch/xcore/xcore_arch_profile.h"

#include <array>
#include <cctype>
#include <string>

#include "gpu_arch/chip_config/arch_registry.h"

namespace gpu_model {

namespace {

constexpr std::array<std::string_view, 1> kXcore1000Aliases{"c500"};
constexpr std::array<std::string_view, 1> kXcore1500Aliases{"c600"};
constexpr std::array<std::string_view, 1> kXcore1600Aliases{"c600u"};
constexpr std::array<std::string_view, 1> kXcore2500Aliases{"c700"};

const MetaXComputeProfile kReservedCompute = MetaXComputeProfile();

// Verified from macainfo/mx-smi on a MetaX C500:
//   XCORE1000 / MetaX C500, 104 AP (8 DPC x 13 AP/DPC), 4 PEU/AP,
//   1600 MHz, 64 GiB, 128 B cacheline.
// The topology itself lives in configs/gpu_arch/xcore1000.json.
const std::array<XcoreArchProfile, 4> kXcoreArchProfiles{{
    {
        .generation = XcoreGeneration::Xcore1000,
        .canonical_name = "xcore1000",
        .aliases = std::span<const std::string_view>(kXcore1000Aliases),
        .supported = true,
        .unsupported_reason = "",
        .isa_name = "MAP500",
        .isa_version = "1.5",
        .arch_config_name = "xcore1000",
        .compute =
            {
                .clock_mhz = 1600u,
                .memory_capacity_bytes = 64ull * 1024ull * 1024ull * 1024ull,
                .cacheline_bytes = 128u,
                .fp32_tflops = std::nullopt,
                .fp16_tflops = std::nullopt,
                .bf16_tflops = std::nullopt,
                .int8_tops = std::nullopt,
                .fp8_tops = std::nullopt,
                .hbm_bandwidth_gbps = std::nullopt,
            },
    },
    {
        .generation = XcoreGeneration::Xcore1500,
        .canonical_name = "xcore1500",
        .aliases = std::span<const std::string_view>(kXcore1500Aliases),
        .supported = false,
        .unsupported_reason =
            "xcore1500/C600 support is reserved; only xcore1000 is implemented",
        .isa_name = "",
        .isa_version = "",
        .arch_config_name = "",
        .compute = kReservedCompute,
    },
    {
        .generation = XcoreGeneration::Xcore1600,
        .canonical_name = "xcore1600",
        .aliases = std::span<const std::string_view>(kXcore1600Aliases),
        .supported = false,
        .unsupported_reason =
            "xcore1600/C600U support is reserved; only xcore1000 is implemented",
        .isa_name = "",
        .isa_version = "",
        .arch_config_name = "",
        .compute = kReservedCompute,
    },
    {
        .generation = XcoreGeneration::Xcore2500,
        .canonical_name = "xcore2500",
        .aliases = std::span<const std::string_view>(kXcore2500Aliases),
        .supported = false,
        .unsupported_reason =
            "xcore2500/C700 support is reserved; only xcore1000 is implemented",
        .isa_name = "",
        .isa_version = "",
        .arch_config_name = "",
        .compute = kReservedCompute,
    },
}};

std::string ToLower(std::string_view text) {
  std::string lower;
  lower.reserve(text.size());
  for (const char character : text) {
    lower.push_back(static_cast<char>(
        std::tolower(static_cast<unsigned char>(character))));
  }
  return lower;
}

bool MatchesName(const XcoreArchProfile& profile, const std::string& needle) {
  if (ToLower(profile.canonical_name) == needle) {
    return true;
  }
  for (const std::string_view alias : profile.aliases) {
    if (ToLower(alias) == needle) {
      return true;
    }
  }
  return false;
}

}  // namespace

const XcoreArchProfile* FindXcoreArchProfile(std::string_view name) {
  const std::string needle = ToLower(name);
  for (const XcoreArchProfile& profile : kXcoreArchProfiles) {
    if (MatchesName(profile, needle)) {
      return &profile;
    }
  }
  return nullptr;
}

std::shared_ptr<const GpuArchSpec> LoadXcoreArchSpec(std::string_view name) {
  const XcoreArchProfile* profile = FindXcoreArchProfile(name);
  if (profile == nullptr || !profile->supported || profile->arch_config_name.empty()) {
    return nullptr;
  }
  return ArchRegistry::Get(profile->arch_config_name);
}

}  // namespace gpu_model
