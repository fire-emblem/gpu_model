/// Wave32 vs Wave64 Comparison Demo
///
/// Runs the same kernel profiles against wave32 (RDNA) and wave64 (GCN/CDNA and
/// MetaX C500) architecture configs, comparing occupancy, wave scheduling, and
/// resource utilization to inform architectural design decisions.
///
/// Usage:
///   ./build-ninja/gpu_model_wave32_vs_wave64_demo [--json]

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "gpu_arch/chip_config/arch_config/arch_config.h"
#include "gpu_arch/chip_config/arch_registry.h"
#include "gpu_arch/occupancy/occupancy_calculator.h"
#include "gpu_arch/occupancy/occupancy_report.h"

namespace {

namespace gm = gpu_model;

// ---------------------------------------------------------------------------
// Kernel profiles — representative workload archetypes
// ---------------------------------------------------------------------------

struct KernelProfile {
  std::string name;
  std::string description;
  gm::KernelResourceUsage usage;
};

std::vector<KernelProfile> MakeKernelProfiles() {
  return {
      {"light_compute",
       "Low register pressure, no shared memory",
       {.vgpr_count = 16,
        .sgpr_count = 16,
        .agpr_count = 0,
        .shared_memory_bytes = 0,
        .private_memory_bytes = 0,
        .block_size = 256,
        .uses_barrier = false}},
      {"medium_compute",
       "Moderate registers, small shared memory",
       {.vgpr_count = 48,
        .sgpr_count = 24,
        .agpr_count = 0,
        .shared_memory_bytes = 4096,
        .private_memory_bytes = 0,
        .block_size = 256,
        .uses_barrier = true}},
      {"heavy_vgpr",
       "High VGPR pressure (register-heavy kernel)",
       {.vgpr_count = 128,
        .sgpr_count = 32,
        .agpr_count = 0,
        .shared_memory_bytes = 0,
        .private_memory_bytes = 0,
        .block_size = 256,
        .uses_barrier = false}},
      {"heavy_sgpr",
       "High SGPR pressure (large scalar state)",
       {.vgpr_count = 16,
        .sgpr_count = 128,
        .agpr_count = 0,
        .shared_memory_bytes = 0,
        .private_memory_bytes = 0,
        .block_size = 256,
        .uses_barrier = false}},
      {"shared_heavy",
       "Large shared memory per block",
       {.vgpr_count = 32,
        .sgpr_count = 16,
        .agpr_count = 0,
        .shared_memory_bytes = 32768,
        .private_memory_bytes = 0,
        .block_size = 256,
        .uses_barrier = true}},
      {"matmul_mma",
       "Matrix multiply with AGPR (CDNA-style)",
       {.vgpr_count = 64,
        .sgpr_count = 32,
        .agpr_count = 64,
        .shared_memory_bytes = 16384,
        .private_memory_bytes = 0,
        .block_size = 256,
        .uses_barrier = true}},
      {"small_block",
       "Small block size (64 threads =2 waves w64,2 waves w32)",
       {.vgpr_count = 32,
        .sgpr_count = 16,
        .agpr_count = 0,
        .shared_memory_bytes = 0,
        .private_memory_bytes = 0,
        .block_size = 64,
        .uses_barrier = false}},
      {"large_block",
       "Large block size (1024 threads)",
       {.vgpr_count = 32,
        .sgpr_count = 16,
        .agpr_count = 0,
        .shared_memory_bytes = 8192,
        .private_memory_bytes = 0,
        .block_size = 1024,
        .uses_barrier = true}},
      {"divergent_branch",
       "High divergence workload (many branches)",
       {.vgpr_count = 24,
        .sgpr_count = 16,
        .agpr_count = 0,
        .shared_memory_bytes = 0,
        .private_memory_bytes = 512,
        .block_size = 256,
        .uses_barrier = false}},
      {"latency_bound",
       "Memory latency bound (many pending ops)",
       {.vgpr_count = 16,
        .sgpr_count = 16,
        .agpr_count = 0,
        .shared_memory_bytes = 0,
        .private_memory_bytes = 0,
        .block_size = 256,
        .uses_barrier = false}},
  };
}

// ---------------------------------------------------------------------------
// Architecture configs to compare
// ---------------------------------------------------------------------------

struct ArchEntry {
  std::string label;     // e.g. "wave64:xcore1000"
  std::string config;    // config path or registry name
  bool from_file;        // true = LoadArchConfig, false = ArchRegistry::Get
};

std::vector<ArchEntry> MakeArchEntries() {
  return {
      {"wave64:xcore1000", "xcore1000", false},
      {"wave64:gfx90a", "configs/gpu_arch/gfx90a.json", true},
      {"wave32:gfx1100", "configs/gpu_arch/gfx1100.json", true},
      {"wave32:gfx1201", "configs/gpu_arch/gfx1201.json", true},
  };
}

// ---------------------------------------------------------------------------
// Comparison result
// ---------------------------------------------------------------------------

struct ComparisonRow {
  std::string kernel;
  std::string arch_label;
  uint32_t wave_size;
  uint32_t waves_per_block;
  uint32_t max_waves_per_peu;
  uint32_t max_blocks_per_ap;
  uint32_t active_waves_per_peu;
  uint32_t active_blocks_per_ap;
  float occupancy_ratio;
  std::string wave_limiting_factor;
  std::string block_limiting_factor;
  uint32_t total_peu;
  uint32_t total_active_waves;
};

ComparisonRow RunComparison(const gm::GpuArchSpec& spec,
                            const std::string& arch_label,
                            const KernelProfile& kernel) {
  gm::OccupancyCalculator calc(spec);
  auto result = calc.Calculate(kernel.usage);
  auto device = calc.CalculateDevice(kernel.usage);

  return {.kernel = kernel.name,
          .arch_label = arch_label,
          .wave_size = spec.wave_size,
          .waves_per_block = result.waves_per_block,
          .max_waves_per_peu = result.max_waves_per_peu,
          .max_blocks_per_ap = result.max_blocks_per_ap,
          .active_waves_per_peu = result.active_waves_per_peu,
          .active_blocks_per_ap = result.active_blocks_per_ap,
          .occupancy_ratio = result.occupancy_ratio,
          .wave_limiting_factor = result.wave_limiting_factor,
          .block_limiting_factor = result.block_limiting_factor,
          .total_peu = device.total_peu,
          .total_active_waves = device.total_active_waves};
}

// ---------------------------------------------------------------------------
// Output: text table
// ---------------------------------------------------------------------------

void PrintSeparator(uint32_t cols) {
  for (uint32_t i = 0; i < cols; ++i) std::cout << "----------";
  std::cout << "\n";
}

void PrintTextReport(const std::vector<ComparisonRow>& rows,
                     const std::vector<KernelProfile>& profiles) {
  const uint32_t kCols = 10;

  std::cout << "\n";
  std::cout << "============================================================================\n";
  std::cout << "  Wave32 vs Wave64 Occupancy Comparison\n";
  std::cout << "============================================================================\n\n";

  // Group by kernel
  for (const auto& profile : profiles) {
    std::cout << "Kernel: " << profile.name << "\n";
    std::cout << "  " << profile.description << "\n";
    std::cout << "  VGPR=" << profile.usage.vgpr_count
              << " SGPR=" << profile.usage.sgpr_count
              << " AGPR=" << profile.usage.agpr_count
              << " SMEM=" << profile.usage.shared_memory_bytes
              << " Block=" << profile.usage.block_size
              << " Barrier=" << (profile.usage.uses_barrier ? "Y" : "N") << "\n\n";

    // Header
    std::cout << std::left << std::setw(18) << "Arch"
              << std::right << std::setw(6) << "Wave"
              << std::setw(8) << "W/Blk"
              << std::setw(8) << "MaxW"
              << std::setw(8) << "MaxBlk"
              << std::setw(8) << "ActW"
              << std::setw(8) << "ActBlk"
              << std::setw(10) << "Occup%"
              << "  " << std::left << std::setw(18) << "WaveLimit"
              << std::setw(18) << "BlkLimit"
              << "\n";
    PrintSeparator(kCols);

    for (const auto& row : rows) {
      if (row.kernel != profile.name) continue;
      std::cout << std::left << std::setw(18) << row.arch_label << std::right
                << std::setw(6) << row.wave_size << std::setw(8)
                << row.waves_per_block << std::setw(8) << row.max_waves_per_peu
                << std::setw(8) << row.max_blocks_per_ap << std::setw(8)
                << row.active_waves_per_peu << std::setw(8)
                << row.active_blocks_per_ap << std::setw(9) << std::fixed
                << std::setprecision(1) << (row.occupancy_ratio * 100.0f) << "%"
                << "  " << std::left << std::setw(18) << row.wave_limiting_factor
                << std::setw(18) << row.block_limiting_factor << "\n";
    }
    std::cout << "\n";
  }

  // Summary: wave32 advantage
  std::cout << "============================================================================\n";
  std::cout << "  Wave32 vs Wave64 — Key Differences Summary\n";
  std::cout << "============================================================================\n\n";

  for (const auto& profile : profiles) {
    // Find wave64 and wave32 rows for same kernel
    const ComparisonRow* w64 = nullptr;
    const ComparisonRow* w32 = nullptr;
    for (const auto& row : rows) {
      if (row.kernel != profile.name) continue;
      if (row.wave_size == 64 && !w64) w64 = &row;
      if (row.wave_size == 32 && !w32) w32 = &row;
    }
    if (!w64 || !w32) continue;

    std::cout << profile.name << ":\n";

    // Waves per block
    if (w32->waves_per_block != w64->waves_per_block) {
      std::cout << "  waves/block: " << w64->waves_per_block << " (w64) -> "
                << w32->waves_per_block << " (w32) ["
                << (w32->waves_per_block > w64->waves_per_block ? "+" : "")
                << static_cast<int>(w32->waves_per_block) -
                       static_cast<int>(w64->waves_per_block)
                << "]\n";
    }

    // Occupancy
    float occ_diff = w32->occupancy_ratio - w64->occupancy_ratio;
    if (std::abs(occ_diff) > 0.001f) {
      std::cout << "  occupancy:   " << std::fixed << std::setprecision(1)
                << (w64->occupancy_ratio * 100.0f) << "% (w64) -> "
                << (w32->occupancy_ratio * 100.0f) << "% (w32) ["
                << (occ_diff > 0 ? "+" : "") << std::setprecision(1)
                << (occ_diff * 100.0f) << "%]\n";
    } else {
      std::cout << "  occupancy:   " << std::fixed << std::setprecision(1)
                << (w64->occupancy_ratio * 100.0f) << "% (same)\n";
    }

    // Total active waves
    if (w32->total_active_waves != w64->total_active_waves) {
      std::cout << "  total waves: " << w64->total_active_waves << " (w64) -> "
                << w32->total_active_waves << " (w32)\n";
    }

    // Limiting factor change
    if (w32->wave_limiting_factor != w64->wave_limiting_factor) {
      std::cout << "  wave limit:  " << w64->wave_limiting_factor << " (w64) -> "
                << w32->wave_limiting_factor << " (w32)\n";
    }
    if (w32->block_limiting_factor != w64->block_limiting_factor) {
      std::cout << "  block limit: " << w64->block_limiting_factor << " (w64) -> "
                << w32->block_limiting_factor << " (w32)\n";
    }
    std::cout << "\n";
  }
}

// ---------------------------------------------------------------------------
// Output: JSON
// ---------------------------------------------------------------------------

void PrintJsonReport(const std::vector<ComparisonRow>& rows,
                     const std::vector<KernelProfile>& profiles) {
  std::cout << "{\n  \"comparisons\": [\n";
  bool first_kernel = true;
  for (const auto& profile : profiles) {
    if (!first_kernel) std::cout << ",\n";
    first_kernel = false;
    std::cout << "    {\n";
    std::cout << "      \"kernel\": \"" << profile.name << "\",\n";
    std::cout << "      \"description\": \"" << profile.description << "\",\n";
    std::cout << "      \"resource_usage\": {\n";
    std::cout << "        \"vgpr_count\": " << profile.usage.vgpr_count << ",\n";
    std::cout << "        \"sgpr_count\": " << profile.usage.sgpr_count << ",\n";
    std::cout << "        \"agpr_count\": " << profile.usage.agpr_count << ",\n";
    std::cout << "        \"shared_memory_bytes\": " << profile.usage.shared_memory_bytes << ",\n";
    std::cout << "        \"block_size\": " << profile.usage.block_size << ",\n";
    std::cout << "        \"uses_barrier\": " << (profile.usage.uses_barrier ? "true" : "false") << "\n";
    std::cout << "      },\n";
    std::cout << "      \"arch_results\": [\n";
    bool first_arch = true;
    for (const auto& row : rows) {
      if (row.kernel != profile.name) continue;
      if (!first_arch) std::cout << ",\n";
      first_arch = false;
      std::cout << "        {\n";
      std::cout << "          \"arch\": \"" << row.arch_label << "\",\n";
      std::cout << "          \"wave_size\": " << row.wave_size << ",\n";
      std::cout << "          \"waves_per_block\": " << row.waves_per_block << ",\n";
      std::cout << "          \"max_waves_per_peu\": " << row.max_waves_per_peu << ",\n";
      std::cout << "          \"max_blocks_per_ap\": " << row.max_blocks_per_ap << ",\n";
      std::cout << "          \"active_waves_per_peu\": " << row.active_waves_per_peu << ",\n";
      std::cout << "          \"active_blocks_per_ap\": " << row.active_blocks_per_ap << ",\n";
      std::cout << "          \"occupancy_ratio\": " << row.occupancy_ratio << ",\n";
      std::cout << "          \"wave_limiting_factor\": \"" << row.wave_limiting_factor << "\",\n";
      std::cout << "          \"block_limiting_factor\": \"" << row.block_limiting_factor << "\",\n";
      std::cout << "          \"total_peu\": " << row.total_peu << ",\n";
      std::cout << "          \"total_active_waves\": " << row.total_active_waves << "\n";
      std::cout << "        }";
    }
    std::cout << "\n      ]\n";
    std::cout << "    }";
  }
  std::cout << "\n  ]\n}\n";
}

}  // namespace

int main(int argc, char* argv[]) {
  bool json_output = false;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--json") json_output = true;
  }

  auto profiles = MakeKernelProfiles();
  auto arch_entries = MakeArchEntries();

  // Load all arch specs
  struct LoadedArch {
    ArchEntry entry;
    std::shared_ptr<const gm::GpuArchSpec> spec;
  };
  std::vector<LoadedArch> archs;
  for (const auto& entry : arch_entries) {
    std::shared_ptr<const gm::GpuArchSpec> spec;
    if (entry.from_file) {
      spec = gm::LoadArchConfig(entry.config);
    } else {
      spec = gm::ArchRegistry::Get(entry.config);
    }
    if (!spec) {
      std::cerr << "Failed to load arch: " << entry.config << "\n";
      return 1;
    }
    archs.push_back({entry, spec});
  }

  // Run all comparisons
  std::vector<ComparisonRow> rows;
  for (const auto& profile : profiles) {
    for (const auto& arch : archs) {
      rows.push_back(RunComparison(*arch.spec, arch.entry.label, profile));
    }
  }

  // Output
  if (json_output) {
    PrintJsonReport(rows, profiles);
  } else {
    PrintTextReport(rows, profiles);
  }

  return 0;
}
