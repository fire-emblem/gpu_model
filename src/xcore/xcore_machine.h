#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace gpu_model {

class MemorySystem;

namespace xcore {

struct LaunchConfig {
  uint32_t grid_dim_x = 1;
  uint32_t block_dim_x = 1;
  uint32_t shared_memory_bytes = 0;
};

struct KernelAddresses {
  uint64_t dispatch = 0;
  uint64_t kernarg = 0;
};

struct MachineResult {
  bool ok = true;
  std::string error;
  uint64_t instructions_executed = 0;
};

/// Functional MAP500 kernel executor for the xcore1000 subset.
///
/// The machine implements the native xcore::Opcode decode path and a wave
/// execution model with s/r/xmsk state. It is the seed of the xcore-only
/// execution backend and currently supports the vecadd instruction subset.
class Machine {
 public:
  MachineResult Run(std::span<const std::byte> text,
                    const LaunchConfig& launch,
                    const KernelAddresses& addresses,
                    MemorySystem& memory) const;
};

}  // namespace xcore
}  // namespace gpu_model
