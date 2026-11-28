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
  uint32_t grid_dim_y = 1;
  uint32_t grid_dim_z = 1;
  uint32_t block_dim_x = 1;
  uint32_t block_dim_y = 1;
  uint32_t block_dim_z = 1;
  uint32_t shared_memory_bytes = 0;
  uint32_t private_segment_bytes = 0;
  /// STReg setup ABI from the kernel descriptor.
  uint32_t user_streg_count = 0;
  uint32_t enable_setup_of_stregs = 0;
  bool wgid_x_en = false;
  bool wgid_y_en = false;
  bool wgid_z_en = false;
};

struct KernelAddresses {
  uint64_t dispatch = 0;
  uint64_t kernarg = 0;
  /// Model address of the kernel's first instruction; get_pc returns
  /// addresses in this coordinate space (used for PC-relative data).
  uint64_t code_address = 0;
};

/// Execution strategy for the machine.
struct RunOptions {
  /// > 1 runs independent blocks on the shared worker pool (functional mt);
  /// 1 keeps the serial block loop (functional st).
  uint32_t worker_threads = 1;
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
                    MemorySystem& memory,
                    RunOptions options = {}) const;
};

}  // namespace xcore
}  // namespace gpu_model
