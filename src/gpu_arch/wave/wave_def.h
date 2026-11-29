#pragma once

#include <cstdint>

namespace gpu_model {

/// Maximum wave size supported by data structures (capacity).
/// GCN/CDNA uses 64; RDNA (GFX10+) uses 32 natively.
/// Data structures (MTREGFile, WaveContext exec/cmask, etc.) are sized to this
/// capacity. The actual active wave size comes from GpuArchSpec::wave_size.
inline constexpr uint32_t kMaxWaveSize = 64;

/// Default wave size for backward compatibility (GCN/CDNA wave64).
inline constexpr uint32_t kDefaultWaveSize = 64;

/// Legacy alias — prefer kMaxWaveSize in new code.
inline constexpr uint32_t kWaveSize = kMaxWaveSize;

/// Returns the number of active lanes in a wave.
/// This is a pure function of wave structure, not execution logic.
inline uint32_t LaneCount(uint32_t thread_count,
                          uint32_t wave_size = kDefaultWaveSize) {
  return thread_count < wave_size ? thread_count : wave_size;
}

enum class WaveStatus {
  Active,
  Exited,
  Stalled,
};

enum class WaveRunState {
  Runnable,
  Waiting,
  Completed,
};

enum class WaveWaitReason {
  None,
  BlockBarrier,
  PendingGlobalMemory,
  PendingSharedMemory,
  PendingPrivateMemory,
  PendingScalarBufferMemory,
};

}  // namespace gpu_model
