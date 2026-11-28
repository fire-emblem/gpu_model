#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <span>
#include <vector>

#include "gpu_arch/memory/memory_pool.h"

namespace gpu_model {

class MemorySystem {
 public:
  MemorySystem() = default;
  MemorySystem(MemorySystem&& other) noexcept;
  MemorySystem& operator=(MemorySystem&& other) noexcept;
  MemorySystem(const MemorySystem&) = delete;
  MemorySystem& operator=(const MemorySystem&) = delete;

  uint64_t Allocate(MemoryPoolKind pool, size_t bytes);
  void EnsureSize(MemoryPoolKind pool, size_t bytes);
  void Write(MemoryPoolKind pool, uint64_t addr, std::span<const std::byte> data);
  void Read(MemoryPoolKind pool, uint64_t addr, std::span<std::byte> data) const;
  size_t pool_memory_size(MemoryPoolKind pool) const;
  bool HasRange(MemoryPoolKind pool, uint64_t addr, size_t bytes) const;

  uint64_t AllocateGlobal(size_t bytes);
  void EnsureGlobalSize(size_t bytes);
  void WriteGlobal(uint64_t addr, std::span<const std::byte> data);
  void ReadGlobal(uint64_t addr, std::span<std::byte> data) const;
  bool HasGlobalRange(uint64_t addr, size_t bytes) const;

  /// Maps a host buffer into the device address space. Kernel accesses at
  /// [address, address + size) read/write the host buffer directly (SVM /
  /// pinned-host semantics). Mapped ranges take precedence over pool memory.
  void MapHostRange(uint64_t address, void* host, size_t size);
  void UnmapHostRange(uint64_t address);
  bool HasMappedRange(uint64_t addr, size_t bytes) const;
  bool ReadMapped(uint64_t addr, std::span<std::byte> data) const;
  bool WriteMapped(uint64_t addr, std::span<const std::byte> data);

  size_t global_memory_size() const { return pool_memory_size(MemoryPoolKind::Global); }

  /// Serializes memory operations. Block-parallel execution (functional mt)
  /// takes this lock around read-modify-write sequences (atomics); every
  /// MemorySystem accessor also locks it recursively for thread safety.
  std::recursive_mutex& mutex() const { return mutex_; }

  template <typename T>
  void StoreValue(MemoryPoolKind pool, uint64_t addr, const T& value) {
    std::array<std::byte, sizeof(T)> bytes{};
    std::memcpy(bytes.data(), &value, sizeof(T));
    Write(pool, addr, std::span<const std::byte>(bytes.data(), bytes.size()));
  }

  template <typename T>
  T LoadValue(MemoryPoolKind pool, uint64_t addr) const {
    std::array<std::byte, sizeof(T)> bytes{};
    Read(pool, addr, std::span<std::byte>(bytes.data(), bytes.size()));
    T value{};
    std::memcpy(&value, bytes.data(), sizeof(T));
    return value;
  }

  template <typename T>
  void StoreGlobalValue(uint64_t addr, const T& value) {
    std::array<std::byte, sizeof(T)> bytes{};
    std::memcpy(bytes.data(), &value, sizeof(T));
    WriteGlobal(addr, std::span<const std::byte>(bytes.data(), bytes.size()));
  }

  template <typename T>
  T LoadGlobalValue(uint64_t addr) const {
    std::array<std::byte, sizeof(T)> bytes{};
    ReadGlobal(addr, std::span<std::byte>(bytes.data(), bytes.size()));
    T value{};
    std::memcpy(&value, bytes.data(), sizeof(T));
    return value;
  }

 private:
  static constexpr size_t kPoolCount = 8;
  struct MappedRange {
    uint64_t address = 0;
    std::byte* host = nullptr;
    size_t size = 0;
  };
  std::array<std::vector<std::byte>, kPoolCount> pool_memory_{};
  std::vector<MappedRange> mapped_ranges_;
  mutable std::recursive_mutex mutex_;
};

}  // namespace gpu_model
