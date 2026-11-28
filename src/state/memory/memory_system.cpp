#include "state/memory/memory_system.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace gpu_model {

MemorySystem::MemorySystem(MemorySystem&& other) noexcept {
  std::lock_guard<std::recursive_mutex> lock(other.mutex_);
  pool_memory_ = std::move(other.pool_memory_);
  mapped_ranges_ = std::move(other.mapped_ranges_);
}

MemorySystem& MemorySystem::operator=(MemorySystem&& other) noexcept {
  if (this != &other) {
    std::scoped_lock lock(mutex_, other.mutex_);
    pool_memory_ = std::move(other.pool_memory_);
    mapped_ranges_ = std::move(other.mapped_ranges_);
  }
  return *this;
}

namespace {

constexpr uint64_t kPoolTagMask = 0xF000000000000000ull;
constexpr uint64_t kPoolOffsetMask = ~kPoolTagMask;

size_t PoolIndex(MemoryPoolKind pool) {
  return static_cast<size_t>(pool);
}

uint64_t PoolBase(MemoryPoolKind pool) {
  return MemoryPoolBase(pool);
}

const char* PoolName(MemoryPoolKind pool) {
  switch (pool) {
    case MemoryPoolKind::Global:
      return "global";
    case MemoryPoolKind::Constant:
      return "constant";
    case MemoryPoolKind::Shared:
      return "shared";
    case MemoryPoolKind::Private:
      return "private";
    case MemoryPoolKind::Managed:
      return "managed";
    case MemoryPoolKind::Kernarg:
      return "kernarg";
    case MemoryPoolKind::Code:
      return "code";
    case MemoryPoolKind::RawData:
      return "raw_data";
  }
  return "unknown";
}

uint64_t PoolOffset(MemoryPoolKind pool, uint64_t addr) {
  if ((addr & kPoolTagMask) != PoolBase(pool)) {
    throw std::out_of_range(std::string(PoolName(pool)) + " memory address below pool base");
  }
  return addr & kPoolOffsetMask;
}

bool IsPoolAddress(MemoryPoolKind pool, uint64_t addr) {
  return (addr & kPoolTagMask) == PoolBase(pool);
}

}  // namespace

uint64_t MemorySystem::Allocate(MemoryPoolKind pool, size_t bytes) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto& storage = pool_memory_[PoolIndex(pool)];
  const uint64_t addr = PoolBase(pool) + storage.size();
  storage.resize(storage.size() + bytes, std::byte{0});
  return addr;
}

void MemorySystem::EnsureSize(MemoryPoolKind pool, size_t bytes) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto& storage = pool_memory_[PoolIndex(pool)];
  if (storage.size() < bytes) {
    storage.resize(bytes, std::byte{0});
  }
}

void MemorySystem::Write(MemoryPoolKind pool, uint64_t addr, std::span<const std::byte> data) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto& storage = pool_memory_[PoolIndex(pool)];
  const uint64_t offset = PoolOffset(pool, addr);
  const size_t end = static_cast<size_t>(offset) + data.size();
  EnsureSize(pool, end);
  std::copy(data.begin(), data.end(), storage.begin() + static_cast<size_t>(offset));
}

void MemorySystem::Read(MemoryPoolKind pool, uint64_t addr, std::span<std::byte> data) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto& storage = pool_memory_[PoolIndex(pool)];
  const uint64_t offset = PoolOffset(pool, addr);
  const size_t end = static_cast<size_t>(offset) + data.size();
  if (end > storage.size()) {
    throw std::out_of_range(std::string(PoolName(pool)) + " memory read out of range");
  }
  std::copy(storage.begin() + static_cast<size_t>(offset),
            storage.begin() + end, data.begin());
}

size_t MemorySystem::pool_memory_size(MemoryPoolKind pool) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return pool_memory_[PoolIndex(pool)].size();
}

void MemorySystem::MapHostRange(uint64_t address, void* host, size_t size) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (size == 0) {
    return;
  }
  UnmapHostRange(address);
  mapped_ranges_.push_back(MappedRange{address,
                                       static_cast<std::byte*>(host), size});
}

void MemorySystem::UnmapHostRange(uint64_t address) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  mapped_ranges_.erase(
      std::remove_if(mapped_ranges_.begin(), mapped_ranges_.end(),
                     [address](const MappedRange& range) {
                       return range.address == address;
                     }),
      mapped_ranges_.end());
}

bool MemorySystem::HasMappedRange(uint64_t addr, size_t bytes) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  for (const MappedRange& range : mapped_ranges_) {
    if (addr >= range.address && addr + bytes <= range.address + range.size) {
      return true;
    }
  }
  return false;
}

bool MemorySystem::ReadMapped(uint64_t addr, std::span<std::byte> data) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  for (const MappedRange& range : mapped_ranges_) {
    if (addr >= range.address && addr + data.size() <= range.address + range.size) {
      std::memcpy(data.data(), range.host + (addr - range.address), data.size());
      return true;
    }
  }
  return false;
}

bool MemorySystem::WriteMapped(uint64_t addr,
                               std::span<const std::byte> data) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  for (const MappedRange& range : mapped_ranges_) {
    if (addr >= range.address && addr + data.size() <= range.address + range.size) {
      std::memcpy(range.host + (addr - range.address), data.data(), data.size());
      return true;
    }
  }
  return false;
}

bool MemorySystem::HasRange(MemoryPoolKind pool, uint64_t addr, size_t bytes) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto& storage = pool_memory_[PoolIndex(pool)];
  if (!IsPoolAddress(pool, addr)) {
    return false;
  }
  const uint64_t offset = PoolOffset(pool, addr);
  const size_t end = static_cast<size_t>(offset) + bytes;
  return end <= storage.size();
}

uint64_t MemorySystem::AllocateGlobal(size_t bytes) {
  return Allocate(MemoryPoolKind::Global, bytes);
}

void MemorySystem::EnsureGlobalSize(size_t bytes) {
  EnsureSize(MemoryPoolKind::Global, bytes);
}

void MemorySystem::WriteGlobal(uint64_t addr, std::span<const std::byte> data) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (WriteMapped(addr, data)) {
    return;
  }
  for (const auto pool : {MemoryPoolKind::Constant, MemoryPoolKind::Shared, MemoryPoolKind::Private,
                          MemoryPoolKind::Managed, MemoryPoolKind::Kernarg, MemoryPoolKind::Code,
                          MemoryPoolKind::RawData}) {
    if (IsPoolAddress(pool, addr)) {
      Write(pool, addr, data);
      return;
    }
  }
  Write(MemoryPoolKind::Global, addr, data);
}

void MemorySystem::ReadGlobal(uint64_t addr, std::span<std::byte> data) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (ReadMapped(addr, data)) {
    return;
  }
  for (const auto pool : {MemoryPoolKind::Constant, MemoryPoolKind::Shared, MemoryPoolKind::Private,
                          MemoryPoolKind::Managed, MemoryPoolKind::Kernarg, MemoryPoolKind::Code,
                          MemoryPoolKind::RawData}) {
    if (IsPoolAddress(pool, addr)) {
      Read(pool, addr, data);
      return;
    }
  }
  Read(MemoryPoolKind::Global, addr, data);
}

bool MemorySystem::HasGlobalRange(uint64_t addr, size_t bytes) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (HasMappedRange(addr, bytes)) {
    return true;
  }
  for (const auto pool : {MemoryPoolKind::Constant, MemoryPoolKind::Shared, MemoryPoolKind::Private,
                          MemoryPoolKind::Managed, MemoryPoolKind::Kernarg, MemoryPoolKind::Code,
                          MemoryPoolKind::RawData}) {
    if (HasRange(pool, addr, bytes)) {
      return true;
    }
  }
  return HasRange(MemoryPoolKind::Global, addr, bytes);
}

}  // namespace gpu_model
