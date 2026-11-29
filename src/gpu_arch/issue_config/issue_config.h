#pragma once

#include <cstdint>
#include <string_view>

namespace gpu_model {

/// Issue classes follow the xcore instruction families (VALU/MTE, SALU,
/// GVM, BSM, MMA, transcendental, control).
enum class ArchitecturalIssueType {
  Branch,
  Scalar,
  VectorAlu,
  VectorMemory,
  SharedMemory,
  Sfu,
  Mma,
  Special,
};

enum class EligibleWaveSelectionPolicy {
  RoundRobin,
  OldestFirst,
};

struct ArchitecturalIssueLimits {
  uint32_t branch = 1;
  uint32_t scalar = 1;
  uint32_t vector_alu = 1;
  uint32_t vector_memory = 1;
  uint32_t shared_memory = 1;
  uint32_t sfu = 1;
  uint32_t mma = 1;
  uint32_t special = 1;
};

struct ArchitecturalIssuePolicy {
  ArchitecturalIssueLimits type_limits{};
};

std::string_view ToString(ArchitecturalIssueType type);
std::string_view ToString(EligibleWaveSelectionPolicy policy);
ArchitecturalIssueLimits DefaultArchitecturalIssueLimits();
ArchitecturalIssuePolicy ArchitecturalIssuePolicyFromLimits(const ArchitecturalIssueLimits& limits);
ArchitecturalIssuePolicy DefaultArchitecturalIssuePolicy();

}  // namespace gpu_model
