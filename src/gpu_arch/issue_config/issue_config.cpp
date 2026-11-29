#include "gpu_arch/issue_config/issue_config.h"

namespace gpu_model {

std::string_view ToString(ArchitecturalIssueType type) {
  switch (type) {
    case ArchitecturalIssueType::Branch:
      return "branch";
    case ArchitecturalIssueType::Scalar:
      return "scalar";
    case ArchitecturalIssueType::VectorAlu:
      return "vector_alu";
    case ArchitecturalIssueType::VectorMemory:
      return "vector_memory";
    case ArchitecturalIssueType::SharedMemory:
      return "shared_memory";
    case ArchitecturalIssueType::Sfu:
      return "sfu";
    case ArchitecturalIssueType::Mma:
      return "mma";
    case ArchitecturalIssueType::Special:
      return "special";
  }
  return "unknown";
}

std::string_view ToString(EligibleWaveSelectionPolicy policy) {
  switch (policy) {
    case EligibleWaveSelectionPolicy::RoundRobin:
      return "round_robin";
    case EligibleWaveSelectionPolicy::OldestFirst:
      return "oldest_first";
  }
  return "unknown";
}

ArchitecturalIssueLimits DefaultArchitecturalIssueLimits() {
  return ArchitecturalIssueLimits{};
}

ArchitecturalIssuePolicy ArchitecturalIssuePolicyFromLimits(const ArchitecturalIssueLimits& limits) {
  return ArchitecturalIssuePolicy{.type_limits = limits};
}

ArchitecturalIssuePolicy DefaultArchitecturalIssuePolicy() {
  return ArchitecturalIssuePolicyFromLimits(DefaultArchitecturalIssueLimits());
}

}  // namespace gpu_model
