// Shared helpers for pure-C++ examples (14-21). Eliminates copy-paste.
#pragma once
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>
#include "execution/stats/program_cycle_stats.h"
namespace gpu_model::example {
inline std::string DominantStall(const ProgramCycleStats& s) {
  const std::pair<uint64_t, const char*> vals[] = {
      {s.stall_waitcnt, "waitcnt"}, {s.stall_barrier, "barrier"},
      {s.stall_resource, "resource"}, {s.stall_dependency, "dependency"},
      {s.stall_switch_away, "switch_away"},
  };
  const auto* best = &vals[0];
  for (const auto& v : vals) if (v.first > best->first) best = &v;
  return best->first ? best->second : "none";
}
inline std::string Fmt(double v, int prec = 3) {
  std::ostringstream os; os << std::fixed << std::setprecision(prec) << v; return os.str();
}
inline std::filesystem::path ResolveOutputDir() {
  if (const char* e = std::getenv("GPU_MODEL_EXAMPLE_OUT_DIR"); e && e[0]) return e;
  return std::filesystem::current_path();
}
inline double SafeDiv(uint64_t num, uint64_t den) {
  return den ? static_cast<double>(num) / den : 0.0;
}
}  // namespace gpu_model::example
