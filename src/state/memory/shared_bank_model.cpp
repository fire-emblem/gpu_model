#include "state/memory/shared_bank_model.h"

#include <algorithm>
#include <vector>

namespace gpu_model {

uint64_t SharedBankModel::ConflictPenalty(const MemoryRequest& request) const {
  if (!spec_.enabled || spec_.bank_count == 0 || spec_.bank_width_bytes == 0) {
    return 0;
  }

  // TODO: dual-pump — GCN LDS serves 2 accesses per bank per cycle.
  // Penalty should be (max_count - 1) / pump_factor, not (max_count - 1).
  // Current model is ~2x pessimistic. Add dual_pump_factor to spec.

  // TODO: multi-word — when lane.bytes > bank_width_bytes, the access spans
  // multiple banks. Count all touched banks per lane, not just the first word.

  // TODO: store separation — store bank conflicts are less impactful than
  // load conflicts on real hardware (write masking merges stores to same
  // bank). Apply a store_conflict_divisor or skip penalty for stores.

  std::vector<uint32_t> counts(spec_.bank_count, 0);
  for (const auto& lane : request.lanes) {
    if (!lane.active) {
      continue;
    }
    const uint32_t bank =
        static_cast<uint32_t>((lane.addr / spec_.bank_width_bytes) % spec_.bank_count);
    ++counts[bank];
  }

  const auto max_it = std::max_element(counts.begin(), counts.end());
  if (max_it == counts.end() || *max_it == 0) {
    return 0;
  }
  return static_cast<uint64_t>(*max_it - 1);
}

}  // namespace gpu_model
