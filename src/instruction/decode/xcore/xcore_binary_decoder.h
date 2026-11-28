#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "instruction/decode/xcore/xcore_decoded_instruction.h"

namespace gpu_model::xcore {

class BinaryDecoder {
 public:
  /// Decodes a code image. `skip_zero_padding` treats zero words as alignment
  /// padding rather than a terminator; module-wide .text needs this to reach
  /// functions after inter-function gaps.
  std::vector<DecodedInstruction> Decode(std::span<const std::byte> text,
                                         bool skip_zero_padding = false) const;
};

}  // namespace gpu_model::xcore
