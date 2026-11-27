#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "instruction/decode/xcore/xcore_decoded_instruction.h"

namespace gpu_model::xcore {

class BinaryDecoder {
 public:
  std::vector<DecodedInstruction> Decode(std::span<const std::byte> text) const;
};

}  // namespace gpu_model::xcore
