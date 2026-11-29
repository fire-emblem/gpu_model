#include "xcore/xcore_machine.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <future>
#include <mutex>
#include <bit>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "debug/trace/event_factory.h"
#include "debug/trace/sink.h"
#include "execution/internal/worker_pool.h"
#include "instruction/decode/xcore/xcore_binary_decoder.h"
#include "state/memory/memory_system.h"
#include "utils/math/float_convert.h"

namespace gpu_model::xcore {

namespace {

constexpr uint32_t kMaxStepsPerWave = 1u << 20;

/// Instruction classes used by the cycle model for issue cadence and limits.
enum class IssueClass : uint8_t {
  Branch = 0,
  Scalar = 1,
  VectorAlu = 2,
  VectorMemory = 3,
  SharedMemory = 4,
  Special = 5,
  Sfu = 6,
  Mma = 7,
};

constexpr size_t kIssueClassCount = 8;

struct InstructionTiming {
  IssueClass issue_class = IssueClass::VectorAlu;
  /// Minimum gap before the same wave may issue again.
  uint64_t issue_cycles = 1;
  /// Cycles from issue until destination registers are readable; 0 means the
  /// instruction produces no tracked register result.
  uint64_t result_latency = 0;
};

/// Per-wave register scoreboard: the model cycle at which each register's
/// pending write becomes readable. Functional semantics are unchanged; only
/// issue eligibility uses these times.
struct WaveScoreboard {
  std::array<uint64_t, 128> scalar_ready{};
  std::array<uint64_t, 256> vector_ready{};
};

template <typename Fn>
void ForEachRegister(const DecodedOperand& operand, Fn&& fn) {
  const uint32_t count = std::max<uint32_t>(1, operand.register_count);
  switch (operand.kind) {
    case DecodedOperandKind::VectorReg:
      for (uint32_t index = 0; index < count; ++index) {
        fn(true, operand.index + index);
      }
      break;
    case DecodedOperandKind::ScalarReg:
      for (uint32_t index = 0; index < count; ++index) {
        fn(false, operand.index + index);
      }
      break;
    default:
      break;
  }
}

/// Classifies operands as sources/destinations. Memory operations use a
/// synthesized operand layout, so their roles come from the memory kind and
/// the atomic return flag; other instructions use the golden metadata roles
/// when the decoded list aligns with it.
template <typename SourceFn, typename DestFn>
void ForEachOperandAccess(const DecodedInstruction& instruction,
                          SourceFn&& on_source, DestFn&& on_dest) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  const auto& operands = instruction.operands;
  const bool has_dest =
      !operands.empty() &&
      (operands[0].kind == DecodedOperandKind::VectorReg ||
       operands[0].kind == DecodedOperandKind::ScalarReg ||
       operands[0].kind == DecodedOperandKind::MaskReg);
  if (info.is_memory) {
    const bool load = info.memory_kind == "Load";
    const bool atomic_returns =
        info.is_atomic &&
        (instruction.encoding_id == 11 ? info.atomic_return
                                       : instruction.atomic_returns);
    const size_t first_source = (load || atomic_returns) ? 1u : 0u;
    if (load || atomic_returns) {
      if (has_dest) {
        on_dest(operands[0]);
      }
    }
    for (size_t index = first_source; index < operands.size(); ++index) {
      on_source(operands[index]);
    }
    return;
  }
  if (info.operands.size() == operands.size()) {
    for (size_t index = 0; index < operands.size(); ++index) {
      switch (info.operands[index].role) {
        case XcoreOperandRole::Dest:
          on_dest(operands[index]);
          break;
        case XcoreOperandRole::Source:
        case XcoreOperandRole::Constant:
          on_source(operands[index]);
          break;
      }
    }
    return;
  }
  if (has_dest) {
    on_dest(operands[0]);
  }
  for (size_t index = has_dest ? 1u : 0u; index < operands.size(); ++index) {
    on_source(operands[index]);
  }
}

/// FMAC reads its destination as the accumulator.
bool ReadsDestination(const DecodedInstruction& instruction) {
  return instruction.opcode == Opcode::FMAC_F32 ||
         instruction.mnemonic.find("FMAC") != std::string_view::npos;
}

uint64_t SourceReadyCycle(const DecodedInstruction& instruction,
                          const WaveScoreboard& scoreboard) {
  uint64_t ready = 0;
  const auto include = [&](const DecodedOperand& operand) {
    ForEachRegister(operand, [&](bool vector, uint32_t index) {
      if (vector) {
        if (index < scoreboard.vector_ready.size()) {
          ready = std::max(ready, scoreboard.vector_ready[index]);
        }
      } else if (index < scoreboard.scalar_ready.size()) {
        ready = std::max(ready, scoreboard.scalar_ready[index]);
      }
    });
  };
  ForEachOperandAccess(instruction, include, [](const DecodedOperand&) {});
  if (ReadsDestination(instruction)) {
    ForEachOperandAccess(instruction, [](const DecodedOperand&) {}, include);
  }
  return ready;
}

void MarkDestReady(const DecodedInstruction& instruction, uint64_t ready_at,
                   WaveScoreboard& scoreboard) {
  ForEachOperandAccess(instruction, [](const DecodedOperand&) {},
                       [&](const DecodedOperand& operand) {
                         ForEachRegister(operand, [&](bool vector, uint32_t index) {
                           if (vector) {
                             if (index < scoreboard.vector_ready.size()) {
                               scoreboard.vector_ready[index] = ready_at;
                             }
                           } else if (index < scoreboard.scalar_ready.size()) {
                             scoreboard.scalar_ready[index] = ready_at;
                           }
                         });
                       });
}

bool IsHeavyVectorOperation(const XcoreOpcodeInfoDef& info) {
  const std::string_view op = info.operation;
  if (op == "Fma" || op == "Mul" || op == "Mad" || op == "MulHigh") {
    return true;
  }
  if (info.opcode_class == XcoreOpcodeClass::Division ||
      info.opcode_class == XcoreOpcodeClass::UnaryMath ||
      info.opcode_class == XcoreOpcodeClass::Conversion ||
      info.opcode_class == XcoreOpcodeClass::Rounding ||
      info.is_tensor) {
    return true;
  }
  constexpr uint32_t kFloatMask =
      static_cast<uint32_t>(XcoreDataTypeMask::F16) |
      static_cast<uint32_t>(XcoreDataTypeMask::F32) |
      static_cast<uint32_t>(XcoreDataTypeMask::F64) |
      static_cast<uint32_t>(XcoreDataTypeMask::BF16);
  const bool is_float =
      (static_cast<uint32_t>(info.data_type_mask) & kFloatMask) != 0;
  if (info.opcode_class == XcoreOpcodeClass::Arithmetic && is_float) {
    return true;
  }
  return false;
}

InstructionTiming ResolveInstructionTiming(const DecodedInstruction& instruction,
                                           const CycleTiming& timing) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  InstructionTiming result;
  auto clamp_issue = [](uint64_t cycles) {
    return std::max<uint64_t>(1, cycles);
  };
  if (instruction.encoding_id == 4) {
    result.issue_class = IssueClass::Scalar;
    result.issue_cycles = clamp_issue(timing.scalar_memory_issue_cycles);
    if (info.memory_kind == "Load") {
      result.result_latency = timing.scalar_load_latency;
    }
    return result;
  }
  if (instruction.encoding_id == 11) {
    result.issue_class = IssueClass::SharedMemory;
    result.issue_cycles = clamp_issue(timing.shared_memory_issue_cycles);
    if (info.memory_kind == "Load" ||
        (info.is_atomic && info.atomic_return)) {
      result.result_latency = timing.shared_memory_latency;
    }
    return result;
  }
  if (instruction.encoding_id == 12) {
    result.issue_class = IssueClass::VectorMemory;
    result.issue_cycles = clamp_issue(timing.vector_memory_issue_cycles);
    const bool atomic_returns =
        info.is_atomic && instruction.atomic_returns;
    if (info.memory_kind == "Load" || atomic_returns) {
      result.result_latency = timing.global_memory_latency;
    }
    return result;
  }
  if (info.is_branch || info.opcode_class == XcoreOpcodeClass::Branch ||
      info.opcode_class == XcoreOpcodeClass::Call) {
    result.issue_class = IssueClass::Branch;
    result.issue_cycles = clamp_issue(timing.branch_issue_cycles);
    result.result_latency = timing.branch_result_latency;
    return result;
  }
  if (info.opcode_class == XcoreOpcodeClass::Special ||
      info.opcode_class == XcoreOpcodeClass::Control ||
      info.opcode_class == XcoreOpcodeClass::Barrier ||
      info.opcode_class == XcoreOpcodeClass::Arrive ||
      info.opcode_class == XcoreOpcodeClass::Timer ||
      info.opcode_class == XcoreOpcodeClass::CacheControl) {
    result.issue_class = IssueClass::Special;
    result.issue_cycles = clamp_issue(timing.special_issue_cycles);
    result.result_latency = timing.special_result_latency;
    return result;
  }
  if (info.opcode_class == XcoreOpcodeClass::Mma) {
    result.issue_class = IssueClass::Mma;
    uint64_t issue = timing.mma_f32_issue_cycles;
    const std::string_view input = info.mma_input_type;
    if (input == "I8" || input == "U8" || input == "F8" || input == "BF8") {
      issue = timing.mma_i8_issue_cycles;
    } else if (input == "F16" || input == "BF16") {
      issue = timing.mma_f16_issue_cycles;
    } else if (input == "TF32") {
      issue = timing.mma_tf32_issue_cycles;
    } else if (input == "F64" || input == "TF64") {
      issue = timing.mma_f64_issue_cycles;
    }
    result.issue_cycles = clamp_issue(issue);
    // The dependent accumulator is reusable at the issue cadence (C500
    // serial-chain sweeps show no extra accumulator latency).
    result.result_latency = result.issue_cycles;
    return result;
  }
  if (info.opcode_class == XcoreOpcodeClass::UnaryMath ||
      info.opcode_class == XcoreOpcodeClass::Division) {
    result.issue_class = IssueClass::Sfu;
    result.issue_cycles = clamp_issue(timing.sfu_issue_cycles);
    result.result_latency = timing.sfu_result_latency;
    return result;
  }
  const bool scalar_destination =
      !instruction.operands.empty() &&
      instruction.operands[0].kind == DecodedOperandKind::ScalarReg;
  result.issue_class =
      scalar_destination ? IssueClass::Scalar : IssueClass::VectorAlu;
  const bool heavy_vector = !scalar_destination && IsHeavyVectorOperation(info);
  if (scalar_destination) {
    result.issue_cycles = clamp_issue(timing.scalar_alu_issue_cycles);
    result.result_latency = timing.scalar_alu_result_latency;
  } else if (heavy_vector) {
    result.issue_cycles = clamp_issue(timing.vector_alu_issue_cycles);
    result.result_latency = timing.vector_alu_result_latency;
  } else {
    result.issue_cycles = clamp_issue(timing.vector_simple_issue_cycles);
    result.result_latency = timing.vector_simple_result_latency;
  }
  return result;
}

uint32_t IssueLimitForClass(const CycleIssueLimits& limits, IssueClass cls) {
  uint32_t limit = 1;
  switch (cls) {
    case IssueClass::Branch:
      limit = limits.branch;
      break;
    case IssueClass::Scalar:
      limit = limits.scalar;
      break;
    case IssueClass::VectorAlu:
      limit = limits.vector_alu;
      break;
    case IssueClass::VectorMemory:
      limit = limits.vector_memory;
      break;
    case IssueClass::SharedMemory:
      limit = limits.shared_memory;
      break;
    case IssueClass::Special:
      limit = limits.special;
      break;
    case IssueClass::Sfu:
      limit = limits.sfu;
      break;
    case IssueClass::Mma:
      limit = limits.mma;
      break;
  }
  return std::max<uint32_t>(1, limit);
}

struct WaveState {
  std::array<uint64_t, 128> s{};
  std::array<std::array<uint64_t, 64>, 256> r{};
  std::bitset<64> xmsk;
  uint64_t smsk = 0;
  uint64_t cmsk = 0;
  uint32_t thread_count = 0;
  uint64_t pc = 0;
  /// Model address corresponding to pc 0 in the kernel text (get_pc base).
  uint64_t code_address = 0;
  /// Private-memory slice for this wave: first thread index and per-thread
  /// stride in bytes.
  uint32_t private_thread_base = 0;
  uint64_t private_stride = 0;
  bool exited = false;
  bool at_barrier = false;
};

/// Applies the ISA input modifiers: IEEE sign-bit ABS/NEG, ABS first.
uint64_t ApplyInputModifiers(uint64_t value, uint32_t bits,
                             const DecodedOperand& operand) {
  if (!operand.abs_modifier && !operand.neg_modifier) {
    return value;
  }
  const uint32_t width = bits == 0 ? 32 : bits;
  const uint64_t sign_bit =
      width >= 64 ? (1ull << 63u) : (1ull << (width - 1u));
  if (operand.abs_modifier) {
    value &= ~sign_bit;
  }
  if (operand.neg_modifier) {
    value ^= sign_bit;
  }
  return value;
}

uint64_t ReadLane(const DecodedOperand& operand, const WaveState& wave, uint32_t lane) {
  uint64_t value = 0;
  switch (operand.kind) {
    case DecodedOperandKind::ScalarReg:
      value = wave.s.at(operand.index);
      break;
    case DecodedOperandKind::VectorReg:
      value = wave.r.at(operand.index).at(lane);
      break;
    case DecodedOperandKind::Immediate:
      value = operand.value;
      break;
    case DecodedOperandKind::MaskReg:
      throw std::runtime_error("xcore machine: unsupported vector operand kind");
  }
  return ApplyInputModifiers(value, 32, operand);
}

uint64_t ReadScalar(const DecodedOperand& operand, const WaveState& wave) {
  uint64_t value = 0;
  switch (operand.kind) {
    case DecodedOperandKind::ScalarReg:
      value = wave.s.at(operand.index);
      break;
    case DecodedOperandKind::Immediate:
      value = operand.value;
      break;
    case DecodedOperandKind::VectorReg:
    case DecodedOperandKind::MaskReg:
      throw std::runtime_error("xcore machine: unsupported scalar operand kind");
  }
  return ApplyInputModifiers(value, 32, operand);
}

std::array<std::byte, 256> ReadPoolBytes(MemorySystem& memory,
                                         uint64_t address,
                                         uint32_t bytes) {
  if (bytes == 0 || bytes > 256) {
    throw std::runtime_error("xcore machine: unsupported LDU width");
  }
  std::array<std::byte, 256> buffer{};
  if (memory.HasMappedRange(address, bytes)) {
    memory.ReadMapped(address, std::span<std::byte>(buffer.data(), bytes));
    return buffer;
  }
  for (const auto pool : {MemoryPoolKind::Kernarg, MemoryPoolKind::Constant,
                          MemoryPoolKind::RawData, MemoryPoolKind::Managed,
                          MemoryPoolKind::Global, MemoryPoolKind::Code}) {
    if (!memory.HasRange(pool, address, bytes)) {
      continue;
    }
    memory.Read(pool, address, std::span<std::byte>(buffer.data(), bytes));
    return buffer;
  }
  throw std::runtime_error("xcore machine: LDU address 0x" +
                           std::to_string(address) + " (" +
                           std::to_string(bytes) + " bytes) is not mapped");
}

uint32_t ReadGlobalU32(MemorySystem& memory, uint64_t address) {
  std::array<std::byte, 4> bytes{};
  try {
    memory.ReadGlobal(address, std::span<std::byte>(bytes.data(), bytes.size()));
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(error.what()) + " address=0x" +
                             std::to_string(address));
  }
  uint32_t value = 0;
  std::memcpy(&value, bytes.data(), sizeof(value));
  return value;
}

void WriteGlobalU32(MemorySystem& memory, uint64_t address, uint32_t value) {
  std::array<std::byte, 4> bytes{};
  std::memcpy(bytes.data(), &value, sizeof(value));
  memory.WriteGlobal(address, std::span<const std::byte>(bytes.data(), bytes.size()));
}

bool HasFloatType(const XcoreOpcodeInfoDef& info) {
  const uint32_t mask = static_cast<uint32_t>(info.data_type_mask);
  return (mask & (static_cast<uint32_t>(XcoreDataTypeMask::F16) |
                  static_cast<uint32_t>(XcoreDataTypeMask::F32) |
                  static_cast<uint32_t>(XcoreDataTypeMask::F64) |
                  static_cast<uint32_t>(XcoreDataTypeMask::BF16))) != 0;
}

bool HasSignedType(const XcoreOpcodeInfoDef& info) {
  const uint32_t mask = static_cast<uint32_t>(info.data_type_mask);
  return (mask & (static_cast<uint32_t>(XcoreDataTypeMask::I8) |
                  static_cast<uint32_t>(XcoreDataTypeMask::I16) |
                  static_cast<uint32_t>(XcoreDataTypeMask::I24) |
                  static_cast<uint32_t>(XcoreDataTypeMask::I32) |
                  static_cast<uint32_t>(XcoreDataTypeMask::I64))) != 0;
}

bool HasBFloat16Type(const XcoreOpcodeInfoDef& info) {
  return (static_cast<uint32_t>(info.data_type_mask) &
          static_cast<uint32_t>(XcoreDataTypeMask::BF16)) != 0;
}

uint32_t ValueWidth(const XcoreOpcodeInfoDef& info) {
  if (info.element_width_bits != 0) {
    return info.element_width_bits;
  }
  if (info.width_bits != 0) {
    return info.width_bits;
  }
  return 32;
}

uint64_t WidthMask(uint32_t bits) {
  if (bits >= 64) {
    return ~0ull;
  }
  return (1ull << bits) - 1ull;
}

struct ExecutedBlock {
  uint64_t executed = 0;
  MachineCounters counters;
};

void CountExecutedInstruction(const DecodedInstruction& instruction,
                              MachineCounters& counters) {
  if (instruction.opcode == Opcode::BARRIER) {
    ++counters.barriers;
    return;
  }
  if (instruction.opcode == Opcode::ENDK || instruction.opcode == Opcode::TRAP) {
    ++counters.wave_exits;
    return;
  }
  const XcoreOpcodeInfoDef& info = *instruction.info;
  const bool is_load = info.memory_kind == "Load";
  const bool is_store = info.memory_kind == "Store";
  if (info.is_atomic) {
    ++counters.memory_ops;
    return;
  }
  if (!is_load && !is_store) {
    return;
  }
  ++counters.memory_ops;
  switch (instruction.encoding_id) {
    case 4:  // LDU: scalar/uniform loads.
      if (is_load) {
        ++counters.scalar_loads;
      }
      break;
    case 11:  // BSM: shared memory.
      if (is_load) {
        ++counters.shared_loads;
      } else {
        ++counters.shared_stores;
      }
      break;
    case 12:  // GVM: global/private/generic memory.
      if (is_load) {
        ++counters.global_loads;
      } else {
        ++counters.global_stores;
      }
      break;
    default:
      break;
  }
}

uint64_t ReadScalarValueRaw(const DecodedOperand& operand,
                            const WaveState& wave, uint32_t bits) {
  if (operand.kind == DecodedOperandKind::Immediate) {
    return operand.value;
  }
  if (operand.kind == DecodedOperandKind::MaskReg) {
    if (operand.index == 124 || operand.index == 125) {
      return wave.xmsk.to_ullong();
    }
    if (operand.index == 106 || operand.index == 107) {
      return wave.cmsk;
    }
    return wave.smsk;  // s104/s105 (and other mask slots)
  }
  const uint32_t index = operand.index;
  if (index == 106 || index == 107) {
    if (bits > 32) {
      return wave.cmsk;
    }
    return index == 106 ? (wave.cmsk & 0xffffffffu) : (wave.cmsk >> 32u);
  }
  if (index == 124 || index == 125) {
    const uint64_t mask = wave.xmsk.to_ullong();
    if (bits > 32) {
      return mask;
    }
    return index == 124 ? (mask & 0xffffffffu) : (mask >> 32u);
  }
  if (bits <= 32) {
    return wave.s.at(index);
  }
  return wave.s.at(index) | (wave.s.at(index + 1) << 32u);
}

uint64_t ReadScalarValue(const DecodedOperand& operand, const WaveState& wave,
                         uint32_t bits) {
  return ApplyInputModifiers(ReadScalarValueRaw(operand, wave, bits), bits,
                             operand);
}

uint64_t ReadLaneValue(const DecodedOperand& operand, const WaveState& wave,
                       uint32_t lane, uint32_t bits) {
  if (operand.kind == DecodedOperandKind::ScalarReg ||
      operand.kind == DecodedOperandKind::Immediate ||
      operand.kind == DecodedOperandKind::MaskReg) {
    return ReadScalarValue(operand, wave, bits);
  }
  const uint32_t index = operand.index;
  const uint64_t value =
      bits <= 32
          ? wave.r.at(index).at(lane)
          : (wave.r.at(index).at(lane) |
             (wave.r.at(index + 1).at(lane) << 32u));
  return ApplyInputModifiers(value, bits, operand);
}

void WriteScalarValue(WaveState& wave, uint32_t index, uint64_t value,
                      uint32_t bits) {
  if (bits <= 32) {
    wave.s.at(index) = value & WidthMask(bits);
    return;
  }
  wave.s.at(index) = value & 0xffffffffu;
  wave.s.at(index + 1) = value >> 32u;
}

/// Mask values live in 64-bit scalar register pairs; s106/s107 alias cmsk
/// and s124/s125 alias xmsk.
uint64_t ReadMaskRegister(const WaveState& wave, uint32_t index) {
  if (index == 106 || index == 107) {
    return wave.cmsk;
  }
  if (index == 124 || index == 125) {
    return wave.xmsk.to_ullong();
  }
  return wave.s.at(index) | (wave.s.at(index + 1) << 32u);
}

void WriteMaskRegister(WaveState& wave, uint32_t index, uint64_t value) {
  if (index == 106 || index == 107) {
    wave.cmsk = value;
    return;
  }
  if (index == 124 || index == 125) {
    wave.xmsk = std::bitset<64>(value);
    return;
  }
  wave.s.at(index) = value & 0xffffffffu;
  wave.s.at(index + 1) = value >> 32u;
}

/// Scalar-ALU writes may target the mask registers, e.g.
/// `sxor_b64 xmsk, xmsk, s2`; indices 124/125 are xmsk, anything else smsk.
void WriteScalarDestination(WaveState& wave, const DecodedOperand& destination,
                            uint64_t value, uint32_t bits) {
  const bool mask_kind = destination.kind == DecodedOperandKind::MaskReg;
  const bool xmsk_alias =
      (destination.kind == DecodedOperandKind::ScalarReg ||
       mask_kind) &&
      (destination.index == 124 || destination.index == 125);
  const bool cmsk_alias =
      (destination.kind == DecodedOperandKind::ScalarReg || mask_kind) &&
      (destination.index == 106 || destination.index == 107);
  if (mask_kind && !xmsk_alias && !cmsk_alias) {
    wave.smsk = value;
    return;
  }
  if (xmsk_alias || cmsk_alias) {
    uint64_t mask = xmsk_alias ? wave.xmsk.to_ullong() : wave.cmsk;
    if (bits >= 64) {
      mask = value;
    } else if (destination.index == 124 || destination.index == 106) {
      mask = (mask & 0xffffffff00000000ull) | (value & 0xffffffffull);
    } else if (destination.index == 125 || destination.index == 107) {
      mask = (mask & 0xffffffffull) | ((value & 0xffffffffull) << 32u);
    } else {
      mask = value;
    }
    if (xmsk_alias) {
      wave.xmsk = std::bitset<64>(mask);
    } else {
      wave.cmsk = mask;
    }
    return;
  }
  WriteScalarValue(wave, destination.index, value, bits);
}

void WriteLaneValue(WaveState& wave, uint32_t index, uint32_t lane,
                    uint64_t value, uint32_t bits) {
  if (bits <= 32) {
    wave.r.at(index).at(lane) = value & WidthMask(bits);
    return;
  }
  wave.r.at(index).at(lane) = value & 0xffffffffu;
  wave.r.at(index + 1).at(lane) = value >> 32u;
}

bool CompareValues(std::string_view predicate, bool is_float, bool is_bf16,
                   bool is_signed, uint64_t lhs, uint64_t rhs, uint32_t bits) {
  if (is_float) {
    double a = 0.0;
    double b = 0.0;
    if (bits == 64) {
      a = std::bit_cast<double>(lhs);
      b = std::bit_cast<double>(rhs);
    } else if (bits == 16) {
      a = static_cast<double>(is_bf16
                                  ? BFloat16ToFloat(static_cast<uint16_t>(lhs))
                                  : HalfToFloat(static_cast<uint16_t>(lhs)));
      b = static_cast<double>(is_bf16
                                  ? BFloat16ToFloat(static_cast<uint16_t>(rhs))
                                  : HalfToFloat(static_cast<uint16_t>(rhs)));
    } else {
      a = static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(lhs)));
      b = static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(rhs)));
    }
    if (predicate == "EQ") {
      return a == b;
    }
    if (predicate == "NE" || predicate == "NEQ") {
      return a != b;
    }
    if (predicate == "LT" || predicate == "NGE") {
      return a < b;
    }
    if (predicate == "LE" || predicate == "NGT") {
      return a <= b;
    }
    if (predicate == "GT" || predicate == "NLE") {
      return a > b;
    }
    if (predicate == "GE" || predicate == "NLT") {
      return a >= b;
    }
    if (predicate == "LG" || predicate == "NLG") {
      return a < b || a > b;
    }
    if (predicate == "O") {
      return !std::isnan(a) && !std::isnan(b);
    }
    if (predicate == "U") {
      return std::isnan(a) || std::isnan(b);
    }
    if (predicate == "T") {
      return true;
    }
    if (predicate == "F") {
      return false;
    }
    return false;
  }
  int64_t signed_lhs =
      static_cast<int64_t>(bits < 64 ? static_cast<int64_t>(lhs << (64 - bits)) >> (64 - bits)
                                     : lhs);
  int64_t signed_rhs =
      static_cast<int64_t>(bits < 64 ? static_cast<int64_t>(rhs << (64 - bits)) >> (64 - bits)
                                     : rhs);
  if (predicate == "EQ") {
    return lhs == rhs;
  }
  if (predicate == "NE" || predicate == "NEQ") {
    return lhs != rhs;
  }
  if (predicate == "LT") {
    return is_signed ? signed_lhs < signed_rhs : lhs < rhs;
  }
  if (predicate == "LE") {
    return is_signed ? signed_lhs <= signed_rhs : lhs <= rhs;
  }
  if (predicate == "GT") {
    return is_signed ? signed_lhs > signed_rhs : lhs > rhs;
  }
  if (predicate == "GE") {
    return is_signed ? signed_lhs >= signed_rhs : lhs >= rhs;
  }
  if (predicate == "LG" || predicate == "NLG") {
    return lhs != rhs;
  }
  return false;
}

uint16_t FloatToHalf(float value) {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t sign = (bits >> 16u) & 0x8000u;
  const int32_t exponent = static_cast<int32_t>((bits >> 23u) & 0xffu) - 127 + 15;
  const uint32_t mantissa = bits & 0x7fffffu;
  if (exponent <= 0) {
    if (exponent < -10) {
      return static_cast<uint16_t>(sign);
    }
    const uint32_t shifted = (mantissa | 0x800000u) >> (1 - exponent);
    return static_cast<uint16_t>(sign | (shifted >> 13u));
  }
  if (exponent >= 31) {
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
      return static_cast<uint16_t>(sign | 0x7e00u);
    }
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10u) |
                               (mantissa >> 13u));
}

bool ApplyConversion(std::string_view operation, uint64_t a, uint64_t& result) {
  if (operation == "ConvertI32ToF32" || operation == "ConvertU32ToF32") {
    const float value = operation == "ConvertI32ToF32"
                            ? static_cast<float>(static_cast<int32_t>(a))
                            : static_cast<float>(static_cast<uint32_t>(a));
    result = std::bit_cast<uint32_t>(value);
    return true;
  }
  if (operation == "ConvertF32ToI32") {
    result = static_cast<uint64_t>(static_cast<int32_t>(
        std::bit_cast<float>(static_cast<uint32_t>(a))));
    return true;
  }
  if (operation == "ConvertF32ToU32") {
    result = static_cast<uint64_t>(static_cast<uint32_t>(
        std::bit_cast<float>(static_cast<uint32_t>(a))));
    return true;
  }
  if (operation == "ConvertF32ToU8") {
    result = static_cast<uint64_t>(static_cast<uint8_t>(
        std::bit_cast<float>(static_cast<uint32_t>(a))));
    return true;
  }
  if (operation == "ConvertF32ToF64") {
    result = std::bit_cast<uint64_t>(
        static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(a))));
    return true;
  }
  if (operation == "ConvertF64ToF32") {
    result = std::bit_cast<uint32_t>(
        static_cast<float>(std::bit_cast<double>(a)));
    return true;
  }
  if (operation == "ConvertF64ToI32") {
    result = static_cast<uint64_t>(static_cast<int32_t>(
        std::bit_cast<double>(a)));
    return true;
  }
  if (operation == "ConvertF64ToU32") {
    result = static_cast<uint64_t>(static_cast<uint32_t>(
        std::bit_cast<double>(a)));
    return true;
  }
  if (operation == "ConvertI32ToF64") {
    result = std::bit_cast<uint64_t>(
        static_cast<double>(static_cast<int32_t>(a)));
    return true;
  }
  if (operation == "ConvertU32ToF64") {
    result = std::bit_cast<uint64_t>(
        static_cast<double>(static_cast<uint32_t>(a)));
    return true;
  }
  if (operation == "ConvertF16ToF32") {
    result = std::bit_cast<uint32_t>(
        HalfToFloat(static_cast<uint16_t>(a)));
    return true;
  }
  if (operation == "ConvertF32ToF16") {
    result = FloatToHalf(std::bit_cast<float>(static_cast<uint32_t>(a)));
    return true;
  }
  if (operation == "ConvertI16ToF16") {
    result = FloatToHalf(static_cast<float>(static_cast<int16_t>(a)));
    return true;
  }
  if (operation == "ConvertU16ToF16") {
    result = FloatToHalf(static_cast<float>(static_cast<uint16_t>(a)));
    return true;
  }
  if (operation == "ConvertF16ToI16") {
    result = static_cast<uint64_t>(
        static_cast<int16_t>(HalfToFloat(static_cast<uint16_t>(a))));
    return true;
  }
  if (operation == "ConvertF16ToU16") {
    result = static_cast<uint64_t>(
        static_cast<uint16_t>(HalfToFloat(static_cast<uint16_t>(a))));
    return true;
  }
  if (operation == "ConvertB0ToF32") {
    result = std::bit_cast<uint32_t>(
        static_cast<float>(static_cast<uint8_t>(a & 0xffu)));
    return true;
  }
  if (operation == "ConvertB1ToF32") {
    result = std::bit_cast<uint32_t>(
        static_cast<float>(static_cast<uint8_t>((a >> 8u) & 0xffu)));
    return true;
  }
  if (operation == "ConvertB2ToF32") {
    result = std::bit_cast<uint32_t>(
        static_cast<float>(static_cast<uint8_t>((a >> 16u) & 0xffu)));
    return true;
  }
  if (operation == "ConvertB3ToF32") {
    result = std::bit_cast<uint32_t>(
        static_cast<float>(static_cast<uint8_t>((a >> 24u) & 0xffu)));
    return true;
  }
  return false;
}

bool ApplyOperation(const XcoreOpcodeInfoDef& info, std::string_view mnemonic,
                    bool is_float, bool is_signed, uint32_t bits, uint64_t a,
                    uint64_t b, uint64_t c, uint64_t& result) {
  const std::string_view operation = info.operation;
  if (operation == "Convert") {
    if (mnemonic == "CVT_RPI_F32TOI32") {
      result = static_cast<uint64_t>(static_cast<int32_t>(
          std::floor(std::bit_cast<float>(static_cast<uint32_t>(a)) + 0.5f)));
      return true;
    }
    if (mnemonic == "CVT_FLR_F32TOI32") {
      result = static_cast<uint64_t>(static_cast<int32_t>(
          std::floor(std::bit_cast<float>(static_cast<uint32_t>(a)))));
      return true;
    }
    return false;
  }
  if (operation.starts_with("Convert")) {
    return ApplyConversion(operation, a, result);
  }
  if (operation == "GetExponent" || operation == "GetMantissa") {
    if (!is_float) {
      return false;
    }
    if (bits == 16) {
      const float value = HasBFloat16Type(info)
                              ? BFloat16ToFloat(static_cast<uint16_t>(a))
                              : HalfToFloat(static_cast<uint16_t>(a));
      if (std::isinf(value) || std::isnan(value)) {
        result = operation == "GetExponent" ? 0
                                            : static_cast<uint16_t>(a);
        return true;
      }
      int exponent = 0;
      const float mantissa = std::frexp(value, &exponent);
      if (operation == "GetExponent") {
        result = static_cast<uint64_t>(exponent);
      } else {
        result = HasBFloat16Type(info)
                     ? static_cast<uint64_t>(
                           static_cast<uint16_t>(std::bit_cast<uint32_t>(mantissa) >> 16u))
                     : FloatToHalf(mantissa);
      }
      return true;
    }
    if (bits == 32) {
      const float value = std::bit_cast<float>(static_cast<uint32_t>(a));
      if (std::isinf(value) || std::isnan(value)) {
        result = operation == "GetExponent" ? 0 : static_cast<uint32_t>(a);
        return true;
      }
      int exponent = 0;
      const float mantissa = std::frexp(value, &exponent);
      result = operation == "GetExponent"
                   ? static_cast<uint64_t>(exponent)
                   : static_cast<uint64_t>(std::bit_cast<uint32_t>(mantissa));
      return true;
    }
    if (bits == 64) {
      const double value = std::bit_cast<double>(a);
      if (std::isinf(value) || std::isnan(value)) {
        result = operation == "GetExponent" ? 0 : a;
        return true;
      }
      int exponent = 0;
      const double mantissa = std::frexp(value, &exponent);
      result = operation == "GetExponent"
                   ? static_cast<uint64_t>(exponent)
                   : std::bit_cast<uint64_t>(mantissa);
      return true;
    }
    return false;
  }
  if (is_float && bits == 16) {
    const bool bf16 = HasBFloat16Type(info);
    const float lhs = bf16 ? BFloat16ToFloat(static_cast<uint16_t>(a))
                           : HalfToFloat(static_cast<uint16_t>(a));
    const float rhs = bf16 ? BFloat16ToFloat(static_cast<uint16_t>(b))
                           : HalfToFloat(static_cast<uint16_t>(b));
    const float third = bf16 ? BFloat16ToFloat(static_cast<uint16_t>(c))
                             : HalfToFloat(static_cast<uint16_t>(c));
    float value = 0.0f;
    if (operation == "Move") {
      value = lhs;
    } else if (operation == "Add") {
      value = lhs + rhs;
    } else if (operation == "Sub") {
      value = lhs - rhs;
    } else if (operation == "Mul") {
      value = lhs * rhs;
    } else if (operation == "Fma" || operation == "Mad") {
      // FMKS_F32/FMKS_F16 subtract the addend: D0 = S0 * K - S1.
      value = mnemonic.find("FMKS") != std::string_view::npos
                  ? lhs * rhs - third
                  : lhs * rhs + third;
    } else if (operation == "Min") {
      value = std::min(lhs, rhs);
    } else if (operation == "Max") {
      value = std::max(lhs, rhs);
    } else if (operation == "Sqrt") {
      value = std::sqrt(lhs);
    } else if (operation == "Rcp" || operation == "RcpI") {
      value = 1.0f / lhs;
    } else if (operation == "Rsq") {
      value = 1.0f / std::sqrt(lhs);
    } else if (operation == "Exp") {
      value = std::exp2(lhs);
    } else if (operation == "Log") {
      value = std::log2(lhs);
    } else if (operation == "Sin") {
      value = std::sin(lhs);
    } else if (operation == "Cos") {
      value = std::cos(lhs);
    } else if (operation == "Floor") {
      value = std::floor(lhs);
    } else if (operation == "Ceil") {
      value = std::ceil(lhs);
    } else if (operation == "Truncate") {
      value = std::trunc(lhs);
    } else if (operation == "RoundNearest") {
      value = std::nearbyint(lhs);
    } else if (operation == "Fract") {
      value = lhs - std::floor(lhs);
    } else if (operation == "ExpAdd") {
      value = std::ldexp(lhs, static_cast<int32_t>(static_cast<uint32_t>(b)));
    } else {
      return false;
    }
    result = bf16
                 ? static_cast<uint64_t>(
                       static_cast<uint16_t>(std::bit_cast<uint32_t>(value) >> 16u))
                 : FloatToHalf(value);
    return true;
  }
  const uint64_t mask = WidthMask(bits);
  if (is_float) {
    if (bits == 64) {
      const double lhs = std::bit_cast<double>(a);
      const double rhs = std::bit_cast<double>(b);
      const double third = std::bit_cast<double>(c);
      double value = 0.0;
      if (operation == "Move") {
        value = lhs;
      } else if (operation == "Add") {
        value = lhs + rhs;
      } else if (operation == "Sub") {
        value = lhs - rhs;
      } else if (operation == "Mul") {
        value = lhs * rhs;
      } else if (operation == "Fma" || operation == "Mad") {
        // FMKS_F32/FMKS_F16/FMKS_F64 subtract the addend: D0 = S0 * K - S1.
      // Use a fused multiply-add (single rounding) to match the hardware.
      value = mnemonic.find("FMKS") != std::string_view::npos
                  ? std::fma(lhs, rhs, -third)
                  : std::fma(lhs, rhs, third);
      } else if (operation == "Min") {
        value = std::min(lhs, rhs);
      } else if (operation == "Max") {
        value = std::max(lhs, rhs);
      } else if (operation == "Sqrt") {
        value = std::sqrt(lhs);
      } else if (operation == "Rcp" || operation == "RcpI") {
        value = 1.0 / lhs;
      } else if (operation == "Rsq") {
        value = 1.0 / std::sqrt(lhs);
      } else if (operation == "Exp") {
        value = std::exp2(lhs);
      } else if (operation == "Log") {
        value = std::log2(lhs);
      } else if (operation == "Sin") {
        value = std::sin(lhs);
      } else if (operation == "Cos") {
        value = std::cos(lhs);
      } else if (operation == "Floor") {
        value = std::floor(lhs);
      } else if (operation == "Ceil") {
        value = std::ceil(lhs);
      } else if (operation == "Truncate") {
        value = std::trunc(lhs);
      } else if (operation == "RoundNearest") {
        value = std::nearbyint(lhs);
      } else if (operation == "Fract") {
        value = lhs - std::floor(lhs);
      } else if (operation == "ExpAdd") {
        value = std::ldexp(lhs, static_cast<int32_t>(static_cast<uint32_t>(b)));
      } else {
        return false;
      }
      result = std::bit_cast<uint64_t>(value);
      return true;
    }
    if (bits == 32) {
      const float lhs = std::bit_cast<float>(static_cast<uint32_t>(a));
      const float rhs = std::bit_cast<float>(static_cast<uint32_t>(b));
      const float third = std::bit_cast<float>(static_cast<uint32_t>(c));
      float value = 0.0f;
      if (operation == "Move") {
        value = lhs;
      } else if (operation == "Add") {
        value = lhs + rhs;
      } else if (operation == "Sub") {
        value = lhs - rhs;
      } else if (operation == "Mul") {
        value = lhs * rhs;
      } else if (operation == "Fma" || operation == "Mad") {
        // FMKS_F32/FMKS_F16/FMKS_F64 subtract the addend: D0 = S0 * K - S1.
      // Use a fused multiply-add (single rounding) to match the hardware.
      value = mnemonic.find("FMKS") != std::string_view::npos
                  ? std::fma(lhs, rhs, -third)
                  : std::fma(lhs, rhs, third);
      } else if (operation == "Min") {
        value = std::min(lhs, rhs);
      } else if (operation == "Max") {
        value = std::max(lhs, rhs);
      } else if (operation == "Sqrt") {
        value = std::sqrt(lhs);
      } else if (operation == "Rcp" || operation == "RcpI") {
        value = 1.0f / lhs;
      } else if (operation == "Rsq") {
        value = 1.0f / std::sqrt(lhs);
      } else if (operation == "Exp") {
        value = std::exp2(lhs);
      } else if (operation == "Log") {
        value = std::log2(lhs);
      } else if (operation == "Sin") {
        value = std::sin(lhs);
      } else if (operation == "Cos") {
        value = std::cos(lhs);
      } else if (operation == "Floor") {
        value = std::floor(lhs);
      } else if (operation == "Ceil") {
        value = std::ceil(lhs);
      } else if (operation == "Truncate") {
        value = std::trunc(lhs);
      } else if (operation == "RoundNearest") {
        value = std::nearbyint(lhs);
      } else if (operation == "Fract") {
        value = lhs - std::floor(lhs);
      } else if (operation == "ExpAdd") {
        value = std::ldexp(lhs, static_cast<int32_t>(static_cast<uint32_t>(b)));
      } else {
        return false;
      }
      result = std::bit_cast<uint32_t>(value);
      return true;
    }
    return false;
  }

  const uint64_t lhs = a & mask;
  const uint64_t rhs = b & mask;
  const uint64_t third = c & mask;
  if (operation == "Move") {
    result = lhs;
  } else if (operation == "Add" || operation == "AddCarry") {
    result = lhs + rhs;
  } else if (operation == "Sub" || operation == "SubBorrow") {
    result = lhs - rhs;
  } else if (operation == "Mul") {
    result = lhs * rhs;
  } else if (operation == "And") {
    if (mnemonic.find("ANDN1") != std::string_view::npos) {
      result = ~lhs & rhs;
    } else if (mnemonic.find("ANDN") != std::string_view::npos) {
      result = lhs & ~rhs;
    } else {
      result = lhs & rhs;
    }
  } else if (operation == "Or") {
    if (mnemonic.find("ORN1") != std::string_view::npos) {
      result = ~lhs | rhs;
    } else if (mnemonic.find("ORN") != std::string_view::npos) {
      result = lhs | ~rhs;
    } else {
      result = lhs | rhs;
    }
  } else if (operation == "Xor") {
    result = lhs ^ rhs;
  } else if (operation == "Nand") {
    result = ~(lhs & rhs);
  } else if (operation == "Nor") {
    result = ~(lhs | rhs);
  } else if (operation == "Xnor") {
    result = ~(lhs ^ rhs);
  } else if (operation == "Not") {
    result = ~lhs;
  } else if (operation == "ShiftLeft") {
    result = rhs << (lhs & (bits - 1));
  } else if (operation == "ShiftRight") {
    result = is_signed
                 ? static_cast<uint64_t>(static_cast<int64_t>(rhs << (64 - bits)) >>
                                         ((lhs & (bits - 1)) + (64 - bits)))
                 : rhs >> (lhs & (bits - 1));
  } else if (operation == "ArithmeticShiftRight") {
    result = static_cast<uint64_t>(static_cast<int64_t>(rhs << (64 - bits)) >>
                                   ((lhs & (bits - 1)) + (64 - bits)));
  } else if (operation == "Min") {
    if (is_signed) {
      const int64_t slhs = static_cast<int64_t>(lhs << (64 - bits)) >> (64 - bits);
      const int64_t srhs = static_cast<int64_t>(rhs << (64 - bits)) >> (64 - bits);
      result = static_cast<uint64_t>(std::min(slhs, srhs));
    } else {
      result = std::min(lhs, rhs);
    }
  } else if (operation == "Max") {
    if (is_signed) {
      const int64_t slhs = static_cast<int64_t>(lhs << (64 - bits)) >> (64 - bits);
      const int64_t srhs = static_cast<int64_t>(rhs << (64 - bits)) >> (64 - bits);
      result = static_cast<uint64_t>(std::max(slhs, srhs));
    } else {
      result = std::max(lhs, rhs);
    }
  } else if (operation == "MulHigh") {
    if (bits == 32) {
      result = (static_cast<uint64_t>(lhs) * static_cast<uint64_t>(rhs)) >> 32u;
    } else if (bits == 24) {
      result = (static_cast<uint64_t>(lhs) * static_cast<uint64_t>(rhs)) >> 24u;
    } else if (bits == 16) {
      result = (static_cast<uint64_t>(lhs) * static_cast<uint64_t>(rhs)) >> 16u;
    } else if (bits == 8) {
      result = (static_cast<uint64_t>(lhs) * static_cast<uint64_t>(rhs)) >> 8u;
    } else {
      return false;
    }
  } else if (operation == "Fma" || operation == "Mad") {
    result = lhs * rhs + third;
  } else if (operation == "ExpAdd") {
    const int exponent = static_cast<int>(rhs);
    result = static_cast<uint64_t>(
        std::ldexp(static_cast<double>(lhs), exponent));
  } else if (operation == "FusedLogic") {
    if (mnemonic == "SHL_OR_B32") {
      result = (rhs << (lhs & 31u)) | third;
    } else if (mnemonic == "AND_OR_B32") {
      result = (lhs & rhs) | third;
    } else if (mnemonic == "OR3_B32") {
      result = lhs | rhs | third;
    } else if (mnemonic == "AND_XOR_B32") {
      result = (lhs & rhs) ^ third;
    } else if (mnemonic == "XOR_XOR_B32") {
      result = (lhs ^ rhs) ^ third;
    } else {
      return false;
    }
  } else if (operation == "FusedShiftAdd") {
    if (mnemonic == "SHL_ADD_U32") {
      result = (rhs << (lhs & 31u)) + third;
    } else if (mnemonic == "ADD_SHL_U32") {
      result = (lhs + rhs) << (third & 31u);
    } else {
      return false;
    }
  } else if (operation == "Select" || operation == "ConditionalMove") {
    result = lhs != 0 ? rhs : third;
  } else if (operation == "CountOne" || operation == "BitCount") {
    result = std::popcount(lhs);
  } else if (operation == "CountZero") {
    result = bits - std::popcount(lhs);
  } else if (operation == "MaskedBitCount") {
    result = std::popcount(lhs & rhs);
  } else if (operation == "ReverseBits") {
    uint64_t reversed = 0;
    for (uint32_t index = 0; index < bits; ++index) {
      reversed = (reversed << 1u) | ((lhs >> index) & 1u);
    }
    result = reversed;
  } else if (operation == "CountLeadingZero") {
    result = bits == 64
                 ? std::countl_zero(lhs)
                 : std::countl_zero(static_cast<uint32_t>(lhs & mask)) -
                       static_cast<int>(32 - bits);
  } else if (operation == "CountLeadingOne") {
    result = bits == 64
                 ? std::countl_one(lhs)
                 : std::countl_one(static_cast<uint32_t>(lhs << (32 - bits)));
  } else if (operation == "FindFirstSet") {
    result = std::countr_zero(static_cast<uint32_t>(lhs & mask));
  } else if (operation == "FindFirstZero") {
    result = std::countr_zero(static_cast<uint32_t>(~lhs) & mask);
  } else {
    return false;
  }
  result &= mask;
  return true;
}

bool TryExecuteCompare(const DecodedInstruction& instruction, WaveState& wave,
                       uint64_t& executed) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  if (!info.is_compare || instruction.operands.empty()) {
    return false;
  }
  const std::string_view predicate = info.compare_predicate;
  const bool is_float = HasFloatType(info);
  const bool is_signed = HasSignedType(info);
  const uint32_t bits = ValueWidth(info);
  const bool has_destination =
      !instruction.operands.empty() && !info.operands.empty() &&
      info.operands[0].role == XcoreOperandRole::Dest;
  std::vector<const DecodedOperand*> sources;
  for (size_t index = has_destination ? 1 : 0;
       index < instruction.operands.size(); ++index) {
    sources.push_back(&instruction.operands[index]);
  }
  if (sources.size() < 2) {
    return false;
  }
  if (predicate == "Classify") {
    const bool bf16 = HasBFloat16Type(info);
    uint64_t mask = 0;
    for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
      if (!wave.xmsk.test(lane)) {
        continue;
      }
      const uint64_t raw = ReadLaneValue(*sources[0], wave, lane, bits);
      const uint64_t class_mask =
          ReadLaneValue(*sources[1], wave, lane, 32);
      double value = 0.0;
      if (bits == 16) {
        value = bf16 ? BFloat16ToFloat(static_cast<uint16_t>(raw))
                     : HalfToFloat(static_cast<uint16_t>(raw));
      } else if (bits == 64) {
        value = std::bit_cast<double>(raw);
      } else {
        value = std::bit_cast<float>(static_cast<uint32_t>(raw));
      }
      uint32_t classification = 0;
      if (std::isnan(value)) {
        classification = static_cast<uint32_t>(
            (raw >> ((bits == 64 ? 51u : bits == 32 ? 22u : 9u)) & 1u) != 0
                ? (1u << 1u)
                : (1u << 0u));
      } else if (std::isinf(value)) {
        classification = std::signbit(value) ? (1u << 2u) : (1u << 9u);
      } else if (value == 0.0) {
        classification = std::signbit(value) ? (1u << 5u) : (1u << 6u);
      } else {
        const bool normal = std::fpclassify(value) == FP_NORMAL;
        const bool negative = std::signbit(value);
        if (normal) {
          classification = negative ? (1u << 3u) : (1u << 8u);
        } else {
          classification = negative ? (1u << 4u) : (1u << 7u);
        }
      }
      if ((class_mask & classification) != 0) {
        mask |= (1ull << lane);
      }
    }
    const DecodedOperand& destination = instruction.operands[0];
    if (destination.kind == DecodedOperandKind::VectorReg) {
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        wave.r.at(destination.index).at(lane) = (mask >> lane) & 1u;
      }
    } else {
      WriteMaskRegister(wave, destination.index, mask);
    }
    ++executed;
    wave.pc += instruction.size_bytes;
    return true;
  }
  if (predicate == "Zero" || predicate == "Set") {
    const uint64_t value = ReadScalarValue(*sources[0], wave, bits);
    const uint64_t bit_index =
        ReadScalarValue(*sources[1], wave, 32) & (bits - 1);
    const bool bit = ((value >> bit_index) & 1u) != 0;
    const bool result = predicate == "Zero" ? !bit : bit;
    wave.smsk = result ? ~0ull : 0ull;
    ++executed;
    wave.pc += instruction.size_bytes;
    return true;
  }
  uint64_t mask = 0;
  if (info.is_vector) {
    for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
      if (!wave.xmsk.test(lane)) {
        continue;
      }
      const uint64_t lhs = ReadLaneValue(*sources[0], wave, lane, bits);
      const uint64_t rhs = ReadLaneValue(*sources[1], wave, lane, bits);
      if (CompareValues(predicate, is_float, HasBFloat16Type(info), is_signed,
                        lhs, rhs, bits)) {
        mask |= (1ull << lane);
      }
    }
  } else {
    const uint64_t lhs = ReadScalarValue(*sources[0], wave, bits);
    const uint64_t rhs = ReadScalarValue(*sources[1], wave, bits);
    mask = CompareValues(predicate, is_float, HasBFloat16Type(info), is_signed,
                         lhs, rhs, bits)
               ? ~0ull
               : 0ull;
  }
  if (has_destination) {
    const DecodedOperand& destination = instruction.operands[0];
    if (destination.kind == DecodedOperandKind::VectorReg) {
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        wave.r.at(destination.index).at(lane) = (mask >> lane) & 1u;
      }
    } else {
      WriteMaskRegister(wave, destination.index, mask);
    }
  } else {
    wave.smsk = mask;
  }
  ++executed;
  wave.pc += instruction.size_bytes;
  return true;
}

bool TryExecuteMaskOperation(const DecodedInstruction& instruction,
                             WaveState& wave, uint64_t& executed) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  if (info.opcode_class != XcoreOpcodeClass::Mask ||
      instruction.operands.size() < 2) {
    return false;
  }
  const std::string_view operation = info.operation;
  const uint64_t old_mask = wave.xmsk.to_ullong();
  const uint64_t source =
      ReadMaskRegister(wave, instruction.operands[1].index);
  uint64_t next = old_mask;
  if (operation == "XmskAnd") {
    next &= source;
  } else if (operation == "XmskOr") {
    next |= source;
  } else if (operation == "XmskXor" || operation == "Xmsk") {
    next ^= source;
  } else if (operation == "XmskNand") {
    next = ~(old_mask & source);
  } else if (operation == "XmskNor") {
    next = ~(old_mask | source);
  } else if (operation == "XmskXnor") {
    next = ~(old_mask ^ source);
  } else if (operation == "XmskAndn") {
    next = source & ~old_mask;
  } else if (operation == "XmskAndn1") {
    next = old_mask & ~source;
  } else if (operation == "XmskOrn") {
    next = source | ~old_mask;
  } else {
    return false;
  }
  WriteMaskRegister(wave, instruction.operands[0].index, old_mask);
  wave.xmsk = std::bitset<64>(next);
  wave.smsk = next != 0 ? ~0ull : 0ull;
  ++executed;
  wave.pc += instruction.size_bytes;
  return true;
}

enum class MmaKind { F32, TF32, F16, BF16, I8, F64, TF64 };

float ReadHalfOrBf16(uint32_t bits, bool bf16) {
  return bf16 ? BFloat16ToFloat(static_cast<uint16_t>(bits))
              : HalfToFloat(static_cast<uint16_t>(bits));
}

bool TryExecuteMma(const DecodedInstruction& instruction, WaveState& wave,
                   uint64_t& executed) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  if (!info.is_tensor || instruction.operands.size() < 4) {
    return false;
  }
  const std::string_view operation = info.operation;
  MmaKind kind = MmaKind::F32;
  uint32_t dimensions[2] = {16, 16};
  uint32_t k = 0;
  if (operation == "Mma16x16x4F32") {
    kind = MmaKind::F32;
    k = 4;
  } else if (operation == "Mma16x16x8TF32") {
    kind = MmaKind::TF32;
    k = 8;
  } else if (operation == "Mma16x16x16F16") {
    kind = MmaKind::F16;
    k = 16;
  } else if (operation == "Mma16x16x16BF16") {
    kind = MmaKind::BF16;
    k = 16;
  } else if (operation == "Mma16x16x16I8") {
    kind = MmaKind::I8;
    k = 16;
  } else if (operation == "Mma16x16x4F64") {
    kind = MmaKind::F64;
    k = 4;
  } else if (operation == "Mma16x16x4TF64") {
    kind = MmaKind::TF64;
    k = 4;
  } else {
    return false;
  }
  (void)dimensions;
  const bool is_64 = kind == MmaKind::F64 || kind == MmaKind::TF64;
  const bool is_16 = kind == MmaKind::F16 || kind == MmaKind::BF16;
  const bool is_i8 = kind == MmaKind::I8;
  const bool bf16 = kind == MmaKind::BF16;

  auto read_pair = [&](uint32_t index, uint32_t lane) {
    return wave.r.at(index).at(lane) |
           (wave.r.at(index + 1).at(lane) << 32u);
  };
  auto write_pair = [&](uint32_t index, uint32_t lane, uint64_t value) {
    wave.r.at(index).at(lane) = value & 0xffffffffu;
    wave.r.at(index + 1).at(lane) = value >> 32u;
  };
  auto read_value = [&](const DecodedOperand& operand, uint32_t lane,
                        uint32_t register_index, uint32_t sub_index) {
    if (operand.kind != DecodedOperandKind::VectorReg) {
      return 0.0;
    }
    if (is_64) {
      return std::bit_cast<double>(read_pair(operand.index, lane));
    }
    const uint32_t bits =
        static_cast<uint32_t>(wave.r.at(operand.index + register_index).at(lane));
    if (is_i8) {
      return static_cast<double>(static_cast<int8_t>((bits >> (sub_index * 8u)) &
                                                     0xffu));
    }
    if (is_16) {
      return static_cast<double>(ReadHalfOrBf16(
          (bits >> (sub_index * 16u)) & 0xffffu, bf16));
    }
    return static_cast<double>(std::bit_cast<float>(bits));
  };

  const DecodedOperand& destination = instruction.operands[0];
  const DecodedOperand& source_a = instruction.operands[1];
  const DecodedOperand& source_b = instruction.operands[2];
  const DecodedOperand& source_c = instruction.operands[3];
  if (destination.kind != DecodedOperandKind::VectorReg) {
    return false;
  }
  double matrix_a[16][16] = {};
  double matrix_b[16][16] = {};
  double matrix_c[16][16] = {};
  for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
    if (!wave.xmsk.test(lane)) {
      continue;
    }
    const uint32_t row_a = lane % 16u;
    const uint32_t col_b = lane % 16u;
    if (is_64) {
      matrix_a[row_a][lane / 16u] = read_value(source_a, lane, 0, 0);
      matrix_b[lane / 16u][col_b] = read_value(source_b, lane, 0, 0);
    } else if (is_i8) {
      for (uint32_t byte = 0; byte < 4; ++byte) {
        const uint32_t j = lane / 16u + byte * 4u;
        matrix_a[row_a][j] = read_value(source_a, lane, 0, byte);
        matrix_b[j][col_b] = read_value(source_b, lane, 0, byte);
      }
    } else if (is_16) {
      for (uint32_t pack = 0; pack < 2; ++pack) {
        for (uint32_t half = 0; half < 2; ++half) {
          const uint32_t j = lane / 16u + (pack * 2u + half) * 4u;
          matrix_a[row_a][j] = read_value(source_a, lane, pack, half);
          matrix_b[j][col_b] = read_value(source_b, lane, pack, half);
        }
      }
    } else {
      const uint32_t registers = k / 4u;
      for (uint32_t pack = 0; pack < registers; ++pack) {
        const uint32_t j = lane / 16u + pack * 4u;
        matrix_a[row_a][j] = read_value(source_a, lane, pack, 0);
        matrix_b[j][col_b] = read_value(source_b, lane, pack, 0);
      }
    }
    for (uint32_t element = 0; element < 4; ++element) {
      const uint32_t row = (lane / 16u) * 4u + element;
      if (is_64) {
        matrix_c[row][col_b] =
            std::bit_cast<double>(read_pair(source_c.index + element * 2u, lane));
      } else if (is_i8) {
        matrix_c[row][col_b] = static_cast<double>(
            static_cast<int32_t>(wave.r.at(source_c.index + element).at(lane)));
      } else {
        matrix_c[row][col_b] = static_cast<double>(
            std::bit_cast<float>(static_cast<uint32_t>(
                wave.r.at(source_c.index + element).at(lane))));
      }
    }
  }

  for (uint32_t row = 0; row < 16; ++row) {
    for (uint32_t col = 0; col < 16; ++col) {
      double accumulator = matrix_c[row][col];
      for (uint32_t inner = 0; inner < k; ++inner) {
        accumulator += matrix_a[row][inner] * matrix_b[inner][col];
      }
      matrix_c[row][col] = accumulator;
    }
  }

  for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
    if (!wave.xmsk.test(lane)) {
      continue;
    }
    const uint32_t col = lane % 16u;
    for (uint32_t element = 0; element < 4; ++element) {
      const uint32_t row = (lane / 16u) * 4u + element;
      const double value = matrix_c[row][col];
      if (is_64) {
        write_pair(destination.index + element * 2u, lane,
                   std::bit_cast<uint64_t>(value));
      } else if (is_i8) {
        wave.r.at(destination.index + element).at(lane) =
            static_cast<uint32_t>(static_cast<int32_t>(value));
      } else {
        wave.r.at(destination.index + element).at(lane) =
            std::bit_cast<uint32_t>(static_cast<float>(value));
      }
    }
  }
  ++executed;
  wave.pc += instruction.size_bytes;
  return true;
}

bool TryExecuteDivision(const DecodedInstruction& instruction, WaveState& wave,
                        uint64_t& executed) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  const std::string_view operation = info.operation;
  if (operation != "DivideScale" && operation != "DivideFmas" &&
      operation != "DivideFixup") {
    return false;
  }
  if (instruction.operands.size() < 4) {
    return false;
  }
  const uint32_t bits = ValueWidth(info);
  if (bits != 16 && bits != 32 && bits != 64) {
    return false;
  }
  auto to_double = [&](uint64_t value) {
    if (bits == 16) {
      return static_cast<double>(HalfToFloat(static_cast<uint16_t>(value)));
    }
    if (bits == 32) {
      return static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(value)));
    }
    return std::bit_cast<double>(value);
  };
  auto from_double = [&](double value) {
    if (bits == 16) {
      return static_cast<uint64_t>(FloatToHalf(static_cast<float>(value)));
    }
    if (bits == 32) {
      return static_cast<uint64_t>(
          std::bit_cast<uint32_t>(static_cast<float>(value)));
    }
    return std::bit_cast<uint64_t>(value);
  };
  const DecodedOperand& destination = instruction.operands[0];
  const bool vector_destination =
      destination.kind == DecodedOperandKind::VectorReg;
  const uint32_t lanes = vector_destination
                             ? std::min<uint32_t>(wave.thread_count, 64)
                             : 1;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    if (vector_destination && !wave.xmsk.test(lane)) {
      continue;
    }
    const double s0 = to_double(
        ReadLaneValue(instruction.operands[1], wave, lane, bits));
    const double s1 = to_double(
        ReadLaneValue(instruction.operands[2], wave, lane, bits));
    const double s2 = to_double(
        ReadLaneValue(instruction.operands[3], wave, lane, bits));
    const uint64_t cmsk_bit = UINT64_C(1) << lane;
    bool scale = (wave.cmsk & cmsk_bit) != 0;
    double result = 0.0;
    if (operation == "DivideScale") {
      wave.cmsk &= ~cmsk_bit;
      if (s1 == 0.0 || s2 == 0.0) {
        result = std::numeric_limits<double>::quiet_NaN();
      } else if (std::ilogb(s2) - std::ilogb(s1) >= 96) {
        wave.cmsk |= cmsk_bit;
        result = (s0 == s1) ? std::ldexp(s0, 64) : s0;
      } else if (std::fpclassify(s1) == FP_SUBNORMAL) {
        result = std::ldexp(s0, 64);
      } else if (std::fpclassify(1.0 / s1) == FP_SUBNORMAL ||
                 std::fpclassify(s2 / s1) == FP_SUBNORMAL) {
        wave.cmsk |= cmsk_bit;
        result = std::ldexp(s0, -64);
      } else if (std::ilogb(s2) <= 24) {
        result = std::ldexp(s0, 64);
      } else {
        result = s0;
      }
    } else if (operation == "DivideFmas") {
      const double fused = s0 * s1 + s2;
      if (scale) {
        if (std::ilogb(s2) >= 128) {
          result = std::ldexp(fused, 64);
        } else {
          result = std::ldexp(fused, -64);
        }
      } else {
        result = fused;
      }
    } else {
      const bool sign = std::signbit(s1) != std::signbit(s2);
      if (std::isnan(s2)) {
        result = std::copysign(std::numeric_limits<double>::quiet_NaN(), s2);
      } else if (std::isnan(s1)) {
        result = std::copysign(std::numeric_limits<double>::quiet_NaN(), s1);
      } else if (s1 == 0.0 && s2 == 0.0) {
        result = std::numeric_limits<double>::quiet_NaN();
      } else if (std::isinf(s1) && std::isinf(s2)) {
        result = std::numeric_limits<double>::quiet_NaN();
      } else if (s1 == 0.0 || std::isinf(s2)) {
        result = sign ? -std::numeric_limits<double>::infinity()
                      : std::numeric_limits<double>::infinity();
      } else if (std::isinf(s1) || s2 == 0.0) {
        result = sign ? -0.0 : 0.0;
      } else {
        result = sign ? -std::abs(s0) : std::abs(s0);
      }
    }
    const uint64_t value = from_double(result);
    if (vector_destination) {
      WriteLaneValue(wave, destination.index, lane, value, bits);
    } else {
      WriteScalarDestination(wave, destination, value, bits);
    }
  }
  ++executed;
  wave.pc += instruction.size_bytes;
  return true;
}

bool TryExecuteDataMovement(const DecodedInstruction& instruction,
                            WaveState& wave, uint64_t& executed) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  const std::string_view operation = info.operation;
  const uint32_t bits = ValueWidth(info);
  const auto& operands = instruction.operands;
  if (operands.empty()) {
    return false;
  }
  const DecodedOperand& destination = operands[0];
  if (operation == "MoveRelative") {
    if (operands.size() < 2) {
      return false;
    }
    if (destination.kind == DecodedOperandKind::VectorReg) {
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        wave.r.at(destination.index).at(lane) =
            ReadLaneValue(operands[1], wave, lane, bits);
      }
    } else {
      WriteScalarDestination(wave, destination,
                             ReadScalarValue(operands[1], wave, bits), bits);
    }
  } else if (operation == "ReadLane") {
    if (operands.size() < 2) {
      return false;
    }
    uint32_t lane = 0;
    if (instruction.mnemonic == "RL_B32" && operands.size() > 2) {
      lane = static_cast<uint32_t>(
          ReadScalarValue(operands[2], wave, 32) & 63u);
    } else {
      for (lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (wave.xmsk.test(lane)) {
          break;
        }
      }
      if (lane >= wave.thread_count || lane >= 64) {
        lane = 0;
      }
    }
    const uint64_t value =
        operands[1].kind == DecodedOperandKind::VectorReg
            ? wave.r.at(operands[1].index).at(lane)
            : ReadScalarValue(operands[1], wave, bits);
    WriteScalarDestination(wave, destination, value, bits);
  } else if (operation == "WriteLane") {
    if (operands.size() < 3 || destination.kind != DecodedOperandKind::VectorReg) {
      return false;
    }
    const uint32_t lane = static_cast<uint32_t>(
        ReadScalarValue(operands[2], wave, 32) & 63u);
    wave.r.at(destination.index).at(lane) =
        ReadScalarValue(operands[1], wave, bits);
  } else if (operation == "Swap") {
    if (operands.size() < 2) {
      return false;
    }
    if (destination.kind == DecodedOperandKind::VectorReg) {
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const uint64_t old_destination =
            wave.r.at(destination.index).at(lane);
        if (operands[1].kind == DecodedOperandKind::VectorReg) {
          const uint64_t old_source = wave.r.at(operands[1].index).at(lane);
          wave.r.at(destination.index).at(lane) = old_source;
          wave.r.at(operands[1].index).at(lane) = old_destination;
        } else {
          wave.r.at(destination.index).at(lane) =
              ReadScalarValue(operands[1], wave, bits);
        }
      }
    } else if (destination.kind == DecodedOperandKind::ScalarReg &&
               operands[1].kind == DecodedOperandKind::ScalarReg) {
      const uint64_t old_destination =
          wave.s.at(destination.index);
      wave.s.at(destination.index) = wave.s.at(operands[1].index);
      wave.s.at(operands[1].index) = old_destination;
    } else {
      return false;
    }
  } else if (operation == "Permute") {
    if (operands.size() < 4) {
      return false;
    }
    for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
      if (!wave.xmsk.test(lane)) {
        continue;
      }
      const uint64_t a = ReadLaneValue(operands[1], wave, lane, 32);
      const uint64_t b = ReadLaneValue(operands[2], wave, lane, 32);
      const uint64_t selector = ReadLaneValue(operands[3], wave, lane, 32);
      const uint64_t source = (a & 0xffffffffu) | ((b & 0xffffffffu) << 32u);
      uint64_t result = 0;
      for (uint32_t byte = 0; byte < 4; ++byte) {
        const uint32_t select = static_cast<uint32_t>(
            (selector >> (byte * 8u)) & 0xffu);
        const uint32_t index = select & 7u;
        const uint64_t value = (source >> (index * 8u)) & 0xffu;
        result |= value << (byte * 8u);
      }
      wave.r.at(destination.index).at(lane) = result;
    }
  } else if (operation == "SharedPermute" ||
             operation == "SharedBitPermute") {
    if (operands.size() < 4) {
      return false;
    }
    std::array<uint64_t, 64> temporary{};
    const bool backward = operation == "SharedBitPermute";
    for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
      if (!backward && !wave.xmsk.test(lane)) {
        continue;
      }
      const uint64_t address =
          (wave.r.at(operands[1].index).at(lane) + operands[2].value) / 4u;
      const uint32_t target = static_cast<uint32_t>(address & 63u);
      if (backward) {
        if (wave.xmsk.test(target)) {
          temporary[lane] = wave.r.at(operands[3].index).at(target);
        }
      } else {
        temporary[target] = wave.r.at(operands[3].index).at(lane);
      }
    }
    for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
      if (wave.xmsk.test(lane)) {
        wave.r.at(destination.index).at(lane) = temporary[lane];
      }
    }
  } else if (operation == "PartialSegmentSelect") {
    if (operands.size() < 3) {
      return false;
    }
    for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
      if (!wave.xmsk.test(lane)) {
        continue;
      }
      const double value =
          std::bit_cast<double>(ReadLaneValue(operands[1], wave, lane, 64));
      const uint64_t selector = ReadLaneValue(operands[2], wave, lane, 32);
      int shift = static_cast<int>(selector & 31u) * 53;
      int exponent = 0;
      std::frexp(value, &exponent);
      if (exponent > 1077) {
        shift += exponent - 1077;
      }
      const double scaled = std::ldexp(value, -shift);
      WriteLaneValue(wave, destination.index, lane,
                     std::bit_cast<uint64_t>(scaled), 64);
    }
  } else {
    return false;
  }
  ++executed;
  wave.pc += instruction.size_bytes;
  return true;
}

bool TryExecuteBitfield(const DecodedInstruction& instruction, WaveState& wave,
                        uint64_t& executed) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  if (info.opcode_class != XcoreOpcodeClass::Bitfield ||
      instruction.operands.empty()) {
    return false;
  }
  const std::string_view operation = info.operation;
  const bool is_signed = HasSignedType(info);
  uint32_t destination_bits = ValueWidth(info);
  if (!info.operands.empty() && info.operands[0].element_width_bits != 0) {
    destination_bits = info.operands[0].element_width_bits;
  }
  auto read_source = [&](size_t source_index, uint32_t lane) {
    uint32_t width = ValueWidth(info);
    const size_t operand_index = source_index + 1;
    if (operand_index < info.operands.size() &&
        info.operands[operand_index].element_width_bits != 0) {
      width = info.operands[operand_index].element_width_bits;
    }
    return ReadLaneValue(instruction.operands[source_index + 1], wave, lane,
                         width);
  };
  const uint64_t destination_mask = WidthMask(destination_bits);
  const DecodedOperand& destination = instruction.operands[0];
  auto write_destination = [&](uint32_t lane, uint64_t value) -> bool {
    if (destination.kind == DecodedOperandKind::VectorReg) {
      WriteLaneValue(wave, destination.index, lane, value, destination_bits);
      return true;
    }
    if (destination.kind == DecodedOperandKind::ScalarReg) {
      WriteScalarValue(wave, destination.index, value, destination_bits);
      return true;
    }
    return false;
  };
  auto read_destination = [&](uint32_t lane) {
    if (destination.kind == DecodedOperandKind::VectorReg &&
        destination_bits <= 32) {
      return wave.r.at(destination.index).at(lane);
    }
    if (destination.kind == DecodedOperandKind::ScalarReg) {
      return ReadScalarValue(destination, wave, destination_bits);
    }
    return uint64_t{0};
  };
  const bool vector_destination =
      destination.kind == DecodedOperandKind::VectorReg;
  const uint32_t lanes = vector_destination
                             ? std::min<uint32_t>(wave.thread_count, 64)
                             : 1;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    if (vector_destination && !wave.xmsk.test(lane)) {
      continue;
    }
    const uint64_t a = read_source(0, lane);
    const uint64_t b =
        instruction.operands.size() > 2 ? read_source(1, lane) : 0;
    const uint64_t c =
        instruction.operands.size() > 3 ? read_source(2, lane) : 0;
    uint64_t value = 0;
    if (operation == "SignExtend") {
      const uint32_t source_width =
          info.operands.size() > 1 && info.operands[1].element_width_bits != 0
              ? static_cast<uint32_t>(info.operands[1].element_width_bits)
              : 8;
      value = static_cast<uint64_t>(static_cast<int64_t>(
                  a << (64 - source_width)) >>
              (64 - source_width));
    } else if (operation == "BitSetZero" || operation == "BitSetOne") {
      const uint64_t old_value = read_destination(lane);
      const uint64_t bit = UINT64_C(1) << (a & (destination_bits - 1));
      value = operation == "BitSetZero" ? old_value & ~bit : old_value | bit;
    } else if (operation == "BitFieldMask") {
      const uint32_t width = static_cast<uint32_t>(a & (destination_bits - 1));
      const uint32_t offset = static_cast<uint32_t>(b & (destination_bits - 1));
      const uint64_t mask =
          width == 64 ? ~0ull : ((UINT64_C(1) << width) - 1);
      value = (mask << offset) & destination_mask;
    } else if (operation == "BitFieldExtract" ||
               operation == "SignedBitFieldExtract") {
      uint32_t offset = 0;
      uint32_t width = 0;
      if (operation == "BitFieldExtract") {
        offset = static_cast<uint32_t>(b & (64 - 1));
        width = static_cast<uint32_t>(c & (64 - 1));
      } else {
        offset = static_cast<uint32_t>(b & (destination_bits - 1));
        width = static_cast<uint32_t>((b >> 16u) & (destination_bits - 1));
      }
      const uint64_t mask =
          width == 64 ? ~0ull : ((UINT64_C(1) << width) - 1);
      value = (a >> offset) & mask;
      if (operation == "SignedBitFieldExtract" && is_signed && width != 0) {
        value = static_cast<uint64_t>(static_cast<int64_t>(value << (64 - width)) >>
                                      (64 - width));
      }
    } else if (operation == "BitFieldInsert") {
      value = (a & b) | (~a & c);
    } else if (operation == "AlignBits") {
      value = (((a << 32u) | (b & 0xffffffffu)) >> (c & 31u)) & 0xffffffffu;
    } else if (operation == "AlignBytes") {
      value = (((a << 32u) | (b & 0xffffffffu)) >> (8u * (c & 3u))) & 0xffffffffu;
    } else {
      return false;
    }
    if (!write_destination(lane, value)) {
      return false;
    }
  }
  ++executed;
  wave.pc += instruction.size_bytes;
  return true;
}

uint32_t ShuffleSourceLane(uint32_t mode, uint32_t lane, bool& valid) {
  valid = true;
  if (mode >= 0x150 && mode <= 0x15f) {
    return (lane & ~0xfu) | (mode & 0xfu);
  }
  if (mode <= 0x0ff) {
    const uint32_t selector = (mode >> ((lane % 4u) * 2u)) & 0x3u;
    return (lane & ~0x3u) | selector;
  }
  if (mode >= 0x121 && mode <= 0x12f) {
    const uint32_t rotation = mode & 0xfu;
    return (lane % 16u) >= rotation ? lane - rotation : lane + 16u - rotation;
  }
  if (mode >= 0x101 && mode <= 0x10f) {
    const uint32_t shift = mode & 0xfu;
    valid = (lane % 16u) < (16u - shift);
    return lane + shift;
  }
  if (mode >= 0x111 && mode <= 0x11f) {
    const uint32_t shift = mode & 0xfu;
    valid = (lane % 16u) >= shift;
    return lane - shift;
  }
  if (mode == 0x140) {
    return lane ^ 0xfu;
  }
  valid = false;
  return lane;
}

bool ShuffleWriteEnabled(uint64_t shfl_word, uint32_t lane) {
  const uint32_t row_mask = static_cast<uint32_t>((shfl_word >> 22u) & 0xfu);
  const uint32_t bank_mask = static_cast<uint32_t>((shfl_word >> 18u) & 0xfu);
  return ((row_mask >> (lane / 16u)) & 1u) != 0 &&
         ((bank_mask >> ((lane / 4u) % 4u)) & 1u) != 0;
}

bool TryExecuteAlu(const DecodedInstruction& instruction, WaveState& wave,
                   uint64_t& executed) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  if (info.is_memory || info.is_branch || info.is_tensor ||
      instruction.operands.empty()) {
    return false;
  }
  if (TryExecuteCompare(instruction, wave, executed)) {
    return true;
  }
  if (TryExecuteMaskOperation(instruction, wave, executed)) {
    return true;
  }
  if (info.operation == "Select" || info.operation == "ConditionalMove") {
    if (instruction.operands.size() < 2) {
      return false;
    }
    const DecodedOperand& dest = instruction.operands[0];
    const uint32_t width = ValueWidth(info);
    const bool vector_dest = dest.kind == DecodedOperandKind::VectorReg;
    const uint32_t lanes =
        vector_dest ? std::min<uint32_t>(wave.thread_count, 64) : 1;
    const bool conditional_move = instruction.operands.size() == 2;
    const bool has_condition = instruction.operands.size() >= 4;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      if (vector_dest && !wave.xmsk.test(lane)) {
        continue;
      }
      bool take = false;
      if (has_condition) {
        const DecodedOperand& condition = instruction.operands[3];
        const uint64_t mask =
            condition.kind == DecodedOperandKind::VectorReg
                ? ReadLaneValue(condition, wave, lane, 64)
                : ReadMaskRegister(wave, condition.index);
        take = ((mask >> (vector_dest ? lane : 0u)) & 1u) != 0;
      } else {
        // SCMOV_B32/B64 and SCSEL_B64 use the uniform SMSK condition.
        take = wave.smsk != 0;
      }
      uint64_t value = 0;
      if (conditional_move) {
        if (!take) {
          continue;  // destination keeps its previous value
        }
        value = ReadLaneValue(instruction.operands[1], wave, lane, width);
      } else {
        value =
            take ? ReadLaneValue(instruction.operands[1], wave, lane, width)
                 : ReadLaneValue(instruction.operands[2], wave, lane, width);
      }
      if (vector_dest) {
        WriteLaneValue(wave, dest.index, lane, value, width);
      } else {
        WriteScalarDestination(wave, dest, value, width);
      }
    }
    ++executed;
    wave.pc += instruction.size_bytes;
    return true;
  }
  if (TryExecuteDataMovement(instruction, wave, executed)) {
    return true;
  }
  if (TryExecuteDivision(instruction, wave, executed)) {
    return true;
  }
  if (TryExecuteBitfield(instruction, wave, executed)) {
    return true;
  }
  const bool is_float = HasFloatType(info);
  const bool is_signed = HasSignedType(info);
  const uint32_t bits = ValueWidth(info);
  uint32_t destination_bits = bits;
  if (!info.operands.empty() && info.operands[0].element_width_bits != 0) {
    destination_bits = info.operands[0].element_width_bits;
  }
  auto source_bits = [&](size_t source_index, uint32_t fallback) {
    const size_t operand_index = source_index + 1;
    if (operand_index < info.operands.size() &&
        info.operands[operand_index].element_width_bits != 0) {
      return static_cast<uint32_t>(
          info.operands[operand_index].element_width_bits);
    }
    return fallback;
  };
  std::vector<const DecodedOperand*> sources;
  for (size_t index = 1; index < instruction.operands.size(); ++index) {
    sources.push_back(&instruction.operands[index]);
  }
  if (sources.empty()) {
    return false;
  }
  const DecodedOperand& destination = instruction.operands[0];
  const bool shuffle = instruction.has_shfl_extension;
  auto read_lane_source = [&](size_t source_index, uint32_t lane,
                              bool& enabled) -> uint64_t {
    enabled = true;
    if (!shuffle || source_index != 0 || sources.size() <= source_index) {
      return ReadLaneValue(*sources[source_index], wave, lane,
                           source_bits(source_index, bits));
    }
    const uint64_t shfl_word = instruction.shfl_word;
    const uint32_t mode = static_cast<uint32_t>((shfl_word >> 9u) & 0x1ffu);
    bool valid = false;
    const uint32_t source_lane = ShuffleSourceLane(mode, lane, valid);
    const bool bounds_condition = ((shfl_word >> 26u) & 1u) != 0;
    const uint32_t source_register = static_cast<uint32_t>(shfl_word & 0x1ffu);
    enabled = ShuffleWriteEnabled(shfl_word, lane) &&
              (valid || bounds_condition) && source_register < 256u;
    return enabled ? wave.r.at(source_register).at(source_lane & 63u) : 0;
  };

  if (info.operation == "PackedFma" && sources.size() >= 3 &&
      destination.kind == DecodedOperandKind::VectorReg) {
    for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
      if (!wave.xmsk.test(lane)) {
        continue;
      }
      for (uint32_t pack = 0; pack < info.packed_count; ++pack) {
        auto read_piece = [&](const DecodedOperand& operand) {
          if (operand.kind != DecodedOperandKind::VectorReg) {
            return operand.value;
          }
          return wave.r.at(operand.index + pack).at(lane);
        };
        const float lhs = std::bit_cast<float>(
            static_cast<uint32_t>(read_piece(*sources[0])));
        const float rhs = std::bit_cast<float>(
            static_cast<uint32_t>(read_piece(*sources[1])));
        const float third = std::bit_cast<float>(
            static_cast<uint32_t>(read_piece(*sources[2])));
        // PK_FMA_F32 is fused (single rounding, 0.5ULP).
        wave.r.at(destination.index + pack).at(lane) =
            std::bit_cast<uint32_t>(std::fma(lhs, rhs, third));
      }
    }
    ++executed;
    wave.pc += instruction.size_bytes;
    return true;
  }

  bool scalar_source_enabled = true;
  const uint64_t a =
      read_lane_source(0, 0, scalar_source_enabled);
  const uint64_t b = sources.size() > 1
                         ? ReadLaneValue(*sources[1], wave, 0,
                                         source_bits(1, bits))
                         : 0;
  const uint64_t c = sources.size() > 2
                         ? ReadLaneValue(*sources[2], wave, 0,
                                         source_bits(2, bits))
                         : 0;
  // 32-bit vector add/subtract forms carry per-lane carry/borrow in cmsk
  // (the vector condition code). Compilers feed a vector compare mask into
  // subb_co_u32/addc_co_u32 to adjust exponents and pointers per lane.
  if ((info.operation == "AddCarry" || info.operation == "SubBorrow") &&
      destination.kind == DecodedOperandKind::VectorReg &&
      sources.size() >= 2) {
    const bool with_flag =
        instruction.mnemonic.find("ADDC") != std::string_view::npos ||
        instruction.mnemonic.find("SUBB") != std::string_view::npos;
    uint64_t mask_out = 0;
    for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
      if (!wave.xmsk.test(lane)) {
        continue;
      }
      const uint64_t lhs =
          ReadLaneValue(*sources[0], wave, lane, 32) & 0xffffffffu;
      const uint64_t rhs =
          ReadLaneValue(*sources[1], wave, lane, 32) & 0xffffffffu;
      const uint64_t flag_in =
          with_flag && ((wave.cmsk >> lane) & 1u) != 0 ? 1ull : 0ull;
      uint64_t value = 0;
      bool flag_out = false;
      if (info.operation == "AddCarry") {
        const uint64_t sum = lhs + rhs + flag_in;
        value = sum & 0xffffffffu;
        flag_out = sum > 0xffffffffu;
      } else {
        const uint64_t subtrahend = rhs + flag_in;
        value = (lhs - subtrahend) & 0xffffffffu;
        flag_out = lhs < subtrahend;
      }
      wave.r.at(destination.index).at(lane) = value;
      if (flag_out) {
        mask_out |= (1ull << lane);
      }
    }
    wave.cmsk = mask_out;
    ++executed;
    wave.pc += instruction.size_bytes;
    return true;
  }
  // 32-bit scalar add/subtract forms that produce the scalar carry/borrow
  // flag (kept in smsk, the uniform condition code). Compilers build 64-bit
  // arithmetic from pairs: sadd_co_u32 + saddc_co_u32, ssub_co_u32 +
  // ssubb_co_u32, so the flag must flow between consecutive instructions.
  if ((info.operation == "AddCarry" || info.operation == "SubBorrow") &&
      destination.kind == DecodedOperandKind::ScalarReg &&
      sources.size() >= 2) {
    // The operands are 32-bit; mask them so the carry computation does not
    // wrap in 64-bit arithmetic (e.g. 3 + sign-extended -1 must carry).
    const uint64_t lhs = ReadScalarValue(*sources[0], wave, 32) & 0xffffffffu;
    const uint64_t rhs = ReadScalarValue(*sources[1], wave, 32) & 0xffffffffu;
    const bool with_flag =
        instruction.mnemonic.find("ADDC") != std::string_view::npos ||
        instruction.mnemonic.find("SUBB") != std::string_view::npos;
    const uint64_t flag_in = with_flag && wave.smsk != 0 ? 1ull : 0ull;
    uint64_t value = 0;
    bool flag_out = false;
    if (info.operation == "AddCarry") {
      const uint64_t sum = lhs + rhs + flag_in;
      value = sum & 0xffffffffu;
      flag_out = sum > 0xffffffffu;
    } else {
      const uint64_t subtrahend = rhs + flag_in;
      value = (lhs - subtrahend) & 0xffffffffu;
      flag_out = lhs < subtrahend;
    }
    WriteScalarDestination(wave, destination, value, 32);
    wave.smsk = flag_out ? ~0ull : 0ull;
    ++executed;
    wave.pc += instruction.size_bytes;
    return true;
  }
  if (destination.kind == DecodedOperandKind::VectorReg) {
    for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
      if (!wave.xmsk.test(lane)) {
        continue;
      }
      bool lane_source_enabled = true;
      const uint64_t lane_a = read_lane_source(0, lane, lane_source_enabled);
      if (!lane_source_enabled) {
        continue;
      }
      const uint64_t lane_b =
          sources.size() > 1
              ? ReadLaneValue(*sources[1], wave, lane, source_bits(1, bits))
              : 0;
      const uint64_t lane_c =
          sources.size() > 2
              ? ReadLaneValue(*sources[2], wave, lane, source_bits(2, bits))
              : 0;
      uint64_t value = 0;
      if (!ApplyOperation(info, instruction.mnemonic, is_float, is_signed,
                          bits, lane_a, lane_b, lane_c, value)) {
        return false;
      }
      if (destination_bits == 16) {
        uint64_t& slot = wave.r.at(destination.index).at(lane);
        const bool zero_idiom = instruction.mnemonic == "ADD_U16" &&
                                value == 0 && lane_a == 0 && lane_b == 0 &&
                                lane_c == 0;
        if (zero_idiom) {
          slot &= 0xffffu;  // clear the high half
        } else {
          slot = (slot & 0xffff0000u) | (value & 0xffffu);
        }
      } else {
        WriteLaneValue(wave, destination.index, lane, value,
                       destination_bits);
      }
    }
  } else {
    uint64_t value = 0;
    if (!ApplyOperation(info, instruction.mnemonic, is_float, is_signed, bits,
                        a, b, c, value)) {
      return false;
    }
    WriteScalarDestination(wave, destination, value, destination_bits);
  }
  ++executed;
  wave.pc += instruction.size_bytes;
  return true;
}

std::array<std::byte, 32> ReadGlobalBytes(MemorySystem& memory,
                                          uint64_t address, uint32_t bytes) {
  std::array<std::byte, 32> buffer{};
  try {
    memory.ReadGlobal(address, std::span<std::byte>(buffer.data(), bytes));
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(error.what()) + " address=0x" +
                             std::to_string(address) + " bytes=" +
                             std::to_string(bytes));
  }
  return buffer;
}

void WriteGlobalBytes(MemorySystem& memory, uint64_t address,
                      std::span<const std::byte> bytes) {
  memory.WriteGlobal(address, bytes);
}

void WriteVectorBytes(WaveState& wave, uint32_t reg, uint32_t lane,
                      std::span<const std::byte> bytes) {
  for (size_t offset = 0; offset < bytes.size(); offset += 4) {
    std::array<std::byte, 4> chunk{};
    const size_t count = std::min<size_t>(4, bytes.size() - offset);
    std::memcpy(chunk.data(), bytes.data() + offset, count);
    uint32_t value = 0;
    std::memcpy(&value, chunk.data(), sizeof(value));
    wave.r.at(reg + static_cast<uint32_t>(offset / 4)).at(lane) = value;
  }
}

void ReadVectorBytes(const WaveState& wave, uint32_t reg, uint32_t lane,
                     uint32_t bytes, std::span<std::byte> out) {
  for (size_t offset = 0; offset < bytes; offset += 4) {
    const uint32_t value =
        static_cast<uint32_t>(wave.r.at(reg + static_cast<uint32_t>(offset / 4))
                                  .at(lane));
    const size_t count = std::min<size_t>(4, bytes - offset);
    std::memcpy(out.data() + offset, &value, count);
  }
}

/// Shared-memory bank geometry used by the cycle bank-conflict model.
struct SharedBankTiming {
  uint32_t bank_count = 32;
  uint32_t bank_width_bytes = 4;
  uint32_t free_lanes = 6;
  uint32_t replay_cycles = 1;
};

struct SharedBankStats {
  /// Extra issue cycles caused by bank conflicts on the executed instruction.
  uint32_t conflict_cycles = 0;
};

constexpr uint32_t kSharedBankTableBanks = 64;
constexpr uint32_t kSharedBankTableSlots = 64;

/// Adds max(0, distinct_words_per_bank - free_lanes) * replay_cycles for one
/// shared-memory phase. Distinct words (not lanes) model broadcasts free of
/// charge: the C500 measurements show 4 lanes per bank run at the base cadence
/// and each lane per bank beyond 6 adds one replay cycle.
void AddSharedBankConflict(const uint32_t* addresses, uint32_t count,
                           const SharedBankTiming& timing,
                           SharedBankStats* stats) {
  if (stats == nullptr || timing.bank_count == 0 ||
      timing.bank_width_bytes == 0 || count == 0) {
    return;
  }
  // Uninitialized scratch: only entries below counts[bank] are read.
  std::array<uint32_t, kSharedBankTableBanks * kSharedBankTableSlots> words;
  std::array<uint8_t, kSharedBankTableBanks> counts{};
  const uint32_t bank_limit =
      std::min<uint32_t>(timing.bank_count, kSharedBankTableBanks);
  uint32_t max_distinct = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t word = addresses[i] / timing.bank_width_bytes;
    const uint32_t bank = word % timing.bank_count;
    if (bank >= bank_limit) {
      continue;
    }
    uint8_t& used = counts[bank];
    bool seen = false;
    for (uint8_t k = 0; k < used; ++k) {
      if (words[bank * kSharedBankTableSlots + k] == word) {
        seen = true;
        break;
      }
    }
    if (!seen && used < kSharedBankTableSlots) {
      words[bank * kSharedBankTableSlots + used] = word;
      ++used;
    }
    max_distinct = std::max<uint32_t>(max_distinct, used);
  }
  if (max_distinct > timing.free_lanes) {
    stats->conflict_cycles +=
        (max_distinct - timing.free_lanes) * timing.replay_cycles;
  }
}

/// GVM transaction/coalescing model (C500 single-block fit).
struct GvmTiming {
  bool enabled = false;
  uint32_t line_bytes = 128;
  uint64_t base_issue_cycles = 41;
  uint64_t per_line_issue_cycles = 2;
  uint64_t shared_bandwidth_bytes_per_cycle = 168;
  uint32_t active_blocks = 1;
  uint64_t store_base_issue_cycles = 20;
  uint64_t store_per_line_milli_cycles = 1650;
  uint64_t store_shared_bandwidth_bytes_per_cycle = 84;
  uint64_t queue_depth_bytes = 2048;
  // Per-block token-bucket state (GVM request queue / MSHR-style burst).
  double load_tokens = 2048.0;
  double store_tokens = 2048.0;
  uint64_t load_last_cycle = 0;
  uint64_t store_last_cycle = 0;
  uint64_t now = 0;
};

struct GvmStats {
  /// Minimum issue interval for the executed GVM load (0 = no adjustment).
  uint64_t min_issue_cycles = 0;
};

uint64_t GvmIssueCycles(const uint64_t* addresses, uint32_t count,
                        uint32_t bytes_per_lane, bool is_load,
                        GvmTiming& timing) {
  if (!timing.enabled || count == 0 || timing.line_bytes == 0) {
    return 0;
  }
  std::array<uint64_t, 64> lines;
  uint32_t line_count = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const uint64_t line = addresses[i] / timing.line_bytes;
    bool seen = false;
    for (uint32_t k = 0; k < line_count; ++k) {
      if (lines[k] == line) {
        seen = true;
        break;
      }
    }
    if (!seen && line_count < lines.size()) {
      lines[line_count++] = line;
    }
  }
  uint64_t issue_cycles =
      is_load
          ? timing.base_issue_cycles +
                line_count * timing.per_line_issue_cycles
          : timing.store_base_issue_cycles +
                (line_count * timing.store_per_line_milli_cycles + 999) / 1000;
  // Queue/bandwidth model: each active block gets a share of the shared
  // memory-system bandwidth and may burst up to queue_depth_bytes. A request
  // that finds enough tokens pays only the coalescing cost; a saturated
  // stream waits for refill, degenerating to bytes * active / bandwidth
  // (the old cap, matching the coalesce/store microbenchmarks).
  const uint64_t bandwidth =
      is_load ? timing.shared_bandwidth_bytes_per_cycle
              : timing.store_shared_bandwidth_bytes_per_cycle;
  if (bandwidth > 0 && timing.active_blocks > 1) {
    const uint64_t useful_bytes =
        static_cast<uint64_t>(count) * bytes_per_lane;
    const double rate = static_cast<double>(bandwidth) /
                        static_cast<double>(timing.active_blocks);
    double& tokens = is_load ? timing.load_tokens : timing.store_tokens;
    uint64_t& last = is_load ? timing.load_last_cycle
                             : timing.store_last_cycle;
    const double cap = static_cast<double>(timing.queue_depth_bytes);
    if (timing.now > last) {
      tokens = std::min(cap, tokens + (timing.now - last) * rate);
      last = timing.now;
    }
    uint64_t wait = 0;
    if (tokens + 1e-9 < static_cast<double>(useful_bytes)) {
      wait = static_cast<uint64_t>(
          std::ceil((static_cast<double>(useful_bytes) - tokens) / rate));
      tokens = tokens + wait * rate - static_cast<double>(useful_bytes);
      last = timing.now + wait;
      if (wait > 0) {
        // Advance the model to the service time of this request.
        issue_cycles = std::max(issue_cycles, wait);
      }
    } else {
      tokens -= static_cast<double>(useful_bytes);
    }
    tokens = std::max(0.0, std::min(cap, tokens));
  }
  return issue_cycles;
}

bool TryExecuteMemory(const DecodedInstruction& instruction, WaveState& wave,
                      MemorySystem& memory,
                      std::span<std::byte> shared_memory,
                      std::span<std::byte> private_memory, uint64_t& executed,
                      const SharedBankTiming* bank_timing = nullptr,
                      SharedBankStats* bank_stats = nullptr,
                      GvmTiming* gvm_timing = nullptr,
                      GvmStats* gvm_stats = nullptr) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  if (!info.is_memory || info.is_atomic || instruction.operands.size() < 3) {
    return false;
  }
  const uint32_t bits = ValueWidth(info);
  const uint32_t bytes = std::min<uint32_t>((bits + 7u) / 8u, 32u);
  if (bytes == 0) {
    return false;
  }
  const std::string_view kind = info.memory_kind;
  if (kind != "Load" && kind != "Store") {
    return false;
  }

  if (instruction.encoding_id == 11) {
    if (shared_memory.empty()) {
      throw std::runtime_error("xcore machine: no shared memory allocated");
    }
    const bool is_load = kind == "Load";
    if (instruction.operands.size() == 3) {
      const uint32_t address_reg = is_load ? instruction.operands[1].index
                                           : instruction.operands[0].index;
      const uint64_t offset = is_load ? instruction.operands[2].value
                                      : instruction.operands[1].value;
      const uint32_t data_reg = is_load ? instruction.operands[0].index
                                        : instruction.operands[2].index;
      std::array<uint32_t, 64> bank_addresses;
      uint32_t bank_address_count = 0;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const uint64_t address =
            static_cast<uint32_t>(wave.r.at(address_reg).at(lane)) + offset;
        if (bank_stats != nullptr && bank_address_count < bank_addresses.size()) {
          bank_addresses[bank_address_count++] = static_cast<uint32_t>(address);
        }
        if (address + bytes > shared_memory.size()) {
          throw std::runtime_error("xcore machine: shared access out of range");
        }
        if (is_load) {
          std::array<std::byte, 32> value{};
          std::memcpy(value.data(), shared_memory.data() + address, bytes);
          WriteVectorBytes(wave, data_reg, lane,
                           std::span<const std::byte>(value.data(), bytes));
        } else {
          std::array<std::byte, 32> value{};
          ReadVectorBytes(wave, data_reg, lane, bytes, value);
          std::memcpy(shared_memory.data() + address, value.data(), bytes);
        }
      }
      if (bank_stats != nullptr && bank_timing != nullptr) {
        AddSharedBankConflict(bank_addresses.data(), bank_address_count,
                              *bank_timing, bank_stats);
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return true;
    }
    const bool x2_load = is_load && instruction.operands.size() == 4;
    const bool x2_store = !is_load && instruction.operands.size() == 5;
    if (x2_load || x2_store) {
      const uint32_t element_bytes = std::max<uint32_t>(1, bits / 8u);
      const uint32_t address_reg = x2_load ? instruction.operands[1].index
                                           : instruction.operands[0].index;
      const uint64_t offset0 =
          x2_load ? instruction.operands[2].value
                  : instruction.operands[1].value;
      const uint64_t offset1 =
          x2_load ? instruction.operands[3].value
                  : instruction.operands[2].value;
      const uint32_t data_reg0 =
          x2_load ? instruction.operands[0].index
                  : instruction.operands[3].index;
      const uint32_t data_reg1 =
          x2_load ? (instruction.operands[0].index + element_bytes / 4u)
                  : instruction.operands[4].index;
      std::array<uint32_t, 64> bank_addresses0;
      std::array<uint32_t, 64> bank_addresses1;
      uint32_t bank_count0 = 0;
      uint32_t bank_count1 = 0;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const uint32_t base =
            static_cast<uint32_t>(wave.r.at(address_reg).at(lane));
        for (uint32_t element = 0; element < 2; ++element) {
          const uint64_t address =
              base + (element == 0 ? offset0 : offset1);
          if (bank_stats != nullptr) {
            if (element == 0 && bank_count0 < bank_addresses0.size()) {
              bank_addresses0[bank_count0++] = static_cast<uint32_t>(address);
            } else if (element == 1 && bank_count1 < bank_addresses1.size()) {
              bank_addresses1[bank_count1++] = static_cast<uint32_t>(address);
            }
          }
          if (address + element_bytes > shared_memory.size()) {
            throw std::runtime_error(
                "xcore machine: shared access out of range");
          }
          const uint32_t data_reg = element == 0 ? data_reg0 : data_reg1;
          std::array<std::byte, 32> value{};
          if (x2_load) {
            std::memcpy(value.data(), shared_memory.data() + address,
                        element_bytes);
            WriteVectorBytes(
                wave, data_reg, lane,
                std::span<const std::byte>(value.data(), element_bytes));
          } else {
            ReadVectorBytes(wave, data_reg, lane, element_bytes, value);
            std::memcpy(shared_memory.data() + address, value.data(),
                        element_bytes);
          }
        }
      }
      if (bank_stats != nullptr && bank_timing != nullptr) {
        AddSharedBankConflict(bank_addresses0.data(), bank_count0, *bank_timing,
                              bank_stats);
        AddSharedBankConflict(bank_addresses1.data(), bank_count1, *bank_timing,
                              bank_stats);
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return true;
    }
    return false;
  }

  if (instruction.encoding_id != 12) {
    return false;
  }
  const bool is_load = kind == "Load";
  const bool private_segment =
      info.memory_segment == XcoreMemorySegment::Private;
  const bool has_saddr =
      instruction.operands.size() >= 4 &&
      instruction.operands[is_load ? 1 : 0].kind ==
          DecodedOperandKind::ScalarReg;
  const uint32_t saddr_index =
      has_saddr ? instruction.operands[is_load ? 1 : 0].index : 0;
  const uint64_t scalar_base =
      has_saddr
          ? (private_segment
                 ? (wave.s.at(saddr_index) |
                    (wave.s.at(104) | (wave.s.at(105) << 32u)))
                 : (wave.s.at(saddr_index) |
                    (wave.s.at(saddr_index + 1) << 32u)))
          : 0;
  const uint32_t address_reg =
      is_load ? instruction.operands[has_saddr ? 2 : 1].index
              : instruction.operands[has_saddr ? 1 : 0].index;
  const uint64_t offset = is_load
                              ? instruction.operands[has_saddr ? 3 : 2].value
                              : instruction.operands[has_saddr ? 2 : 1].value;
  const uint32_t data_reg = is_load ? instruction.operands[0].index
                                    : instruction.operands.back().index;
  std::array<uint64_t, 64> gvm_addresses;
  uint32_t gvm_address_count = 0;
  for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
    if (!wave.xmsk.test(lane)) {
      continue;
    }
    const uint64_t vector_address =
        wave.r.at(address_reg).at(lane) |
        (has_saddr ? 0 : (wave.r.at(address_reg + 1).at(lane) << 32u));
    const uint64_t address = scalar_base + vector_address + offset;
    if (!private_segment && gvm_stats != nullptr &&
        gvm_address_count < gvm_addresses.size()) {
      gvm_addresses[gvm_address_count++] = address;
    }
    if (private_segment) {
      const uint64_t thread_slice =
          wave.private_stride == 0
              ? 0
              : static_cast<uint64_t>(wave.private_thread_base + lane) *
                    wave.private_stride;
      if (thread_slice + address + bytes > private_memory.size()) {
        throw std::runtime_error(
            "xcore machine: private access out of range address=0x" +
            std::to_string(address));
      }
      if (is_load) {
        std::array<std::byte, 32> value{};
        std::memcpy(value.data(),
                    private_memory.data() + thread_slice + address, bytes);
        WriteVectorBytes(wave, data_reg, lane,
                         std::span<const std::byte>(value.data(), bytes));
      } else {
        std::array<std::byte, 32> value{};
        ReadVectorBytes(wave, data_reg, lane, bytes, value);
        std::memcpy(private_memory.data() + thread_slice + address,
                    value.data(), bytes);
      }
    } else if (is_load) {
      const auto value = ReadGlobalBytes(memory, address, bytes);
      WriteVectorBytes(wave, data_reg, lane,
                       std::span<const std::byte>(value.data(), bytes));
    } else {
      std::array<std::byte, 32> value{};
      ReadVectorBytes(wave, data_reg, lane, bytes, value);
      WriteGlobalBytes(memory, address,
                       std::span<const std::byte>(value.data(), bytes));
    }
  }
  if (!private_segment && gvm_stats != nullptr && gvm_timing != nullptr) {
    gvm_stats->min_issue_cycles =
        std::max(gvm_stats->min_issue_cycles,
                 GvmIssueCycles(gvm_addresses.data(), gvm_address_count,
                                bytes, is_load, *gvm_timing));
  }
  ++executed;
  wave.pc += instruction.size_bytes;
  return true;
}

bool TryExecuteAtomic(const DecodedInstruction& instruction, WaveState& wave,
                      MemorySystem& memory, std::span<std::byte> shared_memory,
                      uint64_t& executed) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  if (!info.is_atomic || instruction.operands.size() < 3) {
    return false;
  }
  const uint32_t bits = ValueWidth(info);
  if (bits != 16 && bits != 32 && bits != 64) {
    return false;
  }
  const uint32_t bytes = bits / 8u;
  if (instruction.encoding_id != 11 && instruction.encoding_id != 12) {
    return false;
  }

  const bool shared_segment = instruction.encoding_id == 11;
  const bool has_return = shared_segment ? info.atomic_return
                                         : instruction.atomic_returns;
  const auto& operands = instruction.operands;
  uint32_t address_index = 0;
  uint32_t offset_index = 1;
  uint32_t data_index = static_cast<uint32_t>(operands.size() - 1);
  // Operand position 0 is the return destination; use its register index.
  const uint32_t destination_index =
      has_return && !operands.empty() ? operands[0].index : 0u;
  bool has_scalar_base = false;
  uint32_t scalar_base_index = 0;
  if (shared_segment) {
    if (has_return) {
      address_index = 1;
      offset_index = 2;
    } else {
      address_index = 0;
      offset_index = 1;
    }
  } else if (has_return) {
    has_scalar_base = operands.size() == 5;
    address_index = has_scalar_base ? 2u : 1u;
    offset_index = has_scalar_base ? 3u : 2u;
    scalar_base_index = has_scalar_base ? 1u : 0u;
  } else {
    has_scalar_base = operands.size() == 4;
    address_index = has_scalar_base ? 1u : 0u;
    offset_index = has_scalar_base ? 2u : 1u;
    scalar_base_index = 0;
  }

  const std::string_view operation = info.atomic_op;
  const bool bf16 = HasBFloat16Type(info);
  bool is_float = operation.find("F16") != std::string_view::npos ||
                  operation.find("F32") != std::string_view::npos ||
                  operation.find("F64") != std::string_view::npos ||
                  operation.find("Bf16") != std::string_view::npos ||
                  operation.find("BF16") != std::string_view::npos;
  bool is_signed = operation.find("I32") != std::string_view::npos ||
                   operation.find("I64") != std::string_view::npos;
  bool cmpswap = operation.starts_with("Cmpswap");
  bool supported = cmpswap || operation.starts_with("Add") ||
                   operation.starts_with("Sub") || operation.starts_with("And") ||
                   operation.starts_with("Or") || operation.starts_with("Xor") ||
                   operation.starts_with("Min") || operation.starts_with("Max") ||
                   operation.starts_with("Swap") || operation.starts_with("Inc") ||
                   operation.starts_with("Dec");
  if (!supported) {
    return false;
  }
  // Hold the memory lock across the whole read-modify-write so atomics from
  // concurrently executing blocks cannot lose updates.
  std::lock_guard<std::recursive_mutex> atomic_lock(memory.mutex());
  auto read_register = [&](const DecodedOperand& operand, uint32_t offset,
                           uint32_t lane) {
    if (operand.kind == DecodedOperandKind::VectorReg) {
      return wave.r.at(operand.index + offset).at(lane);
    }
    if (operand.kind == DecodedOperandKind::ScalarReg) {
      return wave.s.at(operand.index + offset);
    }
    return operand.value;
  };
  auto to_double = [&](uint64_t value) {
    if (bits == 16) {
      return static_cast<double>(bf16 ? BFloat16ToFloat(static_cast<uint16_t>(value))
                                      : HalfToFloat(static_cast<uint16_t>(value)));
    }
    if (bits == 32) {
      return static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(value)));
    }
    return std::bit_cast<double>(value);
  };
  auto from_double = [&](double value) {
    if (bits == 16) {
      return bf16 ? static_cast<uint64_t>(
                        static_cast<uint16_t>(std::bit_cast<uint32_t>(
                                                  static_cast<float>(value)) >>
                                              16u))
                  : static_cast<uint64_t>(
                        FloatToHalf(static_cast<float>(value)));
    }
    if (bits == 32) {
      return static_cast<uint64_t>(
          std::bit_cast<uint32_t>(static_cast<float>(value)));
    }
    return std::bit_cast<uint64_t>(value);
  };

  for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
    if (!wave.xmsk.test(lane)) {
      continue;
    }
    const uint64_t scalar_base =
        has_scalar_base
            ? (wave.s.at(operands[scalar_base_index].index) |
               (wave.s.at(operands[scalar_base_index].index + 1) << 32u))
            : 0;
    const uint32_t address_reg = operands[address_index].index;
    const uint64_t vector_address =
        wave.r.at(address_reg).at(lane) |
        (has_scalar_base ? 0 : (wave.r.at(address_reg + 1).at(lane) << 32u));
    const uint64_t address = scalar_base + vector_address +
                             static_cast<uint64_t>(operands[offset_index].value);
    if (shared_segment) {
      if (shared_memory.empty() || address + bytes > shared_memory.size()) {
        throw std::runtime_error("xcore machine: shared atomic out of range");
      }
    }

    std::array<std::byte, 32> buffer{};
    if (shared_segment) {
      std::memcpy(buffer.data(), shared_memory.data() + address, bytes);
    } else {
      buffer = ReadGlobalBytes(memory, address, bytes);
    }
    uint64_t old_value = 0;
    std::memcpy(&old_value, buffer.data(), bytes);
    const uint64_t data =
        ReadLaneValue(operands[data_index], wave, lane, bits);

    uint64_t new_value = old_value;
    if (is_float) {
      const double lhs = to_double(old_value);
      const double rhs = to_double(data);
      if (operation.starts_with("Add")) {
        new_value = from_double(lhs + rhs);
      } else if (operation.starts_with("Max")) {
        new_value = from_double(std::max(lhs, rhs));
      } else if (operation.starts_with("Min")) {
        new_value = from_double(std::min(lhs, rhs));
      } else {
        return false;
      }
    } else if (cmpswap) {
      // Golden packing is src = DATA[0..], cmp = DATA[1..]: the replacement
      // comes first, the expected value second.
      uint64_t compare = 0;
      uint64_t replacement = 0;
      if (bits == 16) {
        replacement = read_register(operands[data_index], 0, lane) & 0xffffu;
        compare = read_register(operands[data_index], 1, lane) & 0xffffu;
      } else if (bits == 32) {
        replacement = read_register(operands[data_index], 0, lane);
        compare = read_register(operands[data_index], 1, lane);
      } else if (bits == 64) {
        replacement = read_register(operands[data_index], 0, lane) |
                      (read_register(operands[data_index], 1, lane) << 32u);
        compare = read_register(operands[data_index], 2, lane) |
                  (read_register(operands[data_index], 3, lane) << 32u);
      } else {
        return false;
      }
      new_value = old_value == compare ? replacement : old_value;
    } else if (operation.starts_with("Add")) {
      new_value = old_value + data;
    } else if (operation.starts_with("Sub")) {
      new_value = old_value - data;
    } else if (operation.starts_with("And")) {
      new_value = old_value & data;
    } else if (operation.starts_with("Or")) {
      new_value = old_value | data;
    } else if (operation.starts_with("Xor")) {
      new_value = old_value ^ data;
    } else if (operation.starts_with("Swap")) {
      new_value = data;
    } else if (operation.starts_with("Inc")) {
      new_value = old_value + 1u;
    } else if (operation.starts_with("Dec")) {
      new_value = old_value - 1u;
    } else if (operation.starts_with("Min")) {
      if (is_signed) {
        const int64_t lhs = static_cast<int64_t>(
            bits == 64 ? old_value
                       : static_cast<int32_t>(static_cast<uint32_t>(old_value)));
        const int64_t rhs = static_cast<int64_t>(
            bits == 64 ? data
                       : static_cast<int32_t>(static_cast<uint32_t>(data)));
        new_value = static_cast<uint64_t>(std::min(lhs, rhs));
      } else {
        new_value = std::min(old_value, data);
      }
    } else if (operation.starts_with("Max")) {
      if (is_signed) {
        const int64_t lhs = static_cast<int64_t>(
            bits == 64 ? old_value
                       : static_cast<int32_t>(static_cast<uint32_t>(old_value)));
        const int64_t rhs = static_cast<int64_t>(
            bits == 64 ? data
                       : static_cast<int32_t>(static_cast<uint32_t>(data)));
        new_value = static_cast<uint64_t>(std::max(lhs, rhs));
      } else {
        new_value = std::max(old_value, data);
      }
    } else {
      return false;
    }

    const uint64_t width_mask = WidthMask(bits);
    new_value &= width_mask;
    std::memcpy(buffer.data(), &new_value, bytes);
    if (shared_segment) {
      std::memcpy(shared_memory.data() + address, buffer.data(), bytes);
    } else {
      WriteGlobalBytes(memory, address, std::span<const std::byte>(buffer.data(), bytes));
    }
    if (has_return) {
      WriteLaneValue(wave, destination_index, lane, old_value, bits);
    }
  }
  ++executed;
  wave.pc += instruction.size_bytes;
  return true;
}

bool TryExecuteControl(const DecodedInstruction& instruction, WaveState& wave,
                       uint64_t& executed) {
  const XcoreOpcodeInfoDef& info = *instruction.info;
  if (info.opcode_class == XcoreOpcodeClass::Call) {
    if (!instruction.operands.empty() &&
        instruction.operands[0].kind == DecodedOperandKind::ScalarReg) {
      WriteScalarValue(wave, instruction.operands[0].index,
                       instruction.pc + instruction.size_bytes, 64);
    }
    if (instruction.branch_target_pc < 0) {
      wave.pc += instruction.size_bytes;
      ++executed;
      return true;
    }
    wave.pc = static_cast<uint64_t>(instruction.branch_target_pc);
    ++executed;
    return true;
  }
  if (info.is_branch) {
    const std::string_view mnemonic = instruction.mnemonic;
    bool take = true;
    if (mnemonic.find("XMSKZ") != std::string_view::npos) {
      take = wave.xmsk.none();
    } else if (mnemonic.find("XMSKNZ") != std::string_view::npos) {
      take = wave.xmsk.any();
    } else if (mnemonic.find("CMSKZ") != std::string_view::npos) {
      take = wave.cmsk == 0;
    } else if (mnemonic.find("SMSKZ") != std::string_view::npos) {
      take = wave.smsk == 0;
    } else if (mnemonic.find("CMSKNZ") != std::string_view::npos) {
      take = wave.cmsk != 0;
    } else if (mnemonic.find("SMSKNZ") != std::string_view::npos) {
      take = wave.smsk != 0;
    } else if (mnemonic.find("XMSKS") != std::string_view::npos) {
      take = wave.xmsk.any();
    } else if (mnemonic.find("CMSKS") != std::string_view::npos) {
      take = wave.cmsk != 0;
    } else if (mnemonic.find("SMSKS") != std::string_view::npos) {
      take = wave.smsk != 0;
    }
    if (take && instruction.branch_target_pc >= 0) {
      wave.pc = static_cast<uint64_t>(instruction.branch_target_pc);
    } else {
      wave.pc += instruction.size_bytes;
    }
    ++executed;
    return true;
  }
  if (info.is_sync || info.opcode_class == XcoreOpcodeClass::Barrier ||
      info.opcode_class == XcoreOpcodeClass::Arrive ||
      info.opcode_class == XcoreOpcodeClass::Control ||
      info.opcode_class == XcoreOpcodeClass::Special ||
      info.opcode_class == XcoreOpcodeClass::Timer ||
      info.opcode_class == XcoreOpcodeClass::CacheControl) {
    ++executed;
    wave.pc += instruction.size_bytes;
    return true;
  }
  return false;
}

void ExecuteInstruction(const DecodedInstruction& instruction,
                        WaveState& wave,
                        MemorySystem& memory,
                        std::span<std::byte> shared_memory,
                        std::span<std::byte> private_memory,
                        uint64_t& executed,
                        const SharedBankTiming* bank_timing = nullptr,
                        SharedBankStats* bank_stats = nullptr,
                        GvmTiming* gvm_timing = nullptr,
                        GvmStats* gvm_stats = nullptr) {
  if (instruction.has_shfl_extension &&
      TryExecuteAlu(instruction, wave, executed)) {
    return;
  }
  const auto& operands = instruction.operands;
  switch (instruction.opcode) {
    case Opcode::LDU_B32:
    case Opcode::LDU_B64:
    case Opcode::LDU_B128:
    case Opcode::LDU_B256: {
      if (operands.size() < 3) {
        throw std::runtime_error("xcore machine: malformed LDU");
      }
      const uint32_t dest = operands.at(0).index;
      const uint32_t base = operands.at(1).index;
      const int64_t offset = static_cast<int64_t>(operands.at(2).value);
      const uint32_t bytes = instruction.opcode == Opcode::LDU_B256 ? 32u
                            : instruction.opcode == Opcode::LDU_B128 ? 16u
                            : instruction.opcode == Opcode::LDU_B64 ? 8u
                                                                    : 4u;
      const uint64_t base_address =
          wave.s.at(base) | (wave.s.at(base + 1) << 32u);
      const uint64_t address = base_address + static_cast<uint64_t>(offset);
      std::array<std::byte, 256> buffer{};
      try {
        buffer = ReadPoolBytes(memory, address, bytes);
      } catch (const std::exception& error) {
        throw std::runtime_error(std::string(error.what()) + " at " +
                                 std::string(instruction.mnemonic) + " pc=0x" +
                                 std::to_string(instruction.pc) + " s" +
                                 std::to_string(base) + "=0x" +
                                 std::to_string(base_address));
      }
      for (uint32_t index = 0; index < bytes / 4; ++index) {
        uint32_t value = 0;
        std::memcpy(&value, buffer.data() + index * 4, sizeof(value));
        wave.s.at(dest + index) = value;
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::AND_B32: {
      const uint32_t dest = operands.at(0).index;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        wave.r.at(dest).at(lane) =
            ReadLane(operands.at(1), wave, lane) & ReadLane(operands.at(2), wave, lane);
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::ADD_U32: {
      const uint32_t dest = operands.at(0).index;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const uint32_t lhs =
            static_cast<uint32_t>(ReadLane(operands.at(1), wave, lane));
        const uint32_t rhs =
            static_cast<uint32_t>(ReadLane(operands.at(2), wave, lane));
        wave.r.at(dest).at(lane) = lhs + rhs;
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::ADD_F32: {
      const uint32_t dest = operands.at(0).index;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const float lhs = std::bit_cast<float>(
            static_cast<uint32_t>(ReadLane(operands.at(1), wave, lane)));
        const float rhs = std::bit_cast<float>(
            static_cast<uint32_t>(ReadLane(operands.at(2), wave, lane)));
        wave.r.at(dest).at(lane) = std::bit_cast<uint32_t>(lhs + rhs);
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::SAND_B32:
    case Opcode::SMUL_I32: {
      const uint32_t dest = operands.at(0).index;
      const uint64_t lhs = ReadScalar(operands.at(1), wave);
      const uint64_t rhs = ReadScalar(operands.at(2), wave);
      if (instruction.opcode == Opcode::SAND_B32) {
        wave.s.at(dest) = lhs & rhs;
      } else {
        wave.s.at(dest) = static_cast<uint32_t>(
            static_cast<int32_t>(static_cast<uint32_t>(lhs)) *
            static_cast<int32_t>(static_cast<uint32_t>(rhs)));
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::CMP_LT_I32: {
      const uint32_t dest = operands.at(0).index;
      uint64_t mask = 0;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const int32_t lhs =
            static_cast<int32_t>(ReadLane(operands.at(1), wave, lane));
        const int32_t rhs =
            static_cast<int32_t>(ReadLane(operands.at(2), wave, lane));
        if (lhs < rhs) {
          mask |= (1ull << lane);
        }
      }
      WriteMaskRegister(wave, dest, mask);
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::AND_XMSK: {
      const uint32_t dest = operands.at(0).index;
      const uint32_t src = operands.at(1).index;
      const uint64_t previous = wave.xmsk.to_ullong();
      WriteMaskRegister(wave, dest, previous);
      wave.xmsk &= std::bitset<64>(ReadMaskRegister(wave, src));
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::BRA_XMSKZ: {
      ++executed;
      if (wave.xmsk.none()) {
        wave.pc = static_cast<uint64_t>(instruction.branch_target_pc);
      } else {
        wave.pc += instruction.size_bytes;
      }
      return;
    }
    case Opcode::MAD_U32:
    case Opcode::MAD_I32: {
      // D0 (64-bit) = S0 (32-bit) * S1 (32-bit) + S2 (64-bit). S2 may be a
      // MTREG pair or a uniform STReg pair; it must not be truncated to 32
      // bits (compilers use the full pointer in address arithmetic).
      const bool unsigned_mad = instruction.opcode == Opcode::MAD_U32;
      const uint32_t dest = operands.at(0).index;
      uint64_t carry_mask = 0;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const uint32_t lhs_bits =
            static_cast<uint32_t>(ReadLane(operands.at(1), wave, lane));
        const uint32_t rhs_bits =
            static_cast<uint32_t>(ReadLane(operands.at(2), wave, lane));
        const uint64_t accumulator =
            ReadLaneValue(operands.at(3), wave, lane, 64);
        uint64_t value = 0;
        bool carry = false;
        if (unsigned_mad) {
          const uint64_t product =
              static_cast<uint64_t>(lhs_bits) * static_cast<uint64_t>(rhs_bits);
          value = product + accumulator;
          carry = value < product;
        } else {
          value = static_cast<uint64_t>(
              static_cast<int64_t>(static_cast<int32_t>(lhs_bits)) *
                  static_cast<int64_t>(static_cast<int32_t>(rhs_bits)) +
              static_cast<int64_t>(accumulator));
        }
        wave.r.at(dest).at(lane) = static_cast<uint32_t>(value & 0xffffffffu);
        wave.r.at(dest + 1).at(lane) = static_cast<uint32_t>(value >> 32u);
        if (carry) {
          carry_mask |= 1ull << lane;
        }
      }
      if (unsigned_mad) {
        // {cmsk_out, D0.u64} carries the 65-bit sum's bit 64.
        wave.cmsk = carry_mask;
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::LDG_B32: {
      // saddr form: operands are (dest, saddr, addr, offset); the generic
      // GVM path implements the scalar base pair.
      if (operands.size() > 1 &&
          operands.at(1).kind == DecodedOperandKind::ScalarReg) {
        if (TryExecuteMemory(instruction, wave, memory, shared_memory,
                             private_memory, executed, bank_timing, bank_stats,
                             gvm_timing, gvm_stats)) {
          return;
        }
        throw std::runtime_error("xcore machine: unsupported LDG saddr form");
      }
      const uint32_t dest = operands.at(0).index;
      const uint32_t address_reg = operands.at(1).index;
      const int64_t offset = static_cast<int64_t>(operands.at(2).value);
      std::array<uint64_t, 64> gvm_addresses;
      uint32_t gvm_address_count = 0;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const uint64_t address = (wave.r.at(address_reg).at(lane) |
                                  (wave.r.at(address_reg + 1).at(lane) << 32u)) +
                                 static_cast<uint64_t>(offset);
        if (gvm_stats != nullptr && gvm_address_count < gvm_addresses.size()) {
          gvm_addresses[gvm_address_count++] = address;
        }
        try {
          wave.r.at(dest).at(lane) = ReadGlobalU32(memory, address);
        } catch (const std::exception& error) {
          throw std::runtime_error(std::string(error.what()) + " pc=" +
                                   std::to_string(wave.pc) + " lane=" +
                                   std::to_string(lane));
        }
      }
      if (gvm_stats != nullptr && gvm_timing != nullptr) {
        gvm_stats->min_issue_cycles =
            std::max(gvm_stats->min_issue_cycles,
                     GvmIssueCycles(gvm_addresses.data(), gvm_address_count,
                                    4, true, *gvm_timing));
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::STG_B32: {
      // saddr form: operands are (saddr, addr, offset, data).
      if (!operands.empty() &&
          operands.at(0).kind == DecodedOperandKind::ScalarReg) {
        if (TryExecuteMemory(instruction, wave, memory, shared_memory,
                             private_memory, executed, bank_timing, bank_stats,
                             gvm_timing, gvm_stats)) {
          return;
        }
        throw std::runtime_error("xcore machine: unsupported STG saddr form");
      }
      const uint32_t address_reg = operands.at(0).index;
      const int64_t offset = static_cast<int64_t>(operands.at(1).value);
      const uint32_t data = operands.at(2).index;
      std::array<uint64_t, 64> gvm_addresses;
      uint32_t gvm_address_count = 0;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const uint64_t address = (wave.r.at(address_reg).at(lane) |
                                  (wave.r.at(address_reg + 1).at(lane) << 32u)) +
                                 static_cast<uint64_t>(offset);
        if (gvm_stats != nullptr && gvm_address_count < gvm_addresses.size()) {
          gvm_addresses[gvm_address_count++] = address;
        }
        WriteGlobalU32(memory, address,
                       static_cast<uint32_t>(wave.r.at(data).at(lane)));
      }
      if (gvm_stats != nullptr && gvm_timing != nullptr) {
        gvm_stats->min_issue_cycles =
            std::max(gvm_stats->min_issue_cycles,
                     GvmIssueCycles(gvm_addresses.data(), gvm_address_count,
                                    4, false, *gvm_timing));
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::MOV_B32: {
      const uint32_t dest = operands.at(0).index;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        wave.r.at(dest).at(lane) = ReadLane(operands.at(1), wave, lane);
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::FMKA_F32: {
      const uint32_t dest = operands.at(0).index;
      const uint32_t lhs_reg = operands.at(1).index;
      const uint32_t rhs_reg = operands.at(3).index;
      const float constant = std::bit_cast<float>(static_cast<uint32_t>(operands.at(2).value));
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const float lhs = std::bit_cast<float>(
            static_cast<uint32_t>(wave.r.at(lhs_reg).at(lane)));
        const float rhs = std::bit_cast<float>(
            static_cast<uint32_t>(wave.r.at(rhs_reg).at(lane)));
        // FMKA multiplies by a literal constant on the fused FMA unit.
        wave.r.at(dest).at(lane) =
            std::bit_cast<uint32_t>(std::fma(lhs, constant, rhs));
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::FMA_F32: {
      const uint32_t dest = operands.at(0).index;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const float src0 = std::bit_cast<float>(
            static_cast<uint32_t>(ReadLane(operands.at(1), wave, lane)));
        const float src1 = std::bit_cast<float>(
            static_cast<uint32_t>(ReadLane(operands.at(2), wave, lane)));
        const float src2 = std::bit_cast<float>(
            static_cast<uint32_t>(ReadLane(operands.at(3), wave, lane)));
        // Golden FMA_F32 is a fused multiply-add (single rounding, 0.5ULP).
        wave.r.at(dest).at(lane) =
            std::bit_cast<uint32_t>(std::fma(src0, src1, src2));
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::FMAC_F32: {
      const uint32_t dest = operands.at(0).index;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const float accumulator = std::bit_cast<float>(
            static_cast<uint32_t>(wave.r.at(dest).at(lane)));
        const float src0 = std::bit_cast<float>(
            static_cast<uint32_t>(ReadLane(operands.at(1), wave, lane)));
        const float src1 = std::bit_cast<float>(
            static_cast<uint32_t>(ReadLane(operands.at(2), wave, lane)));
        // FMAC accumulates into D0 on the fused multiply-add unit.
        wave.r.at(dest).at(lane) =
            std::bit_cast<uint32_t>(std::fma(src0, src1, accumulator));
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::SHL_ADD_U32:
    case Opcode::XADD_U32: {
      const uint32_t dest = operands.at(0).index;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const uint32_t src0 = static_cast<uint32_t>(
            ReadLane(operands.at(1), wave, lane));
        const uint32_t src1 = static_cast<uint32_t>(
            ReadLane(operands.at(2), wave, lane));
        const uint32_t src2 = static_cast<uint32_t>(
            ReadLane(operands.at(3), wave, lane));
        if (instruction.opcode == Opcode::SHL_ADD_U32) {
          wave.r.at(dest).at(lane) = (src1 << (src0 & 31u)) + src2;
        } else {
          wave.r.at(dest).at(lane) = (src0 ^ src1) + src2;
        }
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::SSHL1_ADD_U32:
    case Opcode::SSHL2_ADD_U32:
    case Opcode::SSHL3_ADD_U32:
    case Opcode::SSHL4_ADD_U32: {
      // The golden ISA classifies these as ShiftLeft, but each opcode carries
      // a fixed shift (1..4) and an addend: D0.u = (S0.u << k) + S1.u, with
      // SMSK holding the 32-bit carry out.
      const uint32_t dest = operands.at(0).index;
      const uint64_t lhs = ReadScalar(operands.at(1), wave);
      const uint64_t rhs = ReadScalar(operands.at(2), wave);
      const uint32_t shift =
          static_cast<uint32_t>(instruction.opcode) -
          static_cast<uint32_t>(Opcode::SSHL1_ADD_U32) + 1u;
      const uint64_t sum = (lhs << shift) + rhs;
      wave.s.at(dest) = static_cast<uint32_t>(sum);
      wave.smsk = sum > 0xffffffffu ? ~0ull : 0ull;
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::LDS_B32:
    case Opcode::STS_B32: {
      if (shared_memory.empty()) {
        throw std::runtime_error("xcore machine: no shared memory allocated");
      }
      if (instruction.opcode == Opcode::LDS_B32) {
        const uint32_t dest = operands.at(0).index;
        const uint32_t addr_reg = operands.at(1).index;
        const uint32_t offset = static_cast<uint32_t>(operands.at(2).value);
        std::array<uint32_t, 64> bank_addresses;
        uint32_t bank_address_count = 0;
        for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
          if (!wave.xmsk.test(lane)) {
            continue;
          }
          const uint64_t address =
              static_cast<uint32_t>(wave.r.at(addr_reg).at(lane)) + offset;
          if (bank_stats != nullptr && bank_address_count < bank_addresses.size()) {
            bank_addresses[bank_address_count++] = static_cast<uint32_t>(address);
          }
          if (address + 4 > shared_memory.size()) {
            throw std::runtime_error(
                "xcore machine: shared load out of range: address=" +
                std::to_string(address) + " size=" +
                std::to_string(shared_memory.size()) + " pc=" +
                std::to_string(wave.pc) + " lane=" + std::to_string(lane));
          }
          uint32_t value = 0;
          std::memcpy(&value, shared_memory.data() + address, sizeof(value));
          wave.r.at(dest).at(lane) = value;
        }
        if (bank_stats != nullptr && bank_timing != nullptr) {
          AddSharedBankConflict(bank_addresses.data(), bank_address_count,
                                *bank_timing, bank_stats);
        }
      } else {
        const uint32_t addr_reg = operands.at(0).index;
        const uint32_t offset = static_cast<uint32_t>(operands.at(1).value);
        const uint32_t data_reg = operands.at(2).index;
        std::array<uint32_t, 64> bank_addresses;
        uint32_t bank_address_count = 0;
        for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
          if (!wave.xmsk.test(lane)) {
            continue;
          }
          const uint64_t address =
              static_cast<uint32_t>(wave.r.at(addr_reg).at(lane)) + offset;
          if (bank_stats != nullptr && bank_address_count < bank_addresses.size()) {
            bank_addresses[bank_address_count++] = static_cast<uint32_t>(address);
          }
          if (address + 4 > shared_memory.size()) {
            throw std::runtime_error(
                "xcore machine: shared store out of range: address=" +
                std::to_string(address) + " size=" +
                std::to_string(shared_memory.size()));
          }
          const uint32_t value = static_cast<uint32_t>(wave.r.at(data_reg).at(lane));
          std::memcpy(shared_memory.data() + address, &value, sizeof(value));
        }
        if (bank_stats != nullptr && bank_timing != nullptr) {
          AddSharedBankConflict(bank_addresses.data(), bank_address_count,
                                *bank_timing, bank_stats);
        }
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::BARRIER: {
      ++executed;
      wave.pc += instruction.size_bytes;
      wave.at_barrier = true;
      return;
    }
    case Opcode::GET_PC: {
      // get_pc writes the address of the following instruction; device code
      // adds link-time offsets to it to reach globals such as .managed slots.
      if (operands.empty() ||
          operands[0].kind != DecodedOperandKind::ScalarReg) {
        throw std::runtime_error("xcore machine: malformed GET_PC");
      }
      WriteScalarValue(wave, operands[0].index,
                       wave.code_address + wave.pc + instruction.size_bytes, 64);
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::SET_PC: {
      // Device function calls pair get_pc with set_pc; the target is a model
      // code address in the same coordinate space get_pc returned.
      if (operands.empty() ||
          operands[0].kind != DecodedOperandKind::ScalarReg) {
        throw std::runtime_error("xcore machine: malformed SET_PC");
      }
      const uint64_t target = ReadScalarValue(operands[0], wave, 64);
      if (target < wave.code_address) {
        throw std::runtime_error("xcore machine: SET_PC below code base");
      }
      wave.pc = target - wave.code_address;
      ++executed;
      return;
    }
    case Opcode::TRAP: {
      // A trap aborts the wave before any following instruction executes.
      // Trap handlers are not modeled, so the wave simply exits.
      ++executed;
      wave.exited = true;
      return;
    }
    case Opcode::SNOP:
    case Opcode::ARRIVE: {
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::ENDK: {
      ++executed;
      wave.exited = true;
      return;
    }
    default:
      if (TryExecuteDataMovement(instruction, wave, executed)) {
        return;
      }
      if (TryExecuteMma(instruction, wave, executed)) {
        return;
      }
      if (TryExecuteAlu(instruction, wave, executed)) {
        return;
      }
      if (TryExecuteAtomic(instruction, wave, memory, shared_memory, executed)) {
        return;
      }
      if (TryExecuteMemory(instruction, wave, memory, shared_memory,
                           private_memory, executed, bank_timing, bank_stats,
                           gvm_timing, gvm_stats)) {
        return;
      }
      if (TryExecuteControl(instruction, wave, executed)) {
        return;
      }
      throw std::runtime_error("xcore machine: unsupported native opcode " +
                               std::string(instruction.mnemonic));
  }
}

// EnableSetupOfStregs bits (kernel_object_t +0x38).
constexpr uint32_t kSetupPrivateSegmentBuffer = 1u << 0;
constexpr uint32_t kSetupDispatchPtr = 1u << 1;
constexpr uint32_t kSetupQueuePtr = 1u << 2;
constexpr uint32_t kSetupKernargPtr = 1u << 3;
constexpr uint32_t kSetupFlatPrivateInit = 1u << 5;
constexpr uint32_t kSetupUnsupported =
    kSetupPrivateSegmentBuffer | (1u << 4) | (1u << 6) | (1u << 7) |
    (1u << 8) | (1u << 9);

/// Mirrors how C500 loads the kernel object setup values into STRegs:
/// enabled pointer setups occupy consecutive register pairs in bit order,
/// and WGID.x/y/z follow at s[user_streg_count].
void SetupScalarRegisters(WaveState& wave, const LaunchConfig& launch,
                          const KernelAddresses& addresses, uint32_t block_x,
                          uint32_t block_y, uint32_t block_z) {
  if ((launch.enable_setup_of_stregs & kSetupUnsupported) != 0) {
    throw std::runtime_error(
        "xcore machine: unsupported enable_setup_of_stregs bits");
  }
  uint32_t slot = 0;
  if ((launch.enable_setup_of_stregs & kSetupDispatchPtr) != 0) {
    WriteScalarValue(wave, slot, addresses.dispatch, 64);
    slot += 2;
  }
  if ((launch.enable_setup_of_stregs & kSetupQueuePtr) != 0) {
    slot += 2;  // queue pointer is not modeled
  }
  if ((launch.enable_setup_of_stregs & kSetupKernargPtr) != 0) {
    WriteScalarValue(wave, slot, addresses.kernarg, 64);
    slot += 2;
  }
  if ((launch.enable_setup_of_stregs & kSetupFlatPrivateInit) != 0) {
    // Flat private segment base; private memory is not modeled, so the
    // pair stays zero. The slot itself still shifts WGID placement.
    slot += 2;
  }
  const uint32_t wgid_base = launch.user_streg_count;
  if (launch.wgid_x_en) {
    wave.s.at(wgid_base) = block_x;
  }
  if (launch.wgid_y_en) {
    wave.s.at(wgid_base + 1) = block_y;
  }
  if (launch.wgid_z_en) {
    wave.s.at(wgid_base + 2) = block_z;
  }
}

/// Writes the HSA-style 64-byte kernel dispatch packet the kernel reads.
void WriteDispatchPacket(MemorySystem& memory, uint64_t dispatch,
                         const LaunchConfig& launch, uint64_t kernarg) {
  if (dispatch == 0) {
    return;
  }
  std::array<std::byte, 64> packet{};
  const auto put16 = [&](size_t offset, uint16_t value) {
    std::memcpy(packet.data() + offset, &value, sizeof(value));
  };
  const auto put32 = [&](size_t offset, uint32_t value) {
    std::memcpy(packet.data() + offset, &value, sizeof(value));
  };
  const auto put64 = [&](size_t offset, uint64_t value) {
    std::memcpy(packet.data() + offset, &value, sizeof(value));
  };
  const uint16_t dimensions =
      launch.block_dim_z > 1 ? 2u : (launch.block_dim_y > 1 ? 1u : 0u);
  put16(0, 1u);  // header.format = kernel dispatch
  put16(2, dimensions);
  put16(4, static_cast<uint16_t>(launch.block_dim_x));
  put16(6, static_cast<uint16_t>(launch.block_dim_y));
  put16(8, static_cast<uint16_t>(launch.block_dim_z));
  put16(10, 0);
  // HSA dispatch packets carry grid sizes in work-items, not work-groups.
  const uint64_t grid_items_x =
      static_cast<uint64_t>(launch.grid_dim_x) * launch.block_dim_x;
  const uint64_t grid_items_y =
      static_cast<uint64_t>(launch.grid_dim_y) * launch.block_dim_y;
  const uint64_t grid_items_z =
      static_cast<uint64_t>(launch.grid_dim_z) * launch.block_dim_z;
  if (grid_items_x > std::numeric_limits<uint32_t>::max() ||
      grid_items_y > std::numeric_limits<uint32_t>::max() ||
      grid_items_z > std::numeric_limits<uint32_t>::max()) {
    throw std::runtime_error("xcore machine: grid size exceeds dispatch packet");
  }
  put32(12, static_cast<uint32_t>(grid_items_x));
  put32(16, static_cast<uint32_t>(grid_items_y));
  put32(20, static_cast<uint32_t>(grid_items_z));
  put32(24, launch.private_segment_bytes);
  put32(28, launch.shared_memory_bytes);
  put64(32, 0);  // kernel_object: text is executed in place, no device VA
  put64(40, kernarg);
  put64(48, 0);
  put64(56, 0);
  memory.Write(MemoryPoolKind::Constant, dispatch, packet);
}

}  // namespace

MachineResult Machine::Run(std::span<const std::byte> text,
                           const LaunchConfig& launch,
                           const KernelAddresses& addresses,
                           MemorySystem& memory,
                           RunOptions options) const {
  MachineResult result;
  try {
    const BinaryDecoder decoder;
    const auto instructions = decoder.Decode(text, addresses.skip_zero_padding);
    if (instructions.empty()) {
      throw std::runtime_error("xcore machine: empty code image");
    }
    constexpr size_t kInvalidIndex = static_cast<size_t>(-1);
    std::vector<size_t> instruction_by_slot(text.size() / 8, kInvalidIndex);
    for (size_t index = 0; index < instructions.size(); ++index) {
      const size_t slot = static_cast<size_t>(instructions[index].pc / 8);
      if (slot >= instruction_by_slot.size()) {
        throw std::runtime_error("xcore machine: instruction slot out of range");
      }
      instruction_by_slot[slot] = index;
    }
    const uint64_t block_threads =
        static_cast<uint64_t>(launch.block_dim_x) * launch.block_dim_y *
        launch.block_dim_z;
    if (block_threads == 0) {
      throw std::runtime_error("xcore machine: empty block");
    }
    if (launch.block_dim_x > 1024 || launch.block_dim_y > 1024 ||
        launch.block_dim_z > 1024) {
      throw std::runtime_error(
          "xcore machine: block dimension exceeds 10-bit id field");
    }
    const uint64_t block_count =
        static_cast<uint64_t>(launch.grid_dim_x) * launch.grid_dim_y *
        launch.grid_dim_z;
    if (block_count == 0) {
      throw std::runtime_error("xcore machine: empty grid");
    }
    WriteDispatchPacket(memory, addresses.dispatch, launch, addresses.kernarg);
    TraceSink* const trace_sink = options.trace;
    std::mutex trace_mutex;
    auto EmitTrace = [&](TraceEvent event) {
      std::lock_guard<std::mutex> lock(trace_mutex);
      trace_sink->OnEvent(event);
    };
    auto WaveView = [](uint64_t block, uint32_t wave_index, uint64_t pc) {
      TraceWaveView view;
      view.block_id = static_cast<uint32_t>(block);
      view.wave_id = wave_index;
      view.pc = pc;
      return view;
    };
    const uint32_t waves_per_block =
        static_cast<uint32_t>((block_threads + 63u) / 64u);
    // A block owns its waves and shared memory; blocks are independent apart
    // from global memory, which is serialized by MemorySystem's mutex
    // (atomics hold it across the whole read-modify-write).
    auto run_block = [&](uint64_t linear_block) -> ExecutedBlock {
      uint64_t executed = 0;
      const uint32_t block_x =
          static_cast<uint32_t>(linear_block % launch.grid_dim_x);
      const uint32_t block_y = static_cast<uint32_t>(
          (linear_block / launch.grid_dim_x) % launch.grid_dim_y);
      const uint32_t block_z = static_cast<uint32_t>(
          linear_block /
          (static_cast<uint64_t>(launch.grid_dim_x) * launch.grid_dim_y));
      std::vector<std::byte> shared_memory(launch.shared_memory_bytes);
      std::vector<std::byte> private_memory(
          static_cast<size_t>(block_threads) *
          std::max<uint64_t>(1, launch.private_segment_bytes));
      std::vector<WaveState> waves(waves_per_block);
      std::vector<uint64_t> wave_steps(waves_per_block, 0);
      for (uint32_t wave_id = 0; wave_id < waves_per_block; ++wave_id) {
        WaveState& wave = waves[wave_id];
        const uint64_t first_thread = static_cast<uint64_t>(wave_id) * 64u;
        const uint64_t remaining = block_threads - first_thread;
        wave.thread_count =
            static_cast<uint32_t>(std::min<uint64_t>(64u, remaining));
        wave.private_thread_base = static_cast<uint32_t>(first_thread);
        wave.private_stride =
            std::max<uint64_t>(1, launch.private_segment_bytes);
        for (uint32_t lane = 0; lane < wave.thread_count; ++lane) {
          wave.xmsk.set(lane);
          // MTReg id packs each block dimension into a 10-bit field:
          // threadIdx.x | y << 10 | z << 20 (mxcc prologues unpack it with
          // and 0x3ff / bfe 10,10).
          const uint32_t tid = static_cast<uint32_t>(first_thread + lane);
          const uint32_t tid_x = tid % launch.block_dim_x;
          const uint32_t tid_y = (tid / launch.block_dim_x) % launch.block_dim_y;
          const uint32_t tid_z =
              tid / (launch.block_dim_x * launch.block_dim_y);
          wave.r.at(0).at(lane) =
              static_cast<uint64_t>(tid_x) | (static_cast<uint64_t>(tid_y) << 10u) |
              (static_cast<uint64_t>(tid_z) << 20u);
        }
        wave.code_address = addresses.code_address;
        wave.pc = addresses.entry_pc;
        SetupScalarRegisters(wave, launch, addresses, block_x, block_y,
                             block_z);
      }
      if (trace_sink != nullptr) {
        for (uint32_t wave_id = 0; wave_id < waves_per_block; ++wave_id) {
          EmitTrace(MakeTraceWaveLaunchEvent(WaveView(linear_block, wave_id, 0),
                                             0, "",
                                             TraceSlotModelKind::LogicalUnbounded));
        }
      }
      MachineCounters block_counters;
      while (true) {
        bool progressed = false;
        for (size_t wave_index = 0; wave_index < waves.size(); ++wave_index) {
          WaveState& wave = waves[wave_index];
          if (wave.exited || wave.at_barrier) {
            continue;
          }
          progressed = true;
          // Lockstep issue: one instruction per wave per scheduling round so
          // cross-wave read/write ordering matches the hardware's in-order
          // wave issue (e.g. phase reads in one wave precede another wave's
          // phase writes only when the compiler ordered them that way).
          if (wave.pc % 8 != 0) {
            throw std::runtime_error("xcore machine: misaligned pc");
          }
          const size_t slot = static_cast<size_t>(wave.pc / 8);
          if (slot >= instruction_by_slot.size() ||
              instruction_by_slot[slot] == kInvalidIndex) {
            throw std::runtime_error("xcore machine: pc out of range");
          }
          if (++wave_steps[wave_index] > kMaxStepsPerWave) {
            throw std::runtime_error("xcore machine: instruction step limit");
          }
          const DecodedInstruction& current =
              instructions[instruction_by_slot[slot]];
          const uint64_t step_cycle = wave_steps[wave_index];
          if (trace_sink != nullptr) {
            EmitTrace(MakeTraceWaveStepEvent(
                WaveView(linear_block, static_cast<uint32_t>(wave_index),
                         wave.pc),
                step_cycle, TraceSlotModelKind::LogicalUnbounded,
                std::string(current.mnemonic)));
          }
          ExecuteInstruction(current, wave, memory,
                             std::span<std::byte>(shared_memory.data(),
                                                  shared_memory.size()),
                             std::span<std::byte>(private_memory.data(),
                                                  private_memory.size()),
                             executed);
          CountExecutedInstruction(current, block_counters);
          if (trace_sink != nullptr &&
              (current.opcode == Opcode::ENDK || current.opcode == Opcode::TRAP)) {
            EmitTrace(MakeTraceWaveExitEvent(
                WaveView(linear_block, static_cast<uint32_t>(wave_index),
                         wave.pc),
                step_cycle, TraceSlotModelKind::LogicalUnbounded, wave.pc));
          }
          if (trace_sink != nullptr && current.opcode == Opcode::BARRIER) {
            EmitTrace(MakeTraceBarrierWaveEvent(
                WaveView(linear_block, static_cast<uint32_t>(wave_index),
                         wave.pc),
                step_cycle, TraceSlotModelKind::LogicalUnbounded, wave.pc));
          }
        }
        bool any_active = false;
        bool all_waiting = true;
        for (const WaveState& wave : waves) {
          if (wave.exited) {
            continue;
          }
          any_active = true;
          all_waiting = all_waiting && wave.at_barrier;
        }
        if (!any_active) {
          break;
        }
        if (all_waiting) {
          for (WaveState& wave : waves) {
            wave.at_barrier = false;
          }
          continue;
        }
        if (!progressed) {
          throw std::runtime_error("xcore machine: barrier deadlock");
        }
      }
      return ExecutedBlock{executed, block_counters};
    };
    if (options.cycle_mode) {
      const CycleTiming& timing = options.cycle;
      const uint64_t issue_width = std::max<uint64_t>(1u, timing.issue_width);
      const SharedBankTiming bank_timing{
          timing.shared_bank_count, timing.shared_bank_width_bytes,
          timing.shared_bank_free_lanes, timing.shared_bank_replay_cycles};
      const GvmTiming gvm_timing_base{
          timing.global_coalescing_model_enabled,
          timing.global_memory_line_bytes,
          timing.global_load_base_issue_cycles,
          timing.global_load_per_line_issue_cycles,
          timing.global_shared_bandwidth_bytes_per_cycle,
          timing.global_active_blocks,
          timing.global_store_base_issue_cycles,
          timing.global_store_per_line_milli_cycles,
          timing.global_store_shared_bandwidth_bytes_per_cycle,
          timing.global_queue_depth_bytes};
      uint64_t cycle = 0;
      uint64_t executed = 0;
      MachineCounters counters;
      const uint32_t ap_count = std::max<uint32_t>(1u, timing.ap_count);
      std::vector<uint64_t> ap_next(ap_count, 0);
      std::vector<bool> ap_used(ap_count, false);
      for (uint64_t linear_block = 0; linear_block < block_count;
           ++linear_block) {
        const uint32_t ap = static_cast<uint32_t>(linear_block % ap_count);
        cycle = ap_next[ap];
        if (ap_used[ap]) {
          cycle += timing.block_launch_cycles;
        }
        ap_used[ap] = true;
        GvmTiming block_gvm_timing = gvm_timing_base;
        block_gvm_timing.load_tokens =
            static_cast<double>(block_gvm_timing.queue_depth_bytes);
        block_gvm_timing.store_tokens =
            static_cast<double>(block_gvm_timing.queue_depth_bytes);
        block_gvm_timing.load_last_cycle = cycle;
        block_gvm_timing.store_last_cycle = cycle;
        block_gvm_timing.now = cycle;
        const uint32_t block_x =
            static_cast<uint32_t>(linear_block % launch.grid_dim_x);
        const uint32_t block_y = static_cast<uint32_t>(
            (linear_block / launch.grid_dim_x) % launch.grid_dim_y);
        const uint32_t block_z = static_cast<uint32_t>(
            linear_block /
            (static_cast<uint64_t>(launch.grid_dim_x) * launch.grid_dim_y));
        std::vector<std::byte> shared_memory(launch.shared_memory_bytes);
        std::vector<std::byte> private_memory(
            static_cast<size_t>(block_threads) *
            std::max<uint64_t>(1, launch.private_segment_bytes));
        std::vector<WaveState> waves(waves_per_block);
        std::vector<uint64_t> wave_steps(waves_per_block, 0);
        // One in-order issue stream per wave: the C500 k_mix probe shows
        // per-class costs are additive within a wave (8 FMKAs + 8 scalar
        // chains = 124.75 ticks/iteration vs 8*8 + 16*4 = 128). Per-class
        // overlap only happens across waves/PEUs, modeled by the PEU budget.
        std::vector<uint64_t> ready(waves_per_block, cycle);
        std::vector<std::deque<uint64_t>> gvm_pending(waves_per_block);
        std::vector<std::deque<uint64_t>> sl_pending(waves_per_block);
        std::vector<std::deque<uint64_t>> bsm_pending(waves_per_block);
        std::vector<WaveScoreboard> scoreboards(waves_per_block);
        for (uint32_t wave_id = 0; wave_id < waves_per_block; ++wave_id) {
          WaveState& wave = waves[wave_id];
          const uint64_t first_thread = static_cast<uint64_t>(wave_id) * 64u;
          const uint64_t remaining = block_threads - first_thread;
          wave.thread_count =
              static_cast<uint32_t>(std::min<uint64_t>(64u, remaining));
          wave.private_thread_base = static_cast<uint32_t>(first_thread);
          wave.private_stride =
              std::max<uint64_t>(1, launch.private_segment_bytes);
          for (uint32_t lane = 0; lane < wave.thread_count; ++lane) {
            wave.xmsk.set(lane);
            const uint32_t tid = static_cast<uint32_t>(first_thread + lane);
            const uint32_t tid_x = tid % launch.block_dim_x;
            const uint32_t tid_y =
                (tid / launch.block_dim_x) % launch.block_dim_y;
            const uint32_t tid_z =
                tid / (launch.block_dim_x * launch.block_dim_y);
            wave.r.at(0).at(lane) =
                static_cast<uint64_t>(tid_x) |
                (static_cast<uint64_t>(tid_y) << 10u) |
                (static_cast<uint64_t>(tid_z) << 20u);
          }
          wave.code_address = addresses.code_address;
          wave.pc = addresses.entry_pc;
          SetupScalarRegisters(wave, launch, addresses, block_x, block_y,
                               block_z);
        }
        const uint32_t residency_peu_count =
            std::max<uint32_t>(1u, timing.peu_per_ap);
        const uint32_t residency_limit =
            residency_peu_count > 1 ? timing.max_active_waves_per_peu : 0;
        std::vector<bool> wave_started(waves_per_block, true);
        if (residency_limit > 0) {
          for (uint32_t wave_id = 0; wave_id < waves_per_block; ++wave_id) {
            if (wave_id / residency_peu_count >= residency_limit) {
              wave_started[wave_id] = false;
            }
          }
        }
        if (trace_sink != nullptr) {
          for (uint32_t wave_id = 0; wave_id < waves_per_block; ++wave_id) {
            if (!wave_started[wave_id]) {
              continue;
            }
            EmitTrace(MakeTraceWaveLaunchEvent(
                WaveView(linear_block, wave_id, 0), cycle, "",
                TraceSlotModelKind::LogicalUnbounded));
          }
        }
        auto wait_target = [&cycle](std::deque<uint64_t>& queue,
                                    uint64_t level) -> uint64_t {
          while (!queue.empty() && queue.front() <= cycle) {
            queue.pop_front();
          }
          if (queue.size() <= level) {
            return cycle;
          }
          return queue[queue.size() - 1 - static_cast<size_t>(level)];
        };
        size_t next_wave = 0;
        std::vector<uint32_t> active_per_peu(residency_peu_count, 0);
        while (true) {
          if (residency_limit > 0) {
            std::fill(active_per_peu.begin(), active_per_peu.end(), 0);
            for (size_t w = 0; w < waves.size(); ++w) {
              if (wave_started[w] && !waves[w].exited) {
                ++active_per_peu[w % residency_peu_count];
              }
            }
            for (size_t w = 0; w < waves.size(); ++w) {
              if (wave_started[w] || waves[w].exited) {
                continue;
              }
              const size_t peu = w % residency_peu_count;
              if (active_per_peu[peu] < residency_limit) {
                wave_started[w] = true;
                ready[w] = cycle;
                ++active_per_peu[peu];
                if (trace_sink != nullptr) {
                  EmitTrace(MakeTraceWaveLaunchEvent(
                      WaveView(linear_block, static_cast<uint32_t>(w), 0),
                      cycle, "", TraceSlotModelKind::LogicalUnbounded));
                }
              }
            }
          }
          bool any_active = false;
          bool all_waiting = true;
          bool has_pending = false;
          for (size_t w = 0; w < waves.size(); ++w) {
            if (waves[w].exited) {
              continue;
            }
            any_active = true;
            if (!wave_started[w]) {
              has_pending = true;
              continue;
            }
            if (!waves[w].at_barrier) {
              all_waiting = false;
            }
          }
          if (!any_active) {
            break;
          }
          if (has_pending && all_waiting) {
            // A block-wide barrier needs every wave resident; start the rest
            // so they can execute up to the barrier.
            for (size_t w = 0; w < waves.size(); ++w) {
              if (waves[w].exited || wave_started[w]) {
                continue;
              }
              wave_started[w] = true;
              ready[w] = cycle;
              if (trace_sink != nullptr) {
                EmitTrace(MakeTraceWaveLaunchEvent(
                    WaveView(linear_block, static_cast<uint32_t>(w), 0), cycle,
                    "", TraceSlotModelKind::LogicalUnbounded));
              }
            }
            continue;
          }
          if (all_waiting) {
            uint64_t release = cycle;
            for (size_t w = 0; w < waves.size(); ++w) {
              if (!waves[w].exited) {
                release = std::max(release, ready[w]);
              }
            }
            release += timing.barrier_cycles;
            for (size_t w = 0; w < waves.size(); ++w) {
              if (!waves[w].exited) {
                waves[w].at_barrier = false;
                ready[w] = release;
              }
            }
            cycle = std::max(cycle, release);
            continue;
          }
          bool issued_any = false;
          bool limited_only = false;
          std::vector<uint32_t> peu_issued(residency_peu_count, 0);
          std::vector<std::array<uint32_t, kIssueClassCount>> peu_class_issued(
              residency_peu_count);
          for (uint64_t issue = 0; issue < issue_width; ++issue) {
            bool found = false;
            for (size_t offset = 0; offset < waves.size(); ++offset) {
              const size_t w = (next_wave + offset) % waves.size();
              WaveState& wave = waves[w];
              if (wave.exited || wave.at_barrier || !wave_started[w] ||
                  ready[w] > cycle) {
                continue;
              }
              if (wave.pc % 8 != 0) {
                throw std::runtime_error("xcore machine: misaligned pc");
              }
              const size_t slot = static_cast<size_t>(wave.pc / 8);
              if (slot >= instruction_by_slot.size() ||
                  instruction_by_slot[slot] == kInvalidIndex) {
                throw std::runtime_error("xcore machine: pc out of range");
              }
              const DecodedInstruction& current =
                  instructions[instruction_by_slot[slot]];
              const bool control =
                  current.opcode == Opcode::ARRIVE ||
                  current.opcode == Opcode::BARRIER;
              const InstructionTiming issue_timing =
                  control ? InstructionTiming{}
                          : ResolveInstructionTiming(current, timing);
              const size_t peu = w % residency_peu_count;
              if (!control) {
                const size_t cls =
                    static_cast<size_t>(issue_timing.issue_class);
                const uint64_t source_ready =
                    SourceReadyCycle(current, scoreboards[w]);
                if (source_ready > cycle) {
                  ready[w] = std::max(ready[w], source_ready);
                  continue;
                }
                if (peu_issued[peu] >=
                    std::max<uint32_t>(1u, timing.peu_issue_width)) {
                  limited_only = true;
                  continue;
                }
                const uint32_t limit = IssueLimitForClass(
                    timing.issue_limits, issue_timing.issue_class);
                if (peu_class_issued[peu][cls] >= limit) {
                  limited_only = true;
                  continue;
                }
              }
              if (++wave_steps[w] > kMaxStepsPerWave) {
                throw std::runtime_error(
                    "xcore machine: instruction step limit");
              }
              if (trace_sink != nullptr) {
                EmitTrace(MakeTraceWaveStepEvent(
                    WaveView(linear_block, static_cast<uint32_t>(w), wave.pc),
                    cycle, TraceSlotModelKind::LogicalUnbounded,
                    std::string(current.mnemonic)));
              }
              if (current.opcode == Opcode::ARRIVE) {
                uint64_t lconst = 0;
                for (const DecodedOperand& operand : current.operands) {
                  if (operand.kind == DecodedOperandKind::Immediate) {
                    lconst = operand.value;
                  }
                }
                uint64_t target = cycle;
                if ((lconst & (1ull << 6)) != 0) {
                  target = std::max(
                      target, wait_target(gvm_pending[w], lconst & 0x3fu));
                }
                if ((lconst & (1ull << 12)) != 0) {
                  target = std::max(
                      target,
                      wait_target(bsm_pending[w], (lconst >> 7u) & 0xfu));
                }
                if ((lconst & (1ull << 13)) != 0) {
                  target = std::max(target, wait_target(sl_pending[w], 0));
                }
                ready[w] = std::max(cycle, target);
                wave.pc += current.size_bytes;
                ++executed;
              } else if (current.opcode == Opcode::BARRIER) {
                if (trace_sink != nullptr) {
                  EmitTrace(MakeTraceBarrierWaveEvent(
                      WaveView(linear_block, static_cast<uint32_t>(w), wave.pc),
                      cycle, TraceSlotModelKind::LogicalUnbounded, wave.pc));
                }
                wave.at_barrier = true;
                ready[w] = cycle;
                wave.pc += current.size_bytes;
                ++executed;
                ++counters.barriers;
              } else {
                SharedBankStats bank_stats{};
                GvmStats gvm_stats{};
                block_gvm_timing.now = cycle;
                const uint64_t pc_before = wave.pc;
                ExecuteInstruction(
                    current, wave, memory,
                    std::span<std::byte>(shared_memory.data(),
                                         shared_memory.size()),
                    std::span<std::byte>(private_memory.data(),
                                         private_memory.size()),
                    executed, &bank_timing,
                    timing.shared_bank_model_enabled ? &bank_stats : nullptr,
                    &block_gvm_timing,
                    timing.global_coalescing_model_enabled ? &gvm_stats
                                                           : nullptr);
                CountExecutedInstruction(current, counters);
                if (trace_sink != nullptr &&
                    (current.opcode == Opcode::ENDK ||
                     current.opcode == Opcode::TRAP)) {
                  EmitTrace(MakeTraceWaveExitEvent(
                      WaveView(linear_block, static_cast<uint32_t>(w), wave.pc),
                      cycle, TraceSlotModelKind::LogicalUnbounded, wave.pc));
                }
                if (current.encoding_id == 4) {
                  sl_pending[w].push_back(cycle + timing.scalar_load_latency);
                } else if (current.encoding_id == 11) {
                  bsm_pending[w].push_back(cycle +
                                           timing.shared_memory_latency);
                } else if (current.encoding_id == 12) {
                  gvm_pending[w].push_back(cycle +
                                           timing.global_memory_latency);
                }
                if (issue_timing.result_latency > 0) {
                  MarkDestReady(current, cycle + issue_timing.result_latency,
                                scoreboards[w]);
                }
                ++peu_issued[peu];
                ++peu_class_issued[peu]
                                   [static_cast<size_t>(
                                       issue_timing.issue_class)];
                uint64_t wave_issue_cycles = issue_timing.issue_cycles;
                const uint32_t peu_count =
                    std::max<uint32_t>(1u, timing.peu_per_ap);
                // Scalar/branch/special units are per wave and do not slow
                // when another wave shares the PEU (C500 scalar512: both waves
                // ~2790 ticks); vector and memory classes do (LDS 14.3k ->
                // 21.4k, FMKA 5.9k -> 9.8k).
                uint32_t rank_step_percent = 0;
                switch (issue_timing.issue_class) {
                  case IssueClass::VectorAlu:
                    rank_step_percent = timing.peu_vector_rank_step_percent;
                    break;
                  case IssueClass::VectorMemory:
                  case IssueClass::SharedMemory:
                    rank_step_percent = timing.peu_memory_rank_step_percent;
                    break;
                  case IssueClass::Sfu:
                    rank_step_percent = timing.peu_sfu_rank_step_percent;
                    break;
                  case IssueClass::Mma:
                    rank_step_percent = timing.peu_mma_rank_step_percent;
                    break;
                  default:
                    rank_step_percent = 0;
                    break;
                }
                if (peu_count > 1 && rank_step_percent > 0) {
                  uint32_t rank = 0;
                  for (size_t other = 0; other < waves.size(); ++other) {
                    if (other == w || waves[other].exited) {
                      continue;
                    }
                    if (other % peu_count == peu && other < w) {
                      ++rank;
                    }
                  }
                  if (rank > 0) {
                    wave_issue_cycles =
                        wave_issue_cycles *
                        (100u + rank * rank_step_percent) / 100u;
                  }
                }
                wave_issue_cycles += bank_stats.conflict_cycles;
                wave_issue_cycles = std::max(wave_issue_cycles,
                                             gvm_stats.min_issue_cycles);
                const bool branch_taken =
                    issue_timing.issue_class == IssueClass::Branch &&
                    wave.pc != pc_before + current.size_bytes;
                if (branch_taken) {
                  wave_issue_cycles += timing.branch_taken_cycles;
                }
                ready[w] = cycle + wave_issue_cycles;
              }
              next_wave = (w + 1) % waves.size();
              found = true;
              break;
            }
            if (!found) {
              break;
            }
            issued_any = true;
          }
          if (issued_any || limited_only) {
            // Class issue limits reset next cycle; eligible-but-limited waves
            // simply wait one cycle instead of stalling the whole block.
            ++cycle;
          } else {
            uint64_t next_cycle = std::numeric_limits<uint64_t>::max();
            for (size_t w = 0; w < waves.size(); ++w) {
              if (waves[w].exited || waves[w].at_barrier ||
                  !wave_started[w]) {
                continue;
              }
              next_cycle = std::min(next_cycle, ready[w]);
            }
            if (next_cycle == std::numeric_limits<uint64_t>::max() ||
                next_cycle <= cycle) {
              throw std::runtime_error("xcore machine: cycle deadlock");
            }
            cycle = next_cycle;
          }
        }
        ap_next[ap] = cycle;
      }
      result.instructions_executed = executed;
      result.cycles_executed =
          *std::max_element(ap_next.begin(), ap_next.end());
      result.counters = counters;
    } else {
      const uint32_t workers = std::max<uint32_t>(1u, options.worker_threads);
      if (workers <= 1 || block_count <= 1) {
        for (uint64_t linear_block = 0; linear_block < block_count;
             ++linear_block) {
          const ExecutedBlock outcome = run_block(linear_block);
          result.instructions_executed += outcome.executed;
          result.counters.Add(outcome.counters);
        }
      } else {
        auto& pool = GlobalFunctionalWorkerPool::Instance();
        const uint32_t actual_workers = static_cast<uint32_t>(
            std::min<uint64_t>(workers, block_count));
        pool.EnsureWorkerCount(actual_workers);
        std::atomic<uint64_t> next_block{0};
        std::atomic<bool> failed{false};
        std::mutex result_mutex;
        std::exception_ptr failure;
        uint64_t total_executed = 0;
        MachineCounters total_counters;
        std::vector<std::future<void>> futures;
        futures.reserve(actual_workers);
        for (uint32_t worker = 0; worker < actual_workers; ++worker) {
          futures.push_back(pool.Submit([&] {
            while (!failed.load(std::memory_order_relaxed)) {
              const uint64_t index =
                  next_block.fetch_add(1, std::memory_order_relaxed);
              if (index >= block_count) {
                break;
              }
              try {
                const ExecutedBlock outcome = run_block(index);
                std::lock_guard<std::mutex> lock(result_mutex);
                total_executed += outcome.executed;
                total_counters.Add(outcome.counters);
              } catch (...) {
                failed.store(true, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lock(result_mutex);
                if (failure == nullptr) {
                  failure = std::current_exception();
                }
              }
            }
          }));
        }
        for (auto& future : futures) {
          future.get();
        }
        result.instructions_executed = total_executed;
        result.counters.Add(total_counters);
        if (failure != nullptr) {
          std::rethrow_exception(failure);
        }
      }
    }
  } catch (const std::exception& error) {
    result.ok = false;
    result.error = error.what();
  }
  return result;
}

}  // namespace gpu_model::xcore
