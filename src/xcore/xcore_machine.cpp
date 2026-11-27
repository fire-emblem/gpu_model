#include "xcore/xcore_machine.h"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "instruction/decode/xcore/xcore_binary_decoder.h"
#include "state/memory/memory_system.h"

namespace gpu_model::xcore {

namespace {

constexpr uint32_t kMaxStepsPerWave = 1u << 20;

struct WaveState {
  std::array<uint64_t, 128> s{};
  std::array<std::array<uint64_t, 64>, 256> r{};
  std::bitset<64> xmsk;
  uint32_t thread_count = 0;
  uint64_t pc = 0;
  bool exited = false;
};

uint64_t ReadLane(const DecodedOperand& operand, const WaveState& wave, uint32_t lane) {
  switch (operand.kind) {
    case DecodedOperandKind::ScalarReg:
      return wave.s.at(operand.index);
    case DecodedOperandKind::VectorReg:
      return wave.r.at(operand.index).at(lane);
    case DecodedOperandKind::Immediate:
      return operand.value;
    case DecodedOperandKind::MaskReg:
      break;
  }
  throw std::runtime_error("xcore machine: unsupported vector operand kind");
}

uint64_t ReadScalar(const DecodedOperand& operand, const WaveState& wave) {
  switch (operand.kind) {
    case DecodedOperandKind::ScalarReg:
      return wave.s.at(operand.index);
    case DecodedOperandKind::Immediate:
      return operand.value;
    case DecodedOperandKind::VectorReg:
    case DecodedOperandKind::MaskReg:
      break;
  }
  throw std::runtime_error("xcore machine: unsupported scalar operand kind");
}

std::array<std::byte, 256> ReadPoolBytes(MemorySystem& memory,
                                         uint64_t address,
                                         uint32_t bytes) {
  if (bytes == 0 || bytes > 256) {
    throw std::runtime_error("xcore machine: unsupported LDU width");
  }
  std::array<std::byte, 256> buffer{};
  for (const auto pool : {MemoryPoolKind::Kernarg, MemoryPoolKind::Constant,
                          MemoryPoolKind::RawData, MemoryPoolKind::Managed,
                          MemoryPoolKind::Global, MemoryPoolKind::Code}) {
    if (!memory.HasRange(pool, address, bytes)) {
      continue;
    }
    memory.Read(pool, address, std::span<std::byte>(buffer.data(), bytes));
    return buffer;
  }
  throw std::runtime_error("xcore machine: LDU address is not mapped");
}

uint32_t ReadGlobalU32(MemorySystem& memory, uint64_t address) {
  std::array<std::byte, 4> bytes{};
  memory.ReadGlobal(address, std::span<std::byte>(bytes.data(), bytes.size()));
  uint32_t value = 0;
  std::memcpy(&value, bytes.data(), sizeof(value));
  return value;
}

void WriteGlobalU32(MemorySystem& memory, uint64_t address, uint32_t value) {
  std::array<std::byte, 4> bytes{};
  std::memcpy(bytes.data(), &value, sizeof(value));
  memory.WriteGlobal(address, std::span<const std::byte>(bytes.data(), bytes.size()));
}

void ExecuteInstruction(const DecodedInstruction& instruction,
                        WaveState& wave,
                        MemorySystem& memory,
                        std::span<std::byte> shared_memory,
                        uint64_t& executed) {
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
      const uint64_t address = wave.s.at(base) + static_cast<uint64_t>(offset);
      const auto buffer = ReadPoolBytes(memory, address, bytes);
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
      wave.s.at(dest) = mask;
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::AND_XMSK: {
      const uint32_t dest = operands.at(0).index;
      const uint32_t src = operands.at(1).index;
      const uint64_t previous = wave.xmsk.to_ullong();
      wave.s.at(dest) = previous;
      wave.xmsk &= std::bitset<64>(wave.s.at(src));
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
    case Opcode::MAD_I32: {
      const uint32_t dest = operands.at(0).index;
      const uint32_t acc_index = operands.at(3).index;
      const uint64_t accumulator =
          wave.s.at(acc_index) | (wave.s.at(acc_index + 1) << 32u);
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const int32_t lhs =
            static_cast<int32_t>(ReadLane(operands.at(1), wave, lane));
        const int32_t rhs =
            static_cast<int32_t>(ReadLane(operands.at(2), wave, lane));
        const int64_t value = static_cast<int64_t>(lhs) * rhs +
                              static_cast<int64_t>(accumulator);
        wave.r.at(dest).at(lane) =
            static_cast<uint32_t>(static_cast<uint64_t>(value) & 0xffffffffu);
        wave.r.at(dest + 1).at(lane) =
            static_cast<uint32_t>(static_cast<uint64_t>(value) >> 32u);
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::LDG_B32: {
      const uint32_t dest = operands.at(0).index;
      const uint32_t address_reg = operands.at(1).index;
      const int64_t offset = static_cast<int64_t>(operands.at(2).value);
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const uint64_t address = (wave.r.at(address_reg).at(lane) |
                                  (wave.r.at(address_reg + 1).at(lane) << 32u)) +
                                 static_cast<uint64_t>(offset);
        wave.r.at(dest).at(lane) = ReadGlobalU32(memory, address);
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::STG_B32: {
      const uint32_t address_reg = operands.at(0).index;
      const int64_t offset = static_cast<int64_t>(operands.at(1).value);
      const uint32_t data = operands.at(2).index;
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const uint64_t address = (wave.r.at(address_reg).at(lane) |
                                  (wave.r.at(address_reg + 1).at(lane) << 32u)) +
                                 static_cast<uint64_t>(offset);
        WriteGlobalU32(memory, address,
                       static_cast<uint32_t>(wave.r.at(data).at(lane)));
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
        wave.r.at(dest).at(lane) = std::bit_cast<uint32_t>(lhs * constant + rhs);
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
        wave.r.at(dest).at(lane) = std::bit_cast<uint32_t>(src0 * src1 + src2);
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
        wave.r.at(dest).at(lane) = std::bit_cast<uint32_t>(src0 * src1 + accumulator);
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
    case Opcode::ATOM_GLOBAL_ADD_I32:
    case Opcode::ATOM_GLOBAL_ADD_U32: {
      const uint32_t rdst = operands.at(0).index;
      const uint32_t saddr = operands.at(1).index;
      const uint32_t addr_reg = operands.at(2).index;
      const int64_t offset = static_cast<int64_t>(operands.at(3).value);
      const uint32_t data_reg = operands.at(4).index;
      const uint64_t scalar_base =
          wave.s.at(saddr) | (wave.s.at(saddr + 1) << 32u);
      for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
        if (!wave.xmsk.test(lane)) {
          continue;
        }
        const uint64_t vector_offset =
            wave.r.at(addr_reg).at(lane) |
            (wave.r.at(addr_reg + 1).at(lane) << 32u);
        const uint64_t address =
            scalar_base + vector_offset + static_cast<uint64_t>(offset);
        const uint32_t old_value = ReadGlobalU32(memory, address);
        const uint32_t data = static_cast<uint32_t>(wave.r.at(data_reg).at(lane));
        WriteGlobalU32(memory, address, old_value + data);
        wave.r.at(rdst).at(lane) = old_value;
      }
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
        for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
          if (!wave.xmsk.test(lane)) {
            continue;
          }
          const uint64_t address =
              static_cast<uint32_t>(wave.r.at(addr_reg).at(lane)) + offset;
          if (address + 4 > shared_memory.size()) {
            throw std::runtime_error("xcore machine: shared load out of range");
          }
          uint32_t value = 0;
          std::memcpy(&value, shared_memory.data() + address, sizeof(value));
          wave.r.at(dest).at(lane) = value;
        }
      } else {
        const uint32_t addr_reg = operands.at(0).index;
        const uint32_t offset = static_cast<uint32_t>(operands.at(1).value);
        const uint32_t data_reg = operands.at(2).index;
        for (uint32_t lane = 0; lane < wave.thread_count && lane < 64; ++lane) {
          if (!wave.xmsk.test(lane)) {
            continue;
          }
          const uint64_t address =
              static_cast<uint32_t>(wave.r.at(addr_reg).at(lane)) + offset;
          if (address + 4 > shared_memory.size()) {
            throw std::runtime_error("xcore machine: shared store out of range");
          }
          const uint32_t value = static_cast<uint32_t>(wave.r.at(data_reg).at(lane));
          std::memcpy(shared_memory.data() + address, &value, sizeof(value));
        }
      }
      ++executed;
      wave.pc += instruction.size_bytes;
      return;
    }
    case Opcode::BARRIER:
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
      throw std::runtime_error("xcore machine: unsupported native opcode " +
                               std::string(instruction.mnemonic));
  }
}

}  // namespace

MachineResult Machine::Run(std::span<const std::byte> text,
                           const LaunchConfig& launch,
                           const KernelAddresses& addresses,
                           MemorySystem& memory) const {
  MachineResult result;
  try {
    const BinaryDecoder decoder;
    const auto instructions = decoder.Decode(text);
    if (instructions.empty()) {
      throw std::runtime_error("xcore machine: empty code image");
    }
    const uint32_t waves_per_block =
        (launch.block_dim_x + 63u) / 64u;
    for (uint32_t block = 0; block < launch.grid_dim_x; ++block) {
      std::vector<std::byte> shared_memory(launch.shared_memory_bytes);
      for (uint32_t wave_id = 0; wave_id < waves_per_block; ++wave_id) {
        WaveState wave;
        const uint32_t first_thread = wave_id * 64u;
        wave.thread_count = launch.block_dim_x > first_thread
                                ? std::min<uint32_t>(64u, launch.block_dim_x - first_thread)
                                : 0u;
        if (wave.thread_count == 0) {
          break;
        }
        for (uint32_t lane = 0; lane < wave.thread_count; ++lane) {
          wave.xmsk.set(lane);
          wave.r.at(0).at(lane) = first_thread + lane;
        }
        wave.s.at(0) = addresses.dispatch;
        wave.s.at(2) = addresses.kernarg;
        wave.s.at(6) = block;
        wave.pc = 0;
        uint32_t steps = 0;
        while (!wave.exited) {
          if (wave.pc % 8 != 0) {
            throw std::runtime_error("xcore machine: misaligned pc");
          }
          const size_t index = static_cast<size_t>(wave.pc / 8);
          if (index >= instructions.size()) {
            throw std::runtime_error("xcore machine: pc out of range");
          }
          if (++steps > kMaxStepsPerWave) {
            throw std::runtime_error("xcore machine: instruction step limit");
          }
          ExecuteInstruction(instructions[index], wave, memory,
                             std::span<std::byte>(shared_memory.data(),
                                                  shared_memory.size()),
                             result.instructions_executed);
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
