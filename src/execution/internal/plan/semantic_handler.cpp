#include "execution/internal/plan/semantic_handler.h"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gpu_model {

namespace {

int64_t AsSigned(uint64_t value) {
  return static_cast<int64_t>(value);
}

uint32_t RequireVectorReg(const Operand& operand) {
  if (operand.kind != OperandKind::Register || operand.reg.file != RegisterFile::Vector) {
    throw std::invalid_argument("expected vector register operand");
  }
  return operand.reg.index;
}

std::pair<uint32_t, uint32_t> RequireVectorRange(const Operand& operand) {
  if (operand.kind != OperandKind::RegisterRange || operand.reg.file != RegisterFile::Vector ||
      operand.reg_count == 0) {
    throw std::invalid_argument("expected vector register range operand");
  }
  return {operand.reg.index, operand.reg.index + operand.reg_count - 1};
}

uint32_t RequireScalarReg(const Operand& operand) {
  if (operand.kind != OperandKind::Register || operand.reg.file != RegisterFile::Scalar) {
    throw std::invalid_argument("expected scalar register operand");
  }
  return operand.reg.index;
}

std::pair<uint32_t, uint32_t> RequireScalarRange(const Operand& operand) {
  if (operand.kind != OperandKind::RegisterRange || operand.reg.file != RegisterFile::Scalar ||
      operand.reg_count == 0) {
    throw std::invalid_argument("expected scalar register range operand");
  }
  return {operand.reg.index, operand.reg.index + operand.reg_count - 1};
}

uint32_t LocalLinearId(const WaveContext& wave, uint32_t lane) {
  return wave.wave_id * kWaveSize + lane;
}

uint32_t LocalIdY(const WaveContext& wave, const LaunchConfig& config, uint32_t lane) {
  return (LocalLinearId(wave, lane) / config.block_dim_x) % config.block_dim_y;
}

uint32_t LocalIdZ(const WaveContext& wave, const LaunchConfig& config, uint32_t lane) {
  return LocalLinearId(wave, lane) / (config.block_dim_x * config.block_dim_y);
}

uint64_t ReadScalarOperand(const Operand& operand, const WaveContext& wave) {
  switch (operand.kind) {
    case OperandKind::Immediate:
    case OperandKind::ArgumentIndex:
    case OperandKind::BranchTarget:
      return operand.immediate;
    case OperandKind::Register:
      if (operand.reg.file != RegisterFile::Scalar) {
        throw std::invalid_argument("expected scalar register operand");
      }
      return wave.sgpr.Read(operand.reg.index);
    case OperandKind::RegisterRange:
      if (operand.reg.file != RegisterFile::Scalar) {
        throw std::invalid_argument("expected scalar register operand");
      }
      return wave.sgpr.Read(operand.reg.index);
    case OperandKind::None:
      break;
  }
  throw std::invalid_argument("unsupported scalar operand kind");
}

uint64_t ReadVectorLaneOperand(const Operand& operand, const WaveContext& wave, uint32_t lane) {
  switch (operand.kind) {
    case OperandKind::Immediate:
    case OperandKind::ArgumentIndex:
    case OperandKind::BranchTarget:
      return operand.immediate;
    case OperandKind::Register:
      if (operand.reg.file == RegisterFile::Scalar) {
        return wave.sgpr.Read(operand.reg.index);
      }
      return wave.vgpr.Read(operand.reg.index, lane);
    case OperandKind::RegisterRange:
      if (operand.reg.file == RegisterFile::Scalar) {
        return wave.sgpr.Read(operand.reg.index);
      }
      return wave.vgpr.Read(operand.reg.index, lane);
    case OperandKind::None:
      break;
  }
  throw std::invalid_argument("unsupported vector operand kind");
}

std::bitset<64> ThreadMask(const WaveContext& wave) {
  std::bitset<64> mask;
  for (uint32_t lane = 0; lane < wave.thread_count && lane < kWaveSize; ++lane) {
    mask.set(lane);
  }
  return mask;
}

class BuiltinHandler final : public ISemanticHandler {
 public:
  SemanticFamily family() const override { return SemanticFamily::Builtin; }

  OpPlan Build(const Instruction& instruction,
               const WaveContext& wave,
               const ExecutionContext& context) const override {
    OpPlan plan;
    switch (instruction.opcode) {
      case Opcode::SysLoadArg: {
        const uint32_t dest = RequireScalarReg(instruction.operands.at(0));
        const uint32_t arg_index = static_cast<uint32_t>(instruction.operands.at(1).immediate);
        plan.scalar_writes.push_back(
            ScalarWrite{.reg_index = dest, .value = context.args.GetU64(arg_index)});
        return plan;
      }
      case Opcode::SysGlobalIdX: {
        const uint32_t dest = RequireVectorReg(instruction.operands.at(0));
        VectorWrite write;
        write.reg_index = dest;
        write.mask = ThreadMask(wave);
        for (uint32_t lane = 0; lane < wave.thread_count && lane < kWaveSize; ++lane) {
          const uint32_t local_linear = LocalLinearId(wave, lane);
          const uint32_t local_x = local_linear % context.launch_config.block_dim_x;
          write.values[lane] = static_cast<uint64_t>(
              wave.block_idx_x * context.launch_config.block_dim_x + local_x);
        }
        plan.vector_writes.push_back(write);
        return plan;
      }
      case Opcode::SysGlobalIdY: {
        const uint32_t dest = RequireVectorReg(instruction.operands.at(0));
        VectorWrite write;
        write.reg_index = dest;
        write.mask = ThreadMask(wave);
        for (uint32_t lane = 0; lane < wave.thread_count && lane < kWaveSize; ++lane) {
          const uint32_t local_linear = LocalLinearId(wave, lane);
          const uint32_t local_y = (local_linear / context.launch_config.block_dim_x) %
                                   context.launch_config.block_dim_y;
          write.values[lane] = static_cast<uint64_t>(
              wave.block_idx_y * context.launch_config.block_dim_y + local_y);
        }
        plan.vector_writes.push_back(write);
        return plan;
      }
      case Opcode::SysGlobalIdZ: {
        const uint32_t dest = RequireVectorReg(instruction.operands.at(0));
        VectorWrite write;
        write.reg_index = dest;
        write.mask = ThreadMask(wave);
        for (uint32_t lane = 0; lane < wave.thread_count && lane < kWaveSize; ++lane) {
          const uint32_t local_z = LocalIdZ(wave, context.launch_config, lane);
          write.values[lane] = static_cast<uint64_t>(
              wave.block_idx_z * context.launch_config.block_dim_z + local_z);
        }
        plan.vector_writes.push_back(write);
        return plan;
      }
      case Opcode::SysLocalIdX: {
        const uint32_t dest = RequireVectorReg(instruction.operands.at(0));
        VectorWrite write;
        write.reg_index = dest;
        write.mask = ThreadMask(wave);
        for (uint32_t lane = 0; lane < wave.thread_count && lane < kWaveSize; ++lane) {
          write.values[lane] = static_cast<uint64_t>(
              LocalLinearId(wave, lane) % context.launch_config.block_dim_x);
        }
        plan.vector_writes.push_back(write);
        return plan;
      }
      case Opcode::SysLocalIdY: {
        const uint32_t dest = RequireVectorReg(instruction.operands.at(0));
        VectorWrite write;
        write.reg_index = dest;
        write.mask = ThreadMask(wave);
        for (uint32_t lane = 0; lane < wave.thread_count && lane < kWaveSize; ++lane) {
          write.values[lane] = static_cast<uint64_t>(LocalIdY(wave, context.launch_config, lane));
        }
        plan.vector_writes.push_back(write);
        return plan;
      }
      case Opcode::SysLocalIdZ: {
        const uint32_t dest = RequireVectorReg(instruction.operands.at(0));
        VectorWrite write;
        write.reg_index = dest;
        write.mask = ThreadMask(wave);
        for (uint32_t lane = 0; lane < wave.thread_count && lane < kWaveSize; ++lane) {
          write.values[lane] = static_cast<uint64_t>(LocalIdZ(wave, context.launch_config, lane));
        }
        plan.vector_writes.push_back(write);
        return plan;
      }
      case Opcode::SysBlockOffsetX:
      case Opcode::SysBlockIdxX:
      case Opcode::SysBlockIdxY:
      case Opcode::SysBlockIdxZ:
      case Opcode::SysBlockDimX:
      case Opcode::SysBlockDimY:
      case Opcode::SysBlockDimZ:
      case Opcode::SysGridDimX:
      case Opcode::SysGridDimY:
      case Opcode::SysGridDimZ:
      case Opcode::SysLaneId:
        break;
      default:
        throw std::invalid_argument("builtin handler received unsupported opcode");
    }

    const Operand& dest = instruction.operands.at(0);
    if (dest.kind != OperandKind::Register) {
      throw std::invalid_argument("builtin requires register destination");
    }

    auto emit_scalar_or_vector = [&](uint64_t value) {
      if (dest.reg.file == RegisterFile::Scalar) {
        plan.scalar_writes.push_back(ScalarWrite{.reg_index = dest.reg.index, .value = value});
      } else {
        VectorWrite write;
        write.reg_index = dest.reg.index;
        write.mask = ThreadMask(wave);
        for (uint32_t lane = 0; lane < wave.thread_count && lane < kWaveSize; ++lane) {
          write.values[lane] = value;
        }
        plan.vector_writes.push_back(write);
      }
    };

    switch (instruction.opcode) {
      case Opcode::SysBlockOffsetX:
        emit_scalar_or_vector(static_cast<uint64_t>(wave.block_idx_x) *
                              static_cast<uint64_t>(context.launch_config.block_dim_x));
        return plan;
      case Opcode::SysBlockIdxX:
        emit_scalar_or_vector(wave.block_idx_x);
        return plan;
      case Opcode::SysBlockIdxY:
        emit_scalar_or_vector(wave.block_idx_y);
        return plan;
      case Opcode::SysBlockIdxZ:
        emit_scalar_or_vector(wave.block_idx_z);
        return plan;
      case Opcode::SysBlockDimX:
        emit_scalar_or_vector(context.launch_config.block_dim_x);
        return plan;
      case Opcode::SysBlockDimY:
        emit_scalar_or_vector(context.launch_config.block_dim_y);
        return plan;
      case Opcode::SysBlockDimZ:
        emit_scalar_or_vector(context.launch_config.block_dim_z);
        return plan;
      case Opcode::SysGridDimX:
        emit_scalar_or_vector(context.launch_config.grid_dim_x);
        return plan;
      case Opcode::SysGridDimY:
        emit_scalar_or_vector(context.launch_config.grid_dim_y);
        return plan;
      case Opcode::SysGridDimZ:
        emit_scalar_or_vector(context.launch_config.grid_dim_z);
        return plan;
      case Opcode::SysLaneId: {
        if (dest.reg.file == RegisterFile::Scalar) {
          plan.scalar_writes.push_back(ScalarWrite{.reg_index = dest.reg.index, .value = 0});
        } else {
          VectorWrite write;
          write.reg_index = dest.reg.index;
          write.mask = ThreadMask(wave);
          for (uint32_t lane = 0; lane < wave.thread_count && lane < kWaveSize; ++lane) {
            write.values[lane] = lane;
          }
          plan.vector_writes.push_back(write);
        }
        return plan;
      }
      default:
        break;
    }
    throw std::invalid_argument("builtin handler fell through");
  }
};

class ScalarAluHandler final : public ISemanticHandler {
 public:
  SemanticFamily family() const override { return SemanticFamily::ScalarAlu; }

  OpPlan Build(const Instruction& instruction,
               const WaveContext& wave,
               const ExecutionContext&) const override {
    OpPlan plan;
    const uint32_t dest = RequireScalarReg(instruction.operands.at(0));
    const uint64_t lhs = instruction.operands.size() > 1
                             ? ReadScalarOperand(instruction.operands.at(1), wave)
                             : 0;
    const uint64_t rhs = instruction.operands.size() > 2
                             ? ReadScalarOperand(instruction.operands.at(2), wave)
                             : 0;

    switch (instruction.opcode) {
      case Opcode::SMov:
        plan.scalar_writes.push_back(ScalarWrite{.reg_index = dest, .value = lhs});
        return plan;
      case Opcode::SAdd:
        plan.scalar_writes.push_back(ScalarWrite{.reg_index = dest, .value = lhs + rhs});
        return plan;
      case Opcode::SSub:
        plan.scalar_writes.push_back(ScalarWrite{.reg_index = dest, .value = lhs - rhs});
        return plan;
      case Opcode::SMul:
        plan.scalar_writes.push_back(ScalarWrite{.reg_index = dest, .value = lhs * rhs});
        return plan;
      case Opcode::SDiv: {
        const int64_t slhs = AsSigned(lhs);
        const int64_t srhs = AsSigned(rhs);
        plan.scalar_writes.push_back(
            ScalarWrite{.reg_index = dest, .value = srhs == 0 ? 0ULL : static_cast<uint64_t>(slhs / srhs)});
        return plan;
      }
      case Opcode::SRem: {
        const int64_t slhs = AsSigned(lhs);
        const int64_t srhs = AsSigned(rhs);
        plan.scalar_writes.push_back(
            ScalarWrite{.reg_index = dest, .value = srhs == 0 ? 0ULL : static_cast<uint64_t>(slhs % srhs)});
        return plan;
      }
      case Opcode::SAnd:
        plan.scalar_writes.push_back(ScalarWrite{.reg_index = dest, .value = lhs & rhs});
        return plan;
      case Opcode::SOr:
        plan.scalar_writes.push_back(ScalarWrite{.reg_index = dest, .value = lhs | rhs});
        return plan;
      case Opcode::SXor:
        plan.scalar_writes.push_back(ScalarWrite{.reg_index = dest, .value = lhs ^ rhs});
        return plan;
      case Opcode::SMinU32:
        plan.scalar_writes.push_back(
            ScalarWrite{.reg_index = dest,
                        .value = std::min(static_cast<uint32_t>(lhs), static_cast<uint32_t>(rhs))});
        return plan;
      case Opcode::SMaxU32:
        plan.scalar_writes.push_back(
            ScalarWrite{.reg_index = dest,
                        .value = std::max(static_cast<uint32_t>(lhs), static_cast<uint32_t>(rhs))});
        return plan;
      case Opcode::SShl:
        plan.scalar_writes.push_back(
            ScalarWrite{.reg_index = dest, .value = lhs << (rhs & 63ULL)});
        return plan;
      case Opcode::SShr:
        plan.scalar_writes.push_back(
            ScalarWrite{.reg_index = dest, .value = lhs >> (rhs & 63ULL)});
        return plan;
      case Opcode::SFF1I32B32: {
        const uint32_t src = static_cast<uint32_t>(lhs);
        const uint32_t result = src == 0 ? 0xffffffffu : std::countr_zero(src);
        plan.scalar_writes.push_back(ScalarWrite{.reg_index = dest, .value = result});
        return plan;
      }
      default:
        throw std::invalid_argument("scalar ALU handler received unsupported opcode");
    }
  }
};

class ScalarCompareHandler final : public ISemanticHandler {
 public:
  SemanticFamily family() const override { return SemanticFamily::ScalarCompare; }

  OpPlan Build(const Instruction& instruction,
               const WaveContext& wave,
               const ExecutionContext&) const override {
    OpPlan plan;
    switch (instruction.opcode) {
      case Opcode::SWaitCnt:
        plan.wait_cnt = true;
        return plan;
      case Opcode::SBufferLoadDword: {
        MemoryRequest request;
        request.space = MemorySpace::Constant;
        request.kind = AccessKind::Load;
        request.dst = RegRef{.file = RegisterFile::Scalar,
                             .index = RequireScalarReg(instruction.operands.at(0))};
        request.block_id = wave.block_id;
        request.wave_id = wave.wave_id;
        const uint64_t scale = ReadScalarOperand(instruction.operands.at(2), wave);
        const uint64_t offset = instruction.operands.size() > 3
                                    ? ReadScalarOperand(instruction.operands.at(3), wave)
                                    : 0;
        const uint64_t index = ReadScalarOperand(instruction.operands.at(1), wave);
        request.lanes[0] = LaneAccess{
            .active = true,
            .addr = offset + index * scale,
            .bytes = static_cast<uint32_t>(scale),
        };
        plan.memory = request;
        return plan;
      }
      case Opcode::SCmpLt:
      case Opcode::SCmpEq:
      case Opcode::SCmpGt:
      case Opcode::SCmpGe: {
        const int64_t lhs = AsSigned(ReadScalarOperand(instruction.operands.at(0), wave));
        const int64_t rhs = AsSigned(ReadScalarOperand(instruction.operands.at(1), wave));
        bool result = false;
        if (instruction.opcode == Opcode::SCmpLt) {
          result = lhs < rhs;
        } else if (instruction.opcode == Opcode::SCmpEq) {
          result = lhs == rhs;
        } else if (instruction.opcode == Opcode::SCmpGt) {
          result = lhs > rhs;
        } else {
          result = lhs >= rhs;
        }
        plan.smask_write = result ? 1ULL : 0ULL;
        return plan;
      }
      default:
        throw std::invalid_argument("scalar compare handler received unsupported opcode");
    }
  }
};

class VectorAluHandler final : public ISemanticHandler {
 public:
  explicit VectorAluHandler(SemanticFamily family) : family_(family) {}

  SemanticFamily family() const override { return family_; }

  OpPlan Build(const Instruction& instruction,
               const WaveContext& wave,
               const ExecutionContext&) const override {
    OpPlan plan;
    auto make_write = [&](uint32_t reg_index) {
      VectorWrite write;
      write.reg_index = reg_index;
      write.mask = wave.exec;
      return write;
    };

    switch (instruction.opcode) {
      case Opcode::VMov: {
        VectorWrite write = make_write(RequireVectorReg(instruction.operands.at(0)));
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (wave.exec.test(lane)) {
            write.values[lane] = ReadVectorLaneOperand(instruction.operands.at(1), wave, lane);
          }
        }
        plan.vector_writes.push_back(write);
        return plan;
      }
      case Opcode::VNotB32:
      case Opcode::VCvtF32I32:
      case Opcode::VCvtI32F32: {
        VectorWrite write = make_write(RequireVectorReg(instruction.operands.at(0)));
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const uint64_t src = ReadVectorLaneOperand(instruction.operands.at(1), wave, lane);
          switch (instruction.opcode) {
            case Opcode::VNotB32:
              write.values[lane] = static_cast<uint32_t>(~static_cast<uint32_t>(src));
              break;
            case Opcode::VCvtF32I32: {
              const float value = static_cast<float>(static_cast<int32_t>(src));
              write.values[lane] = std::bit_cast<uint32_t>(value);
              break;
            }
            case Opcode::VCvtI32F32: {
              const float value = std::bit_cast<float>(static_cast<uint32_t>(src));
              write.values[lane] = static_cast<uint32_t>(static_cast<int32_t>(value));
              break;
            }
            default:
              break;
          }
        }
        plan.vector_writes.push_back(write);
        return plan;
      }
      case Opcode::VAdd:
      case Opcode::VAnd:
      case Opcode::VOr:
      case Opcode::VXor:
      case Opcode::VShl:
      case Opcode::VLshlrevB32:
      case Opcode::VShr:
      case Opcode::VSub:
      case Opcode::VSubrevU32:
      case Opcode::VDiv:
      case Opcode::VRem:
      case Opcode::VMul:
      case Opcode::VMulU32U24:
      case Opcode::VMin:
      case Opcode::VMax:
      case Opcode::VAddF32: {
        VectorWrite write = make_write(RequireVectorReg(instruction.operands.at(0)));
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const uint64_t lhs = ReadVectorLaneOperand(instruction.operands.at(1), wave, lane);
          const uint64_t rhs = ReadVectorLaneOperand(instruction.operands.at(2), wave, lane);
          switch (instruction.opcode) {
            case Opcode::VAdd:
              write.values[lane] = static_cast<uint64_t>(AsSigned(lhs) + AsSigned(rhs));
              break;
            case Opcode::VAnd:
              write.values[lane] = lhs & rhs;
              break;
            case Opcode::VOr:
              write.values[lane] = lhs | rhs;
              break;
            case Opcode::VXor:
              write.values[lane] = lhs ^ rhs;
              break;
            case Opcode::VShl:
              write.values[lane] = lhs << (rhs & 63ULL);
              break;
            case Opcode::VLshlrevB32:
              write.values[lane] = static_cast<uint64_t>(static_cast<uint32_t>(rhs)
                                                         << (static_cast<uint32_t>(lhs) & 31u));
              break;
            case Opcode::VShr:
              write.values[lane] = lhs >> (rhs & 63ULL);
              break;
            case Opcode::VSub:
              write.values[lane] = static_cast<uint64_t>(AsSigned(lhs) - AsSigned(rhs));
              break;
            case Opcode::VSubrevU32:
              write.values[lane] = static_cast<uint64_t>(static_cast<uint32_t>(rhs) -
                                                         static_cast<uint32_t>(lhs));
              break;
            case Opcode::VDiv:
              write.values[lane] =
                  AsSigned(rhs) == 0 ? 0ULL : static_cast<uint64_t>(AsSigned(lhs) / AsSigned(rhs));
              break;
            case Opcode::VRem:
              write.values[lane] =
                  AsSigned(rhs) == 0 ? 0ULL : static_cast<uint64_t>(AsSigned(lhs) % AsSigned(rhs));
              break;
            case Opcode::VMul:
              write.values[lane] = static_cast<uint64_t>(AsSigned(lhs) * AsSigned(rhs));
              break;
            case Opcode::VMulU32U24:
              write.values[lane] = static_cast<uint64_t>((static_cast<uint32_t>(lhs) &
                                                          0x00ffffffu) *
                                                         (static_cast<uint32_t>(rhs) &
                                                          0x00ffffffu));
              break;
            case Opcode::VMin:
              write.values[lane] = static_cast<uint64_t>(std::min(AsSigned(lhs), AsSigned(rhs)));
              break;
            case Opcode::VMax:
              write.values[lane] = static_cast<uint64_t>(std::max(AsSigned(lhs), AsSigned(rhs)));
              break;
            case Opcode::VAddF32: {
              const float flhs = std::bit_cast<float>(static_cast<uint32_t>(lhs));
              const float frhs = std::bit_cast<float>(static_cast<uint32_t>(rhs));
              write.values[lane] = std::bit_cast<uint32_t>(flhs + frhs);
              break;
            }
            default:
              break;
          }
        }
        plan.vector_writes.push_back(write);
        return plan;
      }
      case Opcode::VFmacF32: {
        VectorWrite write = make_write(RequireVectorReg(instruction.operands.at(0)));
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const float acc =
              std::bit_cast<float>(static_cast<uint32_t>(wave.vgpr.Read(write.reg_index, lane)));
          const float lhs = std::bit_cast<float>(
              static_cast<uint32_t>(ReadVectorLaneOperand(instruction.operands.at(1), wave, lane)));
          const float rhs = std::bit_cast<float>(
              static_cast<uint32_t>(ReadVectorLaneOperand(instruction.operands.at(2), wave, lane)));
          write.values[lane] = std::bit_cast<uint32_t>(acc + lhs * rhs);
        }
        plan.vector_writes.push_back(write);
        return plan;
      }
      case Opcode::VFma: {
        VectorWrite write = make_write(RequireVectorReg(instruction.operands.at(0)));
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const int64_t lhs = AsSigned(ReadVectorLaneOperand(instruction.operands.at(1), wave, lane));
          const int64_t rhs = AsSigned(ReadVectorLaneOperand(instruction.operands.at(2), wave, lane));
          const int64_t addend =
              AsSigned(ReadVectorLaneOperand(instruction.operands.at(3), wave, lane));
          write.values[lane] = static_cast<uint64_t>(lhs * rhs + addend);
        }
        plan.vector_writes.push_back(write);
        return plan;
      }
      case Opcode::VOr3B32:
      case Opcode::VAdd3U32: {
        VectorWrite write = make_write(RequireVectorReg(instruction.operands.at(0)));
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const uint32_t src0 = static_cast<uint32_t>(
              ReadVectorLaneOperand(instruction.operands.at(1), wave, lane));
          const uint32_t src1 = static_cast<uint32_t>(
              ReadVectorLaneOperand(instruction.operands.at(2), wave, lane));
          const uint32_t src2 = static_cast<uint32_t>(
              ReadVectorLaneOperand(instruction.operands.at(3), wave, lane));
          if (instruction.opcode == Opcode::VOr3B32) {
            write.values[lane] = src0 | src1 | src2;
          } else {
            write.values[lane] = src0 + src1 + src2;
          }
        }
        plan.vector_writes.push_back(write);
        return plan;
      }
      case Opcode::VMadU64U32: {
        const auto [vdst, vdst_last] = RequireVectorRange(instruction.operands.at(0));
        const auto [sdst, sdst_last] = RequireScalarRange(instruction.operands.at(1));
        const auto [acc_first, acc_last] = RequireVectorRange(instruction.operands.at(4));
        if (vdst_last != vdst + 1 || sdst_last != sdst + 1 || acc_last != acc_first + 1) {
          throw std::invalid_argument("v_mad_u64_u32 expects 2-register ranges");
        }
        VectorWrite low = make_write(vdst);
        VectorWrite high = make_write(vdst + 1);
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const uint64_t mul_lhs = ReadVectorLaneOperand(instruction.operands.at(2), wave, lane);
          const uint64_t mul_rhs = ReadVectorLaneOperand(instruction.operands.at(3), wave, lane);
          const uint64_t acc_lo = static_cast<uint32_t>(wave.vgpr.Read(acc_first, lane));
          const uint64_t acc_hi = static_cast<uint32_t>(wave.vgpr.Read(acc_first + 1, lane));
          const uint64_t value = ((acc_hi << 32u) | acc_lo) + mul_lhs * mul_rhs;
          low.values[lane] = static_cast<uint32_t>(value & 0xffffffffu);
          high.values[lane] = static_cast<uint32_t>(value >> 32u);
        }
        plan.vector_writes.push_back(low);
        plan.vector_writes.push_back(high);
        return plan;
      }
      case Opcode::VMadU32U24: {
        VectorWrite write = make_write(RequireVectorReg(instruction.operands.at(0)));
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const uint32_t lhs = static_cast<uint32_t>(
                                   ReadVectorLaneOperand(instruction.operands.at(1), wave, lane)) &
                               0x00ffffffu;
          const uint32_t rhs = static_cast<uint32_t>(
                                   ReadVectorLaneOperand(instruction.operands.at(2), wave, lane)) &
                               0x00ffffffu;
          const uint32_t addend = static_cast<uint32_t>(
              ReadVectorLaneOperand(instruction.operands.at(3), wave, lane));
          write.values[lane] = static_cast<uint32_t>(lhs * rhs + addend);
        }
        plan.vector_writes.push_back(write);
        return plan;
      }
      case Opcode::VSelectCmask: {
        VectorWrite write = make_write(RequireVectorReg(instruction.operands.at(0)));
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const Operand& selected = wave.cmask.test(lane) ? instruction.operands.at(1)
                                                          : instruction.operands.at(2);
          write.values[lane] = ReadVectorLaneOperand(selected, wave, lane);
        }
        plan.vector_writes.push_back(write);
        return plan;
      }
      case Opcode::VCmpLtCmask:
      case Opcode::VCmpEqCmask:
      case Opcode::VCmpGeCmask:
      case Opcode::VCmpGtCmask: {
        std::bitset<64> cmask;
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const int64_t lhs = AsSigned(ReadVectorLaneOperand(instruction.operands.at(0), wave, lane));
          const int64_t rhs = AsSigned(ReadVectorLaneOperand(instruction.operands.at(1), wave, lane));
          bool result = false;
          if (instruction.opcode == Opcode::VCmpLtCmask) {
            result = lhs < rhs;
          } else if (instruction.opcode == Opcode::VCmpEqCmask) {
            result = lhs == rhs;
          } else if (instruction.opcode == Opcode::VCmpGeCmask) {
            result = lhs >= rhs;
          } else {
            result = lhs > rhs;
          }
          if (result) {
            cmask.set(lane);
          }
        }
        plan.cmask_write = cmask;
        return plan;
      }
      default:
        throw std::invalid_argument("vector ALU handler received unsupported opcode");
    }
  }

 private:
  SemanticFamily family_;
};

class VectorMemoryHandler final : public ISemanticHandler {
 public:
  explicit VectorMemoryHandler(SemanticFamily family) : family_(family) {}

  SemanticFamily family() const override { return family_; }

  OpPlan Build(const Instruction& instruction,
               const WaveContext& wave,
               const ExecutionContext&) const override {
    OpPlan plan;
    MemoryRequest request;
    request.exec_snapshot = wave.exec;
    request.block_id = wave.block_id;
    request.wave_id = wave.wave_id;

    switch (instruction.opcode) {
      case Opcode::MLoadGlobal: {
        request.space = MemorySpace::Global;
        request.kind = AccessKind::Load;
        request.dst = RegRef{.file = RegisterFile::Vector,
                             .index = RequireVectorReg(instruction.operands.at(0))};
        const uint64_t scale = ReadScalarOperand(instruction.operands.at(3), wave);
        const uint64_t offset = instruction.operands.size() > 4
                                    ? ReadScalarOperand(instruction.operands.at(4), wave)
                                    : 0;
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const uint64_t base = ReadScalarOperand(instruction.operands.at(1), wave);
          const uint64_t index = ReadVectorLaneOperand(instruction.operands.at(2), wave, lane);
          request.lanes[lane] = LaneAccess{
              .active = true,
              .addr = base + offset + index * scale,
              .bytes = static_cast<uint32_t>(scale),
          };
        }
        plan.memory = request;
        return plan;
      }
      case Opcode::MLoadGlobalAddr: {
        request.space = MemorySpace::Global;
        request.kind = AccessKind::Load;
        request.dst = RegRef{.file = RegisterFile::Vector,
                             .index = RequireVectorReg(instruction.operands.at(0))};
        const uint64_t offset = instruction.operands.size() > 3
                                    ? ReadScalarOperand(instruction.operands.at(3), wave)
                                    : 0;
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const uint64_t lo = ReadVectorLaneOperand(instruction.operands.at(1), wave, lane) &
                              0xffffffffULL;
          const uint64_t hi = ReadVectorLaneOperand(instruction.operands.at(2), wave, lane) &
                              0xffffffffULL;
          request.lanes[lane] = LaneAccess{
              .active = true,
              .addr = ((hi << 32ULL) | lo) + offset,
              .bytes = 4,
          };
        }
        plan.memory = request;
        return plan;
      }
      case Opcode::MStoreGlobal: {
        request.space = MemorySpace::Global;
        request.kind = AccessKind::Store;
        const uint64_t scale = ReadScalarOperand(instruction.operands.at(3), wave);
        const uint64_t offset = instruction.operands.size() > 4
                                    ? ReadScalarOperand(instruction.operands.at(4), wave)
                                    : 0;
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const uint64_t base = ReadScalarOperand(instruction.operands.at(0), wave);
          const uint64_t index = ReadVectorLaneOperand(instruction.operands.at(1), wave, lane);
          const uint64_t value = ReadVectorLaneOperand(instruction.operands.at(2), wave, lane);
          request.lanes[lane] = LaneAccess{
              .active = true,
              .addr = base + offset + index * scale,
              .bytes = static_cast<uint32_t>(scale),
              .value = value,
          };
        }
        plan.memory = request;
        return plan;
      }
      case Opcode::MStoreGlobalAddr: {
        request.space = MemorySpace::Global;
        request.kind = AccessKind::Store;
        const uint64_t offset = instruction.operands.size() > 3
                                    ? ReadScalarOperand(instruction.operands.at(3), wave)
                                    : 0;
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const uint64_t lo = ReadVectorLaneOperand(instruction.operands.at(0), wave, lane) &
                              0xffffffffULL;
          const uint64_t hi = ReadVectorLaneOperand(instruction.operands.at(1), wave, lane) &
                              0xffffffffULL;
          const uint64_t value = ReadVectorLaneOperand(instruction.operands.at(2), wave, lane);
          request.lanes[lane] = LaneAccess{
              .active = true,
              .addr = ((hi << 32ULL) | lo) + offset,
              .bytes = 4,
              .value = value,
          };
        }
        plan.memory = request;
        return plan;
      }
      case Opcode::MAtomicAddGlobal:
      case Opcode::MAtomicMaxGlobal:
      case Opcode::MAtomicMinGlobal:
      case Opcode::MAtomicExchGlobal: {
        request.space = MemorySpace::Global;
        request.kind = AccessKind::Atomic;
        request.atomic_op = instruction.opcode == Opcode::MAtomicAddGlobal   ? AtomicOp::Add
                          : instruction.opcode == Opcode::MAtomicMaxGlobal   ? AtomicOp::Max
                          : instruction.opcode == Opcode::MAtomicMinGlobal   ? AtomicOp::Min
                          : AtomicOp::Exch;
        const uint64_t scale = ReadScalarOperand(instruction.operands.at(3), wave);
        const uint64_t offset = instruction.operands.size() > 4
                                    ? ReadScalarOperand(instruction.operands.at(4), wave)
                                    : 0;
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const uint64_t base = ReadScalarOperand(instruction.operands.at(0), wave);
          const uint64_t index = ReadVectorLaneOperand(instruction.operands.at(1), wave, lane);
          const uint64_t value = ReadVectorLaneOperand(instruction.operands.at(2), wave, lane);
          request.lanes[lane] = LaneAccess{
              .active = true,
              .addr = base + offset + index * scale,
              .bytes = static_cast<uint32_t>(scale),
              .value = value,
          };
        }
        plan.memory = request;
        return plan;
      }
      case Opcode::MLoadShared:
      case Opcode::MLoadPrivate:
      case Opcode::MLoadConst: {
        request.kind = AccessKind::Load;
        request.dst = RegRef{.file = RegisterFile::Vector,
                             .index = RequireVectorReg(instruction.operands.at(0))};
        request.space = instruction.opcode == Opcode::MLoadShared   ? MemorySpace::Shared
                        : instruction.opcode == Opcode::MLoadPrivate ? MemorySpace::Private
                                                                    : MemorySpace::Constant;
        const uint64_t scale = ReadScalarOperand(instruction.operands.at(2), wave);
        const uint64_t offset = (instruction.opcode == Opcode::MLoadShared &&
                                 instruction.operands.size() > 3)
                                    ? ReadScalarOperand(instruction.operands.at(3), wave)
                                    : 0;
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const uint64_t index = ReadVectorLaneOperand(instruction.operands.at(1), wave, lane);
          request.lanes[lane] = LaneAccess{
              .active = true,
              .addr = offset + index * scale,
              .bytes = static_cast<uint32_t>(scale),
          };
        }
        plan.memory = request;
        return plan;
      }
      case Opcode::MStoreShared:
      case Opcode::MAtomicAddShared:
      case Opcode::MAtomicMaxShared:
      case Opcode::MAtomicMinShared:
      case Opcode::MAtomicExchShared:
      case Opcode::MStorePrivate: {
        request.kind = instruction.opcode == Opcode::MStoreShared ||
                       instruction.opcode == Opcode::MStorePrivate ? AccessKind::Store
                                                                    : AccessKind::Atomic;
        if (request.kind == AccessKind::Atomic) {
          request.atomic_op = instruction.opcode == Opcode::MAtomicAddShared ? AtomicOp::Add
                            : instruction.opcode == Opcode::MAtomicMaxShared ? AtomicOp::Max
                            : instruction.opcode == Opcode::MAtomicMinShared ? AtomicOp::Min
                            : AtomicOp::Exch;
        }
        request.space = instruction.opcode == Opcode::MStorePrivate ? MemorySpace::Private
                                                                    : MemorySpace::Shared;
        const uint64_t scale = ReadScalarOperand(instruction.operands.at(2), wave);
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const uint64_t index = ReadVectorLaneOperand(instruction.operands.at(0), wave, lane);
          const uint64_t value = ReadVectorLaneOperand(instruction.operands.at(1), wave, lane);
          request.lanes[lane] = LaneAccess{
              .active = true,
              .addr = index * scale,
              .bytes = static_cast<uint32_t>(scale),
              .value = value,
          };
        }
        plan.memory = request;
        return plan;
      }
      default:
        throw std::invalid_argument("vector memory handler received unsupported opcode");
    }
  }

 private:
  SemanticFamily family_;
};

class MaskHandler final : public ISemanticHandler {
 public:
  SemanticFamily family() const override { return SemanticFamily::Mask; }

  OpPlan Build(const Instruction& instruction,
               const WaveContext& wave,
               const ExecutionContext&) const override {
    OpPlan plan;
    switch (instruction.opcode) {
      case Opcode::MaskSaveExec: {
        const uint32_t dest = RequireScalarReg(instruction.operands.at(0));
        plan.scalar_writes.push_back(
            ScalarWrite{.reg_index = dest, .value = wave.exec.to_ullong()});
        return plan;
      }
      case Opcode::MaskRestoreExec: {
        const uint32_t src = RequireScalarReg(instruction.operands.at(0));
        plan.exec_write = std::bitset<64>(wave.sgpr.Read(src));
        return plan;
      }
      case Opcode::MaskAndExecCmask:
        plan.exec_write = wave.exec & wave.cmask;
        return plan;
      default:
        throw std::invalid_argument("mask handler received unsupported opcode");
    }
  }
};

class BranchHandler final : public ISemanticHandler {
 public:
  SemanticFamily family() const override { return SemanticFamily::Branch; }

  OpPlan Build(const Instruction& instruction,
               const WaveContext& wave,
               const ExecutionContext&) const override {
    OpPlan plan;
    switch (instruction.opcode) {
      case Opcode::BBranch:
        plan.branch_target = instruction.operands.at(0).immediate;
        return plan;
      case Opcode::BIfSmask:
        if (wave.ScalarMaskBit0()) {
          plan.branch_target = instruction.operands.at(0).immediate;
        }
        return plan;
      case Opcode::BIfNoexec:
        if (wave.exec.none()) {
          plan.branch_target = instruction.operands.at(0).immediate;
        }
        return plan;
      default:
        throw std::invalid_argument("branch handler received unsupported opcode");
    }
  }
};

class SyncSpecialHandler final : public ISemanticHandler {
 public:
  explicit SyncSpecialHandler(SemanticFamily family) : family_(family) {}

  SemanticFamily family() const override { return family_; }

  OpPlan Build(const Instruction& instruction,
               const WaveContext&,
               const ExecutionContext&) const override {
    OpPlan plan;
    switch (instruction.opcode) {
      case Opcode::SWaitCnt:
        plan.wait_cnt = true;
        return plan;
      case Opcode::SyncWaveBarrier:
        plan.sync_wave_barrier = true;
        return plan;
      case Opcode::SyncBarrier:
        plan.sync_barrier = true;
        plan.advance_pc = false;
        return plan;
      case Opcode::BExit:
        plan.exit_wave = true;
        return plan;
      default:
        throw std::invalid_argument("sync/special handler received unsupported opcode");
    }
  }

 private:
  SemanticFamily family_;
};

class XcoreHandler final : public ISemanticHandler {
 public:
  SemanticFamily family() const override { return SemanticFamily::Xcore; }

  OpPlan Build(const Instruction& instruction,
               const WaveContext& wave,
               const ExecutionContext& context) const override {
    OpPlan plan;
    switch (instruction.opcode) {
      case Opcode::LduScalar: {
        const auto [dest_first, dest_last] = RequireScalarRange(instruction.operands.at(0));
        (void)dest_last;
        const uint32_t base = RequireScalarReg(instruction.operands.at(1));
        const int64_t offset = AsSigned(ReadScalarOperand(instruction.operands.at(2), wave));
        const uint32_t bytes = static_cast<uint32_t>(instruction.operands.at(3).immediate);
        if (bytes == 0 || bytes > 256 || bytes % 4 != 0) {
          throw std::invalid_argument("unsupported LDU width");
        }
        const uint64_t addr = wave.sgpr.Read(base) + static_cast<uint64_t>(offset);
        std::array<std::byte, 256> buffer{};
        bool found = false;
        for (const auto pool : {MemoryPoolKind::Kernarg, MemoryPoolKind::Constant,
                                MemoryPoolKind::RawData, MemoryPoolKind::Managed,
                                MemoryPoolKind::Global, MemoryPoolKind::Code}) {
          if (!context.memory.HasRange(pool, addr, bytes)) {
            continue;
          }
          context.memory.Read(pool, addr, std::span<std::byte>(buffer.data(), bytes));
          found = true;
          break;
        }
        if (!found) {
          throw std::invalid_argument("LDU address does not map to a model memory pool");
        }
        const uint32_t dword_count = bytes / 4;
        for (uint32_t index = 0; index < dword_count; ++index) {
          uint32_t value = 0;
          std::memcpy(&value, buffer.data() + index * 4, sizeof(value));
          plan.scalar_writes.push_back(
              ScalarWrite{.reg_index = dest_first + index, .value = value});
        }
        return plan;
      }
      case Opcode::CmpLtI32Mask: {
        const uint32_t dest = RequireScalarReg(instruction.operands.at(0));
        uint64_t mask = 0;
        for (uint32_t lane = 0; lane < wave.thread_count && lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const int32_t lhs = static_cast<int32_t>(
              ReadVectorLaneOperand(instruction.operands.at(1), wave, lane));
          const int32_t rhs = static_cast<int32_t>(
              ReadVectorLaneOperand(instruction.operands.at(2), wave, lane));
          if (lhs < rhs) {
            mask |= (1ull << lane);
          }
        }
        plan.scalar_writes.push_back(ScalarWrite{.reg_index = dest, .value = mask});
        return plan;
      }
      case Opcode::MaskAndScalar: {
        const uint32_t dest = RequireScalarReg(instruction.operands.at(0));
        const uint32_t src = RequireScalarReg(instruction.operands.at(1));
        const uint64_t previous = wave.exec.to_ullong();
        const std::bitset<64> next = wave.exec & std::bitset<64>(wave.sgpr.Read(src));
        plan.scalar_writes.push_back(ScalarWrite{.reg_index = dest, .value = previous});
        plan.exec_write = next;
        plan.smask_write = next.any() ? 1ULL : 0ULL;
        return plan;
      }
      case Opcode::MadI64: {
        const auto [dest_first, dest_last] = RequireVectorRange(instruction.operands.at(0));
        const auto [acc_first, acc_last] = RequireScalarRange(instruction.operands.at(3));
        if (dest_last != dest_first + 1 || acc_last != acc_first + 1) {
          throw std::invalid_argument("mad_i64 expects 2-register ranges");
        }
        const uint64_t acc = wave.sgpr.Read(acc_first) |
                             (wave.sgpr.Read(acc_first + 1) << 32u);
        VectorWrite low;
        low.reg_index = dest_first;
        low.mask = wave.exec;
        VectorWrite high;
        high.reg_index = dest_first + 1;
        high.mask = wave.exec;
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
          if (!wave.exec.test(lane)) {
            continue;
          }
          const int32_t lhs = static_cast<int32_t>(
              ReadVectorLaneOperand(instruction.operands.at(1), wave, lane));
          const int32_t rhs = static_cast<int32_t>(
              ReadVectorLaneOperand(instruction.operands.at(2), wave, lane));
          const int64_t value = static_cast<int64_t>(lhs) * rhs +
                                static_cast<int64_t>(acc);
          low.values[lane] = static_cast<uint32_t>(static_cast<uint64_t>(value) & 0xffffffffu);
          high.values[lane] = static_cast<uint32_t>(static_cast<uint64_t>(value) >> 32u);
        }
        plan.vector_writes.push_back(low);
        plan.vector_writes.push_back(high);
        return plan;
      }
      case Opcode::Nop:
        return plan;
      default:
        throw std::invalid_argument("xcore handler received unsupported opcode");
    }
  }
};

struct HandlerBinding {
  SemanticFamily family = SemanticFamily::Special;
  const ISemanticHandler* handler = nullptr;
};

const std::vector<HandlerBinding>& HandlerBindings() {
  static const BuiltinHandler kBuiltinHandler;
  static const ScalarAluHandler kScalarAluHandler;
  static const ScalarCompareHandler kScalarCompareHandler;
  static const VectorAluHandler kVectorAluIntHandler(SemanticFamily::VectorAluInt);
  static const VectorAluHandler kVectorAluFloatHandler(SemanticFamily::VectorAluFloat);
  static const VectorAluHandler kVectorCompareHandler(SemanticFamily::VectorCompare);
  static const VectorMemoryHandler kVectorMemoryHandler(SemanticFamily::VectorMemory);
  static const VectorMemoryHandler kLocalDataShareHandler(SemanticFamily::LocalDataShare);
  static const MaskHandler kMaskHandler;
  static const BranchHandler kBranchHandler;
  static const SyncSpecialHandler kSyncHandler(SemanticFamily::Sync);
  static const SyncSpecialHandler kSpecialHandler(SemanticFamily::Special);
  static const XcoreHandler kXcoreHandler;
  static const std::vector<HandlerBinding> kBindings = {
      {.family = SemanticFamily::Builtin, .handler = &kBuiltinHandler},
      {.family = SemanticFamily::ScalarAlu, .handler = &kScalarAluHandler},
      {.family = SemanticFamily::ScalarCompare, .handler = &kScalarCompareHandler},
      {.family = SemanticFamily::ScalarMemory, .handler = &kScalarCompareHandler},
      {.family = SemanticFamily::VectorAluInt, .handler = &kVectorAluIntHandler},
      {.family = SemanticFamily::VectorAluFloat, .handler = &kVectorAluFloatHandler},
      {.family = SemanticFamily::VectorCompare, .handler = &kVectorCompareHandler},
      {.family = SemanticFamily::VectorMemory, .handler = &kVectorMemoryHandler},
      {.family = SemanticFamily::LocalDataShare, .handler = &kLocalDataShareHandler},
      {.family = SemanticFamily::Mask, .handler = &kMaskHandler},
      {.family = SemanticFamily::Branch, .handler = &kBranchHandler},
      {.family = SemanticFamily::Sync, .handler = &kSyncHandler},
      {.family = SemanticFamily::Special, .handler = &kSpecialHandler},
      {.family = SemanticFamily::Xcore, .handler = &kXcoreHandler},
  };
  return kBindings;
}

}  // namespace

const ISemanticHandler& SemanticHandlerRegistry::Get(SemanticFamily family) {
  for (const auto& binding : HandlerBindings()) {
    if (binding.family == family) {
      return *binding.handler;
    }
  }
  throw std::invalid_argument("missing semantic handler binding");
}

OpPlan SemanticHandlerRegistry::Build(const Instruction& instruction,
                                      const WaveContext& wave,
                                      const ExecutionContext& context) {
  return Get(GetOpcodeExecutionInfo(instruction.opcode).family).Build(instruction, wave, context);
}

}  // namespace gpu_model
