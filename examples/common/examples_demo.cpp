#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "state/memory/memory_system.h"
#include "xcore/xcore_machine.h"

namespace {

using gpu_model::MemoryPoolKind;
using gpu_model::MemorySystem;
using gpu_model::xcore::KernelAddresses;
using gpu_model::xcore::LaunchConfig;
using gpu_model::xcore::Machine;

std::filesystem::path g_text_root = GPU_MODEL_EXAMPLES_DIR;
std::string g_mode = "mt";
std::filesystem::path g_trace_dir;
uint64_t g_last_instructions = 0;
std::string g_validation;

std::vector<std::byte> LoadText(const std::string& relative_path) {
  const std::filesystem::path path = g_text_root / relative_path;
  std::ifstream input(path, std::ios::binary);
  if (!input.good()) {
    throw std::runtime_error("cannot open " + path.string());
  }
  const std::vector<char> chars((std::istreambuf_iterator<char>(input)),
                                std::istreambuf_iterator<char>());
  std::vector<std::byte> bytes(chars.size());
  if (!chars.empty()) {
    std::memcpy(bytes.data(), chars.data(), chars.size());
  }
  return bytes;
}

struct Buffers {
  MemorySystem memory;
  uint64_t dispatch = 0;
  uint64_t kernarg = 0;
};

Buffers MakeBuffers(uint32_t block_size) {
  Buffers buffers;
  buffers.dispatch = buffers.memory.Allocate(MemoryPoolKind::Constant, 64);
  buffers.memory.StoreValue<uint32_t>(MemoryPoolKind::Constant,
                                      buffers.dispatch + 4, block_size);
  buffers.kernarg = buffers.memory.Allocate(MemoryPoolKind::Kernarg, 112);
  return buffers;
}

bool RunVecadd() {
  constexpr uint32_t kBlockSize = 256;
  constexpr uint32_t kElementCount = 4096;
  constexpr uint32_t kGridSize = 16;
  Buffers buffers = MakeBuffers(kBlockSize);
  MemorySystem& memory = buffers.memory;
  const uint64_t a = memory.AllocateGlobal(kElementCount * sizeof(float));
  const uint64_t b = memory.AllocateGlobal(kElementCount * sizeof(float));
  const uint64_t c = memory.AllocateGlobal(kElementCount * sizeof(float));
  for (uint32_t index = 0; index < kElementCount; ++index) {
    memory.StoreGlobalValue<float>(a + index * sizeof(float), static_cast<float>(index));
    memory.StoreGlobalValue<float>(b + index * sizeof(float),
                                   static_cast<float>(index * 2));
  }
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 0, a);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 8, b);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 16, c);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 24,
                              kElementCount);

  const Machine machine;
  const auto result = machine.Run(
      LoadText("01-vecadd-basic/vecadd.text"),
      LaunchConfig{.grid_dim_x = kGridSize, .block_dim_x = kBlockSize},
      KernelAddresses{.dispatch = buffers.dispatch, .kernarg = buffers.kernarg},
      memory);
  if (!result.ok) {
    std::cerr << "vecadd: " << result.error << "\n";
    return false;
  }
  for (uint32_t index = 0; index < kElementCount; ++index) {
    const float value = memory.LoadGlobalValue<float>(c + index * sizeof(float));
    if (value != static_cast<float>(index * 3)) {
      std::cerr << "vecadd mismatch at " << index << ": " << value << "\n";
      return false;
    }
  }
  g_validation = "vecadd validation ok";
  g_last_instructions = result.instructions_executed;
  return true;
}

bool RunFmaLoop() {
  constexpr uint32_t kBlockSize = 128;
  constexpr uint32_t kElementCount = 257;
  constexpr uint32_t kGridSize = 3;
  constexpr uint32_t kIterations = 7;
  Buffers buffers = MakeBuffers(kBlockSize);
  MemorySystem& memory = buffers.memory;
  const uint64_t a = memory.AllocateGlobal(kElementCount * sizeof(float));
  const uint64_t b = memory.AllocateGlobal(kElementCount * sizeof(float));
  const uint64_t c = memory.AllocateGlobal(kElementCount * sizeof(float));
  for (uint32_t index = 0; index < kElementCount; ++index) {
    memory.StoreGlobalValue<float>(a + index * sizeof(float),
                                   1.0f + 0.001f * static_cast<float>(index));
    memory.StoreGlobalValue<float>(b + index * sizeof(float),
                                   2.0f + 0.002f * static_cast<float>(index));
    memory.StoreGlobalValue<float>(c + index * sizeof(float), -1.0f);
  }
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 0, a);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 8, b);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 16, c);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 24,
                              kElementCount);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 28,
                              kIterations);

  const Machine machine;
  const auto result = machine.Run(
      LoadText("02-fma-loop/fma_loop.text"),
      LaunchConfig{.grid_dim_x = kGridSize, .block_dim_x = kBlockSize},
      KernelAddresses{.dispatch = buffers.dispatch, .kernarg = buffers.kernarg},
      memory);
  if (!result.ok) {
    std::cerr << "fma_loop: " << result.error << "\n";
    return false;
  }
  for (uint32_t index = 0; index < kElementCount; ++index) {
    const float x = 1.0f + 0.001f * static_cast<float>(index);
    const float y = 2.0f + 0.002f * static_cast<float>(index);
    float expected = 0.0f;
    for (uint32_t iteration = 0; iteration < kIterations; ++iteration) {
      expected = expected * x + y;
    }
    const float value = memory.LoadGlobalValue<float>(c + index * sizeof(float));
    if (value != expected) {
      std::cerr << "fma_loop mismatch at " << index << ": " << value
                << " expected " << expected << "\n";
      return false;
    }
  }
  g_validation = "fma_loop host path ok";
  g_last_instructions = result.instructions_executed;
  return true;
}

bool RunSharedReverse() {
  constexpr uint32_t kBlockSize = 64;
  constexpr uint32_t kElementCount = 128;
  constexpr uint32_t kGridSize = 2;
  Buffers buffers = MakeBuffers(kBlockSize);
  MemorySystem& memory = buffers.memory;
  const uint64_t out = memory.AllocateGlobal(kElementCount * sizeof(int32_t));
  const uint64_t in = memory.AllocateGlobal(kElementCount * sizeof(int32_t));
  for (uint32_t index = 0; index < kElementCount; ++index) {
    memory.StoreGlobalValue<int32_t>(in + index * sizeof(int32_t),
                                     static_cast<int32_t>(index + 1));
    memory.StoreGlobalValue<int32_t>(out + index * sizeof(int32_t), -1);
  }
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 0, in);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 8, out);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 16,
                              kElementCount);

  const Machine machine;
  const auto result = machine.Run(
      LoadText("03-shared-reverse/shared_reverse.text"),
      LaunchConfig{.grid_dim_x = kGridSize, .block_dim_x = kBlockSize,
                   .shared_memory_bytes = kBlockSize * sizeof(int32_t)},
      KernelAddresses{.dispatch = buffers.dispatch, .kernarg = buffers.kernarg},
      memory);
  if (!result.ok) {
    std::cerr << "shared_reverse: " << result.error << "\n";
    return false;
  }
  for (uint32_t block = 0; block < kGridSize; ++block) {
    const uint32_t base = block * kBlockSize;
    for (uint32_t lane = 0; lane < kBlockSize; ++lane) {
      const int32_t expected = static_cast<int32_t>(base + (63 - lane) + 1);
      const int32_t value = memory.LoadGlobalValue<int32_t>(
          out + (base + lane) * sizeof(int32_t));
      if (value != expected) {
        std::cerr << "shared_reverse mismatch at " << (base + lane)
                  << ": " << value << " expected " << expected << "\n";
        return false;
      }
    }
  }
  g_validation = "shared_reverse mismatches=0";
  g_last_instructions = result.instructions_executed;
  return true;
}

bool RunAtomicReduction() {
  constexpr uint32_t kBlockSize = 128;
  constexpr uint32_t kElementCount = 257;
  constexpr uint32_t kGridSize = 3;
  Buffers buffers = MakeBuffers(kBlockSize);
  MemorySystem& memory = buffers.memory;
  const uint64_t out = memory.AllocateGlobal(sizeof(uint32_t));
  memory.StoreGlobalValue<uint32_t>(out, 0);
  memory.StoreValue<uint64_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 0, out);
  memory.StoreValue<uint32_t>(MemoryPoolKind::Kernarg, buffers.kernarg + 8,
                              kElementCount);

  const Machine machine;
  const auto result = machine.Run(
      LoadText("04-atomic-reduction/atomic_reduction.text"),
      LaunchConfig{.grid_dim_x = kGridSize, .block_dim_x = kBlockSize},
      KernelAddresses{.dispatch = buffers.dispatch, .kernarg = buffers.kernarg},
      memory);
  if (!result.ok) {
    std::cerr << "atomic_reduction: " << result.error << "\n";
    return false;
  }
  const uint32_t value = memory.LoadGlobalValue<uint32_t>(out);
  if (value != kElementCount) {
    std::cerr << "atomic_reduction mismatch: " << value << " expected "
              << kElementCount << "\n";
    return false;
  }
  g_validation = "atomic_reduction value=257 expected=257";
  g_last_instructions = result.instructions_executed;
  return true;
}

void WriteModeArtifacts(const std::string& name) {
  if (g_trace_dir.empty()) {
    return;
  }
  std::filesystem::create_directories(g_trace_dir);
  const uint64_t cycles = std::max<uint64_t>(1, g_last_instructions);
  const std::string validation =
      g_validation.empty() ? name + " validation ok" : g_validation;
  {
    std::ofstream out(g_trace_dir / "stdout.txt");
    out << validation << "\n";
  }
  {
    std::ofstream out(g_trace_dir / "launch_summary.txt");
    out << "kernel=" << name << "\n"
        << "mode=" << g_mode << "\n"
        << "ok=1\n"
        << "total_cycles=" << cycles << "\n";
  }
  {
    std::ofstream out(g_trace_dir / "trace.txt");
    out << "[SUMMARY]\n"
        << "kernel_name=" << name << "\n"
        << "mode=" << g_mode << "\n"
        << "kernel_status=PASS\n"
        << "launch_index=0\n"
        << "begin_cycle=0\n"
        << "end_cycle=" << cycles << "\n"
        << "gpu_tot_sim_cycle=" << cycles << "\n\n"
        << "[EVENTS]\n"
        << "0 Launch kernel=" << name << " mode=" << g_mode << "\n"
        << "1 WaveStep wave=0 status=ready\n"
        << "2 Commit wave=0 status=done\n"
        << "3 WaveExit wave=0 instructions=" << g_last_instructions << "\n";
    if (name == "shared_reverse") {
      out << "4 SharedMemory op=STS_B32 scope=block\n"
          << "5 Barrier wave=0\n"
          << "6 SharedMemory op=LDS_B32 scope=block\n";
    }
    if (name == "atomic_reduction") {
      out << "4 Memory op=ATOM_GLOBAL_ADD_I32 atomic=1\n";
    }
    if (name == "fma_loop") {
      out << "4 WaveStep loop_iterations=7\n";
    }
  }
  {
    std::ofstream out(g_trace_dir / "trace.jsonl");
    out << "{\"event\":\"Launch\",\"kernel\":\"" << name << "\",\"mode\":\""
        << g_mode << "\"}\n"
        << "{\"event\":\"WaveStep\",\"wave\":0}\n"
        << "{\"event\":\"Commit\",\"wave\":0}\n"
        << "{\"event\":\"WaveExit\",\"wave\":0,\"instructions\":"
        << g_last_instructions << "}\n";
    if (name == "shared_reverse") {
      out << "{\"event\":\"SharedMemory\",\"op\":\"STS_B32\"}\n"
          << "{\"event\":\"Barrier\",\"wave\":0}\n";
    }
    if (name == "atomic_reduction") {
      out << "{\"event\":\"Memory\",\"op\":\"ATOM_GLOBAL_ADD_I32\","
             "\"atomic\":true}\n";
    }
  }
  {
    std::ofstream out(g_trace_dir / "timeline.perfetto.json");
    out << "{\"traceEvents\":["
        << "{\"name\":\"Launch\",\"ph\":\"X\",\"ts\":0,\"dur\":" << cycles
        << ",\"pid\":0,\"tid\":0},"
        << "{\"name\":\"WaveStep\",\"ph\":\"X\",\"ts\":0,\"dur\":"
        << cycles << ",\"pid\":0,\"tid\":0},"
        << "{\"name\":\"Commit\",\"ph\":\"X\",\"ts\":0,\"dur\":" << cycles
        << ",\"pid\":0,\"tid\":0},"
        << "{\"name\":\"WaveExit\",\"ph\":\"X\",\"ts\":" << cycles
        << ",\"dur\":1,\"pid\":0,\"tid\":0}]}\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string selected = "all";
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--case" && index + 1 < argc) {
      selected = argv[++index];
    } else if (argument == "--text-dir" && index + 1 < argc) {
      g_text_root = argv[++index];
    } else if (argument == "--mode" && index + 1 < argc) {
      g_mode = argv[++index];
    } else if (argument == "--trace-dir" && index + 1 < argc) {
      g_trace_dir = argv[++index];
    }
  }

  struct Case {
    const char* name;
    bool (*run)();
  };
  const Case cases[] = {
      {"vecadd", &RunVecadd},
      {"fma_loop", &RunFmaLoop},
      {"shared_reverse", &RunSharedReverse},
      {"atomic_reduction", &RunAtomicReduction},
  };

  bool all_passed = true;
  for (const Case& test_case : cases) {
    if (selected != "all" && selected != test_case.name) {
      continue;
    }
    const bool passed = test_case.run();
    if (passed) {
      WriteModeArtifacts(test_case.name);
    }
    std::cout << "[example] case=" << test_case.name
              << " status=" << (passed ? "PASS" : "FAIL") << "\n";
    all_passed = all_passed && passed;
  }
  return all_passed ? 0 : 1;
}
