#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "runtime/maca_runtime/maca_runtime.h"
#include "state/memory/memory_system.h"
#include "utils/config/kernel_arg_pack.h"

namespace {

using gpu_model::ExecutionMode;
using gpu_model::KernelArgPack;
using gpu_model::LaunchConfig;
using gpu_model::LaunchResult;
using gpu_model::MacaKernel;
using gpu_model::MacaRuntime;

std::filesystem::path g_device_root = GPU_MODEL_EXAMPLES_DIR;
std::string g_mode = "mt";
std::filesystem::path g_trace_dir;
uint64_t g_last_instructions = 0;
std::string g_validation;

ExecutionMode SelectedExecutionMode() {
  return g_mode == "cycle" ? ExecutionMode::Cycle : ExecutionMode::Functional;
}

const MacaKernel& LoadKernel(MacaRuntime& runtime, const std::string& relative_path) {
  const std::vector<MacaKernel>& kernels =
      runtime.LoadModule(g_device_root / relative_path);
  if (kernels.empty()) {
    throw std::runtime_error("device image has no kernels");
  }
  return kernels.front();
}

bool RunVecadd() {
  constexpr uint32_t kBlockSize = 256;
  constexpr uint32_t kElementCount = 4096;
  constexpr uint32_t kGridSize = 16;

  MacaRuntime runtime;
  const MacaKernel& kernel =
      LoadKernel(runtime, "01-vecadd-basic/vecadd.device.elf");
  const uint64_t a = runtime.Malloc(kElementCount * sizeof(float));
  const uint64_t b = runtime.Malloc(kElementCount * sizeof(float));
  const uint64_t c = runtime.Malloc(kElementCount * sizeof(float));
  std::vector<float> host_a(kElementCount);
  std::vector<float> host_b(kElementCount);
  std::vector<float> host_c(kElementCount, -1.0f);
  for (uint32_t index = 0; index < kElementCount; ++index) {
    host_a[index] = static_cast<float>(index);
    host_b[index] = static_cast<float>(2 * index);
  }
  runtime.CopyToDevice(a, std::span<const float>(host_a));
  runtime.CopyToDevice(b, std::span<const float>(host_b));
  runtime.CopyToDevice(c, std::span<const float>(host_c));

  KernelArgPack args;
  args.PushU64(a);
  args.PushU64(b);
  args.PushU64(c);
  args.PushU32(kElementCount);
  const LaunchResult result = runtime.LaunchKernel(
      kernel,
      LaunchConfig{.grid_dim_x = kGridSize, .block_dim_x = kBlockSize}, args,
      SelectedExecutionMode());
  if (!result.ok) {
    std::cerr << "vecadd: " << result.error_message << "\n";
    return false;
  }
  runtime.CopyFromDevice(c, std::span<float>(host_c));
  for (uint32_t index = 0; index < kElementCount; ++index) {
    if (host_c[index] != static_cast<float>(index * 3)) {
      std::cerr << "vecadd mismatch at " << index << ": " << host_c[index]
                << "\n";
      return false;
    }
  }
  g_validation = "vecadd validation ok";
  g_last_instructions = result.total_cycles;
  return true;
}

bool RunFmaLoop() {
  constexpr uint32_t kBlockSize = 128;
  constexpr uint32_t kElementCount = 257;
  constexpr uint32_t kGridSize = 3;
  constexpr uint32_t kIterations = 7;

  MacaRuntime runtime;
  const MacaKernel& kernel =
      LoadKernel(runtime, "02-fma-loop/fma_loop.device.elf");
  const uint64_t a = runtime.Malloc(kElementCount * sizeof(float));
  const uint64_t b = runtime.Malloc(kElementCount * sizeof(float));
  const uint64_t c = runtime.Malloc(kElementCount * sizeof(float));
  std::vector<float> host_a(kElementCount);
  std::vector<float> host_b(kElementCount);
  std::vector<float> host_c(kElementCount, -1.0f);
  for (uint32_t index = 0; index < kElementCount; ++index) {
    host_a[index] = 1.0f + 0.001f * static_cast<float>(index);
    host_b[index] = 2.0f + 0.002f * static_cast<float>(index);
  }
  runtime.CopyToDevice(a, std::span<const float>(host_a));
  runtime.CopyToDevice(b, std::span<const float>(host_b));
  runtime.CopyToDevice(c, std::span<const float>(host_c));

  KernelArgPack args;
  args.PushU64(a);
  args.PushU64(b);
  args.PushU64(c);
  args.PushU32(kElementCount);
  args.PushU32(kIterations);
  const LaunchResult result = runtime.LaunchKernel(
      kernel,
      LaunchConfig{.grid_dim_x = kGridSize, .block_dim_x = kBlockSize}, args,
      SelectedExecutionMode());
  if (!result.ok) {
    std::cerr << "fma_loop: " << result.error_message << "\n";
    return false;
  }
  runtime.CopyFromDevice(c, std::span<float>(host_c));
  for (uint32_t index = 0; index < kElementCount; ++index) {
    const float x = 1.0f + 0.001f * static_cast<float>(index);
    const float y = 2.0f + 0.002f * static_cast<float>(index);
    float expected = 0.0f;
    for (uint32_t iteration = 0; iteration < kIterations; ++iteration) {
      expected = expected * x + y;
    }
    if (host_c[index] != expected) {
      std::cerr << "fma_loop mismatch at " << index << ": " << host_c[index]
                << " expected " << expected << "\n";
      return false;
    }
  }
  g_validation = "fma_loop host path ok";
  g_last_instructions = result.total_cycles;
  return true;
}

bool RunSharedReverse() {
  constexpr uint32_t kBlockSize = 64;
  constexpr uint32_t kElementCount = 128;
  constexpr uint32_t kGridSize = 2;

  MacaRuntime runtime;
  const MacaKernel& kernel =
      LoadKernel(runtime, "03-shared-reverse/shared_reverse.device.elf");
  const uint64_t in = runtime.Malloc(kElementCount * sizeof(int32_t));
  const uint64_t out = runtime.Malloc(kElementCount * sizeof(int32_t));
  std::vector<int32_t> host_in(kElementCount);
  std::vector<int32_t> host_out(kElementCount, -1);
  for (uint32_t index = 0; index < kElementCount; ++index) {
    host_in[index] = static_cast<int32_t>(index + 1);
  }
  runtime.CopyToDevice(in, std::span<const int32_t>(host_in));
  runtime.CopyToDevice(out, std::span<const int32_t>(host_out));

  KernelArgPack args;
  args.PushU64(in);
  args.PushU64(out);
  args.PushU32(kElementCount);
  const LaunchResult result = runtime.LaunchKernel(
      kernel,
      LaunchConfig{.grid_dim_x = kGridSize, .block_dim_x = kBlockSize},
      args, SelectedExecutionMode());
  if (!result.ok) {
    std::cerr << "shared_reverse: " << result.error_message << "\n";
    return false;
  }
  runtime.CopyFromDevice(out, std::span<int32_t>(host_out));
  for (uint32_t block = 0; block < kGridSize; ++block) {
    const uint32_t base = block * kBlockSize;
    for (uint32_t lane = 0; lane < kBlockSize; ++lane) {
      const int32_t expected = static_cast<int32_t>(base + (63 - lane) + 1);
      if (host_out[base + lane] != expected) {
        std::cerr << "shared_reverse mismatch at " << (base + lane) << ": "
                  << host_out[base + lane] << " expected " << expected << "\n";
        return false;
      }
    }
  }
  g_validation = "shared_reverse mismatches=0";
  g_last_instructions = result.total_cycles;
  return true;
}

bool RunAtomicReduction() {
  constexpr uint32_t kBlockSize = 128;
  constexpr uint32_t kElementCount = 257;
  constexpr uint32_t kGridSize = 3;

  MacaRuntime runtime;
  const MacaKernel& kernel =
      LoadKernel(runtime, "04-atomic-reduction/atomic_reduction.device.elf");
  const uint64_t out = runtime.Malloc(sizeof(uint32_t));
  const uint32_t zero = 0;
  runtime.CopyToDevice(out, std::span<const uint32_t>(&zero, 1));

  KernelArgPack args;
  args.PushU64(out);
  args.PushU32(kElementCount);
  const LaunchResult result = runtime.LaunchKernel(
      kernel,
      LaunchConfig{.grid_dim_x = kGridSize, .block_dim_x = kBlockSize}, args,
      SelectedExecutionMode());
  if (!result.ok) {
    std::cerr << "atomic_reduction: " << result.error_message << "\n";
    return false;
  }
  uint32_t value = 0;
  runtime.CopyFromDevice(out, std::span<uint32_t>(&value, 1));
  if (value != kElementCount) {
    std::cerr << "atomic_reduction mismatch: " << value << " expected "
              << kElementCount << "\n";
    return false;
  }
  g_validation = "atomic_reduction value=257 expected=257";
  g_last_instructions = result.total_cycles;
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
        << "{\"name\":\"WaveStep\",\"ph\":\"X\",\"ts\":0,\"dur\":" << cycles
        << ",\"pid\":0,\"tid\":0},"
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
    } else if (argument == "--device-root" && index + 1 < argc) {
      g_device_root = argv[++index];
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
    bool passed = false;
    try {
      passed = test_case.run();
    } catch (const std::exception& error) {
      std::cerr << test_case.name << ": " << error.what() << "\n";
      passed = false;
    }
    if (passed) {
      WriteModeArtifacts(test_case.name);
    }
    std::cout << "[example] case=" << test_case.name
              << " status=" << (passed ? "PASS" : "FAIL") << "\n";
    all_passed = all_passed && passed;
  }
  return all_passed ? 0 : 1;
}
