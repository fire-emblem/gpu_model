// vecadd_volume_model.cpp - run the vecadd_volume device ELF in the cycle model.
//
// The device ELF is extracted from the same host binary as
// vecadd_volume_bench.cu, so the model executes the identical timed kernel.
//
// Usage:
//   vecadd_volume_model <vecadd_volume.device.elf> [options]
// Options (root-cause ablation):
//   --label NAME            output kind = vecadd_model_<NAME>
//   --latency N             flat GVM result latency (disables the cache model)
//   --gvm off|on            disable/enable the GVM coalescing/bandwidth model
//   --gvm-bw N              shared GVM bandwidth bytes/cycle
//   --load-base N           per-load issue base
//   --load-line N           per-load per-line issue cost
//   --store-base N          per-store issue base
//   --store-line-milli N    per-store per-line cost (milli-cycles)
//   --store-bw N            shared store bandwidth bytes/cycle
//   --single GRID,N         run only one configuration
// Output CSV: kind,grid,n,cycles

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "runtime/exec_engine/exec_engine.h"
#include "runtime/maca_runtime/maca_runtime.h"
#include "utils/config/kernel_arg_pack.h"

using namespace gpu_model;

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <vecadd_volume.device.elf> [options]\n",
                 argv[0]);
    return 2;
  }
  const char *label = nullptr;
  std::optional<uint64_t> latency;
  std::optional<GlobalAccessModelSpec> gvm;
  bool gvm_off = false;
  GlobalAccessModelSpec gvm_spec;
  int only_grid = -1;
  int only_n = -1;
  for (int i = 2; i < argc; ++i) {
    auto take = [&](const char *name) -> const char * {
      if (i + 1 < argc && std::strcmp(argv[i], name) == 0) {
        return argv[++i];
      }
      return nullptr;
    };
    if (const char *v = take("--label")) {
      label = v;
    } else if (const char *v = take("--latency")) {
      latency = std::strtoull(v, nullptr, 10);
    } else if (const char *v = take("--gvm")) {
      gvm = gvm_spec;
      gvm->enabled = std::strcmp(v, "off") != 0;
      gvm_off = std::strcmp(v, "off") == 0;
    } else if (const char *v = take("--gvm-bw")) {
      gvm = gvm_spec;
      gvm->enabled = true;
      gvm->shared_bandwidth_bytes_per_cycle = std::strtoull(v, nullptr, 10);
    } else if (const char *v = take("--load-base")) {
      gvm = gvm_spec;
      gvm->enabled = true;
      gvm->load_base_issue_cycles = std::strtoull(v, nullptr, 10);
    } else if (const char *v = take("--load-line")) {
      gvm = gvm_spec;
      gvm->enabled = true;
      gvm->load_per_line_issue_cycles = std::strtoull(v, nullptr, 10);
    } else if (const char *v = take("--store-base")) {
      gvm = gvm_spec;
      gvm->enabled = true;
      gvm->store_base_issue_cycles = std::strtoull(v, nullptr, 10);
    } else if (const char *v = take("--store-line-milli")) {
      gvm = gvm_spec;
      gvm->enabled = true;
      gvm->store_per_line_milli_cycles = std::strtoull(v, nullptr, 10);
    } else if (const char *v = take("--store-bw")) {
      gvm = gvm_spec;
      gvm->enabled = true;
      gvm->store_shared_bandwidth_bytes_per_cycle = std::strtoull(v, nullptr, 10);
    } else if (const char *v = take("--single")) {
      int grid = 0, n = 0;
      if (std::sscanf(v, "%d,%d", &grid, &n) != 2) {
        std::fprintf(stderr, "bad --single value: %s\n", v);
        return 2;
      }
      only_grid = grid;
      only_n = n;
    } else {
      std::fprintf(stderr, "unknown option: %s\n", argv[i]);
      return 2;
    }
  }

  ExecEngine engine;
  if (latency.has_value()) {
    engine.SetFixedGlobalMemoryLatency(*latency);
  }
  if (gvm.has_value()) {
    engine.SetGlobalAccessModel(*gvm);
  }
  MacaRuntime runtime(&engine);
  const std::vector<MacaKernel> &kernels = runtime.LoadModule(argv[1]);
  if (kernels.size() != 1) {
    std::fprintf(stderr, "expected one kernel, got %zu\n", kernels.size());
    return 1;
  }
  constexpr int kMaxN = 262144;
  constexpr int kMaxGrid = 208;
  const uint64_t out = runtime.Malloc(kMaxN * sizeof(float));
  const uint64_t a = runtime.Malloc(kMaxN * sizeof(float));
  const uint64_t b = runtime.Malloc(kMaxN * sizeof(float));
  const uint64_t tm = runtime.Malloc(kMaxGrid * sizeof(long long));
  std::vector<float> host(kMaxN, 1.0f);
  runtime.CopyToDevice(a, std::span<const float>(host));
  runtime.CopyToDevice(b, std::span<const float>(host));

  const int sizes[] = {4096, 16384, 65536, 262144};
  const int grids[4][5] = {
      {1, 2, 4, 8, 16},
      {1, 8, 16, 32, 64},
      {1, 8, 52, 104, 208},
      {1, 8, 52, 104, 208},
  };
  const std::string kind =
      label ? std::string("vecadd_model_") + label : std::string("vecadd_model");
  std::printf("kind,grid,n,cycles\n");
  for (int si = 0; si < 4; ++si) {
    const int n = sizes[si];
    for (int gi = 0; gi < 5; ++gi) {
      const int grid = grids[si][gi];
      if (only_grid >= 0 && (grid != only_grid || n != only_n)) continue;
      KernelArgPack args;
      args.PushU64(out);
      args.PushU64(a);
      args.PushU64(b);
      args.PushU32(static_cast<uint32_t>(n));
      args.PushU64(tm);
      const LaunchResult result = runtime.LaunchKernel(
          kernels.front(),
          LaunchConfig{.grid_dim_x = static_cast<uint32_t>(grid),
                       .block_dim_x = 256},
          args, ExecutionMode::Cycle);
      if (!result.ok) {
        std::fprintf(stderr, "grid=%d n=%d: %s\n", grid, n,
                     result.error_message.c_str());
        return 1;
      }
      std::printf("%s,%d,%d,%llu\n", kind.c_str(), grid, n,
                  static_cast<unsigned long long>(result.total_cycles));
    }
  }
  (void)gvm_off;
  return 0;
}
