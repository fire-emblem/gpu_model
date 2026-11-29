// vecadd_volume_model.cpp - run the vecadd_volume device ELF in the cycle model.
//
// The device ELF is extracted from the same host binary as
// vecadd_volume_bench.cu, so the model executes the identical timed kernel.
// Usage: vecadd_volume_model <vecadd_volume.device.elf>
// Output CSV: vecadd_model,grid,n,cycles

#include <cstdio>
#include <span>
#include <vector>

#include "runtime/exec_engine/exec_engine.h"
#include "runtime/maca_runtime/maca_runtime.h"
#include "utils/config/kernel_arg_pack.h"

using namespace gpu_model;

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <vecadd_volume.device.elf>\n", argv[0]);
    return 2;
  }
  ExecEngine engine;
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
  std::printf("kind,grid,n,cycles\n");
  for (int si = 0; si < 4; ++si) {
    const int n = sizes[si];
    for (int gi = 0; gi < 5; ++gi) {
      const int grid = grids[si][gi];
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
      std::printf("vecadd_model,%d,%d,%llu\n", grid, n,
                  static_cast<unsigned long long>(result.total_cycles));
    }
  }
  return 0;
}
