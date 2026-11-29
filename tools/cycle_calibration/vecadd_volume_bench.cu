// vecadd_volume_bench.cu - vecadd size/block-count C500 timing matrix.
//
// The same timed kernel is extracted as a device ELF and executed by
// vecadd_volume_model.cpp, so hardware and model run the identical code.
// Sizes grow 4K -> 256K elements; grids cover 1..208 blocks (256 threads).
// Per-block clock64 durations are written to tm[blockIdx.x]; the host reports
// min/median/max over blocks for each configuration.
//
// Build/run via run_vecadd_volume_calibration.sh.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <cuda_runtime.h>

extern "C" __global__ void k_vecadd_timed(float *out, const float *a,
                                          const float *b, int n,
                                          long long *tm) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long t0 = clock64();
  for (; i < n; i += gridDim.x * blockDim.x) {
    out[i] = a[i] + b[i];
  }
  unsigned long long t1 = clock64();
  if (threadIdx.x == 0) {
    tm[blockIdx.x * 2 + 0] = (long long)t0;
    tm[blockIdx.x * 2 + 1] = (long long)t1;
  }
}

static const int kSizes[] = {4096, 16384, 65536, 262144};
// Per-size grids keep every block busy (grid * block <= n).
static const int kGrids[4][5] = {
    {1, 2, 4, 8, 16},
    {1, 8, 16, 32, 64},
    {1, 8, 52, 104, 208},
    {1, 8, 52, 104, 208},
};
static const int kBlock = 256;
static const int kMaxN = 262144;
static const int kMaxGrid = 208;

int main() {
  float *a = nullptr, *b = nullptr, *out = nullptr;
  long long *tm = nullptr;
  if (mcMalloc((void **)&a, kMaxN * sizeof(float)) != mcSuccess) return 1;
  if (mcMalloc((void **)&b, kMaxN * sizeof(float)) != mcSuccess) return 1;
  if (mcMalloc((void **)&out, kMaxN * sizeof(float)) != mcSuccess) return 1;
  if (mcMalloc((void **)&tm, kMaxGrid * 2 * sizeof(long long)) != mcSuccess) return 1;
  std::vector<float> host(kMaxN, 1.0f);
  mcMemcpy(a, host.data(), host.size() * sizeof(float), mcMemcpyHostToDevice);
  mcMemcpy(b, host.data(), host.size() * sizeof(float), mcMemcpyHostToDevice);
  mcDeviceSynchronize();

  std::vector<long long> htm(kMaxGrid * 2);
  printf("kind,grid,n,rep,min_dur,median_dur,ap_span\n");
  for (int si = 0; si < 4; ++si) {
    const int n = kSizes[si];
    for (int gi = 0; gi < 5; ++gi) {
      const int grid = kGrids[si][gi];
      for (int rep = 0; rep < 3; ++rep) {
        k_vecadd_timed<<<grid, kBlock>>>(out, a, b, n, tm);
        mcDeviceSynchronize();
        mcMemcpy(htm.data(), tm, (size_t)grid * 2 * sizeof(long long),
                 mcMemcpyDeviceToHost);
        std::vector<long long> dur;
        std::vector<long long> ap_min(104, (long long)1 << 62);
        std::vector<long long> ap_max(104, (long long)-1);
        for (int b = 0; b < grid; ++b) {
          const long long t0 = htm[b * 2 + 0];
          const long long t1 = htm[b * 2 + 1];
          dur.push_back(t1 - t0);
          const int ap = b % 104;
          ap_min[ap] = std::min(ap_min[ap], t0);
          ap_max[ap] = std::max(ap_max[ap], t1);
        }
        long long span = 0;
        for (int ap = 0; ap < 104; ++ap) {
          if (ap_max[ap] >= 0) span = std::max(span, ap_max[ap] - ap_min[ap]);
        }
        std::sort(dur.begin(), dur.end());
        printf("vecadd_hw,%d,%d,%d,%lld,%lld,%lld\n", grid, n, rep,
               (long long)dur.front(), (long long)dur[dur.size() / 2], span);
      }
    }
  }
  return 0;
}
