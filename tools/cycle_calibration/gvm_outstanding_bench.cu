// gvm_outstanding_bench.cu - measure the C500 GVM outstanding knee.
//
// Each iteration issues N independent broadcast loads from N distinct 128B
// lines, then consumes the results. The line sequence is spread over a 64MB
// buffer so the loads miss L1/L2, and the compiler cannot hoist them (the base
// depends on the round). T(N) is linear while N <= the outstanding/MSHR
// capacity; beyond the knee, extra loads wait for completions. Run with one
// block (single AP) and 104 blocks (full GPU).
//
// CSV: blocks,N,rounds,rep,min,median,max   (per-iteration cycles after the
// 16/256-round slope is derived by analyze; raw dump is per-launch block
// clock64).
//
// Build/run: mxcc ... gvm_outstanding_bench.cu -o build/gvm_outstanding_bench
//            MACA_VISIBLE_DEVICES=0 ./build/gvm_outstanding_bench

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

static constexpr int kLines = 1 << 19;          // 512K lines = 64MB
static constexpr int kInts = kLines * 32;       // 32 ints (128B) per line

template <int N>
__global__ void k_outstanding(int *out, long long *tm, int *g,
                              int rounds) {
  int a[N];
#pragma unroll
  for (int j = 0; j < N; ++j) a[j] = 0;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    const int base = (r * N * 977) & (kLines - 1);
    int d[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
      d[j] = g[((base + j) & (kLines - 1)) * 32];
    }
    asm volatile("" ::: "memory");
#pragma unroll
    for (int j = 0; j < N; ++j) {
      a[j] += d[j];
    }
  }
  unsigned long long t1 = clock64();
  int s = 0;
#pragma unroll
  for (int j = 0; j < N; ++j) s += a[j];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

typedef void (*Kernel)(int *, long long *, int *, int);

int main() {
  int *g = nullptr, *dout = nullptr;
  long long *tm = nullptr;
  if (mcMalloc((void **)&g, (size_t)kInts * sizeof(int)) != mcSuccess) return 1;
  if (mcMalloc((void **)&dout, (size_t)(1 << 20)) != mcSuccess) return 1;
  if (mcMalloc((void **)&tm, 104 * sizeof(long long)) != mcSuccess) return 1;
  std::vector<int> host(kInts, 1);
  mcMemcpy(g, host.data(), host.size() * sizeof(int), mcMemcpyHostToDevice);
  mcDeviceSynchronize();

  const Kernel kernels[6] = {
      k_outstanding<1>, k_outstanding<2>, k_outstanding<4>,
      k_outstanding<8>, k_outstanding<16>, k_outstanding<32>};
  const int ns[6] = {1, 2, 4, 8, 16, 32};
  std::vector<long long> htm(104);
  printf("blocks,N,rounds,rep,min,median,max\n");
  for (int blocks : {1, 104}) {
    for (int k = 0; k < 6; ++k) {
      for (int rounds : {16, 64, 256}) {
        for (int rep = 0; rep < 3; ++rep) {
          kernels[k]<<<blocks, 64>>>(dout, tm, g, rounds);
          mcDeviceSynchronize();
          mcMemcpy(htm.data(), tm, blocks * sizeof(long long),
                   mcMemcpyDeviceToHost);
          std::vector<long long> v(htm.begin(), htm.begin() + blocks);
          std::sort(v.begin(), v.end());
          printf("os,%d,%d,%d,%d,%lld,%lld,%lld\n", blocks, ns[k], rounds, rep,
                 (long long)v.front(), (long long)v[v.size() / 2],
                 (long long)v.back());
        }
      }
    }
  }
  return 0;
}
