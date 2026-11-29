// microbench.cu - C500 (xcore1000) clock64 calibration microbenchmarks.
//
// Measures core-clock ticks for the cycle-model parameters documented in
// docs/cycle-model.md. Each timed region brackets the kernel loop with
// clock64(); a 64-thread block is one wave. Unless stated otherwise the host
// launches 104 blocks (one per AP) and the reported min/median/max are over
// blocks (and repeated launches).
//
// Build (requires the MACA toolchain):
//   mxcc -O2 -offload-arch=xcore1000 -I../../examples/common \
//        -I"$CUDA_PATH/include" -L"$MACA_PATH/lib" -lruntime_cu \
//        microbench.cu -o build/microbench
//
// Run one mode (see main()): dep ind waves scalar mix lds gvm barrier launch
// Output is CSV on stdout; run_calibration.sh wraps the whole matrix.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

// ---------------------------------------------------------------- issue/latency

// Dependent vector chain: one accumulator, `iters` dependent FMKAs.
extern "C" __global__ void k_dep(float *out, long long *tm, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = out[i];
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int k = 0; k < iters; ++k) x = x * 1.0001f + 0.25f;
  unsigned long long t1 = clock64();
  out[i] = x;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

// NACC independent FMKA accumulator chains.
template <int NACC>
__global__ void k_ind(float *out, long long *tm, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float a[NACC];
#pragma unroll
  for (int j = 0; j < NACC; ++j) a[j] = out[i] + (float)j;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int k = 0; k < iters; ++k) {
#pragma unroll
    for (int j = 0; j < NACC; ++j) a[j] = a[j] * 1.0001f + (float)j * 0.25f;
  }
  unsigned long long t1 = clock64();
  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < NACC; ++j) s += a[j];
  out[i] = s;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

// Per-wave start clock and duration: tm[block*64 + wave*2 + {0,1}].
// All waves of a block share one AP clock domain, so starts are comparable.
template <int NACC>
__global__ void k_wavestart(float *out, long long *tm, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float a[NACC];
#pragma unroll
  for (int j = 0; j < NACC; ++j) a[j] = out[i] + (float)j;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int k = 0; k < iters; ++k) {
#pragma unroll
    for (int j = 0; j < NACC; ++j) a[j] = a[j] * 1.0001f + (float)j * 0.25f;
  }
  unsigned long long t1 = clock64();
  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < NACC; ++j) s += a[j];
  out[i] = s;
  if ((threadIdx.x & 63) == 0) {
    int wave = threadIdx.x / 64;
    tm[blockIdx.x * 64 + wave * 2 + 0] = (long long)t0;
    tm[blockIdx.x * 64 + wave * 2 + 1] = (long long)(t1 - t0);
  }
}

// Uniform scalar dependent chain (loop control + scalar ALU).
extern "C" __global__ void k_scalar(int *out, long long *tm, int iters, int seed) {
  int s = seed + (int)threadIdx.x * 0;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int k = 0; k < iters; ++k) s = s * 3 + 1;
  unsigned long long t1 = clock64();
  if (s == 0x12345) out[0] = s;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

// 8 independent FMKAs + NS independent scalar chains per iteration.
template <int NS>
__global__ void k_mixn(float *out, long long *tm, int iters, int seed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float a[8];
  float c[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) { a[j] = out[i] + (float)j; c[j] = 0.25f * (float)j; }
  int s[NS > 0 ? NS : 1];
#pragma unroll
  for (int j = 0; j < NS; ++j) s[j] = seed + j;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int k = 0; k < iters; ++k) {
#pragma unroll
    for (int j = 0; j < NS; ++j) s[j] = s[j] * 3 + 1;
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = a[j] * 1.0001f + c[j];
  }
  unsigned long long t1 = clock64();
  float f = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) f += a[j];
  int g = 0;
#pragma unroll
  for (int j = 0; j < NS; ++j) g += (s[j] == 0x12345);
  out[i] = f + (float)g;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

// ------------------------------------------------------------------- memory

// Broadcast LDS dependent chase: every lane follows the same chain.
extern "C" __global__ void k_lds_bcast(long long *tm, int *out, int len, int rounds) {
  __shared__ int idx[4096];
  if (threadIdx.x == 0)
    for (int j = 0; j < len; ++j)
      idx[j] = (int)(sizeof(int)) * ((j + 1) % len);
  __syncthreads();
  int p = 0;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) p = idx[p / (int)sizeof(int)];
  unsigned long long t1 = clock64();
  if (p == 0x12345) out[0] = p;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

// LDS throughput: 8 independent loads per iteration.
extern "C" __global__ void k_lds_tp(long long *tm, int *out, int rounds, int mask) {
  __shared__ int idx[4096];
  for (int j = threadIdx.x; j < 4096; j += blockDim.x) idx[j] = j * 3 + 1;
  __syncthreads();
  int lane = threadIdx.x;
  int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    int base = (lane + r * 8) & mask;
    a0 += idx[(base + 0) & mask];
    a1 += idx[(base + 1) & mask];
    a2 += idx[(base + 2) & mask];
    a3 += idx[(base + 3) & mask];
    a4 += idx[(base + 4) & mask];
    a5 += idx[(base + 5) & mask];
    a6 += idx[(base + 6) & mask];
    a7 += idx[(base + 7) & mask];
  }
  unsigned long long t1 = clock64();
  int s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
  if (s == 0x12345) out[blockIdx.x * blockDim.x + lane] = s;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

// Fill a strided byte-offset chain: g[j] = ((j+stride)&(len-1))*4.
extern "C" __global__ void k_fill(int *g, int len, int stride) {
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < len;
       j += gridDim.x * blockDim.x)
    g[j] = (int)(((long long)(j + stride) & (len - 1)) * 4);
}

// Dependent broadcast global chase.
extern "C" __global__ void k_gvm_bcast(long long *tm, int *out, int *g, int rounds) {
  int p = 0;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) p = g[p >> 2];
  unsigned long long t1 = clock64();
  if (p == 0x12345) out[0] = p;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

// LDS bank-conflict throughput: 8 independent loads per round.
// stride == 0 -> all lanes read the same address (broadcast);
// stride > 0 -> lane l reads idx[(l*stride + r*8 + k) & 4095].
extern "C" __global__ void k_lds_bank(long long *tm, int *out, int stride, int rounds) {
  __shared__ int idx[4096];
  for (int j = threadIdx.x; j < 4096; j += blockDim.x) idx[j] = j * 3 + 1;
  __syncthreads();
  int lane = threadIdx.x;
  int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    int base = (stride == 0) ? (r * 8) : (lane * stride + r * 8);
    a0 += idx[(base + 0) & 4095];
    a1 += idx[(base + 1) & 4095];
    a2 += idx[(base + 2) & 4095];
    a3 += idx[(base + 3) & 4095];
    a4 += idx[(base + 4) & 4095];
    a5 += idx[(base + 5) & 4095];
    a6 += idx[(base + 6) & 4095];
    a7 += idx[(base + 7) & 4095];
  }
  unsigned long long t1 = clock64();
  int s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
  if (s == 0x12345) out[blockIdx.x * blockDim.x + lane] = s;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

// GVM coalescing: 8 independent loads per round, lane l accesses
// g[(l*stride + r*8 + k) & mask]. stride 1 = coalesced 256B per load;
// larger strides scatter the lanes over more 64B lines.
extern "C" __global__ void k_gvm_pattern(long long *tm, int *g, int stride,
                                         int rounds, int mask) {
  const int lane = threadIdx.x;
  int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  const int lane_base = lane * stride;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    const int base = lane_base + r * 8;
    a0 += g[(base + 0) & mask];
    a1 += g[(base + 1) & mask];
    a2 += g[(base + 2) & mask];
    a3 += g[(base + 3) & mask];
    a4 += g[(base + 4) & mask];
    a5 += g[(base + 5) & mask];
    a6 += g[(base + 6) & mask];
    a7 += g[(base + 7) & mask];
  }
  unsigned long long t1 = clock64();
  int s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
  if (s == 0x12345) g[0] = s;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

// Vector integer ALU chains (simple/light class provenance).
extern "C" __global__ void k_alu_mad(int *out, long long *tm, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int x = out[i];
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int k = 0; k < iters; ++k) x = x * 3 + 1;
  unsigned long long t1 = clock64();
  out[i] = x;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

extern "C" __global__ void k_alu_xor(int *out, long long *tm, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int x = out[i];
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int k = 0; k < iters; ++k) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
  }
  unsigned long long t1 = clock64();
  out[i] = x;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

template <int NACC>
__global__ void k_alu_mad8(int *out, long long *tm, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int a[NACC];
#pragma unroll
  for (int j = 0; j < NACC; ++j) a[j] = out[i] + j;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int k = 0; k < iters; ++k) {
#pragma unroll
    for (int j = 0; j < NACC; ++j) a[j] = a[j] * 3 + 1;
  }
  unsigned long long t1 = clock64();
  int sum = 0;
#pragma unroll
  for (int j = 0; j < NACC; ++j) sum += a[j];
  out[i] = sum;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

// GVM store throughput: 8 independent stores per round.
extern "C" __global__ void k_gvm_store(long long *tm, int *g, int stride, int rounds) {
  const int lane = threadIdx.x;
  const int lane_base = lane * stride;
  const int v = lane + 1;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    const int base = lane_base + r * 8;
    g[(base + 0) & ((1 << 18) - 1)] = v;
    g[(base + 1) & ((1 << 18) - 1)] = v + 1;
    g[(base + 2) & ((1 << 18) - 1)] = v + 2;
    g[(base + 3) & ((1 << 18) - 1)] = v + 3;
    g[(base + 4) & ((1 << 18) - 1)] = v + 4;
    g[(base + 5) & ((1 << 18) - 1)] = v + 5;
    g[(base + 6) & ((1 << 18) - 1)] = v + 6;
    g[(base + 7) & ((1 << 18) - 1)] = v + 7;
  }
  unsigned long long t1 = clock64();
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

// GVM throughput: 8 independent loads per iteration from a small array.
extern "C" __global__ void k_gvm_tp(long long *tm, int *g, int rounds, int mask) {
  int lane = threadIdx.x;
  int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    int base = (lane * 4 + r * 32) & mask;
    a0 += g[(base + 0) & mask];
    a1 += g[(base + 8) & mask];
    a2 += g[(base + 16) & mask];
    a3 += g[(base + 24) & mask];
    a4 += g[(base + 32) & mask];
    a5 += g[(base + 40) & mask];
    a6 += g[(base + 48) & mask];
    a7 += g[(base + 56) & mask];
  }
  unsigned long long t1 = clock64();
  int s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
  if (s == 0x12345) g[0] = s;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

// -------------------------------------------------------------------- sync

extern "C" __global__ void k_barrier(int *out, long long *tm, int reps) {
  __shared__ int s[512];
  s[threadIdx.x] = threadIdx.x;
  __syncthreads();
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    s[threadIdx.x] ^= (threadIdx.x + r);
    __syncthreads();
  }
  unsigned long long t1 = clock64();
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
  out[blockIdx.x * blockDim.x + threadIdx.x] = s[threadIdx.x];
}

// Empty kernel: per-block entry clock and duration. Entry clocks are only
// comparable within one AP (clock domains are not synchronized across APs).
extern "C" __global__ void k_empty(long long *tm) {
  unsigned long long t0 = clock64();
  unsigned long long t1 = clock64();
  if (threadIdx.x == 0) {
    tm[blockIdx.x * 2 + 0] = (long long)t0;
    tm[blockIdx.x * 2 + 1] = (long long)(t1 - t0);
  }
}

// Per-wave sharing probe: uniform scalar chain and LDS loop, block sizes
// 256 (1 wave/PEU) and 512 (2 waves/PEU).
extern "C" __global__ void k_share_scalar(long long *tm, int iters, int seed) {
  int s = seed + (int)threadIdx.x * 0;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int k = 0; k < iters; ++k) s = s * 3 + 1;
  unsigned long long t1 = clock64();
  if (s == 0x12345 && tm[0] == 12345) tm[1] = 1;
  if ((threadIdx.x & 63) == 0)
    tm[blockIdx.x * 32 + threadIdx.x / 64] = (long long)(t1 - t0);
}

extern "C" __global__ void k_share_lds(long long *tm, int iters, int stride) {
  __shared__ int sm[4096];
  for (int j = threadIdx.x; j < 4096; j += blockDim.x) sm[j] = j * 3 + 1;
  __syncthreads();
  const int lane = threadIdx.x & 63;
  const int lane_base = lane * stride;
  int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int k = 0; k < iters; ++k) {
    const int base = lane_base + k * 8;
    a0 += sm[(base + 0) & 4095];
    a1 += sm[(base + 1) & 4095];
    a2 += sm[(base + 2) & 4095];
    a3 += sm[(base + 3) & 4095];
    a4 += sm[(base + 4) & 4095];
    a5 += sm[(base + 5) & 4095];
    a6 += sm[(base + 6) & 4095];
    a7 += sm[(base + 7) & 4095];
  }
  unsigned long long t1 = clock64();
  int sum = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
  if (sum == 0x12345 && tm[0] == 12345) tm[1] = sum;
  if ((threadIdx.x & 63) == 0)
    tm[blockIdx.x * 32 + threadIdx.x / 64] = (long long)(t1 - t0);
}

// -------------------------------------------------------------------- host

static const int kMaxBlocks = 512;
static long long *d_tm = nullptr;
static long long h_tm[kMaxBlocks * 64];

static std::vector<long long> Fetch(int n) {
  mcMemcpy(h_tm, d_tm, (size_t)n * sizeof(long long), mcMemcpyDeviceToHost);
  std::vector<long long> v(h_tm, h_tm + n);
  std::sort(v.begin(), v.end());
  return v;
}

template <int NACC>
static void RunInd(const char *name, int iters, int block, int grid, int reps,
                   float *dout) {
  for (int r = 0; r < reps; ++r) {
    k_ind<NACC><<<grid, block>>>(dout, d_tm, iters);
    mcDeviceSynchronize();
    std::vector<long long> v = Fetch(grid);
    printf("%s,%d,%d,%d,%d,%lld,%lld,%lld\n", name, iters, block, grid, r,
           (long long)v.front(), (long long)v[v.size() / 2], (long long)v.back());
  }
}

static void RunDep(int iters, int block, int grid, int reps, float *dout) {
  for (int r = 0; r < reps; ++r) {
    k_dep<<<grid, block>>>(dout, d_tm, iters);
    mcDeviceSynchronize();
    std::vector<long long> v = Fetch(grid);
    printf("dep,%d,%d,%d,%d,%lld,%lld,%lld\n", iters, block, grid, r,
           (long long)v.front(), (long long)v[v.size() / 2], (long long)v.back());
  }
}

template <int NS>
static void RunMixn(int iters, float *dout) {
  k_mixn<NS><<<104, 64>>>(dout, d_tm, iters, 1);
  mcDeviceSynchronize();
}

int main(int argc, char **argv) {
  const int grid = 104;
  if (mcMalloc((void **)&d_tm, sizeof(h_tm)) != mcSuccess) return 1;
  float *dout = nullptr;
  if (mcMalloc((void **)&dout, 4u * 1024 * 1024) != mcSuccess) return 1;
  int *dint = nullptr;
  if (mcMalloc((void **)&dint, 4u * 1024 * 1024) != mcSuccess) return 1;
  std::vector<float> h(1024 * 1024, 1.0f);
  mcMemcpy(dout, h.data(), h.size() * sizeof(float), mcMemcpyHostToDevice);
  mcDeviceSynchronize();
  k_dep<<<grid, 64>>>(dout, d_tm, 8);  // warm-up
  mcDeviceSynchronize();

  const char *mode = argc > 1 ? argv[1] : "dep";
  if (!strcmp(mode, "dep")) {
    for (int iters : {8, 16, 32, 64, 128, 256}) RunDep(iters, 64, grid, 5, dout);
  } else if (!strcmp(mode, "ind")) {
    RunInd<1>("ind1", 64, 64, grid, 5, dout);
    RunInd<2>("ind2", 64, 64, grid, 5, dout);
    RunInd<4>("ind4", 64, 64, grid, 5, dout);
    RunInd<8>("ind8", 64, 64, grid, 5, dout);
    RunInd<16>("ind16", 64, 64, grid, 5, dout);
  } else if (!strcmp(mode, "waves")) {
    // Cover 1..16 waves to expose the wave launch/dispatch grouping.
    // argv[2] optionally overrides the iteration count (default 64); a short
    // loop separates the wave dispatch delay from wave-slot residency.
    const int wv_iters = argc > 2 ? atoi(argv[2]) : 64;
    const int blocks[] = {64,  128, 192, 256, 320, 384, 448, 512,
                          576, 640, 704, 768, 832, 896, 960, 1024};
    for (int block : blocks) {
      int waves = block / 64;
      k_wavestart<8><<<grid, block>>>(dout, d_tm, wv_iters);
      mcDeviceSynchronize();
      mcMemcpy(h_tm, d_tm, (size_t)grid * 64 * sizeof(long long),
               mcMemcpyDeviceToHost);
      long long base = h_tm[0];
      for (int w = 1; w < waves; ++w) base = std::min(base, h_tm[w * 2]);
      printf("wavecfg,%d,%d", block, waves);
      for (int w = 0; w < waves; ++w)
        printf(",%d:%lld/%lld", w, h_tm[w * 2] - base, h_tm[w * 2 + 1]);
      printf("\n");
      printf("wavedur,%d,%d", block, waves);
      for (int w = 0; w < waves; ++w) {
        long long mn = 1LL << 60;
        for (int b = 0; b < grid; ++b) mn = std::min(mn, h_tm[b * 64 + w * 2 + 1]);
        printf(",%lld", mn);
      }
      printf("\n");
    }
  } else if (!strcmp(mode, "wavesreg")) {
    // 16-wave block with 1/8/32 accumulator variants: does the active-wave
    // limit depend on register pressure?
    const int wv_iters = argc > 2 ? atoi(argv[2]) : 8;
    for (int variant = 0; variant < 3; ++variant) {
      if (variant == 0) {
        k_wavestart<1><<<grid, 1024>>>(dout, d_tm, wv_iters);
      } else if (variant == 1) {
        k_wavestart<8><<<grid, 1024>>>(dout, d_tm, wv_iters);
      } else {
        k_wavestart<32><<<grid, 1024>>>(dout, d_tm, wv_iters);
      }
      mcDeviceSynchronize();
      mcMemcpy(h_tm, d_tm, (size_t)grid * 64 * sizeof(long long),
               mcMemcpyDeviceToHost);
      long long base = h_tm[0];
      for (int w = 1; w < 16; ++w) base = std::min(base, h_tm[w * 2]);
      printf("wavesreg,%d", variant == 0 ? 1 : (variant == 1 ? 8 : 32));
      for (int w = 0; w < 16; ++w) {
        printf(",%d:%lld/%lld", w, h_tm[w * 2] - base, h_tm[w * 2 + 1]);
      }
      printf("\n");
    }
  } else if (!strcmp(mode, "scalar")) {
    for (int iters : {8, 16, 32, 64, 128, 256}) {
      for (int r = 0; r < 5; ++r) {
        k_scalar<<<grid, 64>>>(dint, d_tm, iters, 1);
        mcDeviceSynchronize();
        std::vector<long long> v = Fetch(grid);
        printf("scalar,%d,64,%d,%d,%lld,%lld,%lld\n", iters, grid, r,
               (long long)v.front(), (long long)v[v.size() / 2],
               (long long)v.back());
      }
    }
  } else if (!strcmp(mode, "mix")) {
    for (int r = 0; r < 3; ++r) {
      RunMixn<0>(64, dout);
      long long ns0 = Fetch(grid)[52];
      RunMixn<1>(64, dout);
      long long ns1 = Fetch(grid)[52];
      RunMixn<2>(64, dout);
      long long ns2 = Fetch(grid)[52];
      RunMixn<4>(64, dout);
      long long ns4 = Fetch(grid)[52];
      RunMixn<8>(64, dout);
      long long ns8 = Fetch(grid)[52];
      printf("mixn,64,64,%d,%d,ns0=%lld,ns1=%lld,ns2=%lld,ns4=%lld,ns8=%lld\n",
             grid, r, ns0, ns1, ns2, ns4, ns8);
    }
  } else if (!strcmp(mode, "lds")) {
    for (int len : {16, 64, 256, 1024, 4096}) {
      for (int r = 0; r < 5; ++r) {
        k_lds_bcast<<<grid, 64>>>(d_tm, dint, len, 64);
        mcDeviceSynchronize();
        std::vector<long long> v = Fetch(grid);
        printf("ldsb,%d,%d,64,%d,%d,%lld,%lld,%lld\n", len, 64, grid, r,
               (long long)v.front(), (long long)v[v.size() / 2],
               (long long)v.back());
      }
    }
    for (int rounds : {16, 32, 64, 128}) {
      for (int r = 0; r < 5; ++r) {
        k_lds_tp<<<grid, 64>>>(d_tm, dint, rounds, 4095);
        mcDeviceSynchronize();
        std::vector<long long> v = Fetch(grid);
        printf("ldstp,%d,64,%d,%d,%lld,%lld,%lld\n", rounds, grid, r,
               (long long)v.front(), (long long)v[v.size() / 2],
               (long long)v.back());
      }
    }
  } else if (!strcmp(mode, "bank")) {
    for (int stride : {0, 1, 2, 4, 8, 16, 32}) {
      for (int rounds : {16, 64}) {
        for (int r = 0; r < 3; ++r) {
          k_lds_bank<<<grid, 64>>>(d_tm, dint, stride, rounds);
          mcDeviceSynchronize();
          std::vector<long long> v = Fetch(grid);
          printf("ldsbank,%d,%d,64,%d,%d,%lld,%lld,%lld\n", stride, rounds,
                 grid, r, (long long)v.front(), (long long)v[v.size() / 2],
                 (long long)v.back());
        }
      }
    }
  } else if (!strcmp(mode, "coalesce")) {
    int *g = nullptr;
    if (mcMalloc((void **)&g, 4u * 1024 * 1024) != mcSuccess) return 1;
    k_fill<<<grid, 256>>>(g, 1 << 20, 7);
    mcDeviceSynchronize();
    // Concurrency sweep: 1 block shows the per-wave cost, 104 saturates the
    // C500 memory system. Output: blocks,stride,64,blocks,rep,min,med,max.
    for (int nb : {1, 8, 32, 104}) {
      for (int stride : {1, 2, 32}) {
        for (int r = 0; r < 3; ++r) {
          k_gvm_pattern<<<nb, 64>>>(d_tm, g, stride, 64, (1 << 20) - 1);
          mcDeviceSynchronize();
          std::vector<long long> v = Fetch(nb);
          printf("coalesce,%d,%d,64,%d,%d,%lld,%lld,%lld\n", nb, stride, nb, r,
                 (long long)v.front(), (long long)v[v.size() / 2],
                 (long long)v.back());
        }
      }
    }
    mcFree(g);
  } else if (!strcmp(mode, "alu")) {
    for (int iters : {16, 64, 256}) {
      for (int r = 0; r < 3; ++r) {
        k_alu_mad<<<grid, 64>>>(dint, d_tm, iters);
        mcDeviceSynchronize();
        long long mad1 = Fetch(grid)[grid / 2];
        k_alu_xor<<<grid, 64>>>(dint, d_tm, iters);
        mcDeviceSynchronize();
        long long xor1 = Fetch(grid)[grid / 2];
        k_alu_mad8<8><<<grid, 64>>>(dint, d_tm, iters);
        mcDeviceSynchronize();
        long long mad8 = Fetch(grid)[grid / 2];
        printf("alu,%d,64,%d,%d,mad1=%lld,xor1=%lld,mad8=%lld\n", iters, grid,
               r, mad1, xor1, mad8);
      }
    }
  } else if (!strcmp(mode, "share")) {
    for (int block : {256, 512}) {
      const int waves = block / 64;
      k_share_scalar<<<grid, block>>>(d_tm, 64, 1);
      mcDeviceSynchronize();
      mcMemcpy(h_tm, d_tm, (size_t)grid * 32 * sizeof(long long),
               mcMemcpyDeviceToHost);
      printf("share,scalar,%d", block);
      for (int w = 0; w < waves; ++w) printf(",%lld", h_tm[w]);
      printf("\n");
      k_share_lds<<<grid, block>>>(d_tm, 64, 1);
      mcDeviceSynchronize();
      mcMemcpy(h_tm, d_tm, (size_t)grid * 32 * sizeof(long long),
               mcMemcpyDeviceToHost);
      printf("share,lds,%d", block);
      for (int w = 0; w < waves; ++w) printf(",%lld", h_tm[w]);
      printf("\n");
    }
  } else if (!strcmp(mode, "store")) {
    int *g = nullptr;
    if (mcMalloc((void **)&g, (size_t)(1 << 18) * sizeof(int)) != mcSuccess) return 1;
    for (int nb : {1, 104}) {
      for (int stride : {1, 2, 32}) {
        for (int r = 0; r < 3; ++r) {
          k_gvm_store<<<nb, 64>>>(d_tm, g, stride, 64);
          mcDeviceSynchronize();
          std::vector<long long> v = Fetch(nb);
          printf("store,%d,%d,64,%d,%d,%lld,%lld,%lld\n", nb, stride, nb, r,
                 (long long)v.front(), (long long)v[v.size() / 2],
                 (long long)v.back());
        }
      }
    }
    mcFree(g);
  } else if (!strcmp(mode, "gvm")) {
    int *g = nullptr;
    if (mcMalloc((void **)&g, 256u * 1024 * 1024) != mcSuccess) return 1;
    struct Case { int len; int stride; int rounds; } cases[] = {
        {262144, 1024, 64},       // 1MB region
        {1048576, 1024, 1024},    // 4MB region
        {67108864, 1024, 65536},  // 256MB region
    };
    for (auto c : cases) {
      k_fill<<<grid, 256>>>(g, c.len, c.stride);
      mcDeviceSynchronize();
      for (int r = 0; r < 3; ++r) {
        k_gvm_bcast<<<1, 64>>>(d_tm, dint, g, c.rounds);
        mcDeviceSynchronize();
        mcMemcpy(h_tm, d_tm, sizeof(long long), mcMemcpyDeviceToHost);
        printf("gvmd,%d,%d,%d,%d,%lld\n", c.len, c.stride, c.rounds, r, h_tm[0]);
      }
    }
    k_fill<<<grid, 256>>>(g, 262144, 7);
    mcDeviceSynchronize();
    for (int rounds : {16, 32, 64, 128}) {
      for (int r = 0; r < 3; ++r) {
        k_gvm_tp<<<grid, 64>>>(d_tm, g, rounds, 262143);
        mcDeviceSynchronize();
        std::vector<long long> v = Fetch(grid);
        printf("gvmtp,%d,64,%d,%d,%lld,%lld,%lld\n", rounds, grid, r,
               (long long)v.front(), (long long)v[v.size() / 2],
               (long long)v.back());
      }
    }
    mcFree(g);
  } else if (!strcmp(mode, "barrier")) {
    for (int block : {64, 128, 256, 512}) {
      for (int reps : {0, 1, 8, 64}) {
        for (int r = 0; r < 5; ++r) {
          k_barrier<<<grid, block>>>(dint, d_tm, reps);
          mcDeviceSynchronize();
          std::vector<long long> v = Fetch(grid);
          printf("barrier,%d,%d,%d,%d,%lld,%lld,%lld\n", reps, block, grid, r,
                 (long long)v.front(), (long long)v[v.size() / 2],
                 (long long)v.back());
        }
      }
    }
  } else if (!strcmp(mode, "launch")) {
    for (int g : {1, 16, 52, 104, 208, 416}) {
      for (int r = 0; r < 5; ++r) {
        k_empty<<<g, 64>>>(d_tm);
        mcDeviceSynchronize();
        mcMemcpy(h_tm, d_tm, (size_t)g * 2 * sizeof(long long),
                 mcMemcpyDeviceToHost);
        std::vector<long long> entry(g), dur(g);
        for (int b = 0; b < g; ++b) {
          entry[b] = h_tm[b * 2];
          dur[b] = h_tm[b * 2 + 1];
        }
        std::sort(entry.begin(), entry.end());
        std::sort(dur.begin(), dur.end());
        printf("empty,%d,64,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld\n", g, g, r,
               entry.front(), entry[entry.size() / 2], entry.back(),
               dur.front(), dur[dur.size() / 2], dur.back());
      }
    }
  } else {
    fprintf(stderr, "usage: %s dep|ind|waves|wavesreg|share|scalar|mix|alu|lds|bank|gvm|coalesce|store|barrier|launch\n",
            argv[0]);
    return 2;
  }
  return 0;
}
