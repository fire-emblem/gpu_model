// class_share_bench.cu - per-class multi-wave-per-PEU sharing on C500.
//
// One block per AP (104 blocks), 8 independent operators per iteration. Waves
// within a block are placed round-robin over the 4 PEUs (wave_id % 4), so a
// block of 512 threads has 2 waves/PEU (wave 0 and 4 share PEU0), and 1024
// threads has 4 waves/PEU. Every wave records its own clock64 start/duration:
//   tm[block * 32 + wave * 2 + 0] = start (AP clock domain)
//   tm[block * 32 + wave * 2 + 1] = duration
//
// Modes: fma, exp, mma (f16), lds. Compare wave w on PEU0 against wave w+4,
// w+8, w+12 to derive the per-class rank penalty.
//
// Build/run via run_calibration.sh (mode classshare).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));

static long long *d_tm;
static long long h_tm[104 * 32];

#define RECORD_WAVE(TM)                                                   \
  if ((threadIdx.x & 63) == 0) {                                         \
    int wave = threadIdx.x >> 6;                                         \
    TM[blockIdx.x * 32 + wave * 2 + 0] = (long long)t0;                  \
    TM[blockIdx.x * 32 + wave * 2 + 1] = (long long)(t1 - t0);           \
  }

// 8 independent vector ALU chains.
extern "C" __global__ void k_fma_share(float *out, long long *tm, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float a[8];
  float b = 1.0001f, c = 0.25f;
#pragma unroll
  for (int j = 0; j < 8; ++j) a[j] = out[i] + (float)j;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < iters; ++r) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float d;
      asm volatile("fma_f32 %0, %1, %2, %3"
                   : "=&r"(d) : "r"(a[j]), "r"(b), "r"(c));
      a[j] = d;
    }
  }
  unsigned long long t1 = clock64();
  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) s += a[j];
  out[i] = s;
  if ((threadIdx.x & 63) == 0) {
    int wave = threadIdx.x >> 6;
    tm[blockIdx.x * 32 + wave * 2 + 0] = (long long)t0;
    tm[blockIdx.x * 32 + wave * 2 + 1] = (long long)(t1 - t0);
  }
}

// 8 independent transcendental chains.
extern "C" __global__ void k_exp_share(float *out, long long *tm, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float a[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) a[j] = out[i] + (float)j;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < iters; ++r) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float d;
      asm volatile("exp_f32 %0, %1" : "=&r"(d) : "r"(a[j]));
      a[j] = d;
    }
  }
  unsigned long long t1 = clock64();
  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) s += a[j];
  out[i] = s;
  if ((threadIdx.x & 63) == 0) {
    int wave = threadIdx.x >> 6;
    tm[blockIdx.x * 32 + wave * 2 + 0] = (long long)t0;
    tm[blockIdx.x * 32 + wave * 2 + 1] = (long long)(t1 - t0);
  }
}

// 8 independent f16 MMA chains.
extern "C" __global__ void k_mma_share(f4 *out, long long *tm, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  h4 a = {};
  f4 c[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    c[j] = {};
    c[j][0] = out[i].x + (float)j;
  }
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < iters; ++r) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      f4 d;
      asm volatile("mma_16x16x16f16 %0, %1, %1, %2"
                   : "=&r"(d) : "r"(a), "r"(c[j]));
      c[j] = d;
    }
  }
  unsigned long long t1 = clock64();
  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) s += c[j][0];
  out[i] = {(float)s, 0, 0, 0};
  if ((threadIdx.x & 63) == 0) {
    int wave = threadIdx.x >> 6;
    tm[blockIdx.x * 32 + wave * 2 + 0] = (long long)t0;
    tm[blockIdx.x * 32 + wave * 2 + 1] = (long long)(t1 - t0);
  }
}

// 8 independent LDS broadcasts (inline asm, one address register).
extern "C" __global__ void k_lds_share(float *out, long long *tm, int iters,
                                       int sbase) {
  __shared__ int sm[4096];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  for (int j = threadIdx.x; j < 4096; j += blockDim.x) sm[j] = j * 3 + 1;
  __syncthreads();
  int ad = sbase;
  float a[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) a[j] = 0.0f;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < iters; ++r) {
    int d0, d1, d2, d3, d4, d5, d6, d7;
    asm volatile(
        "lds_b32 %0, %8, 0x0\n\tlds_b32 %1, %8, 0x10\n\t"
        "lds_b32 %2, %8, 0x20\n\tlds_b32 %3, %8, 0x30\n\t"
        "lds_b32 %4, %8, 0x40\n\tlds_b32 %5, %8, 0x50\n\t"
        "lds_b32 %6, %8, 0x60\n\tlds_b32 %7, %8, 0x70\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4),
          "=&r"(d5), "=&r"(d6), "=&r"(d7)
        : "r"(ad));
    a[0] += d0; a[1] += d1; a[2] += d2; a[3] += d3;
    a[4] += d4; a[5] += d5; a[6] += d6; a[7] += d7;
  }
  unsigned long long t1 = clock64();
  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) s += a[j];
  out[i] = sm[threadIdx.x] + s;
  if ((threadIdx.x & 63) == 0) {
    int wave = threadIdx.x >> 6;
    tm[blockIdx.x * 32 + wave * 2 + 0] = (long long)t0;
    tm[blockIdx.x * 32 + wave * 2 + 1] = (long long)(t1 - t0);
  }
}

int main(int argc, char **argv) {
  const int grid = 104;
  if (mcMalloc((void **)&d_tm, sizeof(h_tm)) != mcSuccess) return 1;
  float *dout = nullptr;
  if (mcMalloc((void **)&dout, 4u * 1024 * 1024) != mcSuccess) return 1;
  std::vector<float> host(1024 * 1024, 1.0f);
  mcMemcpy(dout, host.data(), host.size() * sizeof(float), mcMemcpyHostToDevice);
  mcDeviceSynchronize();

  const char *mode = argc > 1 ? argv[1] : "fma";
  const int iters = argc > 2 ? atoi(argv[2]) : 32;
  for (int block : {256, 512, 768, 1024}) {
    if (!strcmp(mode, "fma")) {
      k_fma_share<<<grid, block>>>(dout, d_tm, iters);
    } else if (!strcmp(mode, "exp")) {
      k_exp_share<<<grid, block>>>(dout, d_tm, iters);
    } else if (!strcmp(mode, "mma")) {
      k_mma_share<<<grid, block>>>((f4 *)dout, d_tm, iters);
    } else if (!strcmp(mode, "lds")) {
      k_lds_share<<<grid, block>>>(dout, d_tm, iters, 0);
    } else {
      fprintf(stderr, "usage: %s fma|exp|mma|lds [iters]\n", argv[0]);
      return 2;
    }
    mcDeviceSynchronize();
    mcMemcpy(h_tm, d_tm, sizeof(h_tm), mcMemcpyDeviceToHost);
    const int waves = block / 64;
    printf("%s,%d,%d,%d", mode, block, waves, iters);
    for (int w = 0; w < waves; ++w) {
      std::vector<long long> dur;
      for (int b = 0; b < grid; ++b) dur.push_back(h_tm[b * 32 + w * 2 + 1]);
      std::sort(dur.begin(), dur.end());
      printf(",%lld", dur[dur.size() / 2]);
    }
    printf("\n");
  }
  return 0;
}
