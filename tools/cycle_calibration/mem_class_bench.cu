// mem_class_bench.cu - LDS (BSM) and GVM class cadence/latency on C500.
//
// The original microbench.cu memory modes put one dependent load in a loop
// whose scalar control dominates the slope (LDS 72, GVM 390 ticks). This bench
// amortizes or removes the control:
//   * LDS independent: one inline-asm block with 8 back-to-back lds_b32
//     instructions (distinct destination registers, immediate offsets), so the
//     slope between K=8 and K=16 is the LDS issue cadence;
//   * LDS dependent: 8 serial self-addressed lds_b32 per iteration, so the
//     per-load slope is the load latency (control is amortized);
//   * GVM independent/dependent: volatile global loads with 8 or 16 loads per
//     iteration; the per-load slope includes the compiler's address math and
//     gvmcnt arrives, which the model also executes.
//
// Build/run: see run_calibration.sh (mode ldsmem / gvmmem).
// CSV: group,kind,K,rounds,rep,min,median,max

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

static long long *d_tm;
static long long h_tm[104 * 2];

// The offset immediate must be a compile-time string; write the blocks out.
#define DEF_LDS_IND(KNAME, LOADS, EXTRA_BLOCK)                           \
  extern "C" __global__ void KNAME(int *out, long long *tm, int rounds, int sbase) { \
    __shared__ int sm[1024];                                             \
    for (int j = threadIdx.x; j < 1024; j += blockDim.x) sm[j] = j * 3 + 1; \
    __syncthreads();                                                     \
    int ad = sbase;                                                      \
    int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;  \
    int b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;  \
    unsigned long long t0 = clock64();                                   \
    _Pragma("unroll 1") for (int r = 0; r < rounds; ++r) {               \
      int d0, d1, d2, d3, d4, d5, d6, d7;                                \
      asm volatile(                                                      \
          "lds_b32 %0, %8, 0x0\n\t"                                      \
          "lds_b32 %1, %8, 0x10\n\t"                                     \
          "lds_b32 %2, %8, 0x20\n\t"                                     \
          "lds_b32 %3, %8, 0x30\n\t"                                     \
          "lds_b32 %4, %8, 0x40\n\t"                                     \
          "lds_b32 %5, %8, 0x50\n\t"                                     \
          "lds_b32 %6, %8, 0x60\n\t"                                     \
          "lds_b32 %7, %8, 0x70\n\t"                                     \
          : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4),      \
            "=&r"(d5), "=&r"(d6), "=&r"(d7)                              \
          : "r"(ad));                                                    \
      a0 += d0; a1 += d1; a2 += d2; a3 += d3;                            \
      a4 += d4; a5 += d5; a6 += d6; a7 += d7;                            \
      EXTRA_BLOCK                                                         \
    }                                                                    \
    unsigned long long t1 = clock64();                                   \
    int s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + b0 + b1 + b2 + b3 +  \
            b4 + b5 + b6 + b7;                                           \
    out[blockIdx.x * blockDim.x + threadIdx.x] = sm[threadIdx.x] + s;    \
    if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);         \
  }

#define EMPTY_BLOCK
#define LDS8_MORE                                                         \
  {                                                                      \
    int e0, e1, e2, e3, e4, e5, e6, e7;                                  \
    asm volatile(                                                        \
        "lds_b32 %0, %8, 0x80\n\t"                                       \
        "lds_b32 %1, %8, 0x90\n\t"                                       \
        "lds_b32 %2, %8, 0xa0\n\t"                                       \
        "lds_b32 %3, %8, 0xb0\n\t"                                       \
        "lds_b32 %4, %8, 0xc0\n\t"                                       \
        "lds_b32 %5, %8, 0xd0\n\t"                                       \
        "lds_b32 %6, %8, 0xe0\n\t"                                       \
        "lds_b32 %7, %8, 0xf0\n\t"                                       \
        : "=&r"(e0), "=&r"(e1), "=&r"(e2), "=&r"(e3), "=&r"(e4),        \
          "=&r"(e5), "=&r"(e6), "=&r"(e7)                                \
        : "r"(ad));                                                      \
    b0 += e0; b1 += e1; b2 += e2; b3 += e3;                              \
    b4 += e4; b5 += e5; b6 += e6; b7 += e7;                              \
  }

DEF_LDS_IND(k_lds_ind8, 8, EMPTY_BLOCK)
DEF_LDS_IND(k_lds_ind16, 16, LDS8_MORE)

// 8 serial self-addressed LDS loads per iteration.
extern "C" __global__ void k_lds_dep8(int *out, long long *tm, int rounds, int sbase) {
  __shared__ int sm[1024];
  for (int j = threadIdx.x; j < 1024; j += blockDim.x) sm[j] = j * 4;
  __syncthreads();
  int d = sbase;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
  }
  unsigned long long t1 = clock64();
  out[blockIdx.x * blockDim.x + threadIdx.x] = sm[threadIdx.x] + d;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

// 1 serial LDS per iteration (control-dominated reference).
extern "C" __global__ void k_lds_dep1(int *out, long long *tm, int rounds, int sbase) {
  __shared__ int sm[1024];
  for (int j = threadIdx.x; j < 1024; j += blockDim.x) sm[j] = j * 4;
  __syncthreads();
  int d = sbase;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
  }
  unsigned long long t1 = clock64();
  out[blockIdx.x * blockDim.x + threadIdx.x] = sm[threadIdx.x] + d;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

// 8 / 16 independent volatile global loads per iteration.
#define DEF_GVM_IND(KNAME, LOADS8, EXTRA)                                \
  extern "C" __global__ void KNAME(int *out, long long *tm,             \
                                   volatile int *g, int rounds) {       \
    int a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;                        \
    int b0=0,b1=0,b2=0,b3=0,b4=0,b5=0,b6=0,b7=0;                        \
    unsigned long long t0 = clock64();                                   \
    _Pragma("unroll 1") for (int r = 0; r < rounds; ++r) {              \
      a0 += g[0]; a1 += g[4]; a2 += g[8]; a3 += g[12];                  \
      a4 += g[16]; a5 += g[20]; a6 += g[24]; a7 += g[28];               \
      EXTRA                                                              \
    }                                                                    \
    unsigned long long t1 = clock64();                                   \
    int s = a0+a1+a2+a3+a4+a5+a6+a7+b0+b1+b2+b3+b4+b5+b6+b7;            \
    if (s == 0x12345) g[0] = s;                                          \
    if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);        \
  }

#define GVM8_MORE                                                        \
  b0 += g[32]; b1 += g[36]; b2 += g[40]; b3 += g[44];                   \
  b4 += g[48]; b5 += g[52]; b6 += g[56]; b7 += g[60];

DEF_GVM_IND(k_gvm_ind8, 8, ;)
DEF_GVM_IND(k_gvm_ind16, 16, GVM8_MORE)

// 8 / 1 dependent global loads per iteration (pointer chase).
extern "C" __global__ void k_gvm_dep8(int *out, long long *tm,
                                      volatile int *g, int rounds) {
  int p = 0;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    p = g[p >> 2]; p = g[p >> 2]; p = g[p >> 2]; p = g[p >> 2];
    p = g[p >> 2]; p = g[p >> 2]; p = g[p >> 2]; p = g[p >> 2];
  }
  unsigned long long t1 = clock64();
  if (p == 0x12345) out[0] = p;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

extern "C" __global__ void k_gvm_dep1(int *out, long long *tm,
                                      volatile int *g, int rounds) {
  int p = 0;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) p = g[p >> 2];
  unsigned long long t1 = clock64();
  if (p == 0x12345) out[0] = p;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}


// LDU (scalar/constant memory). The dependent chain is self-addressed; the
// independent variant uses inline asm with a 64-bit aligned scalar pair base.
__constant__ int clut[4096];

extern "C" __global__ void k_ldu_dep8(int *out, long long *tm, int rounds) {
  int p = 0;
  unsigned long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    p = clut[p]; p = clut[p]; p = clut[p]; p = clut[p];
    p = clut[p]; p = clut[p]; p = clut[p]; p = clut[p];
  }
  unsigned long long t1 = clock64();
  out[blockIdx.x * blockDim.x + threadIdx.x] = p;
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

// ---------------------------------------------------------------- host

static void Report(const char *group, const char *kind, int k, int rounds,
                   int rep, int grid) {
  mcDeviceSynchronize();
  mcMemcpy(h_tm, d_tm, sizeof(h_tm), mcMemcpyDeviceToHost);
  std::vector<long long> v(h_tm, h_tm + grid);
  std::sort(v.begin(), v.end());
  printf("%s,%s,%d,%d,%d,%lld,%lld,%lld\n", group, kind, k, rounds, rep,
         (long long)v.front(), (long long)v[v.size() / 2],
         (long long)v.back());
}

int main(int argc, char **argv) {
  const int grid = 104;
  if (mcMalloc((void **)&d_tm, sizeof(h_tm)) != mcSuccess) return 1;
  int *dout = nullptr;
  if (mcMalloc((void **)&dout, 4u * 1024 * 1024) != mcSuccess) return 1;
  int *g = nullptr;
  if (mcMalloc((void **)&g, (size_t)(1 << 20) * sizeof(int)) != mcSuccess) return 1;
  std::vector<int> host(1 << 20);
  for (int i = 0; i < (1 << 20); ++i) host[i] = 0;  // self-loop at offset 0
  mcMemcpy(g, host.data(), host.size() * sizeof(int), mcMemcpyHostToDevice);
  std::vector<int> zeros(4096, 0);
  if (cudaMemcpyToSymbol(clut, zeros.data(), zeros.size() * sizeof(int), 0,
                         cudaMemcpyHostToDevice) != cudaSuccess) {
    return 1;
  }
  mcDeviceSynchronize();

  const char *mode = argc > 1 ? argv[1] : "ldsmem";
  if (!strcmp(mode, "ldsmem")) {
    for (int rounds : {16, 64, 256}) {
      for (int rep = 0; rep < 3; ++rep) {
        k_lds_ind8<<<grid, 64>>>(dout, d_tm, rounds, 0);
        Report("lds", "ind8", 8, rounds, rep, grid);
        k_lds_ind16<<<grid, 64>>>(dout, d_tm, rounds, 0);
        Report("lds", "ind16", 16, rounds, rep, grid);
        k_lds_dep1<<<grid, 64>>>(dout, d_tm, rounds, 0);
        Report("lds", "dep1", 1, rounds, rep, grid);
        k_lds_dep8<<<grid, 64>>>(dout, d_tm, rounds, 0);
        Report("lds", "dep8", 8, rounds, rep, grid);
      }
    }
  } else if (!strcmp(mode, "gvmmem")) {
    for (int rounds : {16, 64, 256}) {
      for (int rep = 0; rep < 3; ++rep) {
        k_gvm_ind8<<<grid, 64>>>(dout, d_tm, g, rounds);
        Report("gvm", "ind8", 8, rounds, rep, grid);
        k_gvm_ind16<<<grid, 64>>>(dout, d_tm, g, rounds);
        Report("gvm", "ind16", 16, rounds, rep, grid);
        k_gvm_dep1<<<grid, 64>>>(dout, d_tm, g, rounds);
        Report("gvm", "dep1", 1, rounds, rep, grid);
        k_gvm_dep8<<<grid, 64>>>(dout, d_tm, g, rounds);
        Report("gvm", "dep8", 8, rounds, rep, grid);
      }
    }
  } else if (!strcmp(mode, "ldumem")) {
    for (int rounds : {16, 64, 256}) {
      for (int rep = 0; rep < 3; ++rep) {
        k_ldu_dep8<<<grid, 64>>>(dout, d_tm, rounds);
        Report("ldu", "dep8", 8, rounds, rep, grid);
      }
    }
  } else {
    fprintf(stderr, "usage: %s ldsmem|gvmmem|ldumem\n", argv[0]);
    return 2;
  }
  return 0;
}
