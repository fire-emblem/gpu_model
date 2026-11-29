// trace_mem_driver.cu - single-launch LDS/GVM drivers for cycle-trace sampling.
//
// Each mode launches once with 104 blocks x 64 threads (one wave per AP) and
// runs 32 iterations, so the DPG produces instruction tokens on the target AP
// without overflowing. Use the cycle-trace wrapper from run_cycle_trace.sh
// (MACA_EXT_FORCE_COMP_PERF_ENABLE / MACA_EXT_CYCLE_TRACE_MODE /
// CYCLE_TRACE_MODE) and an explicit token mask:
//
//   MACA_VISIBLE_DEVICES=0 /opt/maca/bin/cycle-trace-ng <wrapper> \
//     --sample-mode A --format json --filename /tmp/ct_mem \
//     --target-device 0 --target-ap 0 --target-peu 15 \
//     --token-msk inst_type,inst_pc,arrival,wave_start,wave_end,time,timestamp
//
// Modes: ldsind, ldsdep, gvmind, gvmdep, ldudep. C500 observations:
//   LDS BSM tokens median 4 cycles (independent and dependent self-chains);
//   GVM Load tokens median 152 (independent, 104-block bandwidth-bound) and
//   176 (dependent hot self-loop). LDU dependent constant-memory tokens are
//   44 cycles apart. See docs/cycle-trace-investigation.md.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

__constant__ int clut[4096];

extern "C" __global__ void k_ldu_dep(int *out, int rounds) {
  int p = 0;
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    p = clut[p]; p = clut[p]; p = clut[p]; p = clut[p];
    p = clut[p]; p = clut[p]; p = clut[p]; p = clut[p];
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = p;
}

extern "C" __global__ void k_lds_ind(int *out, int rounds, int sbase) {
  __shared__ int sm[1024];
  for (int j = threadIdx.x; j < 1024; j += blockDim.x) sm[j] = j * 3 + 1;
  __syncthreads();
  int ad = sbase, a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  int a4 = 0, a5 = 0, a6 = 0, a7 = 0;
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    int d0, d1, d2, d3, d4, d5, d6, d7;
    asm volatile(
        "lds_b32 %0, %8, 0x0\n\tlds_b32 %1, %8, 0x10\n\t"
        "lds_b32 %2, %8, 0x20\n\tlds_b32 %3, %8, 0x30\n\t"
        "lds_b32 %4, %8, 0x40\n\tlds_b32 %5, %8, 0x50\n\t"
        "lds_b32 %6, %8, 0x60\n\tlds_b32 %7, %8, 0x70\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4),
          "=&r"(d5), "=&r"(d6), "=&r"(d7)
        : "r"(ad));
    a0 += d0; a1 += d1; a2 += d2; a3 += d3;
    a4 += d4; a5 += d5; a6 += d6; a7 += d7;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] =
      sm[threadIdx.x] + a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

extern "C" __global__ void k_lds_dep(int *out, int rounds, int sbase) {
  __shared__ int sm[1024];
  for (int j = threadIdx.x; j < 1024; j += blockDim.x) sm[j] = j * 4;
  __syncthreads();
  int d = sbase;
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
  out[blockIdx.x * blockDim.x + threadIdx.x] = sm[threadIdx.x] + d;
}

extern "C" __global__ void k_gvm_ind(volatile int *g, int *out, int rounds) {
  int a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    a0 += g[0]; a1 += g[4]; a2 += g[8]; a3 += g[12];
    a4 += g[16]; a5 += g[20]; a6 += g[24]; a7 += g[28];
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] =
      a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

extern "C" __global__ void k_gvm_dep(volatile int *g, int *out, int rounds) {
  int p = 0;
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    p = g[p >> 2]; p = g[p >> 2]; p = g[p >> 2]; p = g[p >> 2];
    p = g[p >> 2]; p = g[p >> 2]; p = g[p >> 2]; p = g[p >> 2];
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = p;
}

int main(int argc, char **argv) {
  const char *mode = argc > 1 ? argv[1] : "ldsind";
  int rounds = argc > 2 ? atoi(argv[2]) : 32;
  int *g = nullptr, *dout = nullptr;
  if (mcMalloc((void **)&g, 1u << 20) != mcSuccess) return 1;
  if (mcMalloc((void **)&dout, 1u << 20) != mcSuccess) return 1;
  std::vector<int> zeros(4096, 0);
  if (cudaMemcpyToSymbol(clut, zeros.data(), zeros.size() * sizeof(int), 0,
                         cudaMemcpyHostToDevice) != cudaSuccess) {
    return 1;
  }
  if (!strcmp(mode, "ldsind")) {
    k_lds_ind<<<104, 64>>>(dout, rounds, 0);
  } else if (!strcmp(mode, "ldsdep")) {
    k_lds_dep<<<104, 64>>>(dout, rounds, 0);
  } else if (!strcmp(mode, "gvmind")) {
    k_gvm_ind<<<104, 64>>>(g, dout, rounds);
  } else if (!strcmp(mode, "gvmdep")) {
    k_gvm_dep<<<104, 64>>>(g, dout, rounds);
  } else if (!strcmp(mode, "ldudep")) {
    k_ldu_dep<<<104, 64>>>(dout, rounds);
  } else {
    fprintf(stderr, "usage: %s ldsind|ldsdep|gvmind|gvmdep|ldudep [rounds]\n", argv[0]);
    return 2;
  }
  mcDeviceSynchronize();
  printf("%s done\n", mode);
  return 0;
}
