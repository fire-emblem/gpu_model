// Issue-cadence fixture source: one kernel, eight independent operators per
// iteration. Compile with -DKIND=0 (vector FMA), 1 (SFU exp) or 2 (f16 MMA),
// then extract the device ELF (see make_issue_fixtures.sh). The model tests
// use the three fixtures with the same 8-op body so the loop control cancels
// in the class-to-class difference.
#include <cstdint>

#include <cuda_runtime.h>

typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));

extern "C" __global__ void issue_chain(float *out, int iters) {
  float a[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) a[j] = out[threadIdx.x] + (float)j;

#if KIND == 0
  float b = 1.0001f;
  float c = 0.25f;
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float d;
      asm volatile("fma_f32 %0, %1, %2, %3"
                   : "=&r"(d)
                   : "r"(a[j]), "r"(b), "r"(c));
      a[j] = d;
    }
  }
  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) s += a[j];
  out[threadIdx.x] = s;
#elif KIND == 1
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float d;
      asm volatile("exp_f32 %0, %1" : "=&r"(d) : "r"(a[j]));
      a[j] = d;
    }
  }
  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) s += a[j];
  out[threadIdx.x] = s;
#elif KIND == 3
  __shared__ int sm[1024];
  for (int j = threadIdx.x; j < 1024; j += blockDim.x) sm[j] = j * 4;
  __syncthreads();
  int d;
  asm volatile("mov_b32 %0, 0" : "=r"(d));
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
    asm volatile("lds_b32 %0, %0, 0x0" : "+r"(d));
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = (float)(sm[threadIdx.x] + d);
#else
  h4 h = {};
  f4 c[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    c[j] = {};
    c[j][0] = (float)(j + 1);
  }
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      f4 d;
      asm volatile("mma_16x16x16f16 %0, %1, %1, %2"
                   : "=&r"(d)
                   : "r"(h), "r"(c[j]));
      c[j] = d;
    }
  }
  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) s += c[j][0];
  out[threadIdx.x] = s;
#endif
}

int main() { return 0; }
