// Adapted from the mcruntime runtime_api vectoradd test (vectoradd_mc.cpp).
//
// Unlike the explicit module test, this source uses the compiler's natural
// CUDA-style launch syntax (`kernel<<<grid, block, shared, stream>>>`).
// Compile it with `mxcc -x maca`; run it with the model-backed
// `libgpu_model_mc_runtime.so` preloaded so the compiler-generated
// `__mcRegister*` / `__mcPushCallConfiguration` hooks and `mcLaunchKernel`
// are served by the functional model.

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

#include "mc_runtime.h"

#define MC_ASSERT(x) (assert((x) == mcSuccess))
#define BLOCK_DIM 512
#define NUM (16 * BLOCK_DIM)

__global__ void vectoradd_float(const float* a, const float* b, float* c) {
  int index = threadIdx.x + blockIdx.x * blockDim.x;
  c[index] = a[index] + b[index];
}

int main() {
  float* host_a = (float*)malloc(NUM * sizeof(float));
  float* host_b = (float*)malloc(NUM * sizeof(float));
  float* host_c = (float*)malloc(NUM * sizeof(float));
  if (host_a == nullptr || host_b == nullptr || host_c == nullptr) {
    return 1;
  }
  for (int index = 0; index < NUM; ++index) {
    host_a[index] = (float)(index + 1);
    host_b[index] = (float)(index + 1) * 10.9801f;
  }

  float* device_a = nullptr;
  float* device_b = nullptr;
  float* device_c = nullptr;
  MC_ASSERT(mcMalloc((void**)&device_a, NUM * sizeof(float)));
  MC_ASSERT(mcMalloc((void**)&device_b, NUM * sizeof(float)));
  MC_ASSERT(mcMalloc((void**)&device_c, NUM * sizeof(float)));
  MC_ASSERT(mcMemcpy(device_a, host_a, NUM * sizeof(float),
                     mcMemcpyHostToDevice));
  MC_ASSERT(mcMemcpy(device_b, host_b, NUM * sizeof(float),
                     mcMemcpyHostToDevice));

  vectoradd_float<<<NUM / BLOCK_DIM, BLOCK_DIM, 0, 0>>>(device_a, device_b,
                                                        device_c);

  MC_ASSERT(mcMemcpy(host_c, device_c, NUM * sizeof(float),
                     mcMemcpyDeviceToHost));

  int errors = 0;
  for (int index = 0; index < NUM; ++index) {
    if (host_c[index] != host_a[index] + host_b[index]) {
      ++errors;
    }
  }
  printf(errors == 0 ? "PASSED!\n" : "FAILED: %d errors\n", errors);

  MC_ASSERT(mcFree(device_a));
  MC_ASSERT(mcFree(device_b));
  MC_ASSERT(mcFree(device_c));
  free(host_a);
  free(host_b);
  free(host_c);
  return errors;
}
