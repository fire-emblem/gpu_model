// Graph capture regression test for the model-backed MC runtime.
// Captures an HtoD copy, a kernel launch and a DtoH copy on a stream,
// instantiates the captured graph and launches it through the model.

#include <stdio.h>

#include "mc_runtime.h"

#define MC_ASSERT(x) (assert((x) == mcSuccess))

namespace {
constexpr int kN = 256;
}

__global__ void vectoradd_float(const float* a, const float* b, float* c) {
  int index = threadIdx.x + blockIdx.x * blockDim.x;
  if (index < kN) {
    c[index] = a[index] + b[index];
  }
}

int main() {
  float* host_a = static_cast<float*>(malloc(kN * sizeof(float)));
  float* host_b = static_cast<float*>(malloc(kN * sizeof(float)));
  float* host_c = static_cast<float*>(malloc(kN * sizeof(float)));
  for (int i = 0; i < kN; ++i) {
    host_a[i] = static_cast<float>(i + 1);
    host_b[i] = static_cast<float>(i + 1) * 100.0f;
  }

  float* device_a = nullptr;
  float* device_b = nullptr;
  float* device_c = nullptr;
  MC_ASSERT(mcMalloc(reinterpret_cast<void**>(&device_a), kN * sizeof(float)));
  MC_ASSERT(mcMalloc(reinterpret_cast<void**>(&device_b), kN * sizeof(float)));
  MC_ASSERT(mcMalloc(reinterpret_cast<void**>(&device_c), kN * sizeof(float)));

  mcStream_t stream = nullptr;
  MC_ASSERT(mcStreamCreate(&stream));

  mcGraph_t graph = nullptr;
  MC_ASSERT(mcStreamBeginCapture(stream, mcStreamCaptureModeGlobal));
  MC_ASSERT(mcMemcpyHtoDAsync(device_a, host_a, kN * sizeof(float), stream));
  MC_ASSERT(mcMemcpyHtoDAsync(device_b, host_b, kN * sizeof(float), stream));
  vectoradd_float<<<1, kN, 0, stream>>>(device_a, device_b, device_c);
  MC_ASSERT(mcMemcpyDtoHAsync(host_c, device_c, kN * sizeof(float), stream));
  MC_ASSERT(mcStreamEndCapture(stream, &graph));

  mcGraphExec_t exec = nullptr;
  MC_ASSERT(mcGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  MC_ASSERT(mcGraphLaunch(exec, stream));
  MC_ASSERT(mcStreamSynchronize(stream));

  int errors = 0;
  for (int i = 0; i < kN; ++i) {
    if (host_c[i] != host_a[i] + host_b[i]) {
      ++errors;
    }
  }
  printf(errors == 0 ? "PASSED\n" : "FAILED: %d errors\n", errors);

  MC_ASSERT(mcGraphExecDestroy(exec));
  MC_ASSERT(mcGraphDestroy(graph));
  MC_ASSERT(mcStreamDestroy(stream));
  MC_ASSERT(mcFree(device_a));
  MC_ASSERT(mcFree(device_b));
  MC_ASSERT(mcFree(device_c));
  free(host_a);
  free(host_b);
  free(host_c);
  return errors;
}
