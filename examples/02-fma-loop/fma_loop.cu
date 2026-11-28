#include <cuda_runtime.h>

#include <cstdio>

__global__ void fma_loop(float* out, float a, float b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = 0.0f;
    for (int k = 0; k < 4; ++k) v = v * a + b;
    out[i] = v;
  }
}

int main() {
  constexpr int N = 64;
  float out[N];
  float* device_out = nullptr;
  cudaMalloc(&device_out, sizeof(out));
  fma_loop<<<1, 64>>>(device_out, 2.0f, 3.0f, N);
  const cudaError_t error = cudaDeviceSynchronize();
  if (error != cudaSuccess) {
    std::printf("fma_loop device error: %s\n", cudaGetErrorString(error));
    return 1;
  }
  cudaMemcpy(out, device_out, sizeof(out), cudaMemcpyDeviceToHost);
  cudaFree(device_out);
  for (int i = 0; i < N; ++i) {
    if (out[i] != 45.0f) {
      std::printf("fma_loop mismatch at %d: %f\n", i, out[i]);
      return 1;
    }
  }
  std::printf("fma_loop PASS\n");
  return 0;
}
