#include <cuda_runtime.h>

#include <cstdio>

__global__ void vecAdd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    c[i] = a[i] + b[i];
  }
}

int main() {
  constexpr int kN = 64;
  float a[kN];
  float b[kN];
  float c[kN];
  for (int i = 0; i < kN; ++i) {
    a[i] = static_cast<float>(i);
    b[i] = static_cast<float>(2 * i);
    c[i] = -1.0f;
  }

  float* device_a = nullptr;
  float* device_b = nullptr;
  float* device_c = nullptr;
  cudaMalloc(&device_a, sizeof(a));
  cudaMalloc(&device_b, sizeof(b));
  cudaMalloc(&device_c, sizeof(c));
  cudaMemcpy(device_a, a, sizeof(a), cudaMemcpyHostToDevice);
  cudaMemcpy(device_b, b, sizeof(b), cudaMemcpyHostToDevice);
  vecAdd<<<1, kN>>>(device_a, device_b, device_c, kN);
  const cudaError_t error = cudaDeviceSynchronize();
  if (error != cudaSuccess) {
    std::printf("device error: %s\n", cudaGetErrorString(error));
    return 1;
  }
  cudaMemcpy(c, device_c, sizeof(c), cudaMemcpyDeviceToHost);
  cudaFree(device_a);
  cudaFree(device_b);
  cudaFree(device_c);

  for (int i = 0; i < kN; ++i) {
    if (c[i] != static_cast<float>(3 * i)) {
      std::printf("vecadd mismatch at %d: %f\n", i, c[i]);
      return 1;
    }
  }
  std::printf("vecadd PASS\n");
  return 0;
}
