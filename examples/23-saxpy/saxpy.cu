#include <cuda_runtime.h>

#include <cstdio>

__global__ void saxpy(float a, const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    y[i] = a * x[i] + y[i];
  }
}

int main() {
  constexpr int kN = 64;
  constexpr float kA = 2.5f;
  float x[kN];
  float y[kN];
  for (int i = 0; i < kN; ++i) {
    x[i] = static_cast<float>(i);
    y[i] = static_cast<float>(i + 1);
  }

  float* device_x = nullptr;
  float* device_y = nullptr;
  cudaMalloc(&device_x, sizeof(x));
  cudaMalloc(&device_y, sizeof(y));
  cudaMemcpy(device_x, x, sizeof(x), cudaMemcpyHostToDevice);
  cudaMemcpy(device_y, y, sizeof(y), cudaMemcpyHostToDevice);
  saxpy<<<1, kN>>>(kA, device_x, device_y, kN);
  const cudaError_t error = cudaDeviceSynchronize();
  if (error != cudaSuccess) {
    std::printf("device error: %s\n", cudaGetErrorString(error));
    return 1;
  }
  cudaMemcpy(y, device_y, sizeof(y), cudaMemcpyDeviceToHost);
  cudaFree(device_x);
  cudaFree(device_y);

  for (int i = 0; i < kN; ++i) {
    const float expected = kA * static_cast<float>(i) + static_cast<float>(i + 1);
    if (y[i] != expected) {
      std::printf("saxpy mismatch at %d: %f != %f\n", i, y[i], expected);
      return 1;
    }
  }
  std::printf("saxpy PASS\n");
  return 0;
}
