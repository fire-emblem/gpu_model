#include <cuda_runtime.h>

#include <cstdio>

__global__ void vecAdd(const float* A, const float* B, float* C, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) C[i] = A[i] + B[i];
}

int main() {
  constexpr int N = 16;
  float a[N];
  float b[N];
  float c[N];
  for (int i = 0; i < N; ++i) {
    a[i] = static_cast<float>(i);
    b[i] = static_cast<float>(2 * i);
    c[i] = -1.0f;
  }
  float *device_a = nullptr, *device_b = nullptr, *device_c = nullptr;
  cudaMalloc(&device_a, sizeof(a));
  cudaMalloc(&device_b, sizeof(b));
  cudaMalloc(&device_c, sizeof(c));
  cudaMemcpy(device_a, a, sizeof(a), cudaMemcpyHostToDevice);
  cudaMemcpy(device_b, b, sizeof(b), cudaMemcpyHostToDevice);
  vecAdd<<<1, 256>>>(device_a, device_b, device_c, N);
  const cudaError_t error = cudaDeviceSynchronize();
  if (error != cudaSuccess) {
    std::printf("vecadd device error: %s\n", cudaGetErrorString(error));
    return 1;
  }
  cudaMemcpy(c, device_c, sizeof(c), cudaMemcpyDeviceToHost);
  cudaFree(device_a);
  cudaFree(device_b);
  cudaFree(device_c);
  for (int i = 0; i < N; ++i) {
    if (c[i] != static_cast<float>(3 * i)) {
      std::printf("vecadd mismatch at %d: %f\n", i, c[i]);
      return 1;
    }
  }
  std::printf("vecadd PASS\n");
  return 0;
}
