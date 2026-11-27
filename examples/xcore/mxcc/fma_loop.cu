#include <cuda_runtime.h>

#include <cstdio>

__global__ void fmaLoop(float* out, int iterations) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  float value = static_cast<float>(index);
  for (int iteration = 0; iteration < iterations; ++iteration) {
    value = value * 2.0f + 3.0f;
  }
  out[index] = value;
}

int main() {
  constexpr int kN = 64;
  constexpr int kIterations = 5;
  float out[kN];
  float* device_out = nullptr;
  cudaMalloc(&device_out, sizeof(out));
  fmaLoop<<<1, kN>>>(device_out, kIterations);
  const cudaError_t error = cudaDeviceSynchronize();
  if (error != cudaSuccess) {
    std::printf("device error: %s\n", cudaGetErrorString(error));
    return 1;
  }
  cudaMemcpy(out, device_out, sizeof(out), cudaMemcpyDeviceToHost);
  cudaFree(device_out);

  for (int i = 0; i < kN; ++i) {
    const float expected =
        static_cast<float>(32 * i + 3 * ((1 << kIterations) - 1));
    if (out[i] != expected) {
      std::printf("fma_loop mismatch at %d: %f != %f\n", i, out[i], expected);
      return 1;
    }
  }
  std::printf("fma_loop PASS\n");
  return 0;
}
