#include <cuda_runtime.h>

#include <cstdio>

__global__ void atomicReduction(const int* in, int* out, int n) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < n) {
    atomicAdd(out, in[index]);
  }
}

int main() {
  constexpr int kN = 64;
  int in[kN];
  int out = 0;
  for (int i = 0; i < kN; ++i) {
    in[i] = i;
  }

  int* device_in = nullptr;
  int* device_out = nullptr;
  cudaMalloc(&device_in, sizeof(in));
  cudaMalloc(&device_out, sizeof(out));
  cudaMemcpy(device_in, in, sizeof(in), cudaMemcpyHostToDevice);
  cudaMemcpy(device_out, &out, sizeof(out), cudaMemcpyHostToDevice);
  atomicReduction<<<1, kN>>>(device_in, device_out, kN);
  const cudaError_t error = cudaDeviceSynchronize();
  if (error != cudaSuccess) {
    std::printf("device error: %s\n", cudaGetErrorString(error));
    return 1;
  }
  cudaMemcpy(&out, device_out, sizeof(out), cudaMemcpyDeviceToHost);
  cudaFree(device_in);
  cudaFree(device_out);

  const int expected = kN * (kN - 1) / 2;
  if (out != expected) {
    std::printf("atomic_reduction mismatch: %d != %d\n", out, expected);
    return 1;
  }
  std::printf("atomic_reduction PASS\n");
  return 0;
}
