#include <cuda_runtime.h>

#include <cstdio>

__global__ void atomic_count(int* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    atomicAdd(out, 1);
  }
}

int main() {
  constexpr int n = 257;
  int zero = 0;
  int value = -1;
  int* dout = nullptr;
  if (cudaMalloc(&dout, sizeof(int)) != cudaSuccess) return 10;
  if (cudaMemcpy(dout, &zero, sizeof(int), cudaMemcpyHostToDevice) !=
      cudaSuccess)
    return 11;

  atomic_count<<<3, 128>>>(dout, n);
  if (cudaDeviceSynchronize() != cudaSuccess) return 12;
  if (cudaMemcpy(&value, dout, sizeof(int), cudaMemcpyDeviceToHost) !=
      cudaSuccess)
    return 13;

  std::printf("atomic_reduction value=%d expected=%d\n", value, n);
  return value == n ? 0 : 20;
}
