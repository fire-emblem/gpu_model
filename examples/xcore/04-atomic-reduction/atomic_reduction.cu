#include <cuda_runtime.h>
__global__ void atomic_sum(int* out, const int* in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(out, in[i]);
}
int main() {
  int* out = nullptr; int* in = nullptr;
  cudaMalloc(&out, 4); cudaMalloc(&in, 64*4);
  atomic_sum<<<1, 64>>>(out, in, 64);
  cudaDeviceSynchronize(); cudaFree(out); cudaFree(in); return 0;
}
