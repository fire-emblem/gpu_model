#include <cuda_runtime.h>
__global__ void vecAdd(const float* A, const float* B, float* C, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) C[i] = A[i] + B[i];
}
int main() {
  const int N = 16;
  float *a = nullptr, *b = nullptr, *c = nullptr;
  cudaMalloc(&a, N * 4); cudaMalloc(&b, N * 4); cudaMalloc(&c, N * 4);
  vecAdd<<<1, 256>>>(a, b, c, N);
  cudaDeviceSynchronize();
  cudaFree(a); cudaFree(b); cudaFree(c);
  return 0;
}
