#include <cuda_runtime.h>
__global__ void fma_loop(float* out, float a, float b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = 0.0f;
    for (int k = 0; k < 4; ++k) v = v * a + b;
    out[i] = v;
  }
}
int main() {
  float* d = nullptr; cudaMalloc(&d, 64);
  fma_loop<<<1, 64>>>(d, 2.0f, 3.0f, 64);
  cudaDeviceSynchronize(); cudaFree(d); return 0;
}
