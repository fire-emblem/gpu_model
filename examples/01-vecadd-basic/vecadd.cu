#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>

__global__ void vecAdd(const float* A, const float* B, float* C, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    C[i] = A[i] + B[i];
  }
}

int main() {
  constexpr int N = 1 << 12;
  constexpr size_t bytes = N * sizeof(float);
  float* h_A = new float[N];
  float* h_B = new float[N];
  float* h_C = new float[N];
  for (int i = 0; i < N; ++i) {
    h_A[i] = static_cast<float>(i);
    h_B[i] = static_cast<float>(2 * i);
  }
  float* d_A = nullptr;
  float* d_B = nullptr;
  float* d_C = nullptr;
  cudaMalloc(&d_A, bytes);
  cudaMalloc(&d_B, bytes);
  cudaMalloc(&d_C, bytes);
  cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);
  constexpr int blockSize = 256;
  constexpr int gridSize = (N + blockSize - 1) / blockSize;
  vecAdd<<<gridSize, blockSize>>>(d_A, d_B, d_C, N);
  const cudaError_t error = cudaDeviceSynchronize();
  if (error != cudaSuccess) {
    std::printf("vecadd device error: %s\n", cudaGetErrorString(error));
    return 10;
  }
  cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

  bool correct = true;
  for (int i = 0; i < N; ++i) {
    if (std::fabs(h_A[i] + h_B[i] - h_C[i]) > 1e-5f) {
      correct = false;
      std::printf("Mismatch at i=%d\n", i);
      break;
    }
  }
  if (correct) {
    std::printf("vecadd validation ok\n");
  } else {
    std::printf("Vector addition failed!\n");
  }
  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);
  delete[] h_A;
  delete[] h_B;
  delete[] h_C;
  return correct ? 0 : 20;
}
