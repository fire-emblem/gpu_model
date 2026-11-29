#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

// Strategy 2: 8 blocks, 128 threads - moderate parallelism
// Uses grid-stride loop to process all elements
extern "C" __global__ void vecadd_moderate_parallelism(const float* a, const float* b, float* c, int n) {
  int stride = blockDim.x * gridDim.x;  // 1024
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    c[i] = a[i] + b[i];
  }
}

int main() {
  constexpr int n = 4096;
  std::vector<float> a(n), b(n), c(n, -1.0f);
  for (int i = 0; i < n; ++i) {
    a[i] = 0.5f * i;
    b[i] = 0.25f * (100 + i);
  }

  float *da = nullptr, *db = nullptr, *dc = nullptr;
  if (cudaMalloc(&da, n * sizeof(float)) != cudaSuccess) return 10;
  if (cudaMalloc(&db, n * sizeof(float)) != cudaSuccess) return 11;
  if (cudaMalloc(&dc, n * sizeof(float)) != cudaSuccess) return 12;
  if (cudaMemcpy(da, a.data(), n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return 13;
  if (cudaMemcpy(db, b.data(), n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return 14;

  // 8 blocks x 128 threads = 1024 threads total
  vecadd_moderate_parallelism<<<dim3(8), dim3(128), 0, 0>>>(da, db, dc, n);
  if (cudaDeviceSynchronize() != cudaSuccess) return 15;
  if (cudaMemcpy(c.data(), dc, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 16;

  for (int i = 0; i < n; ++i) {
    if (c[i] != a[i] + b[i]) return 20;
  }
  std::puts("vecadd_moderate_parallelism validation ok");
  return 0;
}
