#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

__global__ void fma_loop(const float* a, const float* b, float* c, int n,
                         int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  float x = a[i];
  float y = b[i];
  float acc = 0.0f;
  for (int k = 0; k < iters; ++k) {
    acc = acc * x + y;
  }
  c[i] = acc;
}

int main() {
  constexpr int n = 257;
  constexpr int iters = 7;
  std::vector<float> a(n), b(n), c(n, -1.0f), expect(n);
  for (int i = 0; i < n; ++i) {
    a[i] = 1.0f + 0.001f * i;
    b[i] = 2.0f + 0.002f * i;
    float acc = 0.0f;
    for (int k = 0; k < iters; ++k) {
      acc = acc * a[i] + b[i];
    }
    expect[i] = acc;
  }

  float* da = nullptr;
  float* db = nullptr;
  float* dc = nullptr;
  if (cudaMalloc(&da, n * sizeof(float)) != cudaSuccess) return 10;
  if (cudaMalloc(&db, n * sizeof(float)) != cudaSuccess) return 11;
  if (cudaMalloc(&dc, n * sizeof(float)) != cudaSuccess) return 12;
  if (cudaMemcpy(da, a.data(), n * sizeof(float), cudaMemcpyHostToDevice) !=
      cudaSuccess)
    return 13;
  if (cudaMemcpy(db, b.data(), n * sizeof(float), cudaMemcpyHostToDevice) !=
      cudaSuccess)
    return 14;
  if (cudaMemcpy(dc, c.data(), n * sizeof(float), cudaMemcpyHostToDevice) !=
      cudaSuccess)
    return 15;

  fma_loop<<<3, 128>>>(da, db, dc, n, iters);
  if (cudaDeviceSynchronize() != cudaSuccess) return 16;
  if (cudaMemcpy(c.data(), dc, n * sizeof(float), cudaMemcpyDeviceToHost) !=
      cudaSuccess)
    return 17;

  for (int i = 0; i < n; ++i) {
    if (std::fabs(c[i] - expect[i]) > 1e-5f) {
      std::printf("mismatch %d got=%f expected=%f\n", i, c[i], expect[i]);
      return 20;
    }
  }
  std::puts("fma_loop host path ok");
  return 0;
}
