#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

__global__ void shared_reverse(const int* in, int* out, int n) {
  __shared__ int scratch[64];
  int tid = threadIdx.x;
  int idx = blockIdx.x * blockDim.x + tid;
  if (idx < n) {
    scratch[tid] = in[idx];
  }
  __syncthreads();
  if (idx < n) {
    out[idx] = scratch[blockDim.x - 1 - tid];
  }
}

int main() {
  constexpr int n = 128;
  std::vector<int> in(n), out(n, -1), expect(n, -1);
  for (int i = 0; i < n; ++i) {
    in[i] = i + 1;
  }
  for (int block = 0; block < 2; ++block) {
    const int base = block * 64;
    for (int lane = 0; lane < 64; ++lane) {
      expect[base + lane] = in[base + (63 - lane)];
    }
  }

  int* din = nullptr;
  int* dout = nullptr;
  if (cudaMalloc(&din, n * sizeof(int)) != cudaSuccess) return 10;
  if (cudaMalloc(&dout, n * sizeof(int)) != cudaSuccess) return 11;
  if (cudaMemcpy(din, in.data(), n * sizeof(int), cudaMemcpyHostToDevice) !=
      cudaSuccess)
    return 12;
  if (cudaMemcpy(dout, out.data(), n * sizeof(int), cudaMemcpyHostToDevice) !=
      cudaSuccess)
    return 13;

  shared_reverse<<<2, 64>>>(din, dout, n);
  if (cudaDeviceSynchronize() != cudaSuccess) return 14;
  if (cudaMemcpy(out.data(), dout, n * sizeof(int), cudaMemcpyDeviceToHost) !=
      cudaSuccess)
    return 15;

  int mismatches = 0;
  for (int i = 0; i < n; ++i) {
    if (out[i] != expect[i]) {
      if (mismatches < 8) {
        std::printf("mismatch %d got=%d expected=%d\n", i, out[i], expect[i]);
      }
      ++mismatches;
    }
  }
  std::printf("shared_reverse mismatches=%d n=%d\n", mismatches, n);
  return mismatches == 0 ? 0 : 20;
}
