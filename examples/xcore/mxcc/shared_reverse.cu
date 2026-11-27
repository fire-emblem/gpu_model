#include <cuda_runtime.h>

#include <cstdio>

__global__ void sharedReverse(const float* in, float* out, int n) {
  __shared__ float tile[64];
  int index = threadIdx.x;
  if (index < n) {
    tile[index] = in[index];
  }
  __syncthreads();
  if (index < n) {
    out[index] = tile[n - 1 - index];
  }
}

int main() {
  constexpr int kN = 64;
  float in[kN];
  float out[kN];
  for (int i = 0; i < kN; ++i) {
    in[i] = static_cast<float>(i);
    out[i] = -1.0f;
  }

  float* device_in = nullptr;
  float* device_out = nullptr;
  cudaMalloc(&device_in, sizeof(in));
  cudaMalloc(&device_out, sizeof(out));
  cudaMemcpy(device_in, in, sizeof(in), cudaMemcpyHostToDevice);
  sharedReverse<<<1, kN>>>(device_in, device_out, kN);
  const cudaError_t error = cudaDeviceSynchronize();
  if (error != cudaSuccess) {
    std::printf("device error: %s\n", cudaGetErrorString(error));
    return 1;
  }
  cudaMemcpy(out, device_out, sizeof(out), cudaMemcpyDeviceToHost);
  cudaFree(device_in);
  cudaFree(device_out);

  for (int i = 0; i < kN; ++i) {
    if (out[i] != static_cast<float>(kN - 1 - i)) {
      std::printf("shared_reverse mismatch at %d: %f\n", i, out[i]);
      return 1;
    }
  }
  std::printf("shared_reverse PASS\n");
  return 0;
}
