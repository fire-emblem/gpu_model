#include <cuda_runtime.h>

#include <cstdio>

__global__ void shared_reverse(float* out, const float* in, int n) {
  extern __shared__ float smem[];
  int tid = threadIdx.x;
  int i = blockIdx.x * blockDim.x + tid;
  if (i < n) {
    smem[tid] = in[i];
    __syncthreads();
    out[i] = smem[blockDim.x - 1 - tid];
  }
}

int main() {
  constexpr int N = 64;
  float host_in[N];
  float host_out[N];
  for (int i = 0; i < N; ++i) {
    host_in[i] = static_cast<float>(i);
    host_out[i] = -1.0f;
  }
  float* device_out = nullptr;
  float* device_in = nullptr;
  cudaMalloc(&device_out, sizeof(host_out));
  cudaMalloc(&device_in, sizeof(host_in));
  cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice);
  shared_reverse<<<1, 64, N * sizeof(float)>>>(device_out, device_in, N);
  const cudaError_t error = cudaDeviceSynchronize();
  if (error != cudaSuccess) {
    std::printf("shared_reverse device error: %s\n", cudaGetErrorString(error));
    return 1;
  }
  cudaMemcpy(host_out, device_out, sizeof(host_out), cudaMemcpyDeviceToHost);
  cudaFree(device_out);
  cudaFree(device_in);
  for (int i = 0; i < N; ++i) {
    if (host_out[i] != static_cast<float>(N - 1 - i)) {
      std::printf("shared_reverse mismatch at %d: %f\n", i, host_out[i]);
      return 1;
    }
  }
  std::printf("shared_reverse PASS\n");
  return 0;
}
