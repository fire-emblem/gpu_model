#include <cuda_runtime.h>

#include <cstdio>

__global__ void atomic_sum(int* out, const int* in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(out, in[i]);
}

int main() {
  constexpr int N = 64;
  int host_in[N];
  int host_out = 0;
  for (int i = 0; i < N; ++i) {
    host_in[i] = i;
  }
  int* device_out = nullptr;
  int* device_in = nullptr;
  cudaMalloc(&device_out, sizeof(host_out));
  cudaMalloc(&device_in, sizeof(host_in));
  cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice);
  cudaMemcpy(device_out, &host_out, sizeof(host_out), cudaMemcpyHostToDevice);
  atomic_sum<<<1, 64>>>(device_out, device_in, N);
  const cudaError_t error = cudaDeviceSynchronize();
  if (error != cudaSuccess) {
    std::printf("atomic_reduction device error: %s\n",
                cudaGetErrorString(error));
    return 1;
  }
  cudaMemcpy(&host_out, device_out, sizeof(host_out), cudaMemcpyDeviceToHost);
  cudaFree(device_out);
  cudaFree(device_in);
  const int expected = N * (N - 1) / 2;
  if (host_out != expected) {
    std::printf("atomic_reduction mismatch: %d != %d\n", host_out, expected);
    return 1;
  }
  std::printf("atomic_reduction PASS\n");
  return 0;
}
