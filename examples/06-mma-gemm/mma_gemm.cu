#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>

typedef float v4f __attribute__((ext_vector_type(4)));

extern "C" __global__ void mma_gemm_probe(float* out) {
  v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
  acc = __builtin_mxc_mma_16x16x4f32(1.0f, 1.0f, acc);
  if (threadIdx.x == 0) {
    out[0] = acc[0] ;
  }
}

int main() {
  float init = 0.0f;
  float out = 0.0f;
  float* dout = nullptr;
  if (cudaMalloc(&dout, sizeof(float)) != cudaSuccess) return 10;
  if (cudaMemcpy(dout, &init, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return 11;

  mma_gemm_probe<<<dim3(1), dim3(64), 0, 0>>>(dout);
  if (cudaDeviceSynchronize() != cudaSuccess) return 12;
  if (cudaMemcpy(&out, dout, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 13;

  std::printf("mma_gemm out=%f expected=%f\n", out, 4.0f);
  return std::fabs(out - 4.0f) < 1.0e-5f ? 0 : 20;
}
