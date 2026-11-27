#include <cuda_runtime.h>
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
  float *out=nullptr, *in=nullptr;
  cudaMalloc(&out, 64*4); cudaMalloc(&in, 64*4);
  shared_reverse<<<1, 64, 64*4>>>(out, in, 64);
  cudaDeviceSynchronize(); cudaFree(out); cudaFree(in); return 0;
}
