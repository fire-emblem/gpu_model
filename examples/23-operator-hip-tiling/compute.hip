#include <hip/hip_runtime.h>
#include <iostream>
#include <cmath>
__global__ void compute(float* A, float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) { float a=A[i]; C[i] = a+a+a+a+a+a+a+a + B[i]; }
}
int main() {
    int N = 4096; float h_A[N],h_B[N],h_C[N];
    for(int i=0;i<N;i++){h_A[i]=(float)i;h_B[i]=(float)(2*i);}
    float *d_A,*d_B,*d_C;
    hipMalloc(&d_A,N*4);hipMalloc(&d_B,N*4);hipMalloc(&d_C,N*4);
    hipMemcpy(d_A,h_A,N*4,hipMemcpyHostToDevice);
    hipMemcpy(d_B,h_B,N*4,hipMemcpyHostToDevice);
    hipLaunchKernelGGL(compute,dim3((N+255)/256),dim3(256),0,0,d_A,d_B,d_C,N);
    hipDeviceSynchronize();
    hipMemcpy(h_C,d_C,N*4,hipMemcpyDeviceToHost);
    bool ok=true; for(int i=0;i<N;i++){float a=h_A[i]; if(fabs(a*8.0f+h_B[i]-h_C[i])>1e-5){ok=false;break;}}
    std::cout<<(ok?"compute-bound ok":"FAILED")<<std::endl;
    hipFree(d_A);hipFree(d_B);hipFree(d_C);
    return 0;
}
