// mix5_window_bench.cu - mixed-class, 8-waves/PEU issue-window probe.
//
// AP0 hosts two 1024-thread blocks (blocks 0 and 104; 2 x 16 waves = 32
// waves/AP = 8 waves/PEU). Each wave picks a class by wave_id % 5:
// 0 = FMA (MTE), 1 = exp (SFU), 2 = scalar (STE), 3 = LDS (BSM),
// 4 = LDG (GVM). Run it once (4 iterations) under the cycle-trace wrapper:
//
//   mxcc -O2 -offload-arch=xcore1000 -I../../examples/common \
//        -I"$CUDA_PATH/include" -L"$MACA_PATH/lib" -lruntime_cu \
//        mix5_window_bench.cu -o build/mix5_window_bench
//   # wrapper exports MACA_EXT_FORCE_COMP_PERF_ENABLE=1,
//   # MACA_EXT_CYCLE_TRACE_MODE=1, CYCLE_TRACE_MODE=1 and execs the app
//   MACA_VISIBLE_DEVICES=0 /opt/maca/bin/cycle-trace-ng <wrapper> \
//     --sample-mode A --format json --filename /tmp/ct_mix5 \
//     --target-device 0 --target-ap 0 --target-peu 15 \
//     --token-msk inst_type,inst_pc,arrival,wave_start,wave_end,time,timestamp
//
// Analysis: group non-wave events by (tid, ts/4). A 5-unit issue window would
// show five class events in one window; the C500 run shows 1,226/1,343
// windows with one event, 115 with two and 2 with three (see
// docs/cycle-trace-investigation.md section 4.4).

#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>

extern "C" __global__ void kmix5(float *out, float *g, int iters, int gmask) {
  __shared__ float sm[1024];
  int tid = threadIdx.x;
  int wave = tid >> 6;
  int cls = wave % 5;
  float a = out[tid] + 1.0f;
  sm[tid] = a;
  __syncthreads();
  volatile float *vs = sm;
  int s = tid;
  float b = 1.0001f, c = 0.25f;
  if (cls == 0) {
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
      float d;
      asm volatile("fma_f32 %0, %1, %2, %3" : "=&r"(d) : "r"(a), "r"(b), "r"(c));
      a = d;
    }
  } else if (cls == 1) {
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
      float d;
      asm volatile("exp_f32 %0, %1" : "=&r"(d) : "r"(a));
      a = d;
    }
  } else if (cls == 2) {
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
      asm volatile("sadd_co_i32 %0, %0, 1" : "+s"(s));
    }
  } else if (cls == 3) {
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
      a += vs[(tid + i * 64) & 1023];
    }
  } else {
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
      a += g[(tid + i * 64) & gmask];
    }
  }
  out[tid] = a + (float)s + vs[tid];
}

int main(int argc, char **argv) {
  int iters = argc > 1 ? atoi(argv[1]) : 4;
  float *dout = nullptr, *dg = nullptr;
  if (mcMalloc((void **)&dout, 1u << 20) != mcSuccess) return 1;
  if (mcMalloc((void **)&dg, 4u << 20) != mcSuccess) return 1;
  kmix5<<<105, 1024>>>(dout, dg, iters, (1 << 18) - 1);
  mcDeviceSynchronize();
  printf("mix5 done\n");
  return 0;
}
