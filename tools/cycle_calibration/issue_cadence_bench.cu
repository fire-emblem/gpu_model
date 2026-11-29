// issue_cadence_bench.cu - C500 per-class issue cadence / dependent-chain bench.
//
// The earlier microbench.cu loops are C++ kernels whose instruction mix is
// chosen by the compiler (e.g. an FMKA accumulator loop also contains
// rematerialized `mov`s, and the dependent-chain fixtures pay the loop
// control cost). This bench pins the instruction stream with volatile inline
// asm so the per-class issue interval, the dependent-chain interval and the
// fixed loop-control cost can be separated:
//
//   T(K) = issue_cycles * K + loop_control
//
// K independent accumulators measure the per-class issue cadence; K serial
// operators measure the dependent-chain interval (max(issue, latency)).
//
// Build:
//   mxcc -O2 -offload-arch=xcore1000 -I../../examples/common \
//        -I"$CUDA_PATH/include" -I"$MACA_PATH/include/common" \
//        -L"$MACA_PATH/lib" -lruntime_cu \
//        issue_cadence_bench.cu -o build/issue_cadence_bench
//
// Run: issue_cadence_bench valu|sfu|mma
// Output CSV: group,kind,chain,K,iters,rep,min,median,max

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef float f2 __attribute__((ext_vector_type(2)));
typedef int i4 __attribute__((ext_vector_type(4)));
typedef double d4 __attribute__((ext_vector_type(4)));

static long long *d_tm;
static long long h_tm[104 * 2];

// ---------------------------------------------------------------- VALU

// c = a0 * a1; dependent variant feeds the previous result back into a0.
#define DEF_VALU_IND(KNAME, INSTR)                                       \
  template <int K>                                                       \
  __global__ void KNAME(float *out, long long *tm, int iters, float b, float c) { \
    float a[K];                                                          \
    _Pragma("unroll") for (int j = 0; j < K; ++j) a[j] = out[threadIdx.x] + (float)j; \
    unsigned long long t0 = clock64();                                   \
    _Pragma("unroll 1") for (int i = 0; i < iters; ++i) {                \
      _Pragma("unroll") for (int j = 0; j < K; ++j) {                    \
        float d;                                                         \
        asm volatile(INSTR : "=&r"(d) : "r"(a[j]), "r"(b), "r"(c));      \
        a[j] = d;                                                        \
      }                                                                  \
    }                                                                    \
    unsigned long long t1 = clock64();                                   \
    float s = 0.0f;                                                      \
    _Pragma("unroll") for (int j = 0; j < K; ++j) s += a[j];             \
    out[threadIdx.x] = s;                                                \
    if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);         \
  }

#define DEF_VALU_DEP(KNAME, INSTR)                                       \
  template <int K>                                                       \
  __global__ void KNAME(float *out, long long *tm, int iters, float b, float c) { \
    float a = out[threadIdx.x];                                          \
    unsigned long long t0 = clock64();                                   \
    _Pragma("unroll 1") for (int i = 0; i < iters; ++i) {                \
      _Pragma("unroll") for (int j = 0; j < K; ++j) {                    \
        float d;                                                         \
        asm volatile(INSTR : "=&r"(d) : "r"(a), "r"(b), "r"(c));         \
        a = d;                                                           \
      }                                                                  \
    }                                                                    \
    unsigned long long t1 = clock64();                                   \
    out[threadIdx.x] = a;                                                \
    if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);         \
  }

DEF_VALU_IND(k_fma_ind, "fma_f32 %0, %1, %2, %3")
DEF_VALU_DEP(k_fma_dep, "fma_f32 %0, %1, %2, %3")
DEF_VALU_IND(k_fmka_ind, "fmka_f32 %0, %1, 0x3f800347, %2")
DEF_VALU_DEP(k_fmka_dep, "fmka_f32 %0, %1, 0x3f800347, %2")

// 3-operand ops share one form: d = op(a, b).
#define DEF_OP3_IND(KNAME, INSTR)                                        \
  template <int K>                                                       \
  __global__ void KNAME(float *out, long long *tm, int iters, float b) { \
    float a[K];                                                          \
    _Pragma("unroll") for (int j = 0; j < K; ++j) a[j] = out[threadIdx.x] + (float)j; \
    unsigned long long t0 = clock64();                                   \
    _Pragma("unroll 1") for (int i = 0; i < iters; ++i) {                \
      _Pragma("unroll") for (int j = 0; j < K; ++j) {                    \
        float d;                                                         \
        asm volatile(INSTR " %0, %1, %2" : "=&r"(d) : "r"(a[j]), "r"(b)); \
        a[j] = d;                                                        \
      }                                                                  \
    }                                                                    \
    unsigned long long t1 = clock64();                                   \
    float s = 0.0f;                                                      \
    _Pragma("unroll") for (int j = 0; j < K; ++j) s += a[j];             \
    out[threadIdx.x] = s;                                                \
    if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);         \
  }

#define DEF_OP3_DEP(KNAME, INSTR)                                        \
  template <int K>                                                       \
  __global__ void KNAME(float *out, long long *tm, int iters, float b) { \
    float a = out[threadIdx.x];                                          \
    unsigned long long t0 = clock64();                                   \
    _Pragma("unroll 1") for (int i = 0; i < iters; ++i) {                \
      _Pragma("unroll") for (int j = 0; j < K; ++j) {                    \
        float d;                                                         \
        asm volatile(INSTR " %0, %1, %2" : "=&r"(d) : "r"(a), "r"(b));   \
        a = d;                                                           \
      }                                                                  \
    }                                                                    \
    unsigned long long t1 = clock64();                                   \
    out[threadIdx.x] = a;                                                \
    if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);         \
  }

DEF_OP3_IND(k_mul_ind, "mul_f32")
DEF_OP3_DEP(k_mul_dep, "mul_f32")
DEF_OP3_IND(k_add_ind, "add_f32")
DEF_OP3_DEP(k_add_dep, "add_f32")
#define DEF_OP3I_IND(KNAME, INSTR)                                       \
  template <int K>                                                       \
  __global__ void KNAME(float *out, long long *tm, int iters, float b) { \
    float a[K];                                                          \
    _Pragma("unroll") for (int j = 0; j < K; ++j) a[j] = out[threadIdx.x] + (float)j; \
    unsigned long long t0 = clock64();                                   \
    _Pragma("unroll 1") for (int i = 0; i < iters; ++i) {                \
      _Pragma("unroll") for (int j = 0; j < K; ++j) {                    \
        asm volatile(INSTR : "+r"(a[j]) : "r"(b));                       \
      }                                                                  \
    }                                                                    \
    unsigned long long t1 = clock64();                                   \
    float s = 0.0f;                                                      \
    _Pragma("unroll") for (int j = 0; j < K; ++j) s += a[j];             \
    out[threadIdx.x] = s;                                                \
    if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);         \
  }

#define DEF_OP3I_DEP(KNAME, INSTR)                                       \
  template <int K>                                                       \
  __global__ void KNAME(float *out, long long *tm, int iters, float b) { \
    float a = out[threadIdx.x];                                          \
    unsigned long long t0 = clock64();                                   \
    _Pragma("unroll 1") for (int i = 0; i < iters; ++i) {                \
      _Pragma("unroll") for (int j = 0; j < K; ++j) {                    \
        asm volatile(INSTR : "+r"(a) : "r"(b));                          \
      }                                                                  \
    }                                                                    \
    unsigned long long t1 = clock64();                                   \
    out[threadIdx.x] = a;                                                \
    if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);         \
  }

DEF_OP3I_IND(k_fmac_ind, "fmac_f32 %0, %0, %1")
DEF_OP3I_DEP(k_fmac_dep, "fmac_f32 %0, %0, %1")

// 2-operand SFU ops: d = op(a).
#define DEF_SFU_IND(KNAME, INSTR)                                        \
  template <int K>                                                       \
  __global__ void KNAME(float *out, long long *tm, int iters, float b) { \
    float a[K];                                                          \
    _Pragma("unroll") for (int j = 0; j < K; ++j) a[j] = out[threadIdx.x] + (float)j; \
    unsigned long long t0 = clock64();                                   \
    _Pragma("unroll 1") for (int i = 0; i < iters; ++i) {                \
      _Pragma("unroll") for (int j = 0; j < K; ++j) {                    \
        float d;                                                         \
        asm volatile(INSTR " %0, %1" : "=&r"(d) : "r"(a[j]));            \
        a[j] = d;                                                        \
      }                                                                  \
    }                                                                    \
    unsigned long long t1 = clock64();                                   \
    float s = 0.0f;                                                      \
    _Pragma("unroll") for (int j = 0; j < K; ++j) s += a[j];             \
    out[threadIdx.x] = s;                                                \
    if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);         \
  }

#define DEF_SFU_DEP(KNAME, INSTR)                                        \
  template <int K>                                                       \
  __global__ void KNAME(float *out, long long *tm, int iters, float b) { \
    float a = out[threadIdx.x];                                          \
    unsigned long long t0 = clock64();                                   \
    _Pragma("unroll 1") for (int i = 0; i < iters; ++i) {                \
      _Pragma("unroll") for (int j = 0; j < K; ++j) {                    \
        float d;                                                         \
        asm volatile(INSTR " %0, %1" : "=&r"(d) : "r"(a));               \
        a = d;                                                           \
      }                                                                  \
    }                                                                    \
    unsigned long long t1 = clock64();                                   \
    out[threadIdx.x] = a;                                                \
    if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);         \
  }

DEF_SFU_IND(k_exp_ind, "exp_f32")
DEF_SFU_DEP(k_exp_dep, "exp_f32")
DEF_SFU_IND(k_log_ind, "log_f32")
DEF_SFU_DEP(k_log_dep, "log_f32")
DEF_SFU_IND(k_sqrt_ind, "sqrt_f32")
DEF_SFU_DEP(k_sqrt_dep, "sqrt_f32")
DEF_SFU_IND(k_rcp_ind, "rcp_f32")
DEF_SFU_DEP(k_rcp_dep, "rcp_f32")
DEF_SFU_IND(k_sin_ind, "sin_f32")
DEF_SFU_DEP(k_sin_dep, "sin_f32")

// Mixed serial chain: SFU then dependent VALU (probes the SFU result latency).
template <int K>
__global__ void k_exp_fma_dep(f4 *out, long long *tm, int iters) {
  float a = out[threadIdx.x].x;
  float b = 1.0001f;
  float c = 0.25f;
  unsigned long long t0 = clock64();
  _Pragma("unroll 1") for (int i = 0; i < iters; ++i) {
    _Pragma("unroll") for (int j = 0; j < K; ++j) {
      float e, f;
      asm volatile("exp_f32 %0, %1" : "=&r"(e) : "r"(a));
      asm volatile("fma_f32 %0, %1, %2, %3" : "=&r"(f) : "r"(e), "r"(b), "r"(c));
      a = f;
    }
  }
  unsigned long long t1 = clock64();
  out[threadIdx.x] = {(float)a, 0, 0, 0};
  if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);
}

// ---------------------------------------------------------------- MMA

#define DEF_MMA_IND(KNAME, CTYPE, ATYPE, INSTR)                          \
  template <int K>                                                       \
  __global__ void KNAME(f4 *out, long long *tm, int iters) {             \
    ATYPE a = {};                                                        \
    CTYPE c[K];                                                          \
    _Pragma("unroll") for (int j = 0; j < K; ++j) {                      \
      c[j] = {};                                                         \
      c[j][0] = (float)(j + 1);                                          \
    }                                                                    \
    unsigned long long t0 = clock64();                                   \
    _Pragma("unroll 1") for (int i = 0; i < iters; ++i) {                \
      _Pragma("unroll") for (int j = 0; j < K; ++j) {                    \
        CTYPE d;                                                         \
        asm volatile(INSTR " %0, %1, %1, %2"                             \
                     : "=&r"(d) : "r"(a), "r"(c[j]));                    \
        c[j] = d;                                                        \
      }                                                                  \
    }                                                                    \
    unsigned long long t1 = clock64();                                   \
    float s = 0.0f;                                                      \
    _Pragma("unroll") for (int j = 0; j < K; ++j) s += (float)c[j][0];   \
    out[0] = {(float)s, 0, 0, 0};                                        \
    if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);         \
  }

#define DEF_MMA_DEP(KNAME, CTYPE, ATYPE, INSTR)                          \
  template <int K>                                                       \
  __global__ void KNAME(f4 *out, long long *tm, int iters) {             \
    ATYPE a = {};                                                        \
    CTYPE c = {1, 0, 0, 0};                                              \
    unsigned long long t0 = clock64();                                   \
    _Pragma("unroll 1") for (int i = 0; i < iters; ++i) {                \
      _Pragma("unroll") for (int j = 0; j < K; ++j) {                    \
        CTYPE d;                                                         \
        asm volatile(INSTR " %0, %1, %1, %2"                             \
                     : "=&r"(d) : "r"(a), "r"(c));                       \
        c = d;                                                           \
      }                                                                  \
    }                                                                    \
    unsigned long long t1 = clock64();                                   \
    out[threadIdx.x] = {(float)c[0], 0, 0, 0};                           \
    if (threadIdx.x == 0) tm[blockIdx.x] = (long long)(t1 - t0);         \
  }

DEF_MMA_IND(k_f16_ind, f4, h4, "mma_16x16x16f16")
DEF_MMA_DEP(k_f16_dep, f4, h4, "mma_16x16x16f16")
DEF_MMA_IND(k_tf32_ind, f4, f2, "mma_16x16x8tf32")
DEF_MMA_DEP(k_tf32_dep, f4, f2, "mma_16x16x8tf32")
DEF_MMA_IND(k_f32_ind, f4, float, "mma_16x16x4f32")
DEF_MMA_DEP(k_f32_dep, f4, float, "mma_16x16x4f32")
DEF_MMA_IND(k_i8_ind, i4, int, "mma_16x16x16i8")
DEF_MMA_DEP(k_i8_dep, i4, int, "mma_16x16x16i8")
DEF_MMA_IND(k_f64_ind, d4, double, "mma_16x16x4f64")
DEF_MMA_DEP(k_f64_dep, d4, double, "mma_16x16x4f64")

// ---------------------------------------------------------------- host

typedef void (*F1Kernel)(float *, long long *, int, float);
typedef void (*F2Kernel)(float *, long long *, int, float, float);
typedef void (*MmaKernel)(f4 *, long long *, int);

static void Report(const char *group, const char *kind, const char *chain,
                   int k, int iters, int r) {
  mcDeviceSynchronize();
  mcMemcpy(h_tm, d_tm, sizeof(h_tm), mcMemcpyDeviceToHost);
  std::vector<long long> v(h_tm, h_tm + 104);
  std::sort(v.begin(), v.end());
  printf("%s,%s,%s,%d,%d,%d,%lld,%lld,%lld\n", group, kind, chain, k, iters, r,
         (long long)v.front(), (long long)v[v.size() / 2],
         (long long)v.back());
}

static void RunF1(const char *group, const char *kind, const char *chain,
                  F1Kernel k, int n, float *dout) {
  for (int it : {64, 256}) {
    for (int r = 0; r < 2; ++r) {
      k<<<104, 64>>>(dout, d_tm, it, 0.25f);
      Report(group, kind, chain, n, it, r);
    }
  }
}

static void RunF2(const char *group, const char *kind, const char *chain,
                  F2Kernel k, int n, float *dout) {
  for (int it : {64, 256}) {
    for (int r = 0; r < 2; ++r) {
      k<<<104, 64>>>(dout, d_tm, it, 1.0001f, 0.25f);
      Report(group, kind, chain, n, it, r);
    }
  }
}

static void RunMma(const char *group, const char *kind, const char *chain,
                   MmaKernel k, int n, f4 *dout) {
  for (int it : {64, 256}) {
    for (int r = 0; r < 2; ++r) {
      k<<<104, 64>>>(dout, d_tm, it);
      Report(group, kind, chain, n, it, r);
    }
  }
}

template <typename K>
static void SweepF1(const char *group, const char *kind, K *ind, K *dep, float *dout) {
  for (int n = 1; n <= 8; n *= 2) {
    int idx = n == 1 ? 0 : (n == 2 ? 1 : (n == 4 ? 2 : 3));
    RunF1(group, kind, "ind", ind[idx], n, dout);
    RunF1(group, kind, "dep", dep[idx], n, dout);
  }
}

template <typename K>
static void SweepF2(const char *kind, K *ind, K *dep, float *dout) {
  for (int n = 1; n <= 8; n *= 2) {
    int idx = n == 1 ? 0 : (n == 2 ? 1 : (n == 4 ? 2 : 3));
    RunF2("valu", kind, "ind", ind[idx], n, dout);
    RunF2("valu", kind, "dep", dep[idx], n, dout);
  }
}

template <typename K>
static void SweepMma(const char *kind, K *ind, K *dep, f4 *dout) {
  for (int n = 1; n <= 8; n *= 2) {
    int idx = n == 1 ? 0 : (n == 2 ? 1 : (n == 4 ? 2 : 3));
    RunMma("mma", kind, "ind", ind[idx], n, dout);
    RunMma("mma", kind, "dep", dep[idx], n, dout);
  }
}

int main(int argc, char **argv) {
  if (mcMalloc((void **)&d_tm, sizeof(h_tm)) != mcSuccess) return 1;
  float *dout = nullptr;
  if (mcMalloc((void **)&dout, 4u * 1024 * 1024) != mcSuccess) return 1;
  std::vector<float> h(1024 * 1024, 1.0f);
  mcMemcpy(dout, h.data(), h.size() * sizeof(float), mcMemcpyHostToDevice);
  mcDeviceSynchronize();

  F1Kernel exp_ind[] = {k_exp_ind<1>, k_exp_ind<2>, k_exp_ind<4>, k_exp_ind<8>};
  F1Kernel exp_dep[] = {k_exp_dep<1>, k_exp_dep<2>, k_exp_dep<4>, k_exp_dep<8>};
  F1Kernel log_ind[] = {k_log_ind<1>, k_log_ind<2>, k_log_ind<4>, k_log_ind<8>};
  F1Kernel log_dep[] = {k_log_dep<1>, k_log_dep<2>, k_log_dep<4>, k_log_dep<8>};
  F1Kernel sqrt_ind[] = {k_sqrt_ind<1>, k_sqrt_ind<2>, k_sqrt_ind<4>, k_sqrt_ind<8>};
  F1Kernel sqrt_dep[] = {k_sqrt_dep<1>, k_sqrt_dep<2>, k_sqrt_dep<4>, k_sqrt_dep<8>};
  F1Kernel rcp_ind[] = {k_rcp_ind<1>, k_rcp_ind<2>, k_rcp_ind<4>, k_rcp_ind<8>};
  F1Kernel rcp_dep[] = {k_rcp_dep<1>, k_rcp_dep<2>, k_rcp_dep<4>, k_rcp_dep<8>};
  F1Kernel sin_ind[] = {k_sin_ind<1>, k_sin_ind<2>, k_sin_ind<4>, k_sin_ind<8>};
  F1Kernel sin_dep[] = {k_sin_dep<1>, k_sin_dep<2>, k_sin_dep<4>, k_sin_dep<8>};

  F2Kernel fma_ind[] = {k_fma_ind<1>, k_fma_ind<2>, k_fma_ind<4>, k_fma_ind<8>};
  F2Kernel fma_dep[] = {k_fma_dep<1>, k_fma_dep<2>, k_fma_dep<4>, k_fma_dep<8>};
  F2Kernel fmka_ind[] = {k_fmka_ind<1>, k_fmka_ind<2>, k_fmka_ind<4>, k_fmka_ind<8>};
  F2Kernel fmka_dep[] = {k_fmka_dep<1>, k_fmka_dep<2>, k_fmka_dep<4>, k_fmka_dep<8>};
  F1Kernel mul_ind[] = {k_mul_ind<1>, k_mul_ind<2>, k_mul_ind<4>, k_mul_ind<8>};
  F1Kernel mul_dep[] = {k_mul_dep<1>, k_mul_dep<2>, k_mul_dep<4>, k_mul_dep<8>};
  F1Kernel add_ind[] = {k_add_ind<1>, k_add_ind<2>, k_add_ind<4>, k_add_ind<8>};
  F1Kernel add_dep[] = {k_add_dep<1>, k_add_dep<2>, k_add_dep<4>, k_add_dep<8>};
  F1Kernel fmac_ind[] = {k_fmac_ind<1>, k_fmac_ind<2>, k_fmac_ind<4>, k_fmac_ind<8>};
  F1Kernel fmac_dep[] = {k_fmac_dep<1>, k_fmac_dep<2>, k_fmac_dep<4>, k_fmac_dep<8>};
  MmaKernel exp_fma[] = {k_exp_fma_dep<1>, k_exp_fma_dep<2>, k_exp_fma_dep<4>, k_exp_fma_dep<8>};

  MmaKernel f16_ind[] = {k_f16_ind<1>, k_f16_ind<2>, k_f16_ind<4>, k_f16_ind<8>};
  MmaKernel f16_dep[] = {k_f16_dep<1>, k_f16_dep<2>, k_f16_dep<4>, k_f16_dep<8>};
  MmaKernel tf32_ind[] = {k_tf32_ind<1>, k_tf32_ind<2>, k_tf32_ind<4>, k_tf32_ind<8>};
  MmaKernel tf32_dep[] = {k_tf32_dep<1>, k_tf32_dep<2>, k_tf32_dep<4>, k_tf32_dep<8>};
  MmaKernel f32_ind[] = {k_f32_ind<1>, k_f32_ind<2>, k_f32_ind<4>, k_f32_ind<8>};
  MmaKernel f32_dep[] = {k_f32_dep<1>, k_f32_dep<2>, k_f32_dep<4>, k_f32_dep<8>};
  MmaKernel i8_ind[] = {k_i8_ind<1>, k_i8_ind<2>, k_i8_ind<4>, k_i8_ind<8>};
  MmaKernel i8_dep[] = {k_i8_dep<1>, k_i8_dep<2>, k_i8_dep<4>, k_i8_dep<8>};
  MmaKernel f64_ind[] = {k_f64_ind<1>, k_f64_ind<2>, k_f64_ind<4>, k_f64_ind<8>};
  MmaKernel f64_dep[] = {k_f64_dep<1>, k_f64_dep<2>, k_f64_dep<4>, k_f64_dep<8>};

  const char *mode = argc > 1 ? argv[1] : "valu";
  if (!strcmp(mode, "valu")) {
    SweepF2("fma", fma_ind, fma_dep, dout);
    SweepF2("fmka", fmka_ind, fmka_dep, dout);
    SweepF1("valu", "mul", mul_ind, mul_dep, dout);
    SweepF1("valu", "add", add_ind, add_dep, dout);
    SweepF1("valu", "fmac", fmac_ind, fmac_dep, dout);
    for (int n = 2; n <= 8; n *= 2) {
      int idx = n == 2 ? 0 : (n == 4 ? 1 : 2);
      RunMma("valu", "exp_fma", "dep", exp_fma[idx], n, (f4 *)dout);
    }
  } else if (!strcmp(mode, "sfu")) {
    SweepF1("sfu", "exp", exp_ind, exp_dep, dout);
    SweepF1("sfu", "log", log_ind, log_dep, dout);
    SweepF1("sfu", "sqrt", sqrt_ind, sqrt_dep, dout);
    SweepF1("sfu", "rcp", rcp_ind, rcp_dep, dout);
    SweepF1("sfu", "sin", sin_ind, sin_dep, dout);
  } else if (!strcmp(mode, "mma")) {
    SweepMma("f16", f16_ind, f16_dep, (f4 *)dout);
    SweepMma("tf32", tf32_ind, tf32_dep, (f4 *)dout);
    SweepMma("f32", f32_ind, f32_dep, (f4 *)dout);
    SweepMma("i8", i8_ind, i8_dep, (f4 *)dout);
    SweepMma("f64", f64_ind, f64_dep, (f4 *)dout);
  } else {
    fprintf(stderr, "usage: %s valu|sfu|mma\n", argv[0]);
    return 2;
  }
  return 0;
}
