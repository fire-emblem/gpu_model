// Adapted from the mcruntime runtime_api moduleload test: load an mxcc
// device module (.mcfb), resolve the vectoradd kernel and launch it through
// the model-backed MC runtime API.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "mc_runtime.h"

#ifndef GPU_MODEL_TEST_REPO_ROOT
#define GPU_MODEL_TEST_REPO_ROOT "."
#endif

namespace {

bool Check(mcError_t status, const char* api) {
  if (status == mcSuccess) {
    return true;
  }
  std::fprintf(stderr, "%s failed: %s (%d)\n", api, mcGetErrorString(status),
               static_cast<int>(status));
  return false;
}

std::string ModulePath() {
  return std::string(GPU_MODEL_TEST_REPO_ROOT) +
         "/tests/fixtures/xcore1000/vectoradd_mc.device.mcfb";
}

}  // namespace

int main() {
  constexpr uint32_t kWidth = 256;
  constexpr uint32_t kHeight = 1;
  constexpr uint32_t kCount = kWidth * kHeight;

  mcModule_t module = nullptr;
  if (!Check(mcModuleLoad(&module, ModulePath().c_str()), "mcModuleLoad")) {
    return 1;
  }

  float* host_a = static_cast<float*>(std::malloc(kCount * sizeof(float)));
  float* host_b = static_cast<float*>(std::malloc(kCount * sizeof(float)));
  float* host_c = static_cast<float*>(std::malloc(kCount * sizeof(float)));
  for (uint32_t index = 0; index < kCount; ++index) {
    host_a[index] = static_cast<float>(index + 1);
    host_b[index] = static_cast<float>(index + 1) * 100.0f;
  }

  void* device_a = nullptr;
  void* device_b = nullptr;
  void* device_c = nullptr;
  bool ok = Check(mcMalloc(&device_a, kCount * sizeof(float)), "mcMalloc(a)") &&
            Check(mcMalloc(&device_b, kCount * sizeof(float)), "mcMalloc(b)") &&
            Check(mcMalloc(&device_c, kCount * sizeof(float)), "mcMalloc(c)") &&
            Check(mcMemcpy(device_a, host_a, kCount * sizeof(float),
                           mcMemcpyHostToDevice),
                  "mcMemcpy(a)") &&
            Check(mcMemcpy(device_b, host_b, kCount * sizeof(float),
                           mcMemcpyHostToDevice),
                  "mcMemcpy(b)");

  mcFunction_t function = nullptr;
  ok = ok && Check(mcModuleGetFunction(
                       &function, module, "_Z15vectoradd_floatPKfS0_Pfii"),
                   "mcModuleGetFunction");

  if (ok) {
    struct Arguments {
      void* a;
      void* b;
      void* c;
      int32_t width;
      int32_t height;
    } args{device_a, device_b, device_c, static_cast<int32_t>(kWidth),
           static_cast<int32_t>(kHeight)};
    size_t size = sizeof(args);
    void* config[] = {MC_LAUNCH_PARAM_BUFFER_POINTER, &args,
                      MC_LAUNCH_PARAM_BUFFER_SIZE,    &size,
                      MC_LAUNCH_PARAM_END};
    ok = Check(mcModuleLaunchKernel(function, 1, 1, 1, kCount, 1, 1, 0,
                                    nullptr, nullptr, config),
               "mcModuleLaunchKernel");

    struct mcFuncAttributes attributes {};
    if (ok && mcFuncGetAttributes(&attributes, function) == mcSuccess) {
      ok = attributes.maxThreadsPerBlock >= static_cast<int>(kCount);
    }
  }

  // The kernel writes c[i] = a[i] + b[i]; read it back from the model.
  float* result = static_cast<float*>(std::malloc(kCount * sizeof(float)));
  if (ok) {
    ok = Check(mcMemcpy(result, device_c, kCount * sizeof(float),
                        mcMemcpyDeviceToHost),
               "mcMemcpy(c)");
  }
  uint32_t errors = 0;
  if (ok) {
    for (uint32_t index = 0; index < kCount; ++index) {
      if (result[index] != host_a[index] + host_b[index]) {
        ++errors;
      }
    }
    ok = errors == 0;
    if (!ok) {
      std::fprintf(stderr, "vectoradd mismatches: %u\n", errors);
    }
  }

  std::free(result);
  std::free(host_a);
  std::free(host_b);
  std::free(host_c);
  Check(mcFree(device_a), "mcFree(a)");
  Check(mcFree(device_b), "mcFree(b)");
  Check(mcFree(device_c), "mcFree(c)");
  Check(mcModuleUnload(module), "mcModuleUnload");

  std::printf(ok ? "PASSED\n" : "FAILED\n");
  return ok ? 0 : 1;
}
