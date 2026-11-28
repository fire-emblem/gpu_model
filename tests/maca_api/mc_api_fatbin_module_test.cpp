// Module loading through the in-memory image APIs (mcModuleLoadData /
// mcModuleLoadFatBinary), adapted from the mcruntime moduleload test and
// executed on the functional model.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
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

std::vector<std::byte> ReadFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input.good()) {
    std::fprintf(stderr, "cannot open %s\n", path.c_str());
    return {};
  }
  const std::vector<char> chars((std::istreambuf_iterator<char>(input)),
                                std::istreambuf_iterator<char>());
  std::vector<std::byte> bytes(chars.size());
  if (!chars.empty()) {
    std::memcpy(bytes.data(), chars.data(), chars.size());
  }
  return bytes;
}

bool RunVectorAdd(mcModule_t module) {
  constexpr uint32_t kWidth = 256;
  constexpr uint32_t kHeight = 1;
  constexpr uint32_t kCount = kWidth * kHeight;

  std::vector<float> host_a(kCount);
  std::vector<float> host_b(kCount);
  std::vector<float> host_c(kCount, 0.0f);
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
            Check(mcMemcpy(device_a, host_a.data(), kCount * sizeof(float),
                           mcMemcpyHostToDevice),
                  "mcMemcpy(a)") &&
            Check(mcMemcpy(device_b, host_b.data(), kCount * sizeof(float),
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
  }
  ok = ok && Check(mcMemcpy(host_c.data(), device_c, kCount * sizeof(float),
                            mcMemcpyDeviceToHost),
                   "mcMemcpy(c)");
  for (uint32_t index = 0; index < kCount && ok; ++index) {
    ok = host_c[index] == host_a[index] + host_b[index];
  }
  Check(mcFree(device_a), "mcFree(a)");
  Check(mcFree(device_b), "mcFree(b)");
  Check(mcFree(device_c), "mcFree(c)");
  return ok;
}

}  // namespace

int main() {
  const std::string path = std::string(GPU_MODEL_TEST_REPO_ROOT) +
                           "/tests/fixtures/xcore1000/"
                           "vectoradd_mc.device.mcfb";
  const std::vector<std::byte> image = ReadFile(path);
  if (image.empty()) {
    return 1;
  }

  bool ok = true;
  mcModule_t fatbin_module = nullptr;
  ok = Check(mcModuleLoadFatBinary(&fatbin_module, image.data()),
             "mcModuleLoadFatBinary") &&
       ok;
  ok = RunVectorAdd(fatbin_module) && ok;
  ok = Check(mcModuleUnload(fatbin_module), "mcModuleUnload(fatbin)") && ok;

  mcModule_t data_module = nullptr;
  ok = Check(mcModuleLoadData(&data_module, image.data()), "mcModuleLoadData") &&
       ok;
  ok = RunVectorAdd(data_module) && ok;
  ok = Check(mcModuleUnload(data_module), "mcModuleUnload(data)") && ok;

  std::printf(ok ? "PASSED\n" : "FAILED\n");
  return ok ? 0 : 1;
}
