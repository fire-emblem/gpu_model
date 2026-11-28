// Adapted from the mcruntime runtime_api memory tests (testMalloc /
// testMemcpy / testMemset) to execute on the functional model through the
// model-backed MC runtime API instead of C500 hardware.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "mc_runtime.h"

namespace {

bool Check(mcError_t status, const char* api) {
  if (status == mcSuccess) {
    return true;
  }
  std::fprintf(stderr, "%s failed: %s (%d)\n", api, mcGetErrorString(status),
               static_cast<int>(status));
  return false;
}

template <typename T>
bool TestCopy() {
  constexpr size_t kCount = 257;
  std::vector<T> host_a(kCount);
  std::vector<T> host_b(kCount);
  std::vector<T> host_c(kCount, T{});
  for (size_t index = 0; index < kCount; ++index) {
    host_a[index] = static_cast<T>(index);
  }
  const size_t bytes = kCount * sizeof(T);

  void* device_a = nullptr;
  void* device_b = nullptr;
  if (!Check(mcMalloc(&device_a, bytes), "mcMalloc(a)") ||
      !Check(mcMalloc(&device_b, bytes), "mcMalloc(b)")) {
    return false;
  }
  if (!Check(mcMemcpy(device_a, host_a.data(), bytes, mcMemcpyHostToDevice),
             "mcMemcpy(H2D)") ||
      !Check(mcMemcpy(device_b, device_a, bytes, mcMemcpyDeviceToDevice),
             "mcMemcpy(D2D)") ||
      !Check(mcMemcpy(host_c.data(), device_b, bytes, mcMemcpyDeviceToHost),
             "mcMemcpy(D2H)")) {
    return false;
  }
  bool ok = std::memcmp(host_a.data(), host_c.data(), bytes) == 0;
  ok = Check(mcFree(device_a), "mcFree(a)") && ok;
  ok = Check(mcFree(device_b), "mcFree(b)") && ok;
  if (!ok) {
    std::fprintf(stderr, "copy test failed for %zu-byte elements\n", sizeof(T));
  }
  return ok;
}

bool TestMemset() {
  constexpr size_t kCount = 64;
  std::vector<int32_t> host(kCount, 0);
  void* device = nullptr;
  if (!Check(mcMalloc(&device, kCount * sizeof(int32_t)), "mcMalloc")) {
    return false;
  }
  bool ok = Check(mcMemset(device, 0x5a, kCount * sizeof(int32_t)),
                  "mcMemset") &&
            Check(mcMemcpy(host.data(), device, kCount * sizeof(int32_t),
                           mcMemcpyDeviceToHost),
                  "mcMemcpy(D2H)");
  for (size_t index = 0; index < kCount && ok; ++index) {
    ok = host[index] == 0x5a5a5a5a;
  }
  ok = Check(mcFree(device), "mcFree") && ok;
  return ok;
}

bool TestManaged() {
  // Managed host dereference is not modeled; validate the allocation and
  // transfers through the MC memory API instead.
  constexpr size_t kCount = 32;
  std::vector<int32_t> host_in(kCount);
  std::vector<int32_t> host_out(kCount, 0);
  for (size_t index = 0; index < kCount; ++index) {
    host_in[index] = static_cast<int32_t>(index + 1);
  }
  void* device = nullptr;
  if (!Check(mcMallocManaged(&device, kCount * sizeof(int32_t), 0),
             "mcMallocManaged")) {
    return false;
  }
  bool ok = Check(mcMemcpy(device, host_in.data(), kCount * sizeof(int32_t),
                           mcMemcpyHostToDevice),
                  "mcMemcpy(managed H2D)") &&
            Check(mcMemcpy(host_out.data(), device, kCount * sizeof(int32_t),
                           mcMemcpyDeviceToHost),
                  "mcMemcpy(managed D2H)");
  ok = host_in == host_out && ok;
  ok = Check(mcFree(device), "mcFree(managed)") && ok;
  return ok;
}

}  // namespace

int main() {
  int device_count = 0;
  if (!Check(mcGetDeviceCount(&device_count), "mcGetDeviceCount") ||
      device_count < 1) {
    std::fprintf(stderr, "no model device available\n");
    return 1;
  }
  mcDeviceProp_t prop{};
  if (!Check(mcGetDeviceProperties(&prop, 0), "mcGetDeviceProperties") ||
      prop.name[0] == '\0' || prop.maxThreadsPerBlock <= 0) {
    std::fprintf(stderr, "invalid device properties\n");
    return 1;
  }

  mcStream_t stream = nullptr;
  if (!Check(mcStreamCreate(&stream), "mcStreamCreate") ||
      !Check(mcStreamSynchronize(stream), "mcStreamSynchronize") ||
      !Check(mcStreamDestroy(stream), "mcStreamDestroy")) {
    return 1;
  }

  const bool ok = TestCopy<int32_t>() && TestCopy<float>() &&
                  TestCopy<double>() && TestMemset() && TestManaged() &&
                  Check(mcDeviceSynchronize(), "mcDeviceSynchronize");
  std::printf(ok ? "PASSED\n" : "FAILED\n");
  return ok ? 0 : 1;
}
