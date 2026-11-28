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

bool TestMalloc3D() {
  constexpr size_t kWidth = 64;  // bytes per row
  constexpr size_t kHeight = 8;
  constexpr size_t kDepth = 4;
  const mcExtent extent{kWidth, kHeight, kDepth};
  mcPitchedPtr src{};
  mcPitchedPtr dst{};
  if (!Check(mcMalloc3D(&src, extent), "mcMalloc3D(src)") ||
      !Check(mcMalloc3D(&dst, extent), "mcMalloc3D(dst)")) {
    return false;
  }
  bool ok = src.ptr != nullptr && dst.ptr != nullptr &&
            src.pitch == kWidth && dst.pitch == kWidth;
  const size_t bytes = kWidth * kHeight * kDepth;
  if (ok) {
    // Pitched allocations are host-accessible on MACA; the 3D copy must
    // preserve the pitched layout on both sides.
    std::memset(src.ptr, 0x5a, bytes);
    std::memset(dst.ptr, 0, bytes);
    mcMemcpy3DParms copy{};
    copy.srcPtr = src;
    copy.dstPtr = dst;
    copy.extent = extent;
    copy.kind = mcMemcpyDeviceToDevice;
    ok = Check(mcMemcpy3D(&copy), "mcMemcpy3D(D2D)") &&
         std::memcmp(src.ptr, dst.ptr, bytes) == 0;
  }
  ok = Check(mcFree(src.ptr), "mcFree(pitched src)") && ok;
  ok = Check(mcFree(dst.ptr), "mcFree(pitched dst)") && ok;
  return ok;
}

bool TestMemMapIova() {
  constexpr size_t kBytes = 256;
  void* device = nullptr;
  void* host = nullptr;
  if (!Check(mcMalloc(&device, kBytes), "mcMalloc") ||
      !Check(mcMallocHost(&host, kBytes, 0), "mcMallocHost")) {
    return false;
  }
  void* device_iova = nullptr;
  void* host_iova = nullptr;
  bool ok =
      Check(mcMemMapIova(&device_iova, device, kBytes, 0, 0),
            "mcMemMapIova(device)") &&
      Check(mcMemMapIova(&host_iova, host, kBytes, 0, 0),
            "mcMemMapIova(host)") &&
      device_iova == device && host_iova == host;
  ok = Check(mcMemUnmapIova(device_iova, kBytes), "mcMemUnmapIova(device)") && ok;
  ok = Check(mcMemUnmapIova(host_iova, kBytes), "mcMemUnmapIova(host)") && ok;
  ok = Check(mcFree(device), "mcFree") && ok;
  ok = Check(mcFreeHost(host), "mcFreeHost") && ok;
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
                  TestCopy<double>() && TestMemset() && TestMalloc3D() &&
                  TestMemMapIova() && TestManaged() &&
                  Check(mcDeviceSynchronize(), "mcDeviceSynchronize");
  std::printf(ok ? "PASSED\n" : "FAILED\n");
  return ok ? 0 : 1;
}
