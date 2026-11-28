// Device/runtime API coverage adapted from the mcruntime runtime_api tests:
// device enumeration/properties/attributes, error-state handling, host and
// device memory, async copies, memset and streams on the functional model.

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

int Attribute(enum mcDeviceAttribute_t attribute) {
  int value = -1;
  mcDeviceGetAttribute(&value, attribute, 0);
  return value;
}

}  // namespace

int main() {
  int device_count = 0;
  if (!Check(mcGetDeviceCount(&device_count), "mcGetDeviceCount") ||
      device_count < 1) {
    return 1;
  }
  int current = -1;
  if (!Check(mcGetDevice(&current), "mcGetDevice") || current < 0) {
    return 1;
  }
  if (!Check(mcSetDevice(0), "mcSetDevice")) {
    return 1;
  }

  mcDeviceProp_t props{};
  if (!Check(mcGetDeviceProperties(&props, 0), "mcGetDeviceProperties") ||
      props.name[0] == '\0') {
    return 1;
  }
  char name[256] = {};
  if (!Check(mcDeviceGetName(name, sizeof(name), 0), "mcDeviceGetName") ||
      name[0] == '\0') {
    return 1;
  }

  bool ok = true;
  ok = Attribute(mcDeviceAttributeWarpSize) == props.warpSize && ok;
  ok = Attribute(mcDeviceAttributeMaxThreadsPerBlock) ==
           props.maxThreadsPerBlock &&
       ok;
  ok = Attribute(mcDeviceAttributeMaxSharedMemoryPerBlock) ==
           static_cast<int>(props.sharedMemPerBlock) &&
       ok;
  ok = Attribute(mcDeviceAttributeMultiProcessorCount) ==
           props.multiProcessorCount &&
       ok;
  ok = Attribute(mcDeviceAttributeMaxThreadsPerMultiProcessor) ==
           props.maxThreadsPerMultiProcessor &&
       ok;

  // Error-state handling: invalid device id fails, is reported by
  // mcGetLastError, then the error state is cleared.
  const mcError_t bad = mcSetDevice(999);
  ok = bad != mcSuccess && ok;
  ok = mcGetLastError() == bad && ok;
  ok = mcGetLastError() == mcSuccess && ok;
  ok = Check(mcSetDevice(0), "mcSetDevice(reset)") && ok;

  constexpr size_t kBytes = 257;
  std::vector<uint8_t> host(kBytes);
  std::vector<uint8_t> back(kBytes, 0);
  for (size_t index = 0; index < kBytes; ++index) {
    host[index] = static_cast<uint8_t>(index + 1);
  }
  void* device = nullptr;
  void* pinned = nullptr;
  ok = Check(mcMalloc(&device, kBytes), "mcMalloc") && ok;
  ok = Check(mcMallocHost(&pinned, kBytes, 0), "mcMallocHost") && ok;
  if (pinned != nullptr) {
    std::memcpy(pinned, host.data(), kBytes);
  }
  mcStream_t stream = nullptr;
  ok = Check(mcStreamCreate(&stream), "mcStreamCreate") && ok;
  ok = Check(mcMemcpyAsync(device, pinned, kBytes, mcMemcpyHostToDevice,
                           stream),
             "mcMemcpyAsync(H2D)") &&
       ok;
  ok = Check(mcMemsetAsync(device, 0x33, kBytes, stream), "mcMemsetAsync") &&
       ok;
  ok = Check(mcMemcpyAsync(back.data(), device, kBytes, mcMemcpyDeviceToHost,
                           stream),
             "mcMemcpyAsync(D2H)") &&
       ok;
  ok = Check(mcStreamSynchronize(stream), "mcStreamSynchronize") && ok;
  for (size_t index = 0; index < kBytes && ok; ++index) {
    ok = back[index] == 0x33;
  }
  ok = Check(mcStreamDestroy(stream), "mcStreamDestroy") && ok;
  ok = Check(mcDeviceSynchronize(), "mcDeviceSynchronize") && ok;
  ok = Check(mcFree(device), "mcFree") && ok;
  ok = Check(mcFreeHost(pinned), "mcFreeHost") && ok;

  std::printf(ok ? "PASSED\n" : "FAILED\n");
  return ok ? 0 : 1;
}
