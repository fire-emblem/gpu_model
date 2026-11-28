// Adapted from the mcruntime runtime_api stream test (mcMultiStreams.cpp).
// The iteration count is reduced for the functional model; the kernel and
// launch/synchronization structure are preserved.

#include <assert.h>
#include <stdio.h>

#include "mc_runtime.h"

#define MC_ASSERT(x) (assert((x) == mcSuccess))

__global__ void kernel_do_nothing() {}

int main() {
  constexpr int kLoops = 16;
  constexpr int kStreams = 2;

  int device_count = 0;
  MC_ASSERT(mcGetDeviceCount(&device_count));
  if (device_count < 1) {
    printf("info: no device; skipping\n");
    return 0;
  }
  MC_ASSERT(mcSetDevice(0));
  mcDeviceProp_t props{};
  MC_ASSERT(mcGetDeviceProperties(&props, 0));
  printf("info: %s\n", props.name);

  mcStream_t streams[kStreams] = {};
  for (int index = 0; index < kStreams; ++index) {
    MC_ASSERT(mcStreamCreate(&streams[index]));
  }

  for (int loop = 0; loop <= kLoops; ++loop) {
    MC_ASSERT(mcDeviceSynchronize());
    kernel_do_nothing<<<dim3(1), dim3(1), 0, 0>>>();
    for (int index = 0; index < kStreams; ++index) {
      kernel_do_nothing<<<dim3(1), dim3(1), 0, streams[index]>>>();
    }
    MC_ASSERT(mcStreamSynchronize(streams[0]));
  }

  MC_ASSERT(mcDeviceSynchronize());
  for (int index = 0; index < kStreams; ++index) {
    MC_ASSERT(mcStreamDestroy(streams[index]));
  }
  MC_ASSERT(mcDeviceReset());
  printf("PASSED!\n");
  return 0;
}
