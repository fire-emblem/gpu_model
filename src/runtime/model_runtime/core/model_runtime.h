#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "runtime/model_runtime/core/device_properties.h"
#include "runtime/model_runtime/core/model_runtime_device_state.h"
#include "runtime/exec_engine/exec_engine.h"
#include "runtime/exec_engine/launch_result.h"
#include "utils/config/runtime_submission_context.h"

namespace gpu_model {

struct MacaLaunchRequest;

class ModelRuntime {
 public:
  explicit ModelRuntime(ExecEngine* runtime = nullptr);

  uint64_t Malloc(size_t bytes);
  uint64_t MallocManaged(size_t bytes);
  void Free(uint64_t addr);
  MemorySystem& memory();
  const MemorySystem& memory() const;
  void DeviceSynchronize() const;
  void StreamSynchronize(RuntimeSubmissionContext submission_context = {}) const;
  void MemcpyDeviceToDevice(uint64_t dst_addr, uint64_t src_addr, size_t bytes);
  void MemsetD8(uint64_t addr, uint8_t value, size_t bytes);
  void MemsetD16(uint64_t addr, uint16_t value, size_t count);
  void MemsetD32(uint64_t addr, uint32_t value, size_t count);
  int GetDeviceCount() const;
  int GetDevice() const;
  bool SetDevice(int device_id);
  RuntimeDeviceProperties GetDeviceProperties(int device_id = 0) const;
  std::optional<int> GetDeviceAttribute(RuntimeDeviceAttribute attribute,
                                        int device_id = 0) const;
  template <typename T>
  void MemcpyHtoD(uint64_t dst_addr, std::span<const T> values) {
    memory().WriteGlobal(dst_addr, std::as_bytes(values));
  }
  template <typename T>
  void MemcpyDtoH(uint64_t src_addr, std::span<T> values) const {
    memory().ReadGlobal(src_addr, std::as_writable_bytes(values));
  }
  LaunchResult LaunchMacaKernel(const MacaLaunchRequest& request);
  void Reset();

  ExecEngine& runtime();
  const ExecEngine& runtime() const;

 private:
  ExecEngine owned_runtime_;
  ExecEngine* runtime_engine_ = &owned_runtime_;
  bool owns_runtime_ = true;
  ModelRuntimeDeviceState device_state_;
};

}  // namespace gpu_model
