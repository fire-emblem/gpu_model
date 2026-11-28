#include "runtime/model_runtime/core/model_runtime.h"

#include <cstring>
#include <stdexcept>
#include <utility>

#include "execution/xcore/xcore_functional_exec_engine.h"
#include "gpu_arch/chip_config/arch_registry.h"
#include "runtime/exec_engine/exec_engine.h"
#include "runtime/model_runtime/core/model_runtime_device_info.h"
#include "runtime/model_runtime/core/model_runtime_memory_ops.h"
#include "runtime/model_runtime/core/model_runtime_reset_helper.h"

namespace gpu_model {

ModelRuntime::ModelRuntime(ExecEngine* runtime)
    : runtime_engine_(runtime != nullptr ? runtime : &owned_runtime_),
      owns_runtime_(runtime == nullptr) {}

uint64_t ModelRuntime::Malloc(size_t bytes) {
  return runtime_engine_->memory().AllocateGlobal(bytes);
}

uint64_t ModelRuntime::MallocManaged(size_t bytes) {
  return runtime_engine_->memory().Allocate(MemoryPoolKind::Managed, bytes);
}

void ModelRuntime::Free(uint64_t addr) {
  (void)addr;
}

MemorySystem& ModelRuntime::memory() {
  return runtime_engine_->memory();
}

const MemorySystem& ModelRuntime::memory() const {
  return runtime_engine_->memory();
}

void ModelRuntime::DeviceSynchronize() const {
  // ModelRuntime currently has no asynchronous device work queue outside ExecEngine launches.
}

void ModelRuntime::StreamSynchronize(RuntimeSubmissionContext submission_context) const {
  (void)submission_context;
}

void ModelRuntime::MemcpyDeviceToDevice(uint64_t dst_addr, uint64_t src_addr, size_t bytes) {
  RuntimeMemcpyDeviceToDevice(runtime_engine_->memory(), dst_addr, src_addr, bytes);
}

void ModelRuntime::MemsetD8(uint64_t addr, uint8_t value, size_t bytes) {
  RuntimeMemsetD8(runtime_engine_->memory(), addr, value, bytes);
}

void ModelRuntime::MemsetD16(uint64_t addr, uint16_t value, size_t count) {
  RuntimeMemsetD16(runtime_engine_->memory(), addr, value, count);
}

void ModelRuntime::MemsetD32(uint64_t addr, uint32_t value, size_t count) {
  RuntimeMemsetD32(runtime_engine_->memory(), addr, value, count);
}

void ModelRuntime::Reset() {
  ResetModelRuntimeState(ModelRuntimeResetContext{
      .owned_runtime = owned_runtime_,
      .runtime_engine = runtime_engine_,
      .owns_runtime = owns_runtime_,
      .device_state = device_state_,
  });
}

int ModelRuntime::GetDeviceCount() const {
  return device_state_.GetDeviceCount();
}

int ModelRuntime::GetDevice() const {
  return device_state_.GetDevice();
}

bool ModelRuntime::SetDevice(int device_id) {
  return device_state_.SetDevice(device_id);
}

ExecEngine& ModelRuntime::runtime() {
  return *runtime_engine_;
}

const ExecEngine& ModelRuntime::runtime() const {
  return *runtime_engine_;
}

RuntimeDeviceProperties ModelRuntime::GetDeviceProperties(int device_id) const {
  if (device_id != 0) {
    throw std::out_of_range("invalid device id");
  }
  const auto spec = ArchRegistry::Get("xcore1000");
  if (!spec) {
    throw std::runtime_error("missing xcore1000 arch spec");
  }
  return BuildRuntimeDeviceProperties(*spec);
}

std::optional<int> ModelRuntime::GetDeviceAttribute(RuntimeDeviceAttribute attribute,
                                                    int device_id) const {
  return ResolveRuntimeDeviceAttribute(GetDeviceProperties(device_id), attribute);
}

LaunchResult ModelRuntime::LaunchMacaKernel(const MacaLaunchRequest& request) {
  return runtime().LaunchMacaKernel(request);
}

}  // namespace gpu_model
