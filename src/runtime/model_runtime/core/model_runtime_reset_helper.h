#pragma once

namespace gpu_model {

class ExecEngine;
class ModelRuntimeDeviceState;

struct ModelRuntimeResetContext {
  ExecEngine& owned_runtime;
  ExecEngine*& runtime_engine;
  bool owns_runtime = false;
  ModelRuntimeDeviceState& device_state;
};

void ResetModelRuntimeState(ModelRuntimeResetContext context);

}  // namespace gpu_model
