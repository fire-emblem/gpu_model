#include "runtime/model_runtime/core/model_runtime_reset_helper.h"

#include "runtime/exec_engine/exec_engine.h"
#include "runtime/model_runtime/core/model_runtime_device_state.h"

namespace gpu_model {

void ResetModelRuntimeState(ModelRuntimeResetContext context) {
  if (context.owns_runtime) {
    context.owned_runtime = ExecEngine{};
    context.runtime_engine = &context.owned_runtime;
  }
  context.device_state.Reset();
}

}  // namespace gpu_model
