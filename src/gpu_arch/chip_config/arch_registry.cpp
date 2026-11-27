#include "gpu_arch/chip_config/arch_registry.h"

#include <memory>
#include <string>
#include <unordered_map>

namespace gpu_model::detail {

std::shared_ptr<const GpuArchSpec> MakeXcore1000Spec();

}  // namespace gpu_model::detail

namespace gpu_model {

namespace {

std::unordered_map<std::string, std::shared_ptr<const GpuArchSpec>>& GetRegistry() {
  static auto* registry = [] {
    // One spec instance backs both the canonical xcore1000 name and the C500
    // market alias used by MetaX tooling.
    auto spec = detail::MakeXcore1000Spec();
    return new std::unordered_map<std::string, std::shared_ptr<const GpuArchSpec>>{
        {"xcore1000", spec},
        {"c500", spec},
    };
  }();
  return *registry;
}

}  // namespace

std::shared_ptr<const GpuArchSpec> ArchRegistry::Get(std::string_view name) {
  auto& registry = GetRegistry();
  auto it = registry.find(std::string(name));
  if (it != registry.end()) {
    return it->second;
  }
  return nullptr;
}

void ArchRegistry::Register(std::string name, std::shared_ptr<const GpuArchSpec> spec) {
  auto& registry = GetRegistry();
  registry[std::move(name)] = std::move(spec);
}

}  // namespace gpu_model
