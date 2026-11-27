#include "gpu_arch/xcore/xcore_generation.h"

#include <cctype>
#include <string>

namespace gpu_model {

namespace {

std::string ToLower(std::string_view text) {
  std::string lower;
  lower.reserve(text.size());
  for (const char character : text) {
    lower.push_back(static_cast<char>(
        std::tolower(static_cast<unsigned char>(character))));
  }
  return lower;
}

}  // namespace

std::string_view ToString(XcoreGeneration generation) {
  switch (generation) {
    case XcoreGeneration::Xcore1000:
      return "xcore1000";
    case XcoreGeneration::Xcore1500:
      return "xcore1500";
    case XcoreGeneration::Xcore1600:
      return "xcore1600";
    case XcoreGeneration::Xcore2500:
      return "xcore2500";
  }
  return "unknown";
}

bool TryParseXcoreGeneration(std::string_view name, XcoreGeneration& generation) {
  const std::string lower = ToLower(name);
  if (lower == "xcore1000") {
    generation = XcoreGeneration::Xcore1000;
    return true;
  }
  if (lower == "xcore1500") {
    generation = XcoreGeneration::Xcore1500;
    return true;
  }
  if (lower == "xcore1600") {
    generation = XcoreGeneration::Xcore1600;
    return true;
  }
  if (lower == "xcore2500") {
    generation = XcoreGeneration::Xcore2500;
    return true;
  }
  return false;
}

}  // namespace gpu_model
