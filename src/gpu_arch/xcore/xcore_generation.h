#pragma once

#include <cstdint>
#include <string_view>

namespace gpu_model {

/// MetaX GPU architecture generations modeled by this project.
///
/// Only Xcore1000 (C500 / MAP500) is implemented today. The remaining values
/// reserve the public interface so ISA tables, arch profiles, and future
/// device probes can be added without changing call sites.
enum class XcoreGeneration : uint16_t {
  Xcore1000 = 1000,
  Xcore1500 = 1500,
  Xcore1600 = 1600,
  Xcore2500 = 2500,
};

std::string_view ToString(XcoreGeneration generation);

/// Parses canonical names such as "xcore1000" (case-insensitive).
/// Market aliases (c500, c600, ...) are handled by XcoreArchProfile lookup.
bool TryParseXcoreGeneration(std::string_view name, XcoreGeneration& generation);

}  // namespace gpu_model
