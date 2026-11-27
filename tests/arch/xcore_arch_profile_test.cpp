#include <gtest/gtest.h>

#include "gpu_arch/chip_config/arch_registry.h"
#include "gpu_arch/xcore/xcore_arch_profile.h"

namespace gpu_model {
namespace {

TEST(XcoreArchProfileTest, Xcore1000IsSupported) {
  const XcoreArchProfile* profile = FindXcoreArchProfile("xcore1000");
  ASSERT_NE(profile, nullptr);
  EXPECT_TRUE(profile->supported);
  EXPECT_EQ(profile->generation, XcoreGeneration::Xcore1000);
  EXPECT_EQ(profile->isa_name, "MAP500");
  EXPECT_EQ(profile->isa_version, "1.5");

  ASSERT_TRUE(profile->compute.clock_mhz.has_value());
  EXPECT_EQ(*profile->compute.clock_mhz, 1600u);
  ASSERT_TRUE(profile->compute.cacheline_bytes.has_value());
  EXPECT_EQ(*profile->compute.cacheline_bytes, 128u);
  ASSERT_TRUE(profile->compute.memory_capacity_bytes.has_value());
  EXPECT_EQ(*profile->compute.memory_capacity_bytes, 64ull * 1024ull * 1024ull * 1024ull);
}

TEST(XcoreArchProfileTest, C500MarketAliasesResolve) {
  const XcoreArchProfile* c500 = FindXcoreArchProfile("C500");
  const XcoreArchProfile* xcore1000 = FindXcoreArchProfile("xcore1000");
  ASSERT_NE(c500, nullptr);
  ASSERT_NE(xcore1000, nullptr);
  EXPECT_EQ(c500, xcore1000);
  EXPECT_EQ(c500->generation, XcoreGeneration::Xcore1000);
}

TEST(XcoreArchProfileTest, C500SpecMatchesVerifiedDeviceTopology) {
  const auto spec = LoadXcoreArchSpec("c500");
  ASSERT_NE(spec, nullptr);
  EXPECT_EQ(spec->wave_size, 64u);
  EXPECT_EQ(spec->dpc_count, 8u);
  EXPECT_EQ(spec->ap_per_dpc, 13u);
  EXPECT_EQ(spec->peu_per_ap, 4u);
  EXPECT_EQ(spec->total_ap_count(), 104u);
  EXPECT_EQ(spec->total_peu_count(), 416u);
  EXPECT_EQ(spec, ArchRegistry::Get("xcore1000"));
}

TEST(XcoreArchProfileTest, ReservedGenerationsAreRegisteredButUnsupported) {
  const std::pair<const char*, XcoreGeneration> reserved[] = {
      {"xcore1500", XcoreGeneration::Xcore1500},
      {"c600", XcoreGeneration::Xcore1500},
      {"xcore1600", XcoreGeneration::Xcore1600},
      {"c600u", XcoreGeneration::Xcore1600},
      {"xcore2500", XcoreGeneration::Xcore2500},
      {"c700", XcoreGeneration::Xcore2500},
  };
  for (const auto& [name, generation] : reserved) {
    const XcoreArchProfile* profile = FindXcoreArchProfile(name);
    ASSERT_NE(profile, nullptr) << name;
    EXPECT_FALSE(profile->supported) << name;
    EXPECT_EQ(profile->generation, generation) << name;
    EXPECT_FALSE(profile->unsupported_reason.empty()) << name;
    EXPECT_EQ(LoadXcoreArchSpec(name), nullptr) << name;
  }
}

TEST(XcoreArchProfileTest, UnknownNamesAreRejected) {
  EXPECT_EQ(FindXcoreArchProfile("xcore9999"), nullptr);
  EXPECT_EQ(LoadXcoreArchSpec("xcore9999"), nullptr);
}

TEST(XcoreGenerationTest, CanonicalNamesRoundTrip) {
  const XcoreGeneration generations[] = {
      XcoreGeneration::Xcore1000,
      XcoreGeneration::Xcore1500,
      XcoreGeneration::Xcore1600,
      XcoreGeneration::Xcore2500,
  };
  for (const XcoreGeneration generation : generations) {
    XcoreGeneration parsed = XcoreGeneration::Xcore1000;
    ASSERT_TRUE(TryParseXcoreGeneration(ToString(generation), parsed));
    EXPECT_EQ(parsed, generation);
  }
  XcoreGeneration parsed = XcoreGeneration::Xcore1000;
  EXPECT_FALSE(TryParseXcoreGeneration("c500", parsed));
}

}  // namespace
}  // namespace gpu_model
