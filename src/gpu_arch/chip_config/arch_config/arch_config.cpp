#include "gpu_arch/chip_config/arch_config/arch_config.h"

#include <fstream>
#include <sstream>
#include <type_traits>

#include <nlohmann/json.hpp>

#include "gpu_arch/chip_config/arch_registry.h"
#include "gpu_arch/issue_config/issue_config.h"
#include "utils/logging/log_macros.h"

namespace gpu_model {

using json = nlohmann::json;

template <typename T>
static T ValueOr(const json& obj, const std::string& key, T default_val) {
  if (!obj.contains(key)) return default_val;
  if constexpr (std::is_same_v<T, bool>) {
    if (obj[key].is_boolean()) return obj[key].get<T>();
  } else if constexpr (std::is_arithmetic_v<T>) {
    if (obj[key].is_number()) return obj[key].get<T>();
  } else if constexpr (std::is_same_v<T, std::string>) {
    if (obj[key].is_string()) return obj[key].get<T>();
  }
  return default_val;
}

static ArchConfig ParseJson(const json& root) {
  ArchConfig cfg;

  cfg.name = ValueOr(root, "name", std::string(""));
  cfg.wave_size = ValueOr(root, "wave_size", uint32_t(64));

  if (root.contains("topology") && root["topology"].is_object()) {
    const auto& t = root["topology"];
    cfg.dpc_count = ValueOr(t, "dpc_count", uint32_t(0));
    cfg.ap_per_dpc = ValueOr(t, "ap_per_dpc", uint32_t(0));
    cfg.peu_per_ap = ValueOr(t, "peu_per_ap", uint32_t(0));
  }

  if (root.contains("wave_slots") && root["wave_slots"].is_object()) {
    const auto& w = root["wave_slots"];
    cfg.max_resident_waves_per_peu =
        ValueOr(w, "max_resident_waves_per_peu", uint32_t(0));
    cfg.max_issuable_waves_per_peu =
        ValueOr(w, "max_issuable_waves_per_peu", uint32_t(0));
  }

  if (root.contains("registers") && root["registers"].is_object()) {
    const auto& r = root["registers"];
    cfg.vgpr_count_per_peu = ValueOr(r, "vgpr_count_per_peu", uint32_t(256));
    cfg.sgpr_count_per_peu = ValueOr(r, "sgpr_count_per_peu", uint32_t(256));
    cfg.agpr_count_per_peu = ValueOr(r, "agpr_count_per_peu", uint32_t(256));
    cfg.vgpr_alloc_granule =
        ValueOr(r, "vgpr_alloc_granule", uint32_t(8));
    cfg.sgpr_alloc_granule =
        ValueOr(r, "sgpr_alloc_granule", uint32_t(8));
  }

  if (root.contains("memory") && root["memory"].is_object()) {
    const auto& m = root["memory"];
    cfg.shared_memory_per_ap_bytes =
        ValueOr(m, "shared_memory_per_ap_bytes", uint64_t(64ull * 1024ull));
    cfg.private_memory_per_wave_bytes =
        ValueOr(m, "private_memory_per_wave_bytes", uint64_t(4096));
    cfg.shared_mem_per_block =
        ValueOr(m, "shared_mem_per_block", uint64_t(64ull * 1024ull));
    cfg.shared_mem_per_multiprocessor =
        ValueOr(m, "shared_mem_per_multiprocessor", uint64_t(64ull * 1024ull));
    cfg.max_shared_mem_per_multiprocessor =
        ValueOr(m, "max_shared_mem_per_multiprocessor", uint64_t(64ull * 1024ull));
    cfg.barrier_slot_capacity =
        ValueOr(m, "barrier_slot_capacity", uint32_t(0));
    cfg.max_resident_blocks_per_ap =
        ValueOr(m, "max_resident_blocks_per_ap", uint32_t(2));
  }

  if (root.contains("cache") && root["cache"].is_object()) {
    const auto& c = root["cache"];
    cfg.cache_enabled = ValueOr(c, "enabled", false);
    cfg.l1_hit_latency = ValueOr(c, "l1_hit_latency", uint64_t(8));
    cfg.l2_hit_latency = ValueOr(c, "l2_hit_latency", uint64_t(20));
    cfg.dram_latency = ValueOr(c, "dram_latency", uint64_t(40));
    cfg.cache_line_bytes = ValueOr(c, "line_bytes", uint32_t(64));
    cfg.l1_line_capacity = ValueOr(c, "l1_line_capacity", uint32_t(64));
    cfg.l2_line_capacity = ValueOr(c, "l2_line_capacity", uint32_t(256));
  }

  if (root.contains("shared_bank") && root["shared_bank"].is_object()) {
    const auto& b = root["shared_bank"];
    cfg.shared_bank_enabled = ValueOr(b, "enabled", false);
    cfg.shared_bank_count = ValueOr(b, "bank_count", uint32_t(32));
    cfg.shared_bank_width_bytes =
        ValueOr(b, "bank_width_bytes", uint32_t(4));
    cfg.shared_bank_free_lanes =
        ValueOr(b, "free_lanes_per_bank", uint32_t(6));
    cfg.shared_bank_replay_cycles =
        ValueOr(b, "replay_cycles", uint32_t(1));
  }

  if (root.contains("global_access") && root["global_access"].is_object()) {
    const auto& ga = root["global_access"];
    cfg.global_access_enabled = ValueOr(ga, "enabled", false);
    cfg.global_access_line_bytes =
        ValueOr(ga, "line_bytes", uint32_t(128));
    cfg.global_load_base_issue_cycles =
        ValueOr(ga, "load_base_issue_cycles", uint64_t(41));
    cfg.global_load_per_line_issue_cycles =
        ValueOr(ga, "load_per_line_issue_cycles", uint64_t(2));
    cfg.global_shared_bandwidth_bytes_per_cycle =
        ValueOr(ga, "shared_bandwidth_bytes_per_cycle", uint64_t(168));
    cfg.global_store_base_issue_cycles =
        ValueOr(ga, "store_base_issue_cycles", uint64_t(20));
    cfg.global_store_per_line_milli_cycles =
        ValueOr(ga, "store_per_line_milli_cycles", uint64_t(1650));
    cfg.global_store_shared_bandwidth_bytes_per_cycle =
        ValueOr(ga, "store_shared_bandwidth_bytes_per_cycle", uint64_t(84));
  }

  if (root.contains("launch_timing") && root["launch_timing"].is_object()) {
    const auto& lt = root["launch_timing"];
    cfg.kernel_launch_gap_cycles =
        ValueOr(lt, "kernel_launch_gap_cycles", uint64_t(8));
    cfg.kernel_launch_cycles =
        ValueOr(lt, "kernel_launch_cycles", uint64_t(0));
    cfg.block_launch_cycles =
        ValueOr(lt, "block_launch_cycles", uint64_t(0));
    cfg.wave_generation_cycles =
        ValueOr(lt, "wave_generation_cycles", uint64_t(0));
    cfg.wave_dispatch_cycles =
        ValueOr(lt, "wave_dispatch_cycles", uint64_t(0));
    cfg.wave_launch_cycles =
        ValueOr(lt, "wave_launch_cycles", uint64_t(0));
    cfg.warp_switch_cycles =
        ValueOr(lt, "warp_switch_cycles", uint64_t(1));
    cfg.arg_load_cycles =
        ValueOr(lt, "arg_load_cycles", uint64_t(4));
  }

  if (root.contains("issue") && root["issue"].is_object()) {
    const auto& i = root["issue"];
    cfg.default_issue_cycles =
        ValueOr(i, "default_issue_cycles", uint32_t(4));
    cfg.store_latency_multiplier =
        ValueOr(i, "store_latency_multiplier", 2.0f);
    cfg.wave_selection_policy =
        ValueOr(i, "wave_selection_policy", std::string("round_robin"));
  }

  if (root.contains("latency") && root["latency"].is_object()) {
    const auto& l = root["latency"];
    cfg.shared_load_latency = ValueOr(l, "shared_load_latency", uint32_t(4));
    cfg.shared_store_latency = ValueOr(l, "shared_store_latency", uint32_t(4));
    cfg.scalar_load_latency = ValueOr(l, "scalar_load_latency", uint32_t(8));
    cfg.private_load_latency = ValueOr(l, "private_load_latency", uint32_t(4));
    cfg.private_store_latency =
        ValueOr(l, "private_store_latency", uint32_t(4));
  }

  if (root.contains("features") && root["features"].is_object()) {
    const auto& f = root["features"];
    cfg.feature_sync = ValueOr(f, "sync", false);
    cfg.feature_barrier = ValueOr(f, "barrier", false);
    cfg.feature_mma = ValueOr(f, "mma", false);
    cfg.feature_l1_cache = ValueOr(f, "l1_cache", false);
    cfg.feature_l2_cache = ValueOr(f, "l2_cache", false);
  }

  if (root.contains("issue_limits") && root["issue_limits"].is_object()) {
    const auto& il = root["issue_limits"];
    cfg.issue_limit_branch = ValueOr(il, "branch", uint32_t(1));
    cfg.issue_limit_scalar_alu_or_memory =
        ValueOr(il, "scalar_alu_or_memory", uint32_t(1));
    cfg.issue_limit_vector_alu = ValueOr(il, "vector_alu", uint32_t(1));
    cfg.issue_limit_vector_memory = ValueOr(il, "vector_memory", uint32_t(1));
    cfg.issue_limit_local_data_share =
        ValueOr(il, "local_data_share", uint32_t(1));
    cfg.issue_limit_global_data_share_or_export =
        ValueOr(il, "global_data_share_or_export", uint32_t(1));
    cfg.issue_limit_special = ValueOr(il, "special", uint32_t(1));
  }

  if (root.contains("cycle_resources") && root["cycle_resources"].is_object()) {
    const auto& cr = root["cycle_resources"];
    cfg.resident_wave_slots_per_peu =
        ValueOr(cr, "resident_wave_slots_per_peu", uint32_t(8));
    cfg.resident_block_limit_per_ap =
        ValueOr(cr, "resident_block_limit_per_ap", uint32_t(2));
    cfg.barrier_slots_per_ap =
        ValueOr(cr, "barrier_slots_per_ap", uint32_t(16));
  }

  if (root.contains("type_to_group") && root["type_to_group"].is_object()) {
    const auto& tg = root["type_to_group"];
    cfg.type_to_group_branch = ValueOr(tg, "branch", uint32_t(1));
    cfg.type_to_group_scalar_alu_or_memory =
        ValueOr(tg, "scalar_alu_or_memory", uint32_t(2));
    cfg.type_to_group_vector_alu = ValueOr(tg, "vector_alu", uint32_t(3));
    cfg.type_to_group_vector_memory =
        ValueOr(tg, "vector_memory", uint32_t(4));
    cfg.type_to_group_local_data_share =
        ValueOr(tg, "local_data_share", uint32_t(5));
    cfg.type_to_group_global_data_share_or_export =
        ValueOr(tg, "global_data_share_or_export", uint32_t(6));
    cfg.type_to_group_special = ValueOr(tg, "special", uint32_t(6));
  }

  return cfg;
}

std::shared_ptr<const GpuArchSpec> BuildGpuArchSpec(const ArchConfig& cfg) {
  auto spec = std::make_shared<GpuArchSpec>();
  spec->name = cfg.name;
  spec->wave_size = cfg.wave_size;
  spec->dpc_count = cfg.dpc_count;
  spec->ap_per_dpc = cfg.ap_per_dpc;
  spec->peu_per_ap = cfg.peu_per_ap;
  spec->max_resident_waves_per_peu = cfg.max_resident_waves_per_peu;
  spec->max_issuable_waves_per_peu = cfg.max_issuable_waves_per_peu;
  spec->max_resident_blocks_per_ap = cfg.max_resident_blocks_per_ap;
  spec->vgpr_count_per_peu = cfg.vgpr_count_per_peu;
  spec->sgpr_count_per_peu = cfg.sgpr_count_per_peu;
  spec->agpr_count_per_peu = cfg.agpr_count_per_peu;
  spec->vgpr_alloc_granule = cfg.vgpr_alloc_granule;
  spec->sgpr_alloc_granule = cfg.sgpr_alloc_granule;
  spec->shared_memory_per_ap_bytes = cfg.shared_memory_per_ap_bytes;
  spec->private_memory_per_wave_bytes = cfg.private_memory_per_wave_bytes;
  spec->shared_mem_per_block = cfg.shared_mem_per_block;
  spec->shared_mem_per_multiprocessor = cfg.shared_mem_per_multiprocessor;
  spec->max_shared_mem_per_multiprocessor = cfg.max_shared_mem_per_multiprocessor;
  spec->barrier_slot_capacity = cfg.barrier_slot_capacity;
  spec->store_latency_multiplier = cfg.store_latency_multiplier;
  spec->shared_load_latency = cfg.shared_load_latency;
  spec->shared_store_latency = cfg.shared_store_latency;
  spec->scalar_load_latency = cfg.scalar_load_latency;
  spec->private_load_latency = cfg.private_load_latency;
  spec->private_store_latency = cfg.private_store_latency;
  spec->default_issue_cycles = cfg.default_issue_cycles;

  spec->cache_model.enabled = cfg.cache_enabled;
  spec->cache_model.l1_hit_latency = cfg.l1_hit_latency;
  spec->cache_model.l2_hit_latency = cfg.l2_hit_latency;
  spec->cache_model.dram_latency = cfg.dram_latency;
  spec->cache_model.line_bytes = cfg.cache_line_bytes;
  spec->cache_model.l1_line_capacity = cfg.l1_line_capacity;
  spec->cache_model.l2_line_capacity = cfg.l2_line_capacity;

  spec->shared_bank_model.enabled = cfg.shared_bank_enabled;
  spec->shared_bank_model.bank_count = cfg.shared_bank_count;
  spec->shared_bank_model.bank_width_bytes = cfg.shared_bank_width_bytes;
  spec->shared_bank_model.free_lanes_per_bank = cfg.shared_bank_free_lanes;
  spec->shared_bank_model.replay_cycles = cfg.shared_bank_replay_cycles;
  spec->global_access_model.enabled = cfg.global_access_enabled;
  spec->global_access_model.line_bytes = cfg.global_access_line_bytes;
  spec->global_access_model.load_base_issue_cycles =
      cfg.global_load_base_issue_cycles;
  spec->global_access_model.load_per_line_issue_cycles =
      cfg.global_load_per_line_issue_cycles;
  spec->global_access_model.shared_bandwidth_bytes_per_cycle =
      cfg.global_shared_bandwidth_bytes_per_cycle;
  spec->global_access_model.store_base_issue_cycles =
      cfg.global_store_base_issue_cycles;
  spec->global_access_model.store_per_line_milli_cycles =
      cfg.global_store_per_line_milli_cycles;
  spec->global_access_model.store_shared_bandwidth_bytes_per_cycle =
      cfg.global_store_shared_bandwidth_bytes_per_cycle;

  spec->launch_timing.kernel_launch_gap_cycles = cfg.kernel_launch_gap_cycles;
  spec->launch_timing.kernel_launch_cycles = cfg.kernel_launch_cycles;
  spec->launch_timing.block_launch_cycles = cfg.block_launch_cycles;
  spec->launch_timing.wave_generation_cycles = cfg.wave_generation_cycles;
  spec->launch_timing.wave_dispatch_cycles = cfg.wave_dispatch_cycles;
  spec->launch_timing.wave_launch_cycles = cfg.wave_launch_cycles;
  spec->launch_timing.warp_switch_cycles = cfg.warp_switch_cycles;
  spec->launch_timing.arg_load_cycles = cfg.arg_load_cycles;

  spec->features.sync = cfg.feature_sync;
  spec->features.barrier = cfg.feature_barrier;
  spec->features.mma = cfg.feature_mma;
  spec->features.l1_cache = cfg.feature_l1_cache;
  spec->features.l2_cache = cfg.feature_l2_cache;

  spec->cycle_resources.resident_wave_slots_per_peu =
      cfg.resident_wave_slots_per_peu;
  spec->cycle_resources.resident_block_limit_per_ap =
      cfg.resident_block_limit_per_ap;
  spec->cycle_resources.barrier_slots_per_ap = cfg.barrier_slots_per_ap;

  auto& limits = spec->cycle_resources.issue_limits;
  limits.branch = cfg.issue_limit_branch;
  limits.scalar_alu_or_memory = cfg.issue_limit_scalar_alu_or_memory;
  limits.vector_alu = cfg.issue_limit_vector_alu;
  limits.vector_memory = cfg.issue_limit_vector_memory;
  limits.local_data_share = cfg.issue_limit_local_data_share;
  limits.global_data_share_or_export = cfg.issue_limit_global_data_share_or_export;
  limits.special = cfg.issue_limit_special;

  spec->cycle_resources.issue_policy =
      ArchitecturalIssuePolicyFromLimits(limits);
  spec->cycle_resources.issue_policy.type_to_group[0] =
      static_cast<uint8_t>(cfg.type_to_group_branch);
  spec->cycle_resources.issue_policy.type_to_group[1] =
      static_cast<uint8_t>(cfg.type_to_group_scalar_alu_or_memory);
  spec->cycle_resources.issue_policy.type_to_group[2] =
      static_cast<uint8_t>(cfg.type_to_group_vector_alu);
  spec->cycle_resources.issue_policy.type_to_group[3] =
      static_cast<uint8_t>(cfg.type_to_group_vector_memory);
  spec->cycle_resources.issue_policy.type_to_group[4] =
      static_cast<uint8_t>(cfg.type_to_group_local_data_share);
  spec->cycle_resources.issue_policy.type_to_group[5] =
      static_cast<uint8_t>(cfg.type_to_group_global_data_share_or_export);
  spec->cycle_resources.issue_policy.type_to_group[6] =
      static_cast<uint8_t>(cfg.type_to_group_special);

  if (cfg.wave_selection_policy == "oldest_first") {
    spec->cycle_resources.eligible_wave_selection_policy =
        EligibleWaveSelectionPolicy::OldestFirst;
  } else if (cfg.wave_selection_policy == "round_robin") {
    spec->cycle_resources.eligible_wave_selection_policy =
        EligibleWaveSelectionPolicy::RoundRobin;
  } else {
    GPU_MODEL_LOG_WARNING("config",
        "unrecognized wave_selection_policy=\"%s\", defaulting to RoundRobin",
        cfg.wave_selection_policy.c_str());
    spec->cycle_resources.eligible_wave_selection_policy =
        EligibleWaveSelectionPolicy::RoundRobin;
  }

  return spec;
}

std::shared_ptr<const GpuArchSpec> LoadArchConfig(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) return nullptr;
  std::stringstream buf;
  buf << ifs.rdbuf();
  return LoadArchConfigFromString(buf.str());
}

std::shared_ptr<const GpuArchSpec> LoadArchConfigFromString(
    const std::string& json_str) {
  json root = json::parse(json_str, nullptr, false);
  if (root.is_discarded()) return nullptr;
  ArchConfig cfg = ParseJson(root);
  return BuildGpuArchSpec(cfg);
}

void RegisterArchConfig(const std::string& name,
                        std::shared_ptr<const GpuArchSpec> spec) {
  ArchRegistry::Register(name, std::move(spec));
}

}  // namespace gpu_model
