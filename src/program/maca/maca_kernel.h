#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace gpu_model {

/// One kernel argument described by the MACA .macahca_kernel metadata.
///
/// Hidden arguments (param_pass starting with "hidden_") are filled by the
/// runtime; only the leading visible arguments are supplied by the caller.
struct MacaKernelArg {
  std::string name;
  uint32_t offset_bytes = 0;
  uint32_t size_bytes = 0;
  std::string param_pass;

  bool IsVisible() const { return !param_pass.starts_with("hidden_"); }
};

/// Decoded mxc_compute_program_resource1_t (see mxc.h).
struct MacaComputeProgramResource1 {
  uint32_t mtreg_alloc_granules = 0;  ///< bits[6:0], 8 MTRegs per granule
  uint32_t streg_alloc_granules = 0;  ///< bits[10:7], 16 STRegs per granule
  uint32_t priority = 0;              ///< bits[12:11]
  uint32_t float_mode = 0;            ///< bits[20:13]
  bool privilege = false;             ///< bit[21]
  bool debug_mode = false;            ///< bit[22]
  bool ieee_mode = false;             ///< bit[23], must be 1
  bool bulky_mode = false;            ///< bit[24], must be 0
  bool fp16_overflow_mode = false;    ///< bit[26]
};

/// Decoded mxc_compute_program_resource2_t (see mxc.h / mql_packet.hpp).
struct MacaComputeProgramResource2 {
  bool private_segment_on = false;          ///< bit[0]
  uint32_t user_streg_count = 0;            ///< bits[5:1]
  bool trap_handler_on = false;             ///< bit[6]
  bool streg_block_id_x_on = false;         ///< bit[7] (wgid_x_en)
  bool streg_block_id_y_on = false;         ///< bit[8] (wgid_y_en)
  bool streg_block_id_z_on = false;         ///< bit[9] (wgid_z_en)
  bool streg_block_info_on = false;         ///< bit[10] (wg_info_en)
  uint32_t enable_mtreg_id = 0;             ///< bits[12:11] (mtreg_thread_id_en)
  bool exception_address_watch_on = false;  ///< bit[13]
  bool exception_out_of_range_on = false;   ///< bit[14]
  uint32_t bsm_size_granules = 0;           ///< bits[23:15] (wsm_size), 512 B/granule
  bool exception_invalid_on = false;        ///< bit[24]
  bool exception_input_denormal_on = false; ///< bit[25]
  bool exception_float_div0_on = false;     ///< bit[26]
  bool exception_overflow_on = false;       ///< bit[27]
  bool exception_underflow_on = false;      ///< bit[28]
  bool exception_inexact_on = false;        ///< bit[29]
  bool exception_int_div0_on = false;       ///< bit[30]

  /// Rounded block-shared allocation from mxcc, in bytes. Six C500 kernels
  /// (256/512/1024/1088 B static shared) confirm a 512 B granule.
  uint32_t bsm_size_bytes() const { return bsm_size_granules * 512u; }
};

/// Decoded EnableSetupOfStregs (kernel_object_t +0x38 in mql_packet.hpp).
///
/// Enabled pointer setups are written to STRegs in this bit order, one
/// register pair per pointer: dispatch_ptr -> s0:s1, kernarg_segment_ptr ->
/// s2:s3 when both are on; a lone kernarg setup lands in s0:s1.
struct MacaEnableSetupOfStregs {
  bool private_segment_buffer = false;  ///< bit[0]
  bool dispatch_ptr = false;            ///< bit[1]
  bool queue_ptr = false;               ///< bit[2]
  bool kernarg_segment_ptr = false;     ///< bit[3]
  bool dispatch_id = false;             ///< bit[4]
  bool flat_private_init = false;       ///< bit[5]
  bool private_segment_size = false;    ///< bit[6]
  bool unordered_dispatch = false;      ///< bit[7]
  bool grid_dim = false;                ///< bit[8]
  bool block_dim = false;               ///< bit[9]
};

/// Decoded CompResourceLimits (kernel_object_t +0x3c).
struct MacaCompResourceLimits {
  uint32_t waves_per_dpc_limit = 0;  ///< bits[9:0]
  uint32_t workgroups_per_ap = 0;    ///< bits[14:10]
};

/// The `elf64-metaxgpu` `.kd` kernel descriptor (64 bytes).
///
/// The descriptor is the mql_packet.hpp `kernel_object_t` and lives in
/// `.rodata` next to the kernel text; the linker symbol carrying it is named
/// by `.kd_symbol` in the MetaX note.
struct MacaKernelDescriptor {
  bool present = false;
  /// Entry offset relative to the descriptor address (u32 at offset 0x10).
  uint32_t entry_offset_bytes = 0;
  uint32_t raw_resource1 = 0;
  uint32_t raw_resource2 = 0;
  uint32_t raw_enable_setup_of_stregs = 0;
  uint32_t raw_resource_limits = 0;
  MacaComputeProgramResource1 resource1;
  MacaComputeProgramResource2 resource2;
  MacaEnableSetupOfStregs enable_setup;
  MacaCompResourceLimits resource_limits;
};

/// Launch/resource metadata attached to an mc device kernel.
struct MacaKernelMetadata {
  uint32_t max_block_size = 0;
  uint32_t kernarg_size_bytes = 0;
  uint32_t kernarg_align_bytes = 0;
  uint32_t mtreg_count = 0;
  uint32_t streg_count = 0;
  uint32_t shared_memory_bytes = 0;
  uint32_t private_memory_bytes = 0;
  uint32_t version_major = 0;  ///< macahca.version[0]
  uint32_t version_minor = 0;  ///< macahca.version[1]
  uint32_t dcompcapab = 0;
  std::string kd_symbol;
  std::vector<MacaKernelArg> args;

  /// Number of leading arguments the caller has to provide.
  size_t VisibleArgCount() const {
    size_t count = 0;
    while (count < args.size() && args[count].IsVisible()) {
      ++count;
    }
    return count;
  }
};

/// A loaded mc device kernel: native text plus metadata and .kd descriptor.
struct MacaKernel {
  std::string name;
  std::vector<std::byte> text;
  MacaKernelMetadata metadata;
  MacaKernelDescriptor descriptor;
  /// ELF virtual address of the kernel entry (symbol st_value).
  uint64_t text_address = 0;
  /// Model global address the text is mapped at (text_address + image base);
  /// get_pc returns addresses in this coordinate space.
  uint64_t code_address = 0;
  /// Whole module .text. Device functions are reached with get_pc/set_pc and
  /// may live outside the kernel symbol's text slice, so launches execute in
  /// this coordinate space when it is available.
  std::vector<std::byte> module_text;
  /// ELF virtual address of module_text[0].
  uint64_t module_text_address = 0;
  /// Model global address of module_text[0] (module_text_address + base).
  uint64_t module_code_address = 0;
  /// Kernel entry offset within module_text.
  uint64_t entry_offset = 0;
  /// True when the kernel's code contains get_pc/set_pc call sites; only
  /// these kernels need the module-wide text at launch.
  bool uses_device_calls = false;
};

/// One loadable section of a device image. Empty bytes mean zero-fill (.bss).
struct MacaImageSegment {
  uint64_t address = 0;
  uint64_t size = 0;
  std::vector<std::byte> bytes;
};

/// A defined data symbol of a device image (device globals, managed slots).
struct MacaImageSymbol {
  std::string name;
  uint64_t address = 0;
  uint64_t size = 0;
};

/// An 8-byte data relocation in the device image. Device code reaches globals
/// (including __constant__/__managed__ objects) through PC-relative GOT slots;
/// those slots must be rebased when the image is mapped into model memory.
struct MacaImageRelocation {
  /// ELF virtual address of the relocated 8-byte slot.
  uint64_t offset = 0;
  /// Link-time value of the referenced symbol (0 for RELATIVE relocations).
  uint64_t symbol_value = 0;
  int64_t addend = 0;
  /// True for R_X86_64_RELATIVE (value = base + addend); otherwise the value
  /// is base + symbol_value + addend (R_X86_64_64).
  bool relative = false;
};

/// A parsed device image plus its layout after mapping into model memory.
struct MacaDeviceImage {
  /// Model global address of ELF virtual address 0.
  uint64_t base = 0;
  std::vector<MacaKernel> kernels;
  std::vector<MacaImageSegment> segments;
  std::vector<MacaImageSymbol> symbols;
  std::vector<MacaImageRelocation> relocations;
};

}  // namespace gpu_model
