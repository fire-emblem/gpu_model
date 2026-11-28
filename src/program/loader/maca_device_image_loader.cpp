#include "program/loader/maca_device_image_loader.h"

#include <elf.h>

#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <variant>

namespace gpu_model {

namespace {

struct MsgValue {
  using Map = std::map<std::string, MsgValue>;
  using Array = std::vector<MsgValue>;
  std::variant<std::nullptr_t, bool, int64_t, uint64_t, std::string, Array, Map>
      value;

  bool IsMap() const { return std::holds_alternative<Map>(value); }
  bool IsArray() const { return std::holds_alternative<Array>(value); }
  const Map& AsMap() const { return std::get<Map>(value); }
  const Array& AsArray() const { return std::get<Array>(value); }

  const MsgValue* Find(std::string_view key) const {
    if (!IsMap()) {
      return nullptr;
    }
    const auto& map = AsMap();
    const auto it = map.find(std::string(key));
    return it == map.end() ? nullptr : &it->second;
  }

  std::string AsString() const {
    if (std::holds_alternative<std::string>(value)) {
      return std::get<std::string>(value);
    }
    return {};
  }

  uint64_t AsU64() const {
    if (std::holds_alternative<uint64_t>(value)) {
      return std::get<uint64_t>(value);
    }
    if (std::holds_alternative<int64_t>(value)) {
      return static_cast<uint64_t>(std::get<int64_t>(value));
    }
    return 0;
  }
};

class MsgpackReader {
 public:
  explicit MsgpackReader(std::span<const std::byte> bytes) : bytes_(bytes) {}

  MsgValue Read() {
    const uint8_t marker = ReadU8();
    if (marker <= 0x7f) {
      return MakeU64(marker);
    }
    if (marker >= 0xe0) {
      return MakeI64(static_cast<int8_t>(marker));
    }
    if ((marker & 0xe0) == 0xa0) {
      return MakeString(marker & 0x1f);
    }
    if ((marker & 0xf0) == 0x90) {
      return MakeArray(marker & 0x0f);
    }
    if ((marker & 0xf0) == 0x80) {
      return MakeMap(marker & 0x0f);
    }
    switch (marker) {
      case 0xc0:
        return MsgValue{nullptr};
      case 0xc2:
        return MsgValue{false};
      case 0xc3:
        return MsgValue{true};
      case 0xcc:
        return MakeU64(ReadU8());
      case 0xcd:
        return MakeU64(ReadU16());
      case 0xce:
        return MakeU64(ReadU32());
      case 0xcf:
        return MakeU64(ReadU64());
      case 0xd0:
        return MakeI64(static_cast<int8_t>(ReadU8()));
      case 0xd1:
        return MakeI64(static_cast<int16_t>(ReadU16()));
      case 0xd2:
        return MakeI64(static_cast<int32_t>(ReadU32()));
      case 0xd3:
        return MakeI64(static_cast<int64_t>(ReadU64()));
      case 0xd9:
        return MakeString(ReadU8());
      case 0xda:
        return MakeString(ReadU16());
      case 0xdb:
        return MakeString(ReadU32());
      case 0xdc:
        return MakeArray(ReadU16());
      case 0xdd:
        return MakeArray(ReadU32());
      case 0xde:
        return MakeMap(ReadU16());
      case 0xdf:
        return MakeMap(ReadU32());
      default:
        throw std::runtime_error("unsupported MessagePack marker in MetaX metadata");
    }
  }

  bool AtEnd() const { return offset_ >= bytes_.size(); }

 private:
  MsgValue MakeU64(uint64_t value) const { return MsgValue{value}; }
  MsgValue MakeI64(int64_t value) const { return MsgValue{value}; }
  MsgValue MakeString(uint32_t size) {
    const auto* data = ReadBytes(size);
    return MsgValue{std::string(reinterpret_cast<const char*>(data), size)};
  }
  MsgValue MakeArray(uint32_t size) {
    MsgValue::Array array;
    array.reserve(size);
    for (uint32_t i = 0; i < size; ++i) {
      array.push_back(Read());
    }
    return MsgValue{std::move(array)};
  }
  MsgValue MakeMap(uint32_t size) {
    MsgValue::Map map;
    for (uint32_t i = 0; i < size; ++i) {
      const MsgValue key = Read();
      map.emplace(key.AsString(), Read());
    }
    return MsgValue{std::move(map)};
  }

  uint8_t ReadU8() {
    const auto* data = ReadBytes(1);
    return static_cast<uint8_t>(*data);
  }
  uint16_t ReadU16() {
    const auto* data = ReadBytes(2);
    uint16_t value = 0;
    std::memcpy(&value, data, sizeof(value));
    return __builtin_bswap16(value);
  }
  uint32_t ReadU32() {
    const auto* data = ReadBytes(4);
    uint32_t value = 0;
    std::memcpy(&value, data, sizeof(value));
    return __builtin_bswap32(value);
  }
  uint64_t ReadU64() {
    const auto* data = ReadBytes(8);
    uint64_t value = 0;
    std::memcpy(&value, data, sizeof(value));
    return __builtin_bswap64(value);
  }
  const std::byte* ReadBytes(size_t size) {
    if (offset_ + size > bytes_.size()) {
      throw std::runtime_error("truncated MessagePack metadata");
    }
    const std::byte* data = bytes_.data() + offset_;
    offset_ += size;
    return data;
  }

  std::span<const std::byte> bytes_;
  size_t offset_ = 0;
};

std::vector<std::byte> ReadFile(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input.good()) {
    throw std::runtime_error("cannot open device image: " + path.string());
  }
  const std::vector<char> chars((std::istreambuf_iterator<char>(input)),
                                std::istreambuf_iterator<char>());
  std::vector<std::byte> bytes(chars.size());
  if (!chars.empty()) {
    std::memcpy(bytes.data(), chars.data(), chars.size());
  }
  return bytes;
}

std::string SectionName(std::span<const std::byte> bytes,
                        const Elf64_Shdr& section_header,
                        const Elf64_Shdr& shstr_header) {
  if (shstr_header.sh_offset + section_header.sh_name >= bytes.size()) {
    return {};
  }
  const char* name = reinterpret_cast<const char*>(bytes.data() +
                                                   shstr_header.sh_offset +
                                                   section_header.sh_name);
  const size_t max_size = bytes.size() - shstr_header.sh_offset -
                          section_header.sh_name;
  return std::string(name, strnlen(name, max_size));
}

struct ParsedElf {
  const Elf64_Shdr* text = nullptr;
  const Elf64_Shdr* note = nullptr;
  std::vector<Elf64_Shdr> sections;
  std::vector<std::string> section_names;
  std::vector<Elf64_Sym> symbols;
  std::string symtab_strings;
  std::span<const std::byte> bytes;
};

ParsedElf ParseElf(std::span<const std::byte> bytes) {
  if (bytes.size() < sizeof(Elf64_Ehdr)) {
    throw std::runtime_error("device image is too small for ELF header");
  }
  Elf64_Ehdr header{};
  std::memcpy(&header, bytes.data(), sizeof(header));
  if (std::memcmp(header.e_ident, ELFMAG, SELFMAG) != 0 ||
      header.e_ident[EI_CLASS] != ELFCLASS64 ||
      header.e_ident[EI_DATA] != ELFDATA2LSB) {
    throw std::runtime_error("device image is not a little-endian ELF64 file");
  }
  if (header.e_shoff + static_cast<uint64_t>(header.e_shnum) * sizeof(Elf64_Shdr) >
      bytes.size()) {
    throw std::runtime_error("device image section table is out of range");
  }
  ParsedElf parsed;
  parsed.bytes = bytes;
  parsed.sections.resize(header.e_shnum);
  std::memcpy(parsed.sections.data(),
              bytes.data() + header.e_shoff,
              header.e_shnum * sizeof(Elf64_Shdr));
  if (header.e_shstrndx >= parsed.sections.size()) {
    throw std::runtime_error("device image has no section-name table");
  }
  const Elf64_Shdr& shstr = parsed.sections[header.e_shstrndx];
  parsed.section_names.reserve(parsed.sections.size());
  for (const Elf64_Shdr& section : parsed.sections) {
    parsed.section_names.push_back(SectionName(bytes, section, shstr));
  }
  for (size_t index = 0; index < parsed.sections.size(); ++index) {
    const std::string& name = parsed.section_names[index];
    if (name == ".text") {
      parsed.text = &parsed.sections[index];
    } else if (name == ".note") {
      parsed.note = &parsed.sections[index];
    }
  }
  if (parsed.text == nullptr) {
    throw std::runtime_error("device image has no .text section");
  }
  for (const Elf64_Shdr& section : parsed.sections) {
    if (section.sh_type != SHT_SYMTAB && section.sh_type != SHT_DYNSYM) {
      continue;
    }
    if (section.sh_offset + section.sh_size > bytes.size() ||
        section.sh_link >= parsed.sections.size()) {
      continue;
    }
    const Elf64_Shdr& str_section = parsed.sections[section.sh_link];
    if (str_section.sh_offset + str_section.sh_size > bytes.size()) {
      continue;
    }
    const size_t count = section.sh_size / sizeof(Elf64_Sym);
    const auto* symbols =
        reinterpret_cast<const Elf64_Sym*>(bytes.data() + section.sh_offset);
    parsed.symbols.assign(symbols, symbols + count);
    parsed.symtab_strings.assign(
        reinterpret_cast<const char*>(bytes.data() + str_section.sh_offset),
        str_section.sh_size);
    break;
  }
  return parsed;
}

std::optional<MsgValue> ParseMetaNote(std::span<const std::byte> note_bytes) {
  size_t offset = 0;
  while (offset + sizeof(Elf64_Nhdr) <= note_bytes.size()) {
    Elf64_Nhdr header{};
    std::memcpy(&header, note_bytes.data() + offset, sizeof(header));
    offset += sizeof(header);
    const size_t name_size = (header.n_namesz + 3u) & ~3u;
    const size_t desc_size = (header.n_descsz + 3u) & ~3u;
    if (offset + name_size + desc_size > note_bytes.size()) {
      break;
    }
    const std::string name(
        reinterpret_cast<const char*>(note_bytes.data() + offset),
        header.n_namesz == 0 ? 0 : header.n_namesz - 1);
    offset += name_size;
    const std::span<const std::byte> desc = note_bytes.subspan(offset, header.n_descsz);
    offset += desc_size;
    if (name != "MetaX" || desc.empty() ||
        desc[0] != static_cast<std::byte>(0x82)) {
      continue;
    }
    MsgpackReader reader(desc);
    return reader.Read();
  }
  return std::nullopt;
}

MacaKernelMetadata MetadataFromValue(const MsgValue& map) {
  MacaKernelMetadata metadata;
  auto u32 = [&](std::string_view key) -> uint32_t {
    const MsgValue* value = map.Find(key);
    return value == nullptr ? 0 : static_cast<uint32_t>(value->AsU64());
  };
  metadata.max_block_size = u32(".max_block_size");
  metadata.kernarg_size_bytes = u32(".kernarg_size_bytes");
  metadata.kernarg_align_bytes = u32(".kernarg_align_bytes");
  metadata.mtreg_count = u32(".mtreg_count");
  metadata.streg_count = u32(".streg_count");
  metadata.shared_memory_bytes = u32(".share_memory_size");
  metadata.private_memory_bytes = u32(".private_memory_size");
  metadata.dcompcapab = u32(".dcompcapab");
  if (const MsgValue* kd_symbol = map.Find(".kd_symbol")) {
    metadata.kd_symbol = kd_symbol->AsString();
  }
  const MsgValue* args = map.Find(".args");
  if (args != nullptr && args->IsArray()) {
    for (const MsgValue& arg : args->AsArray()) {
      MacaKernelArg parsed;
      if (const MsgValue* name = arg.Find(".arg_name")) {
        parsed.name = name->AsString();
      }
      if (const MsgValue* offset = arg.Find(".arg_offset_bytes")) {
        parsed.offset_bytes = static_cast<uint32_t>(offset->AsU64());
      }
      if (const MsgValue* size = arg.Find(".arg_size_bytes")) {
        parsed.size_bytes = static_cast<uint32_t>(size->AsU64());
      }
      if (const MsgValue* pass = arg.Find(".arg_param_pass")) {
        parsed.param_pass = pass->AsString();
      }
      metadata.args.push_back(std::move(parsed));
    }
  }
  return metadata;
}

/// Reads a little-endian u32 from the descriptor image.
uint32_t DescriptorU32(std::span<const std::byte> bytes, size_t offset) {
  if (offset + sizeof(uint32_t) > bytes.size()) {
    return 0;
  }
  uint32_t value = 0;
  std::memcpy(&value, bytes.data() + offset, sizeof(value));
  return value;
}

MacaComputeProgramResource1 DecodeResource1(uint32_t raw) {
  MacaComputeProgramResource1 resource;
  resource.mtreg_alloc_granules = raw & 0x7fu;
  resource.streg_alloc_granules = (raw >> 7u) & 0xfu;
  resource.priority = (raw >> 11u) & 0x3u;
  resource.float_mode = (raw >> 13u) & 0xffu;
  resource.privilege = ((raw >> 21u) & 1u) != 0;
  resource.debug_mode = ((raw >> 22u) & 1u) != 0;
  resource.ieee_mode = ((raw >> 23u) & 1u) != 0;
  resource.bulky_mode = ((raw >> 24u) & 1u) != 0;
  resource.fp16_overflow_mode = ((raw >> 26u) & 1u) != 0;
  return resource;
}

MacaComputeProgramResource2 DecodeResource2(uint32_t raw) {
  MacaComputeProgramResource2 resource;
  resource.private_segment_on = (raw & 1u) != 0;
  resource.user_streg_count = (raw >> 1u) & 0x1fu;
  resource.trap_handler_on = ((raw >> 6u) & 1u) != 0;
  resource.streg_block_id_x_on = ((raw >> 7u) & 1u) != 0;
  resource.streg_block_id_y_on = ((raw >> 8u) & 1u) != 0;
  resource.streg_block_id_z_on = ((raw >> 9u) & 1u) != 0;
  resource.streg_block_info_on = ((raw >> 10u) & 1u) != 0;
  resource.enable_mtreg_id = (raw >> 11u) & 0x3u;
  resource.exception_address_watch_on = ((raw >> 13u) & 1u) != 0;
  resource.exception_out_of_range_on = ((raw >> 14u) & 1u) != 0;
  resource.bsm_size_granules = (raw >> 15u) & 0x1ffu;
  resource.exception_invalid_on = ((raw >> 24u) & 1u) != 0;
  resource.exception_input_denormal_on = ((raw >> 25u) & 1u) != 0;
  resource.exception_float_div0_on = ((raw >> 26u) & 1u) != 0;
  resource.exception_overflow_on = ((raw >> 27u) & 1u) != 0;
  resource.exception_underflow_on = ((raw >> 28u) & 1u) != 0;
  resource.exception_inexact_on = ((raw >> 29u) & 1u) != 0;
  resource.exception_int_div0_on = ((raw >> 30u) & 1u) != 0;
  return resource;
}

MacaEnableSetupOfStregs DecodeEnableSetup(uint32_t raw) {
  MacaEnableSetupOfStregs setup;
  setup.private_segment_buffer = (raw & (1u << 0)) != 0;
  setup.dispatch_ptr = (raw & (1u << 1)) != 0;
  setup.queue_ptr = (raw & (1u << 2)) != 0;
  setup.kernarg_segment_ptr = (raw & (1u << 3)) != 0;
  setup.dispatch_id = (raw & (1u << 4)) != 0;
  setup.flat_private_init = (raw & (1u << 5)) != 0;
  setup.private_segment_size = (raw & (1u << 6)) != 0;
  setup.unordered_dispatch = (raw & (1u << 7)) != 0;
  setup.grid_dim = (raw & (1u << 8)) != 0;
  setup.block_dim = (raw & (1u << 9)) != 0;
  return setup;
}

MacaCompResourceLimits DecodeResourceLimits(uint32_t raw) {
  MacaCompResourceLimits limits;
  limits.waves_per_dpc_limit = raw & 0x3ffu;
  limits.workgroups_per_ap = (raw >> 10u) & 0x1fu;
  return limits;
}

MacaKernelDescriptor DecodeKernelDescriptor(std::span<const std::byte> bytes) {
  MacaKernelDescriptor descriptor;
  descriptor.present = true;
  descriptor.entry_offset_bytes = DescriptorU32(bytes, 0x10);
  descriptor.raw_resource1 = DescriptorU32(bytes, 0x30);
  descriptor.raw_resource2 = DescriptorU32(bytes, 0x34);
  descriptor.raw_enable_setup_of_stregs = DescriptorU32(bytes, 0x38);
  descriptor.raw_resource_limits = DescriptorU32(bytes, 0x3c);
  descriptor.resource1 = DecodeResource1(descriptor.raw_resource1);
  descriptor.resource2 = DecodeResource2(descriptor.raw_resource2);
  descriptor.enable_setup = DecodeEnableSetup(descriptor.raw_enable_setup_of_stregs);
  descriptor.resource_limits = DecodeResourceLimits(descriptor.raw_resource_limits);
  return descriptor;
}

const Elf64_Sym* FindSymbol(const ParsedElf& elf, std::string_view name,
                            uint8_t type) {
  for (const Elf64_Sym& symbol : elf.symbols) {
    if (ELF64_ST_TYPE(symbol.st_info) != type ||
        symbol.st_name >= elf.symtab_strings.size()) {
      continue;
    }
    const char* symbol_name = elf.symtab_strings.data() + symbol.st_name;
    if (name == symbol_name) {
      return &symbol;
    }
  }
  return nullptr;
}

std::optional<std::vector<std::byte>> ReadSymbolBytes(const ParsedElf& elf,
                                                      const Elf64_Sym& symbol) {
  if (symbol.st_size == 0 || symbol.st_shndx >= elf.sections.size()) {
    return std::nullopt;
  }
  const Elf64_Shdr& section = elf.sections[symbol.st_shndx];
  if (section.sh_type == SHT_NULL || section.sh_type == SHT_NOBITS ||
      symbol.st_value < section.sh_addr) {
    return std::nullopt;
  }
  const uint64_t offset = section.sh_offset + (symbol.st_value - section.sh_addr);
  if (offset + symbol.st_size > elf.bytes.size()) {
    return std::nullopt;
  }
  const auto* begin = reinterpret_cast<const std::byte*>(elf.bytes.data() + offset);
  return std::vector<std::byte>(begin, begin + symbol.st_size);
}

constexpr std::string_view kOffloadBundleMagic = "__CLANG_OFFLOAD_BUNDLE__";

/// Returns the map500 device ELF inside a Clang offload bundle, or an empty
/// span when the input is not a bundle.
std::span<const std::byte> ExtractOffloadBundleEntry(
    std::span<const std::byte> bytes) {
  if (bytes.size() < 32 ||
      std::memcmp(bytes.data(), kOffloadBundleMagic.data(),
                  kOffloadBundleMagic.size()) != 0) {
    return {};
  }
  uint64_t count = 0;
  std::memcpy(&count, bytes.data() + 24, sizeof(count));
  size_t offset = 32;
  for (uint64_t index = 0; index < count; ++index) {
    if (offset + 24 > bytes.size()) {
      return {};
    }
    uint64_t entry_offset = 0;
    uint64_t entry_size = 0;
    uint64_t name_size = 0;
    std::memcpy(&entry_offset, bytes.data() + offset, sizeof(entry_offset));
    std::memcpy(&entry_size, bytes.data() + offset + 8, sizeof(entry_size));
    std::memcpy(&name_size, bytes.data() + offset + 16, sizeof(name_size));
    offset += 24;
    if (offset + name_size > bytes.size()) {
      return {};
    }
    const std::string_view name(
        reinterpret_cast<const char*>(bytes.data() + offset),
        static_cast<size_t>(name_size));
    offset += static_cast<size_t>(name_size);
    if (name.starts_with("maca-") && !name.ends_with("-bc")) {
      if (entry_offset + entry_size > bytes.size()) {
        return {};
      }
      return bytes.subspan(static_cast<size_t>(entry_offset),
                           static_cast<size_t>(entry_size));
    }
  }
  return {};
}
}  // namespace

MacaDeviceImage MacaDeviceImageLoader::LoadImageFromBytes(
    std::span<const std::byte> input, std::string_view source_name) const {
  std::span<const std::byte> file_bytes = input;
  if (const std::span<const std::byte> bundled =
          ExtractOffloadBundleEntry(input);
      !bundled.empty()) {
    file_bytes = bundled;
  }
  const std::string source =
      source_name.empty() ? std::string("<memory>") : std::string(source_name);
  const ParsedElf elf = ParseElf(file_bytes);
  if (elf.note == nullptr) {
    throw std::runtime_error("device image has no .note metadata: " + source);
  }
  if (elf.note->sh_offset + elf.note->sh_size > file_bytes.size()) {
    throw std::runtime_error("device image .note section is out of range");
  }
  const auto note = ParseMetaNote(
      std::span<const std::byte>(file_bytes.data() + elf.note->sh_offset,
                                 elf.note->sh_size));
  if (!note.has_value()) {
    throw std::runtime_error("device image has no MetaX kernel metadata");
  }
  const MsgValue* kernels = note->Find("macahca.kernels");
  if (kernels == nullptr || !kernels->IsArray()) {
    throw std::runtime_error("device image metadata has no macahca.kernels");
  }

  std::map<std::string, MacaKernelMetadata> metadata_by_name;
  for (const MsgValue& kernel_value : kernels->AsArray()) {
    const MsgValue* name_value = kernel_value.Find(".name");
    if (name_value == nullptr) {
      continue;
    }
    metadata_by_name.emplace(name_value->AsString(),
                             MetadataFromValue(kernel_value));
  }

  uint32_t version_major = 0;
  uint32_t version_minor = 0;
  if (const MsgValue* version = note->Find("macahca.version");
      version != nullptr && version->IsArray()) {
    const MsgValue::Array& parts = version->AsArray();
    if (!parts.empty()) {
      version_major = static_cast<uint32_t>(parts[0].AsU64());
    }
    if (parts.size() > 1) {
      version_minor = static_cast<uint32_t>(parts[1].AsU64());
    }
  }
  for (auto& entry : metadata_by_name) {
    entry.second.version_major = version_major;
    entry.second.version_minor = version_minor;
  }

  MacaDeviceImage image;
  for (const Elf64_Sym& symbol : elf.symbols) {
    if (ELF64_ST_TYPE(symbol.st_info) != STT_FUNC || symbol.st_size == 0 ||
        symbol.st_name >= elf.symtab_strings.size() ||
        symbol.st_shndx != static_cast<uint16_t>(elf.text - elf.sections.data())) {
      continue;
    }
    const char* symbol_name = elf.symtab_strings.data() + symbol.st_name;
    const std::string name(symbol_name);
    if (name.starts_with("__cxa")) {
      continue;
    }
    const auto metadata_it = metadata_by_name.find(name);
    if (metadata_it == metadata_by_name.end()) {
      continue;
    }
    const uint64_t text_offset =
        elf.text->sh_offset + (symbol.st_value - elf.text->sh_addr);
    if (text_offset + symbol.st_size > file_bytes.size()) {
      throw std::runtime_error("device kernel symbol out of .text range");
    }
    MacaKernel kernel;
    kernel.name = name;
    kernel.text.assign(file_bytes.begin() + static_cast<std::ptrdiff_t>(text_offset),
                       file_bytes.begin() +
                           static_cast<std::ptrdiff_t>(text_offset + symbol.st_size));
    kernel.metadata = metadata_it->second;
    kernel.text_address = symbol.st_value;
    // SET_PC encodes as STE1 opcode 26: low 13 bits == 0x1a0. Call sites use
    // get_pc/set_pc, so only such kernels need the module-wide text.
    for (size_t offset = 0; offset + 8 <= kernel.text.size(); offset += 8) {
      uint64_t word = 0;
      std::memcpy(&word, kernel.text.data() + offset, sizeof(word));
      if ((word & 0x1fffu) == 0x1a0u) {
        kernel.uses_device_calls = true;
        break;
      }
    }
    // Keep the module-wide code image: device functions are reached with
    // get_pc/set_pc and may live outside the kernel symbol's text slice.
    if (elf.text->sh_offset + elf.text->sh_size <= file_bytes.size()) {
      kernel.module_text.assign(
          file_bytes.begin() +
              static_cast<std::ptrdiff_t>(elf.text->sh_offset),
          file_bytes.begin() + static_cast<std::ptrdiff_t>(
                                   elf.text->sh_offset + elf.text->sh_size));
      kernel.module_text_address = elf.text->sh_addr;
      kernel.entry_offset =
          symbol.st_value >= elf.text->sh_addr
              ? symbol.st_value - elf.text->sh_addr
              : 0;
    }
    const std::string kd_name = kernel.metadata.kd_symbol.empty()
                                    ? kernel.name + ".kd"
                                    : kernel.metadata.kd_symbol;
    if (const Elf64_Sym* kd_symbol = FindSymbol(elf, kd_name, STT_OBJECT)) {
      if (const std::optional<std::vector<std::byte>> kd_bytes =
              ReadSymbolBytes(elf, *kd_symbol)) {
        kernel.descriptor = DecodeKernelDescriptor(*kd_bytes);
      }
    }
    image.kernels.push_back(std::move(kernel));
  }
  if (image.kernels.empty()) {
    throw std::runtime_error("no macahca kernel found in device image: " +
                             source);
  }

  // Loadable data sections keep their ELF virtual addresses: device code
  // reaches globals (including __managed__/__constant__ slots) with
  // get_pc-relative addresses, so the model must map .rodata/.data/.bss at
  // the same relative layout.
  for (size_t index = 0; index < elf.sections.size(); ++index) {
    const Elf64_Shdr& section = elf.sections[index];
    const std::string& name = elf.section_names[index];
    if ((section.sh_flags & SHF_ALLOC) == 0 || section.sh_size == 0 ||
        name == ".text" || name == ".note") {
      continue;
    }
    MacaImageSegment segment;
    segment.address = section.sh_addr;
    segment.size = section.sh_size;
    if (section.sh_type == SHT_PROGBITS) {
      if (section.sh_offset + section.sh_size > file_bytes.size()) {
        throw std::runtime_error("device image section out of range: " + name);
      }
      segment.bytes.assign(
          file_bytes.begin() + static_cast<std::ptrdiff_t>(section.sh_offset),
          file_bytes.begin() +
              static_cast<std::ptrdiff_t>(section.sh_offset + section.sh_size));
    } else if (section.sh_type != SHT_NOBITS) {
      continue;
    }
    image.segments.push_back(std::move(segment));
  }
  for (const Elf64_Sym& symbol : elf.symbols) {
    if (ELF64_ST_TYPE(symbol.st_info) != STT_OBJECT ||
        symbol.st_shndx == SHN_UNDEF ||
        symbol.st_name >= elf.symtab_strings.size()) {
      continue;
    }
    const char* symbol_name = elf.symtab_strings.data() + symbol.st_name;
    if (symbol_name[0] == '\0') {
      continue;
    }
    image.symbols.push_back(
        MacaImageSymbol{symbol_name, symbol.st_value, symbol.st_size});
  }
  // Device code reaches globals through PC-relative GOT slots; record the
  // 64-bit data relocations so the runtime can rebase those slots when the
  // image is mapped into model memory.
  for (const Elf64_Shdr& section : elf.sections) {
    if (section.sh_type != SHT_RELA || section.sh_size == 0 ||
        section.sh_offset + section.sh_size > file_bytes.size()) {
      continue;
    }
    const size_t count = section.sh_size / sizeof(Elf64_Rela);
    const auto* entries = reinterpret_cast<const Elf64_Rela*>(
        file_bytes.data() + section.sh_offset);
    for (size_t index = 0; index < count; ++index) {
      const uint32_t type =
          static_cast<uint32_t>(ELF64_R_TYPE(entries[index].r_info));
      const uint32_t symbol_index =
          static_cast<uint32_t>(ELF64_R_SYM(entries[index].r_info));
      MacaImageRelocation relocation;
      relocation.offset = entries[index].r_offset;
      relocation.addend = entries[index].r_addend;
      // The metaxgpu ELF uses relocation type 3 for absolute 64-bit data
      // references (readelf reports it as unrecognized); standard
      // R_X86_64_RELATIVE is handled as base + addend.
      if (type == R_X86_64_RELATIVE) {
        relocation.relative = true;
      } else if (type == 3 || type == R_X86_64_64) {
        if (symbol_index >= elf.symbols.size()) {
          continue;
        }
        relocation.symbol_value = elf.symbols[symbol_index].st_value;
      } else {
        continue;  // Only 64-bit absolute data relocations are modeled.
      }
      image.relocations.push_back(relocation);
    }
  }
  return image;
}

std::vector<MacaKernel> MacaDeviceImageLoader::LoadFromBytes(
    std::span<const std::byte> input, std::string_view source_name) const {
  return LoadImageFromBytes(input, source_name).kernels;
}

std::vector<MacaKernel> MacaDeviceImageLoader::Load(
    const std::filesystem::path& path) const {
  return LoadImage(path).kernels;
}

MacaDeviceImage MacaDeviceImageLoader::LoadImage(
    const std::filesystem::path& path) const {
  return LoadImageFromBytes(ReadFile(path), path.string());
}


}  // namespace gpu_model
