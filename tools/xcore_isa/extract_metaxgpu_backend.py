#!/usr/bin/env python3
"""Extract ISA and microarchitecture data from the MetaXGPU LLVM backend.

The LLVM backend is the compiler-visible view of the same xcore1000 (C500)
instruction set that the golden MAP500 workbook describes.  This script
cross-references the two sources and emits:

  * configs/isa/xcore1000/metaxgpu_backend.json
  * configs/isa/xcore1000/metaxgpu_backend_isa.csv
  * docs/architecture/xcore1000/llvm-metaxgpu-backend.md

The backend path is intentionally not stored in the generated files; pass
--llvm-root when the checkout lives somewhere other than /data/cjxu/llvm-project.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LLVM_ROOT = Path("/data/cjxu/llvm-project")
BACKEND_REL = Path("llvm/lib/Target/MetaXGPU")
ADDRSPACE_REL = Path("llvm/include/llvm/Support/MetaxGPUAddrSpace.h")
EXCEL_JSON_REL = Path("configs/isa/xcore1000/map500_isa_v1.5.json")
OUT_JSON_REL = Path("configs/isa/xcore1000/metaxgpu_backend.json")
OUT_CSV_REL = Path("configs/isa/xcore1000/metaxgpu_backend_isa.csv")
OUT_DOC_REL = Path("docs/architecture/xcore1000/llvm-metaxgpu-backend.md")

# Golden MAP500 encoding IDs.  The LLVM "EncodingFamily" enum is a different
# concept (generation selector) and is extracted separately.
ENCODINGS = [
    ("STE1", 0, "STE1Instructions.td", "STE1_Real"),
    ("STE2A", 1, "STE2AInstructions.td", "STE2A_Real"),
    ("STE2B", 2, "STE2BInstructions.td", "STE2B_Real"),
    ("LDU", 4, "LDUInstructions.td", "LDU_Real_Xcore1000"),
    ("MTE1", 5, "MTE1Instructions.td", "MTE1_Real"),
    ("MTE2A", 6, "MTE2AInstructions.td", "MTE2A_Real"),
    ("MTE2B", 7, "MTE2BInstructions.td", "MTE2B_Real"),
    ("MTE2C", 8, "MTE2CInstructions.td", "MTE2C_Real"),
    ("MTE3", 9, "MTE3Instructions.td", "MTE3_Real"),
    ("BSM", 11, "BSMInstructions.td", "BSM_Real_Xcore1000"),
    ("GVM", 12, "GVMInstructions.td", "GVM_Real_xcore1000"),
]

FAMILY_PRODUCT = {
    "xcore1000": "C500",
    "xcore1500": "C600",
    "xcore1600": "C600U",
    "xcore2000": "LLVM-only generation (xcore2500/C700 absent from backend)",
}

# The backend renames KILL to KILL_MX; the workbook keeps KILL.
NAME_ALIASES = {
    ("STE1", "kill_mx"): ("STE1", "kill"),
}

# One-line summaries of insert_arrive.rst, kept here so the JSON carries the
# async-counter contract next to the scheduler data.
ARRIVE_RULES = [
    "LDU (except cache-control) produces an SMEM_ACCESS event; wait with ARRIVE SLCNT.",
    "BSM produces a BSM_ACCESS event; wait with ARRIVE BSMCNT.",
    "GVM generic produces both BSM_ACCESS and GVMEM_ACCESS; wait with ARRIVE GVMCNT+BSMCNT.",
    "GVM global/private without BSM modify produces GVMEM_ACCESS; wait with ARRIVE GVMCNT.",
    "GVM global/private with BSM modify produces BSM_ACCESS+GVMEM_ACCESS; wait with ARRIVE GVMCNT+BSMCNT.",
    "Cache-control instructions require ARRIVE GVMCNT(0) before the instruction.",
    "Atomics require ARRIVE GVMCNT(0)+BSMCNT(0) after the instruction.",
    "BARRIER waits for all prior SMEM/BSM/GVM events.",
    "Counts can be merged; mixed wait domains collapse to count 0.",
]


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        return value[1:-1]
    return value


def split_top_level(text: str, delimiter: str = ",") -> list[str]:
    """Split on a delimiter outside quotes and square/angle brackets."""
    parts: list[str] = []
    current: list[str] = []
    depth_square = 0
    depth_angle = 0
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            current.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            current.append(char)
        elif char == "[":
            depth_square += 1
            current.append(char)
        elif char == "]":
            depth_square -= 1
            current.append(char)
        elif char == "<":
            depth_angle += 1
            current.append(char)
        elif char == ">":
            depth_angle -= 1
            current.append(char)
        elif char == delimiter and depth_square == 0 and depth_angle == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def parse_list(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    return [item.strip() for item in split_top_level(text) if item.strip()]


def strip_feature_names(items: list[str]) -> list[str]:
    return [re.sub(r"^.*::", "", item.strip()) for item in items]


def generation_family(cpu: str) -> str:
    if cpu.startswith("xcore15"):
        return "xcore1500"
    if cpu.startswith("xcore16"):
        return "xcore1600"
    if cpu.startswith("xcore20"):
        return "xcore2000"
    if cpu.startswith("xcore1"):
        return "xcore1000"
    return "unknown"


def parse_features(path: Path) -> tuple[list[dict], list[dict]]:
    text = read_text(path)
    features: list[dict] = []
    generations: list[dict] = []
    pattern = re.compile(
        r"^def\s+(\w+)\s*:\s*([A-Za-z0-9_]+)\s*<(.*?)>\s*;",
        re.MULTILINE | re.DOTALL,
    )
    for match in pattern.finditer(text):
        definition, klass, arg_text = match.groups()
        args = split_top_level(arg_text)
        if klass == "MetaXGPUSubtargetFeatureGeneration":
            if len(args) < 3:
                raise ValueError(f"bad generation feature {definition}")
            generations.append(
                {
                    "definition": definition,
                    "generation": unquote(args[0]),
                    "cpu": unquote(args[1]),
                    "implies": strip_feature_names(parse_list(args[2])),
                }
            )
        elif klass == "SubtargetFeature":
            if len(args) < 4:
                raise ValueError(f"bad feature {definition}")
            features.append(
                {
                    "definition": definition,
                    "option": unquote(args[0]),
                    "field": unquote(args[1]),
                    "value": unquote(args[2]),
                    "description": unquote(args[3]),
                    "implies": strip_feature_names(parse_list(args[4]))
                    if len(args) > 4
                    else [],
                }
            )
        elif klass == "SubtargetFeatureSharedMemorySize":
            size = unquote(args[0])
            features.append(
                {
                    "definition": definition,
                    "option": f"sharedmemorysize{size}",
                    "field": "SharedMemorySize",
                    "value": size,
                    "description": "The size of shared memory in bytes",
                    "implies": [],
                }
            )
        elif klass == "SubtargetFeatureWarpSize":
            log2_size = unquote(args[0])
            features.append(
                {
                    "definition": definition,
                    "option": f"warpsize{1 << int(log2_size)}",
                    "field": "WarpSizeLog2",
                    "value": log2_size,
                    "description": "The number of threads per warp",
                    "implies": [],
                }
            )
    return features, generations


def parse_processors(path: Path) -> list[dict]:
    text = read_text(path)
    processors: list[dict] = []
    for match in re.finditer(
        r"^def\s*:\s*ProcessorModel<(.+?)>\s*;", text, re.MULTILINE | re.DOTALL
    ):
        args = split_top_level(match.group(1))
        if len(args) < 3:
            raise ValueError("bad ProcessorModel")
        processors.append(
            {
                "cpu": unquote(args[0]),
                "scheduler": args[1].strip(),
                "features": strip_feature_names(parse_list(args[2])),
            }
        )
    return processors


def expand_features(
    direct: list[str], feature_by_definition: dict[str, dict]
) -> list[str]:
    expanded: set[str] = set()
    stack = list(direct)
    while stack:
        item = stack.pop()
        if item in expanded:
            continue
        expanded.add(item)
        feature = feature_by_definition.get(item)
        if feature:
            stack.extend(feature["implies"])
    return sorted(expanded)


def parse_scheduler(path: Path) -> dict:
    text = read_text(path)
    resources: list[dict] = []
    for match in re.finditer(
        r"def\s+(\w+)\s*:\s*ProcResource<(\d+)>\s*\{(.*?)\}", text, re.DOTALL
    ):
        name, count, body = match.groups()
        buffer_match = re.search(r"BufferSize\s*=\s*(\d+)", body)
        resources.append(
            {
                "name": name,
                "count": int(count),
                "buffer_size": int(buffer_match.group(1)) if buffer_match else None,
            }
        )
    latencies: list[dict] = []
    for match in re.finditer(
        r"def\s*:\s*HWWriteRes<(\w+),\s*\[([^\]]*)\],\s*(\d+)>", text
    ):
        write, resource_list, latency = match.groups()
        latencies.append(
            {
                "write": write,
                "resources": [item.strip() for item in resource_list.split(",") if item.strip()],
                "latency": int(latency),
            }
        )
    model = {}
    for key, pattern in {
        "complete_model": r"let\s+CompleteModel\s*=\s*(\d+)",
        "micro_op_buffer_size": r"let\s+MicroOpBufferSize\s*=\s*(\d+)",
        "issue_width": r"let\s+IssueWidth\s*=\s*(\d+)",
        "post_ra_scheduler": r"let\s+PostRAScheduler\s*=\s*(\d+)",
    }.items():
        match = re.search(pattern, text)
        model[key] = int(match.group(1)) if match else None
    return {
        "model": "MetaXGPUSchedMachineModel",
        "note": "Compiler cost-model heuristics, not measured hardware timing.",
        "settings": model,
        "resources": resources,
        "latencies": latencies,
    }


def extract_function_body(text: str, name: str) -> str:
    pattern = re.compile(r"\b" + re.escape(name) + r"\s*\([^;{]*\)\s*\{")
    match = pattern.search(text)
    if not match:
        raise ValueError(f"function {name} not found")
    start = match.end() - 1
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    raise ValueError(f"unterminated function {name}")


def parse_returns(text: str, name: str) -> list[int]:
    body = extract_function_body(text, name)
    return [int(value) for value in re.findall(r"return\s+(\d+)\s*;", body)]


def parse_microarchitecture(baseinfo_cpp: Path, baseinfo_h: Path,
                            subtarget_cpp: Path, subtarget_h: Path) -> dict:
    cpp = read_text(baseinfo_cpp)
    hdr = read_text(baseinfo_h)
    subtarget = read_text(subtarget_cpp)
    subtarget_hdr = read_text(subtarget_h)

    def one(name: str) -> int:
        values = parse_returns(cpp, name)
        if len(values) != 1:
            raise ValueError(f"{name} returns {values}, expected one value")
        return values[0]

    warp_size = one("getWarpSize")
    declared_warp = re.search(
        r"unsigned(?:\s+int)?\s+WarpSize\s*=\s*(\d+)\s*;", subtarget_hdr
    )
    if not declared_warp or int(declared_warp.group(1)) != warp_size:
        raise ValueError("warp size declaration mismatch")

    shared_default = re.search(r"SharedMemorySize\((\d+)\)", subtarget)
    if not shared_default:
        raise ValueError("xcore1000 shared memory default not found")

    mt_returns = parse_returns(cpp, "getAddressableNumMTRegs")
    total_mt_returns = parse_returns(cpp, "getTotalNumMTRegs")
    bsm_granule_returns = parse_returns(cpp, "getBSMAllocGranule")
    extra_st = parse_returns(cpp, "getNumExtraSTRegs")
    if not extra_st:
        extra_body = extract_function_body(cpp, "getNumExtraSTRegs")
        extra_st = [
            int(value)
            for value in re.findall(r"NumExtraSTRegs\s*=\s*(\d+)\s*;", extra_body)
        ]
    trap_regs = re.search(r"TRAP_NUM_STREGS\s*=\s*(\d+)", hdr)

    return {
        "warp_size": warp_size,
        "warp_size_log2": int(re.search(r"WarpSizeLog2\((\d+)\)", subtarget).group(1)),
        "max_warps_per_peu": one("getMaxWarpsPerPEU"),
        "peu_per_ap": one("getNumPEUPerAP"),
        "barriers_per_ap": one("getNumBarrierPerAP"),
        "min_block_size": one("getMinFlatBlockSize"),
        "max_block_size": one("getMaxFlatBlockSize"),
        "default_block_size": one("getDefaultFlatBlockSize"),
        "shared_memory_bytes": int(shared_default.group(1)),
        "private_memory_bytes_per_thread": 512 * 1024,
        "private_memory_bytes_per_warp": 512 * 1024 * warp_size,
        "stack_alignment_bytes": int(
            re.search(r"getStackAlignment\(\)\s+const\s*\{\s*return\s+Align\((\d+)\)",
                      subtarget_hdr).group(1)
        ),
        "register_files": {
            "scalar": {
                "llvm_name": "STReg",
                "addressable_registers": one("getAddressableNumSTRegs"),
                "total_physical_registers": one("getTotalNumSTRegs"),
                "allocation_granule": one("getSTRegAllocGranule"),
                "extra_reserved_registers": extra_st[0] if extra_st else None,
                "trap_reserved_registers": int(trap_regs.group(1)) if trap_regs else None,
            },
            "vector": {
                "llvm_name": "MTReg",
                "addressable_registers": mt_returns[0] if mt_returns else None,
                "total_physical_registers": total_mt_returns[0]
                if total_mt_returns
                else None,
                "allocation_granule": one("getMTRegAllocGranule"),
            },
            "bsm_allocation_granule": bsm_granule_returns[0],
            "xmsk_bits": 64,
            "cmsk_bits": 64,
        },
        "max_blocks_per_ap": {
            "formula": "block_warps == 1 ? max_warps_per_peu*peu_per_ap : min(max_warps_per_peu*peu_per_ap/block_warps, barriers_per_ap)",
            "computed": {
                "64": one("getMaxWarpsPerPEU") * one("getNumPEUPerAP"),
                "512": min(
                    (one("getMaxWarpsPerPEU") * one("getNumPEUPerAP")) // 8,
                    one("getNumBarrierPerAP"),
                ),
                "1024": min(
                    (one("getMaxWarpsPerPEU") * one("getNumPEUPerAP")) // 16,
                    one("getNumBarrierPerAP"),
                ),
            },
        },
    }


def parse_register_encodings(path: Path) -> dict:
    text = read_text(path)
    max_index = {
        key: int(value)
        for key, value in re.findall(r"int\s+(\w+)\s*=\s*(\d+)\s*;", text)
    }
    special: dict[str, int] = {}
    for match in re.finditer(
        r"defm\s+(\w+)\s*:\s*MetaXGPURegLoHi16<\s*\"[^\"]+\"\s*,\s*(\d+)\s*>",
        text,
    ):
        special[match.group(1)] = int(match.group(2))
    md_match = re.search(r"defm\s+MD\s*:\s*MetaXGPURegLoHi16<\"[^\"]+\",\s*(\d+)>", text)
    if md_match:
        special["MD"] = int(md_match.group(1))
    return {
        "max_index": max_index,
        "special_encodings": {
            "prvt": [special.get("PRVT_LO"), special.get("PRVT_HI")],
            "cmsk": [special.get("CMSK_LO"), special.get("CMSK_HI")],
            "xmsk": [special.get("XMSK_LO"), special.get("XMSK_HI")],
            "md": special.get("MD"),
            "t_registers": [108, 123],
            "compiler_temporaries": [220, 227],
            "src_mask_aliases": [special.get("SRC_CMSKZ"),
                                 special.get("SRC_XMSKZ"),
                                 special.get("SRC_SMSK")],
        },
    }


def parse_address_spaces(path: Path) -> dict[str, int]:
    text = read_text(path)
    result: dict[str, int] = {}
    for name, value in re.findall(
        r"\b([A-Z][A-Z0-9_]+)\s*=\s*(\d+)\s*,", text
    ):
        if name == "MAX_MetaXGPU_ADDRESS":
            continue
        result[name] = int(value)
    return dict(sorted(result.items(), key=lambda item: item[1]))


def find_class_body(text: str, class_name: str) -> str | None:
    """Return the brace-delimited body of a TableGen class definition.

    Real instruction classes open their body with a line ending in `{` (for
    example `, Enc64 {`).  Pattern-only classes end in `>;` and have no body;
    those are not used here.  The closing brace is matched by the declaration's
    indentation, because some classes live inside `let ... in { ... }` blocks.
    """
    lines = text.splitlines()
    for index, line in enumerate(lines):
        match = re.match(r"^(\s*)class\s+" + re.escape(class_name) + r"\b", line)
        if not match:
            continue
        indent = len(match.group(1))
        cursor = index
        while cursor < len(lines):
            stripped = lines[cursor].strip()
            if stripped.endswith("{"):
                header_lines = lines[index : cursor + 1]
                body_lines: list[str] = []
                cursor += 1
                while cursor < len(lines):
                    closing = re.match(r"^(\s*)\}\s*$", lines[cursor])
                    if closing and len(closing.group(1)) == indent:
                        return "\n".join(header_lines + body_lines)
                    body_lines.append(lines[cursor])
                    cursor += 1
                return None
            if stripped.endswith(";"):
                return None
            cursor += 1
    return None


def find_multiclass_body(text: str, name: str) -> str | None:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if re.match(r"^multiclass\s+" + re.escape(name) + r"\b", line):
            body_lines: list[str] = []
            index += 1
            while index < len(lines) and not lines[index].startswith("}"):
                body_lines.append(lines[index])
                index += 1
            return "\n".join(body_lines)
    return None


def declared_xcore1000_variants(text: str, multiclass: str) -> list[str]:
    body = find_multiclass_body(text, multiclass)
    if not body:
        return ["_xcore1000"]
    suffixes: list[str] = []
    for match in re.finditer(r"\bdef\s+(\w*?)_xcore1000\b", body):
        suffix = (match.group(1) or "") + "_xcore1000"
        if suffix not in suffixes:
            suffixes.append(suffix)
    return suffixes or ["_xcore1000"]


def variant_label(suffix: str) -> str:
    if suffix == "_xcore1000":
        return "base"
    return suffix.removesuffix("_xcore1000").lstrip("_").lower()


def parse_encoding_class(text: str, encoding: str, real_class: str) -> dict:
    name = real_class
    body = find_class_body(text, real_class)
    if body is None:
        raise ValueError(f"{encoding}: class {real_class} not found")
    if (
        "MetaXGPUEncodingFamily.Xcore1000" not in body
        or "Inst{3-0}" not in body
    ):
        raise ValueError(f"{encoding}: {real_class} is not an xcore1000 real class")
    low_nibble_match = re.search(r"let\s+Inst\{3-0\}\s*=\s*0b([01]+)\s*;", body)
    opcode_match = re.search(r"let\s+Inst\{(\d+)-(\d+)\}\s*=\s*op\s*;", body)
    if not (low_nibble_match and opcode_match):
        raise ValueError(f"no opcode layout in {encoding} class {name}")
    low_nibble = low_nibble_match.group(1)
    high, low = int(opcode_match.group(1)), int(opcode_match.group(2))
    key_fields: dict[str, dict] = {}
    for field_match in re.finditer(
        r"let\s+Inst\{(\d+)(?:-(\d+))?\}\s*=\s*([A-Za-z_]\w*)\s*;", body
    ):
        field_high = int(field_match.group(1))
        field_low = int(field_match.group(2)) if field_match.group(2) else field_high
        field_name = field_match.group(3)
        if field_name == "op" or field_name in key_fields:
            continue
        key_fields[field_name] = {"high": field_high, "low": field_low}
    return {
        "real_class": name,
        "low_nibble": f"0b{low_nibble}",
        "encoding_id": int(low_nibble, 2),
        "opcode_field": {"high": high, "low": low, "width": high - low + 1},
        "key_fields": dict(
            sorted(key_fields.items(), key=lambda item: -item[1]["high"])
        ),
    }


def parse_defm_instructions(text: str, encoding: str) -> list[dict]:
    instructions: list[dict] = []
    pattern = re.compile(
        r"^[ \t]*defm\s+(\w+)\s*:\s*(\w+)\s*<([^>\n]*)>", re.MULTILINE
    )
    for match in pattern.finditer(text):
        name, multiclass, arg_text = match.groups()
        if "xcore1000" not in multiclass.lower():
            continue
        args = split_top_level(arg_text)
        if not args:
            raise ValueError(f"{encoding}:{name} has no opcode argument")
        try:
            opcode = int(args[0], 0)
        except ValueError as error:
            raise ValueError(
                f"{encoding}:{name} opcode argument {args[0]!r} is not numeric"
            ) from error
        suffixes = declared_xcore1000_variants(text, multiclass)
        instructions.append(
            {
                "name": name,
                "encoding": encoding,
                "opcode": opcode,
                "llvm_class": multiclass,
                "variants": [
                    {"label": variant_label(suffix), "record_suffix": suffix}
                    for suffix in suffixes
                ],
                "records": [name + suffix for suffix in suffixes],
            }
        )
    return instructions


def load_excel_instructions(path: Path) -> tuple[dict, dict]:
    data = json.loads(read_text(path))
    by_key: dict[tuple[str, str], dict] = {}
    for instruction in data["instructions"]:
        key = (instruction["encoding"], instruction["name"].lower())
        by_key[key] = instruction
    return data, by_key


def build_merged_instructions(
    llvm_instructions: list[dict], excel_by_key: dict[tuple[str, str], dict]
) -> list[dict]:
    llvm_by_key = {
        (instruction["encoding"], instruction["name"].lower()): instruction
        for instruction in llvm_instructions
    }
    keys = sorted(
        set(llvm_by_key) | set(excel_by_key),
        key=lambda key: (key[0], key[1]),
    )
    merged: list[dict] = []
    for key in keys:
        llvm = llvm_by_key.get(key)
        excel = excel_by_key.get(key)
        encoding, lower_name = key
        name = llvm["name"] if llvm else excel["name"]
        opcode = llvm["opcode"] if llvm else excel["opcode"]
        sources = []
        if excel:
            sources.append("excel")
        if llvm:
            sources.append("llvm")
        note = ""
        if llvm and not excel:
            note = "LLVM-only"
        elif excel and not llvm:
            note = "Excel-only"
        if excel and llvm and excel["opcode"] != llvm["opcode"]:
            note = f"opcode mismatch: excel={excel['opcode']} llvm={llvm['opcode']}"
        merged.append(
            {
                "name": name,
                "mnemonic": name.lower(),
                "encoding": encoding,
                "encoding_id": llvm["encoding_id"]
                if llvm
                else excel["encoding_id"],
                "opcode": opcode,
                "sources": sources,
                "llvm": {
                    "class": llvm["llvm_class"],
                    "records": llvm["records"],
                    "variants": llvm["variants"],
                }
                if llvm
                else None,
                "excel": {
                    "name": excel["name"],
                    "opcode": excel["opcode"],
                }
                if excel
                else None,
                "note": note,
            }
        )
    merged.sort(
        key=lambda row: (
            row["encoding_id"],
            row["opcode"],
            row["name"],
        )
    )
    return merged


def duplicate_opcode_groups(merged: list[dict]) -> list[dict]:
    groups: dict[tuple[str, int], list[str]] = {}
    for row in merged:
        if "llvm" not in row["sources"]:
            continue
        groups.setdefault((row["encoding"], row["opcode"]), []).append(row["name"])
    result = []
    for (encoding, opcode), names in sorted(groups.items()):
        if len(names) < 2:
            continue
        result.append(
            {
                "encoding": encoding,
                "opcode": opcode,
                "names": sorted(names),
                "disambiguator": "GVM segment field SEG[28:27]"
                if encoding == "GVM"
                else "assembler mnemonic alias",
            }
        )
    return result


def device_config_cross_check(repo_root: Path, microarchitecture: dict) -> list[dict]:
    config_path = repo_root / "configs/gpu_arch/xcore1000.json"
    config = json.loads(read_text(config_path))
    def _match(llvm_value, model_value, label):
        if llvm_value == model_value:
            return "match"
        return f"mismatch: LLVM {label} {llvm_value}, model {model_value}"

    scalar = microarchitecture["register_files"]["scalar"]
    vector = microarchitecture["register_files"]["vector"]
    checks = [
        ("wave_size", microarchitecture["warp_size"], config["wave_size"], "match"),
        (
            "shared_memory_per_ap_bytes",
            microarchitecture["shared_memory_bytes"],
            config["memory"]["shared_memory_per_ap_bytes"],
            "match",
        ),
        (
            "max_resident_waves_per_peu",
            microarchitecture["max_warps_per_peu"],
            config["wave_slots"]["max_resident_waves_per_peu"],
            "match",
        ),
        (
            "barrier_slot_capacity",
            microarchitecture["barriers_per_ap"],
            config["memory"]["barrier_slot_capacity"],
            "match",
        ),
        (
            "total_scalar_registers",
            scalar["total_physical_registers"],
            config["registers"]["streg_count_per_peu"],
            _match(scalar["total_physical_registers"],
                   config["registers"]["streg_count_per_peu"], "STReg total"),
        ),
        (
            "total_vector_registers",
            vector["total_physical_registers"],
            config["registers"]["mtreg_count_per_peu"],
            _match(vector["total_physical_registers"],
                   config["registers"]["mtreg_count_per_peu"], "MTReg total"),
        ),
        (
            "scalar_allocation_granule",
            scalar["allocation_granule"],
            config["registers"]["streg_alloc_granule"],
            _match(scalar["allocation_granule"],
                   config["registers"]["streg_alloc_granule"], "STReg granule"),
        ),
        (
            "vector_allocation_granule",
            vector["allocation_granule"],
            config["registers"]["mtreg_alloc_granule"],
            _match(vector["allocation_granule"],
                   config["registers"]["mtreg_alloc_granule"], "MTReg granule"),
        ),
        (
            "max_resident_blocks_per_ap",
            microarchitecture["max_blocks_per_ap"]["computed"],
            config["memory"]["max_resident_blocks_per_ap"],
            "depends on block size; config stores one fixed limit",
        ),
        (
            "max_issuable_waves_per_peu",
            None,
            config["wave_slots"]["max_issuable_waves_per_peu"],
            "model-only scheduling parameter; no LLVM equivalent",
        ),
    ]
    return [
        {
            "parameter": parameter,
            "llvm": llvm_value,
            "model_config": config_value,
            "status": status,
        }
        for parameter, llvm_value, config_value, status in checks
    ]


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(str(cell).replace("|", "\\|") for cell in row)
            + " |"
        )
    return "\n".join(lines)


def make_doc(data: dict) -> str:
    lines: list[str] = []
    lines.append("# xcore1000 MetaXGPU LLVM Backend Extract")
    lines.append("")
    lines.append(
        "This file is generated by `python3 tools/xcore_isa/extract_metaxgpu_backend.py`. "
        "It records the compiler-visible xcore1000 (C500) ISA and microarchitecture facts "
        "found in the MetaXGPU LLVM backend and cross-checks them against the MAP500 "
        "golden workbook. Later generations are intentionally left blank."
    )
    lines.append("")
    lines.append("Source:")
    lines.append("")
    lines.append("- LLVM backend: `llvm/lib/Target/MetaXGPU` in the MetaXGPU LLVM tree")
    lines.append("- Golden workbook extract: `configs/isa/xcore1000/map500_isa_v1.5.json`")
    lines.append("- Machine-readable backend extract: `configs/isa/xcore1000/metaxgpu_backend.json`")
    lines.append("- Flat merged ISA list: `configs/isa/xcore1000/metaxgpu_backend_isa.csv`")
    lines.append("")
    lines.append("## 1. Generation and processor model")
    lines.append("")
    lines.append(
        "Only `xcore1000` (C500) is extracted. The backend also defines other "
        "`ProcessorModel` entries, but `xcore1500` (C600), `xcore1600` (C600U), and "
        "`xcore2500` (C700) are intentionally left blank here and carry no data in "
        "this file."
    )
    lines.append("")
    rows = []
    for generation in data["generations"]:
        rows.append(
            [
                f"`{generation['cpu']}`",
                generation["generation"],
                generation["family"],
                generation["product"],
                generation["shared_memory_bytes"],
                ", ".join(f"`{item}`" for item in generation["implied_features"])
                or "-",
            ]
        )
    lines.append(
        markdown_table(
            ["CPU", "LLVM generation", "Family", "Product", "Shared mem", "Implied features"],
            rows,
        )
    )
    lines.append("")
    lines.append("## 2. Feature definitions")
    lines.append("")
    rows = []
    for feature in data["features"]:
        rows.append(
            [
                f"`{feature['option']}`",
                f"`{feature['field']}`",
                feature["description"],
                ", ".join(f"`{item}`" for item in feature["implies"]) or "-",
            ]
        )
    lines.append(markdown_table(["Option", "Field", "Description", "Implies"], rows))
    lines.append("")
    lines.append("## 3. Microarchitecture parameters")
    lines.append("")
    micro = data["microarchitecture"]
    rows = [
        ["Warp size", micro["warp_size"], "`getWarpSize()`"],
        ["Warp size log2", micro["warp_size_log2"], "`WarpSizeLog2` default"],
        ["Max warps per PEU", micro["max_warps_per_peu"], "`getMaxWarpsPerPEU()`"],
        ["PEUs per AP", micro["peu_per_ap"], "`getNumPEUPerAP()`"],
        ["Barriers per AP", micro["barriers_per_ap"], "`getNumBarrierPerAP()`"],
        ["Block size range", f"{micro['min_block_size']}..{micro['max_block_size']}", "`FlatBlockSize` limits"],
        ["Default block size", micro["default_block_size"], "`getDefaultFlatBlockSize()`"],
        ["Private memory per thread", f"{micro['private_memory_bytes_per_thread']} B (512 KiB)", "`MaxWarpPrivateSize / WarpSize`"],
        ["Private memory per warp", f"{micro['private_memory_bytes_per_warp']} B (32 MiB)", "`MaxWarpPrivateSize`"],
        ["Stack alignment", f"{micro['stack_alignment_bytes']} B", "`getStackAlignment()`"],
    ]
    lines.append(markdown_table(["Parameter", "Value", "Source"], rows))
    lines.append("")
    lines.append(
        f"Shared memory: {micro['shared_memory_bytes']} B per AP."
    )
    lines.append("")
    registers = micro["register_files"]
    lines.append("Register files:")
    lines.append("")
    rows = [
        ["Scalar (STReg)", registers["scalar"]["addressable_registers"], registers["scalar"]["total_physical_registers"], registers["scalar"]["allocation_granule"], registers["scalar"]["extra_reserved_registers"], registers["scalar"]["trap_reserved_registers"]],
        ["Vector (MTReg)", registers["vector"]["addressable_registers"], registers["vector"]["total_physical_registers"], registers["vector"]["allocation_granule"], "-", "-"],
    ]
    lines.append(
        markdown_table(
            ["File", "Addressable", "Physical total", "Alloc granule", "Extra reserved", "Trap reserved"],
            rows,
        )
    )
    lines.append("")
    lines.append(
        f"- BSM allocation granule: {registers['bsm_allocation_granule']} B."
    )
    special = registers["special_encodings"]
    lines.append(
        "- Special register encodings: "
        f"`prvt={special['prvt']}`, `cmsk={special['cmsk']}`, "
        f"`xmsk={special['xmsk']}`, `md={special['md']}`, "
        f"`t={special['t_registers']}`, compiler temps `mt={special['compiler_temporaries']}`."
    )
    lines.append(
        f"- xmsk/cmsk are 64-bit masks ({registers['xmsk_bits']} lanes / {registers['cmsk_bits']} bits)."
    )
    blocks = micro["max_blocks_per_ap"]
    computed_blocks = ", ".join(
        f"{size} threads -> {count}" for size, count in blocks["computed"].items()
    )
    lines.append(
        f"- Max blocks per AP: {computed_blocks} (formula: `{blocks['formula']}`)."
    )
    lines.append("")
    lines.append("## 4. Scheduler model")
    lines.append("")
    lines.append(
        "LLVM scheduling latencies are **compiler cost-model heuristics**, not measured "
        "hardware timing. They are useful as ordering seeds for the cycle model, but must "
        "not be interpreted as physical C500 cycle counts without calibration."
    )
    lines.append("")
    settings = data["scheduler"]["settings"]
    lines.append(
        f"`IssueWidth={settings['issue_width']}`, "
        f"`MicroOpBufferSize={settings['micro_op_buffer_size']}`, "
        f"`CompleteModel={settings['complete_model']}`, "
        f"`PostRAScheduler={settings['post_ra_scheduler']}`."
    )
    lines.append("")
    rows = [
        [
            resource["name"],
            resource["count"],
            resource["buffer_size"] if resource["buffer_size"] is not None else "-",
        ]
        for resource in data["scheduler"]["resources"]
    ]
    lines.append(markdown_table(["ProcResource", "Count", "BufferSize"], rows))
    lines.append("")
    rows = [
        [
            latency["write"],
            ", ".join(f"`{item}`" for item in latency["resources"]),
            latency["latency"],
        ]
        for latency in data["scheduler"]["latencies"]
    ]
    lines.append(markdown_table(["SchedWrite", "Resources", "Latency"], rows))
    lines.append("")
    lines.append("## 5. Async memory model")
    lines.append("")
    lines.append(
        "The `insert_arrive` pass documents the hardware event/counter contract. "
        "The model below is the reference for `ARRIVE` semantics in a cycle model."
    )
    lines.append("")
    rows = [[counter, description] for counter, description in data["async_counters"].items()]
    lines.append(markdown_table(["Counter / domain", "Event"], rows))
    lines.append("")
    lines.extend(f"- {rule}" for rule in data["arrive_rules"])
    lines.append("")
    lines.append("## 6. Address spaces")
    lines.append("")
    rows = [[name, value] for name, value in data["address_spaces"].items()]
    lines.append(markdown_table(["Address space", "Value"], rows))
    lines.append("")
    lines.append("## 7. Encoding summary")
    lines.append("")
    lines.append(
        "`EncodingFamily` in LLVM (`Xcore1000=0`) selects an instruction-generation "
        "family; it is **not** the MAP500 encoding ID in bits `[3:0]`. The two must "
        "not be confused."
    )
    lines.append("")
    rows = []
    for encoding in data["encodings"]:
        rows.append(
            [
                encoding["name"],
                encoding["encoding_id"],
                encoding["low_nibble"],
                f'{encoding["opcode_field"]["high"]}:{encoding["opcode_field"]["low"]}',
                encoding["real_class"],
                encoding["llvm_instruction_count"],
                encoding["merged_instruction_count"],
                ", ".join(encoding["key_fields"].keys()) or "-",
            ]
        )
    lines.append(
        markdown_table(
            [
                "Encoding",
                "ID",
                "Low nibble",
                "Opcode bits",
                "LLVM real class",
                "LLVM mnemonics",
                "Merged rows",
                "Direct fields",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append("## 8. Cross-check against the golden workbook")
    lines.append("")
    cross = data["cross_reference"]
    lines.append(
        f"- Golden workbook: {cross['excel_instruction_count']} instructions; "
        f"LLVM backend: {cross['llvm_instruction_count']} mnemonics; "
        f"common: {cross['common_instruction_count']}."
    )
    lines.append(
        f"- LLVM-only: {len(cross['llvm_only'])}; workbook-only: "
        f"{len(cross['excel_only'])}; opcode mismatches: "
        f"{len(cross['opcode_mismatches'])}."
    )
    lines.append(
        f"- Name aliases: {len(cross['name_aliases'])} "
        f"({', '.join(item['excel'] + ' -> ' + item['llvm'] for item in cross['name_aliases']) or 'none'})."
    )
    lines.append("")
    if cross["llvm_only"]:
        lines.append("LLVM-only mnemonics:")
        lines.append("")
        rows = [
            [item["encoding"], item["name"], item["opcode"]]
            for item in cross["llvm_only"]
        ]
        lines.append(markdown_table(["Encoding", "Name", "Opcode"], rows))
        lines.append("")
    if cross["excel_only"]:
        lines.append("Workbook-only mnemonics:")
        lines.append("")
        rows = [
            [item["encoding"], item["name"], item["opcode"], item["note"]]
            for item in cross["excel_only"]
        ]
        lines.append(markdown_table(["Encoding", "Name", "Opcode", "Note"], rows))
        lines.append("")
    if cross["duplicate_opcode_groups"]:
        lines.append(
            "Duplicate opcode groups are retained because GVM disambiguates by segment "
            "and MTE3 exposes assembler aliases:"
        )
        lines.append("")
        rows = [
            [
                group["encoding"],
                group["opcode"],
                ", ".join(group["names"]),
                group["disambiguator"],
            ]
            for group in cross["duplicate_opcode_groups"]
        ]
        lines.append(markdown_table(["Encoding", "Opcode", "Names", "Disambiguator"], rows))
        lines.append("")
    lines.append(
        "Only xcore1000 is listed; other generations are intentionally left blank."
    )
    lines.append("")
    lines.append("## 9. Cross-check against the model device config")
    lines.append("")
    rows = [
        [
            check["parameter"],
            check["llvm"],
            check["model_config"],
            check["status"],
        ]
        for check in data["device_config_cross_check"]
    ]
    lines.append(markdown_table(["Parameter", "LLVM backend", "model config", "Status"], rows))
    lines.append("")
    lines.append("## 10. Instruction list")
    lines.append("")
    lines.append(
        "The merged list combines both sources. `Source` is `both`, `llvm`, or `excel`; "
        "`Variants` are the real records declared by the LLVM multiclass (for example "
        "`const`, `shfl`, `saddr`, `rtn`). Conditional variant generation is not "
        "evaluated per instruction; see the TableGen source for exact conditions."
    )
    for encoding in data["encodings"]:
        lines.append("")
        lines.append(f"### {encoding['name']} (encoding {encoding['encoding_id']})")
        lines.append("")
        rows = []
        for instruction in data["instructions"]:
            if instruction["encoding"] != encoding["name"]:
                continue
            sources = "+".join(instruction["sources"])
            variants = (
                ", ".join(
                    variant["label"]
                    for variant in instruction["llvm"]["variants"]
                    if variant["label"] != "base"
                )
                if instruction["llvm"]
                else "-"
            )
            note = instruction["note"] or "-"
            rows.append(
                [
                    f"`{instruction['name']}`",
                    instruction["opcode"],
                    sources,
                    variants or "base",
                    note,
                ]
            )
        lines.append(markdown_table(["Name", "Opcode", "Source", "Variants", "Note"], rows))
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llvm-root", type=Path, default=DEFAULT_LLVM_ROOT)
    parser.add_argument("--check", action="store_true",
                        help="verify generated files are up to date")
    args = parser.parse_args()

    backend = args.llvm_root / BACKEND_REL
    tablegen = backend / "TableGenSrc"
    instructions_dir = tablegen / "Instructions"
    if not instructions_dir.is_dir():
        raise SystemExit(f"MetaXGPU backend not found at {backend}")

    features, generation_features = parse_features(tablegen / "MetaXGPUFeatures.td")
    processors = parse_processors(tablegen / "MetaXGPUProcessors.td")
    feature_by_definition = {feature["definition"]: feature for feature in features}
    generation_by_cpu = {generation["cpu"]: generation for generation in generation_features}
    scheduler = parse_scheduler(tablegen / "MetaXGPUSchedule.td")
    microarchitecture = parse_microarchitecture(
        backend / "Utils/MetaXGPUBaseInfo.cpp",
        backend / "Utils/MetaXGPUBaseInfo.h",
        backend / "MetaXGPUSubtarget.cpp",
        backend / "MetaXGPUSubtarget.h",
    )
    microarchitecture["register_files"].update(
        parse_register_encodings(tablegen / "MetaXGPURegisterInfo.td")
    )
    address_spaces = parse_address_spaces(args.llvm_root / ADDRSPACE_REL)

    instruction_info_path = tablegen / "MetaXGPUInstructionInfo.td"
    instruction_info = read_text(instruction_info_path)
    enc64_match = re.search(
        r"class\s+Enc64\s*\{[^}]*?int\s+Size\s*=\s*(\d+)\s*;",
        instruction_info,
        re.DOTALL,
    )
    if not enc64_match:
        raise ValueError("Enc64 instruction size not found")
    instruction_size_bytes = int(enc64_match.group(1))

    encodings: list[dict] = []
    llvm_instructions: list[dict] = []
    for encoding, expected_id, filename, real_class in ENCODINGS:
        path = instructions_dir / filename
        text = read_text(path)
        layout = parse_encoding_class(text, encoding, real_class)
        if layout["encoding_id"] != expected_id:
            raise ValueError(
                f"{encoding}: expected encoding {expected_id}, "
                f"found {layout['encoding_id']}"
            )
        parsed = parse_defm_instructions(text, encoding)
        for instruction in parsed:
            instruction["encoding_id"] = expected_id
            instruction["source_file"] = f"llvm/lib/Target/MetaXGPU/TableGenSrc/Instructions/{filename}"
        llvm_instructions.extend(parsed)
        encodings.append(
            {
                "name": encoding,
                "encoding_id": expected_id,
                **layout,
                "source_file": f"llvm/lib/Target/MetaXGPU/TableGenSrc/Instructions/{filename}",
                "instruction_size_bytes": instruction_size_bytes,
                "llvm_instruction_count": len(parsed),
            }
        )

    excel_data, excel_by_key = load_excel_instructions(REPO_ROOT / EXCEL_JSON_REL)
    merged = build_merged_instructions(llvm_instructions, excel_by_key)

    merged_count_by_encoding: dict[str, int] = {}
    for row in merged:
        merged_count_by_encoding[row["encoding"]] = (
            merged_count_by_encoding.get(row["encoding"], 0) + 1
        )
    for encoding in encodings:
        encoding["merged_instruction_count"] = merged_count_by_encoding.get(
            encoding["name"], 0
        )

    llvm_only = [row for row in merged if row["sources"] == ["llvm"]]
    excel_only = [row for row in merged if row["sources"] == ["excel"]]
    common_count = sum(1 for row in merged if len(row["sources"]) == 2)
    opcode_mismatches = [
        {
            "encoding": row["encoding"],
            "name": row["name"],
            "excel": row["excel"]["opcode"],
            "llvm": row["opcode"],
        }
        for row in merged
        if row["excel"]
        and row["llvm"]
        and row["excel"]["opcode"] != row["opcode"]
    ]
    aliases = []
    for (encoding, llvm_name), (excel_encoding, excel_name) in NAME_ALIASES.items():
        aliases.append(
            {
                "encoding": encoding,
                "llvm": llvm_name.upper(),
                "excel": excel_name.upper(),
                "note": "same instruction, renamed in the LLVM backend",
            }
        )
    for row in excel_only:
        row["note"] = "Excel-only"
        if row["name"].lower() == "kill":
            row["note"] = "renamed to KILL_MX in the LLVM backend"
        elif row["name"].lower() == "inv_kl1":
            row["note"] = "LLVM defines INV_KL1 only for xcore2000"

    processor = next(
        (item for item in processors if item["cpu"] == "xcore1000"), None
    )
    if not processor:
        raise ValueError("xcore1000 ProcessorModel not found")
    generation = generation_by_cpu.get("xcore1000")
    if not generation:
        raise ValueError("xcore1000 generation feature not found")
    implied = expand_features(generation["implies"], feature_by_definition)
    generations = [
        {
            "cpu": processor["cpu"],
            "generation": generation["generation"],
            "family": "xcore1000",
            "product": FAMILY_PRODUCT["xcore1000"],
            "scheduler": processor["scheduler"],
            "direct_features": sorted(generation["implies"]),
            "implied_features": sorted(
                feature_by_definition[name]["option"]
                for name in implied
                if name in feature_by_definition
            ),
            "shared_memory_bytes": microarchitecture["shared_memory_bytes"],
        }
    ]
    xcore1000_features = [
        feature for feature in features if feature["definition"] in implied
    ]

    source_files = [
        "llvm/lib/Target/MetaXGPU/TableGenSrc/MetaXGPUFeatures.td",
        "llvm/lib/Target/MetaXGPU/TableGenSrc/MetaXGPUProcessors.td",
        "llvm/lib/Target/MetaXGPU/TableGenSrc/MetaXGPUSchedule.td",
        "llvm/lib/Target/MetaXGPU/TableGenSrc/MetaXGPURegisterInfo.td",
        "llvm/lib/Target/MetaXGPU/TableGenSrc/MetaXGPUInstructionInfo.td",
        "llvm/lib/Target/MetaXGPU/MetaXGPUSubtarget.h",
        "llvm/lib/Target/MetaXGPU/MetaXGPUSubtarget.cpp",
        "llvm/lib/Target/MetaXGPU/Utils/MetaXGPUBaseInfo.h",
        "llvm/lib/Target/MetaXGPU/Utils/MetaXGPUBaseInfo.cpp",
        "llvm/lib/Target/MetaXGPU/insert_arrive.rst",
        str(ADDRSPACE_REL),
    ] + [
        f"llvm/lib/Target/MetaXGPU/TableGenSrc/Instructions/{filename}"
        for _, _, filename, _ in ENCODINGS
    ]

    data = {
        "schema_version": 1,
        "source": {
            "backend": "llvm/lib/Target/MetaXGPU",
            "generated_by": "tools/xcore_isa/extract_metaxgpu_backend.py",
            "excel_extract": str(EXCEL_JSON_REL),
            "excel_workbook": {
                "path": excel_data["source"],
                "sha256": excel_data["source_sha256"],
            },
            "files": [
                {
                    "path": path,
                    "sha256": sha256(args.llvm_root / path),
                }
                for path in source_files
            ],
        },
        "scope": {
            "extracted_generations": ["xcore1000"],
            "not_extracted_generations": ["xcore1500", "xcore1600", "xcore2500"],
            "note": "Only xcore1000 is extracted; reserved generations are left blank.",
        },
        "generations": generations,
        "features": sorted(xcore1000_features, key=lambda item: item["option"]),
        "microarchitecture": microarchitecture,
        "scheduler": scheduler,
        "address_spaces": address_spaces,
        "async_counters": {
            "SLCNT": "scalar-memory (LDU) completion",
            "BSMCNT": "shared-memory (BSM) completion",
            "GVMCNT": "global/private/generic memory (GVM) completion",
            "EXPCNT": "export completion",
            "ASYNC": "asynchronous operation completion",
        },
        "arrive_rules": ARRIVE_RULES,
        "encodings": encodings,
        "instructions": merged,
        "cross_reference": {
            "excel_instruction_count": excel_data["instruction_count"],
            "llvm_instruction_count": len(llvm_instructions),
            "common_instruction_count": common_count,
            "name_aliases": aliases,
            "opcode_mismatches": opcode_mismatches,
            "llvm_only": [
                {
                    "encoding": row["encoding"],
                    "name": row["name"],
                    "opcode": row["opcode"],
                }
                for row in llvm_only
            ],
            "excel_only": [
                {
                    "encoding": row["encoding"],
                    "name": row["name"],
                    "opcode": row["opcode"],
                    "note": row["note"],
                }
                for row in excel_only
            ],
            "duplicate_opcode_groups": duplicate_opcode_groups(merged),
        },
        "device_config_cross_check": device_config_cross_check(
            REPO_ROOT, microarchitecture
        ),
    }

    json_text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"

    csv_buffer = io.StringIO()
    writer = csv.writer(csv_buffer, lineterminator="\n")
    writer.writerow(
        [
            "encoding",
            "encoding_id",
            "name",
            "opcode",
            "sources",
            "excel_opcode",
            "llvm_class",
            "llvm_records",
            "variants",
            "note",
        ]
    )
    for row in merged:
        llvm = row["llvm"]
        writer.writerow(
            [
                row["encoding"],
                row["encoding_id"],
                row["name"],
                row["opcode"],
                "+".join(row["sources"]),
                row["excel"]["opcode"] if row["excel"] else "",
                llvm["class"] if llvm else "",
                ";".join(llvm["records"]) if llvm else "",
                ";".join(variant["label"] for variant in llvm["variants"])
                if llvm
                else "",
                row["note"],
            ]
        )
    csv_text = csv_buffer.getvalue()

    doc_text = make_doc(data) + "\n"

    outputs = {
        OUT_JSON_REL: json_text,
        OUT_CSV_REL: csv_text,
        OUT_DOC_REL: doc_text,
    }

    if args.check:
        failed = False
        for relative, content in outputs.items():
            path = REPO_ROOT / relative
            if not path.exists():
                print(f"missing: {relative}", file=sys.stderr)
                failed = True
            elif path.read_text(encoding="utf-8") != content:
                print(f"out of date: {relative}", file=sys.stderr)
                failed = True
        return 1 if failed else 0

    for relative, content in outputs.items():
        path = REPO_ROOT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        print(f"wrote {relative}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
