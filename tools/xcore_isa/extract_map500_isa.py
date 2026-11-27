#!/usr/bin/env python3
"""Extract the MetaX MAP500 golden ISA workbook into machine-readable artefacts.

The workbook under docs/architecture/xcore1000/ is the source of truth for
xcore1000 instruction encodings. This script converts it into:

  * configs/isa/xcore1000/map500_isa_v1.5.json          (complete ISA data)
  * configs/isa/xcore1000/map500_isa_coverage.json      (coverage report)
  * configs/isa/xcore1000/map500_isa_index.csv          (flat index)
  * src/instruction/decode/xcore/internal/generated_xcore1000_isa_table.{h,cpp}
  * docs/architecture/xcore1000/isa/                    (readable reference)

Run after replacing the golden workbook:

  python3 tools/xcore_isa/extract_map500_isa.py

Use --check to verify that the committed artefacts are up to date without
writing files (suitable for CI).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import posixpath
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
DRAWING_NS = "{http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing}"
DRAWING_MAIN_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"

EXPECTED_ENCODING_IDS = {
    "STE1": 0,
    "STE2A": 1,
    "STE2B": 2,
    "LDU": 4,
    "MTE1": 5,
    "MTE2A": 6,
    "MTE2B": 7,
    "MTE2C": 8,
    "MTE3": 9,
    "BSM": 11,
    "GVM": 12,
}

EXPECTED_COUNTS = {
    "STE1": 69,
    "STE2A": 48,
    "STE2B": 19,
    "LDU": 7,
    "MTE1": 66,
    "MTE2A": 68,
    "MTE2B": 99,
    "MTE2C": 3,
    "MTE3": 40,
    "BSM": 56,
    "GVM": 97,
}

EXPECTED_INSTRUCTION_COUNT = 572
BASE_INSTRUCTION_SIZE_BYTES = 8
SHFL_COMPATIBLE_ENCODINGS = {"MTE1", "MTE2A", "MTE2B"}

SEMANTIC_FAMILY_NAMES = [
    "Unknown",
    "ScalarAlu",
    "ScalarCompare",
    "ScalarMemory",
    "VectorAlu",
    "VectorCompare",
    "VectorMemory",
    "LocalDataShare",
    "Mask",
    "Branch",
    "Sync",
    "Special",
    "Tensor",
]

SEGMENT_NAMES = ["None", "Generic", "Private", "Global"]


# ---------------------------------------------------------------------------
# Workbook parsing
# ---------------------------------------------------------------------------


def column_index(ref: str) -> int:
    match = re.match(r"([A-Z]+)", ref or "")
    if not match:
        return -1
    index = 0
    for char in match.group(1):
        index = index * 26 + (ord(char) - 64)
    return index - 1


def load_shared_strings(workbook: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in workbook.namelist():
        return []
    root = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
    strings: list[str] = []
    for item in root.findall(f"{NS}si"):
        strings.append("".join(node.text or "" for node in item.iter(f"{NS}t")))
    return strings


def cell_value(cell: ET.Element, shared: list[str]) -> str:
    cell_type = cell.get("t")
    if cell_type == "inlineStr":
        inline = cell.find(f"{NS}is")
        if inline is None:
            return ""
        return "".join(node.text or "" for node in inline.iter(f"{NS}t"))
    value = cell.find(f"{NS}v")
    if value is None:
        return ""
    text = value.text or ""
    if cell_type == "s" and text.isdigit():
        index = int(text)
        return shared[index] if index < len(shared) else text
    return text


def sheet_rows(workbook: zipfile.ZipFile, sheet_path: str, shared: list[str]) -> list[dict[int, str]]:
    root = ET.fromstring(workbook.read(sheet_path))
    raw_rows: list[dict[int, str]] = []
    for row in root.findall(f".//{NS}sheetData/{NS}row"):
        cells: dict[int, str] = {}
        last_index = -1
        for cell in row.findall(f"{NS}c"):
            index = column_index(cell.get("r", ""))
            if index < 0:
                index = last_index + 1
            last_index = index
            value = cell_value(cell, shared)
            if value != "":
                cells[index] = value
        raw_rows.append(cells)

    # Some sheets start at column B. Normalize each sheet so the first used
    # column is 0; this keeps the field parsers independent of worksheet layout.
    min_column = min((index for cells in raw_rows for index in cells), default=0)
    return [
        {index - min_column: value for index, value in cells.items()}
        for cells in raw_rows
    ]


def sheet_paths(workbook: zipfile.ZipFile) -> dict[str, str]:
    wb = ET.fromstring(workbook.read("xl/workbook.xml"))
    rels = ET.fromstring(workbook.read("xl/_rels/workbook.xml.rels"))
    rel_targets = {rel.get("Id"): rel.get("Target") for rel in rels}
    paths: dict[str, str] = {}
    for sheet in wb.find(f"{NS}sheets"):
        rel_id = sheet.get(f"{REL_NS}id")
        target = rel_targets.get(rel_id, "")
        if target and not target.startswith("xl/"):
            target = "xl/" + target.lstrip("/")
        paths[sheet.get("name")] = target
    return paths


def parse_bit_range(text: str) -> tuple[int, int] | None:
    match = re.search(r"\[(\d+)(?::(\d+))?\]", text)
    if not match:
        return None
    high = int(match.group(1))
    low = int(match.group(2)) if match.group(2) is not None else high
    if low > high:
        low, high = high, low
    return high, low


def parse_encodings(rows: list[dict[int, str]]) -> list[dict]:
    sections: list[dict] = []
    current: dict | None = None
    last_field: dict | None = None
    for cells in rows:
        name = cells.get(0, "").strip()
        second = cells.get(1, "").strip()
        has_third = 2 in cells
        is_header = (
            name
            and second
            and not has_third
            and " " not in name
            and name != "Field Name"
        )
        if is_header:
            current = {"name": name, "description": second, "fields": [], "tables": [], "_table": None}
            sections.append(current)
            last_field = None
            continue
        if name == "Field Name":
            last_field = None
            continue
        if current is None:
            continue
        if name and second and has_third:
            bit_range = parse_bit_range(second)
            if bit_range is None:
                if current.get("_table") is None:
                    current["_table"] = {
                        "headers": [name, second, cells.get(2, "").strip()],
                        "rows": [],
                    }
                    current["tables"].append(current["_table"])
                else:
                    current["_table"]["rows"].append(
                        [name, second, cells.get(2, "").strip()]
                    )
                continue
            high, low = bit_range
            current["_table"] = None
            field = {
                "name": name,
                "bits": second,
                "hi": high,
                "lo": low,
                "description": cells.get(2, "").strip(),
                "values_ref": "",
                "values": [],
            }
            current["fields"].append(field)
            last_field = field
            continue
        # Field value tables (e.g. source-register code maps) follow the field
        # row with an empty name column.
        if last_field is not None and not name and second and has_third:
            last_field["values"].append(
                {
                    "code": second,
                    "description": cells.get(2, "").strip(),
                }
            )
        elif last_field is not None and not name and not second and has_third:
            if last_field["values"]:
                last_field["values"][-1]["description"] += " " + cells.get(2, "").strip()
            else:
                last_field["description"] += " " + cells.get(2, "").strip()

    for section in sections:
        encoding_field = next(
            (field for field in section["fields"] if field["name"].upper() == "ENCODING"),
            None,
        )
        section["encoding_id"] = None
        if encoding_field is None:
            continue
        match = re.search(r"4'b([01]{4})", encoding_field["description"])
        if match:
            section["encoding_id"] = int(match.group(1), 2)

    by_name = {section["name"]: section for section in sections}

    for section in sections:
        source_name = None
        if "SSRC0" in [field["name"] for field in section["fields"]]:
            source_name = "SSRC0"
        elif "SRC0" in [field["name"] for field in section["fields"]]:
            source_name = "SRC0"
        if source_name is None:
            continue
        source_field = next(field for field in section["fields"] if field["name"] == source_name)
        for field in section["fields"]:
            if field is source_field or not field["values"]:
                continue
            field["values_ref"] = source_name
        # Fields whose descriptions say "same as SRC0/SSRC0" reuse the table.
        for field in section["fields"]:
            if field is source_field:
                continue
            if field["name"] in ("SSRC1", "SRC1", "SRC2") and not field["values"]:
                if section["name"] in ("STE2A", "STE2B", "MTE2A", "MTE2B", "MTE3"):
                    field["values_ref"] = source_name

    # Keep the source-modifier layout available for docs, but it is not a
    # primary instruction encoding.
    if "S0_MODIFIER" in by_name:
        by_name["S0_MODIFIER"]["encoding_id"] = None
    for section in sections:
        section.pop("_table", None)
    return sections


def parse_instructions(rows: list[dict[int, str]]) -> list[dict]:
    records: list[dict] = []
    current: dict | None = None
    for cells in rows:
        name = cells.get(0, "").strip()
        encoding = cells.get(1, "").strip()
        opcode_text = cells.get(2, "").strip()
        description = cells.get(3, "")
        if name.lower() == "name" and encoding.lower() == "encoding":
            continue
        if name and encoding and opcode_text:
            try:
                opcode = int(opcode_text)
            except ValueError as error:
                raise SystemExit(f"invalid opcode {opcode_text!r} for {name}") from error
            current = {
                "name": name,
                "encoding": encoding,
                "opcode": opcode,
                "size_bytes": BASE_INSTRUCTION_SIZE_BYTES,
                "syntax": "",
                "pseudocode": [],
            }
            records.append(current)
            if description.strip():
                current["pseudocode"].append(description.strip())
            continue
        if current is not None and description.strip():
            current["pseudocode"].append(description.strip())

    for record in records:
        if record["pseudocode"]:
            record["syntax"] = record["pseudocode"][0]
    return records


def parse_overview(rows: list[dict[int, str]]) -> tuple[dict[str, int], int | None]:
    counts: dict[str, int] = {}
    total: int | None = None
    name_column = next(
        (
            column
            for cells in rows
            for column, value in cells.items()
            if value.strip() == "总计"
        ),
        None,
    )
    if name_column is None:
        return counts, total
    for cells in rows:
        name = cells.get(name_column, "").strip()
        count_text = cells.get(name_column + 1, "").strip()
        if not name or not count_text.isdigit():
            continue
        if name == "总计":
            total = int(count_text)
            break
        counts[name] = int(count_text)
    return counts, total


def parse_opcode_ranges(rows: list[dict[int, str]], encoding_names: set[str]) -> list[dict]:
    ranges: list[dict] = []
    seen: set[tuple[str, int, int, int]] = set()
    for cells in rows:
        for column, value in cells.items():
            name = value.strip()
            if name not in encoding_names:
                continue
            base_text = cells.get(column + 1, "").strip()
            range_text = cells.get(column + 2, "").strip()
            match = re.match(r"(\d+)\s*~\s*(\d+)", range_text)
            if not base_text.isdigit() or not match:
                continue
            entry = {
                "encoding": name,
                "base": int(base_text),
                "min_global": int(match.group(1)),
                "max_global": int(match.group(2)),
            }
            key = (entry["encoding"], entry["base"], entry["min_global"], entry["max_global"])
            if key not in seen:
                seen.add(key)
                ranges.append(entry)
    ranges.sort(key=lambda entry: entry["base"])
    return ranges


def parse_operands(rows: list[dict[int, str]]) -> list[dict]:
    groups: list[dict] = []
    current: dict | None = None
    for cells in rows:
        grammar = cells.get(0, "").strip()
        term = cells.get(1, "").strip()
        description = cells.get(2, "").strip()
        if grammar.endswith("::="):
            current = {"grammar": grammar, "terms": []}
            groups.append(current)
            continue
        if current is not None and term:
            current["terms"].append({"term": term, "description": description})
    return groups


def parse_mma_names(rows: list[dict[int, str]]) -> list[dict]:
    layouts: list[dict] = []
    for row_index, cells in enumerate(rows):
        name = cells.get(0, "").strip()
        if not name.startswith("MMA_"):
            continue
        notes = list(
            dict.fromkeys(
                value.strip()
                for column, value in sorted(cells.items())
                if column != 0 and value.strip()
            )
        )
        layouts.append(
            {
                "name": name.rstrip(),
                "row0": row_index,
                "notes": notes,
                "images": [],
            }
        )
    return layouts


# ---------------------------------------------------------------------------
# Semantic classification
# ---------------------------------------------------------------------------

STE1_SPECIAL = {
    "GET_PC",
    "SET_PC",
    "RFT",
    "ENDK",
    "KILL",
    "HALT",
    "SLEEP",
    "SET_PRIO",
    "TRAP",
    "INV_IL1",
    "STRACE_ST",
    "SET_REL_IDX",
    "SET_REL_OFF",
    "SET_REL_MOD",
    "MSG",
    "CALL",
    "SNOP",
    "GET_HWREG",
}


def derive_semantic_family(encoding: str, mnemonic: str) -> str:
    if encoding == "STE1":
        if mnemonic.startswith("BRA"):
            return "Branch"
        if mnemonic in ("BARRIER", "ARRIVE"):
            return "Sync"
        if "XMSK" in mnemonic:
            return "Mask"
        if mnemonic in STE1_SPECIAL:
            return "Special"
        return "ScalarAlu"
    if encoding == "STE2A":
        return "Special" if mnemonic == "SET_HWREG" else "ScalarAlu"
    if encoding == "STE2B":
        return "Special" if mnemonic == "SET_REL_ON" else "ScalarCompare"
    if encoding == "LDU":
        return "ScalarMemory"
    if encoding in ("MTE1", "MTE2A", "MTE2C"):
        return "VectorAlu"
    if encoding == "MTE2B":
        return "VectorCompare"
    if encoding == "MTE3":
        return "Tensor" if mnemonic.startswith("MMA_") else "VectorAlu"
    if encoding == "BSM":
        return "LocalDataShare"
    if encoding == "GVM":
        return "VectorMemory"
    return "Unknown"


def derive_segment(encoding: str, mnemonic: str) -> str:
    if encoding != "GVM":
        return "None"
    if mnemonic.startswith(("LDX", "STX")) or mnemonic.startswith("ATOM_GENERIC"):
        return "Generic"
    if mnemonic.startswith(("LDP", "STP")):
        return "Private"
    if mnemonic.startswith(("LDG", "STG")) or mnemonic.startswith("ATOM_GLOBAL"):
        return "Global"
    return "None"



# ---------------------------------------------------------------------------
# Opcode classification and operand schema
# ---------------------------------------------------------------------------

DATA_TYPE_ORDER = [
    "B8", "B16", "B32", "B64", "B96", "B128", "B256",
    "U8", "U16", "U24", "U32", "U64",
    "I8", "I16", "I24", "I32", "I64",
    "F16", "F32", "F64", "BF16", "TF32", "TF64",
    "U12", "I12", "U13", "I13", "U21", "I21",
]
DATA_TYPE_BITS = {
    "B256": 256, "B128": 128, "B96": 96, "B64": 64, "B32": 32, "B16": 16, "B8": 8,
    "U64": 64, "U32": 32, "U24": 24, "U16": 16, "U8": 8,
    "I64": 64, "I32": 32, "I24": 24, "I16": 16, "I8": 8,
    "F64": 64, "F32": 32, "F16": 16, "BF16": 16, "TF32": 32, "TF64": 64,
    "U21": 21, "I21": 21, "U13": 13, "I13": 13, "U12": 12, "I12": 12,
}
DATA_TYPE_MASK_BIT = {name: index for index, name in enumerate(DATA_TYPE_ORDER)}
TYPE_PATTERN_ORDER = sorted(DATA_TYPE_BITS, key=len, reverse=True)
TYPE_RE = re.compile("|".join(TYPE_PATTERN_ORDER))
OPERAND_POSITION_RE = re.compile(r"(D\d+|S\d+|K)\s*:\s*")

OPCODE_CLASS_NAMES = [
    "Other", "Move", "Arithmetic", "MinMax", "Bitwise", "Shift", "Bitfield",
    "BitManip", "Conversion", "Rounding", "UnaryMath", "Division", "Select",
    "Permute", "Compare", "Load", "Store", "Atomic", "CacheControl", "Branch",
    "Call", "Control", "Special", "Barrier", "Arrive", "Mask", "Timer", "Mma",
]


def find_data_types(text: str) -> list[str]:
    found: list[str] = []
    for match in TYPE_RE.findall(text.upper()):
        if match not in found:
            found.append(match)
    return found


def access_multiplier(name: str) -> int:
    if name.upper().startswith("MMA_"):
        return 1
    match = re.search(r"X(\d+)$", name.upper())
    return int(match.group(1)) if match else 1


def normalize_operand_type(text: str) -> tuple[str, int]:
    text = text.strip()
    packed = 1
    if text.startswith("2*"):
        packed = 2
        text = text[2:]
    match = TYPE_RE.search(text.upper())
    return (match.group(0) if match else text, packed)


def parse_syntax_operands(syntax: str) -> list[str]:
    parts = syntax.split(None, 1)
    if len(parts) < 2:
        return []
    return [part.strip() for part in parts[1].split(",") if part.strip()]


def parse_operand_schema(pseudocode: list[str], syntax_operands: list[str] | None = None) -> list[dict]:
    positions: dict[str, dict] = {}
    for line in pseudocode:
        matches = list(OPERAND_POSITION_RE.finditer(line))
        for index, match in enumerate(matches):
            start = match.end()
            end = matches[index + 1].start() if index + 1 < len(matches) else len(line)
            text = line[start:end].strip()
            if not text:
                continue
            parts = [part.strip() for part in text.split(",", 1)]
            kind_name = parts[0]
            raw_type = parts[1] if len(parts) > 1 else ""
            if not raw_type and TYPE_RE.fullmatch(kind_name.upper()):
                raw_type = kind_name
                kind_name = ""
            position = match.group(1)
            if position in positions:
                continue
            packed = 2 if "(pair)" in kind_name else 1
            data_type, type_packed = normalize_operand_type(raw_type)
            packed = max(packed, type_packed)
            count_match = re.search(r"\[(\d+)\]", kind_name + " " + raw_type)
            if count_match:
                register_count = int(count_match.group(1))
            elif any(token in kind_name.lower() for token in ("cmsk", "xmsk", "dst_cmp", "md", "prvt")):
                register_count = 1
            elif any(token in kind_name.lower() for token in ("imm", "lconst", "literal", "number", "inline")):
                register_count = 1
            elif data_type in DATA_TYPE_BITS:
                register_count = max(1, DATA_TYPE_BITS[data_type] // 32) * packed
            else:
                register_count = packed
            lower_kind = kind_name.lower()
            if any(token in lower_kind for token in ("imm", "lconst", "literal", "number", "inline")):
                kind = "Immediate"
            elif "pred" in lower_kind:
                kind = "Predicate"
            elif any(token in lower_kind for token in ("cmsk", "xmsk", "dst_cmp")):
                kind = "MaskReg"
            elif lower_kind.startswith(("sdst", "streg", "ssrc", "sreg")):
                kind = "ScalarReg"
            elif lower_kind.startswith(("mtreg", "rdst", "rsrc", "src")):
                kind = "VectorReg"
            elif lower_kind in ("md", "prvt_lo", "prvt_hi") or lower_kind.startswith("t"):
                kind = "SpecialReg"
            else:
                kind = "Unknown"
            role = "Dest" if position.startswith("D") else ("Constant" if position.startswith("K") else "Source")
            positions[position] = {
                "position": position,
                "role": role,
                "kind": kind,
                "kind_name": kind_name,
                "data_type": data_type,
                "register_count": register_count,
                "element_width_bits": DATA_TYPE_BITS.get(data_type, 0),
                "packed_count": packed,
            }
    order = {"D": 0, "S": 1, "K": 2}
    result = [
        positions[key]
        for key in sorted(
            positions,
            key=lambda item: (order.get(item[0], 9), int(item[1:]) if item[1:].isdigit() else 0),
        )
    ]
    if syntax_operands is not None and len(syntax_operands) == len(result):
        for operand, syntax_operand in zip(result, syntax_operands):
            operand["syntax_operand"] = syntax_operand
            count_match = re.search(r"\[(\d+)\]", syntax_operand)
            if count_match:
                operand["register_count"] = max(
                    operand["register_count"], int(count_match.group(1))
                )
    return result


def classify_instruction(record: dict) -> dict:
    name = record["name"]
    upper = name.upper()
    encoding = record["encoding"]
    operands = record["operands_structured"]
    types = find_data_types(upper)
    packed = 1
    if not upper.startswith("MMA_") and upper.startswith("PK_"):
        packed = 2
    packed = max(packed, access_multiplier(upper))
    for operand in operands:
        packed = max(packed, operand["packed_count"])

    info = {
        "category": "Other",
        "operation": name,
        "data_types": types,
        "element_width_bits": max((DATA_TYPE_BITS.get(t, 0) for t in types), default=0),
        "width_bits": 0,
        "packed_count": packed,
        "memory_segment": "None",
        "memory_kind": "",
        "is_memory": False,
        "is_atomic": False,
        "atomic_op": "",
        "atomic_return": False,
        "is_branch": False,
        "branch_kind": "",
        "is_sync": False,
        "sync_kind": "",
        "is_mask": False,
        "mask_kind": "",
        "is_tensor": False,
        "mma_shape": "",
        "mma_input_type": "",
        "mma_accum_type": "",
        "is_conversion": False,
        "conversion": "",
        "is_compare": False,
        "compare_predicate": "",
        "compare_type": "",
        "is_control": False,
        "control_kind": "",
        "is_special": False,
        "special_kind": "",
        "is_timer": False,
        "timer_kind": "",
        "is_scalar": encoding in ("STE1", "STE2A", "STE2B", "LDU"),
        "is_vector": encoding in ("MTE1", "MTE2A", "MTE2B", "MTE2C", "MTE3", "BSM", "GVM"),
    }

    def set_class(category: str, operation: str) -> None:
        info["category"] = category
        info["operation"] = operation

    def finish(current: dict) -> dict:
        category = current["category"]
        if category in ("Control", "Branch", "Call", "Barrier", "Arrive", "CacheControl"):
            current["element_width_bits"] = 0
            current["width_bits"] = 0
        elif category != "Mma":
            if current["element_width_bits"] == 0:
                current["element_width_bits"] = max(
                    (operand["element_width_bits"] for operand in operands), default=0
                )
            current["width_bits"] = current["element_width_bits"] * packed
        if not current["data_types"]:
            current["data_types"] = sorted(
                {
                    operand["data_type"]
                    for operand in operands
                    if operand["data_type"] in DATA_TYPE_BITS
                }
            )
        no_width_categories = (
            "Control", "Branch", "Call", "Barrier", "Arrive", "CacheControl", "Mma",
        )
        if current["element_width_bits"] == 0 and category not in no_width_categories:
            current["element_width_bits"] = max(
                (DATA_TYPE_BITS.get(t, 0) for t in current["data_types"]), default=0
            )
            current["width_bits"] = current["element_width_bits"] * packed
        current["operand_count"] = len(operands) if operands else len(record["syntax_operands"])
        current["destination_count"] = sum(
            1 for operand in operands if operand["role"] == "Dest"
        )
        current["source_count"] = sum(
            1 for operand in operands if operand["role"] == "Source"
        )
        current["has_immediate"] = any(
            operand["kind"] == "Immediate" for operand in operands
        )
        current["has_literal"] = any(
            token in operand["kind_name"].lower()
            for operand in operands
            for token in ("lconst", "literal")
        )
        current["has_mask_operand"] = any(
            operand["kind"] == "MaskReg" for operand in operands
        )
        return current

    # Tensor
    match = re.match(r"MMA_(?:([A-Z0-9]+)_)?16X16X(\d+)([A-Z0-9]+)$", upper)
    if match:
        prefix, depth, suffix = match.group(1), match.group(2), match.group(3)
        accumulator = prefix if prefix in ("F32", "F64", "I32") else (
            "F64" if suffix in ("F64", "TF64") else "F32"
        )
        data_types = []
        for value in (suffix, accumulator):
            if value not in data_types:
                data_types.append(value)
        set_class("Mma", f"Mma16x16x{depth}{suffix}")
        info.update(
            data_types=data_types,
            is_tensor=True,
            mma_shape=f"16x16x{depth}",
            mma_input_type=suffix,
            mma_accum_type=accumulator,
            element_width_bits=DATA_TYPE_BITS.get(accumulator, 32),
            width_bits=DATA_TYPE_BITS.get(accumulator, 32),
        )
        return finish(info)

    # Memory
    segments = {"X": "Generic", "P": "Private", "G": "Global"}
    if encoding == "GVM":
        if upper.startswith(("LDX", "LDP", "LDG")):
            set_class("Load", "Load")
            info.update(is_memory=True, memory_kind="Load", memory_segment=segments[upper[2]])
        elif upper.startswith(("STX", "STP", "STG")):
            set_class("Store", "Store")
            info.update(is_memory=True, memory_kind="Store", memory_segment=segments[upper[2]])
        elif upper.startswith("ATOM_"):
            match = re.match(r"ATOM_(GENERIC|GLOBAL)_([A-Z0-9_]+)", upper)
            location, operation = match.group(1), match.group(2)
            operation_name = "".join(part.capitalize() for part in operation.split("_"))
            set_class("Atomic", "Atomic" + operation_name)
            info.update(
                is_memory=True,
                memory_kind="Atomic",
                memory_segment="Generic" if location == "GENERIC" else "Global",
                is_atomic=True,
                atomic_op=operation_name,
                atomic_return=True,
            )
        elif upper in ("INV_VL1", "INV_L2", "WB_L2"):
            operation = {"INV_VL1": "InvalidateVL1", "INV_L2": "InvalidateL2", "WB_L2": "WritebackL2"}[upper]
            set_class("CacheControl", operation)
            info.update(is_memory=True, memory_kind="Cache", memory_segment="Global")
    elif encoding == "BSM":
        if upper.startswith("LDS"):
            set_class("Load", "Load")
            info.update(is_memory=True, memory_kind="Load", memory_segment="Shared")
        elif upper.startswith("STS"):
            set_class("Store", "Store")
            info.update(is_memory=True, memory_kind="Store", memory_segment="Shared")
        elif upper.startswith(("SM_PERM", "SM_BPERM")):
            operation = "SharedBitPermute" if "BPERM" in upper else "SharedPermute"
            set_class("Permute", operation)
            info.update(is_memory=True, memory_kind="SharedPermute", memory_segment="Shared")
        elif upper.startswith("SM_"):
            remainder = re.sub(r"^SM_", "", upper)
            returns = "_RET_" in remainder
            remainder = remainder.replace("_RET_", "_").strip("_")
            operation = "".join(part.capitalize() for part in remainder.split("_"))
            set_class("Atomic", "Atomic" + operation)
            info.update(
                is_memory=True,
                memory_kind="Atomic",
                memory_segment="Shared",
                is_atomic=True,
                atomic_op=operation,
                atomic_return=returns,
            )
    elif encoding == "LDU":
        if upper.startswith("LDU_"):
            set_class("Load", "Load")
            info.update(is_memory=True, memory_kind="Load", memory_segment="Scalar")
        elif upper.startswith("INV_"):
            set_class("CacheControl", "InvalidateScalarL1")
            info.update(is_memory=True, memory_kind="Cache", memory_segment="Scalar")
        elif upper.startswith("GET_TIME"):
            set_class("Timer", "GetTime")
            info.update(is_timer=True, timer_kind="GetTime")
        elif upper.startswith("GET_REALTIME"):
            set_class("Timer", "GetRealtime")
            info.update(is_timer=True, timer_kind="GetRealtime")

    if info["category"] != "Other":
        return finish(info)

    # Control flow / sync / masks
    control = {
        "ENDK": "End", "KILL": "Kill", "HALT": "Halt", "SLEEP": "Sleep",
        "TRAP": "Trap", "GET_PC": "GetPc", "SET_PC": "SetPc",
        "RFT": "ReturnFromTrap", "SNOP": "Nop", "SET_PRIO": "SetPriority",
    }
    special = {
        "MSG": "Message", "STRACE_ST": "TraceStore", "GET_HWREG": "GetHwReg",
        "SET_HWREG": "SetHwReg", "SET_REL_IDX": "SetRelativeIndex",
        "SET_REL_OFF": "SetRelativeOffset", "SET_REL_MOD": "SetRelativeMode",
        "SET_REL_ON": "SetRelativeOn",
    }
    if upper == "CALL":
        set_class("Call", "Call")
        info.update(is_branch=True, branch_kind="Call")
    elif upper.startswith("BRA"):
        kind = "Unconditional"
        for token, label in (
            ("_SMSKZ", "SmskZero"), ("_SMSKS", "SmskSet"),
            ("_CMSKZ", "CmskZero"), ("_CMSKS", "CmskSet"),
            ("_XMSKZ", "XmskZero"), ("_XMSKS", "XmskSet"),
        ):
            if token in upper:
                kind = label
                break
        set_class("Branch", "Branch" + kind)
        info.update(is_branch=True, branch_kind=kind)
    elif upper == "BARRIER":
        set_class("Barrier", "Barrier")
        info.update(is_sync=True, sync_kind="Barrier")
    elif upper == "ARRIVE":
        set_class("Arrive", "Arrive")
        info.update(is_sync=True, sync_kind="Arrive")
    elif upper in control:
        set_class("Control", control[upper])
        info.update(is_control=True, control_kind=control[upper])
    elif upper in special:
        set_class("Special", special[upper])
        info.update(is_special=True, special_kind=special[upper])
    elif upper == "INV_IL1":
        set_class("CacheControl", "InvalidateInstructionL1")
        info.update(is_memory=True, memory_kind="Cache")
    elif "XMSK" in upper:
        operation = "Xmsk"
        for token, label in (
            ("ANDN1_", "Andn1"), ("ANDN_", "Andn"), ("ORN_", "Orn"),
            ("NAND_", "Nand"), ("NOR_", "Nor"), ("XNOR_", "Xnor"),
            ("AND_", "And"), ("OR_", "Or"), ("XOR_", "Xor"),
        ):
            if token in upper:
                operation = "Xmsk" + label
                break
        set_class("Mask", operation)
        info.update(is_mask=True, mask_kind=operation)
    elif upper.startswith(("CMP_", "SCMP_", "SBCMP")):
        predicate = ""
        for token in ("NEQ", "NGE", "NLG", "NGT", "NLE", "NLT", "LT", "LE", "LG", "GT", "GE", "EQ", "NE", "O", "U", "T", "F"):
            if f"_{token}_" in upper or upper.endswith("_" + token):
                predicate = token
                break
        if upper.startswith("SBCMPZ"):
            predicate = "Zero"
        elif upper.startswith("SBCMPS"):
            predicate = "Set"
        set_class("Compare", "Compare" + predicate.capitalize())
        info.update(
            is_compare=True,
            compare_predicate=predicate,
            compare_type=types[0] if types else "",
        )
    elif upper.startswith("KINDOF"):
        set_class("Compare", "Classify")
        info.update(is_compare=True, compare_predicate="Classify", compare_type=types[0] if types else "")
    elif upper.startswith("CVT_"):
        match = re.search(r"CVT_(?:PK_)?([A-Z0-9]+?)TO([A-Z0-9]+)", upper)
        operation = f"Convert{match.group(1)}To{match.group(2)}" if match else (
            "PackNormalize" if "PKNORM" in upper else "Convert"
        )
        set_class("Conversion", operation)
        info.update(is_conversion=True, conversion=operation)
    elif upper.startswith(("TRUNC_", "CEIL_", "RNDNE_", "FLOOR_")):
        operation = {
            "TRUNC_": "Truncate", "CEIL_": "Ceil",
            "RNDNE_": "RoundNearest", "FLOOR_": "Floor",
        }[next(token for token in ("TRUNC_", "CEIL_", "RNDNE_", "FLOOR_") if upper.startswith(token))]
        set_class("Rounding", operation)
    elif upper.startswith("FRACT_"):
        set_class("UnaryMath", "Fract")
    elif upper.startswith(("EXP_", "LOG_", "RCP", "RSQ", "SQRT_", "SIN_", "COS_", "GET_EXP", "GET_MANT")):
        for token, label in (
            ("GET_EXP", "GetExponent"), ("GET_MANT", "GetMantissa"),
            ("EXP_", "Exp"), ("LOG_", "Log"), ("RCPI", "RcpI"), ("RCP", "Rcp"),
            ("RSQ", "Rsq"), ("SQRT", "Sqrt"), ("SIN", "Sin"), ("COS", "Cos"),
        ):
            if upper.startswith(token):
                set_class("UnaryMath", label)
                break
    elif upper.startswith("DIV_"):
        operation = {
            "DIV_FIXUP": "DivideFixup", "DIV_SCALE": "DivideScale", "DIV_FMAS": "DivideFmas",
        }.get(next(token for token in ("DIV_FIXUP", "DIV_SCALE", "DIV_FMAS") if upper.startswith(token)), "Divide")
        set_class("Division", operation)
    elif upper.startswith("RFL_"):
        set_class("Move", "ReadLane")
    elif upper.startswith("RL_"):
        set_class("Move", "ReadLane")
    elif upper.startswith("WL_"):
        set_class("Move", "WriteLane")
    elif upper.startswith(("SMOVRS", "SMOVRD")):
        set_class("Move", "MoveRelative")
    elif upper.startswith("SCMOV"):
        set_class("Move", "ConditionalMove")
    elif upper.startswith(("SMOV", "MOV_")):
        set_class("Move", "Move")
    elif "CSEL" in upper:
        set_class("Select", "Select")
    elif upper.startswith("PI_SEG_SEL"):
        set_class("Select", "PartialSegmentSelect")
    elif upper.startswith(("PERM_", "BPERMUTE")):
        set_class("Permute", "BitPermute" if "BPERM" in upper else "Permute")
    elif upper.startswith("SWAP_"):
        set_class("Permute", "Swap")
    elif upper.startswith("ALIGNBIT"):
        set_class("Bitfield", "AlignBits")
    elif upper.startswith("ALIGNBYTE"):
        set_class("Bitfield", "AlignBytes")
    elif upper.startswith("SSEXT_"):
        set_class("Bitfield", "SignExtend")
    elif upper.startswith("BFE"):
        set_class("Bitfield", "BitFieldExtract")
    elif upper.startswith("BFI"):
        set_class("Bitfield", "BitFieldInsert")
    elif upper.startswith(("BFM", "SBFM")):
        set_class("Bitfield", "BitFieldMask")
    elif upper.startswith("SBFE"):
        set_class("Bitfield", "SignedBitFieldExtract")
    elif upper.startswith("SBSZ"):
        set_class("Bitfield", "BitSetZero")
    elif upper.startswith("SBSS"):
        set_class("Bitfield", "BitSetOne")
    elif upper.startswith(("SBCZ", "SBCS")):
        set_class("BitManip", "CountZero" if upper.startswith("SBCZ") else "CountOne")
    elif upper.startswith("SFFZ"):
        set_class("BitManip", "FindFirstZero")
    elif upper.startswith("SFFS"):
        set_class("BitManip", "FindFirstSet")
    elif upper.startswith(("SCLZ", "CLZH")):
        set_class("BitManip", "CountLeadingZero")
    elif upper.startswith(("SCLS", "CLZL")):
        set_class("BitManip", "CountLeadingOne")
    elif upper.startswith("BCNT"):
        set_class("BitManip", "BitCount")
    elif upper.startswith("MBCNT"):
        set_class("BitManip", "MaskedBitCount")
    elif upper.startswith(("BFREV", "SBREV")):
        set_class("BitManip", "ReverseBits")
    elif upper.startswith(("SHL_ADD", "ADD_SHL", "SHL1_ADD", "SHL2_ADD", "SHL3_ADD", "SHL4_ADD")):
        set_class("Arithmetic", "FusedShiftAdd")
    elif upper.startswith(("SHL_OR", "AND_OR", "OR3_", "AND_XOR", "XOR_XOR")):
        set_class("Bitwise", "FusedLogic")
    elif upper.startswith(("SHL", "SSHL")):
        set_class("Shift", "ShiftLeft")
    elif upper.startswith(("SHR", "SSHR")):
        set_class("Shift", "ShiftRight")
    elif upper.startswith(("ASHR", "SASHR")):
        set_class("Shift", "ArithmeticShiftRight")
    elif upper.startswith(("SMIN", "MIN")):
        set_class("MinMax", "Min")
    elif upper.startswith(("SMAX", "MAX")):
        set_class("MinMax", "Max")
    elif upper.startswith(("SAND", "ANDN", "AND")):
        set_class("Bitwise", "Andn" if upper.startswith("ANDN") else "And")
    elif upper.startswith(("SOR", "ORN", "OR")):
        set_class("Bitwise", "Orn" if upper.startswith("ORN") else "Or")
    elif upper.startswith(("SXOR", "XOR")):
        set_class("Bitwise", "Xor")
    elif upper.startswith(("XNOR", "SNXOR")):
        set_class("Bitwise", "Xnor")
    elif upper.startswith(("SNAND", "NAND")):
        set_class("Bitwise", "Nand")
    elif upper.startswith(("SNOR", "NOR")):
        set_class("Bitwise", "Nor")
    elif upper.startswith(("SNOT", "NOT")):
        set_class("Bitwise", "Not")
    elif upper.startswith("PK_FMA"):
        set_class("Arithmetic", "PackedFma")
    elif upper.startswith(("SAD_", "MSAD_", "QSAD_", "MQSAD_")):
        set_class("Arithmetic", "SumAbsDiff")
    elif upper.startswith("LERP"):
        set_class("Arithmetic", "Lerp")
    elif upper.startswith(("SADDC", "ADDC_CO", "SADD_CO", "ADD_CO")):
        set_class("Arithmetic", "AddCarry")
    elif upper.startswith(("SSUBB", "SUBB_CO", "SSUB_CO", "SUB_CO")):
        set_class("Arithmetic", "SubBorrow")
    elif upper.startswith(("SADD", "ADD")):
        set_class("Arithmetic", "Add")
    elif upper.startswith(("SSUB", "SUB")):
        set_class("Arithmetic", "Sub")
    elif upper.startswith(("SMUL_HI", "MUL_HI")):
        set_class("Arithmetic", "MulHigh")
    elif upper.startswith(("SMUL", "MUL")):
        set_class("Arithmetic", "Mul")
    elif upper.startswith(("FMAC", "FMA", "FMKA", "FMAK", "FMKS")):
        set_class("Arithmetic", "Fma")
    elif upper.startswith("MAD"):
        set_class("Arithmetic", "Mad")
    elif upper.startswith("XADD"):
        set_class("Arithmetic", "Add")
    elif upper.startswith("EXPADD"):
        set_class("Arithmetic", "ExpAdd")

    return finish(info)


def data_type_mask(types: list[str]) -> int:
    mask = 0
    for name in types:
        bit = DATA_TYPE_MASK_BIT.get(name)
        if bit is not None:
            mask |= 1 << bit
    return mask


# ---------------------------------------------------------------------------
# Coverage and validation
# ---------------------------------------------------------------------------


def compute_field_coverage(encodings: list[dict]) -> dict[str, dict]:
    coverage: dict[str, dict] = {}
    all_bits = (1 << 64) - 1
    for encoding in encodings:
        if encoding["encoding_id"] is None:
            continue
        covered = 0
        for field in encoding["fields"]:
            mask = ((1 << (field["hi"] - field["lo"] + 1)) - 1) << field["lo"]
            covered |= mask
        missing = all_bits & ~covered
        missing_ranges: list[str] = []
        index = 0
        while index < 64:
            if (missing >> index) & 1:
                start = index
                while index < 64 and (missing >> index) & 1:
                    index += 1
                missing_ranges.append(f"[{index - 1}:{start}]" if index - 1 != start else f"[{start}]")
            else:
                index += 1
        coverage[encoding["name"]] = {
            "covered_bits": 64 - bin(missing).count("1"),
            "uncovered_bits": missing_ranges,
        }
    return coverage


def compute_coverage(encodings: list[dict], instructions: list[dict],
                     opcode_ranges: list[dict]) -> dict:
    ranges_by_encoding = {entry["encoding"]: entry for entry in opcode_ranges}
    family_counts = Counter(record["semantic_family"] for record in instructions)
    encoding_coverage: list[dict] = []
    duplicates: list[dict] = []
    duplicate_groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for record in instructions:
        duplicate_groups[(record["encoding"], record["opcode"])].append(record)
    for (encoding, opcode), records in sorted(duplicate_groups.items()):
        if len(records) <= 1:
            continue
        segments = {record["segment"] for record in records}
        duplicates.append(
            {
                "encoding": encoding,
                "opcode": opcode,
                "names": [record["name"] for record in records],
                "discriminator_field": "SEG" if len(segments) == len(records) else "",
                "discriminator_values": [
                    record["segment"] for record in records
                ],
            }
        )

    classification_counts = Counter(
        record["classification"]["category"] for record in instructions
    )
    unclassified = [
        record["name"]
        for record in instructions
        if record["classification"]["category"] == "Other"
    ]
    data_type_counts: Counter[str] = Counter()
    width_counts: Counter[str] = Counter()
    flag_keys = (
        "is_memory", "is_atomic", "is_branch", "is_sync", "is_tensor",
        "is_conversion", "is_compare", "is_mask", "is_timer", "is_control",
        "is_special",
    )
    flag_counts = {key: 0 for key in flag_keys}
    for record in instructions:
        classification = record["classification"]
        for data_type in classification["data_types"]:
            data_type_counts[data_type] += 1
        width_counts[str(classification["width_bits"])] += 1
        for key in flag_keys:
            if classification[key]:
                flag_counts[key] += 1
    operand_count_total = sum(len(record["operands_structured"]) for record in instructions)
    without_schema = [
        record["name"] for record in instructions if not record["operands_structured"]
    ]

    field_coverage = compute_field_coverage(encodings)
    for encoding in encodings:
        if encoding["encoding_id"] is None:
            continue
        name = encoding["name"]
        records = [record for record in instructions if record["encoding"] == name]
        opcodes = [record["opcode"] for record in records]
        opcode_field = next(
            (field for field in encoding["fields"] if field["name"].upper() == "OPCODE"),
            None,
        )
        opcode_width = (
            opcode_field["hi"] - opcode_field["lo"] + 1 if opcode_field is not None else 0
        )
        range_entry = ranges_by_encoding.get(name)
        encoding_coverage.append(
            {
                "encoding": name,
                "encoding_id": encoding["encoding_id"],
                "instruction_count": len(records),
                "opcode_min": min(opcodes),
                "opcode_max": max(opcodes),
                "opcode_field_width": opcode_width,
                "global_opcode_base": range_entry["base"] if range_entry else None,
                "global_opcode_min": range_entry["min_global"] if range_entry else None,
                "global_opcode_max": range_entry["max_global"] if range_entry else None,
                "field_count": len(encoding["fields"]),
                "covered_bits": field_coverage[name]["covered_bits"],
                "uncovered_bits": field_coverage[name]["uncovered_bits"],
            }
        )

    return {
        "instruction_count": len(instructions),
        "encoding_count": len([e for e in encodings if e["encoding_id"] is not None]),
        "all_instructions_have_syntax": all(record["syntax"] for record in instructions),
        "all_instructions_have_pseudocode": all(record["pseudocode"] for record in instructions),
        "semantic_family_counts": dict(sorted(family_counts.items())),
        "encodings": encoding_coverage,
        "duplicate_opcode_groups": duplicates,
        "unique_mnemonics": len({record["name"] for record in instructions}),
        "classification_counts": dict(sorted(classification_counts.items())),
        "unclassified_instructions": unclassified,
        "data_type_counts": dict(sorted(data_type_counts.items())),
        "width_counts": dict(sorted(width_counts.items(), key=lambda item: int(item[0]))),
        "flag_counts": flag_counts,
        "operand_count_total": operand_count_total,
        "operand_schema_instruction_count": len(instructions) - len(without_schema),
        "instructions_without_ds_schema": without_schema,
    }


def validate(encodings: list[dict], instructions: list[dict],
             counts: dict[str, int], total: int | None,
             opcode_ranges: list[dict]) -> None:
    encoding_by_name = {encoding["name"]: encoding for encoding in encodings}
    missing = [name for name in EXPECTED_ENCODING_IDS if name not in encoding_by_name]
    if missing:
        raise SystemExit(f"missing encoding sections: {missing}")

    actual_ids = {name: encoding_by_name[name]["encoding_id"] for name in EXPECTED_ENCODING_IDS}
    if actual_ids != EXPECTED_ENCODING_IDS:
        raise SystemExit(f"unexpected encoding ids: {actual_ids}")

    if len(instructions) != EXPECTED_INSTRUCTION_COUNT:
        raise SystemExit(
            f"instruction count mismatch: {len(instructions)} != {EXPECTED_INSTRUCTION_COUNT}"
        )
    if total is not None and total != len(instructions):
        raise SystemExit(f"overview total mismatch: {total} != {len(instructions)}")

    actual_counts = Counter(record["encoding"] for record in instructions)
    if dict(actual_counts) != counts:
        raise SystemExit(f"per-encoding counts mismatch: {dict(actual_counts)} != {counts}")
    if dict(actual_counts) != EXPECTED_COUNTS:
        raise SystemExit(f"per-encoding counts differ from expected: {dict(actual_counts)}")

    unknown = sorted({record["encoding"] for record in instructions} - set(EXPECTED_ENCODING_IDS))
    if unknown:
        raise SystemExit(f"instructions reference unknown encodings: {unknown}")

    for record in instructions:
        if not 0 <= record["opcode"] <= 0x1FF:
            raise SystemExit(f"opcode out of range for {record['name']}: {record['opcode']}")
        if record["encoding"] != "BSM" and not 0 <= record["opcode"] <= 0x1FF:
            raise SystemExit(f"9-bit opcode violation for {record['name']}")
        if record["encoding"] == "BSM" and record["opcode"] > 0x7F:
            raise SystemExit(f"BSM opcode exceeds 7 bits for {record['name']}")

    repeated = [
        key
        for key, value in Counter(record["name"] for record in instructions).items()
        if value > 1
    ]
    if repeated:
        raise SystemExit(f"duplicate instruction mnemonics: {repeated}")

    ranges_by_encoding = {entry["encoding"]: entry for entry in opcode_ranges}
    for record in instructions:
        range_entry = ranges_by_encoding.get(record["encoding"])
        if range_entry is None:
            continue
        global_opcode = range_entry["base"] + record["opcode"]
        if not range_entry["min_global"] <= global_opcode <= range_entry["max_global"]:
            raise SystemExit(
                f"global opcode range mismatch for {record['name']}: "
                f"{global_opcode} not in {range_entry['min_global']}..{range_entry['max_global']}"
            )

    for encoding in encodings:
        if encoding["encoding_id"] is None:
            continue
        names = {field["name"] for field in encoding["fields"]}
        if "ENCODING" not in names or "OPCODE" not in names:
            raise SystemExit(f"encoding {encoding['name']} lacks ENCODING/OPCODE fields")


def enrich_instructions(instructions: list[dict], opcode_ranges: list[dict]) -> None:
    ranges_by_encoding = {entry["encoding"]: entry for entry in opcode_ranges}
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for record in instructions:
        groups[(record["encoding"], record["opcode"])].append(record)
    for record in instructions:
        group = groups[(record["encoding"], record["opcode"])]
        range_entry = ranges_by_encoding.get(record["encoding"])
        record["encoding_id"] = EXPECTED_ENCODING_IDS[record["encoding"]]
        record["semantic_family"] = derive_semantic_family(record["encoding"], record["name"])
        record["segment"] = derive_segment(record["encoding"], record["name"])
        record["can_follow_shfl"] = record["encoding"] in SHFL_COMPATIBLE_ENCODINGS
        record["global_opcode"] = (
            range_entry["base"] + record["opcode"] if range_entry is not None else None
        )
        record["duplicate_group_size"] = len(group)
        record["discriminator_field"] = (
            "SEG" if len(group) > 1 else ""
        )
        record["syntax_operands"] = parse_syntax_operands(record["syntax"])
        record["operands_structured"] = parse_operand_schema(
            record["pseudocode"], record["syntax_operands"]
        )
        record["classification"] = classify_instruction(record)


# ---------------------------------------------------------------------------
# MMA layout images
# ---------------------------------------------------------------------------


def workbook_relationships(workbook: zipfile.ZipFile, rels_path: str) -> dict[str, str]:
    if rels_path not in workbook.namelist():
        return {}
    root = ET.fromstring(workbook.read(rels_path))
    return {rel.get("Id"): rel.get("Target") for rel in root}


def extract_mma_images(workbook: zipfile.ZipFile,
                       sheet_path: str,
                       layouts: list[dict],
                       output_dir: Path,
                       repo_root: Path,
                       write: bool) -> list[tuple[Path, bytes]]:
    sheet_name = Path(sheet_path).name
    sheet_rels = f"xl/worksheets/_rels/{sheet_name}.rels"
    sheet_rel_map = workbook_relationships(workbook, sheet_rels)
    drawing_target = ""
    for target in sheet_rel_map.values():
        if target and "drawings/" in target:
            drawing_target = target.lstrip("/")
            if not drawing_target.startswith("xl/"):
                drawing_target = "xl/" + drawing_target.replace("../", "")
            break
    if not drawing_target or drawing_target not in workbook.namelist():
        return []

    drawing_name = Path(drawing_target).name
    drawing_rels = f"xl/drawings/_rels/{drawing_name}.rels"
    drawing_rel_map = workbook_relationships(workbook, drawing_rels)
    media_by_rel: dict[str, str] = {}
    for rel_id, target in drawing_rel_map.items():
        media_path = posixpath.normpath(posixpath.join("xl/drawings", target.lstrip("/")))
        media_by_rel[rel_id] = media_path

    if not layouts:
        return []
    if write:
        output_dir.mkdir(parents=True, exist_ok=True)
    image_outputs: list[tuple[Path, bytes]] = []
    root = ET.fromstring(workbook.read(drawing_target))
    counters: Counter[str] = Counter()
    for anchor in root:
        row = anchor.find(f"{DRAWING_NS}from/{DRAWING_NS}row")
        blip = anchor.find(f".//{DRAWING_MAIN_NS}blip")
        if row is None or blip is None:
            continue
        anchor_row = int(row.text or "0")
        rel_id = blip.get(f"{REL_NS}embed")
        media_path = media_by_rel.get(rel_id or "")
        if not media_path or media_path not in workbook.namelist():
            continue
        layout = None
        for candidate in layouts:
            if candidate["row0"] <= anchor_row:
                layout = candidate
            else:
                break
        if layout is None:
            continue
        counters[layout["name"]] += 1
        suffix = Path(media_path).suffix or ".png"
        file_name = f"{re.sub(r'[^A-Za-z0-9]+', '_', layout['name']).strip('_').lower()}_{counters[layout['name']]}{suffix}"
        destination = output_dir / file_name
        data = workbook.read(media_path)
        layout["images"].append(str(destination.relative_to(repo_root)))
        image_outputs.append((destination, data))
        if write:
            destination.write_bytes(data)
    return image_outputs


# ---------------------------------------------------------------------------
# C++ generation
# ---------------------------------------------------------------------------


def cpp_escape(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )


def cpp_identifier(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", text)


def generate_opcodes(instructions: list[dict]) -> tuple[str, str]:
    ordered = sorted(
        instructions, key=lambda record: (record["encoding_id"], record["opcode"], record["name"])
    )
    header_lines = [
        "// Generated by tools/xcore_isa/extract_map500_isa.py. Do not edit.",
        "#pragma once",
        "",
        "#include <cstdint>",
        "#include <string_view>",
        "",
        "namespace gpu_model::xcore {",
        "",
        "/// Native MAP500 opcode. Enum values are indices into XcoreIsaTable::instructions.",
        "enum class Opcode : uint16_t {",
    ]
    for index, record in enumerate(ordered):
        header_lines.append(f"    {record['name']} = {index},")
    header_lines.extend(
        [
            "};",
            "",
            "std::string_view ToString(Opcode opcode);",
            "",
            "}  // namespace gpu_model::xcore",
            "",
        ]
    )
    source_lines = [
        "// Generated by tools/xcore_isa/extract_map500_isa.py. Do not edit.",
        '#include "instruction/decode/xcore/generated_xcore1000_opcodes.h"',
        "",
        "#include <array>",
        "",
        "namespace gpu_model::xcore {",
        "namespace {",
        "",
        f"constexpr std::array<std::string_view, {len(ordered)}> kXcore1000OpcodeNames = {{",
    ]
    for record in ordered:
        source_lines.append(f'    "{cpp_escape(record["name"])}",')
    source_lines.extend(
        [
            "};",
            "",
            "}  // namespace",
            "",
            "std::string_view ToString(Opcode opcode) {",
            "  const auto index = static_cast<size_t>(opcode);",
            "  return index < kXcore1000OpcodeNames.size() ? kXcore1000OpcodeNames[index]",
            '                                              : "unknown";',
            "}",
            "",
            "}  // namespace gpu_model::xcore",
            "",
        ]
    )
    return "\n".join(header_lines), "\n".join(source_lines)


def generate_cpp(encodings: list[dict], instructions: list[dict],
                 opcode_ranges: list[dict]) -> tuple[str, str]:
    instruction_encodings = [
        encoding for encoding in encodings if encoding["encoding_id"] is not None
    ]
    instruction_encodings.sort(key=lambda encoding: encoding["encoding_id"])
    instructions_sorted = sorted(
        instructions, key=lambda record: (record["encoding_id"], record["opcode"], record["name"])
    )

    lines: list[str] = [
        "// Generated by tools/xcore_isa/extract_map500_isa.py. Do not edit.",
        "// Source: docs/architecture/xcore1000/map500_ISA_golden_v1.5.xlsx",
        "",
        '#include "instruction/decode/xcore/internal/generated_xcore1000_isa_table.h"',
        "",
        "#include <span>",
        "",
        "namespace gpu_model {",
        "namespace {",
        "",
    ]

    for encoding in instruction_encodings:
        encoding_ident = cpp_identifier(encoding["name"])
        for field in encoding["fields"]:
            if field["values"]:
                array_name = f"kXcore1000Values_{encoding_ident}_{cpp_identifier(field['name'])}"
                lines.append(f"constexpr XcoreFieldValueDef {array_name}[] = {{")
                for value in field["values"]:
                    lines.append(
                        f'    {{"{cpp_escape(value["code"])}", '
                        f'"{cpp_escape(value["description"])}"}},'
                    )
                lines.append("};")
                lines.append("")

    for encoding in instruction_encodings:
        encoding_ident = cpp_identifier(encoding["name"])
        array_name = f"kXcore1000Fields_{encoding_ident}"
        lines.append(f"constexpr XcoreFieldDef {array_name}[] = {{")
        for field in encoding["fields"]:
            values_span = "std::span<const XcoreFieldValueDef>()"
            if field["values"]:
                values_span = (
                    "std::span<const XcoreFieldValueDef>("
                    f"kXcore1000Values_{encoding_ident}_{cpp_identifier(field['name'])})"
                )
            lines.append(
                f'    {{"{cpp_escape(field["name"])}", {field["lo"]}, {field["hi"]}, '
                f'"{cpp_escape(field["values_ref"])}", {values_span}}},'
            )
        lines.append("};")
        lines.append("")

    lines.append("constexpr XcoreEncodingDef kXcore1000Encodings[] = {")
    for encoding in instruction_encodings:
        encoding_ident = cpp_identifier(encoding["name"])
        lines.append(
            f'    {{{encoding["encoding_id"]}, "{cpp_escape(encoding["name"])}", '
            f"std::span<const XcoreFieldDef>(kXcore1000Fields_{encoding_ident})}},"
        )
    lines.append("};")
    lines.append("")

    lines.append("constexpr XcoreOpcodeRangeDef kXcore1000OpcodeRanges[] = {")
    for entry in opcode_ranges:
        lines.append(
            f'    {{{EXPECTED_ENCODING_IDS[entry["encoding"]]}, {entry["base"]}, '
            f'{entry["min_global"]}, {entry["max_global"]}}},'
        )
    lines.append("};")
    lines.append("")

    for index, record in enumerate(instructions_sorted):
        operands = record["operands_structured"]
        if not operands:
            continue
        lines.append(f"constexpr XcoreOperandInfoDef kXcore1000Operands_{index:03d}[] = {{")
        for operand in operands:
            lines.append(
                f'    {{XcoreOperandRole::{operand["role"]}, '
                f'XcoreOperandKind::{operand["kind"]}, {operand["register_count"]}, '
                f'{operand["element_width_bits"]}, "{cpp_escape(operand["position"])}", '
                f'"{cpp_escape(operand["kind_name"])}", '
                f'"{cpp_escape(operand["data_type"])}"}},'
            )
        lines.append("};")
        lines.append("")
    lines.append("constexpr XcoreInstructionDef kXcore1000Instructions[] = {")
    for record in instructions_sorted:
        family = f"XcoreSemanticFamily::{record['semantic_family']}"
        segment = f"XcoreMemorySegment::{record['segment']}"
        can_follow_shfl = "true" if record["can_follow_shfl"] else "false"
        lines.append(
            f'    {{{record["encoding_id"]}, {record["opcode"]}, {record["size_bytes"]}, '
            f'{family}, {segment}, {can_follow_shfl}, '
            f'"{cpp_escape(record["name"])}", "{cpp_escape(record["syntax"])}"}},'
        )
    lines.append("};")
    lines.append("")
    lines.append("constexpr XcoreOpcodeInfoDef kXcore1000OpcodeInfo[] = {")
    for index, record in enumerate(instructions_sorted):
        classification = record["classification"]
        mask = data_type_mask(classification["data_types"])
        mask_text = (
            f"static_cast<XcoreDataTypeMask>(0x{mask:x}u)"
            if mask
            else "XcoreDataTypeMask::None"
        )
        operands = record["operands_structured"]
        operand_span = (
            f"std::span<const XcoreOperandInfoDef>(kXcore1000Operands_{index:03d})"
            if operands
            else "std::span<const XcoreOperandInfoDef>()"
        )
        booleans = ", ".join(
            "true" if classification[key] else "false"
            for key in (
                "is_memory", "is_atomic", "is_branch", "is_sync", "is_tensor",
                "is_conversion", "is_compare", "is_scalar", "is_vector",
                "has_immediate", "has_literal", "has_mask_operand",
            )
        )
        details = ", ".join(
            f'"{cpp_escape(classification[key])}"'
            for key in (
                "atomic_op", "branch_kind", "sync_kind", "mask_kind",
                "mma_shape", "mma_input_type", "mma_accum_type", "conversion",
                "compare_predicate", "compare_type", "control_kind", "special_kind",
                "timer_kind",
            )
        )
        atomic_return = "true" if classification["atomic_return"] else "false"
        lines.append(
            f'    {{{index}, XcoreOpcodeClass::{classification["category"]}, '
            f'"{cpp_escape(classification["operation"])}", {mask_text}, '
            f'{classification["element_width_bits"]}, {classification["width_bits"]}, '
            f'{classification["operand_count"]}, {classification["destination_count"]}, '
            f'{classification["source_count"]}, {classification["packed_count"]}, '
            f'{booleans}, XcoreMemorySegment::{classification["memory_segment"]}, '
            f'"{cpp_escape(classification["memory_kind"])}", {atomic_return}, '
            f'{details}, {operand_span}}},'
        )
    lines.append("};")
    lines.append("")
    lines.append("}  // namespace")
    lines.append("")
    lines.append("const XcoreIsaTable& GetXcore1000IsaTable() {")
    lines.append("  static const XcoreIsaTable table{")
    lines.append('      .isa_name = "MAP500",')
    lines.append("      .version = {1, 5},")
    lines.append("      .encodings = std::span<const XcoreEncodingDef>(kXcore1000Encodings),")
    lines.append(
        "      .instructions = std::span<const XcoreInstructionDef>(kXcore1000Instructions),"
    )
    lines.append(
        "      .opcode_ranges = std::span<const XcoreOpcodeRangeDef>(kXcore1000OpcodeRanges),"
    )
    lines.append(
        "      .opcode_info = std::span<const XcoreOpcodeInfoDef>(kXcore1000OpcodeInfo),"
    )
    lines.append("  };")
    lines.append("  return table;")
    lines.append("}")
    lines.append("")
    lines.append("}  // namespace gpu_model")
    lines.append("")

    header_lines = [
        "// Generated by tools/xcore_isa/extract_map500_isa.py. Do not edit.",
        "#pragma once",
        "",
        '#include "instruction/decode/xcore/xcore_isa_table.h"',
        "",
        "namespace gpu_model {",
        "",
        "const XcoreIsaTable& GetXcore1000IsaTable();",
        "",
        "}  // namespace gpu_model",
        "",
    ]
    return "\n".join(header_lines), "\n".join(lines)


# ---------------------------------------------------------------------------
# Documentation generation
# ---------------------------------------------------------------------------


def write_docs(payload: dict, coverage: dict, docs_dir: Path,
               repo_root: Path) -> list[tuple[Path, str]]:
    encodings = payload["encodings"]
    instructions = payload["instructions"]
    generated_header = (
        "<!-- Generated by tools/xcore_isa/extract_map500_isa.py. Do not edit. -->\n"
        f"<!-- Source: {payload['source']} -->\n"
    )
    outputs: list[tuple[Path, str]] = []

    def add(relative: str, text: str) -> None:
        outputs.append((docs_dir / relative, generated_header + "\n" + text.rstrip() + "\n"))

    primary_encodings = [entry for entry in encodings if entry["encoding_id"] is not None]
    shared_layouts = [entry for entry in encodings if entry["encoding_id"] is None]
    coverage_by_encoding = {entry["encoding"]: entry for entry in coverage["encodings"]}

    encoding_rows: list[str] = []
    for entry in coverage["encodings"]:
        if entry["global_opcode_base"] is None:
            global_base = "—"
            global_range = "—"
        else:
            global_base = str(entry["global_opcode_base"])
            global_range = f"{entry['global_opcode_min']}..{entry['global_opcode_max']}"
        encoding_rows.append(
            f"| {entry['encoding_id']} | {entry['encoding']} | {entry['instruction_count']} | "
            f"{entry['opcode_min']}..{entry['opcode_max']} | {global_base} | {global_range} | "
            f"{entry['opcode_field_width']} | {entry['covered_bits']} | "
            f"{', '.join(entry['uncovered_bits']) or '—'} |"
        )

    shared_rows = []
    for entry in shared_layouts:
        description = entry["description"].replace("|", "\\|").replace("\n", "<br>")
        shared_rows.append(f"| {entry['name']} | {len(entry['fields'])} | {description} |")

    add(
        "README.md",
        "\n".join(
            [
                "# MAP500 Golden ISA Reference",
                "",
                "本目录由 `tools/xcore_isa/extract_map500_isa.py` 从 golden workbook 生成，",
                "覆盖 xcore1000（MetaX C500）的完整指令集定义。",
                "",
                "## Coverage",
                "",
                f"- Instructions: **{coverage['instruction_count']}**",
                f"- Encodings: **{coverage['encoding_count']}**",
                f"- Unique mnemonics: **{coverage['unique_mnemonics']}**",
                f"- All instructions have syntax: **{coverage['all_instructions_have_syntax']}**",
                f"- All instructions have pseudocode: **{coverage['all_instructions_have_pseudocode']}**",
                f"- Base instruction width: **{payload['instruction_width_bytes']} bytes**",
                "",
                "## Encodings",
                "",
                "| ID | Encoding | Instructions | Local opcode | Global base | Global range | Opcode width | Covered bits | Uncovered bits |",
                "|---|---|---:|---|---:|---|---:|---:|---|",
            ]
            + encoding_rows
            + [
                "",
                "`global_opcode = global_base + local_opcode`。该全局范围表来自 workbook 的",
                "“offset/range” 小表；原始指令字段仍使用 local opcode。",
                "",
                "### Shared Layouts",
                "",
                "| Layout | Fields | Description |",
                "|---|---:|---|",
            ]
            + shared_rows
            + [
                "",
                "`S0_MODIFIER` 是 source operand 的 modifier 布局；`SHFL` 是指令后的附加 dword，",
                "可跟在 `MTE1`、`MTE2A`、`MTE2B` 之后。基础指令为 8 字节，带 SHFL 时总长为 16 字节。",
                "",
                "## Semantic Families",
                "",
                "| Family | Count |",
                "|---|---:|",
            ]
            + [
                f"| {family} | {count} |"
                for family, count in coverage["semantic_family_counts"].items()
            ]
            + [
                "",
                "## Opcode Classification",
                "",
                "| Category | Count |",
                "|---|---:|",
            ]
            + [
                f"| {category} | {count} |"
                for category, count in coverage["classification_counts"].items()
            ]
            + [
                "",
                "详见 [opcode-classification.md](opcode-classification.md)。",
                "",
                "## Duplicate Opcodes",
                "",
                "| Encoding | Opcode | Discriminator | Names |",
                "|---|---:|---|---|",
            ]
            + [
                "| {encoding} | {opcode} | {discriminator_field} | {names} |".format(
                    **{
                        **entry,
                        "discriminator_field": entry["discriminator_field"] or "—",
                        "names": ", ".join(entry["names"]),
                    }
                )
                for entry in coverage["duplicate_opcode_groups"]
            ]
            + [
                "",
                "GVM 的重复 opcode 由 `SEG[28:27]` 区分：0=generic、1=private、2=global。",
                "",
                "## Documents",
                "",
                "- [opcode-classification.md](opcode-classification.md) — 完整 opcode 分类、operand schema、数据类型/宽度/标志",
                "- [encodings.md](encodings.md) — 每种 encoding 的 bitfield、字段值表、共享布局与 SHFL 表",
                "- [operands.md](operands.md) — operand grammar",
                "- [mma.md](mma.md) — MMA layout 与图片",
            ]
            + [f"- [{entry['encoding']}.md]({entry['encoding']}.md)" for entry in coverage["encodings"]]
            + [
                "",
                f"- 原始数据: `{payload['source']}`",
                "- 机器可读: `configs/isa/xcore1000/map500_isa_v1.5.json`",
                "- 覆盖报告: `configs/isa/xcore1000/map500_isa_coverage.json`",
                "- 索引: `configs/isa/xcore1000/map500_isa_index.csv`",
            ]
        ),
    )

    for encoding in primary_encodings:
        name = encoding["name"]
        stats = coverage_by_encoding[name]
        records = [record for record in instructions if record["encoding"] == name]
        records.sort(key=lambda record: (record["opcode"], record["name"]))
        if stats["global_opcode_base"] is None:
            global_base = "—"
            global_range = "—"
        else:
            global_base = str(stats["global_opcode_base"])
            global_range = f"{stats['global_opcode_min']}..{stats['global_opcode_max']}"
        lines = [
            f"# {name} 编码 / 指令参考",
            "",
            f"- Encoding ID: `{encoding['encoding_id']}`",
            f"- Instructions: {stats['instruction_count']}",
            f"- Local opcode: {stats['opcode_min']}..{stats['opcode_max']}",
            f"- Global opcode base: {global_base}",
            f"- Global opcode range: {global_range}",
            "",
            encoding["description"],
            "",
            "## Instructions",
            "",
            "| Opcode | Global | Mnemonic | Category | Operation | Types | Width | Segment | SHFL |",
            "|---:|---:|---|---|---|---|---:|---|---|",
        ]
        for record in records:
            classification = record["classification"]
            types = " / ".join(classification["data_types"]) or "—"
            width = str(classification["width_bits"]) if classification["width_bits"] else "—"
            segment = classification["memory_segment"]
            lines.append(
                "| {opcode} | {global_opcode} | `{name}` | {category} | {operation} | {types} | {width} | {segment} | {shfl} |".format(
                    opcode=record["opcode"],
                    global_opcode=record["global_opcode"] if record["global_opcode"] is not None else "—",
                    name=record["name"],
                    category=classification["category"],
                    operation=classification["operation"],
                    types=types.replace("|", "\\|"),
                    width=width,
                    segment=segment if segment != "None" else "—",
                    shfl="yes" if record["can_follow_shfl"] else "",
                )
            )
        lines.extend(["", "## Instruction Details", ""])
        for record in records:
            lines.append(f"### `{record['name']}` (opcode {record['opcode']})")
            lines.append("")
            lines.append("```text")
            for description in record["pseudocode"]:
                lines.append(description)
            lines.append("```")
            lines.append("")
        add(f"{name}.md", "\n".join(lines))

    # opcode-classification.md
    def operand_summary(record: dict) -> str:
        if record["operands_structured"]:
            return "; ".join(
                f"{operand['position']}:{operand['kind']}/{operand['data_type']}"
                for operand in record["operands_structured"]
            )
        if record["syntax_operands"]:
            return "; ".join(record["syntax_operands"])
        return "—"

    def flag_summary(record: dict) -> str:
        classification = record["classification"]
        flags: list[str] = []
        if classification["is_memory"]:
            flags.append(
                f"mem({classification['memory_kind']},{classification['memory_segment']})"
            )
        if classification["is_atomic"]:
            flags.append(
                f"atomic({classification['atomic_op']},"
                f"ret={'yes' if classification['atomic_return'] else 'no'})"
            )
        if classification["is_branch"]:
            flags.append(f"branch({classification['branch_kind']})")
        if classification["is_sync"]:
            flags.append(f"sync({classification['sync_kind']})")
        if classification["is_tensor"]:
            flags.append(
                f"mma({classification['mma_shape']},"
                f"{classification['mma_input_type']}->{classification['mma_accum_type']})"
            )
        if classification["is_conversion"]:
            flags.append(f"convert({classification['conversion']})")
        if classification["is_compare"]:
            flags.append(
                f"cmp({classification['compare_predicate']},{classification['compare_type']})"
            )
        if classification["is_mask"]:
            flags.append(f"mask({classification['mask_kind']})")
        if classification["is_timer"]:
            flags.append(f"timer({classification['timer_kind']})")
        if classification["is_control"]:
            flags.append(f"control({classification['control_kind']})")
        if classification["is_special"]:
            flags.append(f"special({classification['special_kind']})")
        if record["can_follow_shfl"]:
            flags.append("shfl")
        return ", ".join(flags) or "—"

    category_order = {name: index for index, name in enumerate(OPCODE_CLASS_NAMES)}
    records_by_category: dict[str, list[dict]] = defaultdict(list)
    for record in instructions:
        records_by_category[record["classification"]["category"]].append(record)

    lines = [
        "# Opcode Classification",
        "",
        "本文件由 golden workbook 的 syntax/pseudocode 与 encoding 家族自动分类生成。",
        "",
        f"- Instructions: **{coverage['instruction_count']}**",
        f"- Unclassified: **{len(coverage['unclassified_instructions'])}**",
        f"- Operand schema coverage: **{coverage['operand_schema_instruction_count']}/{coverage['instruction_count']}** "
        f"({coverage['operand_count_total']} structured operands)",
        "",
        "## Category Counts",
        "",
        "| Category | Count |",
        "|---|---:|",
    ]
    for category, count in coverage["classification_counts"].items():
        lines.append(f"| {category} | {count} |")
    lines.extend(["", "## Flag Counts", "", "| Flag | Count |", "|---|---:|"])
    for flag, count in coverage["flag_counts"].items():
        lines.append(f"| {flag} | {count} |")
    lines.extend(["", "## Data Type Counts", "", "| Type | Count |", "|---|---:|"])
    for data_type, count in coverage["data_type_counts"].items():
        lines.append(f"| {data_type} | {count} |")
    lines.extend(["", "## Width Counts", "", "| Width (bits) | Count |", "|---|---:|"])
    for width, count in coverage["width_counts"].items():
        lines.append(f"| {width} | {count} |")
    lines.extend(
        [
            "",
            "## Full Classification",
            "",
            "| Category | Operation | Mnemonic | Encoding | Opcode | Types | Width | Operands | Flags |",
            "|---|---|---|---|---:|---|---:|---|---|",
        ]
    )
    sorted_records = sorted(
        instructions,
        key=lambda record: (
            category_order.get(record["classification"]["category"], 99),
            record["encoding_id"],
            record["opcode"],
            record["name"],
        ),
    )
    for record in sorted_records:
        classification = record["classification"]
        types = " / ".join(classification["data_types"]) or "—"
        width = str(classification["width_bits"]) if classification["width_bits"] else "—"
        lines.append(
            "| {category} | {operation} | `{name}` | {encoding} | {opcode} | {types} | "
            "{width} | {operands} | {flags} |".format(
                category=classification["category"],
                operation=classification["operation"],
                name=record["name"],
                encoding=record["encoding"],
                opcode=record["opcode"],
                types=types,
                width=width,
                operands=operand_summary(record).replace("|", "\\|"),
                flags=flag_summary(record).replace("|", "\\|"),
            )
        )
    lines.extend(["", "## Category Lists", ""])
    for category in OPCODE_CLASS_NAMES:
        records = records_by_category.get(category)
        if not records:
            continue
        names = ", ".join(
            f"`{record['name']}`" for record in sorted(records, key=lambda record: record["name"])
        )
        lines.extend([f"### {category} ({len(records)})", "", names, ""])
    add("opcode-classification.md", "\n".join(lines))

    def render_encoding(lines: list[str], encoding: dict, heading_level: int) -> None:
        name = encoding["name"]
        if encoding["encoding_id"] is None:
            title = f"{name} (shared layout)"
        else:
            title = f"{name} (id={encoding['encoding_id']})"
        lines.extend(
            [
                f"{'#' * heading_level} {title}",
                "",
                encoding["description"],
                "",
                "| Bits | Field | Description | Values ref |",
                "|---|---|---|---|",
            ]
        )
        for field in encoding["fields"]:
            description = field["description"].replace("|", "\\|").replace("\n", "<br>")
            lines.append(
                f"| {field['bits']} | `{field['name']}` | {description} | {field['values_ref'] or '—'} |"
            )
        lines.append("")
        for field in encoding["fields"]:
            if not field["values"]:
                continue
            lines.extend(
                [
                    f"### {name}.{field['name']} values",
                    "",
                    "| Code | Description |",
                    "|---|---|",
                ]
            )
            for value in field["values"]:
                value_description = (
                    value["description"].replace("|", "\\|").replace("\n", "<br>")
                )
                lines.append(f"| {value['code']} | {value_description} |")
            lines.append("")
        for table in encoding.get("tables", []):
            headers = table["headers"]
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("|" + "|".join(["---"] * len(headers)) + "|")
            for row in table["rows"]:
                cells = [
                    cell.replace("|", "\\|").replace("\n", "<br>") for cell in row
                ]
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")

    lines = [
        "# Encoding Bitfields",
        "",
        "每种 encoding 的字段位宽、描述和字段值表（source register / 内联常量等）。",
        "",
        "## Value reference semantics",
        "",
        "- `SSRC0` / `SRC0`：字段自带完整值表。",
        "- `SSRC1` / `SRC1` / `SRC2` 的 `values_ref` 指向要复用的字段值表。",
        "- `MTREG`：0..255 直接对应 `r0..r255`，不是 `SRC0` 的 s/r/literal 混合表。",
        "",
    ]
    for encoding in primary_encodings:
        render_encoding(lines, encoding, 2)
    lines.extend(["## Shared Layouts", ""])
    for encoding in shared_layouts:
        render_encoding(lines, encoding, 3)
    add("encodings.md", "\n".join(lines))

    lines = ["# Operand Grammar", ""]
    for group in payload["operands"]:
        lines.extend([f"## `{group['grammar']}`", "", "| Term | Description |", "|---|---|"])
        for term in group["terms"]:
            term_text = term["term"].replace("|", "\\|")
            term_description = (
                term["description"].replace("|", "\\|").replace("\n", "<br>")
            )
            lines.append(f"| {term_text} | {term_description} |")
        lines.append("")
    add("operands.md", "\n".join(lines))

    lines = ["# MMA Layouts", ""]
    for layout in payload["mma_layouts"]:
        lines.extend([f"## {layout['name']}", ""])
        for note in layout["notes"]:
            lines.append(f"- {note}")
        for image in layout["images"]:
            relative = Path("mma_layouts") / Path(image).name
            lines.append(f"![{layout['name']}]({relative.as_posix()})")
        lines.append("")
    add("mma.md", "\n".join(lines))
    return outputs


def write_csv(payload: dict, path: Path) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    header = [
        "name", "encoding", "encoding_id", "opcode", "global_opcode", "size_bytes",
        "semantic_family", "category", "operation", "data_types",
        "element_width_bits", "width_bits", "packed_count",
        "operand_count", "destination_count", "source_count", "operands",
        "memory_segment", "memory_kind", "is_memory", "is_atomic", "atomic_op",
        "atomic_return", "is_branch", "branch_kind", "is_sync", "sync_kind",
        "is_tensor", "mma_shape", "mma_input_type", "mma_accum_type",
        "is_conversion", "conversion", "is_compare", "compare_predicate",
        "compare_type", "is_mask", "mask_kind", "is_control", "is_special",
        "is_timer", "has_immediate", "has_literal", "has_mask_operand",
        "can_follow_shfl", "syntax",
    ]
    writer.writerow(header)
    for record in sorted(
        payload["instructions"],
        key=lambda entry: (entry["encoding_id"], entry["opcode"], entry["name"]),
    ):
        classification = record["classification"]
        operands = "; ".join(
            f"{operand['position']}:{operand['kind']}:{operand['data_type']}:{operand['register_count']}"
            for operand in record["operands_structured"]
        )
        writer.writerow(
            [
                record["name"],
                record["encoding"],
                record["encoding_id"],
                record["opcode"],
                record["global_opcode"] if record["global_opcode"] is not None else "",
                record["size_bytes"],
                record["semantic_family"],
                classification["category"],
                classification["operation"],
                "|".join(classification["data_types"]),
                classification["element_width_bits"],
                classification["width_bits"],
                classification["packed_count"],
                classification["operand_count"],
                classification["destination_count"],
                classification["source_count"],
                operands,
                classification["memory_segment"],
                classification["memory_kind"],
                "1" if classification["is_memory"] else "0",
                "1" if classification["is_atomic"] else "0",
                classification["atomic_op"],
                "1" if classification["atomic_return"] else "0",
                "1" if classification["is_branch"] else "0",
                classification["branch_kind"],
                "1" if classification["is_sync"] else "0",
                classification["sync_kind"],
                "1" if classification["is_tensor"] else "0",
                classification["mma_shape"],
                classification["mma_input_type"],
                classification["mma_accum_type"],
                "1" if classification["is_conversion"] else "0",
                classification["conversion"],
                "1" if classification["is_compare"] else "0",
                classification["compare_predicate"],
                classification["compare_type"],
                "1" if classification["is_mask"] else "0",
                classification["mask_kind"],
                "1" if classification["is_control"] else "0",
                "1" if classification["is_special"] else "0",
                "1" if classification["is_timer"] else "0",
                "1" if classification["has_immediate"] else "0",
                "1" if classification["has_literal"] else "0",
                "1" if classification["has_mask_operand"] else "0",
                "1" if record["can_follow_shfl"] else "0",
                record["syntax"],
            ]
        )
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--xlsx",
        type=Path,
        default=repo_root / "docs/architecture/xcore1000/map500_ISA_golden_v1.5.xlsx",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=repo_root / "configs/isa/xcore1000/map500_isa_v1.5.json",
    )
    parser.add_argument(
        "--coverage-json",
        type=Path,
        default=repo_root / "configs/isa/xcore1000/map500_isa_coverage.json",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=repo_root / "configs/isa/xcore1000/map500_isa_index.csv",
    )
    parser.add_argument(
        "--cpp-dir",
        type=Path,
        default=repo_root / "src/instruction/decode/xcore/internal",
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=repo_root / "docs/architecture/xcore1000/isa",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that committed artefacts match the workbook without writing files.",
    )
    args = parser.parse_args()

    workbook_bytes = args.xlsx.read_bytes()
    workbook = zipfile.ZipFile(args.xlsx)
    shared = load_shared_strings(workbook)
    paths = sheet_paths(workbook)

    encoding_rows = sheet_rows(workbook, paths["Encoding"], shared)
    instruction_rows = sheet_rows(workbook, paths["Instructions"], shared)
    overview_rows = sheet_rows(workbook, paths["Overview"], shared)
    operand_rows = sheet_rows(workbook, paths["Operands"], shared)
    mma_rows = sheet_rows(workbook, paths["MMA layout"], shared)

    encodings = parse_encodings(encoding_rows)
    instructions = parse_instructions(instruction_rows)
    counts, total = parse_overview(overview_rows)
    operands = parse_operands(operand_rows)
    encoding_names = {encoding["name"] for encoding in encodings if encoding["encoding_id"] is not None}
    opcode_ranges = parse_opcode_ranges(overview_rows, encoding_names)
    mma_layouts = parse_mma_names(mma_rows)
    validate(encodings, instructions, counts, total, opcode_ranges)
    enrich_instructions(instructions, opcode_ranges)
    coverage = compute_coverage(encodings, instructions, opcode_ranges)
    if coverage["unclassified_instructions"]:
        raise SystemExit(
            "unclassified instructions: " + ", ".join(coverage["unclassified_instructions"])
        )

    image_outputs = extract_mma_images(
        workbook,
        paths["MMA layout"],
        mma_layouts,
        args.docs_dir / "mma_layouts",
        repo_root,
        write=not args.check,
    )

    payload = {
        "generation": "xcore1000",
        "isa": "MAP500",
        "version": "1.5",
        "source": str(args.xlsx.relative_to(repo_root)),
        "source_sha256": hashlib.sha256(workbook_bytes).hexdigest(),
        "instruction_width_bytes": BASE_INSTRUCTION_SIZE_BYTES,
        "encoding_count": len(encoding_names),
        "instruction_count": len(instructions),
        "encodings": encodings,
        "instructions": instructions,
        "operands": operands,
        "opcode_ranges": opcode_ranges,
        "mma_layouts": mma_layouts,
        "coverage": coverage,
    }

    json_text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    coverage_text = json.dumps(coverage, ensure_ascii=False, indent=2) + "\n"
    csv_text = write_csv(payload, args.csv)
    header_text, cpp_text = generate_cpp(encodings, instructions, opcode_ranges)
    docs_outputs = write_docs(payload, coverage, args.docs_dir, repo_root)

    header_path = args.cpp_dir / "generated_xcore1000_isa_table.h"
    source_path = args.cpp_dir / "generated_xcore1000_isa_table.cpp"
    opcode_header_path = args.cpp_dir.parent / "generated_xcore1000_opcodes.h"
    opcode_source_path = args.cpp_dir / "generated_xcore1000_opcodes.cpp"
    opcode_header_text, opcode_source_text = generate_opcodes(instructions)

    outputs: list[tuple[Path, object]] = [
        (args.json, json_text),
        (args.coverage_json, coverage_text),
        (args.csv, csv_text),
        (header_path, header_text),
        (source_path, cpp_text),
        (opcode_header_path, opcode_header_text),
        (opcode_source_path, opcode_source_text),
    ]
    for path, text in docs_outputs:
        outputs.append((path, text))
    if args.check:
        outputs.extend(image_outputs)

    if args.check:
        stale: list[str] = []
        for path, expected in outputs:
            if isinstance(expected, str):
                if not path.exists() or path.read_text(encoding="utf-8") != expected:
                    stale.append(str(path.relative_to(repo_root)))
            else:
                if not path.exists() or path.read_bytes() != expected:
                    stale.append(str(path.relative_to(repo_root)))
        for layout in mma_layouts:
            for image in layout["images"]:
                if not (repo_root / image).exists():
                    stale.append(image)
        if stale:
            print("stale generated artefacts: " + ", ".join(stale), file=sys.stderr)
            return 1
        print("xcore1000 ISA artefacts are up to date")
        return 0

    for path, text in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, str):
            path.write_text(text, encoding="utf-8")
        else:
            path.write_bytes(text)
        print(f"wrote {path.relative_to(repo_root)}")
    print(
        f"xcore1000: {len(instructions)} instructions, "
        f"{len(encoding_names)} encodings, "
        f"{len(coverage['semantic_family_counts'])} semantic families"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
