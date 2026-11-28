#!/usr/bin/env python3
"""Extract the first strong kernel symbol's .text slice from a MetaX device ELF."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def tool(name: str) -> str:
    maca = os.environ.get("MACA_PATH")
    if maca:
        candidate = Path(maca) / "mxgpu_llvm" / "bin" / name
        if candidate.exists():
            return str(candidate)
    return name


def run(command: list[str]) -> str:
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(
            f"command failed ({result.returncode}): {' '.join(command)}\n"
            f"{result.stderr}"
        )
    return result.stdout


def text_section_vma(elf: Path) -> int:
    for line in run([tool("llvm-objdump-open"), "-h", str(elf)]).splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[1] == ".text":
            return int(fields[3], 16)
    raise SystemExit(f".text section not found in {elf}")


def kernel_symbol(elf: Path, text_vma: int, requested: str | None) -> tuple[int, int, str]:
    for line in run([tool("llvm-nm"), "-S", str(elf)]).splitlines():
        fields = line.split()
        if len(fields) < 4:
            continue
        address, size, kind, name = fields[0], fields[1], fields[2], fields[3]
        if kind not in ("T", "t"):
            continue
        if name.startswith("__cxa"):
            continue
        if requested and requested not in name:
            continue
        symbol_address = int(address, 16)
        symbol_size = int(size, 16)
        if symbol_size == 0 or symbol_address < text_vma:
            continue
        return symbol_address, symbol_size, name
    raise SystemExit(f"kernel symbol not found in {elf}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--symbol", default=None)
    args = parser.parse_args()

    text_vma = text_section_vma(args.elf)
    address, size, name = kernel_symbol(args.elf, text_vma, args.symbol)
    with tempfile.TemporaryDirectory() as temporary:
        text_path = Path(temporary) / "text.bin"
        run(
            [
                tool("llvm-objcopy"),
                "--dump-section",
                f".text={text_path}",
                str(args.elf),
            ]
        )
        raw = text_path.read_bytes()
    offset = address - text_vma
    if offset + size > len(raw):
        raise SystemExit(
            f"symbol {name} range 0x{offset:x}+0x{size:x} exceeds .text size 0x{len(raw):x}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(raw[offset : offset + size])
    print(
        f"kernel={name} address=0x{address:x} size={size} output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
