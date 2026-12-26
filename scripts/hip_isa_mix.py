# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Count the instruction mix of one AMDGPU kernel in compiler assembly output.

Without hardware counters (for example ROCm on WSL2, where rocprofv3 does not run),
the static instruction mix of the hot loop is the evidence for a compute bound. Build
the translation unit with ``-save-temps`` (or ``--save-temps``) and give the device
assembly file (``*-hip-amdgcn-amd-amdhsa-<gfx>.s``) to this script.

The script finds the kernel by a substring of its mangled name, then counts the
instructions of each basic block. The block with the most float64 vector instructions
that branches back to itself or to an earlier block is reported as the hot loop.

Usage: python scripts/hip_isa_mix.py <file.s> <kernel name substring> [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import Counter

LABEL_RE = re.compile(r"^(\.?[A-Za-z_$][\w$.]*):")
INSN_RE = re.compile(r"^\s+([a-z][a-z0-9_]*)\b")
BRANCH_RE = re.compile(r"^\s+s_cbranch_\w+\s+(\S+)|^\s+s_branch\s+(\S+)")


def classify(op: str) -> str:
    """Return a coarse class for an AMDGPU mnemonic."""
    if op.startswith("v_") and op.endswith("_f64"):
        if any(k in op for k in ("rcp", "rsq", "sqrt", "div_scale", "div_fmas", "div_fixup", "frexp", "ldexp")):
            return "fp64_special"
        return "fp64_valu"
    if op.startswith("v_") and (op.endswith("_f32") or "_f32_" in op):
        return "fp32_valu"
    if op.startswith("v_"):
        return "other_valu"
    if op.startswith(("global_", "buffer_", "flat_", "scratch_")):
        return "vector_memory"
    if op.startswith("ds_"):
        return "lds"
    if op.startswith("s_"):
        return "salu_or_scalar_memory"
    return "other"


def kernel_text(text: str, name: str) -> list[str]:
    """Return the assembly lines of the first kernel whose label contains name."""
    lines = text.splitlines()
    start = None
    for k, line in enumerate(lines):
        m = LABEL_RE.match(line)
        if m and name in m.group(1) and not m.group(1).startswith("."):
            start = k
            break
    if start is None:
        raise SystemExit(f"Kernel containing {name!r} not found")
    end = len(lines)
    for k in range(start + 1, len(lines)):
        if lines[k].lstrip().startswith(".size") or lines[k].startswith("\t.section"):
            end = k
            break
    return lines[start:end]


def analyze(lines: list[str]) -> dict:
    """Count instructions per class for the kernel and for its hottest loop block."""
    blocks: list[tuple[str, list[str]]] = []
    current = ("entry", [])
    order: dict[str, int] = {"entry": 0}
    for line in lines[1:]:
        m = LABEL_RE.match(line)
        if m:
            blocks.append(current)
            current = (m.group(1), [])
            order[m.group(1)] = len(blocks)
            continue
        if INSN_RE.match(line):
            current[1].append(line)
    blocks.append(current)
    total = Counter()
    loop_best = None
    for idx, (label, insns) in enumerate(blocks):
        counts = Counter(classify(INSN_RE.match(x).group(1)) for x in insns)
        total.update(counts)
        back = False
        for x in insns:
            b = BRANCH_RE.match(x)
            if b:
                tgt = b.group(1) or b.group(2)
                if tgt in order and order[tgt] <= idx:
                    back = True
        best_f64 = 0 if loop_best is None else (
            loop_best["counts"].get("fp64_valu", 0) + loop_best["counts"].get("fp64_special", 0))
        if back and (loop_best is None or counts["fp64_valu"] + counts["fp64_special"] > best_f64):
            loop_best = {"label": label, "instructions": len(insns), "counts": dict(counts)}
    return {"kernel_total": dict(total), "kernel_instructions": sum(total.values()), "hot_loop": loop_best}


def main(argv: list[str] | None = None) -> int:
    """Print the instruction mix of one kernel."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("asm", type=pathlib.Path)
    ap.add_argument("kernel")
    ap.add_argument("--json", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)
    res = analyze(kernel_text(args.asm.read_text(encoding="utf-8", errors="replace"), args.kernel))
    res["kernel"] = args.kernel
    out = json.dumps(res, indent=2)
    if args.json:
        args.json.write_text(out, encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
