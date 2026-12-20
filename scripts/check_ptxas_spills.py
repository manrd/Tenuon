# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Audit nvcc --ptxas-options=-v build logs for zero local-memory spills."""

from __future__ import annotations

import pathlib
import re
import sys

KERNEL_RE = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
STACK_RE = re.compile(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads")
LMEM_RE = re.compile(r"(\d+)\s+bytes lmem")


def main() -> int:
    """Parse ptxas build output and return zero only when all kernels have no spills."""
    if len(sys.argv) != 2:
        print("Usage: check_ptxas_spills.py <build_log_path>", file=sys.stderr)
        return 2

    text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
    current_kernel = "<unknown>"
    current_arch = "<unknown>"
    checked = 0
    violations: list[str] = []

    for line in text.splitlines():
        mk = KERNEL_RE.search(line)
        if mk:
            current_kernel = mk.group(1)
            current_arch = mk.group(2)
            checked += 1
            continue

        ms = STACK_RE.search(line)
        if ms:
            stack_b, spill_st, spill_ld = int(ms.group(1)), int(ms.group(2)), int(ms.group(3))
            if stack_b > 0 or spill_st > 0 or spill_ld > 0:
                violations.append(
                    f"[{current_arch}] {current_kernel}: "
                    f"stack={stack_b}B, spill_stores={spill_st}B, spill_loads={spill_ld}B"
                )
            continue

        ml = LMEM_RE.search(line)
        if ml:
            lmem_b = int(ml.group(1))
            if lmem_b > 0:
                violations.append(f"[{current_arch}] {current_kernel}: lmem={lmem_b}B")

    print(f"Audited {checked} CUDA kernel compilations for local-memory spills.")
    if checked == 0:
        print("ERROR: No ptxas kernel compilation entries found in build log!", file=sys.stderr)
        return 1
    if violations:
        print("ERROR: Local-memory spills detected:", file=sys.stderr)
        for v in violations:
            print("  " + v, file=sys.stderr)
        return 1
    print("PTXAS ZERO-SPILL AUDIT PASSED (0 bytes stack/lmem/spill across all kernels).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
