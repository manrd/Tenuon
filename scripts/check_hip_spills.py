# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Audit hipcc -Rpass-analysis=amdgpu-resource-usage build logs for zero spills."""

from __future__ import annotations

import pathlib
import re
import sys

KERNEL_RE = re.compile(
    r"remark:.*?\b(?:in function|for)\s+'([^']+)'|^\s*name:\s*([A-Za-z0-9_:$<>]+)",
    re.IGNORECASE,
)
REMARK_FN_RE = re.compile(
    r"remark:\s*(?:<[^>]+>:\d+:\d+:)?\s*.*?\b([A-Za-z_][A-Za-z0-9_:$<>]*)\b.*?"
    r"\[-Rpass-analysis=amdgpu-resource-usage\]",
    re.IGNORECASE,
)
SCRATCH_RE = re.compile(r"\bScratchSize\s*[:=]\s*(\d+)", re.IGNORECASE)
SGPR_SPILL_RE = re.compile(r"\b(?:SGPRSpill|sgpr_spill_count)\s*[:=]\s*(\d+)", re.IGNORECASE)
VGPR_SPILL_RE = re.compile(r"\b(?:VGPRSpill|vgpr_spill_count)\s*[:=]\s*(\d+)", re.IGNORECASE)
HEADER_FN_RE = re.compile(r"^\s*function\s+'([^']+)'\s*:", re.IGNORECASE)
YAML_NAME_RE = re.compile(r"^\s*\.name\s*:\s*(\S+)")


def parse_hip_spill_log(text: str) -> tuple[int, list[str]]:
    """Parse AMDGPU resource-usage remarks or YAML metadata for spill counts."""
    current_kernel = "<unknown>"
    checked_kernels: set[str] = set()
    block_idx = 0
    violations: list[str] = []

    for line in text.splitlines():
        mh = HEADER_FN_RE.search(line)
        if mh:
            current_kernel = mh.group(1)
            checked_kernels.add(f"{current_kernel}#{block_idx}")
            block_idx += 1
            continue

        my = YAML_NAME_RE.search(line)
        if my:
            current_kernel = my.group(1)
            checked_kernels.add(f"{current_kernel}#{block_idx}")
            block_idx += 1
            continue

        mk = KERNEL_RE.search(line)
        if mk:
            current_kernel = mk.group(1) or mk.group(2)
            checked_kernels.add(f"{current_kernel}#{block_idx}")
            block_idx += 1
            continue

        ms = SCRATCH_RE.search(line)
        msg = SGPR_SPILL_RE.search(line)
        mvg = VGPR_SPILL_RE.search(line)

        if ms or msg or mvg:
            if current_kernel == "<unknown>":
                mr = REMARK_FN_RE.search(line)
                if mr:
                    current_kernel = mr.group(1)
            if not any(k.startswith(current_kernel + "#") for k in checked_kernels):
                checked_kernels.add(f"{current_kernel}#{block_idx}")
                block_idx += 1
            elif ms and msg and mvg:
                # Each single-line remark or summary counts as a kernel record.
                pass

        if ms:
            val = int(ms.group(1))
            if val > 0:
                violations.append(f"{current_kernel}: ScratchSize={val}B")
        if msg:
            val = int(msg.group(1))
            if val > 0:
                violations.append(f"{current_kernel}: SGPRSpill={val}")
        if mvg:
            val = int(mvg.group(1))
            if val > 0:
                violations.append(f"{current_kernel}: VGPRSpill={val}")

    return len(checked_kernels), violations


def main() -> int:
    """Parse hipcc build output and return zero only when all kernels have no spills."""
    if len(sys.argv) != 2:
        print("Usage: check_hip_spills.py <build_log_path>", file=sys.stderr)
        return 2

    text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
    checked, violations = parse_hip_spill_log(text)

    print(f"Audited {checked} HIP kernel compilations for scratch/register spills.")
    if checked == 0:
        print("ERROR: No AMDGPU resource-usage entries found in build log!", file=sys.stderr)
        return 1
    if violations:
        print("ERROR: Register or scratch spills detected:", file=sys.stderr)
        for v in violations:
            print("  " + v, file=sys.stderr)
        return 1
    print("HIP ZERO-SPILL AUDIT PASSED (0 scratch/SGPR/VGPR spills across all kernels).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
