# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Audit HIP build logs for scratch and register spills.

The HIP targets compile with ``-Rpass-analysis=kernel-resource-usage``. For each
device kernel, Clang prints one remark block. A block starts with a
``Function Name:`` line, and later lines give ``ScratchSize [bytes/lane]``,
``Dynamic Stack``, ``SGPRs Spill`` and ``VGPRs Spill``.

The audit fails when:

* the log has no kernel record (a zero kernel count is a failure, not a pass),
* a kernel uses scratch memory, a dynamic stack, or spills SGPRs or VGPRs,
* a kernel record does not give all of the spill fields.

Older LLVM releases used ``-Rpass-analysis=amdgpu-resource-usage``. With the
ROCm 7 Clang, that name prints nothing.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
from dataclasses import dataclass, field

REMARK_TAG = "kernel-resource-usage"
NAME_RE = re.compile(r"remark:\s*Function Name:\s*(\S+)")
FIELD_RE = re.compile(
    r"remark:\s*(TotalSGPRs|SGPRs|VGPRs|AGPRs|ScratchSize \[bytes/lane\]|Dynamic Stack|"
    r"Occupancy \[waves/SIMD\]|SGPRs Spill|VGPRs Spill|LDS Size \[bytes/block\]):\s*(\S+)"
)
REQUIRED_FIELDS = ("ScratchSize [bytes/lane]", "SGPRs Spill", "VGPRs Spill")


@dataclass
class KernelRecord:
    """Resource-usage fields of one device kernel compilation."""

    name: str
    fields: dict[str, str] = field(default_factory=dict)

    def int_field(self, key: str) -> int:
        """Return an integer field, or -1 when the field is absent or not an integer."""
        try:
            return int(self.fields[key])
        except (KeyError, ValueError):
            return -1


def parse_hip_resource_log(text: str) -> list[KernelRecord]:
    """Parse all kernel resource-usage remark blocks of a build log."""
    records: list[KernelRecord] = []
    current: KernelRecord | None = None
    for line in text.splitlines():
        if REMARK_TAG not in line:
            continue
        m_name = NAME_RE.search(line)
        if m_name:
            current = KernelRecord(m_name.group(1))
            records.append(current)
            continue
        m_field = FIELD_RE.search(line)
        if m_field and current is not None:
            current.fields[m_field.group(1)] = m_field.group(2)
    return records


def find_violations(records: list[KernelRecord]) -> list[str]:
    """Return one message for each spill, scratch use, dynamic stack or incomplete record."""
    violations: list[str] = []
    for rec in records:
        missing = [k for k in REQUIRED_FIELDS if k not in rec.fields]
        if missing:
            violations.append(f"{rec.name}: incomplete record, missing {missing}")
            continue
        scratch = rec.int_field("ScratchSize [bytes/lane]")
        sgpr_spill = rec.int_field("SGPRs Spill")
        vgpr_spill = rec.int_field("VGPRs Spill")
        if scratch != 0:
            violations.append(f"{rec.name}: ScratchSize={rec.fields['ScratchSize [bytes/lane]']} bytes/lane")
        if sgpr_spill != 0:
            violations.append(f"{rec.name}: SGPRs Spill={rec.fields['SGPRs Spill']}")
        if vgpr_spill != 0:
            violations.append(f"{rec.name}: VGPRs Spill={rec.fields['VGPRs Spill']}")
        if rec.fields.get("Dynamic Stack", "False") != "False":
            violations.append(f"{rec.name}: Dynamic Stack={rec.fields['Dynamic Stack']}")
    return violations


def parse_hip_spill_log(text: str) -> tuple[int, list[str]]:
    """Return the number of kernel records and the list of violations."""
    records = parse_hip_resource_log(text)
    return len(records), find_violations(records)


def main(argv: list[str] | None = None) -> int:
    """Audit a build log. Return zero only when every kernel has no spills."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=pathlib.Path, help="build log with kernel-resource-usage remarks")
    ap.add_argument("--table", action="store_true", help="print VGPRs, occupancy and LDS per unique kernel")
    args = ap.parse_args(argv)

    text = args.log.read_text(encoding="utf-8", errors="replace")
    records = parse_hip_resource_log(text)
    violations = find_violations(records)
    unique = sorted({r.name for r in records})

    print(f"Audited {len(records)} HIP kernel compilations ({len(unique)} unique kernels).")
    if args.table:
        seen: set[str] = set()
        print(f"{'VGPRs':>6} {'SGPRs':>6} {'Occ':>4} {'LDS':>7}  kernel")
        for r in sorted(records, key=lambda x: -x.int_field("VGPRs")):
            if r.name in seen:
                continue
            seen.add(r.name)
            print(
                f"{r.fields.get('VGPRs', '?'):>6} {r.fields.get('TotalSGPRs', r.fields.get('SGPRs', '?')):>6} "
                f"{r.fields.get('Occupancy [waves/SIMD]', '?'):>4} {r.fields.get('LDS Size [bytes/block]', '?'):>7}  {r.name}"
            )
    if not records:
        print(
            "ERROR: No kernel-resource-usage records found in the build log. "
            "Build with -DTENUON_HIP_SPILL_VERBOSE=ON.",
            file=sys.stderr,
        )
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
