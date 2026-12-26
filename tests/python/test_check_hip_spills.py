# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Regression tests for scripts/check_hip_spills.py (ROCm 7 Clang remark format)."""

import importlib.util
import pathlib
import sys

_SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "check_hip_spills.py"
_spec = importlib.util.spec_from_file_location("check_hip_spills", _SCRIPT)
chk = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = chk
_spec.loader.exec_module(chk)

TAG = "[-Rpass-analysis=kernel-resource-usage]"


def _block(name: str, scratch: int = 0, sgpr_spill: int = 0, vgpr_spill: int = 0, dyn: str = "False") -> str:
    lines = [
        f"src/a.cu:22:1: remark: Function Name: {name} {TAG}",
        "   22 |     int n) {",
        "      | ^",
        f"src/a.cu:22:1: remark:     TotalSGPRs: 14 {TAG}",
        f"src/a.cu:22:1: remark:     VGPRs: 6 {TAG}",
        f"src/a.cu:22:1: remark:     ScratchSize [bytes/lane]: {scratch} {TAG}",
        f"src/a.cu:22:1: remark:     Dynamic Stack: {dyn} {TAG}",
        f"src/a.cu:22:1: remark:     Occupancy [waves/SIMD]: 16 {TAG}",
        f"src/a.cu:22:1: remark:     SGPRs Spill: {sgpr_spill} {TAG}",
        f"src/a.cu:22:1: remark:     VGPRs Spill: {vgpr_spill} {TAG}",
        f"src/a.cu:22:1: remark:     LDS Size [bytes/block]: 0 {TAG}",
    ]
    return "\n".join(lines) + "\n"


def test_clean_log_passes_and_counts_kernels(tmp_path):
    log = tmp_path / "build.log"
    log.write_text("[1/2] Building HIP object\n" + _block("_Z1kIfEv") + _block("_Z1kIdEv"))
    count, violations = chk.parse_hip_spill_log(log.read_text())
    assert count == 2
    assert violations == []
    assert chk.main([str(log)]) == 0


def test_zero_kernels_is_a_failure(tmp_path):
    log = tmp_path / "build.log"
    log.write_text("[1/2] Building HIP object\n[2/2] Linking\n")
    assert chk.parse_hip_spill_log(log.read_text())[0] == 0
    assert chk.main([str(log)]) == 1


def test_old_remark_name_without_records_fails(tmp_path):
    # The pre-ROCm-7 remark name prints nothing. The audit must not pass on that log.
    log = tmp_path / "build.log"
    log.write_text("clang++ -Rpass-analysis=amdgpu-resource-usage -c a.cu\n")
    assert chk.main([str(log)]) == 1


def test_spills_scratch_and_dynamic_stack_fail():
    for kwargs in ({"scratch": 16}, {"sgpr_spill": 2}, {"vgpr_spill": 4}, {"dyn": "True"}):
        count, violations = chk.parse_hip_spill_log(_block("_Z4spill", **kwargs))
        assert count == 1
        assert len(violations) == 1, kwargs


def test_incomplete_record_fails():
    text = f"a.cu:1:1: remark: Function Name: _Z1k {TAG}\na.cu:1:1: remark:     VGPRs: 6 {TAG}\n"
    count, violations = chk.parse_hip_spill_log(text)
    assert count == 1
    assert violations and "incomplete" in violations[0]
