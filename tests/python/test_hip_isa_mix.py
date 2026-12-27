# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Regression tests for scripts/hip_isa_mix.py (hot-loop instruction mix of one kernel)."""

import importlib.util
import pathlib
import sys

_SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "hip_isa_mix.py"
_spec = importlib.util.spec_from_file_location("hip_isa_mix", _SCRIPT)
mix = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mix
_spec.loader.exec_module(mix)

# Two loops: the first back-edge block has no float64 instruction. The script raised
# KeyError when it compared a later loop against this first candidate.
_ASM = """\
_Z6kernelPd:
\ts_load_b64 s[0:1], s[0:1], 0x0
.LBB0_1:
\tv_add_nc_u32 v1, v1, 1
\ts_cbranch_scc1 .LBB0_1
.LBB0_2:
\tv_fma_f64 v[2:3], v[4:5], v[6:7], v[2:3]
\tv_mul_f64 v[2:3], v[2:3], v[8:9]
\tv_rsq_f64 v[10:11], v[2:3]
\tglobal_load_b64 v[4:5], v0, s[0:1]
\ts_cbranch_vccnz .LBB0_2
\ts_endpgm
\t.size _Z6kernelPd, .-_Z6kernelPd
"""


def test_hot_loop_after_loop_without_fp64():
    res = mix.analyze(mix.kernel_text(_ASM, "kernelPd"))
    hot = res["hot_loop"]
    assert hot["label"] == ".LBB0_2"
    assert hot["counts"]["fp64_valu"] == 2
    assert hot["counts"]["fp64_special"] == 1
    assert hot["counts"]["vector_memory"] == 1
    assert res["kernel_total"]["other_valu"] == 1
