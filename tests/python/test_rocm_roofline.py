# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of scripts/rocm_roofline.py with logs of bench_stream_triad."""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

_PATH = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "rocm_roofline.py"
_SPEC = importlib.util.spec_from_file_location("rocm_roofline", _PATH)
roofline = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(roofline)

_LOG = """[GPU properties] name="Test GPU" arch={arch} compute_units={units} clock_khz=2500000 wave_size={wave} l2_bytes=0
[ROCm STREAM Triad FP32] n=1 bandwidth=300.0 GB/s
[ROCm STREAM Triad FP64] n=1 bandwidth=320.0 GB/s
"""


@pytest.mark.parametrize(("arch", "units", "wave", "cus", "fp64"), [
    ("gfx1101", 27, 32, 54, 540.0),  # RDNA: HIP counts work-group processors with two compute units
    ("gfx1034", 8, 32, 16, 320.0),
    ("gfx90a:xnack-", 104, 64, 104, 33280.0),
])
def test_peak_rates_use_all_compute_units(arch, units, wave, cus, fp64):
    b = roofline.bounds(roofline.parse(_LOG.format(arch=arch, units=units, wave=wave)))
    assert b["compute_units"] == cus
    assert b["peak_fp32_gflops_fma"] == pytest.approx(cus * 64 * 2 * 2.5)
    assert b["peak_fp64_gflops_fma"] == pytest.approx(fp64)
    assert b["ridge_fp64_flop_per_byte"] == pytest.approx(fp64 / 320.0)
    assert f"| Compute units | {cus} |" in roofline.to_markdown(b)


def test_an_unknown_architecture_stops_the_script():
    with pytest.raises(SystemExit, match="gfx1"):
        roofline.arch_rates("gfx1")


def test_a_log_without_results_stops_the_script():
    with pytest.raises(SystemExit, match="no"):
        roofline.parse("nothing")
