# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Compute GPU roofline bounds from the bench_stream_triad output.

bench_stream_triad prints one ``[GPU properties]`` line (compute units, engine clock,
architecture, wave size) and the measured STREAM triad bandwidth. This script turns
them into the bounds used by the gate report:

* attainable memory bandwidth: the measured triad bandwidth (float64 and float32),
* peak vector FP32 and FP64 rates: compute units x lanes per clock x 2 (FMA) x clock.
  HIP counts work-group processors on RDNA GPUs, and each one has two compute units,
* the ridge points (flop per byte) of FP32 and FP64.

Lanes per compute unit and clock come from the vendor architecture documents:

* RDNA 3 (gfx11): 2 SIMD32 per compute unit (64 FP32 lanes), dual-issue VOPD doubles
  FP32 throughput for paired instructions ("AMD RDNA 3 Instruction Set Architecture
  Reference Guide", 2023). FP64 runs at 1/32 of the FP32 lane rate. This is a measured
  value: a wave of 32 lanes needs 32 clocks for each FP64 add, multiply or FMA on an
  RX 7700 XT. The data sheet of this GPU gives two times this rate.
* RDNA 1/2 (gfx10): 64 FP32 lanes, FP64 at 1/16 ("RDNA 2 ISA Reference Guide", 2020).
* CDNA 2/3 (gfx90a, gfx942): 64 FP32 lanes, FP64 vector at the FP32 lane rate,
  packed FP32 doubles FP32 ("AMD CDNA 2/3 Instruction Set Architecture", 2021, 2023).
* CDNA 1 (gfx908): 64 FP32 lanes, FP64 at 1/2.

With -ffp-contract=off a multiply and an add are two instructions, so code without
explicit fma() reaches at most half of the FMA peak.

Usage: python scripts/rocm_roofline.py <bench_stream_triad log> [--json out.json] [--md out.md]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

PROP_RE = re.compile(r"\[GPU properties\](.*)")
KV_RE = re.compile(r'(\w+)=("([^"]*)"|\S+)')
TRIAD_RE = re.compile(r"\[(ROCm|CUDA) STREAM Triad (FP32|FP64)\].*bandwidth=([0-9.]+) GB/s")

# (CUs per multiprocessor of HIP, FP32 lanes per CU per clock, FP32 dual-issue factor, FP64 lanes per CU per clock)
ARCH_TABLE = {
    "gfx11": (2, 64, 2, 2),
    "gfx10": (2, 64, 1, 4),
    "gfx90a": (1, 64, 2, 64),
    "gfx942": (1, 64, 2, 64),
    "gfx908": (1, 64, 1, 32),
}


def arch_rates(arch: str) -> tuple[int, int, int, int]:
    """Return the lane table entry for a gfx architecture string."""
    base = arch.split(":")[0]
    for key, val in ARCH_TABLE.items():
        if base == key or base.startswith(key):
            return val
    raise SystemExit(f"Unknown architecture {arch!r}: add it to ARCH_TABLE with a source")


def parse(text: str) -> dict:
    """Parse the properties line and the triad bandwidths of a bench_stream_triad log."""
    props: dict[str, str] = {}
    triad: dict[str, float] = {}
    for line in text.splitlines():
        m = PROP_RE.search(line)
        if m:
            for k, v, q in KV_RE.findall(m.group(1)):
                props[k] = q if q else v
        t = TRIAD_RE.search(line)
        if t:
            triad[t.group(2)] = float(t.group(3))
    if not props or not triad:
        raise SystemExit("The log has no [GPU properties] line or no GPU triad result")
    return {"props": props, "triad_gbps": triad}


def bounds(parsed: dict) -> dict:
    """Return the roofline bounds."""
    p = parsed["props"]
    units, fp32_lanes, dual, fp64_lanes = arch_rates(p["arch"])
    cus = units * int(p["compute_units"])
    clock_ghz = int(p["clock_khz"]) / 1.0e6
    fp32_fma = cus * fp32_lanes * 2 * clock_ghz  # GFLOP/s, FMA = 2 flop
    fp64_fma = cus * fp64_lanes * 2 * clock_ghz
    bw64 = parsed["triad_gbps"].get("FP64", 0.0)
    bw32 = parsed["triad_gbps"].get("FP32", 0.0)
    bus = int(p.get("memory_bus_bits", "0"))
    mclk = int(p.get("memory_clock_khz", "0"))
    return {
        "gpu": p.get("name", ""),
        "arch": p["arch"],
        "compute_units": cus,
        "engine_clock_ghz": clock_ghz,
        "wave_size": int(p.get("wave_size", "0")),
        "l2_bytes": int(p.get("l2_bytes", "0")),
        "peak_fp32_gflops_fma": fp32_fma,
        "peak_fp32_gflops_dual_issue": fp32_fma * dual,
        "peak_fp64_gflops_fma": fp64_fma,
        "peak_fp64_gflops_no_contraction": fp64_fma / 2.0,
        "measured_triad_gbps_fp64": bw64,
        "measured_triad_gbps_fp32": bw32,
        "reported_bandwidth_gbps_info": 2.0 * mclk * 1.0e3 * bus / 8.0 / 1.0e9,
        "ridge_fp64_flop_per_byte": fp64_fma / bw64 if bw64 > 0 else 0.0,
        "ridge_fp32_flop_per_byte": fp32_fma / bw32 if bw32 > 0 else 0.0,
    }


def to_markdown(b: dict) -> str:
    """Render the bounds as a Markdown table."""
    rows = [
        ("GPU", b["gpu"]),
        ("Architecture", b["arch"]),
        ("Compute units", b["compute_units"]),
        ("Engine clock (GHz)", f"{b['engine_clock_ghz']:.3f}"),
        ("Wave size", b["wave_size"]),
        ("Peak FP32 (GFLOP/s, FMA)", f"{b['peak_fp32_gflops_fma']:.0f}"),
        ("Peak FP32 (GFLOP/s, dual issue)", f"{b['peak_fp32_gflops_dual_issue']:.0f}"),
        ("Peak FP64 (GFLOP/s, FMA)", f"{b['peak_fp64_gflops_fma']:.0f}"),
        ("Peak FP64 (GFLOP/s, no contraction)", f"{b['peak_fp64_gflops_no_contraction']:.0f}"),
        ("Measured triad bandwidth FP64 (GB/s)", f"{b['measured_triad_gbps_fp64']:.1f}"),
        ("Measured triad bandwidth FP32 (GB/s)", f"{b['measured_triad_gbps_fp32']:.1f}"),
        ("Ridge point FP64 (flop/byte)", f"{b['ridge_fp64_flop_per_byte']:.2f}"),
        ("Ridge point FP32 (flop/byte)", f"{b['ridge_fp32_flop_per_byte']:.2f}"),
    ]
    lines = ["| Quantity | Value |", "| --- | --- |"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Parse a triad log and print or write the roofline bounds."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=pathlib.Path)
    ap.add_argument("--json", type=pathlib.Path, default=None)
    ap.add_argument("--md", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)
    b = bounds(parse(args.log.read_text(encoding="utf-8", errors="replace")))
    md = to_markdown(b)
    if args.json:
        args.json.write_text(json.dumps(b, indent=2), encoding="utf-8")
    if args.md:
        args.md.write_text(md, encoding="utf-8")
    sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
