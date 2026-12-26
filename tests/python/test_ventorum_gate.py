# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""CPU-only tests of the ROCm gate script: operator table, rounds, pass rules, matrix and report."""

import itertools
import json
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_BENCH = Path(__file__).resolve().parents[2] / "benchmarks"
if not (_BENCH / "_ventorum_gate_rocm.py").is_file():
    pytest.skip("this source tree has no benchmark scripts", allow_module_level=True)
sys.path.insert(0, str(_BENCH))

import _ventorum_gate_adapters as adapters  # noqa: E402
import _ventorum_gate_rocm as rocm  # noqa: E402
import bench_ventorum_gate as gate  # noqa: E402

from tenuon import ops  # noqa: E402

TOLERANCE = {"float64": 1.0e-12, "float32": 1.0e-5}


# --------------------------------------------------------------------------
# Operator table
# --------------------------------------------------------------------------
def test_table_covers_the_gate():
    assert len(rocm.OPS) >= 12
    for op in rocm.OPS.values():
        assert len(set(op.sizes)) >= 5
        assert min(op.sizes) <= 256
        assert op.family in adapters.BUILDERS
    assert {160, 960, 4000, 16000} <= {size for op in rocm.OPS.values() for size in op.sizes}
    rows = rocm.plan()
    assert len(set(rows)) == len(rows)
    assert {dtype for _name, _size, dtype in rows} == {"float64", "float32"}


def test_plan_selects_operators_and_sizes():
    assert {r[0] for r in rocm.plan("=DenseLU")} == {"DenseLU"}
    assert {r[0] for r in rocm.plan("denselu, matrix_copy")} == {"DenseLU", "DenseLU_trans", "matrix_copy_layout"}
    assert rocm.plan("=DenseLU", 160) == [("DenseLU", n, d) for d in ("float64", "float32") for n in (64, 160)]
    assert rocm.plan("no such operator") == []


@pytest.mark.parametrize("name", [op.name for op in rocm.OPS.values() if not op.solve])
def test_operator_runs_on_the_cpu_backend(name):
    op = rocm.OPS[name]
    size = min(op.sizes)
    for dtype in op.dtypes:
        row, exact = rocm._row_inputs(op, gate, size, dtype)
        again, _ = rocm._row_inputs(op, gate, size, dtype)
        for key, value in row.items():
            assert np.array_equal(value, again[key])
            if isinstance(value, np.ndarray) and value.dtype.kind == "f":
                assert value.dtype == (np.float32 if dtype == "float32" and not op.wide else np.float64)
                assert np.array_equal(value, exact[key])
        out = op.bind(ops, row, dtype)()
        parts = [p for p in rocm._parts((op.pick or (lambda o: o))(out)) if p is not None]
        assert parts and all(np.isfinite(p).all() for p in parts)


@pytest.mark.parametrize(("n", "split", "wall"), [(16, 0, 2), (16, 5, 10), (64, 21, 42)])
def test_block_topology_parents_come_first(n, split, wall):
    order, parents = rocm.block_topology(n, split, wall)
    assert order.shape == (n,) and parents.shape == (n, 2)
    children = 0
    for g in range(n):
        for p in parents[g]:
            if p >= 0:
                children += 1
                assert order[p] < order[g]
    assert children >= n - 2


# --------------------------------------------------------------------------
# Steady rounds
# --------------------------------------------------------------------------
class _FakeTime:
    """A clock that only the calls and the waits move."""

    def __init__(self):
        self.now, self.waits = 0.0, []

    def perf_counter(self):
        return self.now

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds


@pytest.fixture
def bench(monkeypatch):
    fake, log = _FakeTime(), []
    monkeypatch.setattr(rocm, "time", fake)

    def comp(name, ms, cpu=False):
        def call():
            log.append(name)
            fake.now += ms * 1.0e-3

        return adapters.Comp(name, "source", call, cpu=cpu)

    return SimpleNamespace(time=fake, log=log, comp=comp, clock=rocm.Clock(lambda: None))


def test_each_timed_call_follows_untimed_calls_of_the_same_competitor(bench):
    ms = {"cpu": 1.0, "other": 0.2, "tenuon": 0.1}
    comps = [bench.comp("cpu", 1.0, cpu=True), bench.comp("other", 0.2), bench.comp("tenuon", 0.1)]
    samples = rocm.steady_rounds(bench.clock, comps, ms, dict.fromkeys(ms, 4), warmup=1, rounds=4)
    for name, values in samples.items():
        assert values == pytest.approx([ms[name]] * 4)
    runs = [(name, len(list(group))) for name, group in itertools.groupby(bench.log)]
    # The order changes from round to round, so the last competitor of a round starts the next one.
    assert [name for name, _ in runs[:5]] == ["tenuon", "other", "cpu", "other", "tenuon"]
    assert all(count > 5 for _, count in runs)
    # Only a competitor that follows a CPU competitor waits.
    after_cpu = sum(a == "cpu" for (a, _), _ in itertools.pairwise(runs))
    assert bench.time.waits == [rocm.IDLE_S] * after_cpu


def test_a_long_call_needs_no_untimed_call(bench):
    slow = bench.comp("slow", 250.0)
    assert bench.clock.steady(slow, 250.0) == pytest.approx(250.0)
    assert bench.log == ["slow"]


def test_a_slow_competitor_gets_few_rounds_and_no_warm_up(bench):
    comps = [bench.comp("slow", 900.0), bench.comp("tenuon", 1.0)]
    counts = {"slow": 3, "tenuon": 15}
    samples = rocm.steady_rounds(bench.clock, comps, {"slow": 900.0, "tenuon": 1.0}, counts, warmup=3, rounds=15)
    assert {name: len(values) for name, values in samples.items()} == counts
    assert bench.log.count("slow") == 3


@pytest.mark.parametrize(("warm", "expected"), [
    ({"tenuon": 10.0, "near": 9.0, "far": 22.0}, {"tenuon": 15, "near": 15, "far": 15}),
    ({"tenuon": 10.0, "near": 9.0, "far": 500.0}, {"tenuon": 15, "near": 15, "far": 3}),
    ({"tenuon": 28.0, "a": 1400.0, "b": 2500.0}, {"tenuon": 15, "a": 3, "b": 3}),
    ({"tenuon": 28.0, "a": 100.0}, {"tenuon": 15, "a": 10}),
    ({"tenuon": 0.1, "a": 4.0, "b": 0.2}, {"tenuon": 15, "a": 15, "b": 15}),
    ({"tenuon": 5000.0}, {"tenuon": 15}),
])
def test_round_plan(warm, expected):
    assert rocm.round_plan(warm, "tenuon", 15) == expected
    assert set(rocm.round_plan(warm, "tenuon", 1).values()) == {1}


# --------------------------------------------------------------------------
# Pass rules
# --------------------------------------------------------------------------
def _entry(cold, warm, steady, err, source="source"):
    return {"cold": cold, "warm": warm, "steady": steady, "max_rel_err": err, "source": source, "rounds": 15}


def _record(name="biot_savart_2d_proj", size=64, dtype="float64", own=(4.0, 1.0, 0.5), err=1.0e-15, **comps):
    comps = comps or {"ventorum_torch": _entry(3.0, 1.0, 1.0, 1.0e-14), "clean_torch": _entry(9.0, 2.0, 2.0, 1.0e-3)}
    return {"operator": name, "size": size, "dtype": dtype, "tenuon": _entry(*own, err, "Tenuon ROCm backend"),
            "comparators": comps, "notes": [], "seconds": 1.0}


def test_gate_rows_have_the_schema_of_the_checker():
    rows = rocm.gate_rows(_record())
    assert [r["regime"] for r in rows] == list(gate.REGIMES)
    for row in rows:
        assert set(row) == {"operator", "size", "dtype", "regime", "tenuon_ms", "tenuon_max_rel_err", "comparators"}
        assert set(row["comparators"]) == {"ventorum_torch", "clean_torch"}
        for comp in row["comparators"].values():
            assert set(comp) == {"ms", "max_rel_err", "source"}


def test_judge_uses_the_best_competitor():
    cold, warm, steady = (rocm.judge(r, TOLERANCE) for r in rocm.gate_rows(_record()))
    assert (cold["best"], cold["pass"], cold["speedup"]) == ("ventorum_torch", False, 0.75)
    assert warm["pass"] and warm["speedup"] == 1.0
    assert steady["pass"] and steady["speedup"] == 2.0
    # The error limit is the tolerance or the error of the best competitor, not of another one.
    row = rocm.gate_rows(_record(err=1.0e-9))[2]
    assert not rocm.judge(row, TOLERANCE)["valid"] and not rocm.judge(row, TOLERANCE)["pass"]
    row["comparators"]["ventorum_torch"]["max_rel_err"] = 1.0e-8
    assert rocm.judge(row, TOLERANCE)["pass"]


def test_failing_rows_agree_with_the_summary():
    records = [_record(), _record(size=160, own=(1.0, 3.0, 2.0)), _record(size=960, own=(1.0, 0.5, 0.5), err=1.0)]
    rows = [r for rec in records for r in rocm.gate_rows(rec)]
    failing = rocm.failing_rows(rows, TOLERANCE)
    summary = gate._summary(rows)
    for regime in gate.REGIMES:
        failed = sum(r["regime"] == regime for r, _ in failing)
        assert summary[regime]["rows"] == 3 and summary[regime]["passed"] == 3 - failed
    speeds = [j["speedup"] for _, j in failing]
    assert speeds == sorted(speeds)
    text = "\n".join(rocm.failing_table(rows, TOLERANCE))
    assert text.count("INVALID") == 3 and "### steady: 2 rows" in text
    assert "All rows pass." in "\n".join(rocm.failing_table(rocm.gate_rows(_record(own=(1.0, 1.0, 1.0))), TOLERANCE))


# --------------------------------------------------------------------------
# Matrix and report
# --------------------------------------------------------------------------
_ENVIRONMENT = {
    "backend": "rocm", "gpu": "test device", "sm": "", "gfx": "gfx1101", "wave_size": 32, "driver": "test driver",
    "rocm": "7.2.1", "cuda": "not available", "torch": "2.9.1", "warp": "not available on ROCm", "tenuon_commit": "abc",
}


def _finished_run(folder, records):
    folder.mkdir()
    for rec in records:
        rocm._write(rocm.row_file(folder, rec["operator"], rec["size"], rec["dtype"]), rec)
    rocm._write(folder / "environment.json", {
        "environment": _ENVIRONMENT, "controls": [{"check": "a control", "result": "ok"}], "availability": {},
        "cpu_threads": {"tenuon_cpu": 6},
    })


def test_run_writes_the_matrix_and_the_report(tmp_path, monkeypatch, capsys):
    def no_process(*_args, **_kwargs):
        raise AssertionError("a finished run must not start the row server")

    monkeypatch.setattr(rocm.subprocess, "run", no_process)
    out = tmp_path / "matrix.json"
    _finished_run(tmp_path / "matrix.json.rows", [_record(dtype=d) for d in ("float64", "float32")])
    args = gate._parse_args(["--backend", "rocm", "--out", str(out), "--out-md", str(tmp_path / "report.md"),
                             "--resume", "--only", "=biot_savart_2d_proj", "--max-size", "64"])
    assert rocm.run(args, gate) == 0
    text = out.read_text(encoding="utf-8")
    data = json.loads(text)
    assert set(data) == {"schema", "environment", "tolerance", "rows"} and data["schema"] == 1
    assert data["tolerance"] == TOLERANCE and len(data["rows"]) == 6
    assert "null" not in text and "NaN" not in text
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    for part in ("ROCm gate report", "## Measurement method", "## Rows that do not pass", "Warp: not available on ROCm",
                 "a control", "6 threads", "ventorum_torch"):
        assert part in report
    assert "None" not in report and "\u2014" not in report
    assert socket.gethostname().lower() not in (text + report).lower()
    assert "2 of 2 rows pass" in capsys.readouterr().out


def test_an_incomplete_run_reports_the_missing_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(rocm.subprocess, "run", lambda *_a, **_k: SimpleNamespace(returncode=rocm.EXIT_PARTIAL))
    _finished_run(tmp_path / "matrix.json.rows", [_record()])
    args = gate._parse_args(["--backend", "rocm", "--out", str(tmp_path / "matrix.json"), "--resume",
                             "--out-md", str(tmp_path / "report.md"), "--only", "=biot_savart_2d_proj", "--max-size", "64"])
    assert rocm.run(args, gate) == rocm.EXIT_PARTIAL
    assert "This run is not complete: `1` rows are missing." in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_a_new_run_deletes_old_rows_and_keeps_compiled_kernels(tmp_path, monkeypatch):
    monkeypatch.setattr(rocm.subprocess, "run", lambda *_a, **_k: SimpleNamespace(returncode=1))
    folder = tmp_path / "matrix.json.rows"
    _finished_run(folder, [_record()])
    rocm._write(folder / "prime__biot_savart_2d_proj.json", {"compiled": []})
    args = gate._parse_args(["--backend", "rocm", "--out", str(tmp_path / "matrix.json"), "--only", "=biot_savart_2d_proj"])
    assert rocm.run(args, gate) == 1
    assert sorted(p.name for p in folder.glob("*.json")) == ["config.json", "prime__biot_savart_2d_proj.json"]


def test_compensated_paths_are_side_by_side():
    torch_row = {"ventorum_torch": _entry(1.0, 1.0, 1.0, 1.0e-6)}
    names = ("biot_savart_2d_proj", "biot_savart_2d_proj_acc64", "biot_savart_2d_proj_mixed", "biot_savart_2d_proj_vjp")
    rows = rocm.compensated_rows([_record(n, dtype="float32", **torch_row) for n in names])
    assert len(rows) == 4 and {r["operator"] for r in rows} == {"biot_savart_2d_proj"}
    assert sum(r["path"].startswith("ventorum_torch") for r in rows) == 1
    assert rocm.compensated_rows([_record(names[0], dtype="float64")]) == []


def test_rocminfo_text_gives_the_target_and_the_wave_size(monkeypatch):
    # The value "32(0x20)" is not a plain number. The report had no wave size because of it.
    text = "\n".join(["Runtime Version:         1.18", "  Name:                    a processor",
                      "  Name:                    gfx1101", "  Wavefront Size:          32(0x20)"])
    monkeypatch.setattr(gate, "_rocminfo", lambda: text)
    monkeypatch.setattr(gate, "_rocm_release", lambda: "7.2.1")
    assert gate._detect_rocm_info(None) == ("7.2.1", "gfx1101", 32)


# --------------------------------------------------------------------------
# Server parts
# --------------------------------------------------------------------------
def test_the_server_modules_do_not_import_tenuon():
    # The server forks one process per row. A loaded backend would not survive the fork.
    code = "import sys, _ventorum_gate_rocm; sys.exit('tenuon' in sys.modules or 'torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=_BENCH, check=False).returncode == 0


def test_a_snapshot_without_cython_sources_is_not_built(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    assert adapters.build_cython(snapshot, tmp_path / "out").startswith("not built")
    assert list(snapshot.iterdir()) == []


def test_the_lock_is_held_in_turns(tmp_path):
    fcntl = pytest.importorskip("fcntl")
    path = tmp_path / "lock"

    def is_free():
        with path.open("a") as other:
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return False
            return True

    turns = rocm.Turns(str(path), 1000.0)
    turns.hold()
    assert not is_free()
    turns.release()
    assert is_free()
    rocm.Turns(None, 1.0).hold()


def test_error_measures():
    torch = pytest.importorskip("torch")
    ref = np.linspace(-3.0, 4.0, 24).reshape(8, 3)
    out = ref.copy()
    assert rocm.max_rel_err(torch, out, ref, "cpu") == 0.0
    out[7, 2] += 1.0e-6
    for block in (1, 7, 1 << 20):
        assert rocm.max_rel_err(torch, out, ref, "cpu", block) == pytest.approx(1.0e-6 / 4.0)
    assert rocm.max_rel_err(torch, 1.0e-3 * out, 1.0e-3 * ref, "cpu") == pytest.approx(1.0e-9)
    assert rocm.max_rel_err(torch, (ref, out), (ref, ref), "cpu") == pytest.approx(1.0e-6 / 4.0)
    out[0, 0] = np.nan
    assert rocm.max_rel_err(torch, out, ref, "cpu") == rocm.NOT_FINITE
    with pytest.raises(ValueError, match="shape"):
        rocm.max_rel_err(torch, ref[:4], ref, "cpu")
    with pytest.raises(ValueError, match="outputs"):
        rocm.max_rel_err(torch, ref, (ref, ref), "cpu")
    a = torch.eye(4, dtype=torch.float64) * 4.0 + 0.1
    b = torch.ones((4, 2), dtype=torch.float64)
    x = torch.linalg.solve(a, b)
    assert rocm.backward_error(torch, a, b, x) < 1.0e-15
    assert rocm.backward_error(torch, a, b, x + 1.0e-3) > 1.0e-4
