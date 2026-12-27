# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""CPU-only tests of the ROCm gate script: operator table, rounds, pass rules, matrix and report."""

import itertools
import json
import math
import multiprocessing
import os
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


@pytest.mark.parametrize("n", rocm.PLANE)
def test_panel_strengths_are_continuous_and_smooth(n):
    x = rocm._plane_inputs(gate, n)
    first, second = x["strength_1"], x["strength_2"]
    assert np.array_equal(second[:-1], first[1:])
    assert abs(second[-1] - first[0]) <= 1.0e-12 * np.abs(first).max()
    assert np.abs(second - first).max() <= 50.0 / n * np.ptp(first)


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


class _FakeSide:
    """The competitors of one process, given as {name: call time in ms}."""

    def __init__(self, bench, cpu, **ms):
        self.names, self.ms, self.clock, self.comps = list(ms), ms, rocm.Clock(lambda: None), {}
        for name in ms:
            self.comps[name] = adapters.Comp(name, "source", lambda name=name: self._call(bench, name), cpu=cpu)

    def _call(self, bench, name):
        bench.log.append(name)
        bench.time.now += self.ms[name] * 1.0e-3

    def steady(self, names):
        return [self.clock.steady(self.comps[n], self.ms[n]) for n in names]


@pytest.fixture
def bench(monkeypatch):
    fake = _FakeTime()
    monkeypatch.setattr(rocm, "time", fake)
    return SimpleNamespace(time=fake, log=[])


def test_each_timed_call_follows_untimed_calls_of_the_same_competitor(bench):
    sides = [_FakeSide(bench, True, cpu_a=1.0, cpu_b=2.0), _FakeSide(bench, False, other=0.2, tenuon=0.1)]
    ms = sides[0].ms | sides[1].ms
    samples = rocm.steady_rounds(sides, dict.fromkeys(ms, 4), warmup=1, rounds=4)
    for name, values in samples.items():
        assert values == pytest.approx([ms[name]] * 4)
    runs = [(name, len(list(group))) for name, group in itertools.groupby(bench.log)]
    # The order changes from round to round, so the last competitor of a round starts the next one.
    assert [name for name, _ in runs[:7]] == ["tenuon", "other", "cpu_b", "cpu_a", "cpu_b", "other", "tenuon"]
    assert all(count > rocm.RAMP_CALLS[0] for _, count in runs)
    # One wait follows each timed call of a CPU competitor.
    assert bench.time.waits == [rocm.IDLE_S] * (5 * 2)


@pytest.mark.parametrize(("ms", "calls"), [(0.1, 11), (2.0, 6), (8.0, 4), (20.0, 2), (250.0, 1)])
def test_number_of_untimed_calls(bench, ms, calls):
    assert _FakeSide(bench, False, one=ms).steady(["one"]) == pytest.approx([ms])
    assert bench.log == ["one"] * calls


def test_a_slow_competitor_gets_few_rounds_and_no_warm_up(bench):
    counts = {"slow": 3, "tenuon": 15}
    samples = rocm.steady_rounds([_FakeSide(bench, False, slow=900.0, tenuon=1.0)], counts, warmup=3, rounds=15)
    assert {name: len(values) for name, values in samples.items()} == counts
    assert bench.log.count("slow") == 3


def test_spread_is_relative_to_the_median():
    assert rocm.spread([2.0]) == 0.0
    assert rocm.spread([1.0, 2.0, 3.0]) == 1.0
    assert rocm.spread([10.0] * 14 + [1000.0]) == 0.0


@pytest.mark.parametrize(("warm", "expected"), [
    ({"tenuon": 10.0, "near": 9.0, "far": 22.0}, {"tenuon": 15, "near": 15, "far": 15}),
    ({"tenuon": 10.0, "near": 9.0, "far": 500.0}, {"tenuon": 15, "near": 15, "far": 3}),
    ({"tenuon": 28.0, "a": 1400.0, "b": 2500.0}, {"tenuon": 15, "a": 3, "b": 3}),
    ({"tenuon": 28.0, "a": 100.0}, {"tenuon": 15, "a": 5}),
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
        "cpu_threads": {"tenuon_cpu": 6}, "idle": {"cores": 1.95, "busy_ms": 0.0612, "pause_ms": 0.587},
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
                 "a control", "6 threads", "ventorum_torch", "1.9 CPU cores", "0.06 ms", "0.59 ms"):
        assert part in " ".join(report.split())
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


_SIDE_SCRIPT = """
import json, multiprocessing, sys
import _ventorum_gate_rocm as rocm
if __name__ == "__main__":
    cfg = json.loads(sys.argv[1])
    rocm._CONTEXT = multiprocessing.get_context(sys.argv[2])
    side = rocm.Child(cfg, ["cpu", "biot_savart_2d_proj", 64, "float32"])
    side.first = side.answer()
    side.pause()
    side.resume()
    out = {"first": side.first, "names": side.names, "steady": side.steady(side.names * 2)}
    side.close()
    out["exit"] = side.process.exitcode
    bad = rocm.Child(cfg, ["cpu", "no such operator", 64, "float32"])
    try:
        bad.answer()
    except RuntimeError as exc:
        out["error"] = str(exc)
    bad.close()
    print(json.dumps(out))
"""


@pytest.mark.parametrize("method", ["fork", "spawn"])
def test_a_side_of_a_row_runs_in_its_own_process(tmp_path, method):
    pytest.importorskip("torch")
    if method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"this platform has no start method {method}")
    cfg = json.dumps({"folder": str(tmp_path), "ventorum": "", "seed": 1})
    done = subprocess.run([sys.executable, "-c", _SIDE_SCRIPT, cfg, method], cwd=_BENCH, capture_output=True, text=True,
                          check=False)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    assert out["names"] == ["tenuon_cpu"] and out["exit"] == 0 and out["first"]["notes"] == []
    first = out["first"]["competitors"]["tenuon_cpu"]
    assert first["cold"] > 0.0 and first["warm"] > 0.0 and first["max_rel_err"] < 1.0e-5
    assert len(out["steady"]) == 2 and min(out["steady"]) > 0.0
    # A failed child gives an error in the server, and the log keeps the reason.
    assert out["error"] == "a child process failed"
    assert "no such operator" in (tmp_path / "log.txt").read_text(encoding="utf-8")


def test_the_main_process_starts_again_without_a_device_context(monkeypatch):
    calls = []
    monkeypatch.setattr(rocm, "os", SimpleNamespace(name="posix", environ={"A": "1"}, execve=lambda *a: calls.append(a)))
    rocm.leave_device("rocm")
    rocm.os.environ["TENUON_GPU_PRELOAD"] = "0"
    rocm.leave_device("auto")
    rocm.leave_device("rocm")
    assert len(calls) == 2
    for _program, argv, env in calls:
        assert argv[-2:] == ["--backend", "rocm"] and env == {"A": "1", "TENUON_GPU_PRELOAD": "0"}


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
    assert turns.hold() and not turns.hold()
    assert not is_free()
    turns.release()
    assert is_free()
    assert turns.hold()
    turns.release()
    turns = rocm.Turns(None, 1000.0)
    assert turns.hold() and not turns.hold()


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="this platform cannot bind a process to a core")
def test_the_load_of_other_programs_is_measured():
    # The load average and the process list of a virtual machine do not show the programs of its host.
    core = min(os.sched_getaffinity(0))
    code = f"import os; os.sched_setaffinity(0, {{{core}}})\nprint(flush=True)\nwhile True: pass"
    with subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE) as other:
        try:
            other.stdout.readline()
            assert 0.25 < rocm.other_cores(0.2) <= len(os.sched_getaffinity(0))
        finally:
            other.kill()


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="this platform cannot bind a process to a core")
@pytest.mark.parametrize(("loads", "used"), [
    ([0.01, 0.02, 0.03, 0.04], [0, 1, 2, 3]),
    ([0.01, 0.97, 0.03, 0.04], [0, 2, 3]),
    ([0.30, 0.25, 0.26, 0.24], [1, 2, 3]),
    ([0.90, 0.10, 0.80, 0.20], [1, 3]),
    ([0.99, 0.97, 0.98, 0.99], [1]),
])
def test_a_run_leaves_the_cores_of_other_programs_free(loads, used, monkeypatch):
    monkeypatch.setattr(rocm, "core_loads", lambda _seconds: dict(enumerate(loads)))
    plan = rocm.plan_cores()
    assert plan == {"used": used, "all": 4, "load": pytest.approx(sum(loads))}


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="this platform cannot bind a process to a core")
def test_all_parts_of_a_run_use_the_same_cores(tmp_path, monkeypatch):
    before, seen = os.sched_getaffinity(0), []
    core = min(before)
    plans = [{"used": [core], "all": 99, "load": 98.0}, {"used": sorted(before), "all": 99, "load": 0.0}]
    monkeypatch.setattr(rocm, "plan_cores", lambda _lock: plans.pop(0))
    monkeypatch.setattr(rocm.subprocess, "run", lambda *_a, **_k: (
        seen.append(os.sched_getaffinity(0)), SimpleNamespace(returncode=rocm.EXIT_PARTIAL))[1])
    _finished_run(tmp_path / "matrix.json.rows", [_record()])
    options = ["--backend", "rocm", "--out", str(tmp_path / "matrix.json"), "--out-md", str(tmp_path / "report.md"),
               "--only", "=biot_savart_2d_proj", "--max-size", "64"]
    for part in ([], ["--resume"], ["--resume"], []):
        rocm.run(gate._parse_args(options + part), gate)
        assert os.sched_getaffinity(0) == before
    assert seen == [{core}, {core}, {core}, before]


@pytest.mark.parametrize(("used", "text"), [
    ([0, 1, 2, 3], "This run uses all 4 cores. During the run"),
    ([0, 1, 3], "In this run other programs used 1.0 CPU cores at the start, so all processes of the run use 3 of the 4"
                " cores. During the run"),
])
def test_the_report_tells_how_many_cores_the_run_uses(used, text):
    record = {"load": [0.02], "cores": {"used": used, "all": 4, "load": 1.02}}
    lines = " ".join(" ".join(rocm.method_lines({"rounds": 15, "warmup": 3}, record)).split())
    assert text in lines
    assert ("So the machine was quiet." in lines) == (len(used) == 4)
    assert ("So the cores of the run were quiet." in lines) == (len(used) == 3)


@pytest.mark.parametrize(("load", "text", "absent"), [
    ([0.02, 0.114], "largest load of this run was 0.11 CPU cores. So the machine was quiet.", "can be faster"),
    ([0.02, 1.02], "largest load of this run was 1.02 CPU cores. In 1 of 2 rows the load was larger", "was quiet"),
    ([0.02, math.inf], "largest load of this run was 0.02 CPU cores. In 1 of 2 rows", "was quiet"),
    ([math.inf], "In 1 of 1 rows the load was larger or not measured.", "largest load of this run"),
])
def test_the_report_tells_if_the_machine_was_quiet(load, text, absent):
    lines = " ".join(" ".join(rocm.method_lines({"rounds": 15, "warmup": 3}, {"load": load})).split())
    assert text in lines and absent not in lines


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
