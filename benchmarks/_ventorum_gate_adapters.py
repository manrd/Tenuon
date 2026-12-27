# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Consumer competitors of the ROCm rows of bench_ventorum_gate.py.

Each builder packs the inputs of one gate row for the functions of the read-only
consumer snapshot and returns the competitors. The packing is not timed. A timed call
runs only functions of the consumer, the allocation of the output, and a contraction
or a loop where the consumer has no function with the same output.

This module holds no kernel mathematics and changes no file of the snapshot. It does
not import Tenuon, because the row server of the gate loads it before the fork.

Competitor names
----------------
ventorum_torch
    PyTorch kernels of the consumer with inputs and outputs on the device.
ventorum_numba_cpu, ventorum_cython_cpu
    Compiled CPU kernels of the consumer. The Cython kernels need a build outside the
    snapshot (see :func:`build_cython`).
ventorum_numpy_cpu
    Array functions of the consumer, only where it has no compiled CPU kernel.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

FAR_RATIO = 5.0
#: Largest size of the competitors that build (N_t, N_s, 3) arrays on the host.
NUMPY_LIMIT = 960
#: Largest temporary pair tensor in bytes that an adapter requests on the device.
PAIR_BYTES = 1_500_000_000

_MODULES = {
    "vortex": "ventorum.aero.vortex",
    "lattice_nb": "ventorum.aero.vortex_numba",
    "ring": "ventorum.aero.vortex_ring",
    "ring_nb": "ventorum.aero.vortex_ring_numba",
    "vjp_nb": "ventorum.aero.vortex_vjp_numba",
    "kt": "ventorum.gpu.kernels_torch",
    "ring_t": "ventorum.gpu.ring_kernels_torch",
    "vjp_t": "ventorum.gpu.vjp_kernels_torch",
    "engine": "ventorum.gpu.engine",
    "gpu_bodies": "ventorum.gpu.bodies",
    "topology": "ventorum.sensitivity.kernels",
    "bodies": "ventorum.bodies.aerodynamics",
    "panel_nb": "ventorum.panel3d.kernels_numba",
    "panel_t": "ventorum.panel3d.kernels_torch",
    "plane": "ventorum.panel2d.influence",
    "plane_nb": "ventorum.panel2d.viscous_numba",
    "chain_nb": "ventorum.panel2d._elimination",
}
_CYTHON_MODULES = ("vortex_cython", "vortex_vjp_cython")


@dataclass
class Comp:
    """One competitor of a gate row.

    ``cpu`` marks a competitor that does not use the device. ``post`` maps the raw
    output to the reference convention for the error check, outside the timed call.
    """

    name: str
    source: str
    fn: Callable[[], Any]
    cpu: bool = False
    post: Callable[[Any], Any] | None = None


@dataclass
class Snapshot:
    """The imported consumer modules and the availability notes."""

    mods: SimpleNamespace
    notes: dict[str, str] = field(default_factory=dict)


@dataclass
class Row:
    """Inputs of one gate row: float64 host arrays with the values of the row dtype.

    ``torch`` is None when only the CPU competitors are wanted.
    """

    mods: SimpleNamespace
    torch: Any | None
    data: dict[str, Any]
    dtype: str
    size: int

    def f64(self, a: Any) -> Any:
        """Copy an array to a contiguous float64 device tensor."""
        return self.torch.as_tensor(np.ascontiguousarray(a, dtype=np.float64), device="cuda")

    def ints(self, a: Any, kind: str = "int64") -> Any:
        """Copy an integer array to a contiguous device tensor."""
        return self.torch.as_tensor(np.ascontiguousarray(a, dtype=kind), device="cuda")

    def real(self) -> Any:
        """Return the torch dtype of the row."""
        return self.torch.float32 if self.dtype == "float32" else self.torch.float64


# --------------------------------------------------------------------------
# Snapshot
# --------------------------------------------------------------------------
def build_cython(snapshot: str | Path, out_dir: str | Path) -> str:
    """Compile the Cython kernels of the snapshot in a folder outside it.

    Parameters
    ----------
    snapshot : str or Path
        Folder of the consumer snapshot. It is only read.
    out_dir : str or Path
        Build folder. Existing extensions are used again.

    Returns
    -------
    str
        ``"built"``, or ``"not built"`` with the reason. A failed build is not tried again
        until the file ``not_built.txt`` in the build folder is deleted.
    """
    out = Path(out_dir)
    failure = out / "not_built.txt"
    if all(_extension_file(out, name) for name in _CYTHON_MODULES):
        return "built"
    if failure.is_file():
        return failure.read_text(encoding="utf-8").strip()
    out.mkdir(parents=True, exist_ok=True)
    for name in _CYTHON_MODULES:
        source = Path(snapshot) / "ventorum" / "aero" / f"{name}.pyx"
        if not source.is_file():
            return f"not built ({name}.pyx is not in the snapshot)"
        shutil.copyfile(source, out / source.name)
    flags = ["/O2", "/openmp"] if os.name == "nt" else ["-O3", "-march=native", "-fopenmp"]
    link = [] if os.name == "nt" else ["-fopenmp"]
    code = (
        "import numpy\n"
        "from Cython.Build import cythonize\n"
        "from setuptools import Extension, setup\n"
        f"ext = [Extension(n, [n + '.pyx'], include_dirs=[numpy.get_include()], extra_compile_args={flags!r},"
        f" extra_link_args={link!r}) for n in {_CYTHON_MODULES!r}]\n"
        "setup(name='gate_cython', script_args=['build_ext', '--inplace', '-j2'], ext_modules=cythonize(ext))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=out, capture_output=True, text=True, check=False)
    if done.returncode == 0 and all(_extension_file(out, name) for name in _CYTHON_MODULES):
        return "built"
    tail = [line.strip() for line in (done.stderr or done.stdout).splitlines() if line.strip()]
    reason = f"not built ({tail[-1][:160] if tail else 'no compiler output'})"
    failure.write_text(reason + "\n", encoding="utf-8")
    return reason


def _extension_file(folder: Path, name: str) -> Path | None:
    files = [p for p in sorted(folder.glob(f"{name}.*")) if p.suffix in (".so", ".pyd")]
    return files[0] if files else None


def load(path: str | Path, cython_dir: str | Path | None = None) -> Snapshot:
    """Import the consumer kernels and select its own backends.

    The consumer can call Tenuon. The environment settings and the direct calls of the
    kernel functions keep it on its own PyTorch, Numba and Cython code.
    """
    os.environ["VENTORUM_GPU_KERNELS"] = "torch"
    os.environ["VENTORUM_KERNEL"] = "numba"
    root = str(Path(path).expanduser().resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    mods, notes = SimpleNamespace(), {}
    for name in _CYTHON_MODULES:
        setattr(mods, name, None)
        found = _extension_file(Path(cython_dir), name) if cython_dir else None
        if found is None:
            continue
        full = f"ventorum.aero.{name}"
        try:
            spec = importlib.util.spec_from_file_location(full, found)
            module = importlib.util.module_from_spec(spec)
            sys.modules[full] = module
            spec.loader.exec_module(module)
            setattr(mods, name, module)
        except Exception as exc:  # noqa: BLE001 - the extension is optional
            sys.modules.pop(full, None)
            notes[name] = f"{type(exc).__name__}: {exc}"[:200]
    for key, name in _MODULES.items():
        try:
            setattr(mods, key, importlib.import_module(name))
        except Exception as exc:  # noqa: BLE001 - record the reason and continue
            setattr(mods, key, None)
            notes[name] = f"import failed: {type(exc).__name__}: {exc}"[:200]
    notes["ventorum_cython_cpu"] = "built" if mods.vortex_cython is not None else "not built"
    return Snapshot(mods, notes)


def threads() -> int:
    """Return the thread count of the compiled CPU kernels of the consumer."""
    import numba

    return int(numba.get_num_threads())


def set_threads(count: int) -> None:
    """Set the thread count of the compiled CPU kernels of the consumer (default: all cores)."""
    import numba

    numba.set_num_threads(max(1, min(count, int(numba.config.NUMBA_NUM_THREADS))))


# --------------------------------------------------------------------------
# Open polylines
# --------------------------------------------------------------------------
def _source_set(row: Row, sign: Any, column: Any, groups: bool, ray: Any = None) -> tuple[Any, Any]:
    d, vortex = row.data, row.mods.vortex
    v = d["vertices"]
    n = v.shape[0]
    sources = vortex.HorseshoeSet(
        a=v[:, 1].copy(), b=v[:, 2].copy(), a_te=v[:, 0].copy(), b_te=v[:, 3].copy(),
        wake_dir=d["ray_dir"] if ray is None else np.tile(ray, (n, 1)),
        rc=np.sqrt(d["rc2"]),
        sign=np.ones(n) if sign is None else sign,
        column=np.arange(n, dtype=np.int64) if column is None else column,
        group=d["src_group"] if groups else None,
    )
    targets = vortex.Targets(group=d["target_group"], rc=np.sqrt(d["target_rc2"])) if groups else None
    return sources, targets


def _compiled(row: Row, function: str, call: Callable[[], Any]) -> list[Comp]:
    """Return the Numba and the Cython competitor of one public lattice function."""
    vortex, out = row.mods.vortex, []
    for backend in ("numba", "cython"):
        if backend == "cython" and row.mods.vortex_cython is None:
            continue

        def fn(backend: str = backend) -> Any:
            vortex.set_kernel_backend(backend)
            return call()

        out.append(Comp(f"ventorum_{backend}_cpu",
                        f"ventorum/aero/vortex.py:{function} ({backend} kernel)", fn, cpu=True))
    return out


def _lattice(row: Row, sign: Any, groups: bool, rays: Any) -> tuple[Any, Any, Any, Any]:
    """Pack the argument structures of the consumer PyTorch lattice kernels."""
    torch, d = row.torch, row.data
    k = row.mods.kt.kernels(row.dtype, kinks=False)
    real = k.torch_dtype
    v = row.f64(d["vertices"])
    end_a, a, b, end_b = (v[:, i].contiguous() for i in range(4))
    if sign is not None:
        # The kernels have no sign per source. Exchanged ends give the opposite sign.
        flip = (row.f64(sign) < 0.0)[:, None]
        a, b = torch.where(flip, b, a), torch.where(flip, a, b)
        end_a, end_b = torch.where(flip, end_b, end_a), torch.where(flip, end_a, end_b)
    n, m = v.shape[0], d["targets"].shape[0]
    zeros = torch.zeros(n, dtype=torch.int32, device="cuda")
    src = k.Sources()
    src.A, src.B, src.ATE, src.BTE = a, b, end_a, end_b
    src.AK, src.BK, src.AE, src.BE = end_a, end_b, end_a, end_b
    src.kink, src.n_kink, src.nxt, src.n_chain = zeros, 0, zeros, 0
    src.rc2 = row.f64(d["rc2"]).to(real)
    src.group = row.ints(d["src_group"], "int32") if groups else zeros
    pts = k.Points()
    pts.P, pts.N = row.f64(d["targets"]), row.f64(d["normals"]).to(real)
    pts.group = row.ints(d["target_group"], "int32") if groups else torch.zeros(m, dtype=torch.int32, device="cuda")
    pts.rc2 = row.f64(d["target_rc2"]).to(real) if groups else torch.zeros(m, dtype=real, device="cuda")
    pts.use_tg = 1 if groups else 0
    cases = k.Cases()
    cases.D64 = row.f64(np.atleast_2d(rays))
    cases.D = cases.D64.to(real)
    cases.GK = torch.zeros((cases.D64.shape[0], 3), dtype=torch.float64, device="cuda")
    cases.GO = torch.zeros((cases.D64.shape[0],), dtype=torch.float64, device="cuda")
    cases.n_img = 0
    return k, src, pts, cases


def polyline(row: Row, kind: str, columns: bool = False, plain: bool = False, batch: bool = False) -> list[Comp]:
    """Return the competitors of the open-polyline sum, matrix or tensor.

    ``columns`` folds the sources into the unknowns, ``plain`` drops the groups and the
    signs, and ``batch`` evaluates all cases of the shared geometry.
    """
    d, mods = row.data, row.mods
    targets, normals = d["targets"], d["normals"]
    m, n = targets.shape[0], d["vertices"].shape[0]
    groups = not (plain or batch)
    sign = d["sign"] if groups else None
    n_cols = int(d["n_cols"][0]) if columns else n
    column = d["column"] if columns else None
    rays = d["ray_dirs"] if batch else d["ray_dir"][0]
    out: list[Comp] = []
    vortex = mods.vortex
    if vortex is not None and not batch:
        if kind == "eval":
            hs, tg = _source_set(row, sign, d["column"], groups)
            gamma = d["gamma_unk"]
            out += _compiled(row, "induced_velocity", lambda: vortex.induced_velocity(targets, hs, gamma, targets=tg))
        elif kind == "matrix":
            hs, tg = _source_set(row, sign, column, groups)
            out += _compiled(row, "influence_matrix",
                             lambda: vortex.influence_matrix(targets, normals, hs, n_cols, targets=tg))
        elif columns:
            hs, tg = _source_set(row, sign, column, groups)
            out += _compiled(row, "velocity_tensor_unknowns",
                             lambda: vortex.velocity_tensor_unknowns(targets, hs, n_cols, targets=tg))
        else:
            hs, tg = _source_set(row, sign, None, groups)
            out += _compiled(row, "horseshoe_velocity_tensor",
                             lambda: vortex.horseshoe_velocity_tensor(targets, hs, targets=tg))
    elif vortex is not None:
        sets = [_source_set(row, None, None, False, ray)[0] for ray in rays]
        if kind == "eval":
            gammas = d["strengths"]
            out.append(Comp("ventorum_numba_cpu", "ventorum/aero/vortex.py:_induced_kernel_batch (numba kernel)",
                            lambda: vortex._induced_kernel_batch(targets, sets[0], rays, gammas, None, 0), cpu=True))
        elif kind == "matrix":
            out += _compiled(row, "influence_matrix, one call per case",
                             lambda: np.stack([vortex.influence_matrix(targets, normals, s, n) for s in sets]))
        else:
            out += _compiled(row, "horseshoe_velocity_tensor, one call per case",
                             lambda: np.stack([vortex.horseshoe_velocity_tensor(targets, s) for s in sets]))
    if row.torch is None or mods.kt is None:
        return out
    torch = row.torch
    k, src, pts, cases = _lattice(row, sign if kind != "eval" else None, groups, rays)
    real, nk = k.torch_dtype, cases.D64.shape[0]
    if kind == "eval":
        weights = row.f64(np.atleast_2d(d["strengths"] if batch else d["strength"]))

        def torch_eval() -> Any:
            res = torch.empty((nk, m, 3), dtype=torch.float64, device="cuda")
            k.induced((nk, m), src, pts, cases, weights, res)
            return res if batch else res[0]

        out.append(Comp("ventorum_torch", "ventorum/gpu/kernels_torch.py:kernels(precision).induced", torch_eval))
        return out
    lists = np.arange(n, dtype=np.int32)[:, None]
    if columns:
        if n % n_cols:
            return out
        lists = np.argsort(column, kind="stable").astype(np.int32).reshape(n_cols, n // n_cols)
    src_of = row.ints(lists, "int32")

    def torch_matrix() -> Any:
        res = torch.empty((nk, n_cols, m), dtype=real, device="cuda")
        k.normals[0]((nk, n_cols, m), src, pts, cases, src_of, None, res)
        return res.transpose(1, 2) if batch else res[0].T

    def torch_tensor() -> Any:
        vec = torch.empty((nk, n_cols, m, 3), dtype=real, device="cuda")
        nrm = torch.empty((nk, n_cols, m), dtype=real, device="cuda")
        k.tensors[0]((nk, n_cols, m), src, pts, cases, src_of, None, 1, vec, nrm)
        return vec.transpose(1, 2) if batch else vec[0].transpose(0, 1)

    if kind == "matrix":
        out.append(Comp("ventorum_torch", "ventorum/gpu/kernels_torch.py:kernels(precision).normals[0]", torch_matrix))
    else:
        out.append(Comp("ventorum_torch", "ventorum/gpu/kernels_torch.py:kernels(precision).tensors[0]", torch_tensor))
    return out


def projected(row: Row, batch: bool = False) -> list[Comp]:
    """Return the competitors of the normal-projected 2D sums."""
    d, mods = row.data, row.mods
    q, qn, p = d["targets"], d["normals"], d["sources"]
    m, n = q.shape[0], p.shape[0]
    out: list[Comp] = []
    if mods.vortex is not None and not batch:
        vortex = mods.vortex
        targets = vortex.Targets(group=d["target_group"], rc=np.sqrt(d["target_rc2"]))
        prep = vortex.trefftz_prepare(m, n, np.sqrt(d["rc2"]), d["src_group"], targets)
        gamma, axis = d["strength"], np.asarray(d["axis"], dtype=np.float64)
        out += _compiled(row, "trefftz_normalwash_prepared",
                         lambda: vortex.trefftz_normalwash_prepared(q, qn, p, gamma, axis, prep))
    if mods.lattice_nb is not None and batch:
        lead = (d["strengths"].shape[0],)
        shared = tuple(np.ascontiguousarray(np.broadcast_to(a, lead + a.shape)) for a in (q, qn, p))
        zeros = np.zeros(n, dtype=np.int64), np.zeros(m, dtype=np.int64), np.zeros(m)
        out.append(Comp("ventorum_numba_cpu", "ventorum/aero/vortex_numba.py:trefftz_normalwash_batch_kernel",
                        lambda: mods.lattice_nb.trefftz_normalwash_batch_kernel(
                            *shared, d["strengths"], d["axes"], d["rc2"], *zeros, False), cpu=True))
    if row.torch is None or mods.kt is None:
        return out
    torch = row.torch
    k = mods.kt.kernels(row.dtype, kinks=False)
    real = k.torch_dtype
    weights = row.f64(np.atleast_2d(d["strengths"] if batch else d["strength"]))
    nk = weights.shape[0]
    axes = row.f64(np.atleast_2d(d["axes"] if batch else np.asarray(d["axis"]))).to(real)
    qk, pk = row.f64(q)[None].expand(nk, -1, -1), row.f64(p)[None].expand(nk, -1, -1)
    qnk = row.f64(qn).to(real)[None].expand(nk, -1, -1)
    r2 = row.f64(d["rc2"]).to(real)
    if batch:
        extra = (torch.zeros(n, dtype=torch.int32, device="cuda"), torch.zeros(m, dtype=torch.int32, device="cuda"),
                 torch.zeros(m, dtype=real, device="cuda"), 0)
    else:
        extra = (row.ints(d["src_group"], "int32"), row.ints(d["target_group"], "int32"),
                 row.f64(d["target_rc2"]).to(real), 1)

    def torch_call() -> Any:
        res = torch.empty((nk, m), dtype=torch.float64, device="cuda")
        k.trefftz((nk, m), None, None, qk, qnk, None, None, pk, weights, axes, r2, *extra, res)
        return res if batch else res[0]

    out.append(Comp("ventorum_torch", "ventorum/gpu/kernels_torch.py:kernels(precision).trefftz", torch_call))
    return out


# --------------------------------------------------------------------------
# Segments, rays and closed loops
# --------------------------------------------------------------------------
def _rows_per_block(row: Row, n: int, item: int) -> int:
    """Return the target rows of one block of (rows, n, 3) pair values."""
    budget = int(row.mods.kt.pair_budget(row.torch.device("cuda")))
    return max(1, min(budget, PAIR_BYTES // (3 * item)) // max(1, n))


def filament(row: Row, shape: str, kind: str) -> list[Comp]:
    """Return the competitors of the segment and ray sums and matrices.

    The consumer has only pair functions for single segments and rays. The adapter
    contracts their values with the strengths or with the normals.
    """
    d, mods = row.data, row.mods
    t, nrm, g, rc = d["targets"], d["normals"], d["strength"], d["rc"]
    first = d["seg_a"] if shape == "segment" else d["origin"]
    second = d["seg_b"] if shape == "segment" else d["direction"]
    m, n = t.shape[0], first.shape[0]
    out: list[Comp] = []
    if mods.vortex is not None and max(m, n) <= NUMPY_LIMIT:
        pair = getattr(mods.vortex, f"{shape}_velocity")
        if kind == "eval":
            def host() -> Any:
                return np.einsum("ijk,j->ik", pair(t, first, second, rc), g)
        else:
            def host() -> Any:
                return np.einsum("ijk,ik->ij", pair(t, first, second, rc), nrm)
        out.append(Comp("ventorum_numpy_cpu", f"ventorum/aero/vortex.py:{shape}_velocity", host, cpu=True))
    if row.torch is None or mods.kt is None or mods.ring_t is None:
        return out
    torch = row.torch
    k = (mods.ring_t if shape == "segment" else mods.kt).kernels(row.dtype)
    real = k.torch_dtype
    item = 4 if row.dtype == "float32" else 8
    p, x0, x1, gd = row.f64(t), row.f64(first), row.f64(second), row.f64(g)
    r2 = row.f64(rc * rc).to(real)
    r2_col, nd = r2.reshape(n, 1).contiguous(), row.f64(nrm).to(real)

    def torch_call() -> Any:
        rows = _rows_per_block(row, n, item)
        res = (torch.empty((m, 3), dtype=torch.float64, device="cuda") if kind == "eval"
               else torch.empty((m, n), dtype=real, device="cuda"))
        with torch.no_grad():
            for i0 in range(0, m, rows):
                i1 = min(m, i0 + rows)
                if shape == "segment":
                    v = torch.empty((n, i1 - i0, 3), dtype=real, device="cuda")
                    k.segment_vel((n, i1 - i0), p[i0:i1], x0, x1, r2_col, 0, v)
                    v = v.transpose(0, 1)
                else:
                    v = k.ray(p[i0:i1, None, :], x0[None], x1[None], r2[None, :])
                if kind == "eval":
                    res[i0:i1] = torch.einsum("ijc,j->ic", v.to(torch.float64), gd)
                else:
                    res[i0:i1] = (v * nd[i0:i1, None, :]).sum(-1)
        return res

    source = ("ventorum/gpu/ring_kernels_torch.py:kernels(precision).segment_vel" if shape == "segment"
              else "ventorum/gpu/kernels_torch.py:kernels(precision).ray")
    out.append(Comp("ventorum_torch", source, torch_call))
    return out


def cutoff_segment(row: Row) -> list[Comp]:
    """Return the competitor of the segment sum with the cutoff core."""
    mods, d = row.mods, row.data
    if mods.panel_nb is None or not hasattr(mods.panel_nb, "_seg_vel"):
        return []
    from numba import njit, prange

    pair = mods.panel_nb._seg_vel

    @njit(parallel=True, cache=True)
    def total(t: Any, a: Any, b: Any, g: Any, rc: Any, res: Any) -> None:  # pragma: no cover - compiled
        for i in prange(t.shape[0]):
            x = y = z = 0.0
            for j in range(a.shape[0]):
                u, v, w = pair(t[i, 0], t[i, 1], t[i, 2], a[j, 0], a[j, 1], a[j, 2], b[j, 0], b[j, 1], b[j, 2], rc[j])
                x += g[j] * u
                y += g[j] * v
                z += g[j] * w
            res[i, 0], res[i, 1], res[i, 2] = x, y, z

    def call() -> Any:
        res = np.empty((d["targets"].shape[0], 3))
        total(d["targets"], d["seg_a"], d["seg_b"], d["strength"], d["rc"], res)
        return res

    return [Comp("ventorum_numba_cpu", "ventorum/panel3d/kernels_numba.py:_seg_vel (parallel loop over the pairs)",
                 call, cpu=True)]


def closed_loop(row: Row, kind: str) -> list[Comp]:
    """Return the competitors of the closed-loop sum, normal sum, matrix or tensor."""
    d, mods = row.data, row.mods
    p, nrm, c, w, rc = d["targets"], d["normals"], d["corners"], d["weight"], np.sqrt(d["rc2"])
    m, n = p.shape[0], c.shape[0]
    out: list[Comp] = []
    ring = mods.ring
    if ring is not None:
        calls = {
            "eval": ("vortex_ring.py:_ring_velocity_sum", lambda: ring._ring_velocity_sum(p, c, rc, w, backend="numba")),
            "matrix": ("vortex_ring.py:ring_normal_influence",
                       lambda: ring.ring_normal_influence(p, nrm, c, rc, backend="numba")),
            "tensor": ("vortex_ring.py:ring_velocity", lambda: ring.ring_velocity(p, c, rc, backend="numba")),
        }
        if kind == "normal_eval":
            r2_host, two_d = mods.ring_nb.pack_rc2(rc, m, n)
            calls[kind] = ("vortex_ring_numba.py:ring_normal_sum_kernel",
                           lambda: mods.ring_nb.ring_normal_sum_kernel(p, nrm, c, w, r2_host, two_d))
        source, fn = calls[kind]
        out.append(Comp("ventorum_numba_cpu", f"ventorum/aero/{source} (numba kernel)", fn, cpu=True))
    if row.torch is None or mods.ring_t is None:
        return out
    torch = row.torch
    k = mods.ring_t.kernels(row.dtype)
    real = k.torch_dtype
    pt, ct, nt, wt = row.f64(p), row.f64(c), row.f64(nrm), row.f64(w)
    nr = nt.to(real).contiguous()
    r2 = row.f64(d["rc2"]).to(real).reshape(n, 1).contiguous()
    plane = (0.0, 0.0, 1.0)

    def torch_call() -> Any:
        if kind == "tensor":
            res = torch.empty((n, m, 3), dtype=real, device="cuda")
            k.ring_vel_quad((n, m), pt, None, None, ct, None, None, r2, 0, 0, plane, 0.0, res)
            return res.transpose(0, 1)
        if kind == "matrix":
            res = torch.empty((n, m), dtype=real, device="cuda")
            k.ring_normal_quad((n, m), pt, None, None, nr, ct, None, None, r2, 0, 0, plane, 0.0, res)
            return res.T
        res = torch.empty((1, m, 3), dtype=torch.float64, device="cuda")
        k.ring_vel_sum_quad((1, m), pt, None, None, ct, None, None, wt, r2, 0, 0, plane, 0.0, n, res)
        return res[0] if kind == "eval" else (res[0] * nt).sum(-1)

    name = {"tensor": "ring_vel_quad", "matrix": "ring_normal_quad"}.get(kind, "ring_vel_sum_quad")
    out.append(Comp("ventorum_torch", f"ventorum/gpu/ring_kernels_torch.py:kernels(precision).{name}", torch_call))
    return out


# --------------------------------------------------------------------------
# Reverse mode
# --------------------------------------------------------------------------
def _fold_straight(torch: Any, out: Any, flags: Any) -> Any:
    """Move the node gradient of straight sources to the path ends (outside the timed call).

    The PyTorch kernel keeps the nodes as separate inputs. The total gradient is equal.
    """
    out = list(out)
    straight = torch.as_tensor(np.asarray(flags) == 0, device=out[0].device)[:, None]
    zero = torch.zeros_like(out[10])
    for end, node in ((5, 10), (6, 11)):
        out[end] = out[end] + torch.where(straight, out[node], zero)
        out[node] = torch.where(straight, zero, out[node])
    return tuple(out)


def polyline_vjp(row: Row, chained: bool) -> list[Comp]:
    """Return the competitors of the open-polyline reverse mode."""
    d, mods = row.data, row.mods
    m = d["targets"].shape[0]
    keys = ("targets", "target_vec", "seg_a", "seg_b", "end_a", "end_b", "ray_dir", "src_rc2", "target_rc2",
            "src_group", "target_group", "target_id", "src_id", "target_edge", "edge_a", "edge_b", "weight", "col_index")
    args = tuple(d[k] for k in keys)
    adj = d["adj_matrix"]
    nodes = ()
    if chained:
        nodes = (d["node_a"], d["node_b"], d["node_flags"].astype(np.int8), d["edge_ka"], d["edge_kb"],
                 d["chain_end_a"], d["chain_end_b"], d["chain_next"].astype(np.int8))
    out: list[Comp] = []
    if mods.vjp_nb is not None:
        blocks = mods.vjp_nb.blocks(m)
        name = "horseshoe_vjp_kink_kernel" if chained else "horseshoe_vjp_kernel"
        kernel = getattr(mods.vjp_nb, name)
        out.append(Comp("ventorum_numba_cpu", f"ventorum/aero/vortex_vjp_numba.py:{name}",
                        lambda: kernel(*args, adj, True, True, blocks, *nodes), cpu=True))
        if mods.vortex_vjp_cython is not None:
            workers, cython = threads(), mods.vortex_vjp_cython
            out.append(Comp("ventorum_cython_cpu", "ventorum/aero/vortex_vjp_cython.pyx:horseshoe_vjp",
                            lambda: cython.horseshoe_vjp(*args, adj, True, True, blocks, workers, *nodes), cpu=True))
    if row.torch is None or mods.vjp_t is None or mods.topology is None:
        return out
    real = row.real()
    f = {k: row.f64(d[k]).to(real) for k in keys if d[k].dtype.kind == "f"}
    i = {k: row.ints(d[k]) for k in keys if d[k].dtype.kind != "f"}
    links = tuple(row.ints(d[k]) if chained else None for k in ("node_flags", "edge_ka", "edge_kb", "chain_next"))
    topology = mods.topology.Topology(
        i["src_group"], i["target_group"], i["target_id"], i["target_edge"], i["src_id"], i["edge_a"], i["edge_b"],
        i["col_index"], int(d["n_cols"]), True, m, "cuda", *links)
    ends = tuple(row.f64(d[k]).to(real) if chained else None for k in ("node_a", "node_b", "chain_end_a", "chain_end_b"))
    dev = tuple(f[k] for k in ("targets", "target_vec", "seg_a", "seg_b", "end_a", "end_b", "ray_dir", "src_rc2",
                               "target_rc2", "weight"))
    adj_dev = row.f64(adj).to(real)
    post = (lambda res: _fold_straight(row.torch, res, d["node_flags"])) if chained else None
    out.append(Comp("ventorum_torch", "ventorum/gpu/vjp_kernels_torch.py:horseshoe_vjp",
                    lambda: mods.vjp_t.horseshoe_vjp(*dev, adj_dev, topology, *ends), post=post))
    return out


def projected_vjp(row: Row) -> list[Comp]:
    """Return the competitors of the reverse mode of the normal-projected 2D sums."""
    d, mods = row.data, row.mods
    keys = ("targets", "target_vec", "p2d_src", "p2d_str", "axis", "src_rc2", "target_rc2")
    args = tuple(np.asarray(d[k], dtype=np.float64) for k in keys)
    groups = (d["src_group"], d["target_group"], True)
    out: list[Comp] = []
    if mods.vjp_nb is not None:
        blocks = mods.vjp_nb.blocks(d["targets"].shape[0])
        out.append(Comp("ventorum_numba_cpu", "ventorum/aero/vortex_vjp_numba.py:trefftz_vjp_kernel",
                        lambda: mods.vjp_nb.trefftz_vjp_kernel(*args, *groups, d["adj_2d"], blocks), cpu=True))
        if mods.vortex_vjp_cython is not None:
            workers, cython = threads(), mods.vortex_vjp_cython
            out.append(Comp("ventorum_cython_cpu", "ventorum/aero/vortex_vjp_cython.pyx:trefftz_vjp",
                            lambda: cython.trefftz_vjp(*args, *groups, d["adj_2d"], blocks, workers), cpu=True))
    if row.torch is None or mods.vjp_t is None:
        return out
    real = row.real()
    dev = tuple(row.f64(a).to(real) for a in args)
    links = (row.ints(d["src_group"]), row.ints(d["target_group"]), True)
    adj = row.f64(d["adj_2d"]).to(real)
    out.append(Comp("ventorum_torch", "ventorum/gpu/vjp_kernels_torch.py:trefftz_vjp",
                    lambda: mods.vjp_t.trefftz_vjp(*dev, links, adj)))
    return out


# --------------------------------------------------------------------------
# Planar polygons and matrix layout
# --------------------------------------------------------------------------
def polygons(row: Row, kind: str) -> list[Comp]:
    """Return the competitors of the planar polygon operators.

    The PyTorch competitor gets the prepared panel geometry on the device, so its time
    holds only the evaluation. The time of Tenuon includes the panel geometry.
    """
    d, mods = row.data, row.mods
    t, a, b = d["targets"], d["corners"], d["corners_b"]
    m, n = t.shape[0], a.shape[0]
    nb, out = mods.panel_nb, []
    cast = np.float32 if row.dtype == "float32" else np.float64

    def host(source: str, fn: Callable[[], Any]) -> None:
        out.append(Comp("ventorum_numba_cpu", f"ventorum/panel3d/kernels_numba.py:{source}", fn, cpu=True))

    if nb is not None:
        if kind == "matrices":
            host("influence_matrices_numba", lambda: nb.influence_matrices_numba(t, a, FAR_RATIO)[::-1])
        elif kind == "double":
            host("doublet_pair_matrix_numba", lambda: nb.doublet_pair_matrix_numba(t, a, None, 1.0, FAR_RATIO))
        elif kind == "single":
            host("influence_matrices_numba", lambda: nb.influence_matrices_numba(t, a, FAR_RATIO)[0])
        elif kind == "sets":
            host("doublet_pair_sets_numba", lambda: nb.doublet_pair_sets_numba(t, [a, b], FAR_RATIO))
        elif kind == "single_matvec":
            host("source_rhs_numba", lambda: nb.source_rhs_numba(t, a, d["sigma6"], FAR_RATIO))
        elif kind == "double_matvec":
            host("doublet_pair_matrix_numba, then the product",
                 lambda: nb.doublet_pair_matrix_numba(t, a, None, 1.0, FAR_RATIO) @ d["sigma6"])
        elif kind == "pair_matvec":
            host("doublet_pair_matrix_numba, then the product",
                 lambda: nb.doublet_pair_matrix_numba(t, a, b, -1.0, FAR_RATIO) @ d["sigma6"])
        elif kind == "pair_system":
            host("pair_system_numba", lambda: nb.pair_system_numba(t, a, b, -1.0, d["sigma6"], FAR_RATIO))
        elif kind in ("velocity_single", "velocity_double"):
            fn = nb.source_velocity_numba if kind.endswith("single") else nb.doublet_velocity_numba
            host(fn.__name__, lambda: fn(t, a, FAR_RATIO).astype(cast, copy=False))
        elif kind == "eval":
            def fused() -> Any:
                single, double = nb.influence_matrices_numba(t, a, FAR_RATIO)
                grad = np.einsum("ijk,j->ik", nb.source_velocity_numba(t, a, FAR_RATIO), d["sigma"])
                grad += np.einsum("ijk,j->ik", nb.doublet_velocity_numba(t, a, FAR_RATIO), d["mu"])
                return single @ d["sigma"] + double @ d["mu"], grad

            host("influence_matrices_numba, source_velocity_numba and doublet_velocity_numba, then the products", fused)
    pt = mods.panel_t
    if row.torch is None or pt is None or kind in ("velocity_single", "velocity_double", "eval"):
        return out
    torch, real = row.torch, row.real()
    paired = kind in ("pair_matvec", "pair_system", "sets")
    sign = 1.0 if kind == "sets" else -1.0 if paired else 1.0
    sigma = d["sigma6"] if kind in ("single_matvec", "pair_system") else None
    setup = pt._PairSetup(t, a, b if paired else None, sigma, "cuda", "float64")
    x = row.f64(d["sigma6"])

    def blocks(want_single: bool, want_double: bool) -> Any:
        rows = setup.rows()
        for r0 in range(0, m, rows):
            r1 = min(m, r0 + rows)
            yield r0, r1, *setup.block(r0, r1, sign, FAR_RATIO, want_single, want_double)

    def torch_call() -> Any:
        with torch.no_grad():
            if kind in ("pair_system", "sets"):
                mat, rhs = pt._run(setup, sign, FAR_RATIO, row.dtype, None, True, sigma is not None)
                return mat if rhs is None else (mat, rhs)
            if kind == "single_matvec":
                return pt._run(setup, sign, FAR_RATIO, "float64", None, False, True)[1]
            if kind in ("double_matvec", "pair_matvec"):
                res = torch.empty((m, x.shape[1]), dtype=torch.float64, device="cuda")
                for r0, r1, _single, double in blocks(False, True):
                    res[r0:r1] = double @ x
                return res
            want_s, want_d = kind in ("matrices", "single"), kind in ("matrices", "double")
            ds = torch.empty((m, n), dtype=real, device="cuda") if want_s else None
            dd = torch.empty((m, n), dtype=real, device="cuda") if want_d else None
            for r0, r1, single, double in blocks(want_s, want_d):
                if want_s:
                    ds[r0:r1] = single
                if want_d:
                    dd[r0:r1] = double
            return (dd, ds) if want_s and want_d else dd if want_d else ds

    source = "_run" if kind in ("pair_system", "sets", "single_matvec") else "_PairSetup.block"
    out.append(Comp("ventorum_torch", f"ventorum/panel3d/kernels_torch.py:{source} (prepared geometry)", torch_call))
    return out


def layout(row: Row, kind: str) -> list[Comp]:
    """Return the competitor of the matrix layout copy and addition."""
    nb, d = row.mods.panel_nb, row.data
    if nb is None:
        return []
    if kind == "copy":
        fn, name = (lambda: nb.copy_to_fortran_numba(d["a"])), "copy_to_fortran_numba"
    else:
        fn, name = (lambda: nb.add_to_fortran_numba(d["a"], d["b"])), "add_to_fortran_numba"
    return [Comp("ventorum_numba_cpu", f"ventorum/panel3d/kernels_numba.py:{name} (float64 only)", fn, cpu=True)]


# --------------------------------------------------------------------------
# Line singularities and 2D segments
# --------------------------------------------------------------------------
def line_sum(row: Row) -> list[Comp]:
    """Return the competitors of the line singularity sum."""
    d, mods, out = row.data, row.mods, []
    if mods.bodies is not None and row.size <= NUMPY_LIMIT:
        out.append(Comp("ventorum_numpy_cpu", "ventorum/bodies/aerodynamics.py:line_velocity",
                        lambda: mods.bodies.line_velocity(d["targets"], d["sources"], d["monopole"], d["dipole"]),
                        cpu=True))
    if row.torch is None or mods.gpu_bodies is None:
        return out
    real = row.real()
    t, s, q, v = (row.f64(d[k]).to(real) for k in ("targets", "sources", "monopole", "dipole"))
    out.append(Comp("ventorum_torch", "ventorum/gpu/bodies.py:_line_velocity",
                    lambda: mods.gpu_bodies._line_velocity(t, s, q[None], v[None])[0]))
    return out


def _segment_loops(mods: SimpleNamespace) -> dict[str, Any]:
    """Compile the parallel loops over the scalar 2D pair functions of the consumer."""
    from numba import njit, prange

    linear, constant = mods.plane_nb._vortex_global, mods.plane_nb._source_global

    @njit(parallel=True, cache=True)
    def velocity_linear(t: Any, s: Any, e: Any, o1: Any, o2: Any) -> None:  # pragma: no cover - compiled
        for i in prange(t.shape[0]):
            for j in range(s.shape[0]):
                r = linear(t[i, 0], t[i, 1], s[j, 0], s[j, 1], e[j, 0], e[j, 1])
                o1[i, 0, j], o1[i, 1, j], o2[i, 0, j], o2[i, 1, j] = r

    @njit(parallel=True, cache=True)
    def velocity_const(t: Any, s: Any, e: Any, o1: Any) -> None:  # pragma: no cover - compiled
        for i in prange(t.shape[0]):
            for j in range(s.shape[0]):
                o1[i, 0, j], o1[i, 1, j] = constant(t[i, 0], t[i, 1], s[j, 0], s[j, 1], e[j, 0], e[j, 1])

    @njit(parallel=True, cache=True)
    def velocity_eval(t: Any, s: Any, e: Any, g1: Any, g2: Any, o1: Any) -> None:  # pragma: no cover - compiled
        for i in prange(t.shape[0]):
            x = y = 0.0
            for j in range(s.shape[0]):
                r = linear(t[i, 0], t[i, 1], s[j, 0], s[j, 1], e[j, 0], e[j, 1])
                x += r[0] * g1[j] + r[2] * g2[j]
                y += r[1] * g1[j] + r[3] * g2[j]
            o1[i, 0], o1[i, 1] = x, y

    return {"velocity_linear": velocity_linear, "velocity_const": velocity_const, "velocity_eval": velocity_eval}


def segments_2d(row: Row, kind: str, clean: bool = False) -> list[Comp]:
    """Return the competitors of the 2D segment operators.

    ``clean`` applies the normal-distance snap of the consumer before the pair function.
    """
    d, mods = row.data, row.mods
    out: list[Comp] = []
    if mods.plane_nb is not None and kind.startswith("velocity") and not clean:
        t, s, e = d["targets"], d["seg_start"], d["seg_end"]
        m, n = t.shape[0], s.shape[0]
        loops = _segment_loops(mods)

        def host() -> Any:
            if kind == "velocity_eval":
                res = np.empty((m, 2))
                loops[kind](t, s, e, d["strength_1"], d["strength_2"], res)
                return res
            o1 = np.empty((m, 2, n))
            if kind == "velocity_const":
                loops[kind](t, s, e, o1)
                return o1
            o2 = np.empty_like(o1)
            loops[kind](t, s, e, o1, o2)
            return o1, o2

        name = "_source_global" if kind == "velocity_const" else "_vortex_global"
        out.append(Comp("ventorum_numba_cpu", f"ventorum/panel2d/viscous_numba.py:{name} (parallel loop over the pairs)",
                        host, cpu=True))
    inf = mods.plane
    if inf is None:
        return out

    def evaluate(xp: Any, x: dict[str, Any]) -> Any:
        start, end = x["seg_start"], x["seg_end"]
        local = inf.compute_panel_local_coordinates_numpy if xp is np else inf.compute_panel_local_coordinates_torch
        xi, eta, length, _angle = local(x["targets"], start, end)
        if kind == "stream_linear" or clean:
            eta = inf._clean_eta(xp, eta, length)
        if kind == "stream_linear":
            return inf.linear_vortex_stream_influence(xi, eta, length)
        if kind == "stream_const":
            return inf.source_panel_stream_influence(xi, eta, length)
        along = end - start
        size = xp.hypot(along[:, 0], along[:, 1])
        tx, ty = (along[:, 0] / size)[None, :], (along[:, 1] / size)[None, :]

        def to_global(u: Any, v: Any) -> Any:
            return xp.stack([u * tx - v * ty, u * ty + v * tx], 1)

        if kind == "velocity_const":
            return to_global(*inf.source_panel_velocity_influence(xi, eta, length))
        u1, v1, u2, v2 = inf.linear_vortex_velocity_influence(xi, eta, length)
        g1, g2 = to_global(u1, v1), to_global(u2, v2)
        return (g1, g2) if kind == "velocity_linear" else g1 @ x["strength_1"] + g2 @ x["strength_2"]

    name = {
        "stream_linear": "linear_vortex_stream_influence", "stream_const": "source_panel_stream_influence",
        "velocity_const": "source_panel_velocity_influence",
    }.get(kind, "linear_vortex_velocity_influence")
    if not out and row.size <= NUMPY_LIMIT:
        out.append(Comp("ventorum_numpy_cpu", f"ventorum/panel2d/influence.py:{name} (numpy)",
                        lambda: evaluate(np, d), cpu=True))
    if row.torch is not None:
        real = row.real()
        dev = {k: row.f64(v).to(real) for k, v in d.items() if isinstance(v, np.ndarray) and v.dtype.kind == "f"}

        def torch_call() -> Any:
            with row.torch.no_grad():
                return evaluate(row.torch, dev)

        out.append(Comp("ventorum_torch", f"ventorum/panel2d/influence.py:{name} (torch)", torch_call))
    return out


# --------------------------------------------------------------------------
# Block elimination and dense linear systems
# --------------------------------------------------------------------------
def block_chain(row: Row) -> list[Comp]:
    """Return the competitor of the batched block elimination."""
    nb, d = row.mods.chain_nb, row.data
    if nb is None:
        return []
    wall = int(d["wall"][0])
    return [Comp("ventorum_numba_cpu", "ventorum/panel2d/_elimination.py:_reduce_stations_steps_numba",
                 lambda: nb._reduce_stations_steps_numba(d["jac"], d["rhs"], d["split"], wall)[:2], cpu=True)]


def dense_lu(row: Row, trans: bool = False, batch: bool = False) -> list[Comp]:
    """Return the competitors of the dense linear solves (the PyTorch LU path of the consumer)."""
    if row.torch is None or row.mods.engine is None:
        return []
    engine, real = row.mods.engine, row.real()

    def column_major(a: Any) -> Any:
        return row.f64(np.swapaxes(a, -1, -2)).to(real).mT

    a, b = column_major(row.data["a"]), column_major(row.data["b"])
    if batch:
        return [Comp("ventorum_torch", "ventorum/gpu/engine.py:_solve (torch.linalg.solve)", lambda: engine._solve(a, b))]
    if trans:
        a = row.f64(row.data["a"]).to(real).mT

    def factor_solve() -> Any:
        lu, piv = engine._lu_factor_ex(a[None])[:2]
        return engine._lu_solve(lu, piv, b[None])[0]

    return [Comp("ventorum_torch", "ventorum/gpu/engine.py:_lu_factor_ex and _lu_solve (torch.linalg)", factor_solve)]


BUILDERS: dict[str, Callable[..., list[Comp]]] = {
    "polyline": polyline,
    "projected": projected,
    "filament": filament,
    "cutoff_segment": cutoff_segment,
    "closed_loop": closed_loop,
    "polyline_vjp": polyline_vjp,
    "projected_vjp": projected_vjp,
    "polygons": polygons,
    "layout": layout,
    "line_sum": line_sum,
    "segments_2d": segments_2d,
    "block_chain": block_chain,
    "dense_lu": dense_lu,
}
