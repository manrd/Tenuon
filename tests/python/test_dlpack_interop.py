# Author: Manuel Alejandro Rodriguez Diaz, PhD
import sys
import types

import numpy as np
import pytest

import tenuon
from tenuon import _tenuon


def test_available_backends_contains_cpu():
    backends = tenuon.available_backends()
    assert "cpu" in backends
    assert isinstance(tenuon.cuda_compiled(), bool)
    assert isinstance(tenuon.cusolver_compiled(), bool)
    assert isinstance(tenuon.rocm_compiled(), bool)
    assert isinstance(tenuon.rocsolver_compiled(), bool)


def test_rocm_stream_raises_when_not_compiled():
    if tenuon.rocm_compiled():
        pytest.skip("ROCm backend is compiled in this build")
    with pytest.raises(RuntimeError, match="ROCm"):
        tenuon.Stream("rocm")


def test_stream_lifecycle_cpu():
    stream = tenuon.Stream("cpu")
    assert stream.backend == "cpu"
    assert not stream.is_owned
    stream.synchronize()


@pytest.mark.parametrize("dtype_name,np_dtype", [("float32", np.float32), ("float64", np.float64), ("int32", np.int32)])
def test_device_buffer_zero_copy_numpy_dlpack(dtype_name, np_dtype):
    buf = tenuon.DeviceBuffer((128, 3), dtype=dtype_name, capacity=1024, backend="cpu")
    assert buf.shape == (128, 3)
    assert buf.dtype == dtype_name
    assert buf.backend == "cpu"
    assert buf.capacity >= 1024
    assert buf.data_ptr() % 128 == 0

    # Zero-copy export to NumPy via DLPack.
    arr = np.from_dlpack(buf)
    assert arr.shape == (128, 3)
    assert arr.dtype == np_dtype
    assert arr.ctypes.data == buf.data_ptr()

    # Copy host data in and verify values through the zero-copy view.
    src = np.arange(128 * 3, dtype=np_dtype).reshape(128, 3)
    buf.copy_from(src)
    assert np.array_equal(arr, src)

    # Zero-copy pointer stability across 100 resize steps <= capacity.
    base_ptr = buf.data_ptr()
    for step in range(1, 101):
        rows = (step * 7) % 300 + 1
        buf.resize((rows, 3))
        assert buf.shape == (rows, 3)
        assert buf.data_ptr() == base_ptr


def test_non_contiguous_array_rejected():
    base = np.arange(30, dtype=np.float64).reshape(10, 3)
    # Zero-copy acceptance of contiguous input.
    backend, ptr, size = _tenuon._validate_contiguous(base)
    assert backend == "cpu"
    assert ptr == base.ctypes.data
    assert size == 30

    # Non-contiguous slice must raise ValueError instead of silently copying.
    sliced = base[::2, :]
    with pytest.raises(ValueError, match="C-contiguous"):
        _tenuon._validate_contiguous(sliced)

    buf = tenuon.DeviceBuffer((5, 3), dtype="float64", backend="cpu")
    with pytest.raises(ValueError, match="C-contiguous"):
        buf.copy_from(sliced)


def test_partial_torch_module_does_not_break_cpu_op(monkeypatch):
    # Simulate concurrent import where sys.modules["torch"] exists without Tensor yet.
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    y = np.array([0.5, -1.0, 2.0, -0.5], dtype=np.float64)
    expected = 2.0 * x - y
    tenuon.ops.axpby(2.0, x, -1.0, y)
    np.testing.assert_allclose(y, expected, rtol=1e-15, atol=1e-15)


@pytest.mark.cuda
def test_cuda_dlpack_interop_torch():
    if "cuda" not in tenuon.available_backends():
        pytest.skip("CUDA backend not enabled in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No CUDA GPU available")

    buf = tenuon.DeviceBuffer((64, 3), dtype="float64", capacity=512, backend="cuda")
    assert buf.backend == "cuda"
    assert buf.data_ptr() % 128 == 0

    t = torch.from_dlpack(buf)
    assert t.is_cuda
    assert t.shape == (64, 3)
    assert t.data_ptr() == buf.data_ptr()

    src = torch.arange(64 * 3, dtype=torch.float64, device="cuda").reshape(64, 3)
    buf.copy_from(src)
    assert torch.equal(t, src)


@pytest.mark.skipif(not tenuon.rocm_compiled(), reason="ROCm backend not enabled in this build")
def test_rocm_dlpack_interop_torch():
    if "rocm" not in tenuon.available_backends():
        pytest.skip("ROCm GPU device not available")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is None:
        pytest.skip("PyTorch ROCm runtime not available")

    buf = tenuon.DeviceBuffer((64, 3), dtype="float64", capacity=512, backend="rocm")
    assert buf.backend == "rocm"
    assert buf.data_ptr() % 128 == 0
    assert buf.__dlpack_device__()[0] == 10

    t = torch.from_dlpack(buf)
    assert t.shape == (64, 3)
    assert t.data_ptr() == buf.data_ptr()

    src = torch.arange(64 * 3, dtype=torch.float64, device="cuda").reshape(64, 3)
    buf.copy_from(src)
    assert torch.equal(t, src)

    # Verify operator parity between ROCm (kDLROCM) and CPU reference.
    x_cpu = np.linspace(-1.0, 2.0, 192, dtype=np.float64)
    y_cpu = np.linspace(0.5, -1.5, 192, dtype=np.float64)
    x_gpu = torch.from_numpy(x_cpu.copy()).to("cuda")
    y_gpu = torch.from_numpy(y_cpu.copy()).to("cuda")
    tenuon.ops.axpby(2.5, x_gpu, -0.75, y_gpu)
    tenuon.ops.axpby(2.5, x_cpu, -0.75, y_cpu)
    np.testing.assert_allclose(y_gpu.cpu().numpy(), y_cpu, rtol=1e-13, atol=1e-13)


def test_device_buffer_dlpack_view_survives_reallocation():
    buf = tenuon.DeviceBuffer((8,), dtype="float64", capacity=8, backend="cpu")
    src = np.arange(8, dtype=np.float64)
    buf.copy_from(src)
    view = np.from_dlpack(buf)
    old_ptr = buf.data_ptr()

    # Growing beyond capacity allocates new storage and leaves the live view valid.
    buf.reserve(64)
    assert buf.data_ptr() != old_ptr
    assert view.ctypes.data == old_ptr
    np.testing.assert_array_equal(view, src)
    # Existing elements are preserved in the new backing buffer.
    new_view = np.from_dlpack(buf)
    np.testing.assert_array_equal(new_view, src)

    # resize beyond capacity also keeps prior DLPack views intact.
    buf2 = tenuon.DeviceBuffer((4,), dtype="float64", capacity=4, backend="cpu")
    src2 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    buf2.copy_from(src2)
    view2 = np.from_dlpack(buf2)
    old_ptr2 = buf2.data_ptr()
    buf2.resize((32,))
    assert buf2.data_ptr() != old_ptr2
    assert view2.ctypes.data == old_ptr2
    np.testing.assert_array_equal(view2, src2)


def test_device_buffer_zero_d_scalar_and_self_copy():
    buf = tenuon.DeviceBuffer((), dtype="float64", backend="cpu")
    assert buf.shape == ()
    assert buf.size == 1
    assert buf.capacity >= 1

    scalar = np.array(42.5, dtype=np.float64)
    buf.copy_from(scalar)
    assert buf.shape == ()
    assert buf.size == 1
    assert float(np.from_dlpack(buf)) == 42.5

    # CPU self-copy must be safe (no overlapping memcpy UB).
    vec_buf = tenuon.DeviceBuffer((16,), dtype="float64", backend="cpu")
    data = np.arange(16, dtype=np.float64)
    vec_buf.copy_from(data)
    vec_view = np.from_dlpack(vec_buf)
    vec_buf.copy_from(vec_view)
    np.testing.assert_array_equal(np.from_dlpack(vec_buf), data)


@pytest.mark.cuda
def test_dense_lu_batch_solve_with_device_buffer_default_info():
    if "cuda" not in tenuon.available_backends() or not tenuon.cusolver_compiled():
        pytest.skip("CUDA + cuSOLVER backend not available")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No CUDA GPU available")

    batch, n, nrhs = 3, 4, 2
    rng = np.random.default_rng(123)
    mats = np.stack([np.eye(n) * 4.0 + 0.1 * rng.standard_normal((n, n)) for _ in range(batch)])
    rhs = rng.standard_normal((batch, n, nrhs))

    # ColMajor per slice: shape (batch, n, n) with strides (n*n, 1, n).
    mats_buf = tenuon.DeviceBuffer((batch, n, n), dtype="float64", backend="cuda")
    rhs_buf = tenuon.DeviceBuffer((batch, n, nrhs), dtype="float64", backend="cuda")
    mats_cm = torch.from_numpy(np.ascontiguousarray(np.swapaxes(mats, 1, 2))).cuda().transpose(1, 2)
    rhs_cm = torch.from_numpy(np.ascontiguousarray(np.swapaxes(rhs, 1, 2))).cuda().transpose(1, 2)

    out_rhs, info = tenuon.ops.dense_lu_batch_solve(mats_cm, rhs_cm, info_out=None)
    torch.cuda.synchronize()
    assert torch.all(info == 0)

    # Now exercise DeviceBuffer path directly for _alloc_typed_like(..., "int32").
    info_buf = tenuon.ops._alloc_typed_like(mats_buf, (batch,), "int32")
    assert isinstance(info_buf, tenuon.DeviceBuffer)
    assert info_buf.backend == "cuda"
    assert info_buf.dtype == "int32"
    assert info_buf.shape == (batch,)
    # Verify non-int32 temporary dtype raises TypeError for DeviceBuffer.
    with pytest.raises(TypeError, match="DeviceBuffer"):
        tenuon.ops._alloc_typed_like(mats_buf, (batch,), "bool")
    # End-to-end dense_lu_batch_solve with GPU DeviceBuffer inputs and info_out=None.
    m1_buf = tenuon.DeviceBuffer((batch, 1, 1), dtype="float64", backend="cuda")
    r1_buf = tenuon.DeviceBuffer((batch, 1, 1), dtype="float64", backend="cuda")
    m1_np = np.array([[[2.0]], [[4.0]], [[5.0]]], dtype=np.float64)
    r1_np = np.array([[[6.0]], [[12.0]], [[20.0]]], dtype=np.float64)
    m1_buf.copy_from(m1_np)
    r1_buf.copy_from(r1_np)
    x1_buf, info1_buf = tenuon.ops.dense_lu_batch_solve(m1_buf, r1_buf, info_out=None)
    assert isinstance(info1_buf, tenuon.DeviceBuffer)
    assert info1_buf.backend == "cuda"
    assert info1_buf.dtype == "int32"
    torch.cuda.synchronize()
    np.testing.assert_array_equal(torch.from_dlpack(info1_buf).cpu().numpy(), np.zeros(batch, dtype=np.int32))
    np.testing.assert_allclose(torch.from_dlpack(x1_buf).cpu().numpy(), r1_np / m1_np, rtol=1e-14, atol=1e-14)
    del out_rhs, rhs_buf
