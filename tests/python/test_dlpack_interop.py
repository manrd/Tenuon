# Author: Manuel Alejandro Rodriguez Diaz, PhD
import numpy as np
import pytest

import tenuon
from tenuon import _tenuon


def test_available_backends_contains_cpu():
    backends = tenuon.available_backends()
    assert "cpu" in backends
    assert isinstance(tenuon.cuda_compiled(), bool)
    assert isinstance(tenuon.cusolver_compiled(), bool)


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
