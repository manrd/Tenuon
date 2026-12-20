// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "tenuon/core/config.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"

namespace nb = nanobind;

namespace tenuon::py {

/// Verify that a DLPack ndarray is C-contiguous (row-major with unit inner stride).
template <typename... Args>
inline void require_c_contiguous(const nb::ndarray<Args...>& arr, const char* name) {
    if (!arr.is_valid()) {
        throw nb::value_error((std::string(name) + " is not a valid array").c_str());
    }
    const std::size_t nd = arr.ndim();
    if (nd == 0U || arr.size() == 0U) {
        return;
    }
    std::int64_t expected_stride = 1;
    for (std::size_t k = nd; k-- > 0U;) {
        const std::size_t dim = arr.shape(k);
        if (dim > 1U && arr.stride(k) != expected_stride) {
            throw nb::value_error(
                (std::string(name) +
                 " must be C-contiguous (non-contiguous arrays are rejected to prevent silent copies)")
                    .c_str());
        }
        expected_stride *= static_cast<std::int64_t>(dim);
    }
}

/// Verify that a 2D DLPack ndarray is either C-contiguous (RowMajor) or F-contiguous (ColMajor).
template <typename... Args>
inline tenuon::core::Layout require_2d_contiguous_layout(
    const nb::ndarray<Args...>& arr, const char* name) {
    if (!arr.is_valid() || arr.ndim() != 2U) {
        throw nb::value_error((std::string(name) + " must be a 2D array").c_str());
    }
    const std::size_t rows = arr.shape(0);
    const std::size_t cols = arr.shape(1);
    if (rows == 0U || cols == 0U) {
        return tenuon::core::Layout::RowMajor;
    }
    const bool is_row =
        (cols <= 1U || arr.stride(1) == 1) &&
        (rows <= 1U || arr.stride(0) == static_cast<std::int64_t>(cols));
    if (is_row) {
        return tenuon::core::Layout::RowMajor;
    }
    const bool is_col =
        (rows <= 1U || arr.stride(0) == 1) &&
        (cols <= 1U || arr.stride(1) == static_cast<std::int64_t>(rows));
    if (is_col) {
        return tenuon::core::Layout::ColMajor;
    }
    throw nb::value_error(
        (std::string(name) + " must be C-contiguous or F-contiguous").c_str());
}

/// Map DLPack device_type to tenuon::core::Backend.
template <typename... Args>
inline tenuon::core::Backend backend_from_dlpack(const nb::ndarray<Args...>& arr, const char* name) {
    const int dev = arr.device_type();
    if (dev == nb::device::cpu::value ||
        dev == nb::device::cuda_host::value ||
        dev == nb::device::rocm_host::value) {
        return tenuon::core::Backend::Cpu;
    }
    if (dev == nb::device::cuda::value || dev == nb::device::cuda_managed::value) {
        if (!tenuon::core::has_cuda_backend()) {
            throw nb::value_error(
                (std::string(name) + " resides on CUDA, but Tenuon was built without CUDA support")
                    .c_str());
        }
        return tenuon::core::Backend::Cuda;
    }
    if (dev == nb::device::rocm::value) {
        if (!tenuon::core::has_rocm_backend()) {
            throw nb::value_error(
                (std::string(name) + " resides on ROCm, but Tenuon was built without ROCm support")
                    .c_str());
        }
        return tenuon::core::Backend::Rocm;
    }
    throw nb::value_error((std::string(name) + " resides on an unsupported DLPack device").c_str());
}

/// Resolve an optional user stream for a GPU op (CUDA or ROCm).
/// If stream_ptr is provided, validates it is a non-null stream matching backend.
/// If stream_ptr is null, returns the per-thread cached blocking stream for that backend.
inline const tenuon::core::Stream& resolve_gpu_stream_for_py(
    const tenuon::core::Stream* stream_ptr, tenuon::core::Backend backend, const char* caller) {
    if (stream_ptr != nullptr) {
        if (backend == tenuon::core::Backend::Rocm) {
            tenuon::core::require_rocm_stream(*stream_ptr, caller);
        } else {
            tenuon::core::require_cuda_stream(*stream_ptr, caller);
        }
        return *stream_ptr;
    }
    return tenuon::core::Stream::thread_blocking_gpu(backend);
}

/// Resolve an optional user stream for a CUDA op.
inline const tenuon::core::Stream& resolve_cuda_stream_for_py(
    const tenuon::core::Stream* stream_ptr, const char* caller) {
    return resolve_gpu_stream_for_py(stream_ptr, tenuon::core::Backend::Cuda, caller);
}

inline bool is_float32(const nb::dlpack::dtype& dt) noexcept {
    return dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) &&
           dt.bits == 32U && dt.lanes == 1U;
}

inline bool is_float64(const nb::dlpack::dtype& dt) noexcept {
    return dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) &&
           dt.bits == 64U && dt.lanes == 1U;
}

inline bool is_int32(const nb::dlpack::dtype& dt) noexcept {
    return dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) &&
           dt.bits == 32U && dt.lanes == 1U;
}

inline bool is_int64(const nb::dlpack::dtype& dt) noexcept {
    return dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) &&
           dt.bits == 64U && dt.lanes == 1U;
}

inline tenuon::core::Backend parse_backend_name(const std::string& name) {
    if (name == "auto") {
        return tenuon::core::Backend::Auto;
    }
    if (name == "cpu") {
        return tenuon::core::Backend::Cpu;
    }
    if (name == "cuda") {
        return tenuon::core::Backend::Cuda;
    }
    if (name == "rocm") {
        return tenuon::core::Backend::Rocm;
    }
    throw nb::value_error(
        ("Unknown backend '" + name + "'; expected 'auto', 'cpu', 'cuda', or 'rocm'").c_str());
}

inline std::string backend_name(tenuon::core::Backend b) {
    switch (b) {
        case tenuon::core::Backend::Cpu:
            return "cpu";
        case tenuon::core::Backend::Cuda:
            return "cuda";
        case tenuon::core::Backend::Rocm:
            return "rocm";
        case tenuon::core::Backend::Auto:
            return "auto";
    }
    return "unknown";
}

}  // namespace tenuon::py
