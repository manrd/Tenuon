// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include "dlpack_utils.hpp"
#include "tenuon/core/config.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/biot_savart.cuh"
#include "tenuon/ops/dispatch.hpp"

namespace nb = nanobind;

namespace tenuon::py {

namespace {

tenuon::ops::Regularization parse_regularization(const std::string& name) {
    if (name == "finite_scully") {
        return tenuon::ops::Regularization::FiniteScully;
    }
    if (name == "algebraic") {
        return tenuon::ops::Regularization::Algebraic;
    }
    if (name == "cutoff") {
        return tenuon::ops::Regularization::Cutoff;
    }
    throw nb::value_error(
        ("Unknown regularization '" + name + "'; expected 'finite_scully', 'algebraic', or 'cutoff'")
            .c_str());
}

tenuon::ops::AccumulateMode parse_accumulate_mode(const std::string& name) {
    if (name == "auto") {
        return tenuon::ops::AccumulateMode::Auto;
    }
    if (name == "float64") {
        return tenuon::ops::AccumulateMode::Float64;
    }
    throw nb::value_error(
        ("Unknown accumulate mode '" + name + "'; expected 'auto' or 'float64'").c_str());
}

template <typename... Args>
void require_vec3_array(const nb::ndarray<Args...>& arr, const char* name) {
    require_c_contiguous(arr, name);
    if (arr.ndim() != 2U || arr.shape(1) != 3U) {
        throw nb::value_error((std::string(name) + " must have shape (N, 3)").c_str());
    }
}

template <typename... Args>
void require_1d_len(const nb::ndarray<Args...>& arr, std::size_t expected, const char* name) {
    require_c_contiguous(arr, name);
    if (arr.ndim() != 1U || arr.shape(0) != expected) {
        throw nb::value_error(
            (std::string(name) + " must be a 1D array of length " + std::to_string(expected)).c_str());
    }
}

template <typename... Args>
void require_matching_backend(
    tenuon::core::Backend expected, const nb::ndarray<Args...>& arr, const char* name) {
    if (backend_from_dlpack(arr, name) != expected) {
        throw nb::value_error((std::string(name) + " must reside on the same device as targets").c_str());
    }
}

template <typename... Args>
void require_matching_dtype(
    const nb::dlpack::dtype& expected, const nb::ndarray<Args...>& arr, const char* name) {
    if (arr.dtype() != expected) {
        throw nb::value_error((std::string(name) + " dtype must match targets dtype").c_str());
    }
}

template <typename Real>
void dispatch_segment_eval_impl(
    const nb::ndarray<nb::ro>& targets,
    const nb::ndarray<nb::ro>& seg_a,
    const nb::ndarray<nb::ro>& seg_b,
    const nb::ndarray<nb::ro>& strength,
    const nb::ndarray<nb::ro>* reg_arr,
    double reg_scalar,
    const nb::ndarray<>& out,
    tenuon::ops::Regularization reg,
    tenuon::ops::AccumulateMode acc_mode,
    tenuon::core::Backend backend,
    const tenuon::core::Stream* stream_ptr,
    int num_threads) {
    const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
    const auto ns = tenuon::core::checked_index(seg_a.shape(0), "seg_a");

    tenuon::core::ConstVec3AoS<Real> t_view{static_cast<const Real*>(targets.data()), nt};
    tenuon::ops::SegmentSourceView<Real> s_view{
        static_cast<const Real*>(seg_a.data()),
        static_cast<const Real*>(seg_b.data()),
        static_cast<const Real*>(strength.data()),
        reg_arr != nullptr ? static_cast<const Real*>(reg_arr->data()) : nullptr,
        static_cast<Real>(reg_scalar * reg_scalar),
        ns,
    };
    tenuon::core::Vec3AoS<Real> o_view{static_cast<Real*>(out.data()), nt};

    if (backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_biot_savart_segment_eval_cpu<Real>(
            t_view, s_view, o_view, reg, acc_mode, num_threads);
    } else {
#if TENUON_CUDA_ENABLED
        const auto& st = resolve_cuda_stream_for_py(stream_ptr, "biot_savart_segment_eval");
        tenuon::ops::launch_biot_savart_segment_eval_cuda<Real>(t_view, s_view, o_view, reg, st, acc_mode);
#else
        (void)stream_ptr;
        throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
    }
}

template <typename Real>
void dispatch_segment_matrix_impl(
    const nb::ndarray<nb::ro>& targets,
    const nb::ndarray<nb::ro>& normals,
    const nb::ndarray<nb::ro>& seg_a,
    const nb::ndarray<nb::ro>& seg_b,
    const nb::ndarray<nb::ro>* reg_arr,
    double reg_scalar,
    const nb::ndarray<>& out,
    tenuon::core::Layout out_layout,
    tenuon::ops::Regularization reg,
    tenuon::core::Backend backend,
    const tenuon::core::Stream* stream_ptr,
    int num_threads) {
    const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
    const auto ns = tenuon::core::checked_index(seg_a.shape(0), "seg_a");

    tenuon::ops::OrientedTargetView<Real> t_view{
        static_cast<const Real*>(targets.data()),
        static_cast<const Real*>(normals.data()),
        nt,
    };
    tenuon::ops::SegmentSourceView<Real> s_view{
        static_cast<const Real*>(seg_a.data()),
        static_cast<const Real*>(seg_b.data()),
        nullptr,
        reg_arr != nullptr ? static_cast<const Real*>(reg_arr->data()) : nullptr,
        static_cast<Real>(reg_scalar * reg_scalar),
        ns,
    };
    auto m_view = tenuon::core::MatrixView<Real>::make(
        static_cast<Real*>(out.data()), nt, ns, out_layout);

    if (backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_biot_savart_segment_matrix_cpu<Real>(
            t_view, s_view, m_view, reg, num_threads);
    } else {
#if TENUON_CUDA_ENABLED
        const auto& st = resolve_cuda_stream_for_py(stream_ptr, "biot_savart_segment_matrix");
        tenuon::ops::launch_biot_savart_segment_matrix_cuda<Real>(t_view, s_view, m_view, reg, st);
#else
        (void)stream_ptr;
        throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
    }
}

template <typename Real>
void dispatch_ray_eval_impl(
    const nb::ndarray<nb::ro>& targets,
    const nb::ndarray<nb::ro>& origin,
    const nb::ndarray<nb::ro>& direction,
    const nb::ndarray<nb::ro>& strength,
    const nb::ndarray<nb::ro>* reg_arr,
    double reg_scalar,
    const nb::ndarray<>& out,
    tenuon::ops::Regularization reg,
    tenuon::ops::AccumulateMode acc_mode,
    tenuon::core::Backend backend,
    const tenuon::core::Stream* stream_ptr,
    int num_threads) {
    const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
    const auto ns = tenuon::core::checked_index(origin.shape(0), "origin");

    tenuon::core::ConstVec3AoS<Real> t_view{static_cast<const Real*>(targets.data()), nt};
    tenuon::ops::RaySourceView<Real> s_view{
        static_cast<const Real*>(origin.data()),
        static_cast<const Real*>(direction.data()),
        static_cast<const Real*>(strength.data()),
        reg_arr != nullptr ? static_cast<const Real*>(reg_arr->data()) : nullptr,
        static_cast<Real>(reg_scalar * reg_scalar),
        ns,
    };
    tenuon::core::Vec3AoS<Real> o_view{static_cast<Real*>(out.data()), nt};

    if (backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_biot_savart_ray_eval_cpu<Real>(
            t_view, s_view, o_view, reg, acc_mode, num_threads);
    } else {
#if TENUON_CUDA_ENABLED
        const auto& st = resolve_cuda_stream_for_py(stream_ptr, "biot_savart_ray_eval");
        tenuon::ops::launch_biot_savart_ray_eval_cuda<Real>(t_view, s_view, o_view, reg, st, acc_mode);
#else
        (void)stream_ptr;
        throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
    }
}

template <typename Real>
void dispatch_ray_matrix_impl(
    const nb::ndarray<nb::ro>& targets,
    const nb::ndarray<nb::ro>& normals,
    const nb::ndarray<nb::ro>& origin,
    const nb::ndarray<nb::ro>& direction,
    const nb::ndarray<nb::ro>* reg_arr,
    double reg_scalar,
    const nb::ndarray<>& out,
    tenuon::core::Layout out_layout,
    tenuon::ops::Regularization reg,
    tenuon::core::Backend backend,
    const tenuon::core::Stream* stream_ptr,
    int num_threads) {
    const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
    const auto ns = tenuon::core::checked_index(origin.shape(0), "origin");

    tenuon::ops::OrientedTargetView<Real> t_view{
        static_cast<const Real*>(targets.data()),
        static_cast<const Real*>(normals.data()),
        nt,
    };
    tenuon::ops::RaySourceView<Real> s_view{
        static_cast<const Real*>(origin.data()),
        static_cast<const Real*>(direction.data()),
        nullptr,
        reg_arr != nullptr ? static_cast<const Real*>(reg_arr->data()) : nullptr,
        static_cast<Real>(reg_scalar * reg_scalar),
        ns,
    };
    auto m_view = tenuon::core::MatrixView<Real>::make(
        static_cast<Real*>(out.data()), nt, ns, out_layout);

    if (backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_biot_savart_ray_matrix_cpu<Real>(
            t_view, s_view, m_view, reg, num_threads);
    } else {
#if TENUON_CUDA_ENABLED
        const auto& st = resolve_cuda_stream_for_py(stream_ptr, "biot_savart_ray_matrix");
        tenuon::ops::launch_biot_savart_ray_matrix_cuda<Real>(t_view, s_view, m_view, reg, st);
#else
        (void)stream_ptr;
        throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
    }
}

}  // namespace

void bind_ops(nb::module_& m) {
    m.def(
        "biot_savart_segment_eval_into",
        [](const nb::ndarray<nb::ro>& targets,
           const nb::ndarray<nb::ro>& seg_a,
           const nb::ndarray<nb::ro>& seg_b,
           const nb::ndarray<nb::ro>& strength,
           const std::optional<nb::ndarray<nb::ro>>& reg_radius_arr,
           double reg_radius_scalar,
           const nb::ndarray<>& out,
           const std::string& regularization,
           const std::string& accumulate,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3_array(targets, "targets");
            require_vec3_array(seg_a, "seg_a");
            require_vec3_array(seg_b, "seg_b");
            require_vec3_array(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            if (seg_a.shape(0) != seg_b.shape(0)) {
                throw nb::value_error("seg_a and seg_b must have the same number of rows");
            }
            if (out.shape(0) != targets.shape(0)) {
                throw nb::value_error("out must have shape (N_t, 3)");
            }
            require_1d_len(strength, seg_a.shape(0), "strength");

            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, seg_a, "seg_a");
            require_matching_backend(backend, seg_b, "seg_b");
            require_matching_backend(backend, strength, "strength");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, seg_a, "seg_a");
            require_matching_dtype(dt, seg_b, "seg_b");
            require_matching_dtype(dt, strength, "strength");
            require_matching_dtype(dt, out, "out");

            const nb::ndarray<nb::ro>* reg_ptr = nullptr;
            if (reg_radius_arr.has_value()) {
                require_1d_len(*reg_radius_arr, seg_a.shape(0), "reg_radius");
                require_matching_backend(backend, *reg_radius_arr, "reg_radius");
                require_matching_dtype(dt, *reg_radius_arr, "reg_radius");
                reg_ptr = &(*reg_radius_arr);
            }
            const auto reg = parse_regularization(regularization);
            const auto acc_mode = parse_accumulate_mode(accumulate);

            nb::gil_scoped_release release;
            if (is_float64(dt)) {
                dispatch_segment_eval_impl<double>(
                    targets, seg_a, seg_b, strength, reg_ptr, reg_radius_scalar, out,
                    reg, acc_mode, backend, stream, num_threads);
            } else if (is_float32(dt)) {
                dispatch_segment_eval_impl<float>(
                    targets, seg_a, seg_b, strength, reg_ptr, reg_radius_scalar, out,
                    reg, acc_mode, backend, stream, num_threads);
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("targets"),
        nb::arg("seg_a"),
        nb::arg("seg_b"),
        nb::arg("strength"),
        nb::arg("reg_radius_arr") = nb::none(),
        nb::arg("reg_radius_scalar") = 0.0,
        nb::arg("out"),
        nb::arg("regularization") = "finite_scully",
        nb::arg("accumulate") = "auto",
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "biot_savart_segment_matrix_into",
        [](const nb::ndarray<nb::ro>& targets,
           const nb::ndarray<nb::ro>& normals,
           const nb::ndarray<nb::ro>& seg_a,
           const nb::ndarray<nb::ro>& seg_b,
           const std::optional<nb::ndarray<nb::ro>>& reg_radius_arr,
           double reg_radius_scalar,
           const nb::ndarray<>& out,
           const std::string& regularization,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3_array(targets, "targets");
            require_vec3_array(normals, "normals");
            require_vec3_array(seg_a, "seg_a");
            require_vec3_array(seg_b, "seg_b");
            tenuon::core::validate_num_threads(num_threads);
            if (normals.shape(0) != targets.shape(0)) {
                throw nb::value_error("normals must have the same number of rows as targets");
            }
            if (seg_a.shape(0) != seg_b.shape(0)) {
                throw nb::value_error("seg_a and seg_b must have the same number of rows");
            }
            const auto out_layout = require_2d_contiguous_layout(out, "out");
            if (out.shape(0) != targets.shape(0) || out.shape(1) != seg_a.shape(0)) {
                throw nb::value_error("out must have shape (N_t, N_s)");
            }

            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, normals, "normals");
            require_matching_backend(backend, seg_a, "seg_a");
            require_matching_backend(backend, seg_b, "seg_b");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, normals, "normals");
            require_matching_dtype(dt, seg_a, "seg_a");
            require_matching_dtype(dt, seg_b, "seg_b");
            require_matching_dtype(dt, out, "out");

            const nb::ndarray<nb::ro>* reg_ptr = nullptr;
            if (reg_radius_arr.has_value()) {
                require_1d_len(*reg_radius_arr, seg_a.shape(0), "reg_radius");
                require_matching_backend(backend, *reg_radius_arr, "reg_radius");
                require_matching_dtype(dt, *reg_radius_arr, "reg_radius");
                reg_ptr = &(*reg_radius_arr);
            }
            const auto reg = parse_regularization(regularization);

            nb::gil_scoped_release release;
            if (is_float64(dt)) {
                dispatch_segment_matrix_impl<double>(
                    targets, normals, seg_a, seg_b, reg_ptr, reg_radius_scalar, out, out_layout,
                    reg, backend, stream, num_threads);
            } else if (is_float32(dt)) {
                dispatch_segment_matrix_impl<float>(
                    targets, normals, seg_a, seg_b, reg_ptr, reg_radius_scalar, out, out_layout,
                    reg, backend, stream, num_threads);
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("targets"),
        nb::arg("normals"),
        nb::arg("seg_a"),
        nb::arg("seg_b"),
        nb::arg("reg_radius_arr") = nb::none(),
        nb::arg("reg_radius_scalar") = 0.0,
        nb::arg("out"),
        nb::arg("regularization") = "finite_scully",
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "biot_savart_ray_eval_into",
        [](const nb::ndarray<nb::ro>& targets,
           const nb::ndarray<nb::ro>& origin,
           const nb::ndarray<nb::ro>& direction,
           const nb::ndarray<nb::ro>& strength,
           const std::optional<nb::ndarray<nb::ro>>& reg_radius_arr,
           double reg_radius_scalar,
           const nb::ndarray<>& out,
           const std::string& regularization,
           const std::string& accumulate,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3_array(targets, "targets");
            require_vec3_array(origin, "origin");
            require_vec3_array(direction, "direction");
            require_vec3_array(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            if (origin.shape(0) != direction.shape(0)) {
                throw nb::value_error("origin and direction must have the same number of rows");
            }
            if (out.shape(0) != targets.shape(0)) {
                throw nb::value_error("out must have shape (N_t, 3)");
            }
            require_1d_len(strength, origin.shape(0), "strength");

            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, origin, "origin");
            require_matching_backend(backend, direction, "direction");
            require_matching_backend(backend, strength, "strength");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, origin, "origin");
            require_matching_dtype(dt, direction, "direction");
            require_matching_dtype(dt, strength, "strength");
            require_matching_dtype(dt, out, "out");

            const nb::ndarray<nb::ro>* reg_ptr = nullptr;
            if (reg_radius_arr.has_value()) {
                require_1d_len(*reg_radius_arr, origin.shape(0), "reg_radius");
                require_matching_backend(backend, *reg_radius_arr, "reg_radius");
                require_matching_dtype(dt, *reg_radius_arr, "reg_radius");
                reg_ptr = &(*reg_radius_arr);
            }
            const auto reg = parse_regularization(regularization);
            const auto acc_mode = parse_accumulate_mode(accumulate);

            nb::gil_scoped_release release;
            if (is_float64(dt)) {
                dispatch_ray_eval_impl<double>(
                    targets, origin, direction, strength, reg_ptr, reg_radius_scalar, out,
                    reg, acc_mode, backend, stream, num_threads);
            } else if (is_float32(dt)) {
                dispatch_ray_eval_impl<float>(
                    targets, origin, direction, strength, reg_ptr, reg_radius_scalar, out,
                    reg, acc_mode, backend, stream, num_threads);
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("targets"),
        nb::arg("origin"),
        nb::arg("direction"),
        nb::arg("strength"),
        nb::arg("reg_radius_arr") = nb::none(),
        nb::arg("reg_radius_scalar") = 0.0,
        nb::arg("out"),
        nb::arg("regularization") = "finite_scully",
        nb::arg("accumulate") = "auto",
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "biot_savart_ray_matrix_into",
        [](const nb::ndarray<nb::ro>& targets,
           const nb::ndarray<nb::ro>& normals,
           const nb::ndarray<nb::ro>& origin,
           const nb::ndarray<nb::ro>& direction,
           const std::optional<nb::ndarray<nb::ro>>& reg_radius_arr,
           double reg_radius_scalar,
           const nb::ndarray<>& out,
           const std::string& regularization,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3_array(targets, "targets");
            require_vec3_array(normals, "normals");
            require_vec3_array(origin, "origin");
            require_vec3_array(direction, "direction");
            tenuon::core::validate_num_threads(num_threads);
            if (normals.shape(0) != targets.shape(0)) {
                throw nb::value_error("normals must have the same number of rows as targets");
            }
            if (origin.shape(0) != direction.shape(0)) {
                throw nb::value_error("origin and direction must have the same number of rows");
            }
            const auto out_layout = require_2d_contiguous_layout(out, "out");
            if (out.shape(0) != targets.shape(0) || out.shape(1) != origin.shape(0)) {
                throw nb::value_error("out must have shape (N_t, N_s)");
            }

            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, normals, "normals");
            require_matching_backend(backend, origin, "origin");
            require_matching_backend(backend, direction, "direction");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, normals, "normals");
            require_matching_dtype(dt, origin, "origin");
            require_matching_dtype(dt, direction, "direction");
            require_matching_dtype(dt, out, "out");

            const nb::ndarray<nb::ro>* reg_ptr = nullptr;
            if (reg_radius_arr.has_value()) {
                require_1d_len(*reg_radius_arr, origin.shape(0), "reg_radius");
                require_matching_backend(backend, *reg_radius_arr, "reg_radius");
                require_matching_dtype(dt, *reg_radius_arr, "reg_radius");
                reg_ptr = &(*reg_radius_arr);
            }
            const auto reg = parse_regularization(regularization);

            nb::gil_scoped_release release;
            if (is_float64(dt)) {
                dispatch_ray_matrix_impl<double>(
                    targets, normals, origin, direction, reg_ptr, reg_radius_scalar, out, out_layout,
                    reg, backend, stream, num_threads);
            } else if (is_float32(dt)) {
                dispatch_ray_matrix_impl<float>(
                    targets, normals, origin, direction, reg_ptr, reg_radius_scalar, out, out_layout,
                    reg, backend, stream, num_threads);
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("targets"),
        nb::arg("normals"),
        nb::arg("origin"),
        nb::arg("direction"),
        nb::arg("reg_radius_arr") = nb::none(),
        nb::arg("reg_radius_scalar") = 0.0,
        nb::arg("out"),
        nb::arg("regularization") = "finite_scully",
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "axpby",
        [](double alpha,
           const nb::ndarray<nb::ro>& x,
           double beta,
           const nb::ndarray<>& y,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_c_contiguous(x, "x");
            require_c_contiguous(y, "y");
            tenuon::core::validate_num_threads(num_threads);
            if (x.size() != y.size()) {
                throw nb::value_error("x and y must have identical element counts");
            }
            const auto backend = backend_from_dlpack(x, "x");
            const auto dt = x.dtype();
            require_matching_backend(backend, y, "y");
            require_matching_dtype(dt, y, "y");
            const auto n = tenuon::core::checked_index(x.size(), "x");

            nb::gil_scoped_release release;
            if (is_float64(dt)) {
                tenuon::core::Span<const double> sx{static_cast<const double*>(x.data()), n};
                tenuon::core::Span<double> sy{static_cast<double*>(y.data()), n};
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_axpby_cpu<double>(alpha, sx, beta, sy, num_threads);
                } else {
#if TENUON_CUDA_ENABLED
                    const auto& st = resolve_cuda_stream_for_py(stream, "axpby");
                    tenuon::ops::launch_axpby_cuda<double>(alpha, sx, beta, sy, st);
#else
                    (void)stream;
                    throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
                }
            } else if (is_float32(dt)) {
                tenuon::core::Span<const float> sx{static_cast<const float*>(x.data()), n};
                tenuon::core::Span<float> sy{static_cast<float*>(y.data()), n};
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_axpby_cpu<float>(
                        static_cast<float>(alpha), sx, static_cast<float>(beta), sy, num_threads);
                } else {
#if TENUON_CUDA_ENABLED
                    const auto& st = resolve_cuda_stream_for_py(stream, "axpby");
                    tenuon::ops::launch_axpby_cuda<float>(
                        static_cast<float>(alpha), sx, static_cast<float>(beta), sy, st);
#else
                    (void)stream;
                    throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
                }
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("alpha"),
        nb::arg("x"),
        nb::arg("beta"),
        nb::arg("y"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "axpbypcz",
        [](double alpha,
           const nb::ndarray<nb::ro>& x,
           double beta,
           const nb::ndarray<nb::ro>& y,
           double gamma,
           const nb::ndarray<nb::ro>& z,
           double delta,
           const nb::ndarray<>& w,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_c_contiguous(x, "x");
            require_c_contiguous(y, "y");
            require_c_contiguous(z, "z");
            require_c_contiguous(w, "w");
            tenuon::core::validate_num_threads(num_threads);
            if (x.size() != w.size() || y.size() != w.size() || z.size() != w.size()) {
                throw nb::value_error("x, y, z, and w must have identical element counts");
            }
            const auto backend = backend_from_dlpack(x, "x");
            const auto dt = x.dtype();
            require_matching_backend(backend, y, "y");
            require_matching_backend(backend, z, "z");
            require_matching_backend(backend, w, "w");
            require_matching_dtype(dt, y, "y");
            require_matching_dtype(dt, z, "z");
            require_matching_dtype(dt, w, "w");
            const auto n = tenuon::core::checked_index(w.size(), "w");

            nb::gil_scoped_release release;
            if (is_float64(dt)) {
                tenuon::core::Span<const double> sx{static_cast<const double*>(x.data()), n};
                tenuon::core::Span<const double> sy{static_cast<const double*>(y.data()), n};
                tenuon::core::Span<const double> sz{static_cast<const double*>(z.data()), n};
                tenuon::core::Span<double> sw{static_cast<double*>(w.data()), n};
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_axpbypcz_cpu<double>(
                        alpha, sx, beta, sy, gamma, sz, delta, sw, num_threads);
                } else {
#if TENUON_CUDA_ENABLED
                    const auto& st = resolve_cuda_stream_for_py(stream, "axpbypcz");
                    tenuon::ops::launch_axpbypcz_cuda<double>(
                        alpha, sx, beta, sy, gamma, sz, delta, sw, st);
#else
                    (void)stream;
                    throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
                }
            } else if (is_float32(dt)) {
                tenuon::core::Span<const float> sx{static_cast<const float*>(x.data()), n};
                tenuon::core::Span<const float> sy{static_cast<const float*>(y.data()), n};
                tenuon::core::Span<const float> sz{static_cast<const float*>(z.data()), n};
                tenuon::core::Span<float> sw{static_cast<float*>(w.data()), n};
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_axpbypcz_cpu<float>(
                        static_cast<float>(alpha), sx, static_cast<float>(beta), sy,
                        static_cast<float>(gamma), sz, static_cast<float>(delta), sw, num_threads);
                } else {
#if TENUON_CUDA_ENABLED
                    const auto& st = resolve_cuda_stream_for_py(stream, "axpbypcz");
                    tenuon::ops::launch_axpbypcz_cuda<float>(
                        static_cast<float>(alpha), sx, static_cast<float>(beta), sy,
                        static_cast<float>(gamma), sz, static_cast<float>(delta), sw, st);
#else
                    (void)stream;
                    throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
                }
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("alpha"),
        nb::arg("x"),
        nb::arg("beta"),
        nb::arg("y"),
        nb::arg("gamma"),
        nb::arg("z"),
        nb::arg("delta"),
        nb::arg("w"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "fused_update_vec3",
        [](const nb::ndarray<>& x,
           double c1,
           const nb::ndarray<nb::ro>& v1,
           double c2,
           const nb::ndarray<nb::ro>& v2,
           std::tuple<double, double, double> c0,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3_array(x, "x");
            require_vec3_array(v1, "v1");
            require_vec3_array(v2, "v2");
            tenuon::core::validate_num_threads(num_threads);
            if (v1.shape(0) != x.shape(0) || v2.shape(0) != x.shape(0)) {
                throw nb::value_error("x, v1, and v2 must have identical shapes (N, 3)");
            }
            const auto backend = backend_from_dlpack(x, "x");
            const auto dt = x.dtype();
            require_matching_backend(backend, v1, "v1");
            require_matching_backend(backend, v2, "v2");
            require_matching_dtype(dt, v1, "v1");
            require_matching_dtype(dt, v2, "v2");
            const auto n = tenuon::core::checked_index(x.shape(0), "x");

            nb::gil_scoped_release release;
            if (is_float64(dt)) {
                tenuon::core::Vec3AoS<double> sx{static_cast<double*>(x.data()), n};
                tenuon::core::ConstVec3AoS<double> sv1{static_cast<const double*>(v1.data()), n};
                tenuon::core::ConstVec3AoS<double> sv2{static_cast<const double*>(v2.data()), n};
                tenuon::core::Vec3<double> sc0{std::get<0>(c0), std::get<1>(c0), std::get<2>(c0)};
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_fused_update_vec3_cpu<double>(
                        sx, c1, sv1, c2, sv2, sc0, num_threads);
                } else {
#if TENUON_CUDA_ENABLED
                    const auto& st = resolve_cuda_stream_for_py(stream, "fused_update_vec3");
                    tenuon::ops::launch_fused_update_vec3_cuda<double>(sx, c1, sv1, c2, sv2, sc0, st);
#else
                    (void)stream;
                    throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
                }
            } else if (is_float32(dt)) {
                tenuon::core::Vec3AoS<float> sx{static_cast<float*>(x.data()), n};
                tenuon::core::ConstVec3AoS<float> sv1{static_cast<const float*>(v1.data()), n};
                tenuon::core::ConstVec3AoS<float> sv2{static_cast<const float*>(v2.data()), n};
                tenuon::core::Vec3<float> sc0{
                    static_cast<float>(std::get<0>(c0)),
                    static_cast<float>(std::get<1>(c0)),
                    static_cast<float>(std::get<2>(c0)),
                };
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_fused_update_vec3_cpu<float>(
                        sx, static_cast<float>(c1), sv1, static_cast<float>(c2), sv2, sc0, num_threads);
                } else {
#if TENUON_CUDA_ENABLED
                    const auto& st = resolve_cuda_stream_for_py(stream, "fused_update_vec3");
                    tenuon::ops::launch_fused_update_vec3_cuda<float>(
                        sx, static_cast<float>(c1), sv1, static_cast<float>(c2), sv2, sc0, st);
#else
                    (void)stream;
                    throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
                }
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("x"),
        nb::arg("c1"),
        nb::arg("v1"),
        nb::arg("c2"),
        nb::arg("v2"),
        nb::arg("c0") = std::make_tuple(0.0, 0.0, 0.0),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);
}

}  // namespace tenuon::py
