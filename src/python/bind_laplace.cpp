#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "dlpack_utils.hpp"
#include "tenuon/core/config.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/dispatch.hpp"
#include "tenuon/ops/laplace_polygon.cuh"

namespace nb = nanobind;

namespace tenuon::py {

namespace {

using PolyBufferVariant = std::variant<
    tenuon::core::DeviceBuffer<tenuon::ops::Polygon3DElement<float>>,
    tenuon::core::DeviceBuffer<tenuon::ops::Polygon3DElement<double>>>;

struct PyPolygon3DGeom {
    PolyBufferVariant storage;
    tenuon::core::Index count = 0;
    std::string dtype_name;
    tenuon::core::Backend backend = tenuon::core::Backend::Cpu;
};

tenuon::ops::PlaneLimit parse_plane_limit(const std::string& name) {
    if (name == "minus_normal") {
        return tenuon::ops::PlaneLimit::MinusNormal;
    }
    if (name == "plus_normal") {
        return tenuon::ops::PlaneLimit::PlusNormal;
    }
    if (name == "principal_value") {
        return tenuon::ops::PlaneLimit::PrincipalValue;
    }
    throw nb::value_error(
        ("Unknown plane_limit '" + name +
         "'; expected 'minus_normal', 'plus_normal', or 'principal_value'")
            .c_str());
}

tenuon::ops::FarFieldMode parse_far_field_mode(const std::string& name) {
    if (name == "quadrupole") {
        return tenuon::ops::FarFieldMode::Quadrupole;
    }
    if (name == "monopole") {
        return tenuon::ops::FarFieldMode::Monopole;
    }
    throw nb::value_error(
        ("Unknown far_field_mode '" + name + "'; expected 'quadrupole' or 'monopole'").c_str());
}

void require_vec3(const nb::ndarray<>& arr, const char* name) {
    require_c_contiguous(arr, name);
    if (arr.ndim() != 2U || arr.shape(1) != 3U) {
        throw nb::value_error((std::string(name) + " must have shape (N, 3)").c_str());
    }
}

template <typename Real>
PyPolygon3DGeom precompute_from_corners_impl(
    const nb::ndarray<>& corners,
    tenuon::core::Backend backend,
    const tenuon::core::Stream* stream_ptr) {
    const auto n_polys = static_cast<tenuon::core::Index>(corners.shape(0));
    tenuon::core::Stream fallback(backend);
    const auto& st = (stream_ptr != nullptr) ? *stream_ptr : fallback;

    tenuon::core::DeviceBuffer<tenuon::ops::Polygon3DElement<Real>> buf(
        static_cast<std::size_t>(n_polys), st, backend);

    if (backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::precompute_polygons_3d_from_corners_cpu<Real>(
            static_cast<const Real*>(corners.data()), n_polys, buf.data());
    } else {
#if TENUON_CUDA_ENABLED
        tenuon::ops::precompute_polygons_3d_from_corners_cuda<Real>(
            static_cast<const Real*>(corners.data()), n_polys, buf.data(), st);
        if (stream_ptr == nullptr) {
            st.synchronize();
        }
#else
        throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
    }

    PyPolygon3DGeom geom;
    geom.storage = std::move(buf);
    geom.count = n_polys;
    geom.dtype_name = std::is_same_v<Real, double> ? "float64" : "float32";
    geom.backend = backend;
    return geom;
}

template <typename Real>
void dispatch_laplace_matrices_impl(
    const nb::ndarray<>& targets,
    const PyPolygon3DGeom& geom,
    tenuon::ops::PlaneLimit plane_limit,
    double far_field_ratio,
    tenuon::ops::FarFieldMode far_mode,
    const nb::ndarray<>* out_double,
    tenuon::core::Layout layout_d,
    const nb::ndarray<>* out_single,
    tenuon::core::Layout layout_s,
    const tenuon::core::Stream* stream_ptr) {
    const auto nt = static_cast<tenuon::core::Index>(targets.shape(0));
    const auto& buf = std::get<tenuon::core::DeviceBuffer<tenuon::ops::Polygon3DElement<Real>>>(geom.storage);

    tenuon::core::ConstVec3AoS<Real> t_view{static_cast<const Real*>(targets.data()), nt};
    tenuon::ops::Polygon3DView<Real> p_view{buf.data(), geom.count};

    tenuon::core::MatrixView<Real> m_d{};
    if (out_double != nullptr) {
        m_d = tenuon::core::MatrixView<Real>::make(
            static_cast<Real*>(out_double->data()), nt, geom.count, layout_d);
    }
    tenuon::core::MatrixView<Real> m_s{};
    if (out_single != nullptr) {
        m_s = tenuon::core::MatrixView<Real>::make(
            static_cast<Real*>(out_single->data()), nt, geom.count, layout_s);
    }

    if (geom.backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_laplace_polygon_matrices_cpu<Real>(
            t_view, p_view, plane_limit, static_cast<Real>(far_field_ratio), far_mode, m_d, m_s);
    } else {
#if TENUON_CUDA_ENABLED
        tenuon::core::Stream fallback(tenuon::core::Backend::Cuda);
        const auto& st = (stream_ptr != nullptr) ? *stream_ptr : fallback;
        tenuon::ops::launch_laplace_polygon_matrices_cuda<Real>(
            t_view, p_view, plane_limit, static_cast<Real>(far_field_ratio), far_mode, m_d, m_s, st);
        if (stream_ptr == nullptr) {
            st.synchronize();
        }
#else
        (void)stream_ptr;
        throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
    }
}

template <typename Real>
void dispatch_laplace_eval_impl(
    const nb::ndarray<>& targets,
    const PyPolygon3DGeom& geom,
    const nb::ndarray<>* single_density,
    const nb::ndarray<>* double_density,
    double reg_radius,
    tenuon::ops::PlaneLimit plane_limit,
    double far_field_ratio,
    tenuon::ops::FarFieldMode far_mode,
    const nb::ndarray<>* out_phi,
    const nb::ndarray<>* out_grad,
    const tenuon::core::Stream* stream_ptr) {
    const auto nt = static_cast<tenuon::core::Index>(targets.shape(0));
    const auto& buf = std::get<tenuon::core::DeviceBuffer<tenuon::ops::Polygon3DElement<Real>>>(geom.storage);

    tenuon::core::ConstVec3AoS<Real> t_view{static_cast<const Real*>(targets.data()), nt};
    tenuon::ops::WeightedPolygon3DView<Real> p_view{
        buf.data(),
        single_density != nullptr ? static_cast<const Real*>(single_density->data()) : nullptr,
        double_density != nullptr ? static_cast<const Real*>(double_density->data()) : nullptr,
        geom.count,
    };
    tenuon::ops::PotentialAndGradOutputView<Real> o_view{
        out_phi != nullptr ? static_cast<Real*>(out_phi->data()) : nullptr,
        out_grad != nullptr ? static_cast<Real*>(out_grad->data()) : nullptr,
        nt,
    };

    if (geom.backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_laplace_polygon_eval_cpu<Real>(
            t_view, p_view, static_cast<Real>(reg_radius), plane_limit,
            static_cast<Real>(far_field_ratio), far_mode, o_view);
    } else {
#if TENUON_CUDA_ENABLED
        tenuon::core::Stream fallback(tenuon::core::Backend::Cuda);
        const auto& st = (stream_ptr != nullptr) ? *stream_ptr : fallback;
        tenuon::ops::launch_laplace_polygon_eval_cuda<Real>(
            t_view, p_view, static_cast<Real>(reg_radius), plane_limit,
            static_cast<Real>(far_field_ratio), far_mode, o_view, st);
        if (stream_ptr == nullptr) {
            st.synchronize();
        }
#else
        (void)stream_ptr;
        throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
    }
}

template <typename Real>
void dispatch_laplace_single_matvec_impl(
    const nb::ndarray<>& targets,
    const PyPolygon3DGeom& geom,
    const nb::ndarray<>& sigma,
    tenuon::core::Index n_cols,
    tenuon::ops::PlaneLimit plane_limit,
    double far_field_ratio,
    tenuon::ops::FarFieldMode far_mode,
    const nb::ndarray<>& out,
    const tenuon::core::Stream* stream_ptr) {
    const auto nt = static_cast<tenuon::core::Index>(targets.shape(0));
    const auto& buf = std::get<tenuon::core::DeviceBuffer<tenuon::ops::Polygon3DElement<Real>>>(geom.storage);

    tenuon::core::ConstVec3AoS<Real> t_view{static_cast<const Real*>(targets.data()), nt};
    tenuon::ops::Polygon3DView<Real> p_view{buf.data(), geom.count};

    if (geom.backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_laplace_polygon_single_matvec_cpu<Real>(
            t_view, p_view, static_cast<const Real*>(sigma.data()), n_cols,
            plane_limit, static_cast<Real>(far_field_ratio), far_mode,
            static_cast<Real*>(out.data()));
    } else {
#if TENUON_CUDA_ENABLED
        tenuon::core::Stream fallback(tenuon::core::Backend::Cuda);
        const auto& st = (stream_ptr != nullptr) ? *stream_ptr : fallback;
        tenuon::ops::launch_laplace_polygon_single_matvec_cuda<Real>(
            t_view, p_view, static_cast<const Real*>(sigma.data()), n_cols,
            plane_limit, static_cast<Real>(far_field_ratio), far_mode,
            static_cast<Real*>(out.data()), st);
        if (stream_ptr == nullptr) {
            st.synchronize();
        }
#else
        (void)stream_ptr;
        throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
    }
}

}  // namespace

void bind_laplace(nb::module_& m) {
    nb::class_<PyPolygon3DGeom>(m, "Polygon3DGeom")
        .def_prop_ro("count", [](const PyPolygon3DGeom& g) { return g.count; })
        .def_prop_ro("dtype", [](const PyPolygon3DGeom& g) { return g.dtype_name; })
        .def_prop_ro("backend", [](const PyPolygon3DGeom& g) { return backend_name(g.backend); });

    m.def(
        "precompute_polygons_3d_corners",
        [](const nb::ndarray<>& corners, const tenuon::core::Stream* stream) {
            require_c_contiguous(corners, "corners");
            if (corners.ndim() != 3U || corners.shape(1) != 4U || corners.shape(2) != 3U) {
                throw nb::value_error("corners must have shape (M, 4, 3)");
            }
            const auto backend = backend_from_dlpack(corners, "corners");
            const auto dt = corners.dtype();
            nb::gil_scoped_release release;
            if (is_float64(dt)) {
                return precompute_from_corners_impl<double>(corners, backend, stream);
            }
            if (is_float32(dt)) {
                return precompute_from_corners_impl<float>(corners, backend, stream);
            }
            throw std::invalid_argument("Unsupported dtype; expected float64 or float32");
        },
        nb::arg("corners"),
        nb::arg("stream") = nullptr);

    m.def(
        "laplace_polygon_matrices_into",
        [](const nb::ndarray<>& targets,
           const PyPolygon3DGeom& poly_geom,
           const std::string& plane_limit,
           double far_field_ratio,
           const std::string& far_field_mode,
           const std::optional<nb::ndarray<>>& out_double,
           const std::optional<nb::ndarray<>>& out_single,
           const tenuon::core::Stream* stream) {
            require_vec3(targets, "targets");
            const auto backend = backend_from_dlpack(targets, "targets");
            if (backend != poly_geom.backend) {
                throw nb::value_error("targets and poly_geom must reside on the same backend");
            }
            const auto dt = targets.dtype();
            const bool is64 = is_float64(dt);
            const bool is32 = is_float32(dt);
            if ((is64 && poly_geom.dtype_name != "float64") ||
                (is32 && poly_geom.dtype_name != "float32") ||
                (!is64 && !is32)) {
                throw nb::value_error("targets dtype must match poly_geom dtype (float64 or float32)");
            }

            const nb::ndarray<>* d_ptr = nullptr;
            const nb::ndarray<>* s_ptr = nullptr;
            auto layout_d = tenuon::core::Layout::RowMajor;
            auto layout_s = tenuon::core::Layout::RowMajor;

            if (out_double.has_value()) {
                layout_d = require_2d_contiguous_layout(*out_double, "out_double");
                if (out_double->shape(0) != targets.shape(0) ||
                    out_double->shape(1) != static_cast<std::size_t>(poly_geom.count)) {
                    throw nb::value_error("out_double must have shape (N_t, N_p)");
                }
                if (backend_from_dlpack(*out_double, "out_double") != backend ||
                    out_double->dtype() != dt) {
                    throw nb::value_error("out_double device and dtype must match targets");
                }
                d_ptr = &(*out_double);
            }
            if (out_single.has_value()) {
                layout_s = require_2d_contiguous_layout(*out_single, "out_single");
                if (out_single->shape(0) != targets.shape(0) ||
                    out_single->shape(1) != static_cast<std::size_t>(poly_geom.count)) {
                    throw nb::value_error("out_single must have shape (N_t, N_p)");
                }
                if (backend_from_dlpack(*out_single, "out_single") != backend ||
                    out_single->dtype() != dt) {
                    throw nb::value_error("out_single device and dtype must match targets");
                }
                s_ptr = &(*out_single);
            }
            if (d_ptr == nullptr && s_ptr == nullptr) {
                throw nb::value_error("At least one of out_double or out_single must be provided");
            }
            if (d_ptr != nullptr && s_ptr != nullptr && layout_d != layout_s) {
                throw nb::value_error("out_double and out_single must share the same memory layout");
            }

            const auto pl = parse_plane_limit(plane_limit);
            const auto fm = parse_far_field_mode(far_field_mode);

            nb::gil_scoped_release release;
            if (is64) {
                dispatch_laplace_matrices_impl<double>(
                    targets, poly_geom, pl, far_field_ratio, fm, d_ptr, layout_d, s_ptr, layout_s, stream);
            } else {
                dispatch_laplace_matrices_impl<float>(
                    targets, poly_geom, pl, far_field_ratio, fm, d_ptr, layout_d, s_ptr, layout_s, stream);
            }
        },
        nb::arg("targets"),
        nb::arg("poly_geom"),
        nb::arg("plane_limit") = "minus_normal",
        nb::arg("far_field_ratio") = 5.0,
        nb::arg("far_field_mode") = "quadrupole",
        nb::arg("out_double") = nb::none(),
        nb::arg("out_single") = nb::none(),
        nb::arg("stream") = nullptr);

    m.def(
        "laplace_polygon_eval_into",
        [](const nb::ndarray<>& targets,
           const PyPolygon3DGeom& poly_geom,
           const std::optional<nb::ndarray<>>& single_density,
           const std::optional<nb::ndarray<>>& double_density,
           double reg_radius,
           const std::string& plane_limit,
           double far_field_ratio,
           const std::string& far_field_mode,
           const std::optional<nb::ndarray<>>& out_phi,
           const std::optional<nb::ndarray<>>& out_grad,
           const tenuon::core::Stream* stream) {
            require_vec3(targets, "targets");
            const auto backend = backend_from_dlpack(targets, "targets");
            if (backend != poly_geom.backend) {
                throw nb::value_error("targets and poly_geom must reside on the same backend");
            }
            const auto dt = targets.dtype();
            const bool is64 = is_float64(dt);
            const bool is32 = is_float32(dt);
            if ((is64 && poly_geom.dtype_name != "float64") ||
                (is32 && poly_geom.dtype_name != "float32") ||
                (!is64 && !is32)) {
                throw nb::value_error("targets dtype must match poly_geom dtype");
            }

            const nb::ndarray<>* sd_ptr = nullptr;
            const nb::ndarray<>* dd_ptr = nullptr;
            if (single_density.has_value()) {
                require_c_contiguous(*single_density, "single_density");
                if (single_density->ndim() != 1U ||
                    single_density->shape(0) != static_cast<std::size_t>(poly_geom.count)) {
                    throw nb::value_error("single_density must have shape (N_p,)");
                }
                if (backend_from_dlpack(*single_density, "single_density") != backend ||
                    single_density->dtype() != dt) {
                    throw nb::value_error("single_density device and dtype must match targets");
                }
                sd_ptr = &(*single_density);
            }
            if (double_density.has_value()) {
                require_c_contiguous(*double_density, "double_density");
                if (double_density->ndim() != 1U ||
                    double_density->shape(0) != static_cast<std::size_t>(poly_geom.count)) {
                    throw nb::value_error("double_density must have shape (N_p,)");
                }
                if (backend_from_dlpack(*double_density, "double_density") != backend ||
                    double_density->dtype() != dt) {
                    throw nb::value_error("double_density device and dtype must match targets");
                }
                dd_ptr = &(*double_density);
            }

            const nb::ndarray<>* phi_ptr = nullptr;
            const nb::ndarray<>* grad_ptr = nullptr;
            if (out_phi.has_value()) {
                require_c_contiguous(*out_phi, "out_phi");
                if (out_phi->ndim() != 1U || out_phi->shape(0) != targets.shape(0)) {
                    throw nb::value_error("out_phi must have shape (N_t,)");
                }
                if (backend_from_dlpack(*out_phi, "out_phi") != backend || out_phi->dtype() != dt) {
                    throw nb::value_error("out_phi device and dtype must match targets");
                }
                phi_ptr = &(*out_phi);
            }
            if (out_grad.has_value()) {
                require_vec3(*out_grad, "out_grad");
                if (out_grad->shape(0) != targets.shape(0)) {
                    throw nb::value_error("out_grad must have shape (N_t, 3)");
                }
                if (backend_from_dlpack(*out_grad, "out_grad") != backend || out_grad->dtype() != dt) {
                    throw nb::value_error("out_grad device and dtype must match targets");
                }
                grad_ptr = &(*out_grad);
            }
            if (phi_ptr == nullptr && grad_ptr == nullptr) {
                throw nb::value_error("At least one of out_phi or out_grad must be provided");
            }

            const auto pl = parse_plane_limit(plane_limit);
            const auto fm = parse_far_field_mode(far_field_mode);

            nb::gil_scoped_release release;
            if (is64) {
                dispatch_laplace_eval_impl<double>(
                    targets, poly_geom, sd_ptr, dd_ptr, reg_radius, pl, far_field_ratio, fm,
                    phi_ptr, grad_ptr, stream);
            } else {
                dispatch_laplace_eval_impl<float>(
                    targets, poly_geom, sd_ptr, dd_ptr, reg_radius, pl, far_field_ratio, fm,
                    phi_ptr, grad_ptr, stream);
            }
        },
        nb::arg("targets"),
        nb::arg("poly_geom"),
        nb::arg("single_density") = nb::none(),
        nb::arg("double_density") = nb::none(),
        nb::arg("reg_radius") = 0.0,
        nb::arg("plane_limit") = "minus_normal",
        nb::arg("far_field_ratio") = 5.0,
        nb::arg("far_field_mode") = "quadrupole",
        nb::arg("out_phi") = nb::none(),
        nb::arg("out_grad") = nb::none(),
        nb::arg("stream") = nullptr);

    m.def(
        "laplace_polygon_single_matvec_into",
        [](const nb::ndarray<>& targets,
           const PyPolygon3DGeom& poly_geom,
           const nb::ndarray<>& sigma,
           const std::string& plane_limit,
           double far_field_ratio,
           const std::string& far_field_mode,
           const nb::ndarray<>& out,
           const tenuon::core::Stream* stream) {
            require_vec3(targets, "targets");
            require_c_contiguous(sigma, "sigma");
            require_c_contiguous(out, "out");
            const auto backend = backend_from_dlpack(targets, "targets");
            if (backend != poly_geom.backend) {
                throw nb::value_error("targets and poly_geom must reside on the same backend");
            }
            const auto dt = targets.dtype();
            const bool is64 = is_float64(dt);
            const bool is32 = is_float32(dt);
            if ((is64 && poly_geom.dtype_name != "float64") ||
                (is32 && poly_geom.dtype_name != "float32") ||
                (!is64 && !is32)) {
                throw nb::value_error("targets dtype must match poly_geom dtype");
            }
            if (sigma.ndim() != 2U || sigma.shape(0) != static_cast<std::size_t>(poly_geom.count)) {
                throw nb::value_error("sigma must have shape (N_p, K)");
            }
            if (out.ndim() != 2U || out.shape(0) != targets.shape(0) || out.shape(1) != sigma.shape(1)) {
                throw nb::value_error("out must have shape (N_t, K)");
            }
            if (backend_from_dlpack(sigma, "sigma") != backend || sigma.dtype() != dt ||
                backend_from_dlpack(out, "out") != backend || out.dtype() != dt) {
                throw nb::value_error("sigma and out device/dtype must match targets");
            }

            const auto n_cols = static_cast<tenuon::core::Index>(sigma.shape(1));
            const auto pl = parse_plane_limit(plane_limit);
            const auto fm = parse_far_field_mode(far_field_mode);

            nb::gil_scoped_release release;
            if (is64) {
                dispatch_laplace_single_matvec_impl<double>(
                    targets, poly_geom, sigma, n_cols, pl, far_field_ratio, fm, out, stream);
            } else {
                dispatch_laplace_single_matvec_impl<float>(
                    targets, poly_geom, sigma, n_cols, pl, far_field_ratio, fm, out, stream);
            }
        },
        nb::arg("targets"),
        nb::arg("poly_geom"),
        nb::arg("sigma"),
        nb::arg("plane_limit") = "minus_normal",
        nb::arg("far_field_ratio") = 5.0,
        nb::arg("far_field_mode") = "quadrupole",
        nb::arg("out"),
        nb::arg("stream") = nullptr);
}

}  // namespace tenuon::py
