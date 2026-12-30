// Author: Manuel Alejandro Rodriguez Diaz, PhD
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
#include <nanobind/stl/vector.h>

#include "dlpack_utils.hpp"
#include "tenuon/core/config.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/dense_lu.hpp"
#include "tenuon/ops/dispatch.hpp"
#include "tenuon/ops/laplace_polygon.cuh"

namespace nb = nanobind;

namespace tenuon::py {

namespace {

struct PyPolygon3DGeom {
    tenuon::core::DeviceBuffer<tenuon::ops::Polygon3DElement<double>> storage{tenuon::core::Backend::Cpu};
    tenuon::core::Index count = 0;
    tenuon::core::Backend backend = tenuon::core::Backend::Cpu;
};

struct PyDenseLU {
    std::variant<tenuon::ops::DenseLU<float>, tenuon::ops::DenseLU<double>> solver;
    std::string dtype_name;

    explicit PyDenseLU(const std::string& dtype, bool mixed_precision = false) : dtype_name(dtype) {
        if (dtype == "float64" || dtype == "f64") {
            dtype_name = "float64";
            solver.emplace<tenuon::ops::DenseLU<double>>();
            std::get<tenuon::ops::DenseLU<double>>(solver).set_mixed_precision(mixed_precision);
        } else if (dtype == "float32" || dtype == "f32") {
            dtype_name = "float32";
            solver.emplace<tenuon::ops::DenseLU<float>>();
        } else {
            throw nb::value_error("DenseLU dtype must be 'float64' or 'float32'");
        }
    }

    nb::object matrix_keepalive_ = nb::none();

    ~PyDenseLU() noexcept {
        matrix_keepalive_.reset();
    }

    void set_matrix_keepalive(nb::object obj) {
        matrix_keepalive_ = std::move(obj);
    }

    void factorize(
        const nb::ndarray<>& mat,
        const tenuon::core::Stream* stream_ptr,
        bool check_singular = true,
        bool sync_info = true,
        nb::object keepalive = nb::none()) {
        const auto layout = require_2d_contiguous_layout(mat, "matrix");
        const auto rows = tenuon::core::checked_index(mat.shape(0), "matrix.rows");
        const auto cols = tenuon::core::checked_index(mat.shape(1), "matrix.cols");
        if (layout != tenuon::core::Layout::ColMajor && !(rows <= 1 && cols <= 1)) {
            throw nb::value_error("DenseLU.factorize requires a ColMajor (F-contiguous) square matrix");
        }
        const auto eff_layout = tenuon::core::Layout::ColMajor;
        const auto backend = backend_from_dlpack(mat, "matrix");
        if (!tenuon::core::is_gpu_backend(backend)) {
            throw nb::value_error("DenseLU.factorize requires a GPU array (CUDA or ROCm)");
        }
        const auto& st = resolve_gpu_stream_for_py(stream_ptr, backend, "DenseLU.factorize");

        if (dtype_name == "float64") {
            if (!is_float64(mat.dtype())) {
                throw nb::value_error("DenseLU(float64) requires a float64 matrix");
            }
            auto view = tenuon::core::MatrixView<double>::make(
                static_cast<double*>(mat.data()), rows, cols, eff_layout);
            matrix_keepalive_ = std::move(keepalive);
            try {
                nb::gil_scoped_release release;
                std::get<tenuon::ops::DenseLU<double>>(solver).factorize(
                    view, st, check_singular, sync_info);
            } catch (...) {
                matrix_keepalive_.reset();
                throw;
            }
        } else {
            if (!is_float32(mat.dtype())) {
                throw nb::value_error("DenseLU(float32) requires a float32 matrix");
            }
            auto view = tenuon::core::MatrixView<float>::make(
                static_cast<float*>(mat.data()), rows, cols, eff_layout);
            matrix_keepalive_ = std::move(keepalive);
            try {
                nb::gil_scoped_release release;
                std::get<tenuon::ops::DenseLU<float>>(solver).factorize(
                    view, st, check_singular, sync_info);
            } catch (...) {
                matrix_keepalive_.reset();
                throw;
            }
        }
    }

    int sync_info(const tenuon::core::Stream* stream_ptr) const {
        const auto backend = tenuon::core::has_rocm_backend()
            ? tenuon::core::Backend::Rocm
            : tenuon::core::Backend::Cuda;
        const auto& st = resolve_gpu_stream_for_py(stream_ptr, backend, "DenseLU.sync_info");
        nb::gil_scoped_release release;
        return std::visit([&st](const auto& s) { return s.sync_info(st); }, solver);
    }

    void solve(
        const nb::ndarray<>& rhs,
        const tenuon::core::Stream* stream_ptr,
        bool trans = false) const {
        const auto layout = require_2d_contiguous_layout(rhs, "rhs");
        const auto rows = tenuon::core::checked_index(rhs.shape(0), "rhs.rows");
        const auto cols = tenuon::core::checked_index(rhs.shape(1), "rhs.cols");
        // One contiguous column or one contiguous row is ColMajor and RowMajor at the same time.
        const bool one_column = cols <= 1 && (rows <= 1 || rhs.stride(0) == 1);
        const bool one_row = rows == 1 && (cols <= 1 || rhs.stride(1) == 1);
        if (layout != tenuon::core::Layout::ColMajor && !one_column && !one_row) {
            throw nb::value_error("DenseLU.solve requires a ColMajor (F-contiguous) rhs matrix");
        }
        const auto eff_layout = tenuon::core::Layout::ColMajor;
        const auto backend = backend_from_dlpack(rhs, "rhs");
        if (!tenuon::core::is_gpu_backend(backend)) {
            throw nb::value_error("DenseLU.solve requires a GPU array (CUDA or ROCm)");
        }
        const auto& st = resolve_gpu_stream_for_py(stream_ptr, backend, "DenseLU.solve");

        if (dtype_name == "float64") {
            if (!is_float64(rhs.dtype())) {
                throw nb::value_error("DenseLU(float64) requires a float64 rhs");
            }
            auto view = tenuon::core::MatrixView<double>::make(
                static_cast<double*>(rhs.data()), rows, cols, eff_layout);
            nb::gil_scoped_release release;
            std::get<tenuon::ops::DenseLU<double>>(solver).solve(view, st, trans);
        } else {
            if (!is_float32(rhs.dtype())) {
                throw nb::value_error("DenseLU(float32) requires a float32 rhs");
            }
            auto view = tenuon::core::MatrixView<float>::make(
                static_cast<float*>(rhs.data()), rows, cols, eff_layout);
            nb::gil_scoped_release release;
            std::get<tenuon::ops::DenseLU<float>>(solver).solve(view, st, trans);
        }
    }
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

template <typename... Args>
void require_vec3(const nb::ndarray<Args...>& arr, const char* name) {
    require_c_contiguous(arr, name);
    if (arr.ndim() != 2U || arr.shape(1) != 3U) {
        throw nb::value_error((std::string(name) + " must have shape (N, 3)").c_str());
    }
}

template <typename OutReal>
void dispatch_laplace_matrices_impl(
    const nb::ndarray<nb::ro>& targets,
    const PyPolygon3DGeom& geom,
    tenuon::ops::PlaneLimit plane_limit,
    double far_field_ratio,
    tenuon::ops::FarFieldMode far_mode,
    const nb::ndarray<>* out_double,
    tenuon::core::Layout layout_d,
    const nb::ndarray<>* out_single,
    tenuon::core::Layout layout_s,
    const tenuon::core::Stream* stream_ptr,
    int num_threads) {
    const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");

    tenuon::core::ConstVec3AoS<double> t_view{static_cast<const double*>(targets.data()), nt};
    tenuon::ops::Polygon3DView<double> p_view{geom.storage.data(), geom.count};

    tenuon::core::MatrixView<OutReal> m_d{};
    if (out_double != nullptr) {
        m_d = tenuon::core::MatrixView<OutReal>::make(
            static_cast<OutReal*>(out_double->data()), nt, geom.count, layout_d);
    }
    tenuon::core::MatrixView<OutReal> m_s{};
    if (out_single != nullptr) {
        m_s = tenuon::core::MatrixView<OutReal>::make(
            static_cast<OutReal*>(out_single->data()), nt, geom.count, layout_s);
    }

    if (geom.backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_laplace_polygon_matrices_cpu<OutReal>(
            t_view, p_view, plane_limit, far_field_ratio, far_mode, m_d, m_s, num_threads);
    } else {
#if TENUON_GPU_ENABLED
        const auto& st = resolve_gpu_stream_for_py(
            stream_ptr, geom.backend, "laplace_polygon_matrices");
        tenuon::ops::launch_laplace_polygon_matrices_cuda<OutReal>(
            t_view, p_view, plane_limit, far_field_ratio, far_mode, m_d, m_s, st);
#else
        (void)stream_ptr;
        throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
    }
}

template <typename OutReal>
void dispatch_laplace_pair_system_impl(
    const nb::ndarray<nb::ro>& targets,
    const PyPolygon3DGeom& geom_a,
    const PyPolygon3DGeom* geom_b,
    double pair_scale,
    const nb::ndarray<nb::ro>* sigma,
    tenuon::core::Index n_cols,
    tenuon::ops::PlaneLimit plane_limit,
    double far_field_ratio,
    tenuon::ops::FarFieldMode far_mode,
    const nb::ndarray<>* out_double,
    tenuon::core::Layout layout_d,
    const nb::ndarray<>* out_rhs,
    const tenuon::core::Stream* stream_ptr,
    int num_threads) {
    const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");

    tenuon::core::ConstVec3AoS<double> t_view{static_cast<const double*>(targets.data()), nt};
    tenuon::ops::Polygon3DView<double> pa_view{geom_a.storage.data(), geom_a.count};
    tenuon::ops::Polygon3DView<double> pb_view{};
    if (geom_b != nullptr) {
        pb_view = {geom_b->storage.data(), geom_b->count};
    }

    tenuon::core::MatrixView<OutReal> m_d{};
    if (out_double != nullptr) {
        m_d = tenuon::core::MatrixView<OutReal>::make(
            static_cast<OutReal*>(out_double->data()), nt, geom_a.count, layout_d);
    }
    const double* sig_ptr = sigma != nullptr ? static_cast<const double*>(sigma->data()) : nullptr;
    double* rhs_ptr = out_rhs != nullptr ? static_cast<double*>(out_rhs->data()) : nullptr;

    if (geom_a.backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_laplace_polygon_pair_system_cpu<OutReal>(
            t_view, pa_view, pb_view, pair_scale, sig_ptr, n_cols,
            plane_limit, far_field_ratio, far_mode, m_d, rhs_ptr, num_threads);
    } else {
#if TENUON_GPU_ENABLED
        const auto& st = resolve_gpu_stream_for_py(
            stream_ptr, geom_a.backend, "laplace_polygon_pair_system");
        tenuon::ops::launch_laplace_polygon_pair_system_cuda<OutReal>(
            t_view, pa_view, pb_view, pair_scale, sig_ptr, n_cols,
            plane_limit, far_field_ratio, far_mode, m_d, rhs_ptr, st);
#else
        (void)stream_ptr;
        throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
    }
}

}  // namespace

void bind_laplace(nb::module_& m) {
    nb::class_<PyPolygon3DGeom>(m, "Polygon3DGeom")
        .def_prop_ro("count", [](const PyPolygon3DGeom& g) { return g.count; })
        .def_prop_ro("dtype", [](const PyPolygon3DGeom&) { return std::string("float64"); })
        .def_prop_ro("backend", [](const PyPolygon3DGeom& g) { return backend_name(g.backend); });

    nb::class_<PyDenseLU>(
        m,
        "DenseLU",
        "GPU-resident dense LU factorization and multi-RHS solve via cuSOLVER or rocSOLVER.\n\n"
        "When ``mixed_precision=True`` with ``dtype='float64'``, matrices with ``N >= 256``\n"
        "(cuSOLVER) or ``N >= 128`` (ROCm) are factorized using a float32 copy without\n"
        "overwriting the input matrix. The input matrix must stay unchanged until the last\n"
        "``solve()`` call. Smaller matrices use the direct float64 LU factorization.\n\n"
        "On ROCm, the refinement of the solution stops when the corrections are small and the\n"
        "backward error is at most ``eps / 2`` or does not decrease any more. If it does not\n"
        "converge in 10 iterations, the solver uses a float64 LU of the input matrix, and\n"
        "``refinement_fallback`` is True.")
        .def(nb::init<const std::string&, bool>(), nb::arg("dtype") = "float64",
             nb::kw_only(), nb::arg("mixed_precision") = false)
        .def("factorize", [](PyDenseLU& self,
                             nb::object mat_obj,
                             const tenuon::core::Stream* stream_ptr,
                             bool check_singular,
                             bool sync_info) {
                nb::ndarray<> mat = nb::cast<nb::ndarray<>>(mat_obj);
                self.factorize(mat, stream_ptr, check_singular, sync_info, std::move(mat_obj));
            },
             nb::arg("matrix"),
             nb::arg("stream") = nullptr,
             nb::arg("check_singular") = true,
             nb::arg("sync_info") = true,
             nb::keep_alive<1, 3>(),  // The buffers of the solver need their stream until the end.
             "Factorize a square ColMajor GPU matrix in place.\n\n"
             "Set ``check_singular=False`` to suppress exceptions on zero pivots and inspect\n"
             "``last_info`` / ``is_singular``. Set ``sync_info=False`` to skip host\n"
             "synchronization; call ``sync_info()`` later to read the status code.")
        .def("_set_matrix_keepalive", &PyDenseLU::set_matrix_keepalive,
             nb::arg("matrix"))
        .def("solve", &PyDenseLU::solve,
             nb::arg("rhs"),
             nb::arg("stream") = nullptr,
             nb::arg("trans") = false,
             nb::keep_alive<1, 3>(),
             "Solve ``op(A) * X = B`` in place for a ColMajor GPU ``rhs`` array.\n\n"
             "Uses ``op(A) = A`` when ``trans=False`` and ``op(A) = A.T`` when ``trans=True``.")
        .def("sync_info", &PyDenseLU::sync_info,
             nb::arg("stream") = nullptr,
             nb::keep_alive<1, 2>(),
             "Synchronize the factorization status code from device and return it.")
        .def_prop_ro("dtype", [](const PyDenseLU& d) { return d.dtype_name; })
        .def_prop_ro("size", [](const PyDenseLU& d) {
            return std::visit([](const auto& s) { return s.size(); }, d.solver);
        })
        .def_prop_ro("is_factorized", [](const PyDenseLU& d) {
            return std::visit([](const auto& s) { return s.is_factorized(); }, d.solver);
        })
        .def_prop_ro("last_info", [](const PyDenseLU& d) {
            return std::visit([](const auto& s) { return s.last_info(); }, d.solver);
        })
        .def_prop_ro("is_singular", [](const PyDenseLU& d) {
            return std::visit([](const auto& s) { return s.is_singular(); }, d.solver);
        })
        .def_prop_ro("mixed_precision", [](const PyDenseLU& d) {
            return std::visit([](const auto& s) { return s.mixed_precision(); }, d.solver);
        })
        .def_prop_ro("last_refinement_iterations", [](const PyDenseLU& d) {
            return std::visit([](const auto& s) { return s.last_refinement_iterations(); }, d.solver);
        })
        .def_prop_ro("refinement_fallback", [](const PyDenseLU& d) {
            return std::visit([](const auto& s) { return s.refinement_fallback(); }, d.solver);
        });

    m.def(
        "dense_lu_batch_solve_into",
        [](const nb::ndarray<>& matrices,
           const nb::ndarray<>& rhs,
           const nb::ndarray<>& info_out,
           const tenuon::core::Stream* stream_ptr,
           bool trans) {
            if (!matrices.is_valid() || matrices.ndim() != 3U) {
                throw nb::value_error("matrices must be a 3D array with shape (K, N, N)");
            }
            if (!rhs.is_valid() || rhs.ndim() != 3U) {
                throw nb::value_error("rhs must be a 3D array with shape (K, N, M)");
            }
            require_c_contiguous(info_out, "info_out");
            if (info_out.ndim() != 1U) {
                throw nb::value_error("info_out must be a 1D int32 array with shape (K,)");
            }
            if (!is_int32(info_out.dtype())) {
                throw nb::value_error("info_out must have dtype int32");
            }
            const std::size_t k_u = matrices.shape(0);
            const std::size_t n_u = matrices.shape(1);
            const std::size_t cols_u = matrices.shape(2);
            if (n_u != cols_u) {
                throw nb::value_error("matrices slices must be square with shape (K, N, N)");
            }
            const std::size_t m_u = rhs.shape(2);
            if (rhs.shape(0) != k_u || rhs.shape(1) != n_u) {
                throw nb::value_error("rhs must have shape (K, N, M) matching matrices");
            }
            if (info_out.shape(0) != k_u) {
                throw nb::value_error("info_out length must match batch dimension K");
            }
            if (k_u > 0U && n_u > 0U) {
                const auto nn = static_cast<std::int64_t>(n_u * n_u);
                const auto n_i = static_cast<std::int64_t>(n_u);
                if (k_u > 1U && matrices.stride(0) != nn) {
                    throw nb::value_error("matrices must have batch stride N * N");
                }
                if (n_u > 1U && (matrices.stride(1) != 1 || matrices.stride(2) != n_i)) {
                    throw nb::value_error("Each slice of matrices must be ColMajor (stride (1, N))");
                }
                if (m_u > 0U) {
                    const auto nm = static_cast<std::int64_t>(n_u * m_u);
                    if (k_u > 1U && rhs.stride(0) != nm) {
                        throw nb::value_error("rhs must have batch stride N * M");
                    }
                    if (n_u > 1U && rhs.stride(1) != 1) {
                        throw nb::value_error("Each slice of rhs must be ColMajor (row stride 1)");
                    }
                    if (m_u > 1U && rhs.stride(2) != n_i) {
                        throw nb::value_error("Each slice of rhs must be ColMajor (column stride N)");
                    }
                }
            }
            const auto backend = backend_from_dlpack(matrices, "matrices");
            if (!tenuon::core::is_gpu_backend(backend)) {
                throw nb::value_error("dense_lu_batch_solve requires GPU arrays (CUDA or ROCm)");
            }
            if (backend_from_dlpack(rhs, "rhs") != backend ||
                backend_from_dlpack(info_out, "info_out") != backend) {
                throw nb::value_error("matrices, rhs, and info_out must reside on the same backend");
            }
            if (matrices.dtype() != rhs.dtype()) {
                throw nb::value_error("matrices and rhs must have the same dtype");
            }
            const auto k = tenuon::core::checked_index(k_u, "batch");
            const auto n = tenuon::core::checked_index(n_u, "n");
            const auto m = tenuon::core::checked_index(m_u, "nrhs");
            const auto& st = resolve_gpu_stream_for_py(
                stream_ptr, backend, "dense_lu_batch_solve");
            int* info_ptr = static_cast<int*>(info_out.data());

            if (is_float64(matrices.dtype())) {
                nb::gil_scoped_release release;
                tenuon::ops::dense_lu_batch_solve<double>(
                    k, n, m,
                    static_cast<double*>(matrices.data()),
                    static_cast<double*>(rhs.data()),
                    info_ptr, st, trans);
            } else if (is_float32(matrices.dtype())) {
                nb::gil_scoped_release release;
                tenuon::ops::dense_lu_batch_solve<float>(
                    k, n, m,
                    static_cast<float*>(matrices.data()),
                    static_cast<float*>(rhs.data()),
                    info_ptr, st, trans);
            } else {
                throw nb::value_error("dense_lu_batch_solve requires float64 or float32 arrays");
            }
        },
        nb::arg("matrices"),
        nb::arg("rhs"),
        nb::arg("info_out"),
        nb::arg("stream") = nullptr,
        nb::arg("trans") = false);

    m.def(
        "precompute_polygons_3d_corners",
        [](const nb::ndarray<nb::ro>& corners, const tenuon::core::Stream* stream, int num_threads) {
            require_c_contiguous(corners, "corners");
            tenuon::core::validate_num_threads(num_threads);
            if (corners.ndim() != 3U || corners.shape(1) != 4U || corners.shape(2) != 3U) {
                throw nb::value_error("corners must have shape (M, 4, 3)");
            }
            if (!is_float64(corners.dtype())) {
                throw nb::value_error(
                    "Planar Laplace geometry requires float64 corners (use out_dtype='float32' on matrix assembly for FP32 outputs)");
            }
            const auto backend = backend_from_dlpack(corners, "corners");
            const auto n_polys = tenuon::core::checked_index(corners.shape(0), "corners");

            nb::gil_scoped_release release;
            tenuon::core::Stream cpu_st(tenuon::core::Backend::Cpu);
            const tenuon::core::Stream& st = tenuon::core::is_gpu_backend(backend)
                ? resolve_gpu_stream_for_py(stream, backend, "precompute_polygons_3d")
                : cpu_st;

            tenuon::core::DeviceBuffer<tenuon::ops::Polygon3DElement<double>> buf(
                static_cast<std::size_t>(n_polys), st, backend);
            if (backend == tenuon::core::Backend::Cpu) {
                tenuon::ops::precompute_polygons_3d_from_corners_cpu<double>(
                    static_cast<const double*>(corners.data()), n_polys, buf.data(), num_threads);
            } else {
#if TENUON_GPU_ENABLED
                tenuon::ops::launch_precompute_polygons_3d_cuda(
                    static_cast<const double*>(corners.data()), n_polys, buf.data(), st);
#else
                throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
            }

            PyPolygon3DGeom geom;
            geom.storage = std::move(buf);
            geom.count = n_polys;
            geom.backend = backend;
            return geom;
        },
        nb::arg("corners"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "laplace_polygon_matrices_into",
        [](const nb::ndarray<nb::ro>& targets,
           const PyPolygon3DGeom& poly_geom,
           const std::string& plane_limit,
           double far_field_ratio,
           const std::string& far_field_mode,
           const std::optional<nb::ndarray<>>& out_double,
           const std::optional<nb::ndarray<>>& out_single,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3(targets, "targets");
            tenuon::core::validate_num_threads(num_threads);
            tenuon::ops::validate_far_field_ratio(far_field_ratio);
            if (!is_float64(targets.dtype())) {
                throw nb::value_error("Planar Laplace targets must have dtype float64");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            if (backend != poly_geom.backend) {
                throw nb::value_error("targets and poly_geom must reside on the same backend");
            }

            const nb::ndarray<>* d_ptr = nullptr;
            const nb::ndarray<>* s_ptr = nullptr;
            auto layout_d = tenuon::core::Layout::RowMajor;
            auto layout_s = tenuon::core::Layout::RowMajor;
            nb::dlpack::dtype out_dt{};
            bool has_out_dt = false;

            if (out_double.has_value()) {
                layout_d = require_2d_contiguous_layout(*out_double, "out_double");
                if (out_double->shape(0) != targets.shape(0) ||
                    out_double->shape(1) != static_cast<std::size_t>(poly_geom.count)) {
                    throw nb::value_error("out_double must have shape (N_t, N_p)");
                }
                if (backend_from_dlpack(*out_double, "out_double") != backend) {
                    throw nb::value_error("out_double must reside on the same backend as targets");
                }
                out_dt = out_double->dtype();
                has_out_dt = true;
                d_ptr = &(*out_double);
            }
            if (out_single.has_value()) {
                layout_s = require_2d_contiguous_layout(*out_single, "out_single");
                if (out_single->shape(0) != targets.shape(0) ||
                    out_single->shape(1) != static_cast<std::size_t>(poly_geom.count)) {
                    throw nb::value_error("out_single must have shape (N_t, N_p)");
                }
                if (backend_from_dlpack(*out_single, "out_single") != backend) {
                    throw nb::value_error("out_single must reside on the same backend as targets");
                }
                if (has_out_dt && out_single->dtype() != out_dt) {
                    throw nb::value_error("out_double and out_single must have the same dtype");
                }
                out_dt = out_single->dtype();
                has_out_dt = true;
                s_ptr = &(*out_single);
            }
            if (!has_out_dt) {
                throw nb::value_error("At least one of out_double or out_single must be provided");
            }
            if (d_ptr != nullptr && s_ptr != nullptr && layout_d != layout_s) {
                throw nb::value_error("out_double and out_single must share the same memory layout");
            }

            const auto pl = parse_plane_limit(plane_limit);
            const auto fm = parse_far_field_mode(far_field_mode);

            nb::gil_scoped_release release;
            if (is_float64(out_dt)) {
                dispatch_laplace_matrices_impl<double>(
                    targets, poly_geom, pl, far_field_ratio, fm, d_ptr, layout_d, s_ptr, layout_s,
                    stream, num_threads);
            } else if (is_float32(out_dt)) {
                dispatch_laplace_matrices_impl<float>(
                    targets, poly_geom, pl, far_field_ratio, fm, d_ptr, layout_d, s_ptr, layout_s,
                    stream, num_threads);
            } else {
                throw std::invalid_argument("Matrix outputs must have dtype float64 or float32");
            }
        },
        nb::arg("targets"),
        nb::arg("poly_geom"),
        nb::arg("plane_limit") = "minus_normal",
        nb::arg("far_field_ratio") = 5.0,
        nb::arg("far_field_mode") = "quadrupole",
        nb::arg("out_double") = nb::none(),
        nb::arg("out_single") = nb::none(),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "laplace_polygon_eval_into",
        [](const nb::ndarray<nb::ro>& targets,
           const PyPolygon3DGeom& poly_geom,
           const std::optional<nb::ndarray<nb::ro>>& single_density,
           const std::optional<nb::ndarray<nb::ro>>& double_density,
           double reg_radius,
           const std::string& plane_limit,
           double far_field_ratio,
           const std::string& far_field_mode,
           const std::optional<nb::ndarray<>>& out_phi,
           const std::optional<nb::ndarray<>>& out_grad,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3(targets, "targets");
            tenuon::core::validate_num_threads(num_threads);
            tenuon::ops::validate_far_field_ratio(far_field_ratio);
            if (!is_float64(targets.dtype())) {
                throw nb::value_error("Planar Laplace evaluation requires float64 arrays");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            if (backend != poly_geom.backend) {
                throw nb::value_error("targets and poly_geom must reside on the same backend");
            }

            const nb::ndarray<nb::ro>* sd_ptr = nullptr;
            const nb::ndarray<nb::ro>* dd_ptr = nullptr;
            if (single_density.has_value()) {
                require_c_contiguous(*single_density, "single_density");
                if (single_density->ndim() != 1U ||
                    single_density->shape(0) != static_cast<std::size_t>(poly_geom.count)) {
                    throw nb::value_error("single_density must have shape (N_p,)");
                }
                if (backend_from_dlpack(*single_density, "single_density") != backend ||
                    !is_float64(single_density->dtype())) {
                    throw nb::value_error("single_density must be float64 on the same backend");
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
                    !is_float64(double_density->dtype())) {
                    throw nb::value_error("double_density must be float64 on the same backend");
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
                if (backend_from_dlpack(*out_phi, "out_phi") != backend || !is_float64(out_phi->dtype())) {
                    throw nb::value_error("out_phi must be float64 on the same backend");
                }
                phi_ptr = &(*out_phi);
            }
            if (out_grad.has_value()) {
                require_vec3(*out_grad, "out_grad");
                if (out_grad->shape(0) != targets.shape(0)) {
                    throw nb::value_error("out_grad must have shape (N_t, 3)");
                }
                if (backend_from_dlpack(*out_grad, "out_grad") != backend || !is_float64(out_grad->dtype())) {
                    throw nb::value_error("out_grad must be float64 on the same backend");
                }
                grad_ptr = &(*out_grad);
            }
            if (phi_ptr == nullptr && grad_ptr == nullptr) {
                throw nb::value_error("At least one of out_phi or out_grad must be provided");
            }

            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            const auto pl = parse_plane_limit(plane_limit);
            const auto fm = parse_far_field_mode(far_field_mode);

            tenuon::core::ConstVec3AoS<double> t_view{static_cast<const double*>(targets.data()), nt};
            tenuon::ops::WeightedPolygon3DView<double> p_view{
                poly_geom.storage.data(),
                sd_ptr != nullptr ? static_cast<const double*>(sd_ptr->data()) : nullptr,
                dd_ptr != nullptr ? static_cast<const double*>(dd_ptr->data()) : nullptr,
                poly_geom.count,
            };
            tenuon::ops::PotentialAndGradOutputView<double> o_view{
                phi_ptr != nullptr ? static_cast<double*>(phi_ptr->data()) : nullptr,
                grad_ptr != nullptr ? static_cast<double*>(grad_ptr->data()) : nullptr,
                nt,
            };

            nb::gil_scoped_release release;
            if (backend == tenuon::core::Backend::Cpu) {
                tenuon::ops::launch_laplace_polygon_eval_cpu(
                    t_view, p_view, reg_radius, pl, far_field_ratio, fm, o_view, num_threads);
            } else {
#if TENUON_GPU_ENABLED
                const auto& st = resolve_gpu_stream_for_py(stream, backend, "laplace_polygon_eval");
                tenuon::ops::launch_laplace_polygon_eval_cuda(
                    t_view, p_view, reg_radius, pl, far_field_ratio, fm, o_view, st);
#else
                (void)stream;
                throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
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
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "laplace_polygon_single_matvec_into",
        [](const nb::ndarray<nb::ro>& targets,
           const PyPolygon3DGeom& poly_geom,
           const nb::ndarray<nb::ro>& sigma,
           const std::string& plane_limit,
           double far_field_ratio,
           const std::string& far_field_mode,
           const nb::ndarray<>& out,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3(targets, "targets");
            require_c_contiguous(sigma, "sigma");
            require_c_contiguous(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            tenuon::ops::validate_far_field_ratio(far_field_ratio);
            if (!is_float64(targets.dtype()) || !is_float64(sigma.dtype()) || !is_float64(out.dtype())) {
                throw nb::value_error("laplace_polygon_single_matvec requires float64 arrays");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            if (backend != poly_geom.backend ||
                backend_from_dlpack(sigma, "sigma") != backend ||
                backend_from_dlpack(out, "out") != backend) {
                throw nb::value_error("targets, poly_geom, sigma, and out must share the same backend");
            }
            if (sigma.ndim() != 2U || sigma.shape(0) != static_cast<std::size_t>(poly_geom.count)) {
                throw nb::value_error("sigma must have shape (N_p, K)");
            }
            if (out.ndim() != 2U || out.shape(0) != targets.shape(0) || out.shape(1) != sigma.shape(1)) {
                throw nb::value_error("out must have shape (N_t, K)");
            }

            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            const auto n_cols = tenuon::core::checked_index(sigma.shape(1), "sigma.cols");
            const auto pl = parse_plane_limit(plane_limit);
            const auto fm = parse_far_field_mode(far_field_mode);

            tenuon::core::ConstVec3AoS<double> t_view{static_cast<const double*>(targets.data()), nt};
            tenuon::ops::Polygon3DView<double> p_view{poly_geom.storage.data(), poly_geom.count};

            nb::gil_scoped_release release;
            if (backend == tenuon::core::Backend::Cpu) {
                tenuon::ops::launch_laplace_polygon_single_matvec_cpu(
                    t_view, p_view, static_cast<const double*>(sigma.data()), n_cols,
                    pl, far_field_ratio, fm, static_cast<double*>(out.data()), num_threads);
            } else {
#if TENUON_GPU_ENABLED
                const auto& st = resolve_gpu_stream_for_py(stream, backend, "laplace_polygon_single_matvec");
                tenuon::ops::launch_laplace_polygon_single_matvec_cuda(
                    t_view, p_view, static_cast<const double*>(sigma.data()), n_cols,
                    pl, far_field_ratio, fm, static_cast<double*>(out.data()), st);
#else
                (void)stream;
                throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
            }
        },
        nb::arg("targets"),
        nb::arg("poly_geom"),
        nb::arg("sigma"),
        nb::arg("plane_limit") = "minus_normal",
        nb::arg("far_field_ratio") = 5.0,
        nb::arg("far_field_mode") = "quadrupole",
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "laplace_polygon_double_matvec_into",
        [](const nb::ndarray<nb::ro>& targets,
           const PyPolygon3DGeom& poly_geom,
           const nb::ndarray<nb::ro>& double_density,
           const std::string& plane_limit,
           double far_field_ratio,
           const std::string& far_field_mode,
           const nb::ndarray<>& out,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3(targets, "targets");
            require_c_contiguous(double_density, "double_density");
            require_c_contiguous(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            tenuon::ops::validate_far_field_ratio(far_field_ratio);
            if (!is_float64(targets.dtype()) || !is_float64(double_density.dtype()) ||
                !is_float64(out.dtype())) {
                throw nb::value_error("laplace_polygon_double_matvec requires float64 arrays");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            if (backend != poly_geom.backend ||
                backend_from_dlpack(double_density, "double_density") != backend ||
                backend_from_dlpack(out, "out") != backend) {
                throw nb::value_error(
                    "targets, poly_geom, double_density, and out must share the same backend");
            }
            if (double_density.ndim() != 2U ||
                double_density.shape(0) != static_cast<std::size_t>(poly_geom.count)) {
                throw nb::value_error("double_density must have shape (N_p, K)");
            }
            if (out.ndim() != 2U || out.shape(0) != targets.shape(0) ||
                out.shape(1) != double_density.shape(1)) {
                throw nb::value_error("out must have shape (N_t, K)");
            }

            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            const auto n_cols = tenuon::core::checked_index(double_density.shape(1), "double_density.cols");
            const auto pl = parse_plane_limit(plane_limit);
            const auto fm = parse_far_field_mode(far_field_mode);

            tenuon::core::ConstVec3AoS<double> t_view{static_cast<const double*>(targets.data()), nt};
            tenuon::ops::Polygon3DView<double> p_view{poly_geom.storage.data(), poly_geom.count};

            nb::gil_scoped_release release;
            if (backend == tenuon::core::Backend::Cpu) {
                tenuon::ops::launch_laplace_polygon_double_matvec_cpu(
                    t_view, p_view, static_cast<const double*>(double_density.data()), n_cols,
                    pl, far_field_ratio, fm, static_cast<double*>(out.data()), num_threads);
            } else {
#if TENUON_GPU_ENABLED
                const auto& st =
                    resolve_gpu_stream_for_py(stream, backend, "laplace_polygon_double_matvec");
                tenuon::ops::launch_laplace_polygon_double_matvec_cuda(
                    t_view, p_view, static_cast<const double*>(double_density.data()), n_cols,
                    pl, far_field_ratio, fm, static_cast<double*>(out.data()), st);
#else
                (void)stream;
                throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
            }
        },
        nb::arg("targets"),
        nb::arg("poly_geom"),
        nb::arg("double_density"),
        nb::arg("plane_limit") = "minus_normal",
        nb::arg("far_field_ratio") = 5.0,
        nb::arg("far_field_mode") = "quadrupole",
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "laplace_polygon_pair_matvec_into",
        [](const nb::ndarray<nb::ro>& targets,
           const PyPolygon3DGeom& poly_geom_a,
           const PyPolygon3DGeom* poly_geom_b,
           double pair_scale,
           const nb::ndarray<nb::ro>& double_density,
           const std::string& plane_limit,
           double far_field_ratio,
           const std::string& far_field_mode,
           const nb::ndarray<>& out,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3(targets, "targets");
            require_c_contiguous(double_density, "double_density");
            require_c_contiguous(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            tenuon::ops::validate_far_field_ratio(far_field_ratio);
            if (!is_float64(targets.dtype()) || !is_float64(double_density.dtype()) ||
                !is_float64(out.dtype())) {
                throw nb::value_error("laplace_polygon_pair_matvec requires float64 arrays");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            if (backend != poly_geom_a.backend ||
                backend_from_dlpack(double_density, "double_density") != backend ||
                backend_from_dlpack(out, "out") != backend) {
                throw nb::value_error(
                    "targets, poly_geom_a, double_density, and out must share the same backend");
            }
            if (poly_geom_b != nullptr) {
                if (poly_geom_b->backend != backend) {
                    throw nb::value_error("poly_geom_b must reside on the same backend as targets");
                }
                if (poly_geom_b->count != poly_geom_a.count) {
                    throw nb::value_error("poly_geom_b count must match poly_geom_a count");
                }
            }
            if (double_density.ndim() != 2U ||
                double_density.shape(0) != static_cast<std::size_t>(poly_geom_a.count)) {
                throw nb::value_error("double_density must have shape (N_p, K)");
            }
            if (out.ndim() != 2U || out.shape(0) != targets.shape(0) ||
                out.shape(1) != double_density.shape(1)) {
                throw nb::value_error("out must have shape (N_t, K)");
            }

            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            const auto n_cols = tenuon::core::checked_index(double_density.shape(1), "double_density.cols");
            const auto pl = parse_plane_limit(plane_limit);
            const auto fm = parse_far_field_mode(far_field_mode);

            tenuon::core::ConstVec3AoS<double> t_view{static_cast<const double*>(targets.data()), nt};
            tenuon::ops::Polygon3DView<double> pa_view{poly_geom_a.storage.data(), poly_geom_a.count};
            tenuon::ops::Polygon3DView<double> pb_view{};
            if (poly_geom_b != nullptr) {
                pb_view = {poly_geom_b->storage.data(), poly_geom_b->count};
            }

            nb::gil_scoped_release release;
            if (backend == tenuon::core::Backend::Cpu) {
                tenuon::ops::launch_laplace_polygon_pair_matvec_cpu(
                    t_view, pa_view, pb_view, pair_scale,
                    static_cast<const double*>(double_density.data()), n_cols,
                    pl, far_field_ratio, fm, static_cast<double*>(out.data()), num_threads);
            } else {
#if TENUON_GPU_ENABLED
                const auto& st =
                    resolve_gpu_stream_for_py(stream, backend, "laplace_polygon_pair_matvec");
                tenuon::ops::launch_laplace_polygon_pair_matvec_cuda(
                    t_view, pa_view, pb_view, pair_scale,
                    static_cast<const double*>(double_density.data()), n_cols,
                    pl, far_field_ratio, fm, static_cast<double*>(out.data()), st);
#else
                (void)stream;
                throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
            }
        },
        nb::arg("targets"),
        nb::arg("poly_geom_a"),
        nb::arg("poly_geom_b") = nullptr,
        nb::arg("pair_scale") = 1.0,
        nb::arg("double_density"),
        nb::arg("plane_limit") = "minus_normal",
        nb::arg("far_field_ratio") = 5.0,
        nb::arg("far_field_mode") = "quadrupole",
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "laplace_polygon_pair_system_into",
        [](const nb::ndarray<nb::ro>& targets,
           const PyPolygon3DGeom& poly_geom_a,
           const PyPolygon3DGeom* poly_geom_b,
           double pair_scale,
           const std::optional<nb::ndarray<nb::ro>>& sigma,
           const std::string& plane_limit,
           double far_field_ratio,
           const std::string& far_field_mode,
           const std::optional<nb::ndarray<>>& out_double,
           const std::optional<nb::ndarray<>>& out_rhs,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3(targets, "targets");
            tenuon::core::validate_num_threads(num_threads);
            tenuon::ops::validate_far_field_ratio(far_field_ratio);
            if (!is_float64(targets.dtype())) {
                throw nb::value_error("Planar Laplace targets must have dtype float64");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            if (backend != poly_geom_a.backend) {
                throw nb::value_error("targets and poly_geom_a must reside on the same backend");
            }
            if (poly_geom_b != nullptr) {
                if (poly_geom_b->backend != backend) {
                    throw nb::value_error("poly_geom_b must reside on the same backend as targets");
                }
                if (poly_geom_b->count != poly_geom_a.count) {
                    throw nb::value_error("poly_geom_b count must match poly_geom_a count");
                }
            }

            const nb::ndarray<>* d_ptr = nullptr;
            auto layout_d = tenuon::core::Layout::RowMajor;
            nb::dlpack::dtype out_dt{};
            bool has_double = false;
            if (out_double.has_value()) {
                layout_d = require_2d_contiguous_layout(*out_double, "out_double");
                if (out_double->shape(0) != targets.shape(0) ||
                    out_double->shape(1) != static_cast<std::size_t>(poly_geom_a.count)) {
                    throw nb::value_error("out_double must have shape (N_t, N_p)");
                }
                if (backend_from_dlpack(*out_double, "out_double") != backend) {
                    throw nb::value_error("out_double must reside on the same backend as targets");
                }
                out_dt = out_double->dtype();
                if (!is_float64(out_dt) && !is_float32(out_dt)) {
                    throw nb::value_error("out_double must have dtype float64 or float32");
                }
                d_ptr = &(*out_double);
                has_double = true;
            }

            const nb::ndarray<nb::ro>* sig_ptr = nullptr;
            const nb::ndarray<>* rhs_ptr = nullptr;
            tenuon::core::Index n_cols = 0;
            if (out_rhs.has_value()) {
                if (!sigma.has_value()) {
                    throw nb::value_error("sigma must be provided when out_rhs is requested");
                }
                require_c_contiguous(*sigma, "sigma");
                require_c_contiguous(*out_rhs, "out_rhs");
                if (!is_float64(sigma->dtype()) || !is_float64(out_rhs->dtype())) {
                    throw nb::value_error("sigma and out_rhs must have dtype float64");
                }
                if (backend_from_dlpack(*sigma, "sigma") != backend ||
                    backend_from_dlpack(*out_rhs, "out_rhs") != backend) {
                    throw nb::value_error("sigma and out_rhs must reside on the same backend as targets");
                }
                if (sigma->ndim() != 2U ||
                    sigma->shape(0) != static_cast<std::size_t>(poly_geom_a.count)) {
                    throw nb::value_error("sigma must have shape (N_p, K)");
                }
                if (out_rhs->ndim() != 2U ||
                    out_rhs->shape(0) != targets.shape(0) ||
                    out_rhs->shape(1) != sigma->shape(1)) {
                    throw nb::value_error("out_rhs must have shape (N_t, K)");
                }
                n_cols = tenuon::core::checked_index(sigma->shape(1), "sigma.cols");
                sig_ptr = &(*sigma);
                rhs_ptr = &(*out_rhs);
            }

            if (d_ptr == nullptr && rhs_ptr == nullptr) {
                throw nb::value_error("At least one of out_double or out_rhs must be provided");
            }

            const auto pl = parse_plane_limit(plane_limit);
            const auto fm = parse_far_field_mode(far_field_mode);

            nb::gil_scoped_release release;
            if (!has_double || is_float64(out_dt)) {
                dispatch_laplace_pair_system_impl<double>(
                    targets, poly_geom_a, poly_geom_b, pair_scale, sig_ptr, n_cols,
                    pl, far_field_ratio, fm, d_ptr, layout_d, rhs_ptr, stream, num_threads);
            } else {
                dispatch_laplace_pair_system_impl<float>(
                    targets, poly_geom_a, poly_geom_b, pair_scale, sig_ptr, n_cols,
                    pl, far_field_ratio, fm, d_ptr, layout_d, rhs_ptr, stream, num_threads);
            }
        },
        nb::arg("targets"),
        nb::arg("poly_geom_a"),
        nb::arg("poly_geom_b") = nullptr,
        nb::arg("pair_scale") = 1.0,
        nb::arg("sigma") = nb::none(),
        nb::arg("plane_limit") = "minus_normal",
        nb::arg("far_field_ratio") = 5.0,
        nb::arg("far_field_mode") = "quadrupole",
        nb::arg("out_double") = nb::none(),
        nb::arg("out_rhs") = nb::none(),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "laplace_polygon_double_sets_into",
        [](const nb::ndarray<nb::ro>& targets,
           nb::sequence geoms,
           std::optional<nb::ndarray<nb::ro>> weights,
           const std::string& plane_limit,
           double far_field_ratio,
           const std::string& far_field_mode,
           const nb::ndarray<>& out_double,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_c_contiguous(targets, "targets");
            const auto layout_d = require_2d_contiguous_layout(out_double, "out_double");
            if (!is_float64(targets.dtype())) {
                throw nb::value_error("targets must have dtype float64");
            }
            const auto out_dt = out_double.dtype();
            if (!is_float64(out_dt) && !is_float32(out_dt)) {
                throw nb::value_error("out_double must have dtype float64 or float32");
            }
            if (targets.ndim() != 2U || targets.shape(1) != 3U) {
                throw nb::value_error("targets must have shape (N_t, 3)");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            if (backend_from_dlpack(out_double, "out_double") != backend) {
                throw nb::value_error("out_double must reside on the same backend as targets");
            }
            const std::size_t n_sets_sz = nb::len(geoms);
            if (n_sets_sz == 0U) {
                throw nb::value_error("geoms sequence must contain at least one Polygon3DGeom");
            }
            std::vector<tenuon::ops::Polygon3DView<double>> views;
            views.reserve(n_sets_sz);
            tenuon::core::Index np = -1;
            for (nb::handle item : geoms) {
                const auto* g = nb::cast<const PyPolygon3DGeom*>(item);
                if (g == nullptr) {
                    throw nb::value_error("geoms entries must be Polygon3DGeom instances");
                }
                if (g->backend != backend) {
                    throw nb::value_error("All Polygon3DGeom sets must reside on the same backend as targets");
                }
                if (np < 0) {
                    np = g->count;
                } else if (g->count != np) {
                    throw nb::value_error("All Polygon3DGeom sets must have the same polygon count");
                }
                views.push_back({g->storage.data(), g->count});
            }
            if (out_double.shape(0) != targets.shape(0) ||
                out_double.shape(1) != static_cast<std::size_t>(np)) {
                throw nb::value_error("out_double must have shape (N_t, N_p)");
            }
            const double* w_ptr = nullptr;
            if (weights.has_value()) {
                require_c_contiguous(*weights, "weights");
                if (!is_float64(weights->dtype())) {
                    throw nb::value_error("weights must have dtype float64");
                }
                if (weights->ndim() != 1U || weights->shape(0) != n_sets_sz) {
                    throw nb::value_error("weights must have shape (len(geoms),)");
                }
                if (backend_from_dlpack(*weights, "weights") != tenuon::core::Backend::Cpu) {
                    throw nb::value_error("weights must reside on CPU");
                }
                w_ptr = static_cast<const double*>(weights->data());
            }

            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets.rows");
            const tenuon::core::ConstVec3AoS<double> tgt_view{
                static_cast<const double*>(targets.data()), nt};
            const auto pl = parse_plane_limit(plane_limit);
            const auto fm = parse_far_field_mode(far_field_mode);
            const auto n_sets = tenuon::core::checked_index(n_sets_sz, "n_sets");

            nb::gil_scoped_release release;
            auto run_typed = [&](auto type_tag) {
                using OutReal = typename decltype(type_tag)::type;
                auto out_view = tenuon::core::MatrixView<OutReal>::make(
                    static_cast<OutReal*>(out_double.data()), nt, np, layout_d);
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_laplace_polygon_double_sets_cpu<OutReal>(
                        tgt_view, views.data(), w_ptr, n_sets, pl, far_field_ratio, fm,
                        out_view, num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(stream, backend, "laplace_polygon_double_sets");
                    tenuon::ops::launch_laplace_polygon_double_sets_cuda<OutReal>(
                        tgt_view, views.data(), w_ptr, n_sets, pl, far_field_ratio, fm,
                        out_view, st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build.");
#endif
                }
            };
            if (is_float64(out_dt)) {
                run_typed(std::type_identity<double>{});
            } else {
                run_typed(std::type_identity<float>{});
            }
        },
        nb::arg("targets"),
        nb::arg("geoms"),
        nb::arg("weights") = nb::none(),
        nb::arg("plane_limit") = "minus_normal",
        nb::arg("far_field_ratio") = 5.0,
        nb::arg("far_field_mode") = "quadrupole",
        nb::arg("out_double"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "laplace_polygon_velocity_single_into",
        [](const nb::ndarray<nb::ro>& targets,
           const PyPolygon3DGeom& poly_geom,
           const std::string& plane_limit,
           double far_field_ratio,
           const std::string& far_field_mode,
           const nb::ndarray<>& out,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_c_contiguous(targets, "targets");
            require_c_contiguous(out, "out");
            if (!is_float64(targets.dtype())) {
                throw nb::value_error("targets must have dtype float64");
            }
            const auto out_dt = out.dtype();
            if (!is_float64(out_dt) && !is_float32(out_dt)) {
                throw nb::value_error("out must have dtype float64 or float32");
            }
            if (targets.ndim() != 2U || targets.shape(1) != 3U) {
                throw nb::value_error("targets must have shape (N_t, 3)");
            }
            if (out.ndim() != 3U ||
                out.shape(0) != targets.shape(0) ||
                out.shape(1) != static_cast<std::size_t>(poly_geom.count) ||
                out.shape(2) != 3U) {
                throw nb::value_error("out must have shape (N_t, N_p, 3)");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            if (backend != poly_geom.backend || backend_from_dlpack(out, "out") != backend) {
                throw nb::value_error("targets, poly_geom, and out must reside on the same backend");
            }
            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets.rows");
            const tenuon::core::ConstVec3AoS<double> tgt_view{
                static_cast<const double*>(targets.data()), nt};
            const tenuon::ops::Polygon3DView<double> poly_view{
                poly_geom.storage.data(), poly_geom.count};
            const auto pl = parse_plane_limit(plane_limit);
            const auto fm = parse_far_field_mode(far_field_mode);

            nb::gil_scoped_release release;
            auto run_typed = [&](auto type_tag) {
                using OutReal = typename decltype(type_tag)::type;
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_laplace_polygon_velocity_single_cpu<OutReal>(
                        tgt_view, poly_view, pl, far_field_ratio, fm,
                        static_cast<OutReal*>(out.data()), num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(stream, backend, "laplace_polygon_velocity_single");
                    tenuon::ops::launch_laplace_polygon_velocity_single_cuda<OutReal>(
                        tgt_view, poly_view, pl, far_field_ratio, fm,
                        static_cast<OutReal*>(out.data()), st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build.");
#endif
                }
            };
            if (is_float64(out_dt)) {
                run_typed(std::type_identity<double>{});
            } else {
                run_typed(std::type_identity<float>{});
            }
        },
        nb::arg("targets"),
        nb::arg("poly_geom"),
        nb::arg("plane_limit") = "minus_normal",
        nb::arg("far_field_ratio") = 5.0,
        nb::arg("far_field_mode") = "quadrupole",
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "laplace_polygon_velocity_double_into",
        [](const nb::ndarray<nb::ro>& targets,
           const PyPolygon3DGeom& poly_geom,
           double reg_radius,
           double far_field_ratio,
           const std::string& far_field_mode,
           const nb::ndarray<>& out,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_c_contiguous(targets, "targets");
            require_c_contiguous(out, "out");
            if (!is_float64(targets.dtype())) {
                throw nb::value_error("targets must have dtype float64");
            }
            const auto out_dt = out.dtype();
            if (!is_float64(out_dt) && !is_float32(out_dt)) {
                throw nb::value_error("out must have dtype float64 or float32");
            }
            if (targets.ndim() != 2U || targets.shape(1) != 3U) {
                throw nb::value_error("targets must have shape (N_t, 3)");
            }
            if (out.ndim() != 3U ||
                out.shape(0) != targets.shape(0) ||
                out.shape(1) != static_cast<std::size_t>(poly_geom.count) ||
                out.shape(2) != 3U) {
                throw nb::value_error("out must have shape (N_t, N_p, 3)");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            if (backend != poly_geom.backend || backend_from_dlpack(out, "out") != backend) {
                throw nb::value_error("targets, poly_geom, and out must reside on the same backend");
            }
            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets.rows");
            const tenuon::core::ConstVec3AoS<double> tgt_view{
                static_cast<const double*>(targets.data()), nt};
            const tenuon::ops::Polygon3DView<double> poly_view{
                poly_geom.storage.data(), poly_geom.count};
            const auto fm = parse_far_field_mode(far_field_mode);

            nb::gil_scoped_release release;
            auto run_typed = [&](auto type_tag) {
                using OutReal = typename decltype(type_tag)::type;
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_laplace_polygon_velocity_double_cpu<OutReal>(
                        tgt_view, poly_view, reg_radius, far_field_ratio, fm,
                        static_cast<OutReal*>(out.data()), num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(stream, backend, "laplace_polygon_velocity_double");
                    tenuon::ops::launch_laplace_polygon_velocity_double_cuda<OutReal>(
                        tgt_view, poly_view, reg_radius, far_field_ratio, fm,
                        static_cast<OutReal*>(out.data()), st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build.");
#endif
                }
            };
            if (is_float64(out_dt)) {
                run_typed(std::type_identity<double>{});
            } else {
                run_typed(std::type_identity<float>{});
            }
        },
        nb::arg("targets"),
        nb::arg("poly_geom"),
        nb::arg("reg_radius") = 0.0,
        nb::arg("far_field_ratio") = 5.0,
        nb::arg("far_field_mode") = "quadrupole",
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "matrix_copy_layout_into",
        [](const nb::ndarray<nb::ro>& a,
           const nb::ndarray<>& out,
           const tenuon::core::Stream* stream,
           int num_threads) {
            const auto la = require_2d_contiguous_layout(a, "a");
            const auto lo = require_2d_contiguous_layout(out, "out");
            if (a.shape(0) != out.shape(0) || a.shape(1) != out.shape(1)) {
                throw nb::value_error("out shape must match a shape");
            }
            const auto dt = a.dtype();
            if ((!is_float64(dt) && !is_float32(dt)) ||
                out.dtype().code != dt.code || out.dtype().bits != dt.bits) {
                throw nb::value_error("a and out must share dtype float64 or float32");
            }
            const auto backend = backend_from_dlpack(a, "a");
            if (backend_from_dlpack(out, "out") != backend) {
                throw nb::value_error("a and out must reside on the same backend");
            }
            const auto rows = tenuon::core::checked_index(a.shape(0), "a.rows");
            const auto cols = tenuon::core::checked_index(a.shape(1), "a.cols");

            nb::gil_scoped_release release;
            auto run_typed = [&](auto type_tag) {
                using Real = typename decltype(type_tag)::type;
                const auto src = tenuon::core::MatrixView<const Real>::make(
                    static_cast<const Real*>(a.data()), rows, cols, la);
                const auto dst = tenuon::core::MatrixView<Real>::make(
                    static_cast<Real*>(out.data()), rows, cols, lo);
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_matrix_copy_layout_cpu<Real>(src, dst, num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(stream, backend, "matrix_copy_layout");
                    tenuon::ops::launch_matrix_copy_layout_cuda<Real>(src, dst, st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build.");
#endif
                }
            };
            if (is_float64(dt)) {
                run_typed(std::type_identity<double>{});
            } else {
                run_typed(std::type_identity<float>{});
            }
        },
        nb::arg("a"),
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "matrix_add_layout_into",
        [](const nb::ndarray<nb::ro>& a,
           const nb::ndarray<nb::ro>& b,
           const nb::ndarray<>& out,
           const tenuon::core::Stream* stream,
           int num_threads) {
            const auto la = require_2d_contiguous_layout(a, "a");
            const auto lb = require_2d_contiguous_layout(b, "b");
            const auto lo = require_2d_contiguous_layout(out, "out");
            if (a.shape(0) != b.shape(0) || a.shape(1) != b.shape(1) ||
                a.shape(0) != out.shape(0) || a.shape(1) != out.shape(1)) {
                throw nb::value_error("a, b, and out must have the same 2D shape");
            }
            const auto dt = a.dtype();
            if ((!is_float64(dt) && !is_float32(dt)) ||
                b.dtype().code != dt.code || b.dtype().bits != dt.bits ||
                out.dtype().code != dt.code || out.dtype().bits != dt.bits) {
                throw nb::value_error("a, b, and out must share dtype float64 or float32");
            }
            const auto backend = backend_from_dlpack(a, "a");
            if (backend_from_dlpack(b, "b") != backend ||
                backend_from_dlpack(out, "out") != backend) {
                throw nb::value_error("a, b, and out must reside on the same backend");
            }
            const auto rows = tenuon::core::checked_index(a.shape(0), "a.rows");
            const auto cols = tenuon::core::checked_index(a.shape(1), "a.cols");

            nb::gil_scoped_release release;
            auto run_typed = [&](auto type_tag) {
                using Real = typename decltype(type_tag)::type;
                const auto va = tenuon::core::MatrixView<const Real>::make(
                    static_cast<const Real*>(a.data()), rows, cols, la);
                const auto vb = tenuon::core::MatrixView<const Real>::make(
                    static_cast<const Real*>(b.data()), rows, cols, lb);
                const auto dst = tenuon::core::MatrixView<Real>::make(
                    static_cast<Real*>(out.data()), rows, cols, lo);
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_matrix_add_layout_cpu<Real>(va, vb, dst, num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(stream, backend, "matrix_add_layout");
                    tenuon::ops::launch_matrix_add_layout_cuda<Real>(va, vb, dst, st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build.");
#endif
                }
            };
            if (is_float64(dt)) {
                run_typed(std::type_identity<double>{});
            } else {
                run_typed(std::type_identity<float>{});
            }
        },
        nb::arg("a"),
        nb::arg("b"),
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);
}

}  // namespace tenuon::py
