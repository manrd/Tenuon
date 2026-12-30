// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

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
    if (name == "auto" || name == "compensated") {
        return tenuon::ops::AccumulateMode::Auto;
    }
    if (name == "float64") {
        return tenuon::ops::AccumulateMode::Float64;
    }
    throw nb::value_error(
        ("Unknown accumulate mode '" + name + "'; expected 'auto', 'compensated', or 'float64'").c_str());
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
#if TENUON_GPU_ENABLED
        const auto& st = resolve_gpu_stream_for_py(stream_ptr, backend, "biot_savart_segment_eval");
        tenuon::ops::launch_biot_savart_segment_eval_cuda<Real>(t_view, s_view, o_view, reg, st, acc_mode);
#else
        (void)stream_ptr;
        throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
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
#if TENUON_GPU_ENABLED
        const auto& st = resolve_gpu_stream_for_py(stream_ptr, backend, "biot_savart_segment_matrix");
        tenuon::ops::launch_biot_savart_segment_matrix_cuda<Real>(t_view, s_view, m_view, reg, st);
#else
        (void)stream_ptr;
        throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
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
#if TENUON_GPU_ENABLED
        const auto& st = resolve_gpu_stream_for_py(stream_ptr, backend, "biot_savart_ray_eval");
        tenuon::ops::launch_biot_savart_ray_eval_cuda<Real>(t_view, s_view, o_view, reg, st, acc_mode);
#else
        (void)stream_ptr;
        throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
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
#if TENUON_GPU_ENABLED
        const auto& st = resolve_gpu_stream_for_py(stream_ptr, backend, "biot_savart_ray_matrix");
        tenuon::ops::launch_biot_savart_ray_matrix_cuda<Real>(t_view, s_view, m_view, reg, st);
#else
        (void)stream_ptr;
        throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
    }
}

template <typename... Args>
void require_polyline_vertices(const nb::ndarray<Args...>& arr, const char* name) {
    require_c_contiguous(arr, name);
    if (arr.ndim() != 3U || arr.shape(2) != 3U) {
        throw nb::value_error((std::string(name) + " must have shape (N_s, n_verts, 3)").c_str());
    }
}

template <typename Real>
void dispatch_2d_proj_impl(
    const nb::ndarray<nb::ro>& targets,
    const nb::ndarray<nb::ro>& normals,
    const nb::ndarray<nb::ro>& sources,
    const nb::ndarray<nb::ro>& strength,
    const nb::ndarray<nb::ro>* rc2_arr,
    double rc2_scalar,
    std::tuple<double, double, double> axis_t,
    const nb::ndarray<nb::ro>* src_group,
    const nb::ndarray<nb::ro>* target_group,
    const nb::ndarray<nb::ro>* target_rc2,
    bool use_cross_group,
    const nb::ndarray<>& out,
    tenuon::ops::AccumulateMode acc_mode,
    tenuon::core::Backend backend,
    const tenuon::core::Stream* stream_ptr,
    int num_threads) {
    const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
    const auto ns = tenuon::core::checked_index(sources.shape(0), "sources");
    tenuon::ops::OrientedTargetView<Real> t_view{
        static_cast<const Real*>(targets.data()),
        static_cast<const Real*>(normals.data()),
        nt,
    };
    tenuon::ops::Line2DSourceView<Real> s_view{
        static_cast<const Real*>(sources.data()),
        static_cast<const Real*>(strength.data()),
        rc2_arr != nullptr ? static_cast<const Real*>(rc2_arr->data()) : nullptr,
        static_cast<Real>(rc2_scalar),
        (src_group != nullptr && is_int32(src_group->dtype()))
            ? static_cast<const std::int32_t*>(src_group->data())
            : nullptr,
        ns,
        (src_group != nullptr && is_int64(src_group->dtype()))
            ? static_cast<const std::int64_t*>(src_group->data())
            : nullptr,
    };
    tenuon::core::Vec3<Real> axis{
        static_cast<Real>(std::get<0>(axis_t)),
        static_cast<Real>(std::get<1>(axis_t)),
        static_cast<Real>(std::get<2>(axis_t)),
    };
    tenuon::ops::TargetCoreView<Real> tc_view{
        (target_group != nullptr && is_int32(target_group->dtype()))
            ? static_cast<const std::int32_t*>(target_group->data())
            : nullptr,
        target_rc2 != nullptr ? static_cast<const Real*>(target_rc2->data()) : nullptr,
        use_cross_group,
        (target_group != nullptr && is_int64(target_group->dtype()))
            ? static_cast<const std::int64_t*>(target_group->data())
            : nullptr,
    };

    if (backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_biot_savart_2d_proj_cpu<Real>(
            t_view, s_view, axis, tc_view, static_cast<Real*>(out.data()), num_threads, acc_mode);
    } else {
#if TENUON_GPU_ENABLED
        const auto& st = resolve_gpu_stream_for_py(stream_ptr, backend, "biot_savart_2d_proj");
        tenuon::ops::launch_biot_savart_2d_proj_cuda<Real>(
            t_view, s_view, axis, tc_view, static_cast<Real*>(out.data()), st, acc_mode);
#else
        (void)stream_ptr;
        throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
    }
}

void dispatch_2d_proj_mixed_impl(
    const nb::ndarray<nb::ro>& targets,
    const nb::ndarray<nb::ro>& normals,
    const nb::ndarray<nb::ro>& sources,
    const nb::ndarray<nb::ro>& strength,
    const nb::ndarray<nb::ro>* rc2_arr,
    double rc2_scalar,
    std::tuple<double, double, double> axis_t,
    const nb::ndarray<nb::ro>* src_group,
    const nb::ndarray<nb::ro>* target_group,
    const nb::ndarray<nb::ro>* target_rc2,
    bool use_cross_group,
    const nb::ndarray<>& out,
    tenuon::core::Backend backend,
    const tenuon::core::Stream* stream_ptr,
    int num_threads) {
    const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
    const auto ns = tenuon::core::checked_index(sources.shape(0), "sources");
    tenuon::ops::OrientedTargetView<double> t_view{
        static_cast<const double*>(targets.data()),
        static_cast<const double*>(normals.data()),
        nt,
    };
    tenuon::ops::Line2DSourceView<double> s_view{
        static_cast<const double*>(sources.data()),
        static_cast<const double*>(strength.data()),
        rc2_arr != nullptr ? static_cast<const double*>(rc2_arr->data()) : nullptr,
        rc2_scalar,
        (src_group != nullptr && is_int32(src_group->dtype()))
            ? static_cast<const std::int32_t*>(src_group->data())
            : nullptr,
        ns,
        (src_group != nullptr && is_int64(src_group->dtype()))
            ? static_cast<const std::int64_t*>(src_group->data())
            : nullptr,
    };
    tenuon::core::Vec3<double> axis{std::get<0>(axis_t), std::get<1>(axis_t), std::get<2>(axis_t)};
    tenuon::ops::TargetCoreView<double> tc_view{
        (target_group != nullptr && is_int32(target_group->dtype()))
            ? static_cast<const std::int32_t*>(target_group->data())
            : nullptr,
        target_rc2 != nullptr ? static_cast<const double*>(target_rc2->data()) : nullptr,
        use_cross_group,
        (target_group != nullptr && is_int64(target_group->dtype()))
            ? static_cast<const std::int64_t*>(target_group->data())
            : nullptr,
    };
    if (backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_biot_savart_2d_proj_mixed_f64_f32_cpu(
            t_view, s_view, axis, tc_view, static_cast<float*>(out.data()), num_threads);
    } else {
#if TENUON_GPU_ENABLED
        const auto& st = resolve_gpu_stream_for_py(stream_ptr, backend, "biot_savart_2d_proj");
        tenuon::ops::launch_biot_savart_2d_proj_mixed_f64_f32_cuda(
            t_view, s_view, axis, tc_view, static_cast<float*>(out.data()), st);
#else
        (void)stream_ptr;
        throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
    }
}

struct PolylineVerticesInput {
    std::optional<nb::ndarray<nb::ro>> packed;
    std::vector<nb::ndarray<nb::ro>> arrays;
    std::size_t n_sources = 0;
    std::size_t n_verts = 0;
};

PolylineVerticesInput parse_polyline_vertices_obj(
    const nb::handle& obj,
    tenuon::core::Backend backend,
    const nb::dlpack::dtype& dt) {
    PolylineVerticesInput res;
    if (nb::isinstance<nb::tuple>(obj) || nb::isinstance<nb::list>(obj)) {
        nb::sequence seq = nb::borrow<nb::sequence>(obj);
        const std::size_t n_v = nb::len(seq);
        if (n_v < 2U || n_v > static_cast<std::size_t>(tenuon::ops::OpenPolylineView<double>::kMaxInlineVertArrays)) {
            throw nb::value_error("vertices sequence must contain between 2 and 8 (N_s, 3) arrays");
        }
        res.arrays.reserve(n_v);
        res.n_verts = n_v;
        for (std::size_t m = 0; m < n_v; ++m) {
            auto arr = nb::cast<nb::ndarray<nb::ro>>(seq[m]);
            require_vec3_array(arr, "vertices[m]");
            require_matching_backend(backend, arr, "vertices[m]");
            require_matching_dtype(dt, arr, "vertices[m]");
            if (m == 0U) {
                res.n_sources = arr.shape(0);
            } else if (arr.shape(0) != res.n_sources) {
                throw nb::value_error("All arrays in vertices sequence must share the same number of rows");
            }
            res.arrays.push_back(std::move(arr));
        }
        return res;
    }
    auto packed = nb::cast<nb::ndarray<nb::ro>>(obj);
    require_polyline_vertices(packed, "vertices");
    require_matching_backend(backend, packed, "vertices");
    require_matching_dtype(dt, packed, "vertices");
    res.n_sources = packed.shape(0);
    res.n_verts = packed.shape(1);
    res.packed = std::move(packed);
    return res;
}

template <typename Real>
tenuon::ops::OpenPolylineView<Real> make_polyline_view(
    const PolylineVerticesInput& verts,
    const nb::ndarray<nb::ro>* ray_dir,
    const nb::ndarray<nb::ro>* weight,
    const nb::ndarray<nb::ro>* rc2_arr,
    double rc2_scalar,
    const nb::ndarray<nb::ro>* src_group,
    const nb::ndarray<nb::ro>* col_index) {
    tenuon::ops::OpenPolylineView<Real> view{};
    view.vertices = verts.packed.has_value()
        ? static_cast<const Real*>(verts.packed->data())
        : nullptr;
    view.n_verts = tenuon::core::checked_index(verts.n_verts, "vertices.n_verts");
    view.ray_dir = ray_dir != nullptr ? static_cast<const Real*>(ray_dir->data()) : nullptr;
    view.weight = weight != nullptr ? static_cast<const Real*>(weight->data()) : nullptr;
    view.rc2_src = rc2_arr != nullptr ? static_cast<const Real*>(rc2_arr->data()) : nullptr;
    view.scalar_rc2 = static_cast<Real>(rc2_scalar);
    view.src_group = (src_group != nullptr && is_int32(src_group->dtype()))
        ? static_cast<const std::int32_t*>(src_group->data())
        : nullptr;
    view.src_group_i64 = (src_group != nullptr && is_int64(src_group->dtype()))
        ? static_cast<const std::int64_t*>(src_group->data())
        : nullptr;
    view.col_index = (col_index != nullptr && is_int32(col_index->dtype()))
        ? static_cast<const std::int32_t*>(col_index->data())
        : nullptr;
    view.col_index_i64 = (col_index != nullptr && is_int64(col_index->dtype()))
        ? static_cast<const std::int64_t*>(col_index->data())
        : nullptr;
    view.size = tenuon::core::checked_index(verts.n_sources, "vertices");
    if (!verts.packed.has_value()) {
        for (std::size_t m = 0; m < verts.arrays.size(); ++m) {
            view.vert_ptrs[m] = static_cast<const Real*>(verts.arrays[m].data());
        }
    }
    return view;
}

void validate_optional_group_arrays(
    tenuon::core::Backend backend,
    const nb::dlpack::dtype& dt,
    std::size_t nt,
    std::size_t ns,
    const std::optional<nb::ndarray<nb::ro>>& src_group,
    const std::optional<nb::ndarray<nb::ro>>& target_group,
    const std::optional<nb::ndarray<nb::ro>>& target_rc2,
    bool use_cross_group,
    const nb::ndarray<nb::ro>*& sg_ptr,
    const nb::ndarray<nb::ro>*& tg_ptr,
    const nb::ndarray<nb::ro>*& tr_ptr) {
    sg_ptr = nullptr;
    tg_ptr = nullptr;
    tr_ptr = nullptr;
    if (src_group.has_value()) {
        require_1d_len(*src_group, ns, "src_group");
        require_matching_backend(backend, *src_group, "src_group");
        if (!is_int32(src_group->dtype()) && !is_int64(src_group->dtype())) {
            throw nb::value_error("src_group must have dtype int32 or int64");
        }
        sg_ptr = &(*src_group);
    }
    if (target_group.has_value()) {
        require_1d_len(*target_group, nt, "target_group");
        require_matching_backend(backend, *target_group, "target_group");
        if (!is_int32(target_group->dtype()) && !is_int64(target_group->dtype())) {
            throw nb::value_error("target_group must have dtype int32 or int64");
        }
        tg_ptr = &(*target_group);
    }
    if (target_rc2.has_value()) {
        require_1d_len(*target_rc2, nt, "target_rc2");
        require_matching_backend(backend, *target_rc2, "target_rc2");
        require_matching_dtype(dt, *target_rc2, "target_rc2");
        tr_ptr = &(*target_rc2);
    }
    if (use_cross_group && (sg_ptr == nullptr || tg_ptr == nullptr || tr_ptr == nullptr)) {
        throw nb::value_error(
            "use_cross_group=True requires src_group, target_group, and target_rc2");
    }
}

template <typename Real>
void dispatch_polyline_eval_impl(
    const nb::ndarray<nb::ro>& targets,
    const PolylineVerticesInput& vertices,
    const nb::ndarray<nb::ro>* ray_dir,
    const nb::ndarray<nb::ro>* strength,
    const nb::ndarray<nb::ro>* rc2_arr,
    double rc2_scalar,
    const nb::ndarray<nb::ro>* src_group,
    const nb::ndarray<nb::ro>* target_group,
    const nb::ndarray<nb::ro>* target_rc2,
    bool use_cross_group,
    const nb::ndarray<>& out,
    bool include_segments,
    bool include_rays,
    tenuon::ops::Regularization reg,
    tenuon::ops::AccumulateMode acc_mode,
    tenuon::core::Backend backend,
    const tenuon::core::Stream* stream_ptr,
    int num_threads) {
    const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
    tenuon::core::ConstVec3AoS<Real> t_view{static_cast<const Real*>(targets.data()), nt};
    auto s_view = make_polyline_view<Real>(
        vertices, ray_dir, strength, rc2_arr, rc2_scalar, src_group, nullptr);
    tenuon::ops::TargetCoreView<Real> tc_view{
        (target_group != nullptr && is_int32(target_group->dtype()))
            ? static_cast<const std::int32_t*>(target_group->data())
            : nullptr,
        target_rc2 != nullptr ? static_cast<const Real*>(target_rc2->data()) : nullptr,
        use_cross_group,
        (target_group != nullptr && is_int64(target_group->dtype()))
            ? static_cast<const std::int64_t*>(target_group->data())
            : nullptr,
    };
    tenuon::core::Vec3AoS<Real> o_view{static_cast<Real*>(out.data()), nt};
    if (backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_biot_savart_open_polyline_eval_cpu<Real>(
            t_view, s_view, tc_view, o_view, include_segments, include_rays, reg, acc_mode, num_threads);
    } else {
#if TENUON_GPU_ENABLED
        const auto& st = resolve_gpu_stream_for_py(stream_ptr, backend, "biot_savart_open_polyline_eval");
        tenuon::ops::launch_biot_savart_open_polyline_eval_cuda<Real>(
            t_view, s_view, tc_view, o_view, include_segments, include_rays, reg, st, acc_mode);
#else
        (void)stream_ptr;
        throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
    }
}

template <typename Real>
void dispatch_polyline_matrix_impl(
    const nb::ndarray<nb::ro>& targets,
    const nb::ndarray<nb::ro>& normals,
    const PolylineVerticesInput& vertices,
    const nb::ndarray<nb::ro>* ray_dir,
    const nb::ndarray<nb::ro>* scale,
    const nb::ndarray<nb::ro>* rc2_arr,
    double rc2_scalar,
    const nb::ndarray<nb::ro>* src_group,
    const nb::ndarray<nb::ro>* col_index,
    const nb::ndarray<nb::ro>* target_group,
    const nb::ndarray<nb::ro>* target_rc2,
    bool use_cross_group,
    const nb::ndarray<>& out,
    tenuon::core::Layout out_layout,
    bool include_segments,
    bool include_rays,
    tenuon::ops::Regularization reg,
    tenuon::core::Backend backend,
    const tenuon::core::Stream* stream_ptr,
    int num_threads) {
    const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
    const auto ncols = tenuon::core::checked_index(out.shape(1), "out.cols");
    tenuon::ops::OrientedTargetView<Real> t_view{
        static_cast<const Real*>(targets.data()),
        static_cast<const Real*>(normals.data()),
        nt,
    };
    auto s_view = make_polyline_view<Real>(
        vertices, ray_dir, scale, rc2_arr, rc2_scalar, src_group, col_index);
    tenuon::ops::TargetCoreView<Real> tc_view{
        (target_group != nullptr && is_int32(target_group->dtype()))
            ? static_cast<const std::int32_t*>(target_group->data())
            : nullptr,
        target_rc2 != nullptr ? static_cast<const Real*>(target_rc2->data()) : nullptr,
        use_cross_group,
        (target_group != nullptr && is_int64(target_group->dtype()))
            ? static_cast<const std::int64_t*>(target_group->data())
            : nullptr,
    };
    auto m_view = tenuon::core::MatrixView<Real>::make(
        static_cast<Real*>(out.data()), nt, ncols, out_layout);
    if (backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_biot_savart_open_polyline_matrix_cpu<Real>(
            t_view, s_view, tc_view, m_view, include_segments, include_rays, reg, num_threads);
    } else {
#if TENUON_GPU_ENABLED
        const auto& st = resolve_gpu_stream_for_py(stream_ptr, backend, "biot_savart_open_polyline_matrix");
        tenuon::ops::launch_biot_savart_open_polyline_matrix_cuda<Real>(
            t_view, s_view, tc_view, m_view, include_segments, include_rays, reg, st);
#else
        (void)stream_ptr;
        throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
    }
}

template <typename Real>
void dispatch_polyline_tensor_impl(
    const nb::ndarray<nb::ro>& targets,
    const PolylineVerticesInput& vertices,
    const nb::ndarray<nb::ro>* ray_dir,
    const nb::ndarray<nb::ro>* scale,
    const nb::ndarray<nb::ro>* rc2_arr,
    double rc2_scalar,
    const nb::ndarray<nb::ro>* src_group,
    const nb::ndarray<nb::ro>* col_index,
    const nb::ndarray<nb::ro>* target_group,
    const nb::ndarray<nb::ro>* target_rc2,
    bool use_cross_group,
    const nb::ndarray<>& out,
    bool include_segments,
    bool include_rays,
    tenuon::ops::Regularization reg,
    tenuon::core::Backend backend,
    const tenuon::core::Stream* stream_ptr,
    int num_threads) {
    const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
    const auto n_cols = tenuon::core::checked_index(out.shape(1), "out.cols");
    tenuon::core::ConstVec3AoS<Real> t_view{static_cast<const Real*>(targets.data()), nt};
    auto s_view = make_polyline_view<Real>(
        vertices, ray_dir, scale, rc2_arr, rc2_scalar, src_group, col_index);
    tenuon::ops::TargetCoreView<Real> tc_view{
        (target_group != nullptr && is_int32(target_group->dtype()))
            ? static_cast<const std::int32_t*>(target_group->data())
            : nullptr,
        target_rc2 != nullptr ? static_cast<const Real*>(target_rc2->data()) : nullptr,
        use_cross_group,
        (target_group != nullptr && is_int64(target_group->dtype()))
            ? static_cast<const std::int64_t*>(target_group->data())
            : nullptr,
    };
    if (backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_biot_savart_open_polyline_tensor_cpu<Real>(
            t_view, s_view, tc_view, static_cast<Real*>(out.data()),
            include_segments, include_rays, reg, num_threads, n_cols);
    } else {
#if TENUON_GPU_ENABLED
        const auto& st = resolve_gpu_stream_for_py(stream_ptr, backend, "biot_savart_open_polyline_tensor");
        tenuon::ops::launch_biot_savart_open_polyline_tensor_cuda<Real>(
            t_view, s_view, tc_view, static_cast<Real*>(out.data()),
            include_segments, include_rays, reg, st, n_cols);
#else
        (void)stream_ptr;
        throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
    }
}

void dispatch_polyline_eval_mixed_impl(
    const nb::ndarray<nb::ro>& targets,
    const PolylineVerticesInput& vertices,
    const nb::ndarray<nb::ro>* ray_dir,
    const nb::ndarray<nb::ro>* strength,
    const nb::ndarray<nb::ro>* rc2_arr,
    double rc2_scalar,
    const nb::ndarray<nb::ro>* src_group,
    const nb::ndarray<nb::ro>* target_group,
    const nb::ndarray<nb::ro>* target_rc2,
    bool use_cross_group,
    const nb::ndarray<>& out,
    bool include_segments,
    bool include_rays,
    tenuon::ops::Regularization reg,
    tenuon::core::Backend backend,
    const tenuon::core::Stream* stream_ptr,
    int num_threads) {
    const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
    tenuon::core::ConstVec3AoS<double> t_view{static_cast<const double*>(targets.data()), nt};
    auto s_view = make_polyline_view<double>(
        vertices, ray_dir, strength, rc2_arr, rc2_scalar, src_group, nullptr);
    tenuon::ops::TargetCoreView<double> tc_view{
        (target_group != nullptr && is_int32(target_group->dtype()))
            ? static_cast<const std::int32_t*>(target_group->data())
            : nullptr,
        target_rc2 != nullptr ? static_cast<const double*>(target_rc2->data()) : nullptr,
        use_cross_group,
        (target_group != nullptr && is_int64(target_group->dtype()))
            ? static_cast<const std::int64_t*>(target_group->data())
            : nullptr,
    };
    tenuon::core::Vec3AoS<float> o_view{static_cast<float*>(out.data()), nt};
    if (backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_biot_savart_open_polyline_eval_mixed_f64_f32_cpu(
            t_view, s_view, tc_view, o_view, include_segments, include_rays, reg, num_threads);
    } else {
#if TENUON_GPU_ENABLED
        const auto& st = resolve_gpu_stream_for_py(stream_ptr, backend, "biot_savart_open_polyline_eval");
        tenuon::ops::launch_biot_savart_open_polyline_eval_mixed_f64_f32_cuda(
            t_view, s_view, tc_view, o_view, include_segments, include_rays, reg, st);
#else
        (void)stream_ptr;
        throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
    }
}

void dispatch_polyline_matrix_mixed_impl(
    const nb::ndarray<nb::ro>& targets,
    const nb::ndarray<nb::ro>& normals,
    const PolylineVerticesInput& vertices,
    const nb::ndarray<nb::ro>* ray_dir,
    const nb::ndarray<nb::ro>* scale,
    const nb::ndarray<nb::ro>* rc2_arr,
    double rc2_scalar,
    const nb::ndarray<nb::ro>* src_group,
    const nb::ndarray<nb::ro>* col_index,
    const nb::ndarray<nb::ro>* target_group,
    const nb::ndarray<nb::ro>* target_rc2,
    bool use_cross_group,
    const nb::ndarray<>& out,
    tenuon::core::Layout out_layout,
    bool include_segments,
    bool include_rays,
    tenuon::ops::Regularization reg,
    tenuon::core::Backend backend,
    const tenuon::core::Stream* stream_ptr,
    int num_threads) {
    const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
    const auto ncols = tenuon::core::checked_index(out.shape(1), "out.cols");
    tenuon::ops::OrientedTargetView<double> t_view{
        static_cast<const double*>(targets.data()),
        static_cast<const double*>(normals.data()),
        nt,
    };
    auto s_view = make_polyline_view<double>(
        vertices, ray_dir, scale, rc2_arr, rc2_scalar, src_group, col_index);
    tenuon::ops::TargetCoreView<double> tc_view{
        (target_group != nullptr && is_int32(target_group->dtype()))
            ? static_cast<const std::int32_t*>(target_group->data())
            : nullptr,
        target_rc2 != nullptr ? static_cast<const double*>(target_rc2->data()) : nullptr,
        use_cross_group,
        (target_group != nullptr && is_int64(target_group->dtype()))
            ? static_cast<const std::int64_t*>(target_group->data())
            : nullptr,
    };
    auto m_view = tenuon::core::MatrixView<float>::make(
        static_cast<float*>(out.data()), nt, ncols, out_layout);
    if (backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_biot_savart_open_polyline_matrix_mixed_f64_f32_cpu(
            t_view, s_view, tc_view, m_view, include_segments, include_rays, reg, num_threads);
    } else {
#if TENUON_GPU_ENABLED
        const auto& st = resolve_gpu_stream_for_py(stream_ptr, backend, "biot_savart_open_polyline_matrix");
        tenuon::ops::launch_biot_savart_open_polyline_matrix_mixed_f64_f32_cuda(
            t_view, s_view, tc_view, m_view, include_segments, include_rays, reg, st);
#else
        (void)stream_ptr;
        throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
    }
}

void dispatch_polyline_tensor_mixed_impl(
    const nb::ndarray<nb::ro>& targets,
    const PolylineVerticesInput& vertices,
    const nb::ndarray<nb::ro>* ray_dir,
    const nb::ndarray<nb::ro>* scale,
    const nb::ndarray<nb::ro>* rc2_arr,
    double rc2_scalar,
    const nb::ndarray<nb::ro>* src_group,
    const nb::ndarray<nb::ro>* col_index,
    const nb::ndarray<nb::ro>* target_group,
    const nb::ndarray<nb::ro>* target_rc2,
    bool use_cross_group,
    const nb::ndarray<>& out,
    bool include_segments,
    bool include_rays,
    tenuon::ops::Regularization reg,
    tenuon::core::Backend backend,
    const tenuon::core::Stream* stream_ptr,
    int num_threads) {
    const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
    const auto n_cols = tenuon::core::checked_index(out.shape(1), "out.cols");
    tenuon::core::ConstVec3AoS<double> t_view{static_cast<const double*>(targets.data()), nt};
    auto s_view = make_polyline_view<double>(
        vertices, ray_dir, scale, rc2_arr, rc2_scalar, src_group, col_index);
    tenuon::ops::TargetCoreView<double> tc_view{
        (target_group != nullptr && is_int32(target_group->dtype()))
            ? static_cast<const std::int32_t*>(target_group->data())
            : nullptr,
        target_rc2 != nullptr ? static_cast<const double*>(target_rc2->data()) : nullptr,
        use_cross_group,
        (target_group != nullptr && is_int64(target_group->dtype()))
            ? static_cast<const std::int64_t*>(target_group->data())
            : nullptr,
    };
    if (backend == tenuon::core::Backend::Cpu) {
        tenuon::ops::launch_biot_savart_open_polyline_tensor_mixed_f64_f32_cpu(
            t_view, s_view, tc_view, static_cast<float*>(out.data()),
            include_segments, include_rays, reg, num_threads, n_cols);
    } else {
#if TENUON_GPU_ENABLED
        const auto& st = resolve_gpu_stream_for_py(stream_ptr, backend, "biot_savart_open_polyline_tensor");
        tenuon::ops::launch_biot_savart_open_polyline_tensor_mixed_f64_f32_cuda(
            t_view, s_view, tc_view, static_cast<float*>(out.data()),
            include_segments, include_rays, reg, st, n_cols);
#else
        (void)stream_ptr;
        throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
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
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(stream, backend, "axpby");
                    tenuon::ops::launch_axpby_cuda<double>(alpha, sx, beta, sy, st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            } else if (is_float32(dt)) {
                tenuon::core::Span<const float> sx{static_cast<const float*>(x.data()), n};
                tenuon::core::Span<float> sy{static_cast<float*>(y.data()), n};
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_axpby_cpu<float>(
                        static_cast<float>(alpha), sx, static_cast<float>(beta), sy, num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(stream, backend, "axpby");
                    tenuon::ops::launch_axpby_cuda<float>(
                        static_cast<float>(alpha), sx, static_cast<float>(beta), sy, st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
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
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(stream, backend, "axpbypcz");
                    tenuon::ops::launch_axpbypcz_cuda<double>(
                        alpha, sx, beta, sy, gamma, sz, delta, sw, st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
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
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(stream, backend, "axpbypcz");
                    tenuon::ops::launch_axpbypcz_cuda<float>(
                        static_cast<float>(alpha), sx, static_cast<float>(beta), sy,
                        static_cast<float>(gamma), sz, static_cast<float>(delta), sw, st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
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
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(stream, backend, "fused_update_vec3");
                    tenuon::ops::launch_fused_update_vec3_cuda<double>(sx, c1, sv1, c2, sv2, sc0, st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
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
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(stream, backend, "fused_update_vec3");
                    tenuon::ops::launch_fused_update_vec3_cuda<float>(
                        sx, static_cast<float>(c1), sv1, static_cast<float>(c2), sv2, sc0, st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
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

    m.def("cpu_has_avx2", []() { return tenuon::ops::cpu_avx2_enabled(); });
    m.def("cpu_has_avx512", []() { return tenuon::ops::cpu_avx512_enabled(); });

    m.def(
        "biot_savart_2d_proj_into",
        [](const nb::ndarray<nb::ro>& targets,
           const nb::ndarray<nb::ro>& normals,
           const nb::ndarray<nb::ro>& sources,
           const nb::ndarray<nb::ro>& strength,
           std::tuple<double, double, double> axis,
           const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
           double rc2_scalar,
           const std::optional<nb::ndarray<nb::ro>>& src_group,
           const std::optional<nb::ndarray<nb::ro>>& target_group,
           const std::optional<nb::ndarray<nb::ro>>& target_rc2,
           bool use_cross_group,
           const nb::ndarray<>& out,
           const tenuon::core::Stream* stream,
           int num_threads,
           const std::string& accumulate) {
            require_vec3_array(targets, "targets");
            require_vec3_array(normals, "normals");
            require_vec3_array(sources, "sources");
            tenuon::core::validate_num_threads(num_threads);
            if (normals.shape(0) != targets.shape(0)) {
                throw nb::value_error("normals must have the same number of rows as targets");
            }
            const std::size_t nt = targets.shape(0);
            const std::size_t ns = sources.shape(0);
            require_1d_len(strength, ns, "strength");
            require_1d_len(out, nt, "out");
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            const auto out_dt = out.dtype();
            require_matching_backend(backend, normals, "normals");
            require_matching_backend(backend, sources, "sources");
            require_matching_backend(backend, strength, "strength");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, normals, "normals");
            require_matching_dtype(dt, sources, "sources");
            require_matching_dtype(dt, strength, "strength");
            const bool mixed_f64_f32 = is_float64(dt) && is_float32(out_dt);
            if (!mixed_f64_f32) {
                require_matching_dtype(dt, out, "out");
            }

            const nb::ndarray<nb::ro>* rc_ptr = nullptr;
            if (rc2_arr.has_value()) {
                require_1d_len(*rc2_arr, ns, "rc2_arr");
                require_matching_backend(backend, *rc2_arr, "rc2_arr");
                require_matching_dtype(dt, *rc2_arr, "rc2_arr");
                rc_ptr = &(*rc2_arr);
            }
            const nb::ndarray<nb::ro>* sg_ptr = nullptr;
            const nb::ndarray<nb::ro>* tg_ptr = nullptr;
            const nb::ndarray<nb::ro>* tr_ptr = nullptr;
            validate_optional_group_arrays(
                backend, dt, nt, ns, src_group, target_group, target_rc2, use_cross_group,
                sg_ptr, tg_ptr, tr_ptr);
            const auto acc_mode = parse_accumulate_mode(accumulate);

            nb::gil_scoped_release release;
            if (mixed_f64_f32) {
                dispatch_2d_proj_mixed_impl(
                    targets, normals, sources, strength, rc_ptr, rc2_scalar, axis,
                    sg_ptr, tg_ptr, tr_ptr, use_cross_group, out, backend, stream, num_threads);
            } else if (is_float64(dt)) {
                dispatch_2d_proj_impl<double>(
                    targets, normals, sources, strength, rc_ptr, rc2_scalar, axis,
                    sg_ptr, tg_ptr, tr_ptr, use_cross_group, out, acc_mode, backend, stream, num_threads);
            } else if (is_float32(dt)) {
                dispatch_2d_proj_impl<float>(
                    targets, normals, sources, strength, rc_ptr, rc2_scalar, axis,
                    sg_ptr, tg_ptr, tr_ptr, use_cross_group, out, acc_mode, backend, stream, num_threads);
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("targets"),
        nb::arg("normals"),
        nb::arg("sources"),
        nb::arg("strength"),
        nb::arg("axis"),
        nb::arg("rc2_arr") = nb::none(),
        nb::arg("rc2_scalar") = 0.0,
        nb::arg("src_group") = nb::none(),
        nb::arg("target_group") = nb::none(),
        nb::arg("target_rc2") = nb::none(),
        nb::arg("use_cross_group") = false,
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0,
        nb::arg("accumulate") = "float64");

    m.def(
        "biot_savart_open_polyline_eval_into",
        [](const nb::ndarray<nb::ro>& targets,
           const nb::object& vertices_obj,
           const std::optional<nb::ndarray<nb::ro>>& ray_dir,
           const std::optional<nb::ndarray<nb::ro>>& strength,
           const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
           double rc2_scalar,
           const std::optional<nb::ndarray<nb::ro>>& src_group,
           const std::optional<nb::ndarray<nb::ro>>& target_group,
           const std::optional<nb::ndarray<nb::ro>>& target_rc2,
           bool use_cross_group,
           bool include_segments,
           bool include_rays,
           const nb::ndarray<>& out,
           const std::string& regularization,
           const std::string& accumulate,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3_array(targets, "targets");
            require_vec3_array(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            const std::size_t nt = targets.shape(0);
            if (out.shape(0) != nt) {
                throw nb::value_error("out must have shape (N_t, 3)");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            const auto vertices = parse_polyline_vertices_obj(vertices_obj, backend, dt);
            const std::size_t ns = vertices.n_sources;
            require_matching_backend(backend, out, "out");
            const bool mixed_f64_f32 = is_float64(dt) && is_float32(out.dtype());
            if (!mixed_f64_f32) {
                require_matching_dtype(dt, out, "out");
            }

            const nb::ndarray<nb::ro>* rd_ptr = nullptr;
            if (ray_dir.has_value()) {
                require_vec3_array(*ray_dir, "ray_dir");
                if (ray_dir->shape(0) != ns) {
                    throw nb::value_error("ray_dir must have shape (N_s, 3)");
                }
                require_matching_backend(backend, *ray_dir, "ray_dir");
                require_matching_dtype(dt, *ray_dir, "ray_dir");
                rd_ptr = &(*ray_dir);
            }
            const nb::ndarray<nb::ro>* str_ptr = nullptr;
            if (strength.has_value()) {
                require_1d_len(*strength, ns, "strength");
                require_matching_backend(backend, *strength, "strength");
                require_matching_dtype(dt, *strength, "strength");
                str_ptr = &(*strength);
            }
            const nb::ndarray<nb::ro>* rc_ptr = nullptr;
            if (rc2_arr.has_value()) {
                require_1d_len(*rc2_arr, ns, "rc2_arr");
                require_matching_backend(backend, *rc2_arr, "rc2_arr");
                require_matching_dtype(dt, *rc2_arr, "rc2_arr");
                rc_ptr = &(*rc2_arr);
            }
            const nb::ndarray<nb::ro>* sg_ptr = nullptr;
            const nb::ndarray<nb::ro>* tg_ptr = nullptr;
            const nb::ndarray<nb::ro>* tr_ptr = nullptr;
            validate_optional_group_arrays(
                backend, dt, nt, ns, src_group, target_group, target_rc2, use_cross_group,
                sg_ptr, tg_ptr, tr_ptr);

            const auto reg = parse_regularization(regularization);
            const auto acc_mode = parse_accumulate_mode(accumulate);
            nb::gil_scoped_release release;
            if (mixed_f64_f32) {
                dispatch_polyline_eval_mixed_impl(
                    targets, vertices, rd_ptr, str_ptr, rc_ptr, rc2_scalar,
                    sg_ptr, tg_ptr, tr_ptr, use_cross_group, out,
                    include_segments, include_rays, reg, backend, stream, num_threads);
            } else if (is_float64(dt)) {
                dispatch_polyline_eval_impl<double>(
                    targets, vertices, rd_ptr, str_ptr, rc_ptr, rc2_scalar,
                    sg_ptr, tg_ptr, tr_ptr, use_cross_group, out,
                    include_segments, include_rays, reg, acc_mode, backend, stream, num_threads);
            } else if (is_float32(dt)) {
                dispatch_polyline_eval_impl<float>(
                    targets, vertices, rd_ptr, str_ptr, rc_ptr, rc2_scalar,
                    sg_ptr, tg_ptr, tr_ptr, use_cross_group, out,
                    include_segments, include_rays, reg, acc_mode, backend, stream, num_threads);
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("targets"),
        nb::arg("vertices"),
        nb::arg("ray_dir") = nb::none(),
        nb::arg("strength") = nb::none(),
        nb::arg("rc2_arr") = nb::none(),
        nb::arg("rc2_scalar") = 0.0,
        nb::arg("src_group") = nb::none(),
        nb::arg("target_group") = nb::none(),
        nb::arg("target_rc2") = nb::none(),
        nb::arg("use_cross_group") = false,
        nb::arg("include_segments") = true,
        nb::arg("include_rays") = true,
        nb::arg("out"),
        nb::arg("regularization") = "finite_scully",
        nb::arg("accumulate") = "auto",
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "biot_savart_open_polyline_matrix_into",
        [](const nb::ndarray<nb::ro>& targets,
           const nb::ndarray<nb::ro>& normals,
           const nb::object& vertices_obj,
           const std::optional<nb::ndarray<nb::ro>>& ray_dir,
           const std::optional<nb::ndarray<nb::ro>>& scale,
           const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
           double rc2_scalar,
           const std::optional<nb::ndarray<nb::ro>>& src_group,
           const std::optional<nb::ndarray<nb::ro>>& col_index,
           const std::optional<nb::ndarray<nb::ro>>& target_group,
           const std::optional<nb::ndarray<nb::ro>>& target_rc2,
           bool use_cross_group,
           bool include_segments,
           bool include_rays,
           const nb::ndarray<>& out,
           const std::string& regularization,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3_array(targets, "targets");
            require_vec3_array(normals, "normals");
            tenuon::core::validate_num_threads(num_threads);
            const std::size_t nt = targets.shape(0);
            if (normals.shape(0) != nt) {
                throw nb::value_error("normals must have the same number of rows as targets");
            }
            const auto out_layout = require_2d_contiguous_layout(out, "out");
            if (out.shape(0) != nt) {
                throw nb::value_error("out rows must match targets");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            const auto vertices = parse_polyline_vertices_obj(vertices_obj, backend, dt);
            const std::size_t ns = vertices.n_sources;
            require_matching_backend(backend, normals, "normals");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, normals, "normals");
            const bool mixed_f64_f32 = is_float64(dt) && is_float32(out.dtype());
            if (!mixed_f64_f32) {
                require_matching_dtype(dt, out, "out");
            }

            const nb::ndarray<nb::ro>* rd_ptr = nullptr;
            if (ray_dir.has_value()) {
                require_vec3_array(*ray_dir, "ray_dir");
                if (ray_dir->shape(0) != ns) {
                    throw nb::value_error("ray_dir must have shape (N_s, 3)");
                }
                require_matching_backend(backend, *ray_dir, "ray_dir");
                require_matching_dtype(dt, *ray_dir, "ray_dir");
                rd_ptr = &(*ray_dir);
            }
            const nb::ndarray<nb::ro>* sc_ptr = nullptr;
            if (scale.has_value()) {
                require_1d_len(*scale, ns, "scale");
                require_matching_backend(backend, *scale, "scale");
                require_matching_dtype(dt, *scale, "scale");
                sc_ptr = &(*scale);
            }
            const nb::ndarray<nb::ro>* rc_ptr = nullptr;
            if (rc2_arr.has_value()) {
                require_1d_len(*rc2_arr, ns, "rc2_arr");
                require_matching_backend(backend, *rc2_arr, "rc2_arr");
                require_matching_dtype(dt, *rc2_arr, "rc2_arr");
                rc_ptr = &(*rc2_arr);
            }
            const nb::ndarray<nb::ro>* col_ptr = nullptr;
            if (col_index.has_value()) {
                require_1d_len(*col_index, ns, "col_index");
                require_matching_backend(backend, *col_index, "col_index");
                if (!is_int32(col_index->dtype()) && !is_int64(col_index->dtype())) {
                    throw nb::value_error("col_index must have dtype int32 or int64");
                }
                col_ptr = &(*col_index);
            } else if (out.shape(1) != ns) {
                throw nb::value_error("out cols must match vertices count when col_index is None");
            }
            const nb::ndarray<nb::ro>* sg_ptr = nullptr;
            const nb::ndarray<nb::ro>* tg_ptr = nullptr;
            const nb::ndarray<nb::ro>* tr_ptr = nullptr;
            validate_optional_group_arrays(
                backend, dt, nt, ns, src_group, target_group, target_rc2, use_cross_group,
                sg_ptr, tg_ptr, tr_ptr);

            const auto reg = parse_regularization(regularization);
            nb::gil_scoped_release release;
            if (mixed_f64_f32) {
                dispatch_polyline_matrix_mixed_impl(
                    targets, normals, vertices, rd_ptr, sc_ptr, rc_ptr, rc2_scalar,
                    sg_ptr, col_ptr, tg_ptr, tr_ptr, use_cross_group, out, out_layout,
                    include_segments, include_rays, reg, backend, stream, num_threads);
            } else if (is_float64(dt)) {
                dispatch_polyline_matrix_impl<double>(
                    targets, normals, vertices, rd_ptr, sc_ptr, rc_ptr, rc2_scalar,
                    sg_ptr, col_ptr, tg_ptr, tr_ptr, use_cross_group, out, out_layout,
                    include_segments, include_rays, reg, backend, stream, num_threads);
            } else if (is_float32(dt)) {
                dispatch_polyline_matrix_impl<float>(
                    targets, normals, vertices, rd_ptr, sc_ptr, rc_ptr, rc2_scalar,
                    sg_ptr, col_ptr, tg_ptr, tr_ptr, use_cross_group, out, out_layout,
                    include_segments, include_rays, reg, backend, stream, num_threads);
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("targets"),
        nb::arg("normals"),
        nb::arg("vertices"),
        nb::arg("ray_dir") = nb::none(),
        nb::arg("scale") = nb::none(),
        nb::arg("rc2_arr") = nb::none(),
        nb::arg("rc2_scalar") = 0.0,
        nb::arg("src_group") = nb::none(),
        nb::arg("col_index") = nb::none(),
        nb::arg("target_group") = nb::none(),
        nb::arg("target_rc2") = nb::none(),
        nb::arg("use_cross_group") = false,
        nb::arg("include_segments") = true,
        nb::arg("include_rays") = true,
        nb::arg("out"),
        nb::arg("regularization") = "finite_scully",
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "biot_savart_open_polyline_tensor_into",
        [](const nb::ndarray<nb::ro>& targets,
           const nb::object& vertices_obj,
           const std::optional<nb::ndarray<nb::ro>>& ray_dir,
           const std::optional<nb::ndarray<nb::ro>>& scale,
           const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
           double rc2_scalar,
           const std::optional<nb::ndarray<nb::ro>>& src_group,
           const std::optional<nb::ndarray<nb::ro>>& target_group,
           const std::optional<nb::ndarray<nb::ro>>& target_rc2,
           bool use_cross_group,
           bool include_segments,
           bool include_rays,
           const nb::ndarray<>& out,
           const std::string& regularization,
           const tenuon::core::Stream* stream,
           int num_threads,
           const std::optional<nb::ndarray<nb::ro>>& col_index) {
            require_vec3_array(targets, "targets");
            require_c_contiguous(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            const std::size_t nt = targets.shape(0);
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            const auto vertices = parse_polyline_vertices_obj(vertices_obj, backend, dt);
            const std::size_t ns = vertices.n_sources;
            if (out.ndim() != 3U || out.shape(0) != nt || out.shape(2) != 3U) {
                throw nb::value_error("out must have shape (N_t, n_cols, 3)");
            }
            const nb::ndarray<nb::ro>* col_ptr = nullptr;
            if (col_index.has_value()) {
                require_1d_len(*col_index, ns, "col_index");
                require_matching_backend(backend, *col_index, "col_index");
                if (!is_int32(col_index->dtype()) && !is_int64(col_index->dtype())) {
                    throw nb::value_error("col_index must have dtype int32 or int64");
                }
                col_ptr = &(*col_index);
            } else if (out.shape(1) != ns) {
                throw nb::value_error("out must have shape (N_t, N_s, 3) when col_index is None");
            }
            require_matching_backend(backend, out, "out");
            const bool mixed_f64_f32 = is_float64(dt) && is_float32(out.dtype());
            if (!mixed_f64_f32) {
                require_matching_dtype(dt, out, "out");
            }

            const nb::ndarray<nb::ro>* rd_ptr = nullptr;
            if (ray_dir.has_value()) {
                require_vec3_array(*ray_dir, "ray_dir");
                if (ray_dir->shape(0) != ns) {
                    throw nb::value_error("ray_dir must have shape (N_s, 3)");
                }
                require_matching_backend(backend, *ray_dir, "ray_dir");
                require_matching_dtype(dt, *ray_dir, "ray_dir");
                rd_ptr = &(*ray_dir);
            }
            const nb::ndarray<nb::ro>* sc_ptr = nullptr;
            if (scale.has_value()) {
                require_1d_len(*scale, ns, "scale");
                require_matching_backend(backend, *scale, "scale");
                require_matching_dtype(dt, *scale, "scale");
                sc_ptr = &(*scale);
            }
            const nb::ndarray<nb::ro>* rc_ptr = nullptr;
            if (rc2_arr.has_value()) {
                require_1d_len(*rc2_arr, ns, "rc2_arr");
                require_matching_backend(backend, *rc2_arr, "rc2_arr");
                require_matching_dtype(dt, *rc2_arr, "rc2_arr");
                rc_ptr = &(*rc2_arr);
            }
            const nb::ndarray<nb::ro>* sg_ptr = nullptr;
            const nb::ndarray<nb::ro>* tg_ptr = nullptr;
            const nb::ndarray<nb::ro>* tr_ptr = nullptr;
            validate_optional_group_arrays(
                backend, dt, nt, ns, src_group, target_group, target_rc2, use_cross_group,
                sg_ptr, tg_ptr, tr_ptr);

            const auto reg = parse_regularization(regularization);
            nb::gil_scoped_release release;
            if (mixed_f64_f32) {
                dispatch_polyline_tensor_mixed_impl(
                    targets, vertices, rd_ptr, sc_ptr, rc_ptr, rc2_scalar,
                    sg_ptr, col_ptr, tg_ptr, tr_ptr, use_cross_group, out,
                    include_segments, include_rays, reg, backend, stream, num_threads);
            } else if (is_float64(dt)) {
                dispatch_polyline_tensor_impl<double>(
                    targets, vertices, rd_ptr, sc_ptr, rc_ptr, rc2_scalar,
                    sg_ptr, col_ptr, tg_ptr, tr_ptr, use_cross_group, out,
                    include_segments, include_rays, reg, backend, stream, num_threads);
            } else if (is_float32(dt)) {
                dispatch_polyline_tensor_impl<float>(
                    targets, vertices, rd_ptr, sc_ptr, rc_ptr, rc2_scalar,
                    sg_ptr, col_ptr, tg_ptr, tr_ptr, use_cross_group, out,
                    include_segments, include_rays, reg, backend, stream, num_threads);
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("targets"),
        nb::arg("vertices"),
        nb::arg("ray_dir") = nb::none(),
        nb::arg("scale") = nb::none(),
        nb::arg("rc2_arr") = nb::none(),
        nb::arg("rc2_scalar") = 0.0,
        nb::arg("src_group") = nb::none(),
        nb::arg("target_group") = nb::none(),
        nb::arg("target_rc2") = nb::none(),
        nb::arg("use_cross_group") = false,
        nb::arg("include_segments") = true,
        nb::arg("include_rays") = true,
        nb::arg("out"),
        nb::arg("regularization") = "finite_scully",
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0,
        nb::arg("col_index") = nb::none());

    // -----------------------------------------------------------------------
    // Batched Biot-Savart lattice operators (leading batch axis K)
    // -----------------------------------------------------------------------
    m.def(
        "biot_savart_open_polyline_eval_batch_into",
        [](const nb::ndarray<nb::ro>& targets,
           const nb::object& vertices_obj,
           const nb::ndarray<nb::ro>& ray_dir,
           const nb::ndarray<nb::ro>& strength,
           const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
           double rc2_scalar,
           bool include_segments,
           bool include_rays,
           const nb::ndarray<>& out,
           const std::string& regularization,
           const std::string& accumulate,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3_array(targets, "targets");
            require_c_contiguous(ray_dir, "ray_dir");
            require_c_contiguous(strength, "strength");
            require_c_contiguous(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            const auto vertices = parse_polyline_vertices_obj(vertices_obj, backend, dt);
            const std::size_t nt = targets.shape(0);
            const std::size_t ns = vertices.n_sources;
            if (strength.ndim() != 2U || strength.shape(1) != ns) {
                throw nb::value_error("strength must have shape (K, N_s)");
            }
            const std::size_t n_batch = strength.shape(0);
            bool rd_per_src = false;
            if (ray_dir.ndim() == 2U && ray_dir.shape(0) == n_batch && ray_dir.shape(1) == 3U) {
                rd_per_src = false;
            } else if (ray_dir.ndim() == 3U && ray_dir.shape(0) == n_batch &&
                       ray_dir.shape(1) == ns && ray_dir.shape(2) == 3U) {
                rd_per_src = true;
            } else {
                throw nb::value_error("ray_dir must have shape (K, 3) or (K, N_s, 3)");
            }
            if (out.ndim() != 3U || out.shape(0) != n_batch ||
                out.shape(1) != nt || out.shape(2) != 3U) {
                throw nb::value_error("out must have shape (K, N_t, 3)");
            }
            require_matching_backend(backend, ray_dir, "ray_dir");
            require_matching_backend(backend, strength, "strength");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, ray_dir, "ray_dir");
            require_matching_dtype(dt, strength, "strength");
            require_matching_dtype(dt, out, "out");
            const nb::ndarray<nb::ro>* rc_ptr = nullptr;
            if (rc2_arr.has_value()) {
                require_1d_len(*rc2_arr, ns, "rc2_arr");
                require_matching_backend(backend, *rc2_arr, "rc2_arr");
                require_matching_dtype(dt, *rc2_arr, "rc2_arr");
                rc_ptr = &(*rc2_arr);
            }
            const auto reg = parse_regularization(regularization);
            const auto acc_mode = parse_accumulate_mode(accumulate);
            const auto nb_idx = tenuon::core::checked_index(n_batch, "batch");
            const auto nt_idx = tenuon::core::checked_index(nt, "targets");

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                tenuon::core::ConstVec3AoS<Real> t_view{static_cast<const Real*>(targets.data()), nt_idx};
                auto s_view = make_polyline_view<Real>(
                    vertices, nullptr, nullptr, rc_ptr, rc2_scalar, nullptr, nullptr);
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_biot_savart_open_polyline_eval_batch_cpu<Real>(
                        nb_idx, t_view, s_view, static_cast<const Real*>(ray_dir.data()),
                        rd_per_src, static_cast<const Real*>(strength.data()),
                        static_cast<Real*>(out.data()), include_segments, include_rays,
                        reg, acc_mode, num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(
                        stream, backend, "biot_savart_open_polyline_eval_batch");
                    tenuon::ops::launch_biot_savart_open_polyline_eval_batch_cuda<Real>(
                        nb_idx, t_view, s_view, static_cast<const Real*>(ray_dir.data()),
                        rd_per_src, static_cast<const Real*>(strength.data()),
                        static_cast<Real*>(out.data()), include_segments, include_rays,
                        reg, st, acc_mode);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("targets"),
        nb::arg("vertices"),
        nb::arg("ray_dir"),
        nb::arg("strength"),
        nb::arg("rc2_arr") = nb::none(),
        nb::arg("rc2_scalar") = 0.0,
        nb::arg("include_segments") = true,
        nb::arg("include_rays") = true,
        nb::arg("out"),
        nb::arg("regularization") = "finite_scully",
        nb::arg("accumulate") = "auto",
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "biot_savart_open_polyline_matrix_batch_into",
        [](const nb::ndarray<nb::ro>& targets,
           const nb::ndarray<nb::ro>& normals,
           const nb::object& vertices_obj,
           const nb::ndarray<nb::ro>& ray_dir,
           const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
           double rc2_scalar,
           const std::optional<nb::ndarray<nb::ro>>& col_index,
           bool include_segments,
           bool include_rays,
           const nb::ndarray<>& out,
           const std::string& regularization,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3_array(targets, "targets");
            require_vec3_array(normals, "normals");
            require_c_contiguous(ray_dir, "ray_dir");
            require_c_contiguous(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            const auto vertices = parse_polyline_vertices_obj(vertices_obj, backend, dt);
            const std::size_t nt = targets.shape(0);
            const std::size_t ns = vertices.n_sources;
            if (normals.shape(0) != nt) {
                throw nb::value_error("normals must have shape (N_t, 3)");
            }
            if (out.ndim() != 3U || out.shape(1) != nt) {
                throw nb::value_error("out must have shape (K, N_t, n_cols)");
            }
            const std::size_t n_batch = out.shape(0);
            const std::size_t n_cols = out.shape(2);
            bool rd_per_src = false;
            if (ray_dir.ndim() == 2U && ray_dir.shape(0) == n_batch && ray_dir.shape(1) == 3U) {
                rd_per_src = false;
            } else if (ray_dir.ndim() == 3U && ray_dir.shape(0) == n_batch &&
                       ray_dir.shape(1) == ns && ray_dir.shape(2) == 3U) {
                rd_per_src = true;
            } else {
                throw nb::value_error("ray_dir must have shape (K, 3) or (K, N_s, 3)");
            }
            require_matching_backend(backend, normals, "normals");
            require_matching_backend(backend, ray_dir, "ray_dir");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, normals, "normals");
            require_matching_dtype(dt, ray_dir, "ray_dir");
            require_matching_dtype(dt, out, "out");
            const nb::ndarray<nb::ro>* rc_ptr = nullptr;
            if (rc2_arr.has_value()) {
                require_1d_len(*rc2_arr, ns, "rc2_arr");
                require_matching_backend(backend, *rc2_arr, "rc2_arr");
                require_matching_dtype(dt, *rc2_arr, "rc2_arr");
                rc_ptr = &(*rc2_arr);
            }
            const nb::ndarray<nb::ro>* col_ptr = nullptr;
            if (col_index.has_value()) {
                require_1d_len(*col_index, ns, "col_index");
                require_matching_backend(backend, *col_index, "col_index");
                if (!is_int32(col_index->dtype()) && !is_int64(col_index->dtype())) {
                    throw nb::value_error("col_index must have dtype int32 or int64");
                }
                col_ptr = &(*col_index);
            } else if (n_cols != ns) {
                throw nb::value_error("out shape[2] must match N_s when col_index is None");
            }
            const auto reg = parse_regularization(regularization);
            const auto nb_idx = tenuon::core::checked_index(n_batch, "batch");
            const auto nt_idx = tenuon::core::checked_index(nt, "targets");
            const auto nc_idx = tenuon::core::checked_index(n_cols, "n_cols");

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                tenuon::ops::OrientedTargetView<Real> t_view{
                    static_cast<const Real*>(targets.data()),
                    static_cast<const Real*>(normals.data()),
                    nt_idx,
                };
                auto s_view = make_polyline_view<Real>(
                    vertices, nullptr, nullptr, rc_ptr, rc2_scalar, nullptr, col_ptr);
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_biot_savart_open_polyline_matrix_batch_cpu<Real>(
                        nb_idx, t_view, s_view, static_cast<const Real*>(ray_dir.data()),
                        rd_per_src, nc_idx, static_cast<Real*>(out.data()),
                        include_segments, include_rays, reg, num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(
                        stream, backend, "biot_savart_open_polyline_matrix_batch");
                    tenuon::ops::launch_biot_savart_open_polyline_matrix_batch_cuda<Real>(
                        nb_idx, t_view, s_view, static_cast<const Real*>(ray_dir.data()),
                        rd_per_src, nc_idx, static_cast<Real*>(out.data()),
                        include_segments, include_rays, reg, st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("targets"),
        nb::arg("normals"),
        nb::arg("vertices"),
        nb::arg("ray_dir"),
        nb::arg("rc2_arr") = nb::none(),
        nb::arg("rc2_scalar") = 0.0,
        nb::arg("col_index") = nb::none(),
        nb::arg("include_segments") = true,
        nb::arg("include_rays") = true,
        nb::arg("out"),
        nb::arg("regularization") = "finite_scully",
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "biot_savart_open_polyline_tensor_batch_into",
        [](const nb::ndarray<nb::ro>& targets,
           const nb::object& vertices_obj,
           const nb::ndarray<nb::ro>& ray_dir,
           const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
           double rc2_scalar,
           bool include_segments,
           bool include_rays,
           const nb::ndarray<>& out,
           const std::string& regularization,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3_array(targets, "targets");
            require_c_contiguous(ray_dir, "ray_dir");
            require_c_contiguous(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            const auto vertices = parse_polyline_vertices_obj(vertices_obj, backend, dt);
            const std::size_t nt = targets.shape(0);
            const std::size_t ns = vertices.n_sources;
            if (out.ndim() != 4U || out.shape(1) != nt || out.shape(2) != ns || out.shape(3) != 3U) {
                throw nb::value_error("out must have shape (K, N_t, N_s, 3)");
            }
            const std::size_t n_batch = out.shape(0);
            bool rd_per_src = false;
            if (ray_dir.ndim() == 2U && ray_dir.shape(0) == n_batch && ray_dir.shape(1) == 3U) {
                rd_per_src = false;
            } else if (ray_dir.ndim() == 3U && ray_dir.shape(0) == n_batch &&
                       ray_dir.shape(1) == ns && ray_dir.shape(2) == 3U) {
                rd_per_src = true;
            } else {
                throw nb::value_error("ray_dir must have shape (K, 3) or (K, N_s, 3)");
            }
            require_matching_backend(backend, ray_dir, "ray_dir");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, ray_dir, "ray_dir");
            require_matching_dtype(dt, out, "out");
            const nb::ndarray<nb::ro>* rc_ptr = nullptr;
            if (rc2_arr.has_value()) {
                require_1d_len(*rc2_arr, ns, "rc2_arr");
                require_matching_backend(backend, *rc2_arr, "rc2_arr");
                require_matching_dtype(dt, *rc2_arr, "rc2_arr");
                rc_ptr = &(*rc2_arr);
            }
            const auto reg = parse_regularization(regularization);
            const auto nb_idx = tenuon::core::checked_index(n_batch, "batch");
            const auto nt_idx = tenuon::core::checked_index(nt, "targets");

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                tenuon::core::ConstVec3AoS<Real> t_view{static_cast<const Real*>(targets.data()), nt_idx};
                auto s_view = make_polyline_view<Real>(
                    vertices, nullptr, nullptr, rc_ptr, rc2_scalar, nullptr, nullptr);
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_biot_savart_open_polyline_tensor_batch_cpu<Real>(
                        nb_idx, t_view, s_view, static_cast<const Real*>(ray_dir.data()),
                        rd_per_src, static_cast<Real*>(out.data()),
                        include_segments, include_rays, reg, num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(
                        stream, backend, "biot_savart_open_polyline_tensor_batch");
                    tenuon::ops::launch_biot_savart_open_polyline_tensor_batch_cuda<Real>(
                        nb_idx, t_view, s_view, static_cast<const Real*>(ray_dir.data()),
                        rd_per_src, static_cast<Real*>(out.data()),
                        include_segments, include_rays, reg, st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("targets"),
        nb::arg("vertices"),
        nb::arg("ray_dir"),
        nb::arg("rc2_arr") = nb::none(),
        nb::arg("rc2_scalar") = 0.0,
        nb::arg("include_segments") = true,
        nb::arg("include_rays") = true,
        nb::arg("out"),
        nb::arg("regularization") = "finite_scully",
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "biot_savart_2d_proj_batch_into",
        [](const nb::ndarray<nb::ro>& targets,
           const nb::ndarray<nb::ro>& normals,
           const nb::ndarray<nb::ro>& sources,
           const nb::ndarray<nb::ro>& strength,
           const nb::ndarray<nb::ro>& axis,
           const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
           double rc2_scalar,
           const nb::ndarray<>& out,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3_array(targets, "targets");
            require_vec3_array(normals, "normals");
            require_vec3_array(sources, "sources");
            require_c_contiguous(strength, "strength");
            require_vec3_array(axis, "axis");
            require_c_contiguous(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            const std::size_t nt = targets.shape(0);
            const std::size_t ns = sources.shape(0);
            if (normals.shape(0) != nt) {
                throw nb::value_error("normals must have shape (N_t, 3)");
            }
            if (strength.ndim() != 2U || strength.shape(1) != ns) {
                throw nb::value_error("strength must have shape (K, N_s)");
            }
            const std::size_t n_batch = strength.shape(0);
            if (axis.shape(0) != n_batch) {
                throw nb::value_error("axis must have shape (K, 3)");
            }
            if (out.ndim() != 2U || out.shape(0) != n_batch || out.shape(1) != nt) {
                throw nb::value_error("out must have shape (K, N_t)");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, normals, "normals");
            require_matching_backend(backend, sources, "sources");
            require_matching_backend(backend, strength, "strength");
            require_matching_backend(backend, axis, "axis");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, normals, "normals");
            require_matching_dtype(dt, sources, "sources");
            require_matching_dtype(dt, strength, "strength");
            require_matching_dtype(dt, axis, "axis");
            require_matching_dtype(dt, out, "out");
            const nb::ndarray<nb::ro>* rc_ptr = nullptr;
            if (rc2_arr.has_value()) {
                require_1d_len(*rc2_arr, ns, "rc2_arr");
                require_matching_backend(backend, *rc2_arr, "rc2_arr");
                require_matching_dtype(dt, *rc2_arr, "rc2_arr");
                rc_ptr = &(*rc2_arr);
            }
            const auto nb_idx = tenuon::core::checked_index(n_batch, "batch");
            const auto nt_idx = tenuon::core::checked_index(nt, "targets");
            const auto ns_idx = tenuon::core::checked_index(ns, "sources");

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                tenuon::ops::OrientedTargetView<Real> t_view{
                    static_cast<const Real*>(targets.data()),
                    static_cast<const Real*>(normals.data()),
                    nt_idx,
                };
                tenuon::ops::Line2DSourceView<Real> s_view{
                    static_cast<const Real*>(sources.data()),
                    nullptr,
                    rc_ptr != nullptr ? static_cast<const Real*>(rc_ptr->data()) : nullptr,
                    static_cast<Real>(rc2_scalar),
                    nullptr,
                    ns_idx,
                    nullptr,
                };
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_biot_savart_2d_proj_batch_cpu<Real>(
                        nb_idx, t_view, s_view, static_cast<const Real*>(strength.data()),
                        static_cast<const Real*>(axis.data()), static_cast<Real*>(out.data()),
                        num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(
                        stream, backend, "biot_savart_2d_proj_batch");
                    tenuon::ops::launch_biot_savart_2d_proj_batch_cuda<Real>(
                        nb_idx, t_view, s_view, static_cast<const Real*>(strength.data()),
                        static_cast<const Real*>(axis.data()), static_cast<Real*>(out.data()), st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("targets"),
        nb::arg("normals"),
        nb::arg("sources"),
        nb::arg("strength"),
        nb::arg("axis"),
        nb::arg("rc2_arr") = nb::none(),
        nb::arg("rc2_scalar") = 0.0,
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    // -----------------------------------------------------------------------
    // Closed 4-corner piecewise-linear Biot-Savart loops (optional bent sides)
    // -----------------------------------------------------------------------
    auto validate_closed_loop_inputs =
        [](const nb::ndarray<nb::ro>& corners,
           const std::optional<nb::ndarray<nb::ro>>& side_nodes,
           const std::optional<nb::ndarray<nb::ro>>& side_counts,
           const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
           tenuon::core::Backend backend,
           nb::dlpack::dtype dt,
           tenuon::core::Index nt,
           tenuon::core::Index& ns,
           bool& rc2_is_2d,
           tenuon::core::Index& rc2_cols,
           tenuon::core::Index& max_side_nodes) {
            require_c_contiguous(corners, "corners");
            if (corners.ndim() != 3 || corners.shape(1) != 4 || corners.shape(2) != 3) {
                throw nb::value_error("corners must have shape (N_s, 4, 3)");
            }
            require_matching_backend(backend, corners, "corners");
            require_matching_dtype(dt, corners, "corners");
            ns = tenuon::core::checked_index(corners.shape(0), "corners");

            max_side_nodes = 0;
            if (side_nodes.has_value() != side_counts.has_value()) {
                throw nb::value_error("side_nodes and side_counts must both be provided or both be None");
            }
            if (side_nodes.has_value()) {
                require_c_contiguous(*side_nodes, "side_nodes");
                require_c_contiguous(*side_counts, "side_counts");
                if (side_nodes->ndim() != 4 ||
                    static_cast<tenuon::core::Index>(side_nodes->shape(0)) != ns ||
                    side_nodes->shape(1) != 2 || side_nodes->shape(3) != 3) {
                    throw nb::value_error("side_nodes must have shape (N_s, 2, K, 3)");
                }
                if (side_counts->ndim() != 2 ||
                    static_cast<tenuon::core::Index>(side_counts->shape(0)) != ns ||
                    side_counts->shape(1) != 2) {
                    throw nb::value_error("side_counts must have shape (N_s, 2)");
                }
                if (!is_int64(side_counts->dtype())) {
                    throw nb::value_error("side_counts must have dtype int64");
                }
                require_matching_backend(backend, *side_nodes, "side_nodes");
                require_matching_backend(backend, *side_counts, "side_counts");
                require_matching_dtype(dt, *side_nodes, "side_nodes");
                max_side_nodes = tenuon::core::checked_index(side_nodes->shape(2), "side_nodes");
            }

            rc2_is_2d = false;
            rc2_cols = 0;
            if (rc2_arr.has_value()) {
                require_c_contiguous(*rc2_arr, "rc2_arr");
                require_matching_backend(backend, *rc2_arr, "rc2_arr");
                require_matching_dtype(dt, *rc2_arr, "rc2_arr");
                if (rc2_arr->ndim() == 1) {
                    const auto cols = tenuon::core::checked_index(rc2_arr->shape(0), "rc2_arr");
                    if (cols <= 0 || (ns > 0 && (ns % cols) != 0)) {
                        throw nb::value_error("1-D rc2_arr length must be positive and divide N_s");
                    }
                    rc2_cols = (cols == ns) ? 0 : cols;
                } else if (rc2_arr->ndim() == 2) {
                    const auto rows = tenuon::core::checked_index(rc2_arr->shape(0), "rc2_arr");
                    const auto cols = tenuon::core::checked_index(rc2_arr->shape(1), "rc2_arr");
                    if (rows != nt || cols <= 0 || (ns > 0 && (ns % cols) != 0)) {
                        throw nb::value_error("2-D rc2_arr must have shape (N_t, C) with C dividing N_s");
                    }
                    rc2_is_2d = true;
                    rc2_cols = (cols == ns) ? 0 : cols;
                } else {
                    throw nb::value_error("rc2_arr must be 1-D (C,) or 2-D (N_t, C)");
                }
            }
        };

    m.def(
        "biot_savart_closed_loop_eval_into",
        [validate_closed_loop_inputs](
            const nb::ndarray<nb::ro>& targets,
            const nb::ndarray<nb::ro>& corners,
            const std::optional<nb::ndarray<nb::ro>>& side_nodes,
            const std::optional<nb::ndarray<nb::ro>>& side_counts,
            const std::optional<nb::ndarray<nb::ro>>& weight,
            const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
            double rc2_scalar,
            const nb::ndarray<>& out,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_vec3_array(targets, "targets");
            require_vec3_array(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            if (static_cast<tenuon::core::Index>(out.shape(0)) != nt) {
                throw nb::value_error("out must have shape (N_t, 3)");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, out, "out");
            tenuon::core::Index ns = 0;
            tenuon::core::Index max_side = 0;
            tenuon::core::Index rc2_cols = 0;
            bool rc2_is_2d = false;
            validate_closed_loop_inputs(
                corners, side_nodes, side_counts, rc2_arr, backend, dt, nt, ns, rc2_is_2d, rc2_cols, max_side);
            if (weight.has_value()) {
                require_1d_len(*weight, ns, "weight");
                require_matching_backend(backend, *weight, "weight");
                require_matching_dtype(dt, *weight, "weight");
            }

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                tenuon::ops::ClosedLoopView<Real> lv{
                    static_cast<const Real*>(corners.data()),
                    side_nodes.has_value() ? static_cast<const Real*>(side_nodes->data()) : nullptr,
                    side_counts.has_value() ? static_cast<const std::int64_t*>(side_counts->data()) : nullptr,
                    max_side,
                    weight.has_value() ? static_cast<const Real*>(weight->data()) : nullptr,
                    rc2_arr.has_value() ? static_cast<const Real*>(rc2_arr->data()) : nullptr,
                    static_cast<Real>(rc2_scalar),
                    rc2_is_2d,
                    ns,
                    rc2_cols,
                };
                tenuon::core::ConstVec3AoS<Real> tv{static_cast<const Real*>(targets.data()), nt};
                tenuon::core::Vec3AoS<Real> ov{static_cast<Real*>(out.data()), nt};
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_biot_savart_closed_loop_eval_cpu<Real>(tv, lv, ov, num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(stream, backend, "biot_savart_closed_loop_eval");
                    tenuon::ops::launch_biot_savart_closed_loop_eval_cuda<Real>(tv, lv, ov, st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) {
                run.template operator()<double>();
            } else if (is_float32(dt)) {
                run.template operator()<float>();
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("targets"),
        nb::arg("corners"),
        nb::arg("side_nodes") = nb::none(),
        nb::arg("side_counts") = nb::none(),
        nb::arg("weight") = nb::none(),
        nb::arg("rc2_arr") = nb::none(),
        nb::arg("rc2_scalar") = 0.0,
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "biot_savart_closed_loop_normal_eval_into",
        [validate_closed_loop_inputs](
            const nb::ndarray<nb::ro>& targets,
            const nb::ndarray<nb::ro>& normals,
            const nb::ndarray<nb::ro>& corners,
            const std::optional<nb::ndarray<nb::ro>>& side_nodes,
            const std::optional<nb::ndarray<nb::ro>>& side_counts,
            const std::optional<nb::ndarray<nb::ro>>& weight,
            const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
            double rc2_scalar,
            const nb::ndarray<>& out,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_vec3_array(targets, "targets");
            require_vec3_array(normals, "normals");
            tenuon::core::validate_num_threads(num_threads);
            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            if (static_cast<tenuon::core::Index>(normals.shape(0)) != nt) {
                throw nb::value_error("normals must have shape (N_t, 3)");
            }
            require_1d_len(out, static_cast<std::size_t>(nt), "out");
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, normals, "normals");
            require_matching_dtype(dt, normals, "normals");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, out, "out");
            tenuon::core::Index ns = 0;
            tenuon::core::Index max_side = 0;
            tenuon::core::Index rc2_cols = 0;
            bool rc2_is_2d = false;
            validate_closed_loop_inputs(
                corners, side_nodes, side_counts, rc2_arr, backend, dt, nt, ns, rc2_is_2d, rc2_cols, max_side);
            if (weight.has_value()) {
                require_1d_len(*weight, ns, "weight");
                require_matching_backend(backend, *weight, "weight");
                require_matching_dtype(dt, *weight, "weight");
            }

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                tenuon::ops::ClosedLoopView<Real> lv{
                    static_cast<const Real*>(corners.data()),
                    side_nodes.has_value() ? static_cast<const Real*>(side_nodes->data()) : nullptr,
                    side_counts.has_value() ? static_cast<const std::int64_t*>(side_counts->data()) : nullptr,
                    max_side,
                    weight.has_value() ? static_cast<const Real*>(weight->data()) : nullptr,
                    rc2_arr.has_value() ? static_cast<const Real*>(rc2_arr->data()) : nullptr,
                    static_cast<Real>(rc2_scalar),
                    rc2_is_2d,
                    ns,
                    rc2_cols,
                };
                tenuon::ops::OrientedTargetView<Real> tv{
                    static_cast<const Real*>(targets.data()),
                    static_cast<const Real*>(normals.data()),
                    nt,
                };
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_biot_savart_closed_loop_normal_eval_cpu<Real>(
                        tv, lv, static_cast<Real*>(out.data()), num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(
                        stream, backend, "biot_savart_closed_loop_normal_eval");
                    tenuon::ops::launch_biot_savart_closed_loop_normal_eval_cuda<Real>(
                        tv, lv, static_cast<Real*>(out.data()), st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) {
                run.template operator()<double>();
            } else if (is_float32(dt)) {
                run.template operator()<float>();
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("targets"),
        nb::arg("normals"),
        nb::arg("corners"),
        nb::arg("side_nodes") = nb::none(),
        nb::arg("side_counts") = nb::none(),
        nb::arg("weight") = nb::none(),
        nb::arg("rc2_arr") = nb::none(),
        nb::arg("rc2_scalar") = 0.0,
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "biot_savart_closed_loop_matrix_into",
        [validate_closed_loop_inputs](
            const nb::ndarray<nb::ro>& targets,
            const nb::ndarray<nb::ro>& normals,
            const nb::ndarray<nb::ro>& corners,
            const std::optional<nb::ndarray<nb::ro>>& side_nodes,
            const std::optional<nb::ndarray<nb::ro>>& side_counts,
            const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
            double rc2_scalar,
            const nb::ndarray<>& out,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_vec3_array(targets, "targets");
            require_vec3_array(normals, "normals");
            tenuon::core::validate_num_threads(num_threads);
            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            if (static_cast<tenuon::core::Index>(normals.shape(0)) != nt) {
                throw nb::value_error("normals must have shape (N_t, 3)");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, normals, "normals");
            require_matching_dtype(dt, normals, "normals");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, out, "out");
            tenuon::core::Index ns = 0;
            tenuon::core::Index max_side = 0;
            tenuon::core::Index rc2_cols = 0;
            bool rc2_is_2d = false;
            validate_closed_loop_inputs(
                corners, side_nodes, side_counts, rc2_arr, backend, dt, nt, ns, rc2_is_2d, rc2_cols, max_side);
            const auto out_layout = require_2d_contiguous_layout(out, "out");
            if (static_cast<tenuon::core::Index>(out.shape(0)) != nt ||
                static_cast<tenuon::core::Index>(out.shape(1)) != ns) {
                throw nb::value_error("out must have shape (N_t, N_s)");
            }

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                tenuon::ops::ClosedLoopView<Real> lv{
                    static_cast<const Real*>(corners.data()),
                    side_nodes.has_value() ? static_cast<const Real*>(side_nodes->data()) : nullptr,
                    side_counts.has_value() ? static_cast<const std::int64_t*>(side_counts->data()) : nullptr,
                    max_side,
                    nullptr,
                    rc2_arr.has_value() ? static_cast<const Real*>(rc2_arr->data()) : nullptr,
                    static_cast<Real>(rc2_scalar),
                    rc2_is_2d,
                    ns,
                    rc2_cols,
                };
                tenuon::ops::OrientedTargetView<Real> tv{
                    static_cast<const Real*>(targets.data()),
                    static_cast<const Real*>(normals.data()),
                    nt,
                };
                auto ov = tenuon::core::MatrixView<Real>::make(
                    static_cast<Real*>(out.data()), nt, ns, out_layout);
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_biot_savart_closed_loop_matrix_cpu<Real>(tv, lv, ov, num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(stream, backend, "biot_savart_closed_loop_matrix");
                    tenuon::ops::launch_biot_savart_closed_loop_matrix_cuda<Real>(tv, lv, ov, st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) {
                run.template operator()<double>();
            } else if (is_float32(dt)) {
                run.template operator()<float>();
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("targets"),
        nb::arg("normals"),
        nb::arg("corners"),
        nb::arg("side_nodes") = nb::none(),
        nb::arg("side_counts") = nb::none(),
        nb::arg("rc2_arr") = nb::none(),
        nb::arg("rc2_scalar") = 0.0,
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "biot_savart_closed_loop_tensor_into",
        [validate_closed_loop_inputs](
            const nb::ndarray<nb::ro>& targets,
            const nb::ndarray<nb::ro>& corners,
            const std::optional<nb::ndarray<nb::ro>>& side_nodes,
            const std::optional<nb::ndarray<nb::ro>>& side_counts,
            const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
            double rc2_scalar,
            const nb::ndarray<>& out,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_vec3_array(targets, "targets");
            require_c_contiguous(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, out, "out");
            tenuon::core::Index ns = 0;
            tenuon::core::Index max_side = 0;
            tenuon::core::Index rc2_cols = 0;
            bool rc2_is_2d = false;
            validate_closed_loop_inputs(
                corners, side_nodes, side_counts, rc2_arr, backend, dt, nt, ns, rc2_is_2d, rc2_cols, max_side);
            if (out.ndim() != 3 ||
                static_cast<tenuon::core::Index>(out.shape(0)) != nt ||
                static_cast<tenuon::core::Index>(out.shape(1)) != ns ||
                out.shape(2) != 3) {
                throw nb::value_error("out must have shape (N_t, N_s, 3)");
            }

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                tenuon::ops::ClosedLoopView<Real> lv{
                    static_cast<const Real*>(corners.data()),
                    side_nodes.has_value() ? static_cast<const Real*>(side_nodes->data()) : nullptr,
                    side_counts.has_value() ? static_cast<const std::int64_t*>(side_counts->data()) : nullptr,
                    max_side,
                    nullptr,
                    rc2_arr.has_value() ? static_cast<const Real*>(rc2_arr->data()) : nullptr,
                    static_cast<Real>(rc2_scalar),
                    rc2_is_2d,
                    ns,
                    rc2_cols,
                };
                tenuon::core::ConstVec3AoS<Real> tv{static_cast<const Real*>(targets.data()), nt};
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_biot_savart_closed_loop_tensor_cpu<Real>(
                        tv, lv, static_cast<Real*>(out.data()), num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(stream, backend, "biot_savart_closed_loop_tensor");
                    tenuon::ops::launch_biot_savart_closed_loop_tensor_cuda<Real>(
                        tv, lv, static_cast<Real*>(out.data()), st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) {
                run.template operator()<double>();
            } else if (is_float32(dt)) {
                run.template operator()<float>();
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("targets"),
        nb::arg("corners"),
        nb::arg("side_nodes") = nb::none(),
        nb::arg("side_counts") = nb::none(),
        nb::arg("rc2_arr") = nb::none(),
        nb::arg("rc2_scalar") = 0.0,
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    // -----------------------------------------------------------------------
    // Curved polyline minus reference semi-infinite ray difference operators
    // -----------------------------------------------------------------------
    auto validate_polyline_diff_inputs =
        [](const nb::ndarray<nb::ro>& paths,
           const nb::ndarray<nb::ro>& path_index,
           const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
           tenuon::core::Backend backend,
           nb::dlpack::dtype dt,
           tenuon::core::Index& n_paths,
           tenuon::core::Index& n_nodes,
           tenuon::core::Index& ne) {
            require_c_contiguous(paths, "paths");
            require_c_contiguous(path_index, "path_index");
            if (paths.ndim() != 3 || paths.shape(2) != 3) {
                throw nb::value_error("paths must have shape (N_p, L, 3)");
            }
            if (path_index.ndim() != 1 || !(is_int32(path_index.dtype()) || is_int64(path_index.dtype()))) {
                throw nb::value_error("path_index must be a 1-D int32 or int64 array");
            }
            require_matching_backend(backend, paths, "paths");
            require_matching_backend(backend, path_index, "path_index");
            require_matching_dtype(dt, paths, "paths");
            n_paths = tenuon::core::checked_index(paths.shape(0), "paths");
            n_nodes = tenuon::core::checked_index(paths.shape(1), "paths");
            ne = tenuon::core::checked_index(path_index.shape(0), "path_index");
            if (rc2_arr.has_value()) {
                require_1d_len(*rc2_arr, ne, "rc2_arr");
                require_matching_backend(backend, *rc2_arr, "rc2_arr");
                require_matching_dtype(dt, *rc2_arr, "rc2_arr");
            }
        };

    m.def(
        "biot_savart_polyline_diff_eval_into",
        [validate_polyline_diff_inputs](
            const nb::ndarray<nb::ro>& targets,
            const nb::ndarray<nb::ro>& paths,
            const nb::ndarray<nb::ro>& path_index,
            std::tuple<double, double, double> direction,
            const std::optional<nb::ndarray<nb::ro>>& weight,
            const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
            double rc2_scalar,
            const std::optional<nb::ndarray<nb::ro>>& src_group,
            const std::optional<nb::ndarray<nb::ro>>& target_group,
            const std::optional<nb::ndarray<nb::ro>>& target_rc2,
            bool use_cross_group,
            const nb::ndarray<>& out,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_vec3_array(targets, "targets");
            require_vec3_array(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            if (static_cast<tenuon::core::Index>(out.shape(0)) != nt) {
                throw nb::value_error("out must have shape (N_t, 3)");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, out, "out");
            tenuon::core::Index n_paths = 0, n_nodes = 0, ne = 0;
            validate_polyline_diff_inputs(paths, path_index, rc2_arr, backend, dt, n_paths, n_nodes, ne);
            if (weight.has_value()) {
                require_1d_len(*weight, ne, "weight");
                require_matching_backend(backend, *weight, "weight");
                require_matching_dtype(dt, *weight, "weight");
            }
            const nb::ndarray<nb::ro>* sg_ptr = nullptr;
            const nb::ndarray<nb::ro>* tg_ptr = nullptr;
            const nb::ndarray<nb::ro>* tr_ptr = nullptr;
            validate_optional_group_arrays(
                backend, dt, nt, ne, src_group, target_group, target_rc2, use_cross_group,
                sg_ptr, tg_ptr, tr_ptr);

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                tenuon::ops::PolylineDiffView<Real> sv{
                    static_cast<const Real*>(paths.data()),
                    n_paths,
                    n_nodes,
                    is_int32(path_index.dtype()) ? static_cast<const std::int32_t*>(path_index.data()) : nullptr,
                    is_int64(path_index.dtype()) ? static_cast<const std::int64_t*>(path_index.data()) : nullptr,
                    {static_cast<Real>(std::get<0>(direction)),
                     static_cast<Real>(std::get<1>(direction)),
                     static_cast<Real>(std::get<2>(direction))},
                    weight.has_value() ? static_cast<const Real*>(weight->data()) : nullptr,
                    rc2_arr.has_value() ? static_cast<const Real*>(rc2_arr->data()) : nullptr,
                    static_cast<Real>(rc2_scalar),
                    (sg_ptr != nullptr && is_int32(sg_ptr->dtype()))
                        ? static_cast<const std::int32_t*>(sg_ptr->data())
                        : nullptr,
                    (sg_ptr != nullptr && is_int64(sg_ptr->dtype()))
                        ? static_cast<const std::int64_t*>(sg_ptr->data())
                        : nullptr,
                    ne,
                };
                tenuon::ops::TargetCoreView<Real> tcv{
                    (tg_ptr != nullptr && is_int32(tg_ptr->dtype()))
                        ? static_cast<const std::int32_t*>(tg_ptr->data())
                        : nullptr,
                    (tr_ptr != nullptr) ? static_cast<const Real*>(tr_ptr->data()) : nullptr,
                    use_cross_group,
                    (tg_ptr != nullptr && is_int64(tg_ptr->dtype()))
                        ? static_cast<const std::int64_t*>(tg_ptr->data())
                        : nullptr,
                };
                tenuon::core::ConstVec3AoS<Real> tv{static_cast<const Real*>(targets.data()), nt};
                tenuon::core::Vec3AoS<Real> ov{static_cast<Real*>(out.data()), nt};
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_biot_savart_polyline_diff_eval_cpu<Real>(tv, sv, tcv, ov, num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(stream, backend, "biot_savart_polyline_diff_eval");
                    tenuon::ops::launch_biot_savart_polyline_diff_eval_cuda<Real>(tv, sv, tcv, ov, st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) {
                run.template operator()<double>();
            } else if (is_float32(dt)) {
                run.template operator()<float>();
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("targets"),
        nb::arg("paths"),
        nb::arg("path_index"),
        nb::arg("direction"),
        nb::arg("weight") = nb::none(),
        nb::arg("rc2_arr") = nb::none(),
        nb::arg("rc2_scalar") = 0.0,
        nb::arg("src_group") = nb::none(),
        nb::arg("target_group") = nb::none(),
        nb::arg("target_rc2") = nb::none(),
        nb::arg("use_cross_group") = false,
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "biot_savart_polyline_diff_tensor_into",
        [validate_polyline_diff_inputs](
            const nb::ndarray<nb::ro>& targets,
            const nb::ndarray<nb::ro>& paths,
            const nb::ndarray<nb::ro>& path_index,
            std::tuple<double, double, double> direction,
            const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
            double rc2_scalar,
            const std::optional<nb::ndarray<nb::ro>>& src_group,
            const std::optional<nb::ndarray<nb::ro>>& target_group,
            const std::optional<nb::ndarray<nb::ro>>& target_rc2,
            bool use_cross_group,
            const nb::ndarray<>& out,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_vec3_array(targets, "targets");
            require_c_contiguous(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, out, "out");
            tenuon::core::Index n_paths = 0, n_nodes = 0, ne = 0;
            validate_polyline_diff_inputs(paths, path_index, rc2_arr, backend, dt, n_paths, n_nodes, ne);
            if (out.ndim() != 3 ||
                static_cast<tenuon::core::Index>(out.shape(0)) != nt ||
                static_cast<tenuon::core::Index>(out.shape(1)) != ne ||
                out.shape(2) != 3) {
                throw nb::value_error("out must have shape (N_t, N_e, 3)");
            }
            const nb::ndarray<nb::ro>* sg_ptr = nullptr;
            const nb::ndarray<nb::ro>* tg_ptr = nullptr;
            const nb::ndarray<nb::ro>* tr_ptr = nullptr;
            validate_optional_group_arrays(
                backend, dt, nt, ne, src_group, target_group, target_rc2, use_cross_group,
                sg_ptr, tg_ptr, tr_ptr);

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                tenuon::ops::PolylineDiffView<Real> sv{
                    static_cast<const Real*>(paths.data()),
                    n_paths,
                    n_nodes,
                    is_int32(path_index.dtype()) ? static_cast<const std::int32_t*>(path_index.data()) : nullptr,
                    is_int64(path_index.dtype()) ? static_cast<const std::int64_t*>(path_index.data()) : nullptr,
                    {static_cast<Real>(std::get<0>(direction)),
                     static_cast<Real>(std::get<1>(direction)),
                     static_cast<Real>(std::get<2>(direction))},
                    nullptr,
                    rc2_arr.has_value() ? static_cast<const Real*>(rc2_arr->data()) : nullptr,
                    static_cast<Real>(rc2_scalar),
                    (sg_ptr != nullptr && is_int32(sg_ptr->dtype()))
                        ? static_cast<const std::int32_t*>(sg_ptr->data())
                        : nullptr,
                    (sg_ptr != nullptr && is_int64(sg_ptr->dtype()))
                        ? static_cast<const std::int64_t*>(sg_ptr->data())
                        : nullptr,
                    ne,
                };
                tenuon::ops::TargetCoreView<Real> tcv{
                    (tg_ptr != nullptr && is_int32(tg_ptr->dtype()))
                        ? static_cast<const std::int32_t*>(tg_ptr->data())
                        : nullptr,
                    (tr_ptr != nullptr) ? static_cast<const Real*>(tr_ptr->data()) : nullptr,
                    use_cross_group,
                    (tg_ptr != nullptr && is_int64(tg_ptr->dtype()))
                        ? static_cast<const std::int64_t*>(tg_ptr->data())
                        : nullptr,
                };
                tenuon::core::ConstVec3AoS<Real> tv{static_cast<const Real*>(targets.data()), nt};
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_biot_savart_polyline_diff_tensor_cpu<Real>(
                        tv, sv, tcv, static_cast<Real*>(out.data()), num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    const auto& st = resolve_gpu_stream_for_py(stream, backend, "biot_savart_polyline_diff_tensor");
                    tenuon::ops::launch_biot_savart_polyline_diff_tensor_cuda<Real>(
                        tv, sv, tcv, static_cast<Real*>(out.data()), st);
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) {
                run.template operator()<double>();
            } else if (is_float32(dt)) {
                run.template operator()<float>();
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("targets"),
        nb::arg("paths"),
        nb::arg("path_index"),
        nb::arg("direction"),
        nb::arg("rc2_arr") = nb::none(),
        nb::arg("rc2_scalar") = 0.0,
        nb::arg("src_group") = nb::none(),
        nb::arg("target_group") = nb::none(),
        nb::arg("target_rc2") = nb::none(),
        nb::arg("use_cross_group") = false,
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    // -----------------------------------------------------------------------
    // Deterministic reverse-mode Biot-Savart VJP operators
    // -----------------------------------------------------------------------
    auto is_i8_or_bool = [](const nb::dlpack::dtype& d) {
        return d.lanes == 1 && d.bits == 8 &&
               (d.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) ||
                d.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool));
    };

    auto check_opt_idx = [](const std::optional<nb::ndarray<nb::ro>>& arr,
                            tenuon::core::Backend backend,
                            tenuon::core::Index len,
                            const char* name) {
        if (!arr.has_value()) {
            return;
        }
        require_1d_len(*arr, len, name);
        require_matching_backend(backend, *arr, name);
        if (!(is_int32(arr->dtype()) || is_int64(arr->dtype()))) {
            throw nb::value_error((std::string(name) + " must be int32 or int64").c_str());
        }
    };

    auto check_opt_flag = [is_i8_or_bool](const std::optional<nb::ndarray<nb::ro>>& arr,
                                          tenuon::core::Backend backend,
                                          tenuon::core::Index len,
                                          const char* name) {
        if (!arr.has_value()) {
            return;
        }
        require_1d_len(*arr, len, name);
        require_matching_backend(backend, *arr, name);
        if (!(is_i8_or_bool(arr->dtype()) || is_int64(arr->dtype()))) {
            throw nb::value_error((std::string(name) + " must be int8, bool, or int64").c_str());
        }
    };

    m.def(
        "biot_savart_open_polyline_masked_forward_into",
        [check_opt_idx, check_opt_flag, is_i8_or_bool](
            const nb::ndarray<nb::ro>& targets,
            const std::optional<nb::ndarray<nb::ro>>& target_vec,
            const nb::ndarray<nb::ro>& seg_a,
            const nb::ndarray<nb::ro>& seg_b,
            const nb::ndarray<nb::ro>& end_a,
            const nb::ndarray<nb::ro>& end_b,
            const nb::ndarray<nb::ro>& ray_dir,
            const nb::ndarray<nb::ro>& src_rc2,
            const std::optional<nb::ndarray<nb::ro>>& target_rc2,
            const std::optional<nb::ndarray<nb::ro>>& src_group,
            const std::optional<nb::ndarray<nb::ro>>& target_group,
            const std::optional<nb::ndarray<nb::ro>>& target_id,
            const std::optional<nb::ndarray<nb::ro>>& src_id,
            const std::optional<nb::ndarray<nb::ro>>& target_edge,
            const std::optional<nb::ndarray<nb::ro>>& edge_a,
            const std::optional<nb::ndarray<nb::ro>>& edge_b,
            const std::optional<nb::ndarray<nb::ro>>& weight,
            const std::optional<nb::ndarray<nb::ro>>& col_index,
            const std::optional<nb::ndarray<nb::ro>>& node_a,
            const std::optional<nb::ndarray<nb::ro>>& node_b,
            const std::optional<nb::ndarray<nb::ro>>& node_flags,
            const std::optional<nb::ndarray<nb::ro>>& edge_ka,
            const std::optional<nb::ndarray<nb::ro>>& edge_kb,
            const std::optional<nb::ndarray<nb::ro>>& chain_end_a,
            const std::optional<nb::ndarray<nb::ro>>& chain_end_b,
            const std::optional<nb::ndarray<nb::ro>>& chain_next,
            tenuon::core::Index n_cols,
            bool matrix_mode,
            bool use_cross_group,
            const nb::ndarray<>& out,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_vec3_array(targets, "targets");
            require_vec3_array(seg_a, "seg_a");
            require_vec3_array(seg_b, "seg_b");
            require_vec3_array(end_a, "end_a");
            require_vec3_array(end_b, "end_b");
            require_vec3_array(ray_dir, "ray_dir");
            require_c_contiguous(src_rc2, "src_rc2");
            require_c_contiguous(out, "out");
            tenuon::core::validate_num_threads(num_threads);

            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            const auto ns = tenuon::core::checked_index(seg_a.shape(0), "seg_a");
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            if (static_cast<tenuon::core::Index>(seg_b.shape(0)) != ns ||
                static_cast<tenuon::core::Index>(end_a.shape(0)) != ns ||
                static_cast<tenuon::core::Index>(end_b.shape(0)) != ns ||
                static_cast<tenuon::core::Index>(ray_dir.shape(0)) != ns) {
                throw nb::value_error("All source geometry arrays must have shape (N_s, 3)");
            }
            require_1d_len(src_rc2, ns, "src_rc2");
            for (const auto& pair : {std::pair{&seg_a, "seg_a"}, std::pair{&seg_b, "seg_b"},
                                     std::pair{&end_a, "end_a"}, std::pair{&end_b, "end_b"},
                                     std::pair{&ray_dir, "ray_dir"}, std::pair{&src_rc2, "src_rc2"}}) {
                require_matching_backend(backend, *pair.first, pair.second);
                require_matching_dtype(dt, *pair.first, pair.second);
            }
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, out, "out");
            if (matrix_mode) {
                if (!target_vec.has_value()) {
                    throw nb::value_error("target_vec is required when matrix_mode is true");
                }
                require_vec3_array(*target_vec, "target_vec");
                if (static_cast<tenuon::core::Index>(target_vec->shape(0)) != nt) {
                    throw nb::value_error("target_vec must have shape (N_t, 3)");
                }
                require_matching_backend(backend, *target_vec, "target_vec");
                require_matching_dtype(dt, *target_vec, "target_vec");
                if (out.ndim() != 2 ||
                    static_cast<tenuon::core::Index>(out.shape(0)) != nt ||
                    static_cast<tenuon::core::Index>(out.shape(1)) != n_cols) {
                    throw nb::value_error("out must have shape (N_t, n_cols) in matrix mode");
                }
            } else {
                require_vec3_array(out, "out");
                if (static_cast<tenuon::core::Index>(out.shape(0)) != nt) {
                    throw nb::value_error("out must have shape (N_t, 3) in eval mode");
                }
            }
            if (target_rc2.has_value()) {
                require_1d_len(*target_rc2, nt, "target_rc2");
                require_matching_backend(backend, *target_rc2, "target_rc2");
                require_matching_dtype(dt, *target_rc2, "target_rc2");
            }
            if (weight.has_value()) {
                require_1d_len(*weight, ns, "weight");
                require_matching_backend(backend, *weight, "weight");
                require_matching_dtype(dt, *weight, "weight");
            }
            check_opt_idx(src_group, backend, ns, "src_group");
            check_opt_idx(target_group, backend, nt, "target_group");
            check_opt_idx(target_id, backend, nt, "target_id");
            check_opt_idx(src_id, backend, ns, "src_id");
            check_opt_idx(target_edge, backend, nt, "target_edge");
            check_opt_idx(edge_a, backend, ns, "edge_a");
            check_opt_idx(edge_b, backend, ns, "edge_b");
            check_opt_idx(col_index, backend, ns, "col_index");
            if (node_a.has_value() != node_b.has_value()) {
                throw nb::value_error("node_a and node_b must both be provided or both be None");
            }
            if (node_a.has_value()) {
                require_vec3_array(*node_a, "node_a");
                require_vec3_array(*node_b, "node_b");
                if (static_cast<tenuon::core::Index>(node_a->shape(0)) != ns ||
                    static_cast<tenuon::core::Index>(node_b->shape(0)) != ns) {
                    throw nb::value_error("node_a and node_b must have shape (N_s, 3)");
                }
                require_matching_backend(backend, *node_a, "node_a");
                require_matching_backend(backend, *node_b, "node_b");
                require_matching_dtype(dt, *node_a, "node_a");
                require_matching_dtype(dt, *node_b, "node_b");
                check_opt_flag(node_flags, backend, ns, "node_flags");
                check_opt_idx(edge_ka, backend, ns, "edge_ka");
                check_opt_idx(edge_kb, backend, ns, "edge_kb");
            }
            if (chain_end_a.has_value() != chain_end_b.has_value()) {
                throw nb::value_error("chain_end_a and chain_end_b must both be provided or both be None");
            }
            if (chain_end_a.has_value()) {
                require_vec3_array(*chain_end_a, "chain_end_a");
                require_vec3_array(*chain_end_b, "chain_end_b");
                if (static_cast<tenuon::core::Index>(chain_end_a->shape(0)) != ns ||
                    static_cast<tenuon::core::Index>(chain_end_b->shape(0)) != ns) {
                    throw nb::value_error("chain_end_a and chain_end_b must have shape (N_s, 3)");
                }
                require_matching_backend(backend, *chain_end_a, "chain_end_a");
                require_matching_backend(backend, *chain_end_b, "chain_end_b");
                require_matching_dtype(dt, *chain_end_a, "chain_end_a");
                require_matching_dtype(dt, *chain_end_b, "chain_end_b");
                check_opt_flag(chain_next, backend, ns, "chain_next");
            }

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                tenuon::ops::MaskedTargetView<Real> tv{};
                tv.pos = static_cast<const Real*>(targets.data());
                tv.vec = target_vec.has_value() ? static_cast<const Real*>(target_vec->data()) : nullptr;
                tv.target_rc2 = target_rc2.has_value() ? static_cast<const Real*>(target_rc2->data()) : nullptr;
                if (target_group.has_value()) {
                    if (is_int32(target_group->dtype())) tv.target_group = static_cast<const std::int32_t*>(target_group->data());
                    else tv.target_group_i64 = static_cast<const std::int64_t*>(target_group->data());
                }
                if (target_id.has_value()) {
                    if (is_int32(target_id->dtype())) tv.target_id = static_cast<const std::int32_t*>(target_id->data());
                    else tv.target_id_i64 = static_cast<const std::int64_t*>(target_id->data());
                }
                if (target_edge.has_value()) {
                    if (is_int32(target_edge->dtype())) tv.target_edge = static_cast<const std::int32_t*>(target_edge->data());
                    else tv.target_edge_i64 = static_cast<const std::int64_t*>(target_edge->data());
                }
                tv.use_cross_group = use_cross_group;
                tv.size = nt;

                tenuon::ops::MaskedPolylineView<Real> sv{};
                sv.seg_a = static_cast<const Real*>(seg_a.data());
                sv.seg_b = static_cast<const Real*>(seg_b.data());
                sv.end_a = static_cast<const Real*>(end_a.data());
                sv.end_b = static_cast<const Real*>(end_b.data());
                sv.ray_dir = static_cast<const Real*>(ray_dir.data());
                sv.src_rc2 = static_cast<const Real*>(src_rc2.data());
                sv.weight = weight.has_value() ? static_cast<const Real*>(weight->data()) : nullptr;
                if (src_group.has_value()) {
                    if (is_int32(src_group->dtype())) sv.src_group = static_cast<const std::int32_t*>(src_group->data());
                    else sv.src_group_i64 = static_cast<const std::int64_t*>(src_group->data());
                }
                if (src_id.has_value()) {
                    if (is_int32(src_id->dtype())) sv.src_id = static_cast<const std::int32_t*>(src_id->data());
                    else sv.src_id_i64 = static_cast<const std::int64_t*>(src_id->data());
                }
                if (edge_a.has_value()) {
                    if (is_int32(edge_a->dtype())) sv.edge_a = static_cast<const std::int32_t*>(edge_a->data());
                    else sv.edge_a_i64 = static_cast<const std::int64_t*>(edge_a->data());
                }
                if (edge_b.has_value()) {
                    if (is_int32(edge_b->dtype())) sv.edge_b = static_cast<const std::int32_t*>(edge_b->data());
                    else sv.edge_b_i64 = static_cast<const std::int64_t*>(edge_b->data());
                }
                if (col_index.has_value()) {
                    if (is_int32(col_index->dtype())) sv.col_index = static_cast<const std::int32_t*>(col_index->data());
                    else sv.col_index_i64 = static_cast<const std::int64_t*>(col_index->data());
                }
                if (node_a.has_value()) {
                    sv.node_a = static_cast<const Real*>(node_a->data());
                    sv.node_b = static_cast<const Real*>(node_b->data());
                    if (node_flags.has_value()) {
                        if (is_i8_or_bool(node_flags->dtype())) sv.node_flags = static_cast<const std::int8_t*>(node_flags->data());
                        else sv.node_flags_i64 = static_cast<const std::int64_t*>(node_flags->data());
                    }
                    if (edge_ka.has_value()) {
                        if (is_int32(edge_ka->dtype())) sv.edge_ka = static_cast<const std::int32_t*>(edge_ka->data());
                        else sv.edge_ka_i64 = static_cast<const std::int64_t*>(edge_ka->data());
                    }
                    if (edge_kb.has_value()) {
                        if (is_int32(edge_kb->dtype())) sv.edge_kb = static_cast<const std::int32_t*>(edge_kb->data());
                        else sv.edge_kb_i64 = static_cast<const std::int64_t*>(edge_kb->data());
                    }
                }
                if (chain_end_a.has_value()) {
                    sv.chain_end_a = static_cast<const Real*>(chain_end_a->data());
                    sv.chain_end_b = static_cast<const Real*>(chain_end_b->data());
                    if (chain_next.has_value()) {
                        if (is_i8_or_bool(chain_next->dtype())) sv.chain_next = static_cast<const std::int8_t*>(chain_next->data());
                        else sv.chain_next_i64 = static_cast<const std::int64_t*>(chain_next->data());
                    }
                }
                sv.size = ns;
                Real* out_ptr = static_cast<Real*>(out.data());
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_biot_savart_open_polyline_masked_forward_cpu<Real>(
                        tv, sv, n_cols, matrix_mode,
                        matrix_mode ? out_ptr : nullptr,
                        matrix_mode ? nullptr : out_ptr,
                        num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    tenuon::ops::launch_biot_savart_open_polyline_masked_forward_cuda<Real>(
                        tv, sv, n_cols, matrix_mode,
                        matrix_mode ? out_ptr : nullptr,
                        matrix_mode ? nullptr : out_ptr,
                        resolve_gpu_stream_for_py(stream, backend, "biot_savart_open_polyline_masked_forward"));
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("targets"),
        nb::arg("target_vec") = nb::none(),
        nb::arg("seg_a"),
        nb::arg("seg_b"),
        nb::arg("end_a"),
        nb::arg("end_b"),
        nb::arg("ray_dir"),
        nb::arg("src_rc2"),
        nb::arg("target_rc2") = nb::none(),
        nb::arg("src_group") = nb::none(),
        nb::arg("target_group") = nb::none(),
        nb::arg("target_id") = nb::none(),
        nb::arg("src_id") = nb::none(),
        nb::arg("target_edge") = nb::none(),
        nb::arg("edge_a") = nb::none(),
        nb::arg("edge_b") = nb::none(),
        nb::arg("weight") = nb::none(),
        nb::arg("col_index") = nb::none(),
        nb::arg("node_a") = nb::none(),
        nb::arg("node_b") = nb::none(),
        nb::arg("node_flags") = nb::none(),
        nb::arg("edge_ka") = nb::none(),
        nb::arg("edge_kb") = nb::none(),
        nb::arg("chain_end_a") = nb::none(),
        nb::arg("chain_end_b") = nb::none(),
        nb::arg("chain_next") = nb::none(),
        nb::arg("n_cols"),
        nb::arg("matrix_mode"),
        nb::arg("use_cross_group") = false,
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "biot_savart_open_polyline_vjp_into",
        [check_opt_idx, check_opt_flag, is_i8_or_bool](
            const nb::ndarray<nb::ro>& targets,
            const nb::ndarray<nb::ro>& target_vec,
            const nb::ndarray<nb::ro>& seg_a,
            const nb::ndarray<nb::ro>& seg_b,
            const nb::ndarray<nb::ro>& end_a,
            const nb::ndarray<nb::ro>& end_b,
            const nb::ndarray<nb::ro>& ray_dir,
            const nb::ndarray<nb::ro>& src_rc2,
            const std::optional<nb::ndarray<nb::ro>>& target_rc2,
            const std::optional<nb::ndarray<nb::ro>>& src_group,
            const std::optional<nb::ndarray<nb::ro>>& target_group,
            const std::optional<nb::ndarray<nb::ro>>& target_id,
            const std::optional<nb::ndarray<nb::ro>>& src_id,
            const std::optional<nb::ndarray<nb::ro>>& target_edge,
            const std::optional<nb::ndarray<nb::ro>>& edge_a,
            const std::optional<nb::ndarray<nb::ro>>& edge_b,
            const std::optional<nb::ndarray<nb::ro>>& weight,
            const std::optional<nb::ndarray<nb::ro>>& col_index,
            const std::optional<nb::ndarray<nb::ro>>& adj_matrix,
            const std::optional<nb::ndarray<nb::ro>>& node_a,
            const std::optional<nb::ndarray<nb::ro>>& node_b,
            const std::optional<nb::ndarray<nb::ro>>& node_flags,
            const std::optional<nb::ndarray<nb::ro>>& edge_ka,
            const std::optional<nb::ndarray<nb::ro>>& edge_kb,
            const std::optional<nb::ndarray<nb::ro>>& chain_end_a,
            const std::optional<nb::ndarray<nb::ro>>& chain_end_b,
            const std::optional<nb::ndarray<nb::ro>>& chain_next,
            bool use_cross_group,
            const nb::ndarray<>& g_targets,
            const nb::ndarray<>& g_vec,
            const nb::ndarray<>& g_target_rc2,
            const nb::ndarray<>& g_seg_a,
            const nb::ndarray<>& g_seg_b,
            const nb::ndarray<>& g_end_a,
            const nb::ndarray<>& g_end_b,
            const nb::ndarray<>& g_ray_dir,
            const nb::ndarray<>& g_src_rc2,
            const nb::ndarray<>& g_weight,
            const std::optional<nb::ndarray<>>& g_node_a,
            const std::optional<nb::ndarray<>>& g_node_b,
            const std::optional<nb::ndarray<>>& g_chain_end_a,
            const std::optional<nb::ndarray<>>& g_chain_end_b,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_vec3_array(targets, "targets");
            require_vec3_array(target_vec, "target_vec");
            require_vec3_array(seg_a, "seg_a");
            require_vec3_array(seg_b, "seg_b");
            require_vec3_array(end_a, "end_a");
            require_vec3_array(end_b, "end_b");
            require_vec3_array(ray_dir, "ray_dir");
            require_c_contiguous(src_rc2, "src_rc2");
            tenuon::core::validate_num_threads(num_threads);

            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            const auto ns = tenuon::core::checked_index(seg_a.shape(0), "seg_a");
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            if (static_cast<tenuon::core::Index>(target_vec.shape(0)) != nt) {
                throw nb::value_error("target_vec must have shape (N_t, 3)");
            }
            if (static_cast<tenuon::core::Index>(seg_b.shape(0)) != ns ||
                static_cast<tenuon::core::Index>(end_a.shape(0)) != ns ||
                static_cast<tenuon::core::Index>(end_b.shape(0)) != ns ||
                static_cast<tenuon::core::Index>(ray_dir.shape(0)) != ns) {
                throw nb::value_error("All source geometry arrays must have shape (N_s, 3)");
            }
            require_1d_len(src_rc2, ns, "src_rc2");
            require_matching_backend(backend, target_vec, "target_vec");
            require_matching_dtype(dt, target_vec, "target_vec");
            for (const auto& pair : {std::pair{&seg_a, "seg_a"}, std::pair{&seg_b, "seg_b"},
                                     std::pair{&end_a, "end_a"}, std::pair{&end_b, "end_b"},
                                     std::pair{&ray_dir, "ray_dir"}, std::pair{&src_rc2, "src_rc2"}}) {
                require_matching_backend(backend, *pair.first, pair.second);
                require_matching_dtype(dt, *pair.first, pair.second);
            }
            if (target_rc2.has_value()) {
                require_1d_len(*target_rc2, nt, "target_rc2");
                require_matching_backend(backend, *target_rc2, "target_rc2");
                require_matching_dtype(dt, *target_rc2, "target_rc2");
            }
            if (weight.has_value()) {
                require_1d_len(*weight, ns, "weight");
                require_matching_backend(backend, *weight, "weight");
                require_matching_dtype(dt, *weight, "weight");
            }
            tenuon::core::Index n_cols = ns;
            const bool has_adj = adj_matrix.has_value();
            if (has_adj) {
                require_c_contiguous(*adj_matrix, "adj_matrix");
                if (adj_matrix->ndim() != 2 || static_cast<tenuon::core::Index>(adj_matrix->shape(0)) != nt) {
                    throw nb::value_error("adj_matrix must have shape (N_t, n_cols)");
                }
                n_cols = tenuon::core::checked_index(adj_matrix->shape(1), "adj_matrix");
                require_matching_backend(backend, *adj_matrix, "adj_matrix");
                require_matching_dtype(dt, *adj_matrix, "adj_matrix");
            }
            check_opt_idx(src_group, backend, ns, "src_group");
            check_opt_idx(target_group, backend, nt, "target_group");
            check_opt_idx(target_id, backend, nt, "target_id");
            check_opt_idx(src_id, backend, ns, "src_id");
            check_opt_idx(target_edge, backend, nt, "target_edge");
            check_opt_idx(edge_a, backend, ns, "edge_a");
            check_opt_idx(edge_b, backend, ns, "edge_b");
            check_opt_idx(col_index, backend, ns, "col_index");
            if (node_a.has_value() != node_b.has_value()) {
                throw nb::value_error("node_a and node_b must both be provided or both be None");
            }
            if (node_a.has_value()) {
                require_vec3_array(*node_a, "node_a");
                require_vec3_array(*node_b, "node_b");
                if (static_cast<tenuon::core::Index>(node_a->shape(0)) != ns ||
                    static_cast<tenuon::core::Index>(node_b->shape(0)) != ns) {
                    throw nb::value_error("node_a and node_b must have shape (N_s, 3)");
                }
                require_matching_backend(backend, *node_a, "node_a");
                require_matching_backend(backend, *node_b, "node_b");
                require_matching_dtype(dt, *node_a, "node_a");
                require_matching_dtype(dt, *node_b, "node_b");
                check_opt_flag(node_flags, backend, ns, "node_flags");
                check_opt_idx(edge_ka, backend, ns, "edge_ka");
                check_opt_idx(edge_kb, backend, ns, "edge_kb");
                if (!g_node_a.has_value() || !g_node_b.has_value()) {
                    throw nb::value_error("g_node_a and g_node_b are required when node_a/node_b are provided");
                }
                require_vec3_array(*g_node_a, "g_node_a");
                require_vec3_array(*g_node_b, "g_node_b");
                if (static_cast<tenuon::core::Index>(g_node_a->shape(0)) != ns ||
                    static_cast<tenuon::core::Index>(g_node_b->shape(0)) != ns) {
                    throw nb::value_error("g_node_a and g_node_b must have shape (N_s, 3)");
                }
                require_matching_backend(backend, *g_node_a, "g_node_a");
                require_matching_backend(backend, *g_node_b, "g_node_b");
                require_matching_dtype(dt, *g_node_a, "g_node_a");
                require_matching_dtype(dt, *g_node_b, "g_node_b");
            }
            if (chain_end_a.has_value() != chain_end_b.has_value()) {
                throw nb::value_error("chain_end_a and chain_end_b must both be provided or both be None");
            }
            if (chain_end_a.has_value()) {
                require_vec3_array(*chain_end_a, "chain_end_a");
                require_vec3_array(*chain_end_b, "chain_end_b");
                if (static_cast<tenuon::core::Index>(chain_end_a->shape(0)) != ns ||
                    static_cast<tenuon::core::Index>(chain_end_b->shape(0)) != ns) {
                    throw nb::value_error("chain_end_a and chain_end_b must have shape (N_s, 3)");
                }
                require_matching_backend(backend, *chain_end_a, "chain_end_a");
                require_matching_backend(backend, *chain_end_b, "chain_end_b");
                require_matching_dtype(dt, *chain_end_a, "chain_end_a");
                require_matching_dtype(dt, *chain_end_b, "chain_end_b");
                check_opt_flag(chain_next, backend, ns, "chain_next");
                if (!g_chain_end_a.has_value() || !g_chain_end_b.has_value()) {
                    throw nb::value_error("g_chain_end_a and g_chain_end_b are required when chain_end_a/b are provided");
                }
                require_vec3_array(*g_chain_end_a, "g_chain_end_a");
                require_vec3_array(*g_chain_end_b, "g_chain_end_b");
                if (static_cast<tenuon::core::Index>(g_chain_end_a->shape(0)) != ns ||
                    static_cast<tenuon::core::Index>(g_chain_end_b->shape(0)) != ns) {
                    throw nb::value_error("g_chain_end_a and g_chain_end_b must have shape (N_s, 3)");
                }
                require_matching_backend(backend, *g_chain_end_a, "g_chain_end_a");
                require_matching_backend(backend, *g_chain_end_b, "g_chain_end_b");
                require_matching_dtype(dt, *g_chain_end_a, "g_chain_end_a");
                require_matching_dtype(dt, *g_chain_end_b, "g_chain_end_b");
            }
            auto require_vec3_len = [](const auto& arr, tenuon::core::Index expected, const char* name) {
                require_vec3_array(arr, name);
                if (static_cast<tenuon::core::Index>(arr.shape(0)) != expected) {
                    throw nb::value_error(
                        (std::string(name) + " must have shape (" +
                         std::to_string(expected) + ", 3)").c_str());
                }
            };
            require_vec3_len(g_targets, nt, "g_targets");
            require_vec3_len(g_vec, nt, "g_vec");
            require_vec3_len(g_seg_a, ns, "g_seg_a");
            require_vec3_len(g_seg_b, ns, "g_seg_b");
            require_vec3_len(g_end_a, ns, "g_end_a");
            require_vec3_len(g_end_b, ns, "g_end_b");
            require_vec3_len(g_ray_dir, ns, "g_ray_dir");
            for (const auto& pair : {std::pair{&g_targets, "g_targets"}, std::pair{&g_vec, "g_vec"},
                                     std::pair{&g_seg_a, "g_seg_a"}, std::pair{&g_seg_b, "g_seg_b"},
                                     std::pair{&g_end_a, "g_end_a"}, std::pair{&g_end_b, "g_end_b"},
                                     std::pair{&g_ray_dir, "g_ray_dir"}}) {
                require_matching_backend(backend, *pair.first, pair.second);
                require_matching_dtype(dt, *pair.first, pair.second);
            }
            require_1d_len(g_target_rc2, nt, "g_target_rc2");
            require_1d_len(g_src_rc2, ns, "g_src_rc2");
            require_1d_len(g_weight, ns, "g_weight");
            for (const auto& pair : {std::pair{&g_target_rc2, "g_target_rc2"},
                                     std::pair{&g_src_rc2, "g_src_rc2"},
                                     std::pair{&g_weight, "g_weight"}}) {
                require_matching_backend(backend, *pair.first, pair.second);
                require_matching_dtype(dt, *pair.first, pair.second);
            }

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                tenuon::ops::MaskedTargetView<Real> tv{};
                tv.pos = static_cast<const Real*>(targets.data());
                tv.vec = static_cast<const Real*>(target_vec.data());
                tv.target_rc2 = target_rc2.has_value() ? static_cast<const Real*>(target_rc2->data()) : nullptr;
                if (target_group.has_value()) {
                    if (is_int32(target_group->dtype())) tv.target_group = static_cast<const std::int32_t*>(target_group->data());
                    else tv.target_group_i64 = static_cast<const std::int64_t*>(target_group->data());
                }
                if (target_id.has_value()) {
                    if (is_int32(target_id->dtype())) tv.target_id = static_cast<const std::int32_t*>(target_id->data());
                    else tv.target_id_i64 = static_cast<const std::int64_t*>(target_id->data());
                }
                if (target_edge.has_value()) {
                    if (is_int32(target_edge->dtype())) tv.target_edge = static_cast<const std::int32_t*>(target_edge->data());
                    else tv.target_edge_i64 = static_cast<const std::int64_t*>(target_edge->data());
                }
                tv.use_cross_group = use_cross_group;
                tv.size = nt;

                tenuon::ops::MaskedPolylineView<Real> sv{};
                sv.seg_a = static_cast<const Real*>(seg_a.data());
                sv.seg_b = static_cast<const Real*>(seg_b.data());
                sv.end_a = static_cast<const Real*>(end_a.data());
                sv.end_b = static_cast<const Real*>(end_b.data());
                sv.ray_dir = static_cast<const Real*>(ray_dir.data());
                sv.src_rc2 = static_cast<const Real*>(src_rc2.data());
                sv.weight = weight.has_value() ? static_cast<const Real*>(weight->data()) : nullptr;
                if (src_group.has_value()) {
                    if (is_int32(src_group->dtype())) sv.src_group = static_cast<const std::int32_t*>(src_group->data());
                    else sv.src_group_i64 = static_cast<const std::int64_t*>(src_group->data());
                }
                if (src_id.has_value()) {
                    if (is_int32(src_id->dtype())) sv.src_id = static_cast<const std::int32_t*>(src_id->data());
                    else sv.src_id_i64 = static_cast<const std::int64_t*>(src_id->data());
                }
                if (edge_a.has_value()) {
                    if (is_int32(edge_a->dtype())) sv.edge_a = static_cast<const std::int32_t*>(edge_a->data());
                    else sv.edge_a_i64 = static_cast<const std::int64_t*>(edge_a->data());
                }
                if (edge_b.has_value()) {
                    if (is_int32(edge_b->dtype())) sv.edge_b = static_cast<const std::int32_t*>(edge_b->data());
                    else sv.edge_b_i64 = static_cast<const std::int64_t*>(edge_b->data());
                }
                if (col_index.has_value()) {
                    if (is_int32(col_index->dtype())) sv.col_index = static_cast<const std::int32_t*>(col_index->data());
                    else sv.col_index_i64 = static_cast<const std::int64_t*>(col_index->data());
                }
                if (node_a.has_value()) {
                    sv.node_a = static_cast<const Real*>(node_a->data());
                    sv.node_b = static_cast<const Real*>(node_b->data());
                    if (node_flags.has_value()) {
                        if (is_i8_or_bool(node_flags->dtype())) sv.node_flags = static_cast<const std::int8_t*>(node_flags->data());
                        else sv.node_flags_i64 = static_cast<const std::int64_t*>(node_flags->data());
                    }
                    if (edge_ka.has_value()) {
                        if (is_int32(edge_ka->dtype())) sv.edge_ka = static_cast<const std::int32_t*>(edge_ka->data());
                        else sv.edge_ka_i64 = static_cast<const std::int64_t*>(edge_ka->data());
                    }
                    if (edge_kb.has_value()) {
                        if (is_int32(edge_kb->dtype())) sv.edge_kb = static_cast<const std::int32_t*>(edge_kb->data());
                        else sv.edge_kb_i64 = static_cast<const std::int64_t*>(edge_kb->data());
                    }
                }
                if (chain_end_a.has_value()) {
                    sv.chain_end_a = static_cast<const Real*>(chain_end_a->data());
                    sv.chain_end_b = static_cast<const Real*>(chain_end_b->data());
                    if (chain_next.has_value()) {
                        if (is_i8_or_bool(chain_next->dtype())) sv.chain_next = static_cast<const std::int8_t*>(chain_next->data());
                        else sv.chain_next_i64 = static_cast<const std::int64_t*>(chain_next->data());
                    }
                }
                sv.size = ns;

                tenuon::ops::PolylineVjpOut<Real> vo{
                    static_cast<Real*>(g_targets.data()),
                    static_cast<Real*>(g_vec.data()),
                    static_cast<Real*>(g_target_rc2.data()),
                    static_cast<Real*>(g_seg_a.data()),
                    static_cast<Real*>(g_seg_b.data()),
                    static_cast<Real*>(g_end_a.data()),
                    static_cast<Real*>(g_end_b.data()),
                    static_cast<Real*>(g_ray_dir.data()),
                    static_cast<Real*>(g_src_rc2.data()),
                    static_cast<Real*>(g_weight.data()),
                    g_node_a.has_value() ? static_cast<Real*>(g_node_a->data()) : nullptr,
                    g_node_b.has_value() ? static_cast<Real*>(g_node_b->data()) : nullptr,
                    g_chain_end_a.has_value() ? static_cast<Real*>(g_chain_end_a->data()) : nullptr,
                    g_chain_end_b.has_value() ? static_cast<Real*>(g_chain_end_b->data()) : nullptr,
                };
                const Real* adj_ptr = has_adj ? static_cast<const Real*>(adj_matrix->data()) : nullptr;
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_biot_savart_open_polyline_vjp_cpu<Real>(
                        tv, sv, adj_ptr, n_cols, has_adj, vo, num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    tenuon::ops::launch_biot_savart_open_polyline_vjp_cuda<Real>(
                        tv, sv, adj_ptr, n_cols, has_adj, vo,
                        resolve_gpu_stream_for_py(stream, backend, "biot_savart_open_polyline_vjp"));
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("targets"),
        nb::arg("target_vec"),
        nb::arg("seg_a"),
        nb::arg("seg_b"),
        nb::arg("end_a"),
        nb::arg("end_b"),
        nb::arg("ray_dir"),
        nb::arg("src_rc2"),
        nb::arg("target_rc2") = nb::none(),
        nb::arg("src_group") = nb::none(),
        nb::arg("target_group") = nb::none(),
        nb::arg("target_id") = nb::none(),
        nb::arg("src_id") = nb::none(),
        nb::arg("target_edge") = nb::none(),
        nb::arg("edge_a") = nb::none(),
        nb::arg("edge_b") = nb::none(),
        nb::arg("weight") = nb::none(),
        nb::arg("col_index") = nb::none(),
        nb::arg("adj_matrix") = nb::none(),
        nb::arg("node_a") = nb::none(),
        nb::arg("node_b") = nb::none(),
        nb::arg("node_flags") = nb::none(),
        nb::arg("edge_ka") = nb::none(),
        nb::arg("edge_kb") = nb::none(),
        nb::arg("chain_end_a") = nb::none(),
        nb::arg("chain_end_b") = nb::none(),
        nb::arg("chain_next") = nb::none(),
        nb::arg("use_cross_group") = false,
        nb::arg("g_targets"),
        nb::arg("g_vec"),
        nb::arg("g_target_rc2"),
        nb::arg("g_seg_a"),
        nb::arg("g_seg_b"),
        nb::arg("g_end_a"),
        nb::arg("g_end_b"),
        nb::arg("g_ray_dir"),
        nb::arg("g_src_rc2"),
        nb::arg("g_weight"),
        nb::arg("g_node_a") = nb::none(),
        nb::arg("g_node_b") = nb::none(),
        nb::arg("g_chain_end_a") = nb::none(),
        nb::arg("g_chain_end_b") = nb::none(),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "biot_savart_2d_proj_vjp_into",
        [](
            const nb::ndarray<nb::ro>& targets,
            const nb::ndarray<nb::ro>& normals,
            const nb::ndarray<nb::ro>& sources,
            const nb::ndarray<nb::ro>& strength,
            std::tuple<double, double, double> axis,
            const std::optional<nb::ndarray<nb::ro>>& rc2_arr,
            double rc2_scalar,
            const std::optional<nb::ndarray<nb::ro>>& src_group,
            const std::optional<nb::ndarray<nb::ro>>& target_group,
            const std::optional<nb::ndarray<nb::ro>>& target_rc2,
            bool use_cross_group,
            const nb::ndarray<nb::ro>& adj_out,
            const nb::ndarray<>& g_targets,
            const nb::ndarray<>& g_normals,
            const nb::ndarray<>& g_target_rc2,
            const nb::ndarray<>& g_sources,
            const nb::ndarray<>& g_weight,
            const nb::ndarray<>& g_src_rc2,
            const nb::ndarray<>& g_axis,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_vec3_array(targets, "targets");
            require_vec3_array(normals, "normals");
            require_vec3_array(sources, "sources");
            require_c_contiguous(strength, "strength");
            require_c_contiguous(adj_out, "adj_out");
            tenuon::core::validate_num_threads(num_threads);

            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            const auto ns = tenuon::core::checked_index(sources.shape(0), "sources");
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            if (static_cast<tenuon::core::Index>(normals.shape(0)) != nt) {
                throw nb::value_error("normals must have shape (N_t, 3)");
            }
            require_1d_len(strength, ns, "strength");
            require_1d_len(adj_out, nt, "adj_out");
            for (const auto& pair : {std::pair{&normals, "normals"}, std::pair{&sources, "sources"},
                                     std::pair{&strength, "strength"}, std::pair{&adj_out, "adj_out"}}) {
                require_matching_backend(backend, *pair.first, pair.second);
                require_matching_dtype(dt, *pair.first, pair.second);
            }
            if (rc2_arr.has_value()) {
                require_1d_len(*rc2_arr, ns, "rc2_arr");
                require_matching_backend(backend, *rc2_arr, "rc2_arr");
                require_matching_dtype(dt, *rc2_arr, "rc2_arr");
            }
            const nb::ndarray<nb::ro>* sg_ptr = nullptr;
            const nb::ndarray<nb::ro>* tg_ptr = nullptr;
            const nb::ndarray<nb::ro>* tr_ptr = nullptr;
            validate_optional_group_arrays(
                backend, dt, nt, ns, src_group, target_group, target_rc2, use_cross_group,
                sg_ptr, tg_ptr, tr_ptr);
            auto require_vec3_len = [](const auto& arr, tenuon::core::Index expected, const char* name) {
                require_vec3_array(arr, name);
                if (static_cast<tenuon::core::Index>(arr.shape(0)) != expected) {
                    throw nb::value_error(
                        (std::string(name) + " must have shape (" +
                         std::to_string(expected) + ", 3)").c_str());
                }
            };
            require_vec3_len(g_targets, nt, "g_targets");
            require_vec3_len(g_normals, nt, "g_normals");
            require_vec3_len(g_sources, ns, "g_sources");
            require_1d_len(g_target_rc2, nt, "g_target_rc2");
            require_1d_len(g_weight, ns, "g_weight");
            require_1d_len(g_src_rc2, ns, "g_src_rc2");
            require_1d_len(g_axis, 3, "g_axis");
            for (const auto& pair : {std::pair{&g_targets, "g_targets"}, std::pair{&g_normals, "g_normals"},
                                     std::pair{&g_target_rc2, "g_target_rc2"}, std::pair{&g_sources, "g_sources"},
                                     std::pair{&g_weight, "g_weight"}, std::pair{&g_src_rc2, "g_src_rc2"},
                                     std::pair{&g_axis, "g_axis"}}) {
                require_matching_backend(backend, *pair.first, pair.second);
                require_matching_dtype(dt, *pair.first, pair.second);
            }

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                tenuon::ops::OrientedTargetView<Real> tv{
                    static_cast<const Real*>(targets.data()),
                    static_cast<const Real*>(normals.data()),
                    nt,
                };
                tenuon::ops::Line2DSourceView<Real> sv{
                    static_cast<const Real*>(sources.data()),
                    static_cast<const Real*>(strength.data()),
                    rc2_arr.has_value() ? static_cast<const Real*>(rc2_arr->data()) : nullptr,
                    static_cast<Real>(rc2_scalar),
                    (sg_ptr != nullptr && is_int32(sg_ptr->dtype()))
                        ? static_cast<const std::int32_t*>(sg_ptr->data())
                        : nullptr,
                    ns,
                    (sg_ptr != nullptr && is_int64(sg_ptr->dtype()))
                        ? static_cast<const std::int64_t*>(sg_ptr->data())
                        : nullptr,
                };
                tenuon::ops::TargetCoreView<Real> tcv{
                    (tg_ptr != nullptr && is_int32(tg_ptr->dtype()))
                        ? static_cast<const std::int32_t*>(tg_ptr->data())
                        : nullptr,
                    tr_ptr != nullptr ? static_cast<const Real*>(tr_ptr->data()) : nullptr,
                    use_cross_group,
                    (tg_ptr != nullptr && is_int64(tg_ptr->dtype()))
                        ? static_cast<const std::int64_t*>(tg_ptr->data())
                        : nullptr,
                };
                tenuon::core::Vec3<Real> ax{
                    static_cast<Real>(std::get<0>(axis)),
                    static_cast<Real>(std::get<1>(axis)),
                    static_cast<Real>(std::get<2>(axis)),
                };
                tenuon::ops::Proj2DVjpOut<Real> vo{
                    static_cast<Real*>(g_targets.data()),
                    static_cast<Real*>(g_normals.data()),
                    static_cast<Real*>(g_target_rc2.data()),
                    static_cast<Real*>(g_sources.data()),
                    static_cast<Real*>(g_weight.data()),
                    static_cast<Real*>(g_src_rc2.data()),
                    static_cast<Real*>(g_axis.data()),
                };
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_biot_savart_2d_proj_vjp_cpu<Real>(
                        tv, sv, ax, tcv, static_cast<const Real*>(adj_out.data()), vo, num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    tenuon::ops::launch_biot_savart_2d_proj_vjp_cuda<Real>(
                        tv, sv, ax, tcv, static_cast<const Real*>(adj_out.data()), vo,
                        resolve_gpu_stream_for_py(stream, backend, "biot_savart_2d_proj_vjp"));
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("targets"),
        nb::arg("normals"),
        nb::arg("sources"),
        nb::arg("strength"),
        nb::arg("axis"),
        nb::arg("rc2_arr") = nb::none(),
        nb::arg("rc2_scalar") = 0.0,
        nb::arg("src_group") = nb::none(),
        nb::arg("target_group") = nb::none(),
        nb::arg("target_rc2") = nb::none(),
        nb::arg("use_cross_group") = false,
        nb::arg("adj_out"),
        nb::arg("g_targets"),
        nb::arg("g_normals"),
        nb::arg("g_target_rc2"),
        nb::arg("g_sources"),
        nb::arg("g_weight"),
        nb::arg("g_src_rc2"),
        nb::arg("g_axis"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    auto parse_stream_branch_2d = [](const std::string& name) -> tenuon::ops::StreamBranch2D {
        if (name == "neg_normal") return tenuon::ops::StreamBranch2D::NegNormal;
        if (name == "pos_tangent") return tenuon::ops::StreamBranch2D::PosTangent;
        if (name == "global_neg_y") return tenuon::ops::StreamBranch2D::GlobalNegY;
        throw nb::value_error(
            ("Unknown branch '" + name + "'; expected 'neg_normal', 'pos_tangent', or 'global_neg_y'")
                .c_str());
    };

    auto require_2d_points = [](const auto& arr, const char* name) {
        require_c_contiguous(arr, name);
        if (arr.ndim() != 2U || arr.shape(1) != 2U) {
            throw nb::value_error((std::string(name) + " must have shape (N, 2)").c_str());
        }
    };

    auto require_int64_arr = [](const auto& arr, const char* name) {
        require_c_contiguous(arr, name);
        if (arr.dtype().code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int)
            || arr.dtype().bits != 64U) {
            throw nb::value_error((std::string(name) + " must have dtype int64").c_str());
        }
    };

    auto require_bool_arr = [](const auto& arr, const char* name) {
        require_c_contiguous(arr, name);
        const bool ok_bool =
            (arr.dtype().code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool)
             && arr.dtype().bits == 8U)
            || (arr.dtype().code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt)
                && arr.dtype().bits == 8U);
        if (!ok_bool) {
            throw nb::value_error((std::string(name) + " must have dtype bool").c_str());
        }
    };

    m.def(
        "laplace_2d_segment_stream_linear_into",
        [require_2d_points](
            const nb::ndarray<nb::ro>& targets,
            const nb::ndarray<nb::ro>& seg_start,
            const nb::ndarray<nb::ro>& seg_end,
            double mirror_y_sign,
            double clean_eta_tol,
            const nb::ndarray<>& out_1,
            const nb::ndarray<>& out_2,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_2d_points(targets, "targets");
            require_2d_points(seg_start, "seg_start");
            require_2d_points(seg_end, "seg_end");
            require_c_contiguous(out_1, "out_1");
            require_c_contiguous(out_2, "out_2");
            tenuon::core::validate_num_threads(num_threads);
            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            const auto ns = tenuon::core::checked_index(seg_start.shape(0), "seg_start");
            if (static_cast<tenuon::core::Index>(seg_end.shape(0)) != ns) {
                throw nb::value_error("seg_end length must match seg_start length");
            }
            if (out_1.ndim() != 2U || static_cast<tenuon::core::Index>(out_1.shape(0)) != nt
                || static_cast<tenuon::core::Index>(out_1.shape(1)) != ns) {
                throw nb::value_error("out_1 must have shape (N_t, N_s)");
            }
            if (out_2.ndim() != 2U || static_cast<tenuon::core::Index>(out_2.shape(0)) != nt
                || static_cast<tenuon::core::Index>(out_2.shape(1)) != ns) {
                throw nb::value_error("out_2 must have shape (N_t, N_s)");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, seg_start, "seg_start");
            require_matching_backend(backend, seg_end, "seg_end");
            require_matching_backend(backend, out_1, "out_1");
            require_matching_backend(backend, out_2, "out_2");
            require_matching_dtype(dt, seg_start, "seg_start");
            require_matching_dtype(dt, seg_end, "seg_end");
            require_matching_dtype(dt, out_1, "out_1");
            require_matching_dtype(dt, out_2, "out_2");

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_laplace_2d_segment_stream_linear_cpu<Real>(
                        static_cast<const Real*>(targets.data()), nt,
                        static_cast<const Real*>(seg_start.data()),
                        static_cast<const Real*>(seg_end.data()), ns,
                        static_cast<Real>(mirror_y_sign),
                        static_cast<Real>(clean_eta_tol),
                        static_cast<Real*>(out_1.data()),
                        static_cast<Real*>(out_2.data()),
                        num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    tenuon::ops::launch_laplace_2d_segment_stream_linear_cuda<Real>(
                        static_cast<const Real*>(targets.data()), nt,
                        static_cast<const Real*>(seg_start.data()),
                        static_cast<const Real*>(seg_end.data()), ns,
                        static_cast<Real>(mirror_y_sign),
                        static_cast<Real>(clean_eta_tol),
                        static_cast<Real*>(out_1.data()),
                        static_cast<Real*>(out_2.data()),
                        resolve_gpu_stream_for_py(stream, backend, "laplace_2d_segment_stream_linear"));
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("targets"),
        nb::arg("seg_start"),
        nb::arg("seg_end"),
        nb::arg("mirror_y_sign") = 0.0,
        nb::arg("clean_eta_tol") = 1.0e-12,
        nb::arg("out_1"),
        nb::arg("out_2"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "laplace_2d_segment_stream_const_into",
        [require_2d_points, parse_stream_branch_2d](
            const nb::ndarray<nb::ro>& targets,
            const nb::ndarray<nb::ro>& seg_start,
            const nb::ndarray<nb::ro>& seg_end,
            const std::string& branch,
            bool include_theta,
            double mirror_y_sign,
            double clean_eta_tol,
            const nb::ndarray<>& out,
            const tenuon::core::Stream* stream,
            int num_threads) {
            const auto br = parse_stream_branch_2d(branch);
            require_2d_points(targets, "targets");
            require_2d_points(seg_start, "seg_start");
            require_2d_points(seg_end, "seg_end");
            require_c_contiguous(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            const auto ns = tenuon::core::checked_index(seg_start.shape(0), "seg_start");
            if (static_cast<tenuon::core::Index>(seg_end.shape(0)) != ns) {
                throw nb::value_error("seg_end length must match seg_start length");
            }
            if (out.ndim() != 2U || static_cast<tenuon::core::Index>(out.shape(0)) != nt
                || static_cast<tenuon::core::Index>(out.shape(1)) != ns) {
                throw nb::value_error("out must have shape (N_t, N_s)");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, seg_start, "seg_start");
            require_matching_backend(backend, seg_end, "seg_end");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, seg_start, "seg_start");
            require_matching_dtype(dt, seg_end, "seg_end");
            require_matching_dtype(dt, out, "out");

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_laplace_2d_segment_stream_const_cpu<Real>(
                        static_cast<const Real*>(targets.data()), nt,
                        static_cast<const Real*>(seg_start.data()),
                        static_cast<const Real*>(seg_end.data()), ns,
                        br, include_theta,
                        static_cast<Real>(mirror_y_sign),
                        static_cast<Real>(clean_eta_tol),
                        static_cast<Real*>(out.data()),
                        num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    tenuon::ops::launch_laplace_2d_segment_stream_const_cuda<Real>(
                        static_cast<const Real*>(targets.data()), nt,
                        static_cast<const Real*>(seg_start.data()),
                        static_cast<const Real*>(seg_end.data()), ns,
                        br, include_theta,
                        static_cast<Real>(mirror_y_sign),
                        static_cast<Real>(clean_eta_tol),
                        static_cast<Real*>(out.data()),
                        resolve_gpu_stream_for_py(stream, backend, "laplace_2d_segment_stream_const"));
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("targets"),
        nb::arg("seg_start"),
        nb::arg("seg_end"),
        nb::arg("branch") = "neg_normal",
        nb::arg("include_theta") = false,
        nb::arg("mirror_y_sign") = 0.0,
        nb::arg("clean_eta_tol") = 1.0e-12,
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "laplace_2d_segment_velocity_linear_into",
        [require_2d_points](
            const nb::ndarray<nb::ro>& targets,
            const nb::ndarray<nb::ro>& seg_start,
            const nb::ndarray<nb::ro>& seg_end,
            double mirror_y_sign,
            const nb::ndarray<>& out_1,
            const nb::ndarray<>& out_2,
            const tenuon::core::Stream* stream,
            int num_threads,
            double clean_eta_tol) {
            require_2d_points(targets, "targets");
            require_2d_points(seg_start, "seg_start");
            require_2d_points(seg_end, "seg_end");
            require_c_contiguous(out_1, "out_1");
            require_c_contiguous(out_2, "out_2");
            tenuon::core::validate_num_threads(num_threads);
            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            const auto ns = tenuon::core::checked_index(seg_start.shape(0), "seg_start");
            if (static_cast<tenuon::core::Index>(seg_end.shape(0)) != ns) {
                throw nb::value_error("seg_end length must match seg_start length");
            }
            if (out_1.ndim() != 3U || static_cast<tenuon::core::Index>(out_1.shape(0)) != nt
                || out_1.shape(1) != 2U || static_cast<tenuon::core::Index>(out_1.shape(2)) != ns) {
                throw nb::value_error("out_1 must have shape (N_t, 2, N_s)");
            }
            if (out_2.ndim() != 3U || static_cast<tenuon::core::Index>(out_2.shape(0)) != nt
                || out_2.shape(1) != 2U || static_cast<tenuon::core::Index>(out_2.shape(2)) != ns) {
                throw nb::value_error("out_2 must have shape (N_t, 2, N_s)");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, seg_start, "seg_start");
            require_matching_backend(backend, seg_end, "seg_end");
            require_matching_backend(backend, out_1, "out_1");
            require_matching_backend(backend, out_2, "out_2");
            require_matching_dtype(dt, seg_start, "seg_start");
            require_matching_dtype(dt, seg_end, "seg_end");
            require_matching_dtype(dt, out_1, "out_1");
            require_matching_dtype(dt, out_2, "out_2");

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_laplace_2d_segment_velocity_linear_cpu<Real>(
                        static_cast<const Real*>(targets.data()), nt,
                        static_cast<const Real*>(seg_start.data()),
                        static_cast<const Real*>(seg_end.data()), ns,
                        static_cast<Real>(mirror_y_sign),
                        static_cast<Real*>(out_1.data()),
                        static_cast<Real*>(out_2.data()),
                        num_threads,
                        static_cast<Real>(clean_eta_tol));
                } else {
#if TENUON_GPU_ENABLED
                    tenuon::ops::launch_laplace_2d_segment_velocity_linear_cuda<Real>(
                        static_cast<const Real*>(targets.data()), nt,
                        static_cast<const Real*>(seg_start.data()),
                        static_cast<const Real*>(seg_end.data()), ns,
                        static_cast<Real>(mirror_y_sign),
                        static_cast<Real*>(out_1.data()),
                        static_cast<Real*>(out_2.data()),
                        resolve_gpu_stream_for_py(stream, backend, "laplace_2d_segment_velocity_linear"),
                        static_cast<Real>(clean_eta_tol));
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("targets"),
        nb::arg("seg_start"),
        nb::arg("seg_end"),
        nb::arg("mirror_y_sign") = 0.0,
        nb::arg("out_1"),
        nb::arg("out_2"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0,
        nb::arg("clean_eta_tol") = 1.0e-12);

    m.def(
        "laplace_2d_segment_velocity_const_into",
        [require_2d_points](
            const nb::ndarray<nb::ro>& targets,
            const nb::ndarray<nb::ro>& seg_start,
            const nb::ndarray<nb::ro>& seg_end,
            double mirror_y_sign,
            double clean_eta_tol,
            const nb::ndarray<>& out,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_2d_points(targets, "targets");
            require_2d_points(seg_start, "seg_start");
            require_2d_points(seg_end, "seg_end");
            require_c_contiguous(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            const auto ns = tenuon::core::checked_index(seg_start.shape(0), "seg_start");
            if (static_cast<tenuon::core::Index>(seg_end.shape(0)) != ns) {
                throw nb::value_error("seg_end length must match seg_start length");
            }
            if (out.ndim() != 3U || static_cast<tenuon::core::Index>(out.shape(0)) != nt
                || out.shape(1) != 2U || static_cast<tenuon::core::Index>(out.shape(2)) != ns) {
                throw nb::value_error("out must have shape (N_t, 2, N_s)");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, seg_start, "seg_start");
            require_matching_backend(backend, seg_end, "seg_end");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, seg_start, "seg_start");
            require_matching_dtype(dt, seg_end, "seg_end");
            require_matching_dtype(dt, out, "out");

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_laplace_2d_segment_velocity_const_cpu<Real>(
                        static_cast<const Real*>(targets.data()), nt,
                        static_cast<const Real*>(seg_start.data()),
                        static_cast<const Real*>(seg_end.data()), ns,
                        static_cast<Real>(mirror_y_sign),
                        static_cast<Real>(clean_eta_tol),
                        static_cast<Real*>(out.data()),
                        num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    tenuon::ops::launch_laplace_2d_segment_velocity_const_cuda<Real>(
                        static_cast<const Real*>(targets.data()), nt,
                        static_cast<const Real*>(seg_start.data()),
                        static_cast<const Real*>(seg_end.data()), ns,
                        static_cast<Real>(mirror_y_sign),
                        static_cast<Real>(clean_eta_tol),
                        static_cast<Real*>(out.data()),
                        resolve_gpu_stream_for_py(stream, backend, "laplace_2d_segment_velocity_const"));
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("targets"),
        nb::arg("seg_start"),
        nb::arg("seg_end"),
        nb::arg("mirror_y_sign") = 0.0,
        nb::arg("clean_eta_tol") = 1.0e-12,
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "laplace_2d_segment_velocity_eval_into",
        [require_2d_points](
            const nb::ndarray<nb::ro>& targets,
            const nb::ndarray<nb::ro>& seg_start,
            const nb::ndarray<nb::ro>& seg_end,
            const nb::ndarray<nb::ro>* strength_1,
            const nb::ndarray<nb::ro>* strength_2,
            const nb::ndarray<nb::ro>* const_strength,
            double mirror_y_linear_sign,
            double mirror_y_const_sign,
            double clean_eta_tol,
            const nb::ndarray<>& out,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_2d_points(targets, "targets");
            require_2d_points(seg_start, "seg_start");
            require_2d_points(seg_end, "seg_end");
            require_2d_points(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            const auto nt = tenuon::core::checked_index(targets.shape(0), "targets");
            const auto ns = tenuon::core::checked_index(seg_start.shape(0), "seg_start");
            if (static_cast<tenuon::core::Index>(seg_end.shape(0)) != ns) {
                throw nb::value_error("seg_end length must match seg_start length");
            }
            if (static_cast<tenuon::core::Index>(out.shape(0)) != nt) {
                throw nb::value_error("out must have shape (N_t, 2)");
            }
            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, seg_start, "seg_start");
            require_matching_backend(backend, seg_end, "seg_end");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, seg_start, "seg_start");
            require_matching_dtype(dt, seg_end, "seg_end");
            require_matching_dtype(dt, out, "out");
            const bool has_s1 = (strength_1 != nullptr && strength_1->is_valid());
            const bool has_s2 = (strength_2 != nullptr && strength_2->is_valid());
            const bool has_sc = (const_strength != nullptr && const_strength->is_valid());
            if (has_s1) {
                require_1d_len(*strength_1, static_cast<std::size_t>(ns), "strength_1");
                require_matching_backend(backend, *strength_1, "strength_1");
                require_matching_dtype(dt, *strength_1, "strength_1");
            }
            if (has_s2) {
                require_1d_len(*strength_2, static_cast<std::size_t>(ns), "strength_2");
                require_matching_backend(backend, *strength_2, "strength_2");
                require_matching_dtype(dt, *strength_2, "strength_2");
            }
            if (has_sc) {
                require_1d_len(*const_strength, static_cast<std::size_t>(ns), "const_strength");
                require_matching_backend(backend, *const_strength, "const_strength");
                require_matching_dtype(dt, *const_strength, "const_strength");
            }

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                const Real* s1 = has_s1 ? static_cast<const Real*>(strength_1->data()) : nullptr;
                const Real* s2 = has_s2 ? static_cast<const Real*>(strength_2->data()) : nullptr;
                const Real* sc = has_sc ? static_cast<const Real*>(const_strength->data()) : nullptr;
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_laplace_2d_segment_velocity_eval_cpu<Real>(
                        static_cast<const Real*>(targets.data()), nt,
                        static_cast<const Real*>(seg_start.data()),
                        static_cast<const Real*>(seg_end.data()), ns,
                        s1, s2, sc,
                        static_cast<Real>(mirror_y_linear_sign),
                        static_cast<Real>(mirror_y_const_sign),
                        static_cast<Real>(clean_eta_tol),
                        static_cast<Real*>(out.data()),
                        num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    tenuon::ops::launch_laplace_2d_segment_velocity_eval_cuda<Real>(
                        static_cast<const Real*>(targets.data()), nt,
                        static_cast<const Real*>(seg_start.data()),
                        static_cast<const Real*>(seg_end.data()), ns,
                        s1, s2, sc,
                        static_cast<Real>(mirror_y_linear_sign),
                        static_cast<Real>(mirror_y_const_sign),
                        static_cast<Real>(clean_eta_tol),
                        static_cast<Real*>(out.data()),
                        resolve_gpu_stream_for_py(stream, backend, "laplace_2d_segment_velocity_eval"));
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("targets"),
        nb::arg("seg_start"),
        nb::arg("seg_end"),
        nb::arg("strength_1") = nb::none(),
        nb::arg("strength_2") = nb::none(),
        nb::arg("const_strength") = nb::none(),
        nb::arg("mirror_y_linear_sign") = 0.0,
        nb::arg("mirror_y_const_sign") = 0.0,
        nb::arg("clean_eta_tol") = 1.0e-12,
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "block3_schur_reduce_into",
        [require_int64_arr, require_bool_arr](
            const nb::ndarray<nb::ro>& jac,
            const nb::ndarray<nb::ro>& rhs,
            const nb::ndarray<nb::ro>& order,
            const nb::ndarray<nb::ro>& parents,
            const nb::ndarray<>& a,
            const nb::ndarray<>& b,
            const nb::ndarray<>& bad,
            const nb::ndarray<>& pivots,
            const nb::ndarray<>& scale,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_c_contiguous(jac, "jac");
            require_c_contiguous(rhs, "rhs");
            require_int64_arr(order, "order");
            require_int64_arr(parents, "parents");
            require_c_contiguous(a, "a");
            require_c_contiguous(b, "b");
            require_bool_arr(bad, "bad");
            require_int64_arr(pivots, "pivots");
            require_c_contiguous(scale, "scale");
            tenuon::core::validate_num_threads(num_threads);
            if (jac.ndim() != 3U || rhs.ndim() != 2U || order.ndim() != 2U || parents.ndim() != 3U) {
                throw nb::value_error("Invalid ranks for block3_schur_reduce");
            }
            const auto batch = tenuon::core::checked_index(rhs.shape(0), "rhs");
            const auto n3 = tenuon::core::checked_index(rhs.shape(1), "rhs");
            if (n3 % 3 != 0) {
                throw nb::value_error("rhs.shape[1] must be divisible by 3");
            }
            const auto n = n3 / 3;
            auto check_shape = [](const auto& arr, const char* name, std::initializer_list<std::size_t> expected) {
                if (arr.ndim() != expected.size()) {
                    throw nb::value_error((std::string(name) + " has unexpected rank").c_str());
                }
                std::size_t idx = 0;
                for (std::size_t dim : expected) {
                    if (arr.shape(idx) != dim) {
                        throw nb::value_error((std::string(name) + " has unexpected shape").c_str());
                    }
                    ++idx;
                }
            };
            const auto bu = static_cast<std::size_t>(batch);
            const auto nu = static_cast<std::size_t>(n);
            const auto n3u = static_cast<std::size_t>(n3);
            check_shape(jac, "jac", {bu, n3u, n3u});
            check_shape(order, "order", {bu, nu});
            check_shape(parents, "parents", {bu, nu, 2U});
            check_shape(a, "a", {3U, bu, nu, nu});
            check_shape(b, "b", {3U, bu, nu});
            check_shape(bad, "bad", {bu});
            check_shape(pivots, "pivots", {bu, nu, 2U});
            check_shape(scale, "scale", {bu, nu, 2U, 3U});
            const auto backend = backend_from_dlpack(jac, "jac");
            const auto dt = jac.dtype();
            require_matching_backend(backend, rhs, "rhs");
            require_matching_backend(backend, order, "order");
            require_matching_backend(backend, parents, "parents");
            require_matching_backend(backend, a, "a");
            require_matching_backend(backend, b, "b");
            require_matching_backend(backend, bad, "bad");
            require_matching_backend(backend, pivots, "pivots");
            require_matching_backend(backend, scale, "scale");
            require_matching_dtype(dt, rhs, "rhs");
            require_matching_dtype(dt, a, "a");
            require_matching_dtype(dt, b, "b");
            require_matching_dtype(dt, scale, "scale");

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_block3_schur_reduce_cpu<Real>(
                        static_cast<const Real*>(jac.data()),
                        static_cast<const Real*>(rhs.data()),
                        static_cast<const std::int64_t*>(order.data()),
                        static_cast<const std::int64_t*>(parents.data()),
                        batch, n,
                        static_cast<Real*>(a.data()),
                        static_cast<Real*>(b.data()),
                        static_cast<bool*>(bad.data()),
                        static_cast<std::int64_t*>(pivots.data()),
                        static_cast<Real*>(scale.data()),
                        num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    tenuon::ops::launch_block3_schur_reduce_cuda<Real>(
                        static_cast<const Real*>(jac.data()),
                        static_cast<const Real*>(rhs.data()),
                        static_cast<const std::int64_t*>(order.data()),
                        static_cast<const std::int64_t*>(parents.data()),
                        batch, n,
                        static_cast<Real*>(a.data()),
                        static_cast<Real*>(b.data()),
                        static_cast<bool*>(bad.data()),
                        static_cast<std::int64_t*>(pivots.data()),
                        static_cast<Real*>(scale.data()),
                        resolve_gpu_stream_for_py(stream, backend, "block3_schur_reduce"));
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("jac"),
        nb::arg("rhs"),
        nb::arg("order"),
        nb::arg("parents"),
        nb::arg("a"),
        nb::arg("b"),
        nb::arg("bad"),
        nb::arg("pivots"),
        nb::arg("scale"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "block3_schur_rhs_reduce_into",
        [require_int64_arr, require_bool_arr](
            const nb::ndarray<nb::ro>& jac,
            const nb::ndarray<nb::ro>& rhs,
            const nb::ndarray<nb::ro>& order,
            const nb::ndarray<nb::ro>& parents,
            const nb::ndarray<nb::ro>& b0,
            const nb::ndarray<nb::ro>& bad,
            const nb::ndarray<nb::ro>& pivots,
            const nb::ndarray<nb::ro>& scale,
            const nb::ndarray<>& b,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_c_contiguous(jac, "jac");
            require_c_contiguous(rhs, "rhs");
            require_int64_arr(order, "order");
            require_int64_arr(parents, "parents");
            require_c_contiguous(b0, "b0");
            require_bool_arr(bad, "bad");
            require_int64_arr(pivots, "pivots");
            require_c_contiguous(scale, "scale");
            require_c_contiguous(b, "b");
            tenuon::core::validate_num_threads(num_threads);
            if (rhs.ndim() != 2U) {
                throw nb::value_error("rhs must have shape (B, 3*N)");
            }
            const auto batch = tenuon::core::checked_index(rhs.shape(0), "rhs");
            const auto n3 = tenuon::core::checked_index(rhs.shape(1), "rhs");
            if (n3 % 3 != 0) {
                throw nb::value_error("rhs.shape[1] must be divisible by 3");
            }
            const auto n = n3 / 3;
            auto check_shape = [](const auto& arr, const char* name, std::initializer_list<std::size_t> expected) {
                if (arr.ndim() != expected.size()) {
                    throw nb::value_error((std::string(name) + " has unexpected rank").c_str());
                }
                std::size_t idx = 0;
                for (std::size_t dim : expected) {
                    if (arr.shape(idx) != dim) {
                        throw nb::value_error((std::string(name) + " has unexpected shape").c_str());
                    }
                    ++idx;
                }
            };
            const auto bu = static_cast<std::size_t>(batch);
            const auto nu = static_cast<std::size_t>(n);
            const auto n3u = static_cast<std::size_t>(n3);
            check_shape(jac, "jac", {bu, n3u, n3u});
            check_shape(rhs, "rhs", {bu, n3u});
            check_shape(order, "order", {bu, nu});
            check_shape(parents, "parents", {bu, nu, 2U});
            check_shape(b0, "b0", {3U, bu, nu});
            check_shape(bad, "bad", {bu});
            check_shape(pivots, "pivots", {bu, nu, 2U});
            check_shape(scale, "scale", {bu, nu, 2U, 3U});
            check_shape(b, "b", {3U, bu, nu});
            const auto backend = backend_from_dlpack(jac, "jac");
            const auto dt = jac.dtype();
            require_matching_backend(backend, rhs, "rhs");
            require_matching_backend(backend, order, "order");
            require_matching_backend(backend, parents, "parents");
            require_matching_backend(backend, b0, "b0");
            require_matching_backend(backend, bad, "bad");
            require_matching_backend(backend, pivots, "pivots");
            require_matching_backend(backend, scale, "scale");
            require_matching_backend(backend, b, "b");
            require_matching_dtype(dt, rhs, "rhs");
            require_matching_dtype(dt, b0, "b0");
            require_matching_dtype(dt, scale, "scale");
            require_matching_dtype(dt, b, "b");

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_block3_schur_rhs_reduce_cpu<Real>(
                        static_cast<const Real*>(jac.data()),
                        static_cast<const Real*>(rhs.data()),
                        static_cast<const std::int64_t*>(order.data()),
                        static_cast<const std::int64_t*>(parents.data()),
                        static_cast<const Real*>(b0.data()),
                        static_cast<const bool*>(bad.data()),
                        static_cast<const std::int64_t*>(pivots.data()),
                        static_cast<const Real*>(scale.data()),
                        batch, n,
                        static_cast<Real*>(b.data()),
                        num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    tenuon::ops::launch_block3_schur_rhs_reduce_cuda<Real>(
                        static_cast<const Real*>(jac.data()),
                        static_cast<const Real*>(rhs.data()),
                        static_cast<const std::int64_t*>(order.data()),
                        static_cast<const std::int64_t*>(parents.data()),
                        static_cast<const Real*>(b0.data()),
                        static_cast<const bool*>(bad.data()),
                        static_cast<const std::int64_t*>(pivots.data()),
                        static_cast<const Real*>(scale.data()),
                        batch, n,
                        static_cast<Real*>(b.data()),
                        resolve_gpu_stream_for_py(stream, backend, "block3_schur_rhs_reduce"));
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("jac"),
        nb::arg("rhs"),
        nb::arg("order"),
        nb::arg("parents"),
        nb::arg("b0"),
        nb::arg("bad"),
        nb::arg("pivots"),
        nb::arg("scale"),
        nb::arg("b"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "block3_schur_recover_into",
        [require_bool_arr](
            const nb::ndarray<nb::ro>& a,
            const nb::ndarray<nb::ro>& b,
            const nb::ndarray<nb::ro>& x1,
            const nb::ndarray<nb::ro>& bad,
            const nb::ndarray<>& out,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_c_contiguous(a, "a");
            require_c_contiguous(b, "b");
            require_c_contiguous(x1, "x1");
            require_bool_arr(bad, "bad");
            require_c_contiguous(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            if (x1.ndim() != 2U) {
                throw nb::value_error("x1 must have shape (B, N)");
            }
            const auto batch = tenuon::core::checked_index(x1.shape(0), "x1");
            const auto n = tenuon::core::checked_index(x1.shape(1), "x1");
            const auto bu = static_cast<std::size_t>(batch);
            const auto nu = static_cast<std::size_t>(n);
            auto check_shape = [](const auto& arr, const char* name, std::initializer_list<std::size_t> expected) {
                if (arr.ndim() != expected.size()) {
                    throw nb::value_error((std::string(name) + " has unexpected rank").c_str());
                }
                std::size_t idx = 0;
                for (std::size_t dim : expected) {
                    if (arr.shape(idx) != dim) {
                        throw nb::value_error((std::string(name) + " has unexpected shape").c_str());
                    }
                    ++idx;
                }
            };
            check_shape(a, "a", {3U, bu, nu, nu});
            check_shape(b, "b", {3U, bu, nu});
            check_shape(bad, "bad", {bu});
            check_shape(out, "out", {bu, 3U * nu});
            const auto backend = backend_from_dlpack(a, "a");
            const auto dt = a.dtype();
            require_matching_backend(backend, b, "b");
            require_matching_backend(backend, x1, "x1");
            require_matching_backend(backend, bad, "bad");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, b, "b");
            require_matching_dtype(dt, x1, "x1");
            require_matching_dtype(dt, out, "out");

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_block3_schur_recover_cpu<Real>(
                        static_cast<const Real*>(a.data()),
                        static_cast<const Real*>(b.data()),
                        static_cast<const Real*>(x1.data()),
                        static_cast<const bool*>(bad.data()),
                        batch, n,
                        static_cast<Real*>(out.data()),
                        num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    tenuon::ops::launch_block3_schur_recover_cuda<Real>(
                        static_cast<const Real*>(a.data()),
                        static_cast<const Real*>(b.data()),
                        static_cast<const Real*>(x1.data()),
                        static_cast<const bool*>(bad.data()),
                        batch, n,
                        static_cast<Real*>(out.data()),
                        resolve_gpu_stream_for_py(stream, backend, "block3_schur_recover"));
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("a"),
        nb::arg("b"),
        nb::arg("x1"),
        nb::arg("bad"),
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "sparse_dense_chain_update_into",
        [](
            const nb::ndarray<>& jac,
            const nb::ndarray<nb::ro>& ju,
            const nb::ndarray<nb::ro>& dd_dx,
            const nb::ndarray<nb::ro>& dd_du,
            const nb::ndarray<nb::ro>& mat_m,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_c_contiguous(jac, "jac");
            require_c_contiguous(ju, "ju");
            require_c_contiguous(dd_dx, "dd_dx");
            require_c_contiguous(dd_du, "dd_du");
            require_c_contiguous(mat_m, "mat_m");
            tenuon::core::validate_num_threads(num_threads);
            if (jac.ndim() != 3U) {
                throw nb::value_error("jac must have shape (B, 3*N, 3*N)");
            }
            const auto batch = tenuon::core::checked_index(jac.shape(0), "jac");
            const auto n3 = tenuon::core::checked_index(jac.shape(1), "jac");
            if (n3 % 3 != 0) {
                throw nb::value_error("jac.shape[1] must be divisible by 3");
            }
            const auto n = n3 / 3;
            const auto bu = static_cast<std::size_t>(batch);
            const auto nu = static_cast<std::size_t>(n);
            const auto n3u = static_cast<std::size_t>(n3);
            auto check_shape = [](const auto& arr, const char* name, std::initializer_list<std::size_t> expected) {
                if (arr.ndim() != expected.size()) {
                    throw nb::value_error((std::string(name) + " has unexpected rank").c_str());
                }
                std::size_t idx = 0;
                for (std::size_t dim : expected) {
                    if (arr.shape(idx) != dim) {
                        throw nb::value_error((std::string(name) + " has unexpected shape").c_str());
                    }
                    ++idx;
                }
            };
            check_shape(jac, "jac", {bu, n3u, n3u});
            check_shape(ju, "ju", {bu, n3u, nu});
            check_shape(dd_dx, "dd_dx", {bu, nu});
            check_shape(dd_du, "dd_du", {bu, nu});
            check_shape(mat_m, "mat_m", {bu, nu, nu});
            const auto backend = backend_from_dlpack(jac, "jac");
            const auto dt = jac.dtype();
            require_matching_backend(backend, ju, "ju");
            require_matching_backend(backend, dd_dx, "dd_dx");
            require_matching_backend(backend, dd_du, "dd_du");
            require_matching_backend(backend, mat_m, "mat_m");
            require_matching_dtype(dt, ju, "ju");
            require_matching_dtype(dt, dd_dx, "dd_dx");
            require_matching_dtype(dt, dd_du, "dd_du");
            require_matching_dtype(dt, mat_m, "mat_m");

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_sparse_dense_chain_update_cpu<Real>(
                        static_cast<Real*>(jac.data()),
                        static_cast<const Real*>(ju.data()),
                        static_cast<const Real*>(dd_dx.data()),
                        static_cast<const Real*>(dd_du.data()),
                        static_cast<const Real*>(mat_m.data()),
                        batch, n, num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    tenuon::ops::launch_sparse_dense_chain_update_cuda<Real>(
                        static_cast<Real*>(jac.data()),
                        static_cast<const Real*>(ju.data()),
                        static_cast<const Real*>(dd_dx.data()),
                        static_cast<const Real*>(dd_du.data()),
                        static_cast<const Real*>(mat_m.data()),
                        batch, n,
                        resolve_gpu_stream_for_py(stream, backend, "sparse_dense_chain_update"));
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("jac"),
        nb::arg("ju"),
        nb::arg("dd_dx"),
        nb::arg("dd_du"),
        nb::arg("mat_m"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "linear_residual_check_into",
        [require_bool_arr](
            const nb::ndarray<nb::ro>& jac,
            const nb::ndarray<nb::ro>& rhs,
            const nb::ndarray<nb::ro>& step,
            const nb::ndarray<>& ok,
            const tenuon::core::Stream* stream,
            int num_threads) {
            require_c_contiguous(jac, "jac");
            require_c_contiguous(rhs, "rhs");
            require_c_contiguous(step, "step");
            require_bool_arr(ok, "ok");
            tenuon::core::validate_num_threads(num_threads);
            if (rhs.ndim() != 2U) {
                throw nb::value_error("rhs must have shape (B, M)");
            }
            const auto batch = tenuon::core::checked_index(rhs.shape(0), "rhs");
            const auto n3 = tenuon::core::checked_index(rhs.shape(1), "rhs");
            const auto bu = static_cast<std::size_t>(batch);
            const auto n3u = static_cast<std::size_t>(n3);
            if (jac.ndim() != 3U || jac.shape(0) != bu || jac.shape(1) != n3u || jac.shape(2) != n3u) {
                throw nb::value_error("jac must have shape (B, M, M)");
            }
            if (step.ndim() != 2U || step.shape(0) != bu || step.shape(1) != n3u) {
                throw nb::value_error("step must have shape (B, M)");
            }
            if (ok.ndim() != 1U || ok.shape(0) != bu) {
                throw nb::value_error("ok must have shape (B,)");
            }
            const auto backend = backend_from_dlpack(jac, "jac");
            const auto dt = jac.dtype();
            require_matching_backend(backend, rhs, "rhs");
            require_matching_backend(backend, step, "step");
            require_matching_backend(backend, ok, "ok");
            require_matching_dtype(dt, rhs, "rhs");
            require_matching_dtype(dt, step, "step");

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_linear_residual_check_cpu<Real>(
                        static_cast<const Real*>(jac.data()),
                        static_cast<const Real*>(rhs.data()),
                        static_cast<const Real*>(step.data()),
                        batch, n3,
                        static_cast<bool*>(ok.data()),
                        num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    tenuon::ops::launch_linear_residual_check_cuda<Real>(
                        static_cast<const Real*>(jac.data()),
                        static_cast<const Real*>(rhs.data()),
                        static_cast<const Real*>(step.data()),
                        batch, n3,
                        static_cast<bool*>(ok.data()),
                        resolve_gpu_stream_for_py(stream, backend, "linear_residual_check"));
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) run.template operator()<double>();
            else if (is_float32(dt)) run.template operator()<float>();
            else throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
        },
        nb::arg("jac"),
        nb::arg("rhs"),
        nb::arg("step"),
        nb::arg("ok"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);

    m.def(
        "laplace_line_singularity_eval_into",
        [](const nb::ndarray<nb::ro>& targets,
           const nb::ndarray<nb::ro>& sources,
           const nb::ndarray<nb::ro>& monopole,
           const nb::ndarray<nb::ro>& dipole,
           const nb::ndarray<>& out,
           const tenuon::core::Stream* stream,
           int num_threads) {
            require_vec3_array(targets, "targets");
            require_vec3_array(sources, "sources");
            require_vec3_array(dipole, "dipole");
            require_vec3_array(out, "out");
            tenuon::core::validate_num_threads(num_threads);
            const auto ns = static_cast<std::size_t>(sources.shape(0));
            if (dipole.shape(0) != ns) {
                throw nb::value_error("dipole must have the same number of rows as sources");
            }
            if (out.shape(0) != targets.shape(0)) {
                throw nb::value_error("out must have shape (N_t, 3)");
            }
            require_1d_len(monopole, ns, "monopole");

            const auto backend = backend_from_dlpack(targets, "targets");
            const auto dt = targets.dtype();
            require_matching_backend(backend, sources, "sources");
            require_matching_backend(backend, monopole, "monopole");
            require_matching_backend(backend, dipole, "dipole");
            require_matching_backend(backend, out, "out");
            require_matching_dtype(dt, sources, "sources");
            require_matching_dtype(dt, monopole, "monopole");
            require_matching_dtype(dt, dipole, "dipole");
            require_matching_dtype(dt, out, "out");

            const auto n_t = tenuon::core::checked_index(targets.shape(0), "targets");
            const auto n_s = tenuon::core::checked_index(sources.shape(0), "sources");

            nb::gil_scoped_release release;
            auto run = [&]<typename Real>() {
                if (backend == tenuon::core::Backend::Cpu) {
                    tenuon::ops::launch_laplace_line_singularity_eval_cpu<Real>(
                        static_cast<const Real*>(targets.data()),
                        n_t,
                        static_cast<const Real*>(sources.data()),
                        static_cast<const Real*>(monopole.data()),
                        static_cast<const Real*>(dipole.data()),
                        n_s,
                        static_cast<Real*>(out.data()),
                        num_threads);
                } else {
#if TENUON_GPU_ENABLED
                    tenuon::ops::launch_laplace_line_singularity_eval_cuda<Real>(
                        static_cast<const Real*>(targets.data()),
                        n_t,
                        static_cast<const Real*>(sources.data()),
                        static_cast<const Real*>(monopole.data()),
                        static_cast<const Real*>(dipole.data()),
                        n_s,
                        static_cast<Real*>(out.data()),
                        resolve_gpu_stream_for_py(stream, backend, "laplace_line_singularity_eval"));
#else
                    (void)stream;
                    throw std::runtime_error("GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                }
            };
            if (is_float64(dt)) {
                run.template operator()<double>();
            } else if (is_float32(dt)) {
                run.template operator()<float>();
            } else {
                throw std::invalid_argument("Unsupported dtype; expected float32 or float64");
            }
        },
        nb::arg("targets"),
        nb::arg("sources"),
        nb::arg("monopole"),
        nb::arg("dipole"),
        nb::arg("out"),
        nb::arg("stream") = nullptr,
        nb::arg("num_threads") = 0);
}

}  // namespace tenuon::py
