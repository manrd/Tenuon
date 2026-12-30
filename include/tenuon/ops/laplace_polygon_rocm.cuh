// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// ROCm kernels of the planar polygon operators.
//
// One thread holds one polygon in registers and evaluates it for a group of targets. The
// kernel first selects the field of every pair of the group in float32 and stores the
// result in bit masks. Then each thread evaluates its near pairs, its far pairs and the few
// pairs for the reference functions in separate loops. So the threads of a wave execute the
// same field most of the time, and all of them do useful work. On GPUs with slow float64
// units, loops in fixed-point arithmetic evaluate the potentials of most near and far pairs.
//
// laplace_polygon.cuh includes this file after the reference functions.

#include "tenuon/ops/laplace_gpu_launch.hpp"
#include "tenuon/ops/laplace_polygon_fixed.hpp"
#include "tenuon/ops/laplace_polygon_fixed_far.hpp"
#include "tenuon/ops/laplace_polygon_panel.hpp"

namespace tenuon::ops::detail {

/// True for the devices that use fixed-point arithmetic for the potentials. The data-center
/// GPUs have fast float64 units, so they use the float64 functions.
#if defined(__HIP_DEVICE_COMPILE__) && !(defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
inline constexpr bool kFixedPanels = false;
#else
inline constexpr bool kFixedPanels = true;
#endif

/// True when the fixed-point functions supply all quantities kWhat.
template <int kWhat>
inline constexpr bool kFixedPotentials =
    kFixedPanels && (kWhat & (kPanelSingleGrad | kPanelDoubleGrad)) == 0;

/// Options of the polygon evaluation.
struct PanelOptions {
    double far_field_ratio;
    double reg_radius;
    PlaneLimit plane_limit;
    FarFieldMode far_mode;
    int spread = -1;  // Scale margin of the fixed-point near field. The launch functions set it.
};

/// Options with the scale margin for their far-field ratio.
[[nodiscard]] inline PanelOptions with_panel_spread(PanelOptions opt) noexcept {
    opt.spread = fixed_panel_spread(opt.far_field_ratio);
    return opt;
}

/// Weighted polygon sets of one kernel launch.
struct PanelSets {
    static constexpr int kMax = 4;
    const Polygon3DElement<double>* elems[kMax];
    double weight[kMax];
    int count;
};

/// Dense output of the polygon kernels: entry (i, j) is at i row_step + j col_step, and a
/// gradient has three values for each entry. Unused pointers are null.
template <typename OutReal>
struct PanelMatrixOut {
    OutReal* phi_d;
    OutReal* phi_s;
    OutReal* grad;
    std::int64_t row_step;
    std::int64_t col_step;
};

/// Target in shared memory: float64 coordinates, their float32 values and their fixed-point
/// values in units of 2^(E - 61) with the common exponent E of the block. The origin of the
/// fixed-point values is the first target of the block.
struct PanelTarget {
    double x, y, z;
    float xf, yf, zf;
    float size;  // Largest coordinate relative to the origin.
    FixedPoint fixed;
};

/// Origin of the fixed-point coordinates of a block.
[[nodiscard]] __device__ __forceinline__ tenuon::core::Vec3<double> block_origin(const PanelTarget* targets) noexcept {
    return usable_origin(tenuon::core::Vec3<double>{targets[0].x, targets[0].y, targets[0].z});
}

/// Load the `count` targets of a block that start at `first`. The result is the exponent E of the
/// fixed-point values, or kNoFixedScale when the kernel does not use them.
template <int kWhat, int BLOCK_SIZE>
__device__ __forceinline__ int load_panel_targets(
    const tenuon::core::ConstVec3AoS<double>& targets,
    tenuon::core::Index first,
    int count,
    PanelTarget* out) noexcept {
    const int lane = static_cast<int>(threadIdx.x);
    for (int t = lane; t < count; t += BLOCK_SIZE) {
        const tenuon::core::Vec3<double> p = targets.load(first + t);
        out[t].x = p.x;
        out[t].y = p.y;
        out[t].z = p.z;
        out[t].xf = static_cast<float>(p.x);
        out[t].yf = static_cast<float>(p.y);
        out[t].zf = static_cast<float>(p.z);
    }
    __syncthreads();
    int scale = kNoFixedScale;
    if constexpr (kFixedPotentials<kWhat>) {
        using V3 = tenuon::core::Vec3<double>;
        const V3 origin = block_origin(out);
        for (int t = lane; t < count; t += BLOCK_SIZE) {
            out[t].size = relative_size(V3{out[t].x, out[t].y, out[t].z}, origin);
        }
        __syncthreads();
        float size = 0.0F;
        for (int t = 0; t < count; ++t) {
            size = ::fmaxf(size, out[t].size);
        }
        scale = fixed_scale(size);
        for (int t = lane; t < count; t += BLOCK_SIZE) {
            out[t].fixed = fixed_point(V3{out[t].x, out[t].y, out[t].z}, origin, scale);
        }
        __syncthreads();
    }
    return scale;
}

/// Reference values of a pair.
template <int kWhat>
__device__ __forceinline__ void eval_panel_reference(
    const Polygon3DElement<double>& elem,
    const tenuon::core::Vec3<double>& xp,
    const PanelOptions& opt,
    PanelValues& out) noexcept {
    if constexpr ((kWhat & 3) == 3) {
        eval_laplace_polygon_potentials<double>(
            xp, elem, opt.plane_limit, opt.far_field_ratio, opt.far_mode, out.phi_d, out.phi_s);
    } else if constexpr ((kWhat & kPanelDouble) != 0) {
        out.phi_d = eval_laplace_polygon_double_potential<double>(
            xp, elem, opt.plane_limit, opt.far_field_ratio, opt.far_mode);
    } else if constexpr ((kWhat & kPanelSingle) != 0) {
        out.phi_s = eval_laplace_polygon_single_potential<double>(
            xp, elem, opt.plane_limit, opt.far_field_ratio, opt.far_mode);
    }
    if constexpr ((kWhat & kPanelSingleGrad) != 0) {
        out.grad_s = eval_laplace_polygon_single_grad<double>(
            xp, elem, opt.plane_limit, opt.far_field_ratio, opt.far_mode);
    }
    if constexpr ((kWhat & kPanelDoubleGrad) != 0) {
        out.grad_d = eval_laplace_polygon_double_grad<double>(
            xp, elem, opt.reg_radius, opt.far_field_ratio, opt.far_mode);
    }
}

}  // namespace tenuon::ops::detail

#include "tenuon/ops/laplace_polygon_sum_rocm.cuh"

namespace tenuon::ops::detail {

/// Evaluate one polygon for `count` targets (at most 64) and call store(index, values). `scale` is
/// the exponent of the fixed-point coordinates.
template <int kWhat, class Store>
__device__ __forceinline__ void sweep_panel(
    const Polygon3DElement<double>& elem,
    const PanelTarget* targets,
    int count,
    int scale,
    const PanelOptions& opt,
    const Store& store) noexcept {
    using V3 = tenuon::core::Vec3<double>;
    std::uint64_t near = 0U;
    std::uint64_t far = 0U;
    std::uint64_t rest = 0U;
    {
        const PanelRange range = make_panel_range(elem, opt.far_field_ratio);
        const bool wide = !(opt.far_field_ratio <= 131072.0);
        for (int t = 0; t < count; ++t) {
            const PanelTarget& p = targets[t];
            const int field = select_panel_field(range, p.xf, p.yf, p.zf);
            const std::uint64_t bit = 1ULL << t;
            bool is_near = field == 0;
            bool is_far = field == 1;
            if ((field == 2) | (wide & is_far)) {
                // A target with an infinite or undefined coordinate gets the reference function.
                const bool f = is_far_panel(elem, V3{p.x, p.y, p.z}, opt.far_field_ratio);
                const bool number = ::fabsf(p.xf + p.yf + p.zf) <= 0x1.fffffep127F;
                is_near = !f & (field == 2) & number;
                is_far = f & number;
                rest |= (is_near | is_far) ? 0U : bit;
            }
            near |= is_near ? bit : 0U;
            far |= is_far ? bit : 0U;
        }
    }
    if constexpr (kFixedPotentials<kWhat>) {
        // The pairs that need the float64 functions stay in `near` and `far`.
        if ((near != 0U) & (opt.spread >= 0)) {
            FixedPanel panel;
            std::uint64_t todo = make_fixed_panel(elem, opt.spread, panel) ? near : 0U;
            while (todo != 0U) {
                const int t = __ffsll(static_cast<long long>(todo)) - 1;
                const std::uint64_t bit = todo & (~todo + 1U);
                todo ^= bit;
                const PanelTarget& p = targets[t];
                PanelValues val;
                if (eval_fixed_panel<kWhat>(panel, V3{p.x, p.y, p.z}, val)) {
                    store(t, val);
                    near ^= bit;
                }
            }
        }
        if ((far != 0U) & (scale != kNoFixedScale) & (opt.far_field_ratio >= kMinFixedFarRatio)) {
            FixedFarSource source;
            FixedFarPanel panel;
            make_fixed_far_source(elem, opt.far_mode == FarFieldMode::Quadrupole, block_origin(targets), source);
            std::uint64_t todo = place_fixed_far_panel(source, scale, panel) ? far : 0U;
            while (todo != 0U) {
                const int t = __ffsll(static_cast<long long>(todo)) - 1;
                const std::uint64_t bit = todo & (~todo + 1U);
                todo ^= bit;
                PanelValues val;
                if (eval_fixed_far_panel<kWhat>(panel, targets[t].fixed, val)) {
                    store(t, val);
                    far ^= bit;
                }
            }
        }
    }
    if (near != 0U) {
        NearPanel panel;
        const bool ok = make_near_panel(elem, panel) &
                        (((kWhat & kPanelDoubleGrad) == 0) | (opt.reg_radius <= 0.0));
        rest |= ok ? 0U : near;
        near = ok ? near : 0U;
        while (near != 0U) {
            const int t = __ffsll(static_cast<long long>(near)) - 1;
            const std::uint64_t bit = near & (~near + 1U);
            near ^= bit;
            const PanelTarget& p = targets[t];
            const V3 xp{p.x, p.y, p.z};
            PanelValues val;
            if (eval_near_panel<kWhat>(panel, xp, val)) {
                store(t, val);
            } else {
                rest |= bit;
            }
        }
    }
    if (far != 0U) {
        FarPanel panel;
        const bool ok = make_far_panel(elem, opt.far_mode == FarFieldMode::Quadrupole, panel);
        rest |= ok ? 0U : far;
        far = ok ? far : 0U;
        while (far != 0U) {
            const int t = __ffsll(static_cast<long long>(far)) - 1;
            const std::uint64_t bit = far & (~far + 1U);
            far ^= bit;
            const PanelTarget& p = targets[t];
            const V3 xp{p.x, p.y, p.z};
            const V3 rv = xp - panel.center;
            const double r2 = tenuon::core::dot(rv, rv);
            if ((r2 > 0x1p-100) & (r2 < 0x1p100)) {
                PanelValues val;
                eval_far_panel<kWhat>(panel, xp, val);
                store(t, val);
            } else {
                rest |= bit;
            }
        }
    }
    if (rest != 0U) {
        // Read the polygon again here. Without this step, the compiler keeps all its values in
        // registers during the loops above, and the kernel spills.
        const Polygon3DElement<double>* again = &elem;
#if defined(__HIP_DEVICE_COMPILE__)
        asm("" : "+v"(again));
#endif
        while (rest != 0U) {
            const int t = __ffsll(static_cast<long long>(rest)) - 1;
            rest &= rest - 1U;
            const PanelTarget& p = targets[t];
            PanelValues val;
            eval_panel_reference<kWhat>(*again, V3{p.x, p.y, p.z}, opt, val);
            store(t, val);
        }
    }
}

/// Matrix kernel. Block (x, y) holds the polygons of column block x and the target group y.
template <int kWhat, typename OutReal, int BLOCK_SIZE, int MAX_GROUP>
__global__ void __launch_bounds__(BLOCK_SIZE) laplace_polygon_panel_matrix_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    const Polygon3DElement<double>* TENUON_RESTRICT elems,
    tenuon::core::Index n_polys,
    int group,
    PanelOptions opt,
    PanelMatrixOut<OutReal> out) {
    __shared__ PanelTarget sh_target[MAX_GROUP];
    const tenuon::core::Index j =
        static_cast<tenuon::core::Index>(blockIdx.x) * BLOCK_SIZE + static_cast<int>(threadIdx.x);
    const bool active = j < n_polys;
    const tenuon::core::Index stride = static_cast<tenuon::core::Index>(gridDim.y) * group;
    for (tenuon::core::Index first = static_cast<tenuon::core::Index>(blockIdx.y) * group;
         first < targets.size;
         first += stride) {
        const tenuon::core::Index left = targets.size - first;
        const int count = (left < group) ? static_cast<int>(left) : group;
        const int scale = load_panel_targets<kWhat, BLOCK_SIZE>(targets, first, count, sh_target);
        if (active) {
            sweep_panel<kWhat>(elems[j], sh_target, count, scale, opt, [&](int t, const PanelValues& v) {
                const std::int64_t k = (first + t) * out.row_step + j * out.col_step;
                if constexpr ((kWhat & kPanelDouble) != 0) {
                    out.phi_d[k] = static_cast<OutReal>(v.phi_d);
                }
                if constexpr ((kWhat & kPanelSingle) != 0) {
                    out.phi_s[k] = static_cast<OutReal>(v.phi_s);
                }
                if constexpr ((kWhat & (kPanelSingleGrad | kPanelDoubleGrad)) != 0) {
                    const tenuon::core::Vec3<double>& g =
                        ((kWhat & kPanelSingleGrad) != 0) ? v.grad_s : v.grad_d;
                    out.grad[3 * k] = static_cast<OutReal>(g.x);
                    out.grad[3 * k + 1] = static_cast<OutReal>(g.y);
                    out.grad[3 * k + 2] = static_cast<OutReal>(g.z);
                }
            });
        }
        if (first + stride < targets.size) {
            __syncthreads();
        }
    }
}

/// Kernel for the weighted sum of double-layer matrices. The blocks are those of the matrix kernel.
/// The first set writes the output, or adds to it with `accumulate`. The other sets add to it.
template <typename OutReal, int BLOCK_SIZE, int MAX_GROUP>
__global__ void __launch_bounds__(BLOCK_SIZE) laplace_polygon_panel_sets_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    PanelSets sets,
    tenuon::core::Index n_polys,
    int group,
    PanelOptions opt,
    PanelMatrixOut<OutReal> out,
    bool accumulate) {
    constexpr bool kFloatBuf = !std::is_same_v<OutReal, double>;
    __shared__ PanelTarget sh_target[MAX_GROUP];
    __shared__ double sh_acc[kFloatBuf ? BLOCK_SIZE : 1][kFloatBuf ? MAX_GROUP : 1];
    const tenuon::core::Index j =
        static_cast<tenuon::core::Index>(blockIdx.x) * BLOCK_SIZE + static_cast<int>(threadIdx.x);
    const bool active = j < n_polys;
    const tenuon::core::Index stride = static_cast<tenuon::core::Index>(gridDim.y) * group;
    for (tenuon::core::Index first = static_cast<tenuon::core::Index>(blockIdx.y) * group;
         first < targets.size;
         first += stride) {
        const tenuon::core::Index left = targets.size - first;
        const int count = (left < group) ? static_cast<int>(left) : group;
        const int scale = load_panel_targets<kPanelDouble, BLOCK_SIZE>(targets, first, count, sh_target);
        if (active) {
            for (int s = 0; s < sets.count; ++s) {
                const double w = sets.weight[s];
                const bool add = accumulate || s > 0;
                const bool last = (s == sets.count - 1);
                sweep_panel<kPanelDouble>(
                    sets.elems[s][j], sh_target, count, scale, opt, [&](int t, const PanelValues& v) {
                        OutReal& dst = out.phi_d[(first + t) * out.row_step + j * out.col_step];
                        const double phi = w * v.phi_d;
                        if constexpr (kFloatBuf) {
                            const double prev =
                                (s == 0) ? (accumulate ? static_cast<double>(dst) : 0.0) : sh_acc[threadIdx.x][t];
                            const double sum = prev + phi;
                            sh_acc[threadIdx.x][t] = sum;
                            if (last) {
                                dst = static_cast<OutReal>(sum);
                            }
                        } else {
                            dst = static_cast<OutReal>(add ? static_cast<double>(dst) + phi : phi);
                        }
                    });
            }
        }
        if (first + stride < targets.size) {
            __syncthreads();
        }
    }
}

/// Sum kernel: matrix products with the double-layer or the single-layer potential (kSum), and
/// optionally the matrix of the double-layer potential.
///
/// A block serves a group of targets and visits all polygons in chunks of BLOCK_SIZE, one
/// polygon for each thread. The potentials of a chunk go to shared memory. Then the threads
/// multiply them with the densities: every thread owns one or more entries of the output
/// (target, column), and several threads share the polygons of an entry when the output of
/// the block is small. The order of the additions is fixed, so the result is repeatable.
template <int kSum, bool kMatrix, typename OutReal, int BLOCK_SIZE, int MAX_GROUP>
__global__ void __launch_bounds__(BLOCK_SIZE) laplace_polygon_panel_sum_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    PanelSets sets,
    tenuon::core::Index n_polys,
    int group,
    PanelOptions opt,
    const double* TENUON_RESTRICT density,
    tenuon::core::Index n_cols,
    PanelMatrixOut<OutReal> out,
    double* TENUON_RESTRICT out_sum) {
    constexpr int kWhat = kSum | (kMatrix ? kPanelDouble : 0);
    constexpr int kCols = 8;
    constexpr bool kMatBuf = kMatrix && !std::is_same_v<OutReal, double> && (kSum != kPanelDouble);
    static_assert(MAX_GROUP * kCols <= BLOCK_SIZE);
    __shared__ PanelTarget sh_target[MAX_GROUP];
    __shared__ double sh_sum[BLOCK_SIZE][MAX_GROUP];
    __shared__ double sh_mat[kMatBuf ? BLOCK_SIZE : 1][kMatBuf ? MAX_GROUP : 1];
    __shared__ double sh_density[BLOCK_SIZE][kCols];
    const int lane = static_cast<int>(threadIdx.x);
    const tenuon::core::Index first = static_cast<tenuon::core::Index>(blockIdx.x) * group;
    const tenuon::core::Index left = targets.size - first;
    const int count = (left < group) ? static_cast<int>(left) : group;
    const int scale = load_panel_targets<kWhat, BLOCK_SIZE>(targets, first, count, sh_target);
    use_vector_registers(opt.far_field_ratio, opt.reg_radius, out.phi_d, out.row_step, out.col_step);

    for (tenuon::core::Index col = 0; col < n_cols; col += kCols) {
        const int cols = (n_cols - col < kCols) ? static_cast<int>(n_cols - col) : kCols;
        // Entry of this thread, and its share of the polygons of the chunk.
        const int entries = count * cols;
        const int parts = (entries < BLOCK_SIZE) ? BLOCK_SIZE / entries : 1;
        const int entry = lane % entries;
        const int part = lane / entries;
        const bool active = part < parts;
        const int my_t = entry / cols;
        const int my_c = entry - my_t * cols;
        double acc = 0.0;
        for (tenuon::core::Index start = 0; start < n_polys; start += BLOCK_SIZE) {
            const tenuon::core::Index j = start + lane;
            if (j < n_polys) {
                for (int s = 0; s < sets.count; ++s) {
                    const double w = sets.weight[s];
                    const auto store = [&](int t, const PanelValues& v) {
                        const double phi = (kSum == kPanelDouble) ? v.phi_d : v.phi_s;
                        sh_sum[lane][t] = (s == 0) ? w * phi : ::fma(w, phi, sh_sum[lane][t]);
                        if constexpr (kMatrix) {
                            if (col == 0) {
                                OutReal& dst = out.phi_d[(first + t) * out.row_step + j * out.col_step];
                                if constexpr (kSum == kPanelDouble && !std::is_same_v<OutReal, double>) {
                                    if (s == sets.count - 1) {
                                        dst = static_cast<OutReal>(sh_sum[lane][t]);
                                    }
                                } else if constexpr (kMatBuf) {
                                    const double prev = (s == 0) ? 0.0 : sh_mat[lane][t];
                                    const double sum = ::fma(w, v.phi_d, prev);
                                    sh_mat[lane][t] = sum;
                                    if (s == sets.count - 1) {
                                        dst = static_cast<OutReal>(sum);
                                    }
                                } else {
                                    const double value = w * v.phi_d;
                                    dst = static_cast<OutReal>((s == 0) ? value : static_cast<double>(dst) + value);
                                }
                            }
                        }
                    };
                    sweep_panel<kWhat>(sets.elems[s][j], sh_target, count, scale, opt, store);
                }
                for (int c = 0; c < cols; ++c) {
                    sh_density[lane][c] = density[static_cast<std::int64_t>(j) * n_cols + col + c];
                }
            }
            __syncthreads();
            const int size = (n_polys - start < BLOCK_SIZE) ? static_cast<int>(n_polys - start) : BLOCK_SIZE;
            if (active) {
                for (int k = part; k < size; k += parts) {
                    acc = ::fma(sh_sum[k][my_t], sh_density[k][my_c], acc);
                }
            }
            __syncthreads();
        }
        // Add the parts of every entry.
        sh_sum[lane][0] = acc;
        __syncthreads();
        if (part == 0) {
            for (int q = 1; q < parts; ++q) {
                acc += sh_sum[lane + q * entries][0];
            }
            out_sum[static_cast<std::int64_t>(first + my_t) * n_cols + col + my_c] = acc;
        }
        __syncthreads();
    }
}

/// Evaluation kernel: total potential and, with kGrad, its gradient for weighted polygons.
/// The structure is that of the sum kernel. The entries of the output are the components.
template <bool kGrad, int BLOCK_SIZE, int MAX_GROUP>
__global__ void __launch_bounds__(BLOCK_SIZE) laplace_polygon_panel_eval_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    WeightedPolygon3DView<double> polys,
    int group,
    PanelOptions opt,
    PotentialAndGradOutputView<double> out) {
    constexpr int kWhat = kGrad ? 15 : 3;
    constexpr int kComps = kGrad ? 4 : 1;
    __shared__ PanelTarget sh_target[MAX_GROUP];
    __shared__ double sh_value[BLOCK_SIZE][MAX_GROUP * kComps];
    const int lane = static_cast<int>(threadIdx.x);
    const tenuon::core::Index first = static_cast<tenuon::core::Index>(blockIdx.x) * group;
    const tenuon::core::Index left = targets.size - first;
    const int count = (left < group) ? static_cast<int>(left) : group;
    const int scale = load_panel_targets<kWhat, BLOCK_SIZE>(targets, first, count, sh_target);

    const int entries = count * kComps;
    const int parts = (entries < BLOCK_SIZE) ? BLOCK_SIZE / entries : 1;
    const int entry = lane % entries;
    const int part = lane / entries;
    double acc = 0.0;
    for (tenuon::core::Index start = 0; start < polys.size; start += BLOCK_SIZE) {
        const tenuon::core::Index j = start + lane;
        if (j < polys.size) {
            const double ws = (polys.single_density != nullptr) ? polys.single_density[j] : 0.0;
            const double wd = (polys.double_density != nullptr) ? polys.double_density[j] : 0.0;
            sweep_panel<kWhat>(polys.elems[j], sh_target, count, scale, opt, [&](int t, const PanelValues& v) {
                double* dst = &sh_value[lane][t * kComps];
                dst[0] = ::fma(ws, v.phi_s, wd * v.phi_d);
                if constexpr (kGrad) {
                    dst[1] = ::fma(ws, v.grad_s.x, wd * v.grad_d.x);
                    dst[2] = ::fma(ws, v.grad_s.y, wd * v.grad_d.y);
                    dst[3] = ::fma(ws, v.grad_s.z, wd * v.grad_d.z);
                }
            });
        }
        __syncthreads();
        const int size =
            (polys.size - start < BLOCK_SIZE) ? static_cast<int>(polys.size - start) : BLOCK_SIZE;
        if (part < parts) {
            for (int k = part; k < size; k += parts) {
                acc += sh_value[k][entry];
            }
        }
        __syncthreads();
    }
    sh_value[lane][0] = acc;
    __syncthreads();
    if (part == 0) {
        for (int q = 1; q < parts; ++q) {
            acc += sh_value[lane + q * entries][0];
        }
        const tenuon::core::Index i = first + entry / kComps;
        const int comp = entry % kComps;
        if (comp == 0) {
            if (out.phi != nullptr) {
                out.phi[i] = acc;
            }
        } else {
            out.grad[static_cast<std::int64_t>(i) * 3 + comp - 1] = acc;
        }
    }
}

/// Launch the matrix kernel for the quantities kWhat.
template <int kWhat, typename OutReal>
void launch_panel_matrix(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const PanelOptions& opt,
    const PanelMatrixOut<OutReal>& out,
    const tenuon::core::Stream& stream) {
    constexpr int kBlock = 64;
    constexpr int kMaxGroup = 64;
    const int group = panel_target_group(
        static_cast<std::int64_t>(targets.size) * polys.size, kMaxGroup);
    const dim3 grid(static_cast<unsigned int>((polys.size + kBlock - 1) / kBlock),
                    cap_grid_y((static_cast<std::int64_t>(targets.size) + group - 1) / group));
    laplace_polygon_panel_matrix_kernel<kWhat, OutReal, kBlock, kMaxGroup>
        <<<grid, kBlock, 0, stream.native_handle()>>>(
            targets, polys.elems, polys.size, group, with_panel_spread(opt), out);
    TENUON_GPU_CHECK(cudaGetLastError());
}

/// Steps of a matrix view.
template <typename OutReal>
[[nodiscard]] PanelMatrixOut<OutReal> panel_matrix_out(const tenuon::core::MatrixView<OutReal>& m) noexcept {
    const bool rows = m.layout == tenuon::core::Layout::RowMajor;
    return {m.ptr, nullptr, nullptr, rows ? m.ld : 1, rows ? 1 : m.ld};
}

/// Launch the assembly of the double-layer and the single-layer matrix. A null matrix is not
/// evaluated. Distinct layouts or leading dimensions launch separately.
template <typename OutReal>
void launch_panel_matrices(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const PanelOptions& opt,
    const tenuon::core::MatrixView<OutReal>& out_double,
    const tenuon::core::MatrixView<OutReal>& out_single,
    const tenuon::core::Stream& stream) {
    if (out_double.ptr != nullptr && out_single.ptr != nullptr) {
        if (out_double.layout == out_single.layout && out_double.ld == out_single.ld) {
            PanelMatrixOut<OutReal> out = panel_matrix_out(out_double);
            out.phi_s = out_single.ptr;
            launch_panel_matrix<3>(targets, polys, opt, out, stream);
        } else {
            launch_panel_matrix<kPanelDouble>(targets, polys, opt, panel_matrix_out(out_double), stream);
            PanelMatrixOut<OutReal> out_s = panel_matrix_out(out_single);
            out_s.phi_d = nullptr;
            out_s.phi_s = out_single.ptr;
            launch_panel_matrix<kPanelSingle>(targets, polys, opt, out_s, stream);
        }
    } else if (out_double.ptr != nullptr) {
        launch_panel_matrix<kPanelDouble>(targets, polys, opt, panel_matrix_out(out_double), stream);
    } else if (out_single.ptr != nullptr) {
        PanelMatrixOut<OutReal> out_s = panel_matrix_out(out_single);
        out_s.phi_d = nullptr;
        out_s.phi_s = out_single.ptr;
        launch_panel_matrix<kPanelSingle>(targets, polys, opt, out_s, stream);
    }
}

/// Launch the kernel for the weighted sum of double-layer matrices.
template <typename OutReal>
void launch_panel_sets(
    tenuon::core::ConstVec3AoS<double> targets,
    const PanelSets& sets,
    tenuon::core::Index n_polys,
    const PanelOptions& opt,
    const tenuon::core::MatrixView<OutReal>& matrix,
    bool accumulate,
    const tenuon::core::Stream& stream) {
    constexpr int kBlock = 64;
    constexpr int kMaxGroup = 64;
    const int group = panel_target_group(static_cast<std::int64_t>(targets.size) * n_polys, kMaxGroup);
    const dim3 grid(static_cast<unsigned int>((n_polys + kBlock - 1) / kBlock),
                    cap_grid_y((static_cast<std::int64_t>(targets.size) + group - 1) / group));
    laplace_polygon_panel_sets_kernel<OutReal, kBlock, kMaxGroup>
        <<<grid, kBlock, 0, stream.native_handle()>>>(
            targets, sets, n_polys, group, with_panel_spread(opt), panel_matrix_out(matrix), accumulate);
    TENUON_GPU_CHECK(cudaGetLastError());
}

/// Launch the sum kernel, or the kernels for prepared polygons when they apply.
template <int kSum, bool kMatrix, typename OutReal>
void launch_panel_sum(
    tenuon::core::ConstVec3AoS<double> targets,
    const PanelSets& sets,
    tenuon::core::Index n_polys,
    const PanelOptions& opt,
    const double* density,
    tenuon::core::Index n_cols,
    const tenuon::core::MatrixView<OutReal>& matrix,
    double* out_sum,
    const tenuon::core::Stream& stream) {
    const PanelOptions options = with_panel_spread(opt);
    if (panel_part_sum_applies(targets.size, sets, n_polys, n_cols, options)) {
        launch_panel_part_sum<kSum, kMatrix>(
            targets, sets, n_polys, options, density, n_cols, panel_matrix_out(matrix), out_sum, stream);
        return;
    }
    constexpr int kBlock = 128;
    constexpr int kMaxGroup = 16;
    const int group = panel_block_targets(targets.size, kMaxGroup);
    const int grid = static_cast<int>((targets.size + group - 1) / group);
    laplace_polygon_panel_sum_kernel<kSum, kMatrix, OutReal, kBlock, kMaxGroup>
        <<<grid, kBlock, 0, stream.native_handle()>>>(
            targets, sets, n_polys, group, options, density, n_cols, panel_matrix_out(matrix), out_sum);
    TENUON_GPU_CHECK(cudaGetLastError());
}

/// Launch the evaluation kernel.
inline void launch_panel_eval(
    tenuon::core::ConstVec3AoS<double> targets,
    WeightedPolygon3DView<double> polys,
    const PanelOptions& opt,
    const PotentialAndGradOutputView<double>& out,
    const tenuon::core::Stream& stream) {
    constexpr int kBlock = 128;
    if (out.grad != nullptr) {
        if (launch_panel_part_eval(targets, polys, opt, out, stream)) {
            return;
        }
        constexpr int kMaxGroup = 8;
        const int group = panel_block_targets(targets.size, kMaxGroup);
        laplace_polygon_panel_eval_kernel<true, kBlock, kMaxGroup>
            <<<static_cast<int>((targets.size + group - 1) / group), kBlock, 0, stream.native_handle()>>>(
                targets, polys, group, with_panel_spread(opt), out);
    } else {
        constexpr int kMaxGroup = 16;
        const int group = panel_block_targets(targets.size, kMaxGroup);
        laplace_polygon_panel_eval_kernel<false, kBlock, kMaxGroup>
            <<<static_cast<int>((targets.size + group - 1) / group), kBlock, 0, stream.native_handle()>>>(
                targets, polys, group, with_panel_spread(opt), out);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}

}  // namespace tenuon::ops::detail
