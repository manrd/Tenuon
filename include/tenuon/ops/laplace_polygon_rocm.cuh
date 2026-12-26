// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// ROCm kernels of the planar polygon operators.
//
// One thread holds one polygon in registers and evaluates it for a group of targets. The
// kernel first selects the field of every pair of the group in float32 and stores the
// result in bit masks. Then each thread evaluates its near pairs, its far pairs and the few
// pairs for the reference functions in separate loops. So the threads of a wave execute the
// same field most of the time, and all of them do useful work.
//
// laplace_polygon.cuh includes this file after the reference functions.

#include "tenuon/ops/laplace_polygon_panel.hpp"

namespace tenuon::ops::detail {

/// Options of the polygon evaluation.
struct PanelOptions {
    double far_field_ratio;
    double reg_radius;
    PlaneLimit plane_limit;
    FarFieldMode far_mode;
};

/// Target in shared memory: float64 coordinates and their float32 values.
struct PanelTarget {
    double x, y, z;
    float xf, yf, zf;
    float pad;
};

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

/// Evaluate one polygon for `count` targets (at most 64) and call store(index, values).
template <int kWhat, class Store>
__device__ __forceinline__ void sweep_panel(
    const Polygon3DElement<double>& elem,
    const PanelTarget* targets,
    int count,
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
                const bool f = is_far_panel(elem, V3{p.x, p.y, p.z}, opt.far_field_ratio);
                is_near = !f & (field == 2);
                rest |= (!f & (field == 1)) ? bit : 0U;
                is_far = f;
            }
            near |= is_near ? bit : 0U;
            far |= is_far ? bit : 0U;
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
            far &= far - 1U;
            const PanelTarget& p = targets[t];
            PanelValues val;
            eval_far_panel<kWhat>(panel, V3{p.x, p.y, p.z}, val);
            store(t, val);
        }
    }
    while (rest != 0U) {
        const int t = __ffsll(static_cast<long long>(rest)) - 1;
        rest &= rest - 1U;
        const PanelTarget& p = targets[t];
        PanelValues val;
        eval_panel_reference<kWhat>(elem, V3{p.x, p.y, p.z}, opt, val);
        store(t, val);
    }
}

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
    const tenuon::core::Index first = static_cast<tenuon::core::Index>(blockIdx.y) * group;
    const tenuon::core::Index left = targets.size - first;
    const int count = (left < group) ? static_cast<int>(left) : group;
    for (int t = static_cast<int>(threadIdx.x); t < count; t += BLOCK_SIZE) {
        const tenuon::core::Vec3<double> p = targets.load(first + t);
        sh_target[t] = PanelTarget{p.x, p.y, p.z, static_cast<float>(p.x), static_cast<float>(p.y),
                                   static_cast<float>(p.z), 0.0F};
    }
    __syncthreads();
    const tenuon::core::Index j =
        static_cast<tenuon::core::Index>(blockIdx.x) * BLOCK_SIZE + static_cast<int>(threadIdx.x);
    if (j >= n_polys) {
        return;
    }
    sweep_panel<kWhat>(elems[j], sh_target, count, opt, [&](int t, const PanelValues& v) {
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

/// Weighted polygon sets of one kernel launch.
struct PanelSets {
    static constexpr int kMax = 4;
    const Polygon3DElement<double>* elems[kMax];
    double weight[kMax];
    int count;
};

/// Sum kernel: matrix products with the double-layer or the single-layer potential, and
/// optionally the matrix of the double-layer potential.
///
/// A block serves a group of targets and visits all polygons in chunks of BLOCK_SIZE, one
/// polygon for each thread. The potentials of a chunk go to shared memory. Then the threads
/// multiply them with the densities: every thread owns one or more entries of the output
/// (target, column), and several threads share the polygons of an entry when the output of
/// the block is small. The order of the additions is fixed, so the result is repeatable.
///
/// kSum selects the potential of the sums: kPanelDouble, kPanelSingle or 0 (no sums).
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
    bool accumulate,
    double* TENUON_RESTRICT out_sum) {
    constexpr int kWhat = kSum | (kMatrix ? kPanelDouble : 0);
    constexpr int kCols = 8;
    __shared__ PanelTarget sh_target[MAX_GROUP];
    __shared__ double sh_sum[(kSum != 0) ? BLOCK_SIZE : 1][MAX_GROUP];
    __shared__ double sh_matrix[(kMatrix && kSum != kPanelDouble) ? BLOCK_SIZE : 1][MAX_GROUP];
    __shared__ double sh_density[(kSum != 0) ? BLOCK_SIZE : 1][kCols];
    const int lane = static_cast<int>(threadIdx.x);
    const tenuon::core::Index first = static_cast<tenuon::core::Index>(blockIdx.x) * group;
    const tenuon::core::Index left = targets.size - first;
    const int count = (left < group) ? static_cast<int>(left) : group;
    for (int t = lane; t < count; t += BLOCK_SIZE) {
        const tenuon::core::Vec3<double> p = targets.load(first + t);
        sh_target[t] = PanelTarget{p.x, p.y, p.z, static_cast<float>(p.x), static_cast<float>(p.y),
                                   static_cast<float>(p.z), 0.0F};
    }
    __syncthreads();

    const tenuon::core::Index col_limit = (kSum != 0) ? n_cols : 1;
    for (tenuon::core::Index col = 0; col < col_limit; col += kCols) {
        const int cols = (col_limit - col < kCols) ? static_cast<int>(col_limit - col) : kCols;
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
                    sweep_panel<kWhat>(sets.elems[s][j], sh_target, count, opt, [&](int t, const PanelValues& v) {
                        if constexpr (kSum != 0) {
                            const double phi = (kSum == kPanelDouble) ? v.phi_d : v.phi_s;
                            sh_sum[lane][t] = (s == 0) ? w * phi : ::fma(w, phi, sh_sum[lane][t]);
                        }
                        if constexpr (kMatrix && kSum != kPanelDouble) {
                            sh_matrix[lane][t] =
                                (s == 0) ? w * v.phi_d : ::fma(w, v.phi_d, sh_matrix[lane][t]);
                        }
                    });
                }
                if constexpr (kSum != 0) {
                    for (int c = 0; c < cols; ++c) {
                        sh_density[lane][c] = density[static_cast<std::int64_t>(j) * n_cols + col + c];
                    }
                }
                if constexpr (kMatrix) {
                    if (col == 0) {
                        for (int t = 0; t < count; ++t) {
                            const double phi = (kSum != kPanelDouble) ? sh_matrix[lane][t] : sh_sum[lane][t];
                            OutReal& dst = out.phi_d[(first + t) * out.row_step + j * out.col_step];
                            dst = static_cast<OutReal>(accumulate ? static_cast<double>(dst) + phi : phi);
                        }
                    }
                }
            }
            if constexpr (kSum != 0) {
                __syncthreads();
                const int size = (n_polys - start < BLOCK_SIZE) ? static_cast<int>(n_polys - start) : BLOCK_SIZE;
                if (active) {
                    for (int k = part; k < size; k += parts) {
                        acc = ::fma(sh_sum[k][my_t], sh_density[k][my_c], acc);
                    }
                }
                __syncthreads();
            }
        }
        if constexpr (kSum != 0) {
            // Add the parts of every entry.
            sh_sum[lane][0] = acc;
            __syncthreads();
            if (part == 0) {
                double sum = acc;
                for (int q = 1; q < parts; ++q) {
                    sum += sh_sum[lane + q * entries][0];
                }
                out_sum[static_cast<std::int64_t>(first + my_t) * n_cols + col + my_c] = sum;
            }
            __syncthreads();
        }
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
    for (int t = lane; t < count; t += BLOCK_SIZE) {
        const tenuon::core::Vec3<double> p = targets.load(first + t);
        sh_target[t] = PanelTarget{p.x, p.y, p.z, static_cast<float>(p.x), static_cast<float>(p.y),
                                   static_cast<float>(p.z), 0.0F};
    }
    __syncthreads();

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
            sweep_panel<kWhat>(polys.elems[j], sh_target, count, opt, [&](int t, const PanelValues& v) {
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

/// Number of targets for each thread: enough waves for every compute unit first, then
/// larger groups, so that the setup of a polygon costs less.
[[nodiscard]] inline int panel_target_group(std::int64_t pairs, int max_group) {
    const std::int64_t threads =
        static_cast<std::int64_t>(tenuon::core::current_device_sm_count()) * 4 * 32 * 8;
    const std::int64_t g = pairs / threads;
    return static_cast<int>(g < 1 ? 1 : (g > max_group ? max_group : g));
}

/// Number of targets for each block of a kernel in which every block visits all polygons.
[[nodiscard]] inline int panel_block_targets(tenuon::core::Index n_targets, int max_group) {
    const tenuon::core::Index blocks = tenuon::core::current_device_sm_count() * 4;
    const tenuon::core::Index g = (n_targets + blocks - 1) / blocks;
    return static_cast<int>(g > max_group ? max_group : g);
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
                    static_cast<unsigned int>((targets.size + group - 1) / group));
    laplace_polygon_panel_matrix_kernel<kWhat, OutReal, kBlock, kMaxGroup>
        <<<grid, kBlock, 0, stream.native_handle()>>>(targets, polys.elems, polys.size, group, opt, out);
    TENUON_GPU_CHECK(cudaGetLastError());
}

/// Steps of a matrix view.
template <typename OutReal>
[[nodiscard]] PanelMatrixOut<OutReal> panel_matrix_out(const tenuon::core::MatrixView<OutReal>& m) noexcept {
    const bool rows = m.layout == tenuon::core::Layout::RowMajor;
    return {m.ptr, nullptr, nullptr, rows ? m.ld : 1, rows ? 1 : m.ld};
}

/// Launch the assembly of the double-layer and the single-layer matrix. A null matrix is not
/// evaluated. Both matrices have the same layout.
template <typename OutReal>
void launch_panel_matrices(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const PanelOptions& opt,
    const tenuon::core::MatrixView<OutReal>& out_double,
    const tenuon::core::MatrixView<OutReal>& out_single,
    const tenuon::core::Stream& stream) {
    PanelMatrixOut<OutReal> out =
        panel_matrix_out((out_double.ptr != nullptr) ? out_double : out_single);
    out.phi_d = out_double.ptr;
    out.phi_s = out_single.ptr;
    if (out.phi_d != nullptr && out.phi_s != nullptr) {
        launch_panel_matrix<3>(targets, polys, opt, out, stream);
    } else if (out.phi_d != nullptr) {
        launch_panel_matrix<kPanelDouble>(targets, polys, opt, out, stream);
    } else if (out.phi_s != nullptr) {
        launch_panel_matrix<kPanelSingle>(targets, polys, opt, out, stream);
    }
}

/// Launch the sum kernel.
template <int kSum, bool kMatrix, typename OutReal>
void launch_panel_sum(
    tenuon::core::ConstVec3AoS<double> targets,
    const PanelSets& sets,
    tenuon::core::Index n_polys,
    const PanelOptions& opt,
    const double* density,
    tenuon::core::Index n_cols,
    const tenuon::core::MatrixView<OutReal>& matrix,
    bool accumulate,
    double* out_sum,
    const tenuon::core::Stream& stream) {
    constexpr int kBlock = 128;
    constexpr int kMaxGroup = 16;
    const int group = panel_block_targets(targets.size, kMaxGroup);
    const int grid = static_cast<int>((targets.size + group - 1) / group);
    laplace_polygon_panel_sum_kernel<kSum, kMatrix, OutReal, kBlock, kMaxGroup>
        <<<grid, kBlock, 0, stream.native_handle()>>>(
            targets, sets, n_polys, group, opt, density, n_cols, panel_matrix_out(matrix),
            accumulate, out_sum);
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
        constexpr int kMaxGroup = 8;
        const int group = panel_block_targets(targets.size, kMaxGroup);
        laplace_polygon_panel_eval_kernel<true, kBlock, kMaxGroup>
            <<<static_cast<int>((targets.size + group - 1) / group), kBlock, 0, stream.native_handle()>>>(
                targets, polys, group, opt, out);
    } else {
        constexpr int kMaxGroup = 16;
        const int group = panel_block_targets(targets.size, kMaxGroup);
        laplace_polygon_panel_eval_kernel<false, kBlock, kMaxGroup>
            <<<static_cast<int>((targets.size + group - 1) / group), kBlock, 0, stream.native_handle()>>>(
                targets, polys, group, opt, out);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}

}  // namespace tenuon::ops::detail
