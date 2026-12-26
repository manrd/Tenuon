// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// ROCm kernels for polygon sums with a large number of targets.
//
// The first kernel derives the data of all polygons one time. In the second kernel, the threads of
// a wave have different targets and the same polygon at the same time (laplace_partial_sums.hpp).
// So the data of the far field are in scalar registers, and each thread adds its products directly
// to its own sums. The near pairs of 32 polygons go to a bit mask, and each thread evaluates its
// near pairs in a separate loop.
//
// laplace_polygon_rocm.cuh includes this file.

#include <cstddef>
#include <cstdint>

#include "tenuon/core/scratch_arena.hpp"
#include "tenuon/ops/laplace_partial_sums.hpp"
#include "tenuon/ops/laplace_polygon_fixed.hpp"
#include "tenuon/ops/laplace_polygon_fixed_far.hpp"
#include "tenuon/ops/laplace_polygon_panel.hpp"

namespace tenuon::ops::detail {

/// Data of a polygon for the selection of the field and for the far field.
struct PanelSumSource {
    PanelRange range;
    FixedFarSource far;
};

/// Prepared polygons and partial sums in one allocation.
struct PanelSumStorage {
    static constexpr int kMaxCols = 8;

    std::byte* base;
    std::int64_t n_sources;  // Polygons of all sets.
    std::int64_t n_t;
    int parts;

    [[nodiscard]] TENUON_HD PanelSumSource* sources() const noexcept {
        return reinterpret_cast<PanelSumSource*>(base);
    }
    [[nodiscard]] TENUON_HD FixedPanel* near_panels() const noexcept {
        return reinterpret_cast<FixedPanel*>(sources() + n_sources);
    }
    [[nodiscard]] TENUON_HD PartialSums<double, kMaxCols> partial() const noexcept {
        return {reinterpret_cast<double*>(near_panels() + n_sources), n_t, parts};
    }
    [[nodiscard]] std::size_t bytes() const noexcept {
        return static_cast<std::size_t>(n_sources) * (sizeof(PanelSumSource) + sizeof(FixedPanel)) +
               partial().bytes();
    }
};

/// Set up the polygons of all sets, and set the counters to zero.
template <int BLOCK_SIZE>
__global__ void __launch_bounds__(BLOCK_SIZE) laplace_polygon_source_kernel(
    PanelSets sets, tenuon::core::Index n_polys, PanelOptions opt, PanelSumStorage store) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * BLOCK_SIZE + threadIdx.x;
    if (i < store.n_sources) {
        int s = 0;
        std::int64_t j = i;
        while (j >= n_polys) {
            j -= n_polys;
            ++s;
        }
        const Polygon3DElement<double>& elem = sets.elems[s][j];
        PanelSumSource source;
        source.range = make_panel_range(elem, opt.far_field_ratio);
        make_fixed_far_source(elem, opt.far_mode == FarFieldMode::Quadrupole, source.far);
        store.sources()[i] = source;
        FixedPanel near;
        if (!make_fixed_panel(elem, opt.spread, near)) {
            near.z_min = ~std::uint64_t{0};  // All near pairs go to the reference function.
        }
        store.near_panels()[i] = near;
    }
    if (i < store.n_t) {
        store.partial().finished()[i] = 0;
    }
}

/// Sum kernel for prepared polygons: matrix products with the potential kSum of kSets weighted sets,
/// and optionally the matrix of the double-layer potential. Block (x, y) evaluates part y of the
/// polygons for the target group x.
///
/// The matrix entries of 32 polygons stay in shared memory until all fields are ready. Then each
/// thread writes them to consecutive columns.
template <int kSum, bool kMatrix, int kSets, typename OutReal>
__global__ void __launch_bounds__(kPartBlock) laplace_polygon_part_sum_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    PanelSets sets,
    tenuon::core::Index n_polys,
    PanelOptions opt,
    const double* TENUON_RESTRICT density,
    int n_cols,
    int part_size,
    PanelSumStorage store,
    PanelMatrixOut<OutReal> out,
    double* TENUON_RESTRICT out_sum) {
    using V3 = tenuon::core::Vec3<double>;
    constexpr int kWhat = kSum | (kMatrix ? kPanelDouble : 0);
    constexpr int kCols = PanelSumStorage::kMaxCols;
    constexpr int kRun = 32;  // Polygons of a bit mask.
    static_assert(kSets == 1 || kSets == 2);
    __shared__ float sh_size[kPartBlock];
    __shared__ double sh_row[kMatrix ? kPartBlock : 1][kRun];
    const int lane = static_cast<int>(threadIdx.x);
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x) * kPartBlock + lane;
    const bool active = t < store.n_t;
    const V3 xp = active ? targets.load(static_cast<tenuon::core::Index>(t)) : V3{0.0, 0.0, 0.0};
    const float xf = static_cast<float>(xp.x);
    const float yf = static_cast<float>(xp.y);
    const float zf = static_cast<float>(xp.z);
    // Common scale of the targets of the block. All threads get the same value, so it can be in a
    // scalar register.
    sh_size[lane] = ::fmaxf(::fmaxf(::fabsf(xf), ::fabsf(yf)), ::fabsf(zf));
    __syncthreads();
    float size = 0.0F;
    for (int k = 0; k < kPartBlock; ++k) {
        size = ::fmaxf(size, sh_size[k]);
    }
    if (!active) {
        return;
    }
    const int scale = __builtin_amdgcn_readfirstlane(fixed_scale(size));
    const FixedPoint target = fixed_point(xp, scale);

    double acc[kCols] = {};
    const auto add = [&](std::int64_t j, double phi) {
        const double* const row = density + j * n_cols;
        TENUON_UNROLL
        for (int c = 0; c < kCols; ++c) {
            if (c < n_cols) {
                acc[c] = ::fma(phi, row[c], acc[c]);
            }
        }
    };
    // Potential for the sum. The double-layer potential also goes to the matrix row.
    const auto weighted = [&](int i, double w, const PanelValues& v) {
        if constexpr (kMatrix) {
            sh_row[lane][i] = ::fma(w, v.phi_d, sh_row[lane][i]);
        }
        return w * ((kSum == kPanelDouble) ? v.phi_d : v.phi_s);
    };
    const std::int64_t begin = static_cast<std::int64_t>(blockIdx.y) * part_size;
    const std::int64_t end = (begin + part_size < n_polys) ? begin + part_size : n_polys;
    for (std::int64_t start = begin; start < end; start += kRun) {
        const int count = (end - start < kRun) ? static_cast<int>(end - start) : kRun;
        if constexpr (kMatrix) {
            TENUON_UNROLL
            for (int i = 0; i < kRun; ++i) {
                sh_row[lane][i] = 0.0;
            }
        }
        std::uint32_t near[kSets] = {};
        std::uint32_t rest[kSets] = {};
        for (int i = 0; i < count; ++i) {
            const std::int64_t j = start + i;
            const std::uint32_t bit = 1U << i;
            double phi = 0.0;
            bool hit = false;
            TENUON_UNROLL
            for (int s = 0; s < kSets; ++s) {
                const PanelSumSource& source = store.sources()[s * static_cast<std::int64_t>(n_polys) + j];
                const int field = select_panel_field(source.range, xf, yf, zf);
                near[s] |= (field == 0) ? bit : 0U;
                bool ok = false;
                if (field == 1) {
                    FixedFarPanel panel;
                    ok = place_fixed_far_panel(source.far, scale, panel);
                    PanelValues v;
                    ok = eval_fixed_far_panel<kWhat>(panel, target, v) & ok;
                    if (ok) {
                        phi += weighted(i, sets.weight[s], v);
                    }
                }
                hit = hit | ok;
                rest[s] |= ((field != 0) & !ok) ? bit : 0U;
            }
            if (hit) {
                add(j, phi);
            }
        }
        // The near pairs of a set, and the pairs for the reference function.
        const auto finish_set = [&](int s) __attribute__((always_inline)) {
            while (near[s] != 0U) {
                const int i = __ffs(static_cast<int>(near[s])) - 1;
                near[s] &= near[s] - 1U;
                const std::int64_t j = start + i;
                PanelValues v;
                if (eval_fixed_panel<kWhat>(store.near_panels()[s * static_cast<std::int64_t>(n_polys) + j], xp, v)) {
                    add(j, weighted(i, sets.weight[s], v));
                } else {
                    rest[s] |= 1U << i;
                }
            }
            while (rest[s] != 0U) {
                const int i = __ffs(static_cast<int>(rest[s])) - 1;
                rest[s] &= rest[s] - 1U;
                PanelValues v;
                eval_panel_reference<kWhat>(sets.elems[s][start + i], xp, opt, v);
                add(start + i, weighted(i, sets.weight[s], v));
            }
        };
        finish_set(0);
        if constexpr (kSets == 2) {
            finish_set(1);
        }
        if constexpr (kMatrix) {
            OutReal* const row = out.phi_d + (t * out.row_step + start * out.col_step);
            if (count == kRun && out.col_step == 1) {
                TENUON_UNROLL
                for (int i = 0; i < kRun; ++i) {
                    row[i] = static_cast<OutReal>(sh_row[lane][i]);
                }
            } else {
                for (int i = 0; i < count; ++i) {
                    row[i * out.col_step] = static_cast<OutReal>(sh_row[lane][i]);
                }
            }
        }
    }
    if (store.partial().combine(blockIdx.y, t, acc)) {
        TENUON_UNROLL
        for (int c = 0; c < kCols; ++c) {
            if (c < n_cols) {
                out_sum[t * n_cols + c] = acc[c];
            }
        }
    }
}

/// True when the kernels for prepared polygons apply. For a small number of pairs, the setup kernel
/// costs more than it saves, and a small number of targets does not fill the waves.
[[nodiscard]] inline bool panel_part_sum_applies(
    tenuon::core::Index n_t,
    const PanelSets& sets,
    tenuon::core::Index n_polys,
    tenuon::core::Index n_cols,
    const PanelOptions& opt) noexcept {
    return n_t >= 128 && static_cast<std::int64_t>(n_t) * n_polys >= 900 * 900 && sets.count <= 2 &&
           n_cols <= PanelSumStorage::kMaxCols && opt.spread >= 0 && opt.far_field_ratio >= kMinFixedFarRatio;
}

/// Launch the kernels for prepared polygons.
template <int kSum, bool kMatrix, typename OutReal>
void launch_panel_part_sum(
    tenuon::core::ConstVec3AoS<double> targets,
    const PanelSets& sets,
    tenuon::core::Index n_polys,
    const PanelOptions& opt,
    const double* density,
    tenuon::core::Index n_cols,
    const PanelMatrixOut<OutReal>& matrix,
    double* out_sum,
    const tenuon::core::Stream& stream) {
    const std::int64_t part_size = source_part_size(targets.size, n_polys, 32);
    const std::int64_t n_sources = static_cast<std::int64_t>(n_polys) * sets.count;
    PanelSumStorage store{
        nullptr, n_sources, targets.size, static_cast<int>((n_polys + part_size - 1) / part_size)};
    const tenuon::core::ScratchArena arena(stream.backend());
    auto memory = arena.allocate<std::byte>(store.bytes(), stream);
    store.base = memory.data();
    const std::int64_t entries = (n_sources > store.n_t) ? n_sources : store.n_t;
    laplace_polygon_source_kernel<kPartBlock>
        <<<part_blocks(entries), kPartBlock, 0, stream.native_handle()>>>(sets, n_polys, opt, store);
    TENUON_GPU_CHECK(cudaGetLastError());
    const dim3 grid(part_blocks(store.n_t), static_cast<unsigned int>(store.parts));
    const int cols = static_cast<int>(n_cols);
    const int size = static_cast<int>(part_size);
    if (sets.count == 1) {
        laplace_polygon_part_sum_kernel<kSum, kMatrix, 1, OutReal>
            <<<grid, kPartBlock, 0, stream.native_handle()>>>(
                targets, sets, n_polys, opt, density, cols, size, store, matrix, out_sum);
    } else {
        laplace_polygon_part_sum_kernel<kSum, kMatrix, 2, OutReal>
            <<<grid, kPartBlock, 0, stream.native_handle()>>>(
                targets, sets, n_polys, opt, density, cols, size, store, matrix, out_sum);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}

}  // namespace tenuon::ops::detail
