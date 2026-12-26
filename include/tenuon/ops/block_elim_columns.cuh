// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Column-parallel kernel of the structured 3-DOF block elimination (ROCm backend).
//
// The pivot rows and multipliers of a node depend only on the 3 x 2 Jacobian block of its
// own local variables, not on other nodes. One pass computes them for many nodes at the
// same time (one node per thread) and keeps them in shared memory.
//
// Each column of the reduced matrix is then an independent recurrence over the nodes.
// The right-hand side is one more column. One thread computes one column from the first
// node to the last node. It reads only values of its own column, so this part needs no
// barrier.
//
// The recurrence waits for memory only when it must:
//   - The results of the last two nodes stay in registers. Chains and most graphs have
//     no other parents.
//   - The Jacobian values of a node are read one node ahead.
//
// The replay for a new right-hand side runs the same code for the right-hand side column,
// so it gives the same bits as a new reduction.

#include <cstdint>
#include <type_traits>

#include "tenuon/core/config.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/stream.hpp"

namespace tenuon::ops {

#if TENUON_ROCM_ENABLED && TENUON_GPU_DEVICE_COMPILATION

namespace detail {

/// Arguments of block3_columns_kernel. The replay (REPLAY = true) reads the bad flags, the
/// pivots and the multipliers of an earlier reduction. The reduction writes them.
template <typename Real, bool REPLAY>
struct Block3ColumnsArgs {
    template <typename T>
    using ReplayInput = std::conditional_t<REPLAY, const T, T>;

    const Real* jac;
    const Real* rhs;
    const std::int64_t* order;
    const std::int64_t* parents;
    tenuon::core::Index batch;
    tenuon::core::Index n;
    Real* a;         // Reduction only.
    Real* b;
    const Real* b0;  // Replay only: result for the cases with a bad pivot.
    ReplayInput<bool>* bad;
    ReplayInput<std::int64_t>* pivots;
    ReplayInput<Real>* scale;
};

/// Elimination data of one node.
template <typename Real>
struct Block3Node {
    Real parent[3][4];  // Coefficients of the two parents in the three rows.
    Real inv_pivot[2];
    Real factor[4];     // First pivot: rows 1 and 2. Second pivot: rows 0 and 2.
    int node;
    int parent_node[2];
    int flags;
};

// Bits of Block3Node::flags: the two pivot rows, the bad pivot mark, and the place of the
// values of the two parents.
inline constexpr int kBlock3PivotMask = 3;
inline constexpr int kBlock3SecondPivotShift = 2;
inline constexpr int kBlock3Bad = 1 << 4;
inline constexpr int kBlock3SourceShift[2] = {5, 7};
inline constexpr int kBlock3SourceMask = 3;
inline constexpr int kBlock3SourceLast = 1;      // The node before this one.
inline constexpr int kBlock3SourcePrevious = 2;  // The node before the last one.
inline constexpr int kBlock3SourceMemory = 3;

/// Compute the elimination data of the node at position i of case k. Return true when a
/// pivot is zero or not finite.
template <typename Real, bool REPLAY>
__device__ __forceinline__ bool block3_prepare_node(
    const Block3ColumnsArgs<Real, REPLAY>& args,
    tenuon::core::Index k,
    tenuon::core::Index i,
    bool write_factors,
    Block3Node<Real>& out) {
    using M = tenuon::core::Math<Real>;
    const std::int64_t n = args.n;
    const std::int64_t n3 = 3 * n;
    const std::int64_t* order = args.order + k * n;
    const std::int64_t g = order[i];
    const std::int64_t g_last = order[(i > 0) ? (i - 1) : 0];
    const std::int64_t g_previous = order[(i > 1) ? (i - 2) : 0];
    const std::int64_t* parent_ptr = args.parents + 2 * (k * n + g);
    const std::int64_t u[2] = {parent_ptr[0], parent_ptr[1]};
    // A missing parent reads column zero. Its coefficients become zero after the load.
    const std::int64_t col[2] = {(u[0] >= 0) ? 3 * u[0] : 0, (u[1] >= 0) ? 3 * u[1] : 0};
    const Real* row = args.jac + (k * n3 + 3 * g) * n3;

    Real c0[3];
    Real c1[3];
    Real coef[3][4];
    TENUON_UNROLL
    for (int r = 0; r < 3; ++r) {
        const Real* jrow = row + r * n3;
        c0[r] = jrow[3 * g];
        c1[r] = jrow[3 * g + 2];
        coef[r][0] = jrow[col[0]];
        coef[r][1] = jrow[col[0] + 2];
        coef[r][2] = jrow[col[1]];
        coef[r][3] = jrow[col[1] + 2];
    }

    int flags = 0;
    TENUON_UNROLL
    for (int p = 0; p < 2; ++p) {
        const bool present = u[p] >= 0;
        TENUON_UNROLL
        for (int r = 0; r < 3; ++r) {
            out.parent[r][2 * p] = present ? coef[r][2 * p] : Real(0);
            out.parent[r][2 * p + 1] = present ? coef[r][2 * p + 1] : Real(0);
        }
        int source = present ? kBlock3SourceMemory : 0;
        source = (present && i > 1 && u[p] == g_previous) ? kBlock3SourcePrevious : source;
        source = (present && i > 0 && u[p] == g_last) ? kBlock3SourceLast : source;
        flags |= source << kBlock3SourceShift[p];
        out.parent_node[p] = static_cast<int>(u[p]);
    }
    out.node = static_cast<int>(g);

    Real d0;
    Real d1;
    Real factor[4];
    bool bad = false;
    if constexpr (REPLAY) {
        const Real* scale = args.scale + 6 * (k * n + g);
        const std::int64_t* pivots = args.pivots + 2 * (k * n + g);
        d0 = scale[0];
        factor[0] = scale[1];
        factor[1] = scale[2];
        factor[2] = scale[3];
        d1 = scale[4];
        factor[3] = scale[5];
        flags |= static_cast<int>(pivots[0]) | (static_cast<int>(pivots[1]) << kBlock3SecondPivotShift);
    } else {
        // First local variable: partial pivoting, scaling and update of the second one.
        int pivot0 = (M::abs(c0[1]) > M::abs(c0[0])) ? 1 : 0;
        const Real best = (pivot0 == 1) ? c0[1] : c0[0];
        pivot0 = (M::abs(c0[2]) > M::abs(best)) ? 2 : pivot0;
        d0 = (pivot0 == 2) ? c0[2] : best;
        const bool bad0 = d0 == Real(0) || !M::isfinite(d0);
        factor[0] = (pivot0 == 1) ? c0[0] : c0[1];
        factor[1] = (pivot0 == 2) ? c0[0] : c0[2];
        const Real x = (pivot0 == 0) ? c1[0] : ((pivot0 == 1) ? c1[1] : c1[2]);
        const Real top = x / d0;
        const Real e1 = ((pivot0 == 1) ? c1[0] : c1[1]) - factor[0] * top;
        const Real e2 = ((pivot0 == 2) ? c1[0] : c1[2]) - factor[1] * top;
        // Second local variable.
        const int pivot1 = (M::abs(e2) > M::abs(e1)) ? 2 : 1;
        d1 = (pivot1 == 2) ? e2 : e1;
        const bool bad1 = bad0 || d1 == Real(0) || !M::isfinite(d1);
        factor[2] = top;
        factor[3] = (pivot1 == 2) ? e1 : e2;
        flags |= pivot0 | (pivot1 << kBlock3SecondPivotShift) | (bad1 ? kBlock3Bad : 0);
        bad = bad1;
        if (write_factors) {
            // A failed step leaves zeros, as the CPU code does.
            Real* scale = args.scale + 6 * (k * n + g);
            std::int64_t* pivots = args.pivots + 2 * (k * n + g);
            scale[0] = bad0 ? Real(0) : d0;
            scale[1] = bad0 ? Real(0) : factor[0];
            scale[2] = bad0 ? Real(0) : factor[1];
            scale[3] = bad1 ? Real(0) : factor[2];
            scale[4] = bad1 ? Real(0) : d1;
            scale[5] = bad1 ? Real(0) : factor[3];
            pivots[0] = bad0 ? 0 : pivot0;
            pivots[1] = bad1 ? 0 : pivot1;
        }
    }
    out.inv_pivot[0] = Real(1) / d0;
    out.inv_pivot[1] = Real(1) / d1;
    TENUON_UNROLL
    for (int f = 0; f < 4; ++f) {
        out.factor[f] = factor[f];
    }
    out.flags = flags;
    return bad;
}

/// Reduce BLOCK columns of one case: block (x, y) computes column group x of case y.
/// Column n is the right-hand side. The replay computes only this column.
template <typename Real, bool REPLAY, int BLOCK>
__global__ void __launch_bounds__(BLOCK) block3_columns_kernel(Block3ColumnsArgs<Real, REPLAY> args) {
    using tenuon::core::Index;
    using M = tenuon::core::Math<Real>;
    __shared__ Block3Node<Real> nodes[BLOCK];
    __shared__ int any_bad;

    const Index n = args.n;
    const auto k = static_cast<Index>(blockIdx.y);
    const auto tid = static_cast<Index>(threadIdx.x);
    const auto first_column = REPLAY ? n : static_cast<Index>(blockIdx.x * BLOCK);
    const Index column = first_column + tid;
    const bool active = column <= n;
    const bool is_rhs = REPLAY || column == n;
    const std::int64_t case_size = static_cast<std::int64_t>(args.batch) * n;
    const std::int64_t case_offset = static_cast<std::int64_t>(k) * n;

    if constexpr (REPLAY) {
        if (args.bad[k]) {
            for (Index g = tid; g < n; g += BLOCK) {
                TENUON_UNROLL
                for (int r = 0; r < 3; ++r) {
                    const std::int64_t idx = r * case_size + case_offset + g;
                    args.b[idx] = args.b0[idx];
                }
            }
            return;
        }
    }

    // Source column (Jacobian or right-hand side) and result column (a or b).
    const std::int64_t n3 = 3 * static_cast<std::int64_t>(n);
    const Real* src = is_rhs ? args.rhs + case_offset * 3 : args.jac + case_offset * 3 * n3 + 3 * column + 1;
    Real* dst = is_rhs ? args.b + case_offset : args.a + case_offset * n + column;
    const std::int64_t src_stride = is_rhs ? 1 : n3;
    const std::int64_t dst_stride = is_rhs ? 1 : n;
    const std::int64_t plane = is_rhs ? case_size : case_size * n;

    if (tid == 0) {
        any_bad = 0;
    }
    __syncthreads();

    // Rows 0 and 1 of the last two nodes in this column.
    Real last[2] = {Real(0), Real(0)};
    Real previous[2] = {Real(0), Real(0)};
    bool failed = false;
    for (Index base = 0; base < n && !failed; base += BLOCK) {
        if (base != 0) {
            __syncthreads();
        }
        if (base + tid < n) {
            if (block3_prepare_node<Real, REPLAY>(args, k, base + tid, blockIdx.x == 0, nodes[tid])) {
                any_bad = 1;
            }
        }
        __syncthreads();
        failed = any_bad != 0;
        if (!active) {
            continue;
        }

        const int count = (n - base < BLOCK) ? static_cast<int>(n - base) : BLOCK;
        const Real* row = src + 3 * nodes[0].node * src_stride;
        Real x0 = row[0];
        Real x1 = row[src_stride];
        Real x2 = row[2 * src_stride];
        for (int i = 0; i < count; ++i) {
            const Block3Node<Real>& nd = nodes[i];
            const int flags = nd.flags;
            if ((flags & kBlock3Bad) != 0) {
                break;
            }
            Real up[4];
            TENUON_UNROLL
            for (int p = 0; p < 2; ++p) {
                const int source = (flags >> kBlock3SourceShift[p]) & kBlock3SourceMask;
                up[2 * p] = (source == kBlock3SourceLast) ? last[0] : previous[0];
                up[2 * p + 1] = (source == kBlock3SourceLast) ? last[1] : previous[1];
                if (source == kBlock3SourceMemory) {
                    const Real* value = dst + nd.parent_node[p] * dst_stride;
                    up[2 * p] = value[0];
                    up[2 * p + 1] = value[plane];
                }
            }
            // Read the next node now. Its values arrive while this node is computed.
            row = src + 3 * nodes[(i + 1 < count) ? (i + 1) : i].node * src_stride;
            const Real next0 = row[0];
            const Real next1 = row[src_stride];
            const Real next2 = row[2 * src_stride];

            TENUON_UNROLL
            for (int c = 0; c < 4; ++c) {
                x0 = M::fma(-nd.parent[0][c], up[c], x0);
                x1 = M::fma(-nd.parent[1][c], up[c], x1);
                x2 = M::fma(-nd.parent[2][c], up[c], x2);
            }
            // First pivot: exchange rows, scale, eliminate.
            const int pivot0 = flags & kBlock3PivotMask;
            const int pivot1 = (flags >> kBlock3SecondPivotShift) & kBlock3PivotMask;
            const Real top = (pivot0 == 0) ? x0 : ((pivot0 == 1) ? x1 : x2);
            const Real y1 = (pivot0 == 1) ? x0 : x1;
            const Real y2 = (pivot0 == 2) ? x0 : x2;
            Real v0 = top * nd.inv_pivot[0];
            const Real z1 = M::fma(-nd.factor[0], v0, y1);
            const Real z2 = M::fma(-nd.factor[1], v0, y2);
            // Second pivot.
            const Real v1 = ((pivot1 == 2) ? z2 : z1) * nd.inv_pivot[1];
            v0 = M::fma(-nd.factor[2], v1, v0);
            const Real v2 = M::fma(-nd.factor[3], v1, (pivot1 == 2) ? z1 : z2);

            Real* result = dst + nd.node * dst_stride;
            result[0] = v0;
            result[plane] = v1;
            result[2 * plane] = v2;
            previous[0] = last[0];
            previous[1] = last[1];
            last[0] = v0;
            last[1] = v1;
            x0 = next0;
            x1 = next1;
            x2 = next2;
        }
    }

    if constexpr (!REPLAY) {
        if (failed && active) {
            // The reduced system of a failed case is the identity with a zero right-hand side.
            for (Index i = 0; i < n; ++i) {
                dst[2 * plane + i * dst_stride] = (i == column) ? Real(1) : Real(0);
            }
        }
        if (blockIdx.x == 0 && tid == 0) {
            args.bad[k] = failed;
        }
    }
}

/// Start the kernel for all cases. Small systems use blocks of 32 threads.
template <typename Real, bool REPLAY>
inline void launch_block3_columns(
    const Block3ColumnsArgs<Real, REPLAY>& args,
    const tenuon::core::Stream& stream) {
    const auto launch = [&](auto block) {
        constexpr int kBlock = decltype(block)::value;
        const dim3 grid(
            REPLAY ? 1U : static_cast<unsigned int>(args.n / kBlock + 1),
            static_cast<unsigned int>(args.batch));
        block3_columns_kernel<Real, REPLAY, kBlock>
            <<<grid, kBlock, 0, stream.native_handle()>>>(args);
        TENUON_GPU_CHECK(cudaGetLastError());
    };
    if (args.n < 32) {
        launch(std::integral_constant<int, 32>{});
    } else {
        launch(std::integral_constant<int, 128>{});
    }
}

}  // namespace detail

#endif

}  // namespace tenuon::ops
