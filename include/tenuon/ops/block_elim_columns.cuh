// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Column-parallel kernel of the structured 3-DOF block elimination (ROCm backend).
//
// The pivot rows and multipliers of a node depend only on the 3 x 2 Jacobian block of its
// own local variables, not on other nodes. One pass computes them for many nodes at the
// same time (one node per thread) and keeps them in shared memory, with the rows in the
// order of the elimination.
//
// Each column of the reduced matrix is then an independent recurrence over the nodes.
// The right-hand side is one more column. One thread computes one column from the first
// node to the last node. It reads only values of its own column, so this part needs no
// barrier.
//
// A small system gives only one wave to a SIMD unit, so each instruction that waits costs
// time. The recurrence waits only when it must:
//   - The results of the last two nodes stay in registers. Chains and most graphs have
//     no other parents.
//   - The Jacobian values of a group of nodes arrive while the group before it is computed.
//   - The lanes of a wave read the data of a node together, with one read, and share them
//     through scalar registers. The addresses are also in scalar registers.
//
// The replay for a new right-hand side runs the same code for the right-hand side column,
// so it gives the same bits as a new reduction.

#include <cstddef>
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

/// Elimination data of one node. The three rows are in the order of the elimination: row of
/// the first pivot, row of the second pivot, last row. Slot 0 is for a parent directly before
/// this node, slot 1 for the parent before that one. The unused value changes the size of the
/// record, so the threads of a wave write to different banks of the shared memory.
template <typename Real>
struct Block3Node {
    Real link[3][4];  // Coefficients of the two values of the two parents.
    Real inv_pivot[2];
    Real factor[4];   // First pivot: second and last row. Second pivot: first and last row.
    Real unused;
    int row[3];       // Rows of the Jacobian.
    int node;
    int parent_node[2];
    int flags;
    int unused_number;
};

// Bits of Block3Node::flags.
inline constexpr int kBlock3Bad = 1;            // A pivot is zero or not finite.
inline constexpr int kBlock3Slot[2] = {2, 4};   // The node has a parent in this slot.
inline constexpr int kBlock3Load[2] = {8, 16};  // The values of this parent are in memory.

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
    const std::int64_t k64 = k;
    const std::int64_t n = args.n;
    const std::int64_t n3 = 3 * n;
    const std::int64_t* order = args.order + k64 * n;
    const std::int64_t g = order[i];
    const auto make_bad_node = [&]() {
        out.flags = kBlock3Bad;
        out.node = 0;
        out.parent_node[0] = -1;
        out.parent_node[1] = -1;
        out.inv_pivot[0] = Real(0);
        out.inv_pivot[1] = Real(0);
        TENUON_UNROLL
        for (int c = 0; c < 4; ++c) {
            out.factor[c] = Real(0);
        }
        TENUON_UNROLL
        for (int r = 0; r < 3; ++r) {
            out.row[r] = 0;
            TENUON_UNROLL
            for (int c = 0; c < 4; ++c) {
                out.link[r][c] = Real(0);
            }
        }
        return true;
    };
    if (g < 0 || g >= n) {
        return make_bad_node();
    }
    const std::int64_t g_last = order[(i > 0) ? (i - 1) : 0];
    const std::int64_t g_previous = order[(i > 1) ? (i - 2) : 0];
    const std::int64_t* parent_ptr = args.parents + 2 * (k64 * n + g);
    std::int64_t u[2] = {parent_ptr[0], parent_ptr[1]};
    if (u[0] < -1 || u[0] >= n || u[1] < -1 || u[1] >= n) {
        return make_bad_node();
    }
    // Put a parent into the slot of its place in the order.
    const bool exchange = (i > 0 && u[1] == g_last && u[0] != g_last) ||
                          (i > 1 && u[0] == g_previous && u[1] != g_previous);
    if (exchange) {
        const std::int64_t first = u[0];
        u[0] = u[1];
        u[1] = first;
    }
    // A missing parent reads column zero. Its coefficients become zero after the load.
    const std::int64_t col[2] = {(u[0] >= 0) ? 3 * u[0] : 0, (u[1] >= 0) ? 3 * u[1] : 0};
    const Real* row = args.jac + (k64 * n3 + 3 * g) * n3;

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

    Real d0;
    Real d1;
    Real factor[4];  // First pivot: rows 1 and 2. Second pivot: first and last row.
    int pivot0;
    int pivot1;
    bool bad = false;
    if constexpr (REPLAY) {
        const Real* scale = args.scale + 6 * (k64 * n + g);
        const std::int64_t* pivots = args.pivots + 2 * (k64 * n + g);
        d0 = scale[0];
        factor[0] = scale[1];
        factor[1] = scale[2];
        factor[2] = scale[3];
        d1 = scale[4];
        factor[3] = scale[5];
        pivot0 = static_cast<int>(pivots[0]);
        pivot1 = static_cast<int>(pivots[1]);
    } else {
        // First local variable: partial pivoting, scaling and update of the second one.
        pivot0 = (M::abs(c0[1]) > M::abs(c0[0])) ? 1 : 0;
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
        pivot1 = (M::abs(e2) > M::abs(e1)) ? 2 : 1;
        d1 = (pivot1 == 2) ? e2 : e1;
        bad = bad0 || d1 == Real(0) || !M::isfinite(d1);
        factor[2] = top;
        factor[3] = (pivot1 == 2) ? e1 : e2;
        if (write_factors) {
            // A failed step leaves zeros, as the CPU code does.
            Real* scale = args.scale + 6 * (k64 * n + g);
            std::int64_t* pivots = args.pivots + 2 * (k64 * n + g);
            scale[0] = bad0 ? Real(0) : d0;
            scale[1] = bad0 ? Real(0) : factor[0];
            scale[2] = bad0 ? Real(0) : factor[1];
            scale[3] = bad ? Real(0) : factor[2];
            scale[4] = bad ? Real(0) : d1;
            scale[5] = bad ? Real(0) : factor[3];
            pivots[0] = bad0 ? 0 : pivot0;
            pivots[1] = bad ? 0 : pivot1;
        }
    }
    out.inv_pivot[0] = Real(1) / d0;
    out.inv_pivot[1] = Real(1) / d1;

    // Rows in the order of the elimination.
    const bool swap = pivot1 == 2;
    const int second = (pivot0 == 1) ? 0 : 1;
    const int third = (pivot0 == 2) ? 0 : 2;
    const int rows[3] = {pivot0, swap ? third : second, swap ? second : third};
    out.factor[0] = swap ? factor[1] : factor[0];
    out.factor[1] = swap ? factor[0] : factor[1];
    out.factor[2] = factor[2];
    out.factor[3] = factor[3];
    TENUON_UNROLL
    for (int r = 0; r < 3; ++r) {
        out.row[r] = static_cast<int>(3 * g) + rows[r];
        TENUON_UNROLL
        for (int c = 0; c < 4; ++c) {
            const Real v = (rows[r] == 0) ? coef[0][c] : ((rows[r] == 1) ? coef[1][c] : coef[2][c]);
            out.link[r][c] = (u[c / 2] >= 0) ? v : Real(0);
        }
    }
    int flags = bad ? kBlock3Bad : 0;
    flags |= (u[0] >= 0) ? kBlock3Slot[0] : 0;
    flags |= (u[1] >= 0) ? kBlock3Slot[1] : 0;
    flags |= (u[0] >= 0 && !(i > 0 && u[0] == g_last)) ? kBlock3Load[0] : 0;
    flags |= (u[1] >= 0 && !(i > 1 && u[1] == g_previous)) ? kBlock3Load[1] : 0;
    out.flags = flags;
    out.node = static_cast<int>(g);
    out.parent_node[0] = static_cast<int>(u[0]);
    out.parent_node[1] = static_cast<int>(u[1]);
    return bad;
}

/// Node data in the lanes of a wave.
///
/// All columns need the same values of a node. Lane i reads word i of the record, so one read
/// gives the complete record to the wave. The functions send one word to all lanes through a
/// scalar register, which is also the best place for the address computation. All lanes of
/// the wave must read the record.
template <typename Real>
struct Block3Lanes {
    using Word = std::conditional_t<sizeof(Real) == 8U, unsigned long long, unsigned int>;
    static constexpr int kWords = static_cast<int>(sizeof(Block3Node<Real>) / sizeof(Word));
    static_assert(kWords <= 32);

    Word word;

    static __device__ __forceinline__ Block3Lanes read(const Block3Node<Real>& node) {
        const int lane = static_cast<int>(threadIdx.x & 31U);
        const int i = (lane < kWords) ? lane : (kWords - 1);
        Block3Lanes out;
        __builtin_memcpy(&out.word, reinterpret_cast<const char*>(&node) + i * sizeof(Word), sizeof(Word));
        return out;
    }

    __device__ __forceinline__ Real value(std::size_t offset) const {
        const int lane = static_cast<int>(offset / sizeof(Word));
        if constexpr (sizeof(Real) == 8U) {
            const int low = __builtin_amdgcn_readlane(static_cast<int>(word), lane);
            const int high = __builtin_amdgcn_readlane(static_cast<int>(word >> 32), lane);
            return __hiloint2double(high, low);
        } else {
            return __int_as_float(__builtin_amdgcn_readlane(static_cast<int>(word), lane));
        }
    }

    __device__ __forceinline__ int number(std::size_t offset) const {
        const int lane = static_cast<int>(offset / sizeof(Word));
        const Word part = (offset % sizeof(Word) == 0U) ? word : (word >> (4U * sizeof(Word)));
        return __builtin_amdgcn_readlane(static_cast<int>(part), lane);
    }

    __device__ __forceinline__ Real link(int row, int c) const {
        return value(offsetof(Block3Node<Real>, link) + (4 * row + c) * sizeof(Real));
    }
    __device__ __forceinline__ Real inv_pivot(int i) const {
        return value(offsetof(Block3Node<Real>, inv_pivot) + i * sizeof(Real));
    }
    __device__ __forceinline__ Real factor(int i) const {
        return value(offsetof(Block3Node<Real>, factor) + i * sizeof(Real));
    }
    __device__ __forceinline__ int row(int i) const {
        return number(offsetof(Block3Node<Real>, row) + i * sizeof(int));
    }
    __device__ __forceinline__ int node() const { return number(offsetof(Block3Node<Real>, node)); }
    __device__ __forceinline__ int parent_node(int i) const {
        return number(offsetof(Block3Node<Real>, parent_node) + i * sizeof(int));
    }
    __device__ __forceinline__ int flags() const { return number(offsetof(Block3Node<Real>, flags)); }
};

/// Values of one column in each lane: a common address for row zero, the bytes between two
/// rows, and the bytes from the common address to the column of this lane.
template <typename Real>
struct Block3Column {
    Real* base;
    std::int64_t stride;
    unsigned int lane;

    __device__ __forceinline__ Real* at(int row) const {
        using Byte = std::conditional_t<std::is_const_v<Real>, const char, char>;
        return reinterpret_cast<Real*>(reinterpret_cast<Byte*>(base) + row * stride + lane);
    }
};

/// Data of GROUP nodes: the node records and the three source values of the column.
template <typename Real, int GROUP>
struct Block3Group {
    Block3Lanes<Real> node[GROUP];
    Real value[GROUP][3];

    /// Read the nodes from position `first`. A position after the last node reads the last node.
    __device__ __forceinline__ void read(
        const Block3Node<Real>* nodes, int first, int count, const Block3Column<const Real>& source) {
        TENUON_UNROLL
        for (int j = 0; j < GROUP; ++j) {
            node[j] = Block3Lanes<Real>::read(nodes[(first + j < count) ? (first + j) : (count - 1)]);
        }
        TENUON_UNROLL
        for (int j = 0; j < GROUP; ++j) {
            TENUON_UNROLL
            for (int r = 0; r < 3; ++r) {
                value[j][r] = *source.at(node[j].row(r));
            }
        }
    }
};

/// Reduce the columns of one case: block (x, y) computes column group x of case y. Each wave
/// computes one column in each lane. The right-hand side is alone in the wave after the last
/// column, so all lanes of a wave have the same stride. The replay computes only this wave.
/// The recurrence reads GROUP nodes at the same time.
template <typename Real, bool REPLAY, int BLOCK, int GROUP>
__global__ void __launch_bounds__(BLOCK) block3_columns_kernel(Block3ColumnsArgs<Real, REPLAY> args) {
    using tenuon::core::Index;
    using M = tenuon::core::Math<Real>;
    __shared__ Block3Node<Real> nodes[BLOCK];
    __shared__ int any_bad;

    const Index n = args.n;
    const auto k = static_cast<Index>(blockIdx.y);
    const auto tid = static_cast<Index>(threadIdx.x);
    const auto lanes = static_cast<Index>(__builtin_amdgcn_wavefrontsize());
    const Index rhs_wave = REPLAY ? 0 : (n + lanes - 1) / lanes;
    const Index wave = static_cast<Index>(blockIdx.x) * (BLOCK / lanes) + __builtin_amdgcn_readfirstlane(tid / lanes);
    if (static_cast<Index>(blockIdx.x) * (BLOCK / lanes) > rhs_wave) {
        return;  // No column is left for this block.
    }
    const bool is_rhs = wave == rhs_wave;
    const Index column = wave * lanes + tid % lanes;
    const bool active = is_rhs ? (tid % lanes == 0) : (column < n);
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

    // Source column (Jacobian or right-hand side) and result column (a or b). All lanes of a
    // wave run the recurrence, because they share the node data. A lane without a column
    // computes the last column and writes nothing.
    const auto n3 = 3 * static_cast<std::int64_t>(n);
    const auto size = static_cast<std::int64_t>(sizeof(Real));
    const auto lane_column = static_cast<unsigned int>(is_rhs ? 0 : (active ? column : (n - 1)));
    const auto lane_bytes = lane_column * static_cast<unsigned int>(sizeof(Real));
    const Block3Column<const Real> source = {
        is_rhs ? args.rhs + case_offset * 3 : args.jac + case_offset * 3 * n3 + 1,
        is_rhs ? size : n3 * size, 3U * lane_bytes};
    const Block3Column<Real> result = {
        is_rhs ? args.b + case_offset : args.a + case_offset * n, is_rhs ? size : n * size, lane_bytes};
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
        if (wave > rhs_wave) {
            continue;
        }

        const int count = (n - base < BLOCK) ? static_cast<int>(n - base) : BLOCK;
        Block3Group<Real, GROUP> now;
        Block3Group<Real, GROUP> next;
        now.read(nodes, 0, count, source);
        bool good = true;
        for (int first = 0; first < count && good; first += GROUP) {
            // The values of the next group arrive while this group is computed.
            if (first + GROUP < count) {
                next.read(nodes, first + GROUP, count, source);
            }
            TENUON_UNROLL
            for (int j = 0; j < GROUP; ++j) {
                if (first + j >= count) {
                    break;
                }
                const Block3Lanes<Real>& nd = now.node[j];
                const int flags = nd.flags();
                if ((flags & kBlock3Bad) != 0) {
                    good = false;
                    break;
                }
                Real x0 = now.value[j][0];
                Real x1 = now.value[j][1];
                Real x2 = now.value[j][2];
                TENUON_UNROLL
                for (int p = 0; p < 2; ++p) {
                    if ((flags & kBlock3Slot[p]) != 0) {
                        Real up[2] = {(p == 0) ? last[0] : previous[0], (p == 0) ? last[1] : previous[1]};
                        if ((flags & kBlock3Load[p]) != 0) {
                            const Real* parent = result.at(nd.parent_node(p));
                            up[0] = parent[0];
                            up[1] = parent[plane];
                        }
                        TENUON_UNROLL
                        for (int c = 0; c < 2; ++c) {
                            x0 = M::fma(-nd.link(0, 2 * p + c), up[c], x0);
                            x1 = M::fma(-nd.link(1, 2 * p + c), up[c], x1);
                            x2 = M::fma(-nd.link(2, 2 * p + c), up[c], x2);
                        }
                    }
                }
                // First pivot.
                Real v0 = x0 * nd.inv_pivot(0);
                x1 = M::fma(-nd.factor(0), v0, x1);
                x2 = M::fma(-nd.factor(1), v0, x2);
                // Second pivot.
                const Real v1 = x1 * nd.inv_pivot(1);
                v0 = M::fma(-nd.factor(2), v1, v0);
                const Real v2 = M::fma(-nd.factor(3), v1, x2);

                if (active) {
                    Real* out = result.at(nd.node());
                    out[0] = v0;
                    out[plane] = v1;
                    out[2 * plane] = v2;
                }
                previous[0] = last[0];
                previous[1] = last[1];
                last[0] = v0;
                last[1] = v1;
            }
            now = next;
        }
    }

    if constexpr (!REPLAY) {
        if (failed && active) {
            // The reduced system of a failed case is the identity with a zero right-hand side.
            for (Index i = 0; i < n; ++i) {
                result.at(i)[2 * plane] = (i == column) ? Real(1) : Real(0);
            }
        }
        if (blockIdx.x == 0 && tid == 0) {
            args.bad[k] = failed;
        }
    } else if (failed && active) {
        for (Index i = 0; i < n; ++i) {
            result.at(i)[0] = args.b0[case_offset + i];
            result.at(i)[plane] = args.b0[case_size + case_offset + i];
            result.at(i)[2 * plane] = args.b0[2 * case_size + case_offset + i];
        }
    }
}

/// Start the kernel for all cases. Small systems use blocks of 64 threads and groups of two
/// nodes: a longer loop body needs more time for the first read of its instructions.
template <typename Real, bool REPLAY>
inline void launch_block3_columns(
    const Block3ColumnsArgs<Real, REPLAY>& args,
    const tenuon::core::Stream& stream) {
    // Waves have 32 or 64 lanes. The right-hand side needs one more wave.
    const auto threads = static_cast<unsigned int>(64 * ((args.n + 63) / 64 + 1));
    const auto cases = static_cast<unsigned int>(args.batch);
    if (args.n <= 32) {
        const dim3 grid(REPLAY ? 1U : (threads + 63U) / 64U, cases);
        block3_columns_kernel<Real, REPLAY, 64, 2><<<grid, 64, 0, stream.native_handle()>>>(args);
    } else {
        const dim3 grid(REPLAY ? 1U : (threads + 127U) / 128U, cases);
        block3_columns_kernel<Real, REPLAY, 128, 4><<<grid, 128, 0, stream.native_handle()>>>(args);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}

}  // namespace detail

#endif

}  // namespace tenuon::ops
