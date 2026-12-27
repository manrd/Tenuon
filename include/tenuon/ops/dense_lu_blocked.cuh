// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Blocked LU factorization with partial pivoting and the triangular solves for one dense
// system or a batch of dense systems of small or medium size on the GPU.
//
// Vendor libraries run many short kernels per block column, so a small system waits for
// kernel launches and host synchronizations most of the time. Here one launch does one
// step for a panel of kLuPanel columns:
//   - Every block (work-group) owns kLuPanel columns to the right of the factored panel. It
//     applies the row interchanges of the panel, solves with the unit lower triangle and
//     updates the rows below.
//   - Block 0 owns the next panel. It also factors this panel, so the next step can start
//     without a separate panel launch (look-ahead of one panel).
// A last kernel applies the later interchanges to the columns on the left. The result has
// the LAPACK format: L (unit diagonal) and U in place, and one-based row interchanges.
// All systems of a batch use the same launches, so a batch needs few more launches than one
// system.
//
// Two sizes use other methods:
//   - Up to kLuSmallRows rows, one kernel does the complete factorization. The starts of
//     several kernels need more time than the work of such a small system.
//   - Above kLuInnerRows rows, one block cannot keep a panel. The steps then stay inside an
//     outer block of kLuOuter columns, with panels of up to twice as many threads. After each
//     outer block, one kernel applies its interchanges to the columns on the right and
//     computes the rows of U, and one matrix product updates the rest. The caller supplies
//     the matrix product. The last kLuInnerRows rows use the normal steps.
// No kernel waits for another block of threads, and all kernels run in the order of the stream.
//
// The panel factorization keeps the rows of the panel in registers. In each column, every
// group of 32 threads writes its best pivot row to shared memory, and all threads read the
// best of these rows after one barrier. The update moves each row by one column to the
// left, so the current column is always the first one and all columns run the same code. A
// short loop matters here: an unrolled factorization does not fit in the instruction cache
// and waits for its own code.
//
// References:
//   - G. H. Golub and C. F. Van Loan, "Matrix Computations", 4th ed., Johns Hopkins
//     University Press, 2013, sections 3.1 to 3.4 (triangular systems, block LU, partial
//     pivoting).
//   - N. J. Higham, "Accuracy and Stability of Numerical Algorithms", 2nd ed., SIAM, 2002,
//     chapters 8, 9 and 13.
//   - P. E. Strazdins, "A comparison of lookahead and algorithmic blocking techniques for
//     parallel matrix factorization", Australian National University, TR-CS-98-07, 1998.
//   - J. J. Dongarra, J. Du Croz, S. Hammarling and I. Duff, "A set of level 3 basic linear
//     algebra subprograms", ACM Transactions on Mathematical Software 16(1), 1990 (matrix
//     product after an outer block).

#include <cstddef>
#include <type_traits>

#include "tenuon/core/config.hpp"
#include "tenuon/core/gpu_compat.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/gpu_math.hpp"

namespace tenuon::ops::detail {

inline constexpr int kLuThreads = 256;                    // threads of one block
inline constexpr int kLuGroup = 32;                       // threads that exchange values without shared memory
inline constexpr int kLuGroups = kLuThreads / kLuGroup;   // groups of one block
inline constexpr int kLuPanel = 16;                       // columns of one panel
inline constexpr int kLuGroupCols = kLuPanel / kLuGroups; // columns that one group solves and updates

/// Largest number of panel rows that one thread keeps in registers.
template <typename Real>
inline constexpr int kLuMaxSlots = std::is_same_v<Real, double> ? 4 : 8;

/// Rows that one thread updates together, and panel columns that it reads before it uses
/// them. More columns hide more of the memory latency but need more registers.
template <typename Real>
inline constexpr int kLuTileRows = std::is_same_v<Real, double> ? 4 : 8;
template <typename Real>
inline constexpr int kLuTileBatch = std::is_same_v<Real, double> ? 4 : 8;

/// Largest system that one block of threads factors completely, see lu_small_kernel.
inline constexpr int kLuSmallRows = 64;

/// Largest system without outer blocks: one block of kLuThreads threads keeps each panel.
template <typename Real>
inline constexpr int kLuInnerRows = kLuMaxSlots<Real> * kLuThreads;

/// Columns and panels of one outer block.
inline constexpr int kLuOuter = 128;
inline constexpr int kLuOuterPanels = kLuOuter / kLuPanel;

/// Largest system of the blocked kernels, and largest leading dimension. The kernels
/// address kLuGroup columns with 32-bit byte offsets.
template <typename Real>
inline constexpr int kLuMaxRows = std::is_same_v<Real, double> ? kLuInnerRows<Real> : 2 * kLuInnerRows<Real>;
inline constexpr long long kLuMaxStride = 1LL << 23;

/// Interchange record of one panel: the source rows of the kLuPanel top rows, the target
/// rows and the source rows of the displaced rows, the number of displaced rows, and the
/// number of all rows that move.
inline constexpr int kLuMoveTargets = kLuPanel;
inline constexpr int kLuMoveSources = 2 * kLuPanel;
inline constexpr int kLuMoveCount = 3 * kLuPanel;
inline constexpr int kLuMoveTotal = 3 * kLuPanel + 1;
inline constexpr int kLuMoveInts = 3 * kLuPanel + 2;

/// Interchange record of one outer block, with the same order: the source rows of its
/// kLuOuter top rows, the targets, the sources and the number of the displaced rows.
inline constexpr int kLuOuterCount = 3 * kLuOuter;
inline constexpr int kLuOuterInts = 3 * kLuOuter + 1;

/// Integers of device workspace for lu_factorize_blocked. The first n values are the row
/// permutation that lu_solve_blocked reads. The next values are the status code, the records
/// of all panels and the record of the current outer block.
[[nodiscard]] constexpr std::size_t lu_workspace_ints(int n) noexcept {
    return static_cast<std::size_t>(n) + 1U +
           static_cast<std::size_t>((n + kLuPanel - 1) / kLuPanel) * static_cast<std::size_t>(kLuMoveInts) +
           static_cast<std::size_t>((n > kLuInnerRows<double>) ? kLuOuterInts : 0);
}

/// Batch of systems with the same size. The distances are the numbers of values between two
/// matrices, two sets of right-hand sides and two workspaces. A single system needs none.
struct LuBatch {
    int count = 1;
    long long matrix = 0;
    long long rhs = 0;
    long long work = 0;
};

}  // namespace tenuon::ops::detail

#if TENUON_GPU_DEVICE_COMPILATION

namespace tenuon::ops::detail {

/// Magnitude of v as two unsigned integers. A larger magnitude has a larger upper part, or
/// the same upper part and a larger lower part. The upper part is not zero, so zero marks a
/// thread without a value.
struct LuMagnitude {
    unsigned int upper;
    unsigned int lower;
};

__device__ TENUON_FORCEINLINE LuMagnitude lu_magnitude(double v) noexcept {
    return {(static_cast<unsigned int>(__double2hiint(v)) & 0x7FFFFFFFU) + 1U,
            static_cast<unsigned int>(__double2loint(v))};
}

__device__ TENUON_FORCEINLINE LuMagnitude lu_magnitude(float v) noexcept {
    return {(static_cast<unsigned int>(__float_as_int(v)) & 0x7FFFFFFFU) + 1U, 0U};
}

/// True if v and 1 / v are normal numbers with a margin of a few powers of two.
__device__ TENUON_FORCEINLINE bool lu_regular(double v) noexcept {
    const double m = fabs(v);
    return m >= 0x1p-1020 && m <= 0x1p1020;
}

__device__ TENUON_FORCEINLINE bool lu_regular(float v) noexcept {
    const float m = fabsf(v);
    return m >= 0x1p-124F && m <= 0x1p124F;
}

/// Power of two that moves a value outside the range of lu_regular into this range.
__device__ TENUON_FORCEINLINE double lu_scale(double v) noexcept {
    return (fabs(v) < 1.0) ? 0x1p100 : 0x1p-100;
}

__device__ TENUON_FORCEINLINE float lu_scale(float v) noexcept {
    return (fabsf(v) < 1.0F) ? 0x1p64F : 0x1p-64F;
}

/// 1 / v with an error of about one unit in the last place for a value that is regular.
__device__ TENUON_FORCEINLINE double lu_reciprocal(double v) noexcept {
    return reciprocal_f64(v);
}

__device__ TENUON_FORCEINLINE float lu_reciprocal(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    // The hardware estimate has an error of one unit. One Newton step removes most of it.
    const float r0 = __builtin_amdgcn_rcpf(v);
    return fmaf(r0, fmaf(-v, r0, 1.0F), r0);
#else
    return 1.0F / v;
#endif
}

/// Barrier of the block that only orders shared memory. It does not wait for the global
/// memory, so it needs less time than __syncthreads.
__device__ TENUON_FORCEINLINE void lu_shared_barrier() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang_major__) && (__clang_major__ >= 20)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

/// Value at a byte offset from a base address that all threads share. The memory
/// instruction adds a 32-bit offset without extra registers.
template <typename Real>
__device__ TENUON_FORCEINLINE const Real* lu_at(const Real* base, unsigned int bytes) noexcept {
    return reinterpret_cast<const Real*>(reinterpret_cast<const char*>(base) + bytes);
}

template <typename Real>
__device__ TENUON_FORCEINLINE Real* lu_at(Real* base, unsigned int bytes) noexcept {
    return reinterpret_cast<Real*>(reinterpret_cast<char*>(base) + bytes);
}

/// Bytes between two columns, and bytes from the first row of a column to row i.
template <typename Real>
__device__ TENUON_FORCEINLINE unsigned int lu_column_bytes(long long ld) noexcept {
    return static_cast<unsigned int>(ld) * static_cast<unsigned int>(sizeof(Real));
}

template <typename Real>
__device__ TENUON_FORCEINLINE unsigned int lu_row_bytes(int i) noexcept {
    return static_cast<unsigned int>(i) * static_cast<unsigned int>(sizeof(Real));
}

/// Keep the enclosing branch. Without this call, the HIP compiler can compute the two sides
/// of a rare branch in all cases and select a result.
__device__ TENUON_FORCEINLINE void lu_keep_branch() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("");
#endif
}

/// Return v, but the HIP compiler cannot know its value. Comparisons with the result stay in
/// the loop that contains the call. The compiler moves comparisons with a constant value out
/// of the loop, and the scalar registers cannot hold the results of a long unrolled loop.
__device__ TENUON_FORCEINLINE int lu_opaque(int v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__("" : "+v"(v));
#endif
    return v;
}

#if defined(__HIPCC__)
/// Value v of one lane of the wave.
__device__ TENUON_FORCEINLINE int lu_read_lane(int v, int lane) noexcept {
    return __builtin_amdgcn_readlane(v, lane);
}

__device__ TENUON_FORCEINLINE unsigned int lu_read_lane(unsigned int v, int lane) noexcept {
    return static_cast<unsigned int>(__builtin_amdgcn_readlane(static_cast<int>(v), lane));
}

__device__ TENUON_FORCEINLINE float lu_read_lane(float v, int lane) noexcept {
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), lane));
}

__device__ TENUON_FORCEINLINE double lu_read_lane(double v, int lane) noexcept {
    const int lo = __builtin_amdgcn_readlane(__double2loint(v), lane);
    const int hi = __builtin_amdgcn_readlane(__double2hiint(v), lane);
    return __hiloint2double(hi, lo);
}
#endif

/// Value v of thread `lane` of the group of the calling thread. All threads of the group
/// must make this call.
template <typename T>
__device__ TENUON_FORCEINLINE T lu_from_lane(T v, int lane) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    if (__builtin_amdgcn_wavefrontsize() == 2 * kLuGroup) {
        // A wave of 64 lanes holds two groups. The empty statement selects a 64-bit value here.
        // Without it, the compiler selects at the first use, and both values stay in scalar
        // registers, which are not sufficient for a pivot row in float64.
        const T low = lu_read_lane(v, lane);
        const T high = lu_read_lane(v, lane + kLuGroup);
        T value = ((threadIdx.x & static_cast<unsigned int>(kLuGroup)) != 0U) ? high : low;
        if constexpr (sizeof(T) == 8U) {
            __asm__("" : "+v"(value));
        }
        return value;
    }
    return lu_read_lane(v, lane);
#elif defined(__CUDA_ARCH__)
    return __shfl_sync(0xffffffffu, v, lane);
#else
    (void)lane;
    return v;
#endif
}

__device__ TENUON_FORCEINLINE unsigned int lu_larger(unsigned int a, unsigned int b) noexcept {
    return (a > b) ? a : b;
}

/// Largest value of v in the first LANES threads (8, 16 or 32) of the group of the calling
/// thread.
template <int LANES>
__device__ TENUON_FORCEINLINE unsigned int lu_group_max(unsigned int v) noexcept {
    static_assert(LANES == 8 || LANES == 16 || LANES == kLuGroup);
#if defined(__HIP_DEVICE_COMPILE__)
    // Lane patterns of the DPP control: swap pairs, swap pairs of pairs, mirror 8 lanes,
    // mirror 16 lanes.
    v = lu_larger(v, __builtin_amdgcn_update_dpp(v, v, 0xB1, 0xF, 0xF, true));
    v = lu_larger(v, __builtin_amdgcn_update_dpp(v, v, 0x4E, 0xF, 0xF, true));
    v = lu_larger(v, __builtin_amdgcn_update_dpp(v, v, 0x141, 0xF, 0xF, true));
    if constexpr (LANES == 8) {
        return lu_from_lane(v, 0);
    } else {
        v = lu_larger(v, __builtin_amdgcn_update_dpp(v, v, 0x140, 0xF, 0xF, true));
        const unsigned int low = lu_from_lane(v, 0);
        return (LANES == 16) ? low : lu_larger(low, lu_from_lane(v, 16));
    }
#elif defined(__CUDA_ARCH__)
    for (int d = 1; d < LANES; d *= 2) {
        v = lu_larger(v, __shfl_xor_sync(0xffffffffu, v, d));
    }
    return lu_from_lane(v, 0);
#else
    return v;
#endif
}

/// Threads of the group of the calling thread for which v is true, one bit for each thread.
__device__ TENUON_FORCEINLINE unsigned int lu_group_mask(bool v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const unsigned long long mask = __builtin_amdgcn_ballot_w64(v);
    const bool upper = __builtin_amdgcn_wavefrontsize() == 2 * kLuGroup &&
                       (threadIdx.x & static_cast<unsigned int>(kLuGroup)) != 0U;
    return static_cast<unsigned int>(upper ? (mask >> kLuGroup) : mask);
#elif defined(__CUDA_ARCH__)
    return __ballot_sync(0xffffffffu, v);
#else
    return v ? 1U : 0U;
#endif
}

/// Thread with the largest magnitude in the first LANES threads (8, 16 or 32) of a group. The
/// lower thread wins between equal magnitudes. Most columns need only the upper parts.
template <typename Real, int LANES>
__device__ TENUON_FORCEINLINE int lu_best_lane(LuMagnitude m) noexcept {
    constexpr unsigned int kLanes = (LANES == kLuGroup) ? ~0U : ((1U << LANES) - 1U);
    const unsigned int upper = lu_group_max<LANES>(m.upper);
    unsigned int mask = lu_group_mask(m.upper == upper) & kLanes;
    if constexpr (std::is_same_v<Real, double>) {
        if ((mask & (mask - 1U)) != 0U) {
            lu_keep_branch();
            const unsigned int rest = (m.upper == upper) ? m.lower : 0U;
            const unsigned int lower = lu_group_max<LANES>(rest);
            mask = lu_group_mask((m.upper == upper) & (m.lower == lower)) & kLanes;
        }
    }
    return __ffs(static_cast<int>(mask)) - 1;
}

/// Solve L X = B for a unit lower triangle of ROWS rows. Thread i of each group holds row
/// i: l[q] is L(i, q) for q < i and zero for the other q, and x[c] is column c of the row.
/// The groups solve different columns.
template <int ROWS, int COLS, typename Real>
__device__ TENUON_FORCEINLINE void lu_solve_unit_lower(const Real (&l)[ROWS], Real (&x)[COLS]) noexcept {
    TENUON_UNROLL
    for (int q = 0; q < ROWS - 1; ++q) {
        TENUON_UNROLL
        for (int c = 0; c < COLS; ++c) {
            x[c] = tenuon::core::Math<Real>::fma(-l[q], lu_from_lane(x[c], q), x[c]);
        }
    }
}

/// Apply one factored panel (columns k to k + kLuPanel - 1) to the nc columns from c0: row
/// interchanges, solve with the unit lower triangle, update of the rows below. Each group
/// of threads does all this for its own columns. `moves` is the record of the panel.
template <typename Real>
__device__ TENUON_FORCEINLINE void lu_update_columns(
    Real* TENUON_RESTRICT a, long long ld, int n, int k, int c0, int nc,
    const int* TENUON_RESTRICT moves) noexcept {
    using M = tenuon::core::Math<Real>;
    constexpr int kRows = kLuTileRows<Real>;
    constexpr int kBatch = kLuTileBatch<Real>;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t % kLuGroup;
    const int col = (t / kLuGroup) * kLuGroupCols;
    const unsigned int step = lu_column_bytes<Real>(ld);
    const Real* const panel = a + k * ld;
    Real* const columns = a + c0 * ld;

    // Thread i of the group moves the values of top row i and of displaced row i. Read all
    // values before the first write: a displaced row is the source of a top row. All loads
    // are unconditional: a load in a branch waits for the memory alone.
    const bool top = lane < kLuPanel;
    const int part = min(lane, kLuPanel - 1);
    const int top_source = moves[part];
    const int displaced_target = moves[kLuMoveTargets + part];
    const int source = moves[kLuMoveSources + part];
    const bool displaced = lane < moves[kLuMoveCount];
    const int displaced_source = displaced ? source : k;
    Real l[kLuPanel];
    TENUON_UNROLL
    for (int q = 0; q < kLuPanel; ++q) {
        const Real v = *lu_at(panel, lu_row_bytes<Real>(k + part) + static_cast<unsigned int>(q) * step);
        l[q] = (top & (q < lane)) ? v : Real(0);
    }
    unsigned int column[kLuGroupCols];
    Real x[kLuGroupCols];
    Real moved[kLuGroupCols];
    TENUON_UNROLL
    for (int c = 0; c < kLuGroupCols; ++c) {
        column[c] = static_cast<unsigned int>(min(col + c, nc - 1)) * step;
        x[c] = *lu_at(columns, column[c] + lu_row_bytes<Real>(top_source));
        moved[c] = *lu_at(columns, column[c] + lu_row_bytes<Real>(displaced_source));
    }
    __syncthreads();
    if (displaced) {
        TENUON_UNROLL
        for (int c = 0; c < kLuGroupCols; ++c) {
            if (col + c < nc) {
                *lu_at(columns, column[c] + lu_row_bytes<Real>(displaced_target)) = moved[c];
            }
        }
    }
    lu_solve_unit_lower(l, x);
    __syncthreads();
    if (col >= nc) {
        return;
    }
    if (top) {
        TENUON_UNROLL
        for (int c = 0; c < kLuGroupCols; ++c) {
            if (col + c < nc) {
                *lu_at(columns, column[c] + lu_row_bytes<Real>(k + lane)) = x[c];
            }
        }
    }

    // One thread updates tiles of kRows x kLuGroupCols values, from the last row up. All
    // threads of a group run the same number of tiles. Values above the first row of the
    // update stay unchanged.
    const int first = k + kLuPanel;
    TENUON_NO_UNROLL
    for (int end = n; end > first; end -= kRows * kLuGroup) {
        const int r = max(end - kRows * (1 + lane), 0);
        Real v[kLuGroupCols][kRows];
        TENUON_UNROLL
        for (int c = 0; c < kLuGroupCols; ++c) {
            const Real* const p = lu_at(columns, column[c] + lu_row_bytes<Real>(r));
            TENUON_UNROLL
            for (int i = 0; i < kRows; ++i) {
                v[c][i] = p[i];
            }
        }
        unsigned int offset = lu_row_bytes<Real>(r);
        TENUON_NO_UNROLL
        for (int q0 = 0; q0 < kLuPanel; q0 += kBatch) {
            Real w[kBatch][kRows];
            TENUON_UNROLL
            for (int q = 0; q < kBatch; ++q) {
                const Real* const p = lu_at(panel, offset);
                TENUON_UNROLL
                for (int i = 0; i < kRows; ++i) {
                    w[q][i] = p[i];
                }
                offset += step;
            }
            TENUON_UNROLL
            for (int q = 0; q < kBatch; ++q) {
                TENUON_UNROLL
                for (int c = 0; c < kLuGroupCols; ++c) {
                    const Real u = lu_from_lane(x[c], q0 + q);
                    TENUON_UNROLL
                    for (int i = 0; i < kRows; ++i) {
                        v[c][i] = M::fma(-w[q][i], u, v[c][i]);
                    }
                }
            }
        }
        const int valid = end - kRows * (1 + lane) - first;
        TENUON_UNROLL
        for (int c = 0; c < kLuGroupCols; ++c) {
            Real* const p = lu_at(columns, column[c] + lu_row_bytes<Real>(r));
            if (col + c < nc) {
                if (valid >= 0) {
                    TENUON_UNROLL
                    for (int i = 0; i < kRows; ++i) {
                        p[i] = v[c][i];
                    }
                } else {
                    TENUON_UNROLL
                    for (int i = 1; i < kRows; ++i) {
                        if (valid + i >= 0) {
                            p[i] = v[c][i];
                        }
                    }
                }
            }
        }
    }
}

/// Shared memory for one column of the panel: the pivot candidate of each group, and the
/// row that the pivot row replaces. The threads of a group read consecutive values, so the
/// reads do not wait for the same memory bank.
template <typename Real, int GROUPS>
struct LuPivotRows {
    Real values[GROUPS][kLuPanel];
    Real replaced[kLuPanel];
    Real inverse[GROUPS];           // reciprocal of the first value of the candidate
    LuMagnitude magnitude[GROUPS];  // of the first value of the candidate
    int index[GROUPS];              // row of the panel
    int origin[GROUPS + 1];         // row of the panel before the interchanges
};

/// Factor the panel of w columns at the diagonal entry j0 with partial pivoting. Thread t
/// of the THREADS threads keeps the rows t, t + THREADS, ... of the panel in registers. The columns use the two
/// parts of `exchange` in turn, so one barrier per column is sufficient. A panel with
/// w < kLuPanel is the last one and has w rows.
template <int SLOTS, int THREADS, typename Real>
__device__ TENUON_FORCEINLINE void lu_factor_panel(
    Real* TENUON_RESTRICT a, long long ld, int n, int j0, int w,
    int* TENUON_RESTRICT ipiv, int* TENUON_RESTRICT moves, int* TENUON_RESTRICT info,
    LuPivotRows<Real, THREADS / kLuGroup>* exchange, int* counts) noexcept {
    using M = tenuon::core::Math<Real>;
    constexpr int kGroups = THREADS / kLuGroup;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t % kLuGroup;
    const int group = t / kLuGroup;
    const int rows = n - j0;
    const unsigned int step = lu_column_bytes<Real>(ld);
    Real* const panel = a + j0 + j0 * ld;
    Real r[SLOTS][kLuPanel];
    int origin[SLOTS];
    TENUON_UNROLL
    for (int s = 0; s < SLOTS; ++s) {
        // Rows that do not exist have the values of the last row. No result uses them.
        const int i = t + s * THREADS;
        const unsigned int row = lu_row_bytes<Real>(min(i, rows - 1));
        origin[s] = i;
        TENUON_UNROLL
        for (int c = 0; c < kLuPanel; ++c) {
            const int column = (SLOTS > 1) ? c : min(c, w - 1);
            r[s][c] = *lu_at(panel, row + static_cast<unsigned int>(column) * step);
        }
    }
    if (t < 2) {
        counts[t] = 0;
    }
    int own_pivot = 0;  // pivot row of column t
    int zero = -1;      // first column with a zero pivot

    TENUON_NO_UNROLL
    for (int j = 0; j < w; ++j) {
        LuPivotRows<Real, kGroups>& shared = exchange[j % 2];

        // Best row of this thread, then of its group. The candidates compute their
        // reciprocals while the search runs.
        int slot = -1;
        Real candidate = Real(0);
        TENUON_UNROLL
        for (int s = 0; s < SLOTS; ++s) {
            const int i = t + s * THREADS;
            const bool better = (i >= j) & (i < rows) & ((slot < 0) | (M::abs(r[s][0]) > M::abs(candidate)));
            slot = better ? s : slot;
            candidate = better ? r[s][0] : candidate;
        }
        const Real reciprocal = lu_reciprocal(candidate);
        LuMagnitude magnitude = lu_magnitude(candidate);
        magnitude.upper = (slot >= 0) ? magnitude.upper : 0U;
        if (lane == lu_best_lane<Real, kLuGroup>(magnitude)) {
            TENUON_UNROLL
            for (int s = 0; s < SLOTS; ++s) {
                if (s == slot) {
                    TENUON_UNROLL
                    for (int c = 0; c < kLuPanel; ++c) {
                        shared.values[group][c] = r[s][c];
                    }
                    shared.origin[group] = origin[s];
                }
            }
            shared.magnitude[group] = magnitude;
            shared.inverse[group] = reciprocal;
            shared.index[group] = t + slot * THREADS;
        }
        if (t == j) {
            TENUON_UNROLL
            for (int c = 0; c < kLuPanel; ++c) {
                shared.replaced[c] = r[0][c];
            }
            shared.origin[kGroups] = origin[0];
        }
        lu_shared_barrier();

        // Thread c of a group (modulo 16) reads value c of all candidates and of the row that
        // the pivot row replaces, so one round trip to the shared memory is sufficient. The
        // empty statement keeps the reads together. Without it, the compiler moves each read
        // to the first use of its value, and the reads wait for each other.
        const int position = lane % kLuPanel;
        const int g = lane % kGroups;
        Real part[kGroups];
        TENUON_UNROLL
        for (int q = 0; q < kGroups; ++q) {
            part[q] = shared.values[q][position];
        }
        const Real old_value = shared.replaced[position];
        const Real group_inverse = shared.inverse[g];
        const LuMagnitude group_magnitude = shared.magnitude[g];
        const int group_index = shared.index[g];
        const int group_origin = shared.origin[g];
        const int old_origin = shared.origin[kGroups];
#if defined(__HIP_DEVICE_COMPILE__)
        static_assert(kGroups == 8 || kGroups == 16);
        if constexpr (kGroups == 16) {
            __asm__ volatile("" : : "v"(part[0]), "v"(part[1]), "v"(part[2]), "v"(part[3]), "v"(part[4]),
                             "v"(part[5]), "v"(part[6]), "v"(part[7]), "v"(part[8]), "v"(part[9]), "v"(part[10]),
                             "v"(part[11]), "v"(part[12]), "v"(part[13]), "v"(part[14]), "v"(part[15]),
                             "v"(old_value), "v"(group_inverse), "v"(group_magnitude.upper),
                             "v"(group_magnitude.lower), "v"(group_index), "v"(group_origin), "v"(old_origin));
        } else {
            __asm__ volatile("" : : "v"(part[0]), "v"(part[1]), "v"(part[2]), "v"(part[3]), "v"(part[4]),
                             "v"(part[5]), "v"(part[6]), "v"(part[7]), "v"(old_value), "v"(group_inverse),
                             "v"(group_magnitude.upper), "v"(group_magnitude.lower), "v"(group_index),
                             "v"(group_origin), "v"(old_origin));
        }
#endif

        // Best row of the block.
        const int winner = lu_best_lane<Real, kGroups>(group_magnitude);
        const int pivot = lu_from_lane(group_index, winner);
        const Real inv = lu_from_lane(group_inverse, winner);
        Real value = part[0];
        TENUON_UNROLL
        for (int q = 1; q < kGroups; ++q) {
            value = (winner == q) ? part[q] : value;
        }

        // Row interchange.
        if ((group == winner) & (pivot != j)) {
            Real old[kLuPanel];
            TENUON_UNROLL
            for (int c = 0; c < kLuPanel; ++c) {
                old[c] = lu_from_lane(old_value, c);
            }
            TENUON_UNROLL
            for (int s = 0; s < SLOTS; ++s) {
                if (t + s * THREADS == pivot) {
                    TENUON_UNROLL
                    for (int c = 0; c < kLuPanel; ++c) {
                        r[s][c] = old[c];
                    }
                    origin[s] = old_origin;
                }
            }
        }
        if (group == 0) {
            Real top[kLuPanel];
            TENUON_UNROLL
            for (int c = 0; c < kLuPanel; ++c) {
                top[c] = lu_from_lane(value, c);
            }
            const int top_origin = lu_from_lane(group_origin, winner);
            if (t == j) {
                TENUON_UNROLL
                for (int c = 0; c < kLuPanel; ++c) {
                    r[0][c] = top[c];
                }
                origin[0] = top_origin;
                own_pivot = pivot;
            }
        }

        // The last j values of the pivot row belong to complete columns. The update does not
        // change these columns.
        const Real masked = (position < kLuPanel - j) ? value : Real(0);
        Real u[kLuPanel];
        TENUON_UNROLL
        for (int c = 0; c < kLuPanel; ++c) {
            u[c] = lu_from_lane(masked, c);
        }

        // Multipliers. A row that is complete, or that does not exist, has the multiplier
        // zero in the update.
        const Real d = u[0];
        Real l[SLOTS];
        TENUON_UNROLL
        for (int s = 0; s < SLOTS; ++s) {
            l[s] = r[s][0] * inv;
        }
        if (!lu_regular(d)) {
            lu_keep_branch();
            zero = ((d == Real(0)) & (zero < 0)) ? j : zero;
            TENUON_UNROLL
            for (int s = 0; s < SLOTS; ++s) {
                l[s] = (d != Real(0)) ? (r[s][0] / d) : Real(0);
            }
        }
        Real last[SLOTS];
        TENUON_UNROLL
        for (int s = 0; s < SLOTS; ++s) {
            const int i = t + s * THREADS;
            const bool below = (i > j) & (i < rows);
            last[s] = below ? l[s] : r[s][0];
            l[s] = below ? l[s] : Real(0);
        }

        // Update the rows and move them by one column. In float64, groups of four complete
        // columns only move.
        TENUON_UNROLL
        for (int q = 0; q < kLuPanel; q += 4) {
            if (std::is_same_v<Real, float> || q == 0 || q < kLuPanel - j) {
                TENUON_UNROLL
                for (int c = q; c < q + 4; ++c) {
                    TENUON_UNROLL
                    for (int s = 0; s < SLOTS; ++s) {
                        if (c > 0) {
                            r[s][c - 1] = M::fma(-l[s], u[c], r[s][c]);
                        }
                    }
                }
            } else {
                TENUON_UNROLL
                for (int c = q; c < q + 4; ++c) {
                    TENUON_UNROLL
                    for (int s = 0; s < SLOTS; ++s) {
                        r[s][c - 1] = r[s][c];
                    }
                }
            }
        }
        TENUON_UNROLL
        for (int s = 0; s < SLOTS; ++s) {
            r[s][kLuPanel - 1] = last[s];
        }
    }

    // Write the panel, the interchanges and the record of the moved rows. After w columns,
    // position c of the rows holds column (c + w) % kLuPanel.
    TENUON_UNROLL
    for (int s = 0; s < SLOTS; ++s) {
        const int i = t + s * THREADS;
        if (i < rows) {
            TENUON_UNROLL
            for (int c = 0; c < kLuPanel; ++c) {
                const int column = (SLOTS > 1) ? c : ((c + w) % kLuPanel);
                if (SLOTS > 1 || column < w) {
                    *lu_at(panel, lu_row_bytes<Real>(i) + static_cast<unsigned int>(column) * step) = r[s][c];
                }
            }
            if (i < w) {
                moves[i] = j0 + origin[s];
            } else if (origin[s] != i) {
                const int q = atomicAdd(&counts[0], 1);
                moves[kLuMoveTargets + q] = j0 + i;
                moves[kLuMoveSources + q] = j0 + origin[s];
            }
            if (origin[s] != i) {
                (void)atomicAdd(&counts[1], 1);
            }
        }
    }
    if (t < w) {
        ipiv[j0 + t] = j0 + own_pivot + 1;
    }
    if (t == 0 && zero >= 0 && *info == 0) {
        *info = j0 + zero + 1;
    }
    __syncthreads();
    if (t < 2) {
        moves[kLuMoveCount + t] = counts[t];
    }
}

/// Shared memory for one column of a small system: the pivot candidate of each group.
template <typename Real>
struct LuSmallRows {
    static constexpr int kGroups = kLuSmallRows / kLuGroup;
    Real values[kGroups][kLuSmallRows];
    Real inverse[kGroups];           // reciprocal of the first value of the candidate
    LuMagnitude magnitude[kGroups];  // of the first value of the candidate
    int position[kGroups];           // row of the candidate after the earlier interchanges
};

/// Factor a system with up to kLuSmallRows rows. Thread t keeps row t of the matrix in
/// registers, and block s works on system s. The rows do not move: each thread knows the
/// position of its row after the interchanges. As in lu_factor_panel, the update moves the
/// values by one column to the left, so all columns run the same code. The kernel writes the
/// same results as the steps for larger systems and lu_finish_kernel together.
template <typename Real>
__global__ void __launch_bounds__(kLuSmallRows) lu_small_kernel(
    Real* TENUON_RESTRICT matrices, long long ld, int n, int* TENUON_RESTRICT all_ipiv,
    int* TENUON_RESTRICT all_perm, int* TENUON_RESTRICT info_out, LuBatch batch) {
    using M = tenuon::core::Math<Real>;
    static_assert(LuSmallRows<Real>::kGroups == 2);
    constexpr int kSkip = 8;  // columns of one branch in the update
    __shared__ LuSmallRows<Real> exchange[2];
    const long long system = blockIdx.x;
    Real* const a = matrices + system * batch.matrix;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t % kLuGroup;
    const int group = t / kLuGroup;
    const unsigned int step = lu_column_bytes<Real>(ld);

    // Rows and columns that do not exist have copies of the last ones. No result uses them.
    Real r[kLuSmallRows];
    const unsigned int row = lu_row_bytes<Real>(min(t, n - 1));
    TENUON_UNROLL
    for (int c = 0; c < kLuSmallRows; ++c) {
        r[c] = *lu_at(a, row + static_cast<unsigned int>(min(c, n - 1)) * step);
    }
    int position = t;
    int own_pivot = 0;  // pivot row of column t
    int zero = 0;       // one-based index of the first column with a zero pivot

    TENUON_NO_UNROLL
    for (int j = 0; j < n; ++j) {
        LuSmallRows<Real>& shared = exchange[j % 2];
        const bool active = (t < n) & (position >= j);
        const Real reciprocal = lu_reciprocal(r[0]);
        LuMagnitude magnitude = lu_magnitude(r[0]);
        magnitude.upper = active ? magnitude.upper : 0U;
        if (lane == lu_best_lane<Real, kLuGroup>(magnitude)) {
            TENUON_UNROLL
            for (int c = 0; c < kLuSmallRows; ++c) {
                shared.values[group][c] = r[c];
            }
            shared.magnitude[group] = magnitude;
            shared.inverse[group] = reciprocal;
            shared.position[group] = position;
        }
        lu_shared_barrier();

        // Thread c of a group reads the values c and c + kLuGroup of both candidates. The empty
        // statement keeps the reads together, see lu_factor_panel.
        const Real low[2] = {shared.values[0][lane], shared.values[1][lane]};
        const Real high[2] = {shared.values[0][lane + kLuGroup], shared.values[1][lane + kLuGroup]};
        const Real inverse[2] = {shared.inverse[0], shared.inverse[1]};
        const LuMagnitude best[2] = {shared.magnitude[0], shared.magnitude[1]};
        const int candidate[2] = {shared.position[0], shared.position[1]};
#if defined(__HIP_DEVICE_COMPILE__)
        __asm__ volatile("" : : "v"(low[0]), "v"(low[1]), "v"(high[0]), "v"(high[1]), "v"(inverse[0]),
                         "v"(inverse[1]), "v"(best[0].upper), "v"(best[0].lower), "v"(best[1].upper),
                         "v"(best[1].lower), "v"(candidate[0]), "v"(candidate[1]));
#endif
        const bool same = best[0].upper == best[1].upper;
        const bool larger = (best[1].upper > best[0].upper) | (same & (best[1].lower > best[0].lower));
        const bool first = same & (best[1].lower == best[0].lower) & (candidate[1] < candidate[0]);
        const bool second = larger | first;
        const int pivot = second ? candidate[1] : candidate[0];
        const Real inv = second ? inverse[1] : inverse[0];

        // The last j values of the pivot row belong to complete columns. The update does not
        // change these columns.
        const Real u_low = (lane < kLuSmallRows - j) ? (second ? low[1] : low[0]) : Real(0);
        const Real u_high = (lane + kLuGroup < kLuSmallRows - j) ? (second ? high[1] : high[0]) : Real(0);

        // Interchange of row j and the pivot row.
        const bool below = active & (position != pivot);
        position = (active & (position == pivot)) ? j : ((position == j) ? pivot : position);
        own_pivot = (t == j) ? pivot : own_pivot;

        // Multiplier. A row that is complete, or that does not exist, has the multiplier zero in
        // the update.
        const Real d = lu_from_lane(u_low, 0);
        Real l = r[0] * inv;
        if (!lu_regular(d)) {
            lu_keep_branch();
            zero = ((d == Real(0)) & (zero == 0)) ? (j + 1) : zero;
            l = (d != Real(0)) ? (r[0] / d) : Real(0);
        }
        const Real last = below ? l : r[0];
        l = below ? l : Real(0);

        // Update the row and move it by one column. Groups of complete columns only move.
        TENUON_UNROLL
        for (int q = 0; q < kLuSmallRows; q += kSkip) {
            if (q == 0 || q < kLuSmallRows - j) {
                TENUON_UNROLL
                for (int c = q; c < q + kSkip; ++c) {
                    const Real u = lu_from_lane((c < kLuGroup) ? u_low : u_high, c % kLuGroup);
                    if (c > 0) {
                        r[c - 1] = M::fma(-l, u, r[c]);
                    }
                }
            } else {
                TENUON_UNROLL
                for (int c = q; c < q + kSkip; ++c) {
                    r[c - 1] = r[c];
                }
            }
        }
        r[kLuSmallRows - 1] = last;
    }

    // After n columns, value c of a row belongs to column (c + n) % kLuSmallRows.
    if (t < n) {
        TENUON_UNROLL
        for (int c = 0; c < kLuSmallRows; ++c) {
            const int column = (c + n) % kLuSmallRows;
            if (column < n) {
                *lu_at(a, lu_row_bytes<Real>(position) + static_cast<unsigned int>(column) * step) = r[c];
            }
        }
        all_perm[system * batch.work + position] = t;
        all_ipiv[system * n + t] = own_pivot + 1;
    }
    if (t == 0) {
        info_out[system] = zero;
    }
}

/// One step of the factorization, see the top of this file. k is the first column of the
/// factored panel. A launch without moves_in only factors the next panel, and the first step
/// (k = -kLuPanel) is such a launch. A launch with SLOTS = 0 only updates. The next panel has
/// at most SLOTS * THREADS rows. Block (s, b) works on block b of system s, so the panels of
/// all systems start first.
template <typename Real, int SLOTS, int THREADS>
__global__ void __launch_bounds__(THREADS) lu_step_kernel(
    Real* TENUON_RESTRICT matrices, long long ld, int n, int k, int* TENUON_RESTRICT ipiv,
    const int* TENUON_RESTRICT moves_in, int* TENUON_RESTRICT moves_out, int* TENUON_RESTRICT info, LuBatch batch) {
    __shared__ LuPivotRows<Real, THREADS / kLuGroup> exchange[2];
    __shared__ int counts[2];
    const long long system = blockIdx.x;
    const long long work = system * batch.work;
    Real* const a = matrices + system * batch.matrix;
    const int c0 = k + kLuPanel + static_cast<int>(blockIdx.y) * kLuPanel;
    const int nc = min(kLuPanel, n - c0);
    if (k >= 0) {
        if (SLOTS == 0 || moves_in != nullptr) {
            lu_update_columns<Real>(a, ld, n, k, c0, nc, moves_in + work);
        }
    } else if (threadIdx.x == 0) {
        info[work] = 0;
    }
    if constexpr (SLOTS > 0) {
        if (blockIdx.y == 0) {
            __syncthreads();
            lu_factor_panel<SLOTS, THREADS, Real>(
                a, ld, n, c0, nc, ipiv + system * n, moves_out + work, info + work, exchange, counts);
        }
    }
}

/// Interchange record of one panel for one thread: the source row of its target row. Threads 0
/// to 15 have the top rows of the panel at row j0, and the next 16 threads the displaced rows.
/// Without a move, both rows are -1.
__device__ TENUON_FORCEINLINE void lu_read_move(
    const int* TENUON_RESTRICT record, int t, int n, int j0, int& target, int& source) noexcept {
    target = -1;
    source = -1;
    if (t < min(kLuPanel, n - j0)) {
        target = j0 + t;
        source = record[t];
    } else if (t >= kLuMoveTargets && t < kLuMoveTargets + record[kLuMoveCount]) {
        target = record[t];
        source = record[kLuMoveSources - kLuMoveTargets + t];
    }
}

/// Apply the interchanges of the panels p0 to p1 - 1 to `order`. Its entry i belongs to row
/// first + i. The function starts and ends with a barrier.
__device__ TENUON_FORCEINLINE void lu_compose_moves(
    const int* TENUON_RESTRICT moves, int n, int p0, int p1, int first, int* order) noexcept {
    __syncthreads();
    TENUON_NO_UNROLL
    for (int p = p0; p < p1; ++p) {
        const int* const record = moves + p * kLuMoveInts;
        if (record[kLuMoveTotal] == 0) {
            continue;
        }
        int target = -1;
        int source = -1;
        lu_read_move(record, static_cast<int>(threadIdx.x), n, p * kLuPanel, target, source);
        const int value = (target != source) ? order[source - first] : 0;
        __syncthreads();
        if (target != source) {
            order[target - first] = value;
        }
        __syncthreads();
    }
}

/// Prepare the matrix product after an outer block, which starts at column `first`. Block
/// (s, p) applies the interchanges of the later panels of the outer block to panel p. The last
/// block writes one record with all interchanges of the outer block.
template <typename Real>
__global__ void __launch_bounds__(kLuThreads) lu_outer_moves_kernel(
    Real* TENUON_RESTRICT matrices, long long ld, int n, int first, const int* TENUON_RESTRICT all_moves,
    int* TENUON_RESTRICT outer_moves, LuBatch batch) {
    __shared__ int order[kLuMaxRows<Real>];
    __shared__ int count;
    const long long system = blockIdx.x;
    const int* const moves = all_moves + system * batch.work;
    const int t = static_cast<int>(threadIdx.x);
    const int panel = first / kLuPanel + static_cast<int>(blockIdx.y);
    const int end = first / kLuPanel + kLuOuterPanels;
    if (panel + 1 < end) {
        const unsigned int step = lu_column_bytes<Real>(ld);
        Real* const columns = matrices + system * batch.matrix + static_cast<long long>(panel) * kLuPanel * ld;
        const unsigned int column = static_cast<unsigned int>((t / kLuGroup) * kLuGroupCols) * step;
        TENUON_NO_UNROLL
        for (int p = panel + 1; p < end; ++p) {
            int target = -1;
            int source = -1;
            lu_read_move(moves + p * kLuMoveInts, t % kLuGroup, n, p * kLuPanel, target, source);
            const int from = max(source, 0);
            Real v[kLuGroupCols];
            TENUON_UNROLL
            for (int c = 0; c < kLuGroupCols; ++c) {
                v[c] = *lu_at(columns, column + static_cast<unsigned int>(c) * step + lu_row_bytes<Real>(from));
            }
            __syncthreads();
            if (target != source) {
                TENUON_UNROLL
                for (int c = 0; c < kLuGroupCols; ++c) {
                    *lu_at(columns, column + static_cast<unsigned int>(c) * step + lu_row_bytes<Real>(target)) = v[c];
                }
            }
            __syncthreads();
        }
        return;
    }
    const int rows = n - first;
    for (int i = t; i < rows; i += kLuThreads) {
        order[i] = i;
    }
    if (t == 0) {
        count = 0;
    }
    lu_compose_moves(moves, n, first / kLuPanel, end, first, order);
    int* const record = outer_moves + system * batch.work;
    for (int i = t; i < rows; i += kLuThreads) {
        const int from = first + order[i];
        if (i < kLuOuter) {
            record[i] = from;
        } else if (from != first + i) {
            const int q = atomicAdd(&count, 1);
            record[kLuOuter + q] = first + i;
            record[2 * kLuOuter + q] = from;
        }
    }
    __syncthreads();
    if (t == 0) {
        record[kLuOuterCount] = count;
    }
}

/// Columns on the right of an outer block that one group of threads changes in
/// lu_outer_rows_kernel.
inline constexpr int kLuOuterCols = 8;

/// Apply the interchanges of an outer block to the columns on its right, and solve with its
/// unit lower triangle. Thread i of a group has the rows i, i + kLuGroup, ... of the outer block
/// for all columns of the group.
template <typename Real>
__global__ void __launch_bounds__(kLuThreads) lu_outer_rows_kernel(
    Real* TENUON_RESTRICT matrices, long long ld, int n, int first, const int* TENUON_RESTRICT outer_moves,
    LuBatch batch) {
    using M = tenuon::core::Math<Real>;
    constexpr int kSlots = kLuOuter / kLuGroup;
    constexpr int kBatch = 8;
    const long long system = blockIdx.x;
    const int* const record = outer_moves + system * batch.work;
    Real* const a = matrices + system * batch.matrix;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t % kLuGroup;
    const int c0 = first + kLuOuter + (static_cast<int>(blockIdx.y) * kLuGroups + t / kLuGroup) * kLuOuterCols;
    const int count = record[kLuOuterCount];

    // Read all values that move before the first write.
    Real* columns[kLuOuterCols];
    TENUON_UNROLL
    for (int c = 0; c < kLuOuterCols; ++c) {
        columns[c] = a + static_cast<long long>(min(c0 + c, n - 1)) * ld;
    }
    int target[kSlots];
    Real x[kLuOuterCols][kSlots];
    Real moved[kLuOuterCols][kSlots];
    TENUON_UNROLL
    for (int s = 0; s < kSlots; ++s) {
        const int i = lane + s * kLuGroup;
        const int source = record[i];
        const int displaced_source = record[2 * kLuOuter + i];
        const int displaced_target = record[kLuOuter + i];
        const int from = (i < count) ? displaced_source : first;
        target[s] = (i < count) ? displaced_target : -1;
        TENUON_UNROLL
        for (int c = 0; c < kLuOuterCols; ++c) {
            x[c][s] = columns[c][source];
            moved[c][s] = columns[c][from];
        }
    }
    __syncthreads();
    if (c0 >= n) {
        return;
    }
    TENUON_UNROLL
    for (int s = 0; s < kSlots; ++s) {
        if (target[s] >= 0) {
            TENUON_UNROLL
            for (int c = 0; c < kLuOuterCols; ++c) {
                if (c0 + c < n) {
                    columns[c][target[s]] = moved[c][s];
                }
            }
        }
    }

    // The rows of the diagonal position are always in slot 0: the slots rotate after kLuGroup
    // columns of the triangle.
    TENUON_NO_UNROLL
    for (int r = 0; r < kSlots; ++r) {
        TENUON_NO_UNROLL
        for (int q0 = 0; q0 < kLuGroup; q0 += kBatch) {
            const int j = r * kLuGroup + q0;
            const Real* const block = a + first + static_cast<long long>(first + j) * ld;
            Real l[kBatch][kSlots];
            TENUON_UNROLL
            for (int q = 0; q < kBatch; ++q) {
                TENUON_UNROLL
                for (int s = 0; s < kSlots; ++s) {
                    const int row = lane + ((s + r) % kSlots) * kLuGroup;
                    const Real v =
                        *lu_at(block, lu_row_bytes<Real>(row) + static_cast<unsigned int>(q) * lu_column_bytes<Real>(ld));
                    l[q][s] = (row > j + q) ? v : Real(0);
                }
            }
            TENUON_UNROLL
            for (int q = 0; q < kBatch; ++q) {
                TENUON_UNROLL
                for (int c = 0; c < kLuOuterCols; ++c) {
                    const Real u = lu_from_lane(x[c][0], q0 + q);
                    TENUON_UNROLL
                    for (int s = 0; s < kSlots; ++s) {
                        x[c][s] = M::fma(-l[q][s], u, x[c][s]);
                    }
                }
            }
        }
        TENUON_UNROLL
        for (int c = 0; c < kLuOuterCols; ++c) {
            const Real done = x[c][0];
            TENUON_UNROLL
            for (int s = 0; s + 1 < kSlots; ++s) {
                x[c][s] = x[c][s + 1];
            }
            x[c][kSlots - 1] = done;
        }
    }
    TENUON_UNROLL
    for (int c = 0; c < kLuOuterCols; ++c) {
        if (c0 + c < n) {
            TENUON_UNROLL
            for (int s = 0; s < kSlots; ++s) {
                columns[c][first + lane + s * kLuGroup] = x[c][s];
            }
        }
    }
}

/// Block (s, 0) writes the row permutation of system s: row i of the permuted system is row
/// perm[i]. It also copies the status code to info_out[s]. Block (s, b) with b > 0 applies the
/// later interchanges to the columns of panel b - 1. These are the interchanges of the panels
/// b, b + 1, ..., or of the panels after the outer block for the first outer_columns columns.
template <typename Real>
__global__ void __launch_bounds__(kLuThreads) lu_finish_kernel(
    Real* TENUON_RESTRICT matrices, long long ld, int n, int outer_columns, const int* TENUON_RESTRICT all_moves,
    int* TENUON_RESTRICT all_perm, const int* TENUON_RESTRICT info, int* TENUON_RESTRICT info_out, LuBatch batch) {
    constexpr int kOrderBytes = kLuMaxRows<Real> * static_cast<int>(sizeof(int));
    constexpr int kValues = (60 * 1024 - kOrderBytes) / static_cast<int>(sizeof(Real));
    __shared__ Real buffer[kValues];
    __shared__ int order[kLuMaxRows<Real>];
    __shared__ int moved;
    const long long system = blockIdx.x;
    Real* const a = matrices + system * batch.matrix;
    const int* const moves = all_moves + system * batch.work;
    int* const perm = all_perm + system * batch.work;
    const int t = static_cast<int>(threadIdx.x);
    const int block = static_cast<int>(blockIdx.y);
    const bool outer = block > 0 && (block - 1) * kLuPanel < outer_columns;
    const int begin = outer ? (((block - 1) / kLuOuterPanels + 1) * kLuOuterPanels) : block;
    const int first = begin * kLuPanel;
    const int rows = n - first;
    const int panels = (n + kLuPanel - 1) / kLuPanel;
    for (int i = t; i < rows; i += kLuThreads) {
        order[i] = i;
    }
    if (t == 0) {
        moved = 0;
    }
    __syncthreads();
    for (int p = begin + t; p < panels; p += kLuThreads) {
        if (moves[p * kLuMoveInts + kLuMoveTotal] != 0) {
            (void)atomicOr(&moved, 1);
        }
    }
    __syncthreads();
    if (moved != 0) {
        lu_compose_moves(moves, n, begin, panels, first, order);
    }
    if (block == 0) {
        for (int i = t; i < rows; i += kLuThreads) {
            perm[i] = order[i];
        }
        if (t == 0) {
            info_out[system] = info[system * batch.work];
        }
        return;
    }
    if (moved == 0) {
        return;
    }
    const int per_pass = min(kLuPanel, kValues / rows);
    Real* const base = a + first + static_cast<long long>((block - 1) * kLuPanel) * ld;
    for (int c0 = 0; c0 < kLuPanel; c0 += per_pass) {
        const int nc = min(per_pass, kLuPanel - c0);
        for (int i = t; i < rows; i += kLuThreads) {
            const int from = order[i];
            for (int c = 0; c < nc; ++c) {
                buffer[c * rows + i] = base[from + (c0 + c) * ld];
            }
        }
        __syncthreads();
        for (int i = t; i < rows; i += kLuThreads) {
            for (int c = 0; c < nc; ++c) {
                base[i + (c0 + c) * ld] = buffer[c * rows + i];
            }
        }
        __syncthreads();
    }
}

/// Solve L U x = y, or U^T L^T x = y for TRANS = true, with the factors for one vector. x is in
/// shared memory: it holds y at the start and the solution at the end. The first sweep solves
/// with L or U^T. The second sweep solves with U or L^T and counts rows and columns from the
/// end, so this matrix is a lower triangle too and both sweeps run the same code. In one phase,
/// group 0 completes the next kLuGroup rows, and the other groups subtract the columns that the
/// phase before completed from the rows below them. The function starts and ends with a barrier.
template <bool TRANS, typename Real>
__device__ TENUON_FORCEINLINE void lu_solve_sweeps(
    const Real* TENUON_RESTRICT a, long long ld, int n, Real* x) noexcept {
    using M = tenuon::core::Math<Real>;
    const int t = static_cast<int>(threadIdx.x);
    const unsigned int step = lu_column_bytes<Real>(ld);
    __syncthreads();

    const bool diagonal = t < kLuGroup;
    TENUON_NO_UNROLL
    for (int phase = 0; phase < 2 * ((n + kLuGroup - 1) / kLuGroup); ++phase) {
        const bool forward = phase < (n + kLuGroup - 1) / kLuGroup;
        const bool with_pivot = forward == TRANS;  // U has the pivots, L has a unit diagonal
        const int k = (forward ? phase : (phase - (n + kLuGroup - 1) / kLuGroup)) * kLuGroup;

        // Group 0 reads the diagonal block. Thread i has row k + i, counted from the start
        // or from the end. Rows and columns that do not exist have zeros.
        const int size = min(kLuGroup, n - k);
        const int own = k + min(t, size - 1);
        const int own_row = forward ? own : (n - 1 - own);
        Real l[kLuGroup];
        Real pivot = Real(1);
        if (diagonal) {
            const int corner = forward ? k : (n - k - size);
            const Real* const block =
                TRANS ? (a + corner + static_cast<long long>(own_row) * ld) : (a + static_cast<long long>(corner) * ld);
            const int lane = lu_opaque((t < size) ? t : -1);
            TENUON_UNROLL
            for (int q = 0; q < kLuGroup; ++q) {
                const int column = forward ? min(q, size - 1) : (size - 1 - min(q, size - 1));
                const Real v = TRANS ? block[column]
                                     : *lu_at(block, lu_row_bytes<Real>(own_row) + static_cast<unsigned int>(column) * step);
                l[q] = (q < lane) ? v : Real(0);
                pivot = (q == lane) ? v : pivot;
            }
        }

        // Subtract the columns of the phase before.
        if (k > 0) {
            const int done = forward ? (k - kLuGroup) : (n - k);
            const Real* const block = a + static_cast<long long>(done) * ld;
            Real s[kLuGroup];
            TENUON_UNROLL
            for (int q = 0; q < kLuGroup; ++q) {
                s[q] = x[done + q];
            }
            TENUON_NO_UNROLL
            for (int i = k + t; i < n; i += diagonal ? n : (kLuThreads - kLuGroup)) {
                const int row = forward ? i : (n - 1 - i);
                const Real* const values = a + done + static_cast<long long>(row) * ld;  // of the transposed row
                Real c[kLuGroup];
                TENUON_UNROLL
                for (int q = 0; q < kLuGroup; ++q) {
                    c[q] = TRANS ? values[q]
                                 : *lu_at(block, lu_row_bytes<Real>(row) + static_cast<unsigned int>(q) * step);
                }
                // Two sums hide the latency of the fused operations.
                Real even = x[row];
                Real odd = Real(0);
                TENUON_UNROLL
                for (int q = 0; q < kLuGroup; q += 2) {
                    even = M::fma(-c[q], s[q], even);
                    odd = M::fma(-c[q + 1], s[q + 1], odd);
                }
                x[row] = even + odd;
            }
        }

        // Complete the rows of the diagonal block.
        if (diagonal) {
            Real v[1] = {(t < size) ? x[own_row] : Real(0)};
            if (with_pivot) {
                if (!lu_regular(pivot)) {
                    // Scale the row, so the reciprocal of the pivot is a normal number.
                    lu_keep_branch();
                    const Real scale = lu_scale(pivot);
                    pivot *= scale;
                    v[0] *= scale;
                    TENUON_UNROLL
                    for (int q = 0; q < kLuGroup; ++q) {
                        l[q] *= scale;
                    }
                }
                const Real inv = Real(1) / pivot;
                v[0] = v[0] * inv;
                TENUON_UNROLL
                for (int q = 0; q < kLuGroup; ++q) {
                    l[q] = l[q] * inv;
                }
            }
            lu_solve_unit_lower(l, v);
            if (t < size) {
                x[own_row] = v[0];
            }
        }
        __syncthreads();
    }
}

/// Read x[i] = b[perm[i]] for A x = b. The transposed system is U^T L^T P x = b, so the
/// permutation belongs to the result.
template <bool TRANS>
__device__ TENUON_FORCEINLINE int lu_source_row(const int* perm, int i) noexcept {
    return TRANS ? i : perm[i];
}

template <bool TRANS>
__device__ TENUON_FORCEINLINE int lu_target_row(const int* perm, int i) noexcept {
    return TRANS ? perm[i] : i;
}

/// Solve op(A) x = b with the factors. Block (s, c) works on column c of B of system s.
template <bool TRANS, typename Real>
__global__ void __launch_bounds__(kLuThreads) lu_solve_kernel(
    const Real* TENUON_RESTRICT matrices, long long ld, int n, const int* TENUON_RESTRICT all_perm,
    Real* TENUON_RESTRICT b, long long ldb, LuBatch batch) {
    __shared__ Real x[kLuMaxRows<Real>];
    const long long system = blockIdx.x;
    const int* const perm = all_perm + system * batch.work;
    Real* const rhs = b + system * batch.rhs + static_cast<long long>(blockIdx.y) * ldb;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += kLuThreads) {
        x[i] = rhs[lu_source_row<TRANS>(perm, i)];
    }
    lu_solve_sweeps<TRANS, Real>(matrices + system * batch.matrix, ld, n, x);
    for (int i = static_cast<int>(threadIdx.x); i < n; i += kLuThreads) {
        rhs[lu_target_row<TRANS>(perm, i)] = x[i];
    }
}

/// Launch one step with the smallest number of row slots for the next panel. The step changes
/// the columns before column `end`. Without moves_in it only factors the next panel. In a small
/// float64 system the panel cannot overlap with other work, and two short launches need less
/// time than one long launch: after a long kernel, the first memory access of the next kernel
/// can be slow.
template <int SLOTS, typename Real>
void lu_launch_step(
    Real* a, long long ld, int n, int k, int end, int* ipiv, const int* moves_in, int* moves_out, int* info,
    const LuBatch& batch, const tenuon::core::Stream& stream) {
    const int rows = n - (k + kLuPanel);
    if constexpr (SLOTS < kLuMaxSlots<Real>) {
        if (rows > SLOTS * kLuThreads) {
            lu_launch_step<2 * SLOTS>(a, ld, n, k, end, ipiv, moves_in, moves_out, info, batch, stream);
            return;
        }
    }
    const auto systems = static_cast<unsigned int>(batch.count);
    int blocks = (moves_in == nullptr) ? 1 : ((end - k - 1) / kLuPanel);
    if (SLOTS == 1 && std::is_same_v<Real, double> && moves_in != nullptr) {
        const dim3 grid(systems, static_cast<unsigned int>(blocks));
        lu_step_kernel<Real, 0, kLuThreads><<<grid, kLuThreads, 0, stream.native_handle()>>>(
            a, ld, n, k, ipiv, moves_in, moves_out, info, batch);
        TENUON_GPU_CHECK(cudaGetLastError());
        blocks = 1;
        moves_in = nullptr;
    }
    const dim3 grid(systems, static_cast<unsigned int>(blocks));
    if constexpr (SLOTS == kLuMaxSlots<Real> && kLuMaxRows<Real> > kLuInnerRows<Real>) {
        if (rows > kLuInnerRows<Real>) {
            constexpr int kThreads = 2 * kLuThreads;
            lu_step_kernel<Real, SLOTS, kThreads><<<grid, kThreads, 0, stream.native_handle()>>>(
                a, ld, n, k, ipiv, moves_in, moves_out, info, batch);
            TENUON_GPU_CHECK(cudaGetLastError());
            return;
        }
    }
    lu_step_kernel<Real, SLOTS, kLuThreads><<<grid, kLuThreads, 0, stream.native_handle()>>>(
        a, ld, n, k, ipiv, moves_in, moves_out, info, batch);
    TENUON_GPU_CHECK(cudaGetLastError());
}

/// Factor the n x n column-major matrix a in place (n <= kLuMaxRows<Real> and
/// ld <= kLuMaxStride). ipiv has n entries and work has lu_workspace_ints(n) entries.
/// info_out receives zero, or the one-based index of the first zero pivot. It can be pinned
/// host memory. The call does not wait for the stream. For a batch, ipiv and info_out have
/// entries for all systems. multiply(m, k, left, right, result) launches
/// result -= left * right for all systems, with m x k values in left and k x m values in
/// right. Only systems with more than kLuInnerRows<Real> rows need it.
template <typename Real, typename Multiply>
void lu_factorize_blocked(
    Real* a, long long ld, int n, int* ipiv, int* work, int* info_out, const Multiply& multiply,
    const tenuon::core::Stream& stream, const LuBatch& batch = {}) {
    const auto systems = static_cast<unsigned int>(batch.count);
    if (n <= kLuSmallRows) {
        lu_small_kernel<Real><<<systems, kLuSmallRows, 0, stream.native_handle()>>>(
            a, ld, n, ipiv, work, info_out, batch);
        TENUON_GPU_CHECK(cudaGetLastError());
        return;
    }
    const int panels = (n + kLuPanel - 1) / kLuPanel;
    int* const perm = work;
    int* const info = work + n;
    int* const moves = info + 1;
    const auto step = [&](int k, int end, bool update) {
        int* const next = moves + (k / kLuPanel + 1) * kLuMoveInts;
        lu_launch_step<1>(
            a, ld, n, k, end, ipiv, update ? (next - kLuMoveInts) : nullptr, next, info, batch, stream);
    };

    // Outer blocks, until one block of threads can keep a panel of the rest.
    int first = 0;
    if constexpr (kLuMaxRows<Real> > kLuInnerRows<Real>) {
        int* const outer_moves = moves + panels * kLuMoveInts;
        for (; n - first > kLuInnerRows<Real>; first += kLuOuter) {
            const int end = first + kLuOuter;
            for (int k = first - kLuPanel; k + kLuPanel < end; k += kLuPanel) {
                step(k, end, k >= first);
            }
            const dim3 grid(systems, static_cast<unsigned int>(kLuOuterPanels));
            lu_outer_moves_kernel<Real><<<grid, kLuThreads, 0, stream.native_handle()>>>(
                a, ld, n, first, moves, outer_moves, batch);
            TENUON_GPU_CHECK(cudaGetLastError());
            constexpr int kBlockCols = kLuGroups * kLuOuterCols;
            const dim3 rest(systems, static_cast<unsigned int>((n - end + kBlockCols - 1) / kBlockCols));
            lu_outer_rows_kernel<Real><<<rest, kLuThreads, 0, stream.native_handle()>>>(
                a, ld, n, first, outer_moves, batch);
            TENUON_GPU_CHECK(cudaGetLastError());
            multiply(
                n - end, kLuOuter, a + end + first * ld, a + first + end * ld, a + end + end * ld);
        }
    }
    for (int k = first - kLuPanel; k + kLuPanel < n; k += kLuPanel) {
        step(k, n, k >= first);
    }
    const dim3 grid(systems, static_cast<unsigned int>(panels));
    lu_finish_kernel<Real><<<grid, kLuThreads, 0, stream.native_handle()>>>(
        a, ld, n, first, moves, perm, info, info_out, batch);
    TENUON_GPU_CHECK(cudaGetLastError());
}

/// Solve op(A) X = B in place with the factors and the workspace of lu_factorize_blocked.
template <typename Real>
void lu_solve_blocked(
    const Real* a, long long ld, int n, const int* work, Real* b, long long ldb, int nrhs, bool trans,
    const tenuon::core::Stream& stream, const LuBatch& batch = {}) {
    const dim3 grid(static_cast<unsigned int>(batch.count), static_cast<unsigned int>(nrhs));
    if (trans) {
        lu_solve_kernel<true, Real><<<grid, kLuThreads, 0, stream.native_handle()>>>(a, ld, n, work, b, ldb, batch);
    } else {
        lu_solve_kernel<false, Real><<<grid, kLuThreads, 0, stream.native_handle()>>>(a, ld, n, work, b, ldb, batch);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}

}  // namespace tenuon::ops::detail

#endif  // TENUON_GPU_DEVICE_COMPILATION
