// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Domain-neutral structured 3-DOF block-DAG Schur elimination,
// sparse-dense chain-rule Jacobian update, and backward-error residual check.
//
// Each node g in 0..N-1 carries 3 degrees of freedom (3*g, 3*g+1, 3*g+2).
// Local variables (3*g, 3*g+2) are eliminated in topological order `order`
// using at most two upstream parent indices `parents[b, g, 0..1]` (-1 for none)
// via Gaussian elimination with partial pivoting, leaving a reduced N x N
// system in the retained variables (3*g+1).
//
// Reference:
//   - G. H. Golub and C. F. Van Loan, Matrix Computations, 4th ed.,
//     Johns Hopkins University Press, 2013, algorithm 3.4.1.

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "tenuon/core/config.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/cpu_pool.hpp"
#include "tenuon/core/scratch_arena.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/block_elim_columns.cuh"

namespace tenuon::ops {

namespace detail {

template <typename Real>
TENUON_HD TENUON_FORCEINLINE void block3_row_swap_3(
    Real& r0, Real& r1, Real& r2, int pivot, int v) noexcept {
    if (pivot == v) {
        return;
    }
    if (v == 0) {
        if (pivot == 1) {
            const Real tmp = r0;
            r0 = r1;
            r1 = tmp;
        } else {
            const Real tmp = r0;
            r0 = r2;
            r2 = tmp;
        }
    } else if (pivot == 2) {
        const Real tmp = r1;
        r1 = r2;
        r2 = tmp;
    }
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE Real block3_get_row_val(
    Real r0, Real r1, Real r2, int idx) noexcept {
    if (idx == 0) {
        return r0;
    }
    if (idx == 1) {
        return r1;
    }
    return r2;
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE void block3_set_row_val(
    Real& r0, Real& r1, Real& r2, int idx, Real val) noexcept {
    if (idx == 0) {
        r0 = val;
    } else if (idx == 1) {
        r1 = val;
    } else {
        r2 = val;
    }
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE void block3_init_rhs_with_parents(
    const Real* jk,
    const Real* rk,
    const Real* b,
    std::int64_t k,
    std::int64_t n,
    std::int64_t n3,
    std::int64_t b_plane,
    std::int64_t g,
    std::int64_t p_u,
    std::int64_t q_u,
    Real& w0,
    Real& w1,
    Real& w2) noexcept {
    w0 = rk[3 * g];
    w1 = rk[3 * g + 1];
    w2 = rk[3 * g + 2];
    const Real* jrow0 = jk + (3 * g) * n3;
    const Real* jrow1 = jk + (3 * g + 1) * n3;
    const Real* jrow2 = jk + (3 * g + 2) * n3;

    if (p_u >= 0) {
        const Real b0u = b[k * n + p_u];
        const Real b1u = b[b_plane + k * n + p_u];
        w0 -= jrow0[3 * p_u] * b0u;
        w0 -= jrow0[3 * p_u + 2] * b1u;
        w1 -= jrow1[3 * p_u] * b0u;
        w1 -= jrow1[3 * p_u + 2] * b1u;
        w2 -= jrow2[3 * p_u] * b0u;
        w2 -= jrow2[3 * p_u + 2] * b1u;
    }
    if (q_u >= 0) {
        const Real b0u = b[k * n + q_u];
        const Real b1u = b[b_plane + k * n + q_u];
        w0 -= jrow0[3 * q_u] * b0u;
        w0 -= jrow0[3 * q_u + 2] * b1u;
        w1 -= jrow1[3 * q_u] * b0u;
        w1 -= jrow1[3 * q_u + 2] * b1u;
        w2 -= jrow2[3 * q_u] * b0u;
        w2 -= jrow2[3 * q_u + 2] * b1u;
    }
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE void block3_apply_rhs_step(
    Real& w0,
    Real& w1,
    Real& w2,
    std::int64_t p0,
    std::int64_t p1,
    Real s00,
    Real s01,
    Real s02,
    Real s10,
    Real s11,
    Real s12) noexcept {
    // v = 0
    const int piv0 = static_cast<int>(p0);
    block3_row_swap_3(w0, w1, w2, piv0, 0);
    w0 = w0 / s00;
    w1 -= s01 * w0;
    w2 -= s02 * w0;
    // v = 1
    const int piv1 = static_cast<int>(p1);
    block3_row_swap_3(w0, w1, w2, piv1, 1);
    w1 = w1 / s11;
    w0 -= s10 * w1;
    w2 -= s12 * w1;
}

template <typename Real>
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void block3_reduce_node_rhs_scalar(
    const Real* jk,
    const Real* rk,
    Real* b,
    std::int64_t k,
    std::int64_t n,
    std::int64_t n3,
    std::int64_t b_plane,
    std::int64_t g,
    std::int64_t p_u,
    std::int64_t q_u,
    std::int64_t p0,
    std::int64_t p1,
    const Real* sg) noexcept {
    Real w0 = Real(0);
    Real w1 = Real(0);
    Real w2 = Real(0);
    block3_init_rhs_with_parents(
        jk, rk, b, k, n, n3, b_plane, g, p_u, q_u, w0, w1, w2);
    block3_apply_rhs_step(
        w0, w1, w2, p0, p1,
        sg[0], sg[1], sg[2], sg[3], sg[4], sg[5]);
    b[k * n + g] = w0;
    b[b_plane + k * n + g] = w1;
    b[2 * b_plane + k * n + g] = w2;
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE bool block3_check_row(
    const Real* jac_row,
    Real rhs_val,
    const Real* step_row,
    std::int64_t n3) noexcept {
    Real err = -rhs_val;
    Real scl = std::abs(err);
    for (std::int64_t j = 0; j < n3; ++j) {
        const Real term = jac_row[j] * step_row[j];
        err += term;
        scl += std::abs(term);
    }
    const Real bound = Real(8) * static_cast<Real>(n3 + 1) * std::numeric_limits<Real>::epsilon();
    return tenuon::core::Math<Real>::isfinite(err) && tenuon::core::Math<Real>::isfinite(scl) && std::abs(err) <= bound * scl;
}

inline void validate_block3_indices_cpu(
    const std::int64_t* order,
    const std::int64_t* parents,
    const bool* bad,
    std::int64_t batch,
    std::int64_t n) {
    for (std::int64_t k = 0; k < batch; ++k) {
        if (bad != nullptr && bad[k]) {
            continue;
        }
        const std::int64_t* ok = order + k * n;
        const std::int64_t* pk = parents + k * n * 2;
        for (std::int64_t i = 0; i < n; ++i) {
            const std::int64_t g = ok[i];
            if (g < 0 || g >= n) {
                throw std::out_of_range("block3 order index is out of range [0, n).");
            }
            const std::int64_t p_u = pk[2 * g];
            const std::int64_t q_u = pk[2 * g + 1];
            if (p_u < -1 || p_u >= n || q_u < -1 || q_u >= n) {
                throw std::out_of_range("block3 parent index is out of range [-1, n).");
            }
        }
    }
}

}  // namespace detail

// ---------------------------------------------------------------------------
// CPU scalar implementations
// ---------------------------------------------------------------------------
template <typename Real>
inline void block3_schur_reduce_cpu(
    const Real* jac,
    const Real* rhs,
    const std::int64_t* order,
    const std::int64_t* parents,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    Real* a,
    Real* b,
    bool* bad,
    std::int64_t* pivots,
    Real* scale,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    if (batch < 0 || n < 0) {
        throw std::invalid_argument("block3_schur_reduce_cpu requires non-negative batch and n.");
    }
    if (batch == 0 || n == 0) {
        return;
    }
    const std::int64_t b64 = batch;
    const std::int64_t n64 = n;
    const std::int64_t nn = n64 * n64;
    const std::int64_t n3 = 3 * n64;
    const std::int64_t w_stride = n64 + 3;
    const std::int64_t a_plane = b64 * nn;
    const std::int64_t b_plane = b64 * n64;
    const std::int64_t jac_batch = n3 * n3;
    detail::validate_block3_indices_cpu(order, parents, nullptr, b64, n64);
    std::vector<Real> w_all(static_cast<std::size_t>(b64) * 3U * static_cast<std::size_t>(w_stride));
    const int nt = (batch == 1) ? 1 : num_threads;

    tenuon::core::parallel_for(
        batch,
        nt,
        [&](tenuon::core::Index k_idx) {
            const std::int64_t k = k_idx;
            bad[k] = false;
            Real* w = w_all.data() + static_cast<std::size_t>(k) * 3U * static_cast<std::size_t>(w_stride);
            const Real* jk = jac + k * jac_batch;
            const Real* rk = rhs + k * n3;
            const std::int64_t* ok = order + k * n64;
            const std::int64_t* pk = parents + k * n64 * 2;
            std::int64_t* pivk = pivots + k * n64 * 2;
            Real* sclk = scale + k * n64 * 6;

            for (std::int64_t i = 0; i < n64; ++i) {
                const std::int64_t g = ok[i];
                const std::int64_t p_u = pk[2 * g];
                const std::int64_t q_u = pk[2 * g + 1];
                // Zero pivots/scale slots for node g.
                pivk[2 * g] = 0;
                pivk[2 * g + 1] = 0;
                for (int s_i = 0; s_i < 6; ++s_i) {
                    sclk[6 * g + s_i] = Real(0);
                }

                for (int r = 0; r < 3; ++r) {
                    const std::int64_t row = 3 * g + r;
                    const Real* jrow = jk + row * n3;
                    Real* wr = w + static_cast<std::int64_t>(r) * w_stride;
                    wr[0] = jrow[3 * g];
                    wr[1] = jrow[3 * g + 2];
                    for (std::int64_t j = 0; j < n64; ++j) {
                        wr[j + 3] = jrow[3 * j + 1];
                    }
                    const std::int64_t u_pair[2] = {p_u, q_u};
                    for (int ui = 0; ui < 2; ++ui) {
                        const std::int64_t u = u_pair[ui];
                        if (u < 0) {
                            continue;
                        }
                        for (int v = 0; v < 2; ++v) {
                            const Real f = jrow[3 * u + 2 * v];
                            if (f != Real(0)) {
                                const Real* a_row = a + static_cast<std::int64_t>(v) * a_plane + k * nn + u * n64;
                                for (std::int64_t j = 0; j < n64; ++j) {
                                    wr[j + 3] -= f * a_row[j];
                                }
                            }
                        }
                    }
                }

                for (int v = 0; v < 2; ++v) {
                    int pivot = v;
                    Real max_abs = std::abs(w[static_cast<std::int64_t>(v) * w_stride + v]);
                    for (int r = v + 1; r < 3; ++r) {
                        const Real cand = std::abs(w[static_cast<std::int64_t>(r) * w_stride + v]);
                        if (cand > max_abs) {
                            max_abs = cand;
                            pivot = r;
                        }
                    }
                    const Real d = w[static_cast<std::int64_t>(pivot) * w_stride + v];
                    if (d == Real(0) || !tenuon::core::Math<Real>::isfinite(d)) {
                        bad[k] = true;
                        break;
                    }
                    pivk[2 * g + v] = static_cast<std::int64_t>(pivot);
                    sclk[6 * g + 3 * v + v] = d;
                    Real* wpiv = w + static_cast<std::int64_t>(pivot) * w_stride;
                    Real* wv = w + static_cast<std::int64_t>(v) * w_stride;
                    wpiv[v] = wv[v];
                    if (v == 0) {
                        const Real x1 = wpiv[1];
                        wpiv[1] = wv[1];
                        wv[1] = x1 / d;
                    }
                    // Column 2 (RHS) is reduced by detail::block3_apply_rhs_step
                    // after pivoting so RHS replay matches bit for bit.
                    const Real inv_d = Real(1) / d;
                    for (std::int64_t j = 3; j < w_stride; ++j) {
                        const Real x = wpiv[j];
                        wpiv[j] = wv[j];
                        wv[j] = x * inv_d;
                    }
                    for (int r = 0; r < 3; ++r) {
                        if (r != v) {
                            Real* wr = w + static_cast<std::int64_t>(r) * w_stride;
                            const Real f = wr[v];
                            sclk[6 * g + 3 * v + r] = f;
                            if (v == 0) {
                                wr[1] -= f * wv[1];
                            }
                            for (std::int64_t jj = 3; jj < w_stride; ++jj) {
                                wr[jj] -= f * wv[jj];
                            }
                        }
                    }
                }

                if (bad[k]) {
                    Real* a2 = a + 2 * a_plane + k * nn;
                    Real* b2 = b + 2 * b_plane + k * n64;
                    for (std::int64_t idx = 0; idx < nn; ++idx) {
                        a2[idx] = Real(0);
                    }
                    for (std::int64_t j = 0; j < n64; ++j) {
                        a2[j * n64 + j] = Real(1);
                        b2[j] = Real(0);
                    }
                    break;
                }

                detail::block3_reduce_node_rhs_scalar<Real>(
                    jk, rk, b, k, n64, n3, b_plane, g, p_u, q_u,
                    pivk[2 * g], pivk[2 * g + 1], sclk + 6 * g);

                for (int r = 0; r < 3; ++r) {
                    const Real* wr = w + static_cast<std::int64_t>(r) * w_stride;
                    Real* a_dst = a + static_cast<std::int64_t>(r) * a_plane + k * nn + g * n64;
                    for (std::int64_t j = 0; j < n64; ++j) {
                        a_dst[j] = wr[j + 3];
                    }
                }
            }
        },
        tenuon::core::CpuSchedule::Static);
}

template <typename Real>
inline void block3_schur_rhs_reduce_cpu(
    const Real* jac,
    const Real* rhs,
    const std::int64_t* order,
    const std::int64_t* parents,
    const Real* b0,
    const bool* bad,
    const std::int64_t* pivots,
    const Real* scale,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    Real* b,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    if (batch < 0 || n < 0) {
        throw std::invalid_argument("block3_schur_rhs_reduce_cpu requires non-negative batch and n.");
    }
    if (batch == 0 || n == 0) {
        return;
    }
    const std::int64_t b64 = batch;
    const std::int64_t n64 = n;
    const std::int64_t n3 = 3 * n64;
    const std::int64_t b_plane = b64 * n64;
    const std::int64_t jac_batch = n3 * n3;
    detail::validate_block3_indices_cpu(order, parents, bad, b64, n64);
    const int nt = (b64 * n64 < 4096) ? 1 : num_threads;

    tenuon::core::parallel_for(
        batch,
        nt,
        [&](tenuon::core::Index k_idx) {
            const std::int64_t k = k_idx;
            if (bad[k]) {
                for (std::int64_t r = 0; r < 3; ++r) {
                    for (std::int64_t g = 0; g < n64; ++g) {
                        b[r * b_plane + k * n64 + g] = b0[r * b_plane + k * n64 + g];
                    }
                }
                return;
            }
            const Real* jk = jac + k * jac_batch;
            const Real* rk = rhs + k * n3;
            const std::int64_t* ok = order + k * n64;
            const std::int64_t* pk = parents + k * n64 * 2;
            const std::int64_t* pivk = pivots + k * n64 * 2;
            const Real* sclk = scale + k * n64 * 6;

            for (std::int64_t i = 0; i < n64; ++i) {
                const std::int64_t g = ok[i];
                const std::int64_t p_u = pk[2 * g];
                const std::int64_t q_u = pk[2 * g + 1];
                detail::block3_reduce_node_rhs_scalar<Real>(
                    jk, rk, b, k, n64, n3, b_plane, g, p_u, q_u,
                    pivk[2 * g], pivk[2 * g + 1], sclk + 6 * g);
            }
        },
        tenuon::core::CpuSchedule::Static);
}

template <typename Real>
inline void block3_schur_recover_cpu(
    const Real* a,
    const Real* b,
    const Real* x1,
    const bool* bad,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    Real* out,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    if (batch < 0 || n < 0) {
        throw std::invalid_argument("block3_schur_recover_cpu requires non-negative batch and n.");
    }
    if (batch == 0 || n == 0) {
        return;
    }
    const std::int64_t b64 = batch;
    const std::int64_t n64 = n;
    const std::int64_t nn = n64 * n64;
    const std::int64_t n3 = 3 * n64;
    const std::int64_t a_plane = b64 * nn;
    const std::int64_t b_plane = b64 * n64;
    const int nt = (b64 * nn < 16384) ? 1 : num_threads;

    tenuon::core::parallel_for(
        batch,
        nt,
        [&](tenuon::core::Index k_idx) {
            const std::int64_t k = k_idx;
            Real* ok = out + k * n3;
            if (bad[k]) {
                for (std::int64_t i = 0; i < n3; ++i) {
                    ok[i] = Real(0);
                }
                return;
            }
            const Real* xk = x1 + k * n64;
            const Real* a0k = a + k * nn;
            const Real* a1k = a + a_plane + k * nn;
            const Real* b0k = b + k * n64;
            const Real* b1k = b + b_plane + k * n64;
            for (std::int64_t g = 0; g < n64; ++g) {
                ok[3 * g + 1] = xk[g];
                Real v0 = b0k[g];
                Real v1 = b1k[g];
                const Real* r0 = a0k + g * n64;
                const Real* r1 = a1k + g * n64;
                for (std::int64_t j = 0; j < n64; ++j) {
                    const Real xj = xk[j];
                    v0 -= r0[j] * xj;
                    v1 -= r1[j] * xj;
                }
                ok[3 * g] = v0;
                ok[3 * g + 2] = v1;
            }
        },
        tenuon::core::CpuSchedule::Static);
}

template <typename Real>
inline void sparse_dense_chain_update_cpu(
    Real* jac,
    const Real* ju,
    const Real* dd_dx,
    const Real* dd_du,
    const Real* mat_m,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    if (batch < 0 || n < 0) {
        throw std::invalid_argument("sparse_dense_chain_update_cpu requires non-negative batch and n.");
    }
    if (batch == 0 || n == 0) {
        return;
    }
    const std::int64_t b64 = batch;
    const std::int64_t n64 = n;
    const std::int64_t nn = n64 * n64;
    const std::int64_t n3 = 3 * n64;
    const std::int64_t total_rows = b64 * n3;
    const int base_nt = (num_threads > 0) ? num_threads : tenuon::core::default_cpu_threads();
    const int nt = (total_rows * n64 < 65536) ? 1 : base_nt;
    const std::int64_t n_chunks64 =
        (nt == 1) ? 1 : ((total_rows < static_cast<std::int64_t>(nt) * 4) ? total_rows : (static_cast<std::int64_t>(nt) * 4));
    const std::int64_t chunk_rows = (total_rows + n_chunks64 - 1) / n_chunks64;

    tenuon::core::parallel_for(
        static_cast<tenuon::core::Index>(n_chunks64),
        nt,
        [&](tenuon::core::Index chunk_idx) {
            const std::int64_t r_start = static_cast<std::int64_t>(chunk_idx) * chunk_rows;
            const std::int64_t r_end = (r_start + chunk_rows < total_rows) ? (r_start + chunk_rows) : total_rows;
            thread_local std::vector<Real> p;
            if (p.size() < static_cast<std::size_t>(n64)) {
                p.resize(static_cast<std::size_t>(n64));
            }
            for (std::int64_t br = r_start; br < r_end; ++br) {
                const std::int64_t k_batch = br / n3;
                Real* jrow = jac + br * n3;
                const Real* ju_row = ju + br * n64;
                const Real* dx_b = dd_dx + k_batch * n64;
                const Real* du_b = dd_du + k_batch * n64;
                const Real* m_b = mat_m + k_batch * nn;

                for (std::int64_t j = 0; j < n64; ++j) {
                    p[static_cast<std::size_t>(j)] = Real(0);
                }
                for (std::int64_t k = 0; k < n64; ++k) {
                    const Real g = ju_row[k] + jrow[3 * k + 1] * du_b[k];
                    if (g != Real(0)) {
                        const Real* mk = m_b + k * n64;
                        for (std::int64_t j = 0; j < n64; ++j) {
                            p[static_cast<std::size_t>(j)] += g * mk[j];
                        }
                    }
                }
                for (std::int64_t j = 0; j < n64; ++j) {
                    jrow[3 * j + 1] = jrow[3 * j + 1] * dx_b[j] + p[static_cast<std::size_t>(j)];
                }
            }
        },
        tenuon::core::CpuSchedule::Static);
}

template <typename Real>
inline void linear_residual_check_cpu(
    const Real* jac,
    const Real* rhs,
    const Real* step,
    tenuon::core::Index batch,
    tenuon::core::Index n3,
    bool* ok,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    if (batch < 0 || n3 < 0) {
        throw std::invalid_argument("linear_residual_check_cpu requires non-negative batch and n3.");
    }
    if (batch == 0) {
        return;
    }
    const std::int64_t b64 = batch;
    const std::int64_t n3_64 = n3;
    const std::int64_t n3_sq = n3_64 * n3_64;
    if (n3_64 == 0) {
        for (std::int64_t k = 0; k < b64; ++k) {
            ok[k] = true;
        }
        return;
    }
    const int base_nt = (num_threads > 0) ? num_threads : tenuon::core::default_cpu_threads();
    const int nt = (b64 * n3_sq < 65536) ? 1 : base_nt;
    if (nt == 1) {
        for (std::int64_t k = 0; k < b64; ++k) {
            bool all_ok = true;
            const Real* jk = jac + k * n3_sq;
            const Real* rk = rhs + k * n3_64;
            const Real* sk = step + k * n3_64;
            for (std::int64_t r = 0; r < n3_64; ++r) {
                if (!detail::block3_check_row(jk + r * n3_64, rk[r], sk, n3_64)) {
                    all_ok = false;
                    break;
                }
            }
            ok[k] = all_ok;
        }
        return;
    }
    const std::int64_t total_rows = b64 * n3_64;
    std::vector<std::uint8_t> row_ok(static_cast<std::size_t>(total_rows), 0);
    const std::int64_t n_chunks64 =
        (total_rows < static_cast<std::int64_t>(nt) * 4) ? total_rows : (static_cast<std::int64_t>(nt) * 4);
    const std::int64_t chunk_rows = (total_rows + n_chunks64 - 1) / n_chunks64;
    tenuon::core::parallel_for(
        static_cast<tenuon::core::Index>(n_chunks64),
        nt,
        [&](tenuon::core::Index chunk_idx) {
            const std::int64_t r_start = static_cast<std::int64_t>(chunk_idx) * chunk_rows;
            const std::int64_t r_end = (r_start + chunk_rows < total_rows) ? (r_start + chunk_rows) : total_rows;
            for (std::int64_t br = r_start; br < r_end; ++br) {
                const std::int64_t k = br / n3_64;
                const Real* jrow = jac + br * n3_64;
                row_ok[static_cast<std::size_t>(br)] =
                    detail::block3_check_row(jrow, rhs[br], step + k * n3_64, n3_64) ? 1U : 0U;
            }
        },
        tenuon::core::CpuSchedule::Static);
    for (std::int64_t k = 0; k < b64; ++k) {
        bool all_ok = true;
        const std::size_t base = static_cast<std::size_t>(k) * static_cast<std::size_t>(n3_64);
        for (std::int64_t r = 0; r < n3_64; ++r) {
            if (row_ok[base + static_cast<std::size_t>(r)] == 0U) {
                all_ok = false;
                break;
            }
        }
        ok[k] = all_ok;
    }
}

// ---------------------------------------------------------------------------
// CUDA kernels and launchers (0-spill register & shared-memory discipline)
// ---------------------------------------------------------------------------
#if TENUON_GPU_DEVICE_COMPILATION

namespace detail {

template <typename Real>
__global__ void block3_schur_reduce_kernel(
    const Real* __restrict__ jac,
    const Real* __restrict__ rhs,
    const std::int64_t* __restrict__ order,
    const std::int64_t* __restrict__ parents,
    Real* __restrict__ workspace,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    Real* __restrict__ a,
    Real* __restrict__ b,
    bool* __restrict__ bad,
    std::int64_t* __restrict__ pivots,
    Real* __restrict__ scale) {
    const std::int64_t k = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t b64 = batch;
    if (k >= b64) {
        return;
    }
    const std::int64_t n64 = n;
    const std::int64_t nn = n64 * n64;
    const std::int64_t n3 = 3 * n64;
    const std::int64_t w_stride = n64 + 3;
    const std::int64_t a_plane = b64 * nn;
    const std::int64_t b_plane = b64 * n64;
    const std::int64_t jac_batch = n3 * n3;
    const std::int64_t tid = static_cast<std::int64_t>(threadIdx.x);
    const std::int64_t bdim = static_cast<std::int64_t>(blockDim.x);

    Real* w = workspace + k * 3 * w_stride;
    const Real* jk = jac + k * jac_batch;
    const Real* rk = rhs + k * n3;
    const std::int64_t* ok = order + k * n64;
    const std::int64_t* pk = parents + k * n64 * 2;
    std::int64_t* pivk = pivots + k * n64 * 2;
    Real* sclk = scale + k * n64 * 6;

    __shared__ int s_pivot;
    __shared__ int s_bad;
    __shared__ Real s_d;
    __shared__ Real s_f0;
    __shared__ Real s_f1;
    __shared__ Real s_f2;

    if (tid == 0) {
        bad[k] = false;
        s_bad = 0;
    }
    __syncthreads();

    for (std::int64_t i = 0; i < n64; ++i) {
        const std::int64_t g = ok[i];
        std::int64_t p_u = -1;
        std::int64_t q_u = -1;
        const bool g_valid = (g >= 0 && g < n64);
        if (g_valid) {
            p_u = pk[2 * g];
            q_u = pk[2 * g + 1];
        }
        const bool idx_valid = g_valid && (p_u >= -1 && p_u < n64) && (q_u >= -1 && q_u < n64);
        if (!idx_valid) {
            if (tid == 0) {
                s_bad = 1;
                bad[k] = true;
            }
            __syncthreads();
            Real* a2 = a + 2 * a_plane + k * nn;
            Real* b2 = b + 2 * b_plane + k * n64;
            for (std::int64_t idx = tid; idx < nn; idx += bdim) {
                a2[idx] = Real(0);
            }
            __syncthreads();
            for (std::int64_t j = tid; j < n64; j += bdim) {
                a2[j * n64 + j] = Real(1);
                b2[j] = Real(0);
            }
            break;
        }

        if (tid == 0) {
            pivk[2 * g] = 0;
            pivk[2 * g + 1] = 0;
            sclk[6 * g + 0] = Real(0);
            sclk[6 * g + 1] = Real(0);
            sclk[6 * g + 2] = Real(0);
            sclk[6 * g + 3] = Real(0);
            sclk[6 * g + 4] = Real(0);
            sclk[6 * g + 5] = Real(0);
        }

        for (int r = 0; r < 3; ++r) {
            const std::int64_t row = 3 * g + r;
            const Real* jrow = jk + row * n3;
            Real* wr = w + static_cast<std::int64_t>(r) * w_stride;
            if (tid == 0) {
                wr[0] = jrow[3 * g];
                wr[1] = jrow[3 * g + 2];
                Real rhs_v = rk[row];
                if (p_u >= 0) {
                    const Real fp0 = jrow[3 * p_u];
                    const Real fp1 = jrow[3 * p_u + 2];
                    if (fp0 != Real(0)) rhs_v -= fp0 * b[k * n64 + p_u];
                    if (fp1 != Real(0)) rhs_v -= fp1 * b[b_plane + k * n64 + p_u];
                }
                if (q_u >= 0) {
                    const Real fq0 = jrow[3 * q_u];
                    const Real fq1 = jrow[3 * q_u + 2];
                    if (fq0 != Real(0)) rhs_v -= fq0 * b[k * n64 + q_u];
                    if (fq1 != Real(0)) rhs_v -= fq1 * b[b_plane + k * n64 + q_u];
                }
                wr[2] = rhs_v;
            }
            const Real fp0 = (p_u >= 0) ? jrow[3 * p_u] : Real(0);
            const Real fp1 = (p_u >= 0) ? jrow[3 * p_u + 2] : Real(0);
            const Real fq0 = (q_u >= 0) ? jrow[3 * q_u] : Real(0);
            const Real fq1 = (q_u >= 0) ? jrow[3 * q_u + 2] : Real(0);
            for (std::int64_t j = tid; j < n64; j += bdim) {
                Real val = jrow[3 * j + 1];
                if (p_u >= 0) {
                    if (fp0 != Real(0)) val -= fp0 * a[k * nn + p_u * n64 + j];
                    if (fp1 != Real(0)) val -= fp1 * a[a_plane + k * nn + p_u * n64 + j];
                }
                if (q_u >= 0) {
                    if (fq0 != Real(0)) val -= fq0 * a[k * nn + q_u * n64 + j];
                    if (fq1 != Real(0)) val -= fq1 * a[a_plane + k * nn + q_u * n64 + j];
                }
                wr[j + 3] = val;
            }
        }
        __syncthreads();

        for (int v = 0; v < 2; ++v) {
            if (tid == 0) {
                int piv = v;
                Real max_abs = std::abs(w[static_cast<std::int64_t>(v) * w_stride + v]);
                for (int r = v + 1; r < 3; ++r) {
                    const Real cand = std::abs(w[static_cast<std::int64_t>(r) * w_stride + v]);
                    if (cand > max_abs) {
                        max_abs = cand;
                        piv = r;
                    }
                }
                const Real d = w[static_cast<std::int64_t>(piv) * w_stride + v];
                s_pivot = piv;
                s_d = d;
                if (d == Real(0) || !tenuon::core::Math<Real>::isfinite(d)) {
                    s_bad = 1;
                    bad[k] = true;
                } else {
                    pivk[2 * g + v] = static_cast<std::int64_t>(piv);
                    sclk[6 * g + 3 * v + v] = d;
                    w[static_cast<std::int64_t>(piv) * w_stride + v] = w[static_cast<std::int64_t>(v) * w_stride + v];
                }
            }
            __syncthreads();
            if (s_bad != 0) {
                break;
            }
            const int piv = s_pivot;
            const Real d_piv = s_d;
            const Real inv_d = Real(1) / d_piv;
            Real* wpiv = w + static_cast<std::int64_t>(piv) * w_stride;
            Real* wv = w + static_cast<std::int64_t>(v) * w_stride;
            for (std::int64_t j = static_cast<std::int64_t>(v + 1) + tid; j < w_stride; j += bdim) {
                const Real x = wpiv[j];
                wpiv[j] = wv[j];
                wv[j] = (j < 3) ? (x / d_piv) : (x * inv_d);
            }
            __syncthreads();
            if (tid == 0) {
                s_f0 = (v != 0) ? w[v] : Real(0);
                s_f1 = (v != 1) ? w[w_stride + v] : Real(0);
                s_f2 = w[2 * w_stride + v];
                if (v != 0) sclk[6 * g + 3 * v + 0] = s_f0;
                if (v != 1) sclk[6 * g + 3 * v + 1] = s_f1;
                sclk[6 * g + 3 * v + 2] = s_f2;
            }
            __syncthreads();
            for (std::int64_t j = static_cast<std::int64_t>(v + 1) + tid; j < w_stride; j += bdim) {
                const Real wvj = wv[j];
                if (v != 0) w[j] -= s_f0 * wvj;
                if (v != 1) w[w_stride + j] -= s_f1 * wvj;
                w[2 * w_stride + j] -= s_f2 * wvj;
            }
            __syncthreads();
        }

        if (s_bad != 0) {
            Real* a2 = a + 2 * a_plane + k * nn;
            Real* b2 = b + 2 * b_plane + k * n64;
            for (std::int64_t idx = tid; idx < nn; idx += bdim) {
                a2[idx] = Real(0);
            }
            __syncthreads();
            for (std::int64_t j = tid; j < n64; j += bdim) {
                a2[j * n64 + j] = Real(1);
                b2[j] = Real(0);
            }
            break;
        }

        if (tid == 0) {
            b[k * n64 + g] = w[2];
            b[b_plane + k * n64 + g] = w[w_stride + 2];
            b[2 * b_plane + k * n64 + g] = w[2 * w_stride + 2];
        }
        for (std::int64_t j = tid; j < n64; j += bdim) {
            a[k * nn + g * n64 + j] = w[j + 3];
            a[a_plane + k * nn + g * n64 + j] = w[w_stride + j + 3];
            a[2 * a_plane + k * nn + g * n64 + j] = w[2 * w_stride + j + 3];
        }
        __syncthreads();
    }
}

template <typename Real>
__global__ void block3_schur_rhs_reduce_kernel(
    const Real* __restrict__ jac,
    const Real* __restrict__ rhs,
    const std::int64_t* __restrict__ order,
    const std::int64_t* __restrict__ parents,
    const Real* __restrict__ b0,
    const bool* __restrict__ bad,
    const std::int64_t* __restrict__ pivots,
    const Real* __restrict__ scale,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    Real* __restrict__ b) {
    const std::int64_t k = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t b64 = batch;
    if (k >= b64) {
        return;
    }
    const std::int64_t n64 = n;
    const std::int64_t n3 = 3 * n64;
    const std::int64_t b_plane = b64 * n64;
    const std::int64_t jac_batch = n3 * n3;
    if (bad[k]) {
        for (std::int64_t r = 0; r < 3; ++r) {
            for (std::int64_t g = 0; g < n64; ++g) {
                b[r * b_plane + k * n64 + g] = b0[r * b_plane + k * n64 + g];
            }
        }
        return;
    }
    const Real* jk = jac + k * jac_batch;
    const Real* rk = rhs + k * n3;
    const std::int64_t* ok = order + k * n64;
    const std::int64_t* pk = parents + k * n64 * 2;
    const std::int64_t* pivk = pivots + k * n64 * 2;
    const Real* sclk = scale + k * n64 * 6;

    for (std::int64_t i = 0; i < n64; ++i) {
        const std::int64_t g = ok[i];
        if (g < 0 || g >= n64) {
            for (std::int64_t r = 0; r < 3; ++r) {
                for (std::int64_t j = 0; j < n64; ++j) {
                    b[r * b_plane + k * n64 + j] = b0[r * b_plane + k * n64 + j];
                }
            }
            return;
        }
        const std::int64_t p_u = pk[2 * g];
        const std::int64_t q_u = pk[2 * g + 1];
        if (p_u < -1 || p_u >= n64 || q_u < -1 || q_u >= n64) {
            for (std::int64_t r = 0; r < 3; ++r) {
                for (std::int64_t j = 0; j < n64; ++j) {
                    b[r * b_plane + k * n64 + j] = b0[r * b_plane + k * n64 + j];
                }
            }
            return;
        }
        Real w0 = rk[3 * g];
        Real w1 = rk[3 * g + 1];
        Real w2 = rk[3 * g + 2];
        const Real* jrow0 = jk + (3 * g) * n3;
        const Real* jrow1 = jk + (3 * g + 1) * n3;
        const Real* jrow2 = jk + (3 * g + 2) * n3;
        if (p_u >= 0) {
            const Real b0u = b[k * n64 + p_u];
            const Real b1u = b[b_plane + k * n64 + p_u];
            const Real f00 = jrow0[3 * p_u];
            const Real f01 = jrow0[3 * p_u + 2];
            const Real f10 = jrow1[3 * p_u];
            const Real f11 = jrow1[3 * p_u + 2];
            const Real f20 = jrow2[3 * p_u];
            const Real f21 = jrow2[3 * p_u + 2];
            if (f00 != Real(0)) w0 -= f00 * b0u;
            if (f01 != Real(0)) w0 -= f01 * b1u;
            if (f10 != Real(0)) w1 -= f10 * b0u;
            if (f11 != Real(0)) w1 -= f11 * b1u;
            if (f20 != Real(0)) w2 -= f20 * b0u;
            if (f21 != Real(0)) w2 -= f21 * b1u;
        }
        if (q_u >= 0) {
            const Real b0u = b[k * n64 + q_u];
            const Real b1u = b[b_plane + k * n64 + q_u];
            const Real f00 = jrow0[3 * q_u];
            const Real f01 = jrow0[3 * q_u + 2];
            const Real f10 = jrow1[3 * q_u];
            const Real f11 = jrow1[3 * q_u + 2];
            const Real f20 = jrow2[3 * q_u];
            const Real f21 = jrow2[3 * q_u + 2];
            if (f00 != Real(0)) w0 -= f00 * b0u;
            if (f01 != Real(0)) w0 -= f01 * b1u;
            if (f10 != Real(0)) w1 -= f10 * b0u;
            if (f11 != Real(0)) w1 -= f11 * b1u;
            if (f20 != Real(0)) w2 -= f20 * b0u;
            if (f21 != Real(0)) w2 -= f21 * b1u;
        }
        const Real* sg = sclk + 6 * g;
        block3_apply_rhs_step(
            w0, w1, w2, pivk[2 * g], pivk[2 * g + 1],
            sg[0], sg[1], sg[2], sg[3], sg[4], sg[5]);
        b[k * n64 + g] = w0;
        b[b_plane + k * n64 + g] = w1;
        b[2 * b_plane + k * n64 + g] = w2;
    }
}

template <typename Real>
__global__ void block3_schur_recover_kernel(
    const Real* __restrict__ a,
    const Real* __restrict__ b,
    const Real* __restrict__ x1,
    const bool* __restrict__ bad,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    Real* __restrict__ out) {
    const std::int64_t b64 = batch;
    const std::int64_t n64 = n;
    const std::int64_t nn = n64 * n64;
    const std::int64_t total = b64 * n64;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t bg = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         bg < total;
         bg += stride) {
        const std::int64_t k = bg / n64;
        const std::int64_t g = bg % n64;
        Real* ok = out + k * 3 * n64;
        if (bad[k]) {
            ok[3 * g] = Real(0);
            ok[3 * g + 1] = Real(0);
            ok[3 * g + 2] = Real(0);
            continue;
        }
        const std::int64_t a_plane = b64 * nn;
        const std::int64_t b_plane = b64 * n64;
        const Real* xk = x1 + k * n64;
        const Real* r0 = a + k * nn + g * n64;
        const Real* r1 = a + a_plane + k * nn + g * n64;
        Real v0 = b[k * n64 + g];
        Real v1 = b[b_plane + k * n64 + g];
        for (std::int64_t j = 0; j < n64; ++j) {
            const Real xj = xk[j];
            v0 -= r0[j] * xj;
            v1 -= r1[j] * xj;
        }
        ok[3 * g] = v0;
        ok[3 * g + 1] = xk[g];
        ok[3 * g + 2] = v1;
    }
}

template <typename Real>
__global__ void sparse_dense_chain_gather_kernel(
    const Real* __restrict__ jac,
    const Real* __restrict__ ju,
    const Real* __restrict__ dd_du,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    Real* __restrict__ g_out) {
    const std::int64_t b64 = batch;
    const std::int64_t n64 = n;
    const std::int64_t n3 = 3 * n64;
    const std::int64_t total_rows = b64 * n3;
    for (std::int64_t br = static_cast<std::int64_t>(blockIdx.x);
         br < total_rows;
         br += static_cast<std::int64_t>(gridDim.x)) {
        const std::int64_t k_batch = br / n3;
        const Real* jrow = jac + br * n3;
        const Real* ju_row = ju + br * n64;
        const Real* du_b = dd_du + k_batch * n64;
        Real* g_row = g_out + br * n64;
        for (std::int64_t k = static_cast<std::int64_t>(threadIdx.x);
             k < n64;
             k += static_cast<std::int64_t>(blockDim.x)) {
            g_row[k] = ju_row[k] + jrow[3 * k + 1] * du_b[k];
        }
    }
}

template <typename Real>
__global__ void sparse_dense_chain_update_kernel(
    Real* __restrict__ jac,
    const Real* __restrict__ g_buf,
    const Real* __restrict__ dd_dx,
    const Real* __restrict__ mat_m,
    tenuon::core::Index batch,
    tenuon::core::Index n) {
    const std::int64_t b64 = batch;
    const std::int64_t n64 = n;
    const std::int64_t nn = n64 * n64;
    const std::int64_t n3 = 3 * n64;
    const std::int64_t total_rows = b64 * n3;
    const std::int64_t tid = static_cast<std::int64_t>(threadIdx.x);
    const std::int64_t bdim = static_cast<std::int64_t>(blockDim.x);

    __shared__ tenuon::core::Index s_k[32];
    __shared__ Real s_g[32];
    __shared__ int s_cnt;

    for (std::int64_t br = static_cast<std::int64_t>(blockIdx.x);
         br < total_rows;
         br += static_cast<std::int64_t>(gridDim.x)) {
        const std::int64_t k_batch = br / n3;
        Real* jrow = jac + br * n3;
        const Real* g_row = g_buf + br * n64;
        const Real* dx_b = dd_dx + k_batch * n64;
        const Real* m_b = mat_m + k_batch * nn;

        for (std::int64_t j_base = 0; j_base < n64; j_base += bdim) {
            const std::int64_t j = j_base + tid;
            const bool valid = (j < n64);
            Real acc = valid ? (jrow[3 * j + 1] * dx_b[j]) : Real(0);
            for (std::int64_t base = 0; base < n64; base += 32) {
                if (tid == 0) {
                    int cnt = 0;
                    const std::int64_t lim = (base + 32 < n64) ? (base + 32) : n64;
                    for (std::int64_t k = base; k < lim; ++k) {
                        const Real g = g_row[k];
                        if (g != Real(0)) {
                            s_k[cnt] = static_cast<tenuon::core::Index>(k);
                            s_g[cnt] = g;
                            ++cnt;
                        }
                    }
                    s_cnt = cnt;
                }
                __syncthreads();
                if (valid) {
                    const int cnt = s_cnt;
                    for (int t = 0; t < cnt; ++t) {
                        acc += s_g[t] * m_b[static_cast<std::int64_t>(s_k[t]) * n64 + j];
                    }
                }
                __syncthreads();
            }
            if (valid) {
                jrow[3 * j + 1] = acc;
            }
        }
    }
}

template <typename Real>
__global__ void linear_residual_check_kernel(
    const Real* __restrict__ jac,
    const Real* __restrict__ rhs,
    const Real* __restrict__ step,
    tenuon::core::Index batch,
    tenuon::core::Index n3,
    bool* __restrict__ ok) {
    const std::int64_t k = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t b64 = batch;
    if (k >= b64) {
        return;
    }
    const std::int64_t n3_64 = n3;
    const std::int64_t n3_sq = n3_64 * n3_64;
    __shared__ int s_fail;
    if (threadIdx.x == 0) {
        s_fail = 0;
    }
    __syncthreads();
    const Real* jk = jac + k * n3_sq;
    const Real* rk = rhs + k * n3_64;
    const Real* sk = step + k * n3_64;
    int local_fail = 0;
    for (std::int64_t r = static_cast<std::int64_t>(threadIdx.x);
         r < n3_64;
         r += static_cast<std::int64_t>(blockDim.x)) {
        if (!block3_check_row(jk + r * n3_64, rk[r], sk, n3_64)) {
            local_fail = 1;
            break;
        }
    }
    if (local_fail != 0) {
        atomicExch(&s_fail, 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        ok[k] = (s_fail == 0);
    }
}

}  // namespace detail

template <typename Real>
inline void block3_schur_reduce_cuda(
    const Real* jac,
    const Real* rhs,
    const std::int64_t* order,
    const std::int64_t* parents,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    Real* a,
    Real* b,
    bool* bad,
    std::int64_t* pivots,
    Real* scale,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "block3_schur_reduce_cuda");
    if (batch < 0 || n < 0) {
        throw std::invalid_argument("block3_schur_reduce_cuda requires non-negative batch and n.");
    }
    if (batch == 0 || n == 0) {
        return;
    }
#if TENUON_ROCM_ENABLED
    detail::launch_block3_columns<Real, false>(
        {jac, rhs, order, parents, batch, n, a, b, nullptr, bad, pivots, scale}, stream);
#else
    const std::size_t ws_count =
        static_cast<std::size_t>(batch) * 3U * (static_cast<std::size_t>(n) + 3U);
    tenuon::core::ScratchArena arena(stream.backend());
    auto ws = arena.allocate<Real>(ws_count, stream);
    detail::block3_schur_reduce_kernel<Real>
        <<<static_cast<unsigned int>(batch), 128, 0, stream.native_handle()>>>(
            jac, rhs, order, parents, ws.data(), batch, n, a, b, bad, pivots, scale);
    TENUON_GPU_CHECK(cudaGetLastError());
#endif
}

template <typename Real>
inline void block3_schur_rhs_reduce_cuda(
    const Real* jac,
    const Real* rhs,
    const std::int64_t* order,
    const std::int64_t* parents,
    const Real* b0,
    const bool* bad,
    const std::int64_t* pivots,
    const Real* scale,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    Real* b,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "block3_schur_rhs_reduce_cuda");
    if (batch < 0 || n < 0) {
        throw std::invalid_argument("block3_schur_rhs_reduce_cuda requires non-negative batch and n.");
    }
    if (batch == 0 || n == 0) {
        return;
    }
#if TENUON_ROCM_ENABLED
    detail::launch_block3_columns<Real, true>(
        {jac, rhs, order, parents, batch, n, nullptr, b, b0, bad, pivots, scale}, stream);
#else
    constexpr std::int64_t kBlock = 64;
    const unsigned int grid = static_cast<unsigned int>((static_cast<std::int64_t>(batch) + kBlock - 1) / kBlock);
    detail::block3_schur_rhs_reduce_kernel<Real>
        <<<grid, static_cast<unsigned int>(kBlock), 0, stream.native_handle()>>>(
            jac, rhs, order, parents, b0, bad, pivots, scale, batch, n, b);
    TENUON_GPU_CHECK(cudaGetLastError());
#endif
}

template <typename Real>
inline void block3_schur_recover_cuda(
    const Real* a,
    const Real* b,
    const Real* x1,
    const bool* bad,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    Real* out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "block3_schur_recover_cuda");
    if (batch < 0 || n < 0) {
        throw std::invalid_argument("block3_schur_recover_cuda requires non-negative batch and n.");
    }
    if (batch == 0 || n == 0) {
        return;
    }
    constexpr std::int64_t kBlock = 128;
    constexpr std::int64_t kMaxGridX = 2147483647LL;
    const std::int64_t total = static_cast<std::int64_t>(batch) * static_cast<std::int64_t>(n);
    const std::int64_t raw_grid = (total + kBlock - 1) / kBlock;
    const unsigned int grid = static_cast<unsigned int>((raw_grid < kMaxGridX) ? raw_grid : kMaxGridX);
    detail::block3_schur_recover_kernel<Real>
        <<<grid, static_cast<unsigned int>(kBlock), 0, stream.native_handle()>>>(
            a, b, x1, bad, batch, n, out);
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <typename Real>
inline void sparse_dense_chain_update_cuda(
    Real* jac,
    const Real* ju,
    const Real* dd_dx,
    const Real* dd_du,
    const Real* mat_m,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "sparse_dense_chain_update_cuda");
    if (batch < 0 || n < 0) {
        throw std::invalid_argument("sparse_dense_chain_update_cuda requires non-negative batch and n.");
    }
    if (batch == 0 || n == 0) {
        return;
    }
    constexpr std::int64_t kMaxGridX = 2147483647LL;
    const std::int64_t b64 = batch;
    const std::int64_t n64 = n;
    const std::int64_t total_rows = b64 * 3 * n64;
    const unsigned int grid = static_cast<unsigned int>((total_rows < kMaxGridX) ? total_rows : kMaxGridX);
    const std::size_t g_count =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(n64);
    tenuon::core::ScratchArena arena(stream.backend());
    auto g_buf = arena.allocate<Real>(g_count, stream);
    detail::sparse_dense_chain_gather_kernel<Real>
        <<<grid, 128, 0, stream.native_handle()>>>(jac, ju, dd_du, batch, n, g_buf.data());
    TENUON_GPU_CHECK(cudaGetLastError());
    detail::sparse_dense_chain_update_kernel<Real>
        <<<grid, 128, 0, stream.native_handle()>>>(jac, g_buf.data(), dd_dx, mat_m, batch, n);
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <typename Real>
inline void linear_residual_check_cuda(
    const Real* jac,
    const Real* rhs,
    const Real* step,
    tenuon::core::Index batch,
    tenuon::core::Index n3,
    bool* ok,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "linear_residual_check_cuda");
    if (batch < 0 || n3 < 0) {
        throw std::invalid_argument("linear_residual_check_cuda requires non-negative batch and n3.");
    }
    if (batch == 0) {
        return;
    }
    detail::linear_residual_check_kernel<Real>
        <<<static_cast<unsigned int>(batch), 128, 0, stream.native_handle()>>>(
            jac, rhs, step, batch, n3, ok);
    TENUON_GPU_CHECK(cudaGetLastError());
}

#endif

}  // namespace tenuon::ops
