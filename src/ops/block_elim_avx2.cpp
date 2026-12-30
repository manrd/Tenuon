// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/block_elim_avx2.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "tenuon/ops/block_elim.cuh"

#ifndef TENUON_HAVE_AVX2_DISPATCH
#define TENUON_HAVE_AVX2_DISPATCH 0
#endif

#if TENUON_HAVE_AVX2_DISPATCH
#include <immintrin.h>
#endif

namespace tenuon::ops::detail {

#if TENUON_HAVE_AVX2_DISPATCH

#if defined(_MSC_VER)
#define TENUON_BLOCK3_NOINLINE __declspec(noinline)
#else
#define TENUON_BLOCK3_NOINLINE __attribute__((noinline))
#endif

namespace {

TENUON_BLOCK3_NOINLINE void block3_reduce_node_rhs_avx2_tu(
    const double* jk,
    const double* rk,
    double* b,
    std::int64_t k,
    std::int64_t n,
    std::int64_t n3,
    std::int64_t b_plane,
    std::int64_t g,
    std::int64_t p_u,
    std::int64_t q_u,
    std::int64_t p0,
    std::int64_t p1,
    const double* sg) noexcept {
    double w0 = 0.0;
    double w1 = 0.0;
    double w2 = 0.0;
    block3_init_rhs_with_parents(
        jk, rk, b, k, n, n3, b_plane, g, p_u, q_u, w0, w1, w2);
    block3_apply_rhs_step(
        w0, w1, w2, p0, p1,
        sg[0], sg[1], sg[2], sg[3], sg[4], sg[5]);
    b[k * n + g] = w0;
    b[b_plane + k * n + g] = w1;
    b[2 * b_plane + k * n + g] = w2;
}

inline double hsum4_pd(__m256d v) noexcept {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d s = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

inline bool check_row_avx2(
    const double* jac_row,
    double rhs_val,
    const double* step_row,
    std::int64_t n3) noexcept {
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    __m256d err0 = _mm256_setzero_pd();
    __m256d err1 = _mm256_setzero_pd();
    __m256d scl0 = _mm256_setzero_pd();
    __m256d scl1 = _mm256_setzero_pd();
    std::int64_t j = 0;
    for (; j + 8 <= n3; j += 8) {
        const __m256d t0 = _mm256_mul_pd(_mm256_loadu_pd(jac_row + j), _mm256_loadu_pd(step_row + j));
        const __m256d t1 = _mm256_mul_pd(_mm256_loadu_pd(jac_row + j + 4), _mm256_loadu_pd(step_row + j + 4));
        err0 = _mm256_add_pd(err0, t0);
        err1 = _mm256_add_pd(err1, t1);
        scl0 = _mm256_add_pd(scl0, _mm256_andnot_pd(sign_mask, t0));
        scl1 = _mm256_add_pd(scl1, _mm256_andnot_pd(sign_mask, t1));
    }
    for (; j + 4 <= n3; j += 4) {
        const __m256d t = _mm256_mul_pd(_mm256_loadu_pd(jac_row + j), _mm256_loadu_pd(step_row + j));
        err0 = _mm256_add_pd(err0, t);
        scl0 = _mm256_add_pd(scl0, _mm256_andnot_pd(sign_mask, t));
    }
    double err = -rhs_val + hsum4_pd(_mm256_add_pd(err0, err1));
    double scl = std::abs(-rhs_val) + hsum4_pd(_mm256_add_pd(scl0, scl1));
    for (; j < n3; ++j) {
        const double term = jac_row[j] * step_row[j];
        err += term;
        scl += std::abs(term);
    }
    const double bound = 8.0 * static_cast<double>(n3 + 1) * std::numeric_limits<double>::epsilon();
    return std::isfinite(err) && std::isfinite(scl) && std::abs(err) <= bound * scl;
}

}  // namespace

void block3_schur_reduce_cpu_avx2(
    const double* jac,
    const double* rhs,
    const std::int64_t* order,
    const std::int64_t* parents,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    double* a,
    double* b,
    bool* bad,
    std::int64_t* pivots,
    double* scale,
    int num_threads) {
    tenuon::core::validate_num_threads(num_threads);
    if (batch < 0 || n < 0) {
        throw std::invalid_argument("block3_schur_reduce_cpu_avx2 requires non-negative batch and n.");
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
    validate_block3_indices_cpu(order, parents, nullptr, b64, n64);
    std::vector<double> w_all(static_cast<std::size_t>(b64) * 3U * static_cast<std::size_t>(w_stride));
    const int nt = (batch == 1) ? 1 : num_threads;

    tenuon::core::parallel_for(
        batch,
        nt,
        [&](tenuon::core::Index k_idx) {
            const std::int64_t k = k_idx;
            bad[k] = false;
            double* w = w_all.data() + static_cast<std::size_t>(k) * 3U * static_cast<std::size_t>(w_stride);
            const double* jk = jac + k * jac_batch;
            const double* rk = rhs + k * n3;
            const std::int64_t* ok = order + k * n64;
            const std::int64_t* pk = parents + k * n64 * 2;
            std::int64_t* pivk = pivots + k * n64 * 2;
            double* sclk = scale + k * n64 * 6;

            for (std::int64_t i = 0; i < n64; ++i) {
                const std::int64_t g = ok[i];
                const std::int64_t p_u = pk[2 * g];
                const std::int64_t q_u = pk[2 * g + 1];
                pivk[2 * g] = 0;
                pivk[2 * g + 1] = 0;
                for (int s_i = 0; s_i < 6; ++s_i) {
                    sclk[6 * g + s_i] = 0.0;
                }

                for (int r = 0; r < 3; ++r) {
                    const std::int64_t row = 3 * g + r;
                    const double* jrow = jk + row * n3;
                    double* wr = w + static_cast<std::int64_t>(r) * w_stride;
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
                            const double f = jrow[3 * u + 2 * v];
                            if (f != 0.0) {
                                const double* a_row = a + static_cast<std::int64_t>(v) * a_plane + k * nn + u * n64;
                                const __m256d fv = _mm256_set1_pd(f);
                                std::int64_t j = 0;
                                for (; j + 4 <= n64; j += 4) {
                                    const __m256d wv = _mm256_loadu_pd(wr + j + 3);
                                    const __m256d av = _mm256_loadu_pd(a_row + j);
                                    _mm256_storeu_pd(wr + j + 3, _mm256_fnmadd_pd(fv, av, wv));
                                }
                                for (; j < n64; ++j) {
                                    wr[j + 3] -= f * a_row[j];
                                }
                            }
                        }
                    }
                }

                for (int v = 0; v < 2; ++v) {
                    int pivot = v;
                    double max_abs = std::abs(w[static_cast<std::int64_t>(v) * w_stride + v]);
                    for (int r = v + 1; r < 3; ++r) {
                        const double cand = std::abs(w[static_cast<std::int64_t>(r) * w_stride + v]);
                        if (cand > max_abs) {
                            max_abs = cand;
                            pivot = r;
                        }
                    }
                    const double d = w[static_cast<std::int64_t>(pivot) * w_stride + v];
                    if (d == 0.0 || !std::isfinite(d)) {
                        bad[k] = true;
                        break;
                    }
                    pivk[2 * g + v] = static_cast<std::int64_t>(pivot);
                    sclk[6 * g + 3 * v + v] = d;
                    double* wpiv = w + static_cast<std::int64_t>(pivot) * w_stride;
                    double* wv = w + static_cast<std::int64_t>(v) * w_stride;
                    wpiv[v] = wv[v];
                    if (v == 0) {
                        const double x1 = wpiv[1];
                        wpiv[1] = wv[1];
                        wv[1] = x1 / d;
                    }
                    // Column 2 (RHS) is reduced by detail::block3_apply_rhs_step
                    // after pivoting so block3_schur_rhs_reduce matches bit for bit.
                    std::int64_t j = 3;
                    const double inv_d = 1.0 / d;
                    const __m256d inv_dv = _mm256_set1_pd(inv_d);
                    for (; j + 4 <= w_stride; j += 4) {
                        const __m256d xp = _mm256_loadu_pd(wpiv + j);
                        const __m256d xv = _mm256_loadu_pd(wv + j);
                        _mm256_storeu_pd(wpiv + j, xv);
                        _mm256_storeu_pd(wv + j, _mm256_mul_pd(xp, inv_dv));
                    }
                    for (; j < w_stride; ++j) {
                        const double x = wpiv[j];
                        wpiv[j] = wv[j];
                        wv[j] = x * inv_d;
                    }
                    for (int r = 0; r < 3; ++r) {
                        if (r != v) {
                            double* wr = w + static_cast<std::int64_t>(r) * w_stride;
                            const double f = wr[v];
                            sclk[6 * g + 3 * v + r] = f;
                            if (v == 0) {
                                wr[1] -= f * wv[1];
                            }
                            std::int64_t jj = 3;
                            const __m256d fv = _mm256_set1_pd(f);
                            for (; jj + 4 <= w_stride; jj += 4) {
                                const __m256d wrv = _mm256_loadu_pd(wr + jj);
                                const __m256d wvj = _mm256_loadu_pd(wv + jj);
                                _mm256_storeu_pd(wr + jj, _mm256_fnmadd_pd(fv, wvj, wrv));
                            }
                            for (; jj < w_stride; ++jj) {
                                wr[jj] -= f * wv[jj];
                            }
                        }
                    }
                }

                if (bad[k]) {
                    double* a2 = a + 2 * a_plane + k * nn;
                    double* b2 = b + 2 * b_plane + k * n64;
                    for (std::int64_t idx = 0; idx < nn; ++idx) {
                        a2[idx] = 0.0;
                    }
                    for (std::int64_t j = 0; j < n64; ++j) {
                        a2[j * n64 + j] = 1.0;
                        b2[j] = 0.0;
                    }
                    break;
                }

                block3_reduce_node_rhs_avx2_tu(
                    jk, rk, b, k, n64, n3, b_plane, g, p_u, q_u,
                    pivk[2 * g], pivk[2 * g + 1], sclk + 6 * g);

                for (int r = 0; r < 3; ++r) {
                    const double* wr = w + static_cast<std::int64_t>(r) * w_stride;
                    double* a_dst = a + static_cast<std::int64_t>(r) * a_plane + k * nn + g * n64;
                    std::int64_t j = 0;
                    for (; j + 4 <= n64; j += 4) {
                        _mm256_storeu_pd(a_dst + j, _mm256_loadu_pd(wr + j + 3));
                    }
                    for (; j < n64; ++j) {
                        a_dst[j] = wr[j + 3];
                    }
                }
            }
        },
        tenuon::core::CpuSchedule::Static);
}

void block3_schur_rhs_reduce_cpu_avx2(
    const double* jac,
    const double* rhs,
    const std::int64_t* order,
    const std::int64_t* parents,
    const double* b0,
    const bool* bad,
    const std::int64_t* pivots,
    const double* scale,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    double* b,
    int num_threads) {
    tenuon::core::validate_num_threads(num_threads);
    if (batch < 0 || n < 0) {
        throw std::invalid_argument("block3_schur_rhs_reduce_cpu_avx2 requires non-negative batch and n.");
    }
    if (batch == 0 || n == 0) {
        return;
    }
    const std::int64_t b64 = batch;
    const std::int64_t n64 = n;
    const std::int64_t n3 = 3 * n64;
    const std::int64_t b_plane = b64 * n64;
    const std::int64_t jac_batch = n3 * n3;
    validate_block3_indices_cpu(order, parents, bad, b64, n64);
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
            const double* jk = jac + k * jac_batch;
            const double* rk = rhs + k * n3;
            const std::int64_t* ok = order + k * n64;
            const std::int64_t* pk = parents + k * n64 * 2;
            const std::int64_t* pivk = pivots + k * n64 * 2;
            const double* sclk = scale + k * n64 * 6;

            for (std::int64_t i = 0; i < n64; ++i) {
                const std::int64_t g = ok[i];
                const std::int64_t p_u = pk[2 * g];
                const std::int64_t q_u = pk[2 * g + 1];
                block3_reduce_node_rhs_avx2_tu(
                    jk, rk, b, k, n64, n3, b_plane, g, p_u, q_u,
                    pivk[2 * g], pivk[2 * g + 1], sclk + 6 * g);
            }
        },
        tenuon::core::CpuSchedule::Static);
}

void block3_schur_recover_cpu_avx2(
    const double* a,
    const double* b,
    const double* x1,
    const bool* bad,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    double* out,
    int num_threads) {
    tenuon::core::validate_num_threads(num_threads);
    if (batch < 0 || n < 0) {
        throw std::invalid_argument("block3_schur_recover_cpu_avx2 requires non-negative batch and n.");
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
            double* ok = out + k * n3;
            if (bad[k]) {
                for (std::int64_t i = 0; i < n3; ++i) {
                    ok[i] = 0.0;
                }
                return;
            }
            const double* xk = x1 + k * n64;
            const double* a0k = a + k * nn;
            const double* a1k = a + a_plane + k * nn;
            const double* b0k = b + k * n64;
            const double* b1k = b + b_plane + k * n64;
            for (std::int64_t g = 0; g < n64; ++g) {
                ok[3 * g + 1] = xk[g];
                const double* r0 = a0k + g * n64;
                const double* r1 = a1k + g * n64;
                __m256d acc0 = _mm256_setzero_pd();
                __m256d acc1 = _mm256_setzero_pd();
                std::int64_t j = 0;
                for (; j + 4 <= n64; j += 4) {
                    const __m256d xv = _mm256_loadu_pd(xk + j);
                    acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0 + j), xv, acc0);
                    acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1 + j), xv, acc1);
                }
                double v0 = b0k[g] - hsum4_pd(acc0);
                double v1 = b1k[g] - hsum4_pd(acc1);
                for (; j < n64; ++j) {
                    const double xj = xk[j];
                    v0 -= r0[j] * xj;
                    v1 -= r1[j] * xj;
                }
                ok[3 * g] = v0;
                ok[3 * g + 2] = v1;
            }
        },
        tenuon::core::CpuSchedule::Static);
}

void sparse_dense_chain_update_cpu_avx2(
    double* jac,
    const double* ju,
    const double* dd_dx,
    const double* dd_du,
    const double* mat_m,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    int num_threads) {
    tenuon::core::validate_num_threads(num_threads);
    if (batch < 0 || n < 0) {
        throw std::invalid_argument("sparse_dense_chain_update_cpu_avx2 requires non-negative batch and n.");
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
        (nt == 1) ? 1 : std::min<std::int64_t>(total_rows, static_cast<std::int64_t>(nt) * 4);
    const std::int64_t chunk_rows = (total_rows + n_chunks64 - 1) / n_chunks64;

    tenuon::core::parallel_for(
        static_cast<tenuon::core::Index>(n_chunks64),
        nt,
        [&](tenuon::core::Index chunk_idx) {
            const std::int64_t r_start = static_cast<std::int64_t>(chunk_idx) * chunk_rows;
            const std::int64_t r_end = std::min(total_rows, r_start + chunk_rows);
            thread_local std::vector<double> p;
            if (p.size() < static_cast<std::size_t>(n64)) {
                p.resize(static_cast<std::size_t>(n64));
            }
            for (std::int64_t br = r_start; br < r_end; ++br) {
                const std::int64_t k_batch = br / n3;
                double* jrow = jac + br * n3;
                const double* ju_row = ju + br * n64;
                const double* dx_b = dd_dx + k_batch * n64;
                const double* du_b = dd_du + k_batch * n64;
                const double* m_b = mat_m + k_batch * nn;

                for (std::int64_t j = 0; j < n64; ++j) {
                    p[static_cast<std::size_t>(j)] = 0.0;
                }
                for (std::int64_t k = 0; k < n64; ++k) {
                    const double g = ju_row[k] + jrow[3 * k + 1] * du_b[k];
                    if (g != 0.0) {
                        const double* mk = m_b + k * n64;
                        const __m256d gv = _mm256_set1_pd(g);
                        std::int64_t j = 0;
                        for (; j + 4 <= n64; j += 4) {
                            const __m256d pv = _mm256_loadu_pd(p.data() + j);
                            const __m256d mv = _mm256_loadu_pd(mk + j);
                            _mm256_storeu_pd(p.data() + j, _mm256_fmadd_pd(gv, mv, pv));
                        }
                        for (; j < n64; ++j) {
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

void linear_residual_check_cpu_avx2(
    const double* jac,
    const double* rhs,
    const double* step,
    tenuon::core::Index batch,
    tenuon::core::Index n3,
    bool* ok,
    int num_threads) {
    tenuon::core::validate_num_threads(num_threads);
    if (batch < 0 || n3 < 0) {
        throw std::invalid_argument("linear_residual_check_cpu_avx2 requires non-negative batch and n3.");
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
    const std::int64_t total_rows = b64 * n3_64;
    const int base_nt = (num_threads > 0) ? num_threads : tenuon::core::default_cpu_threads();
    const int nt = (total_rows * n3_64 < 65536)
        ? 1
        : ((total_rows * n3_64 < 1000000) ? std::min(base_nt, 8) : base_nt);
    if (nt == 1) {
        for (std::int64_t k = 0; k < b64; ++k) {
            bool all_ok = true;
            const double* jk = jac + k * n3_sq;
            const double* rk = rhs + k * n3_64;
            const double* sk = step + k * n3_64;
            for (std::int64_t r = 0; r < n3_64; ++r) {
                if (!check_row_avx2(jk + r * n3_64, rk[r], sk, n3_64)) {
                    all_ok = false;
                    break;
                }
            }
            ok[k] = all_ok;
        }
        return;
    }

    const std::int64_t n_chunks64 =
        std::min<std::int64_t>(total_rows, static_cast<std::int64_t>(nt) * 4);
    const std::int64_t chunk_rows = (total_rows + n_chunks64 - 1) / n_chunks64;
    if (b64 <= 64) {
        std::atomic<int> fail_flags[64];
        for (std::int64_t k = 0; k < b64; ++k) {
            fail_flags[k].store(0, std::memory_order_relaxed);
        }
        tenuon::core::parallel_for(
            static_cast<tenuon::core::Index>(n_chunks64),
            nt,
            [&](tenuon::core::Index chunk_idx) {
                const std::int64_t r_start = static_cast<std::int64_t>(chunk_idx) * chunk_rows;
                const std::int64_t r_end = std::min(total_rows, r_start + chunk_rows);
                for (std::int64_t br = r_start; br < r_end; ++br) {
                    const std::int64_t k = br / n3_64;
                    if (fail_flags[k].load(std::memory_order_relaxed) != 0) {
                        continue;
                    }
                    if (!check_row_avx2(jac + br * n3_64, rhs[br], step + k * n3_64, n3_64)) {
                        fail_flags[k].store(1, std::memory_order_relaxed);
                    }
                }
            },
            tenuon::core::CpuSchedule::Static);
        for (std::int64_t k = 0; k < b64; ++k) {
            ok[k] = (fail_flags[k].load(std::memory_order_relaxed) == 0);
        }
        return;
    }

    auto fail_heap = std::make_unique<std::atomic<int>[]>(static_cast<std::size_t>(b64));
    for (std::int64_t k = 0; k < b64; ++k) {
        fail_heap[static_cast<std::size_t>(k)].store(0, std::memory_order_relaxed);
    }
    tenuon::core::parallel_for(
        static_cast<tenuon::core::Index>(n_chunks64),
        nt,
        [&](tenuon::core::Index chunk_idx) {
            const std::int64_t r_start = static_cast<std::int64_t>(chunk_idx) * chunk_rows;
            const std::int64_t r_end = std::min(total_rows, r_start + chunk_rows);
            for (std::int64_t br = r_start; br < r_end; ++br) {
                const std::int64_t k = br / n3_64;
                if (fail_heap[static_cast<std::size_t>(k)].load(std::memory_order_relaxed) != 0) {
                    continue;
                }
                if (!check_row_avx2(jac + br * n3_64, rhs[br], step + k * n3_64, n3_64)) {
                    fail_heap[static_cast<std::size_t>(k)].store(1, std::memory_order_relaxed);
                }
            }
        },
        tenuon::core::CpuSchedule::Static);
    for (std::int64_t k = 0; k < b64; ++k) {
        ok[k] = (fail_heap[static_cast<std::size_t>(k)].load(std::memory_order_relaxed) == 0);
    }
}

#else

void block3_schur_reduce_cpu_avx2(
    const double* jac,
    const double* rhs,
    const std::int64_t* order,
    const std::int64_t* parents,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    double* a,
    double* b,
    bool* bad,
    std::int64_t* pivots,
    double* scale,
    int num_threads) {
    block3_schur_reduce_cpu<double>(
        jac, rhs, order, parents, batch, n, a, b, bad, pivots, scale, num_threads);
}

void block3_schur_rhs_reduce_cpu_avx2(
    const double* jac,
    const double* rhs,
    const std::int64_t* order,
    const std::int64_t* parents,
    const double* b0,
    const bool* bad,
    const std::int64_t* pivots,
    const double* scale,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    double* b,
    int num_threads) {
    block3_schur_rhs_reduce_cpu<double>(
        jac, rhs, order, parents, b0, bad, pivots, scale, batch, n, b, num_threads);
}

void block3_schur_recover_cpu_avx2(
    const double* a,
    const double* b,
    const double* x1,
    const bool* bad,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    double* out,
    int num_threads) {
    block3_schur_recover_cpu<double>(a, b, x1, bad, batch, n, out, num_threads);
}

void sparse_dense_chain_update_cpu_avx2(
    double* jac,
    const double* ju,
    const double* dd_dx,
    const double* dd_du,
    const double* mat_m,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    int num_threads) {
    sparse_dense_chain_update_cpu<double>(jac, ju, dd_dx, dd_du, mat_m, batch, n, num_threads);
}

void linear_residual_check_cpu_avx2(
    const double* jac,
    const double* rhs,
    const double* step,
    tenuon::core::Index batch,
    tenuon::core::Index n3,
    bool* ok,
    int num_threads) {
    linear_residual_check_cpu<double>(jac, rhs, step, batch, n3, ok, num_threads);
}

#endif

}  // namespace tenuon::ops::detail
