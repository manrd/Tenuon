// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/laplace_2d_avx2.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

#ifndef TENUON_HAVE_AVX2_DISPATCH
#define TENUON_HAVE_AVX2_DISPATCH 0
#endif

#if TENUON_HAVE_AVX2_DISPATCH
#include <immintrin.h>

#include "tenuon/ops/simd_math_avx2.hpp"
#endif

namespace tenuon::ops::detail {

#if TENUON_HAVE_AVX2_DISPATCH

namespace {

struct Segment2DSoA {
    std::vector<double> sx;
    std::vector<double> sy;
    std::vector<double> len;
    std::vector<double> inv_len;
    std::vector<double> tx;
    std::vector<double> ty;
    std::vector<double> theta;
};

inline void deinterleave_xy_4(
    const double* ptr, __m256d& x_out, __m256d& y_out) noexcept {
    // ptr holds [x0, y0, x1, y1, x2, y2, x3, y3].
    const __m256d a = _mm256_loadu_pd(ptr);
    const __m256d b = _mm256_loadu_pd(ptr + 4);
    const __m256d lo = _mm256_unpacklo_pd(a, b);  // [x0, x2, x1, x3]
    const __m256d hi = _mm256_unpackhi_pd(a, b);  // [y0, y2, y1, y3]
    x_out = _mm256_permute4x64_pd(lo, 0xD8);      // [x0, x1, x2, x3]
    y_out = _mm256_permute4x64_pd(hi, 0xD8);      // [y0, y1, y2, y3]
}

// The velocity forms do not use the angle of the segment, so theta stays empty here.
inline const Segment2DSoA& precompute_segments_2d_vel_soa(
    const double* seg_start, const double* seg_end, tenuon::core::Index n_s) {
    const auto n = static_cast<std::size_t>(n_s);
    thread_local Segment2DSoA s;
    if (s.sx.size() < n) {
        s.sx.resize(n);
        s.sy.resize(n);
        s.len.resize(n);
        s.inv_len.resize(n);
        s.tx.resize(n);
        s.ty.resize(n);
    }
    const __m256d one = _mm256_set1_pd(1.0);
    std::size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        __m256d x0, y0, x1, y1;
        deinterleave_xy_4(seg_start + 2 * j, x0, y0);
        deinterleave_xy_4(seg_end + 2 * j, x1, y1);
        const __m256d dx = _mm256_sub_pd(x1, x0);
        const __m256d dy = _mm256_sub_pd(y1, y0);
        const __m256d l = _mm256_sqrt_pd(_mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
        const __m256d inv_l = _mm256_div_pd(one, l);
        _mm256_storeu_pd(s.sx.data() + j, x0);
        _mm256_storeu_pd(s.sy.data() + j, y0);
        _mm256_storeu_pd(s.len.data() + j, l);
        _mm256_storeu_pd(s.inv_len.data() + j, inv_l);
        _mm256_storeu_pd(s.tx.data() + j, _mm256_mul_pd(dx, inv_l));
        _mm256_storeu_pd(s.ty.data() + j, _mm256_mul_pd(dy, inv_l));
    }
    for (; j < n; ++j) {
        const double x0 = seg_start[2 * j];
        const double y0 = seg_start[2 * j + 1];
        const double dx = seg_end[2 * j] - x0;
        const double dy = seg_end[2 * j + 1] - y0;
        const double l = std::sqrt(dx * dx + dy * dy);
        const double inv_l = 1.0 / l;
        s.sx[j] = x0;
        s.sy[j] = y0;
        s.len[j] = l;
        s.inv_len[j] = inv_l;
        s.tx[j] = dx * inv_l;
        s.ty[j] = dy * inv_l;
    }
    return s;
}

inline Segment2DSoA precompute_segments_2d_soa(
    const double* seg_start, const double* seg_end, tenuon::core::Index n_s) {
    const auto n = static_cast<std::size_t>(n_s);
    Segment2DSoA s;
    s.sx.resize(n);
    s.sy.resize(n);
    s.len.resize(n);
    s.inv_len.resize(n);
    s.tx.resize(n);
    s.ty.resize(n);
    s.theta.resize(n);
    for (std::size_t j = 0; j < n; ++j) {
        const double x0 = seg_start[2 * j];
        const double y0 = seg_start[2 * j + 1];
        const double dx = seg_end[2 * j] - x0;
        const double dy = seg_end[2 * j + 1] - y0;
        const double l = std::hypot(dx, dy);
        const double inv_l = 1.0 / l;
        s.sx[j] = x0;
        s.sy[j] = y0;
        s.len[j] = l;
        s.inv_len[j] = inv_l;
        s.tx[j] = dx * inv_l;
        s.ty[j] = dy * inv_l;
        s.theta[j] = std::atan2(dy, dx);
    }
    return s;
}

// Far-field series helpers. See the far-field notes in laplace_2d.cuh.
inline void avx2_far_wq(
    __m256d xc, __m256d eta, __m256d rmid2, __m256d len,
    __m256d& wr, __m256d& wi, __m256d& qr, __m256d& qi) noexcept {
    const __m256d s = _mm256_div_pd(_mm256_mul_pd(_mm256_set1_pd(0.5), len), rmid2);
    wr = _mm256_mul_pd(s, xc);
    wi = _mm256_sub_pd(_mm256_setzero_pd(), _mm256_mul_pd(s, eta));
    qr = _mm256_fmsub_pd(wr, wr, _mm256_mul_pd(wi, wi));
    qi = _mm256_mul_pd(_mm256_set1_pd(2.0), _mm256_mul_pd(wr, wi));
}

// Complex Horner step: (ar + i ai) = c + (ar + i ai) (qr + i qi).
inline void avx2_far_horner_step(
    double c, __m256d qr, __m256d qi, __m256d& ar, __m256d& ai) noexcept {
    const __m256d tr = _mm256_fmsub_pd(ar, qr, _mm256_mul_pd(ai, qi));
    ai = _mm256_fmadd_pd(ar, qi, _mm256_mul_pd(ai, qr));
    ar = _mm256_add_pd(_mm256_set1_pd(c), tr);
}

inline __m256d avx2_abs_pd(__m256d x) noexcept {
    return _mm256_andnot_pd(_mm256_set1_pd(-0.0), x);
}

inline __m256d avx2_clean_eta_pd(__m256d eta, __m256d len, __m256d tol) noexcept {
    const __m256d mask = _mm256_cmp_pd(avx2_abs_pd(eta), _mm256_mul_pd(tol, len), _CMP_LE_OQ);
    return _mm256_andnot_pd(mask, eta);
}

inline __m256d avx2_stream_f0_pd(__m256d t, __m256d eta) noexcept {
    const __m256d tiny = _mm256_set1_pd(1.0e-300);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d two = _mm256_set1_pd(2.0);
    const __m256d d2 = _mm256_fmadd_pd(t, t, _mm256_mul_pd(eta, eta));
    const __m256d safe = _mm256_max_pd(d2, tiny);
    const __m256d log_safe = avx2_log_pd(safe);
    const __m256d base = _mm256_fmsub_pd(t, log_safe, _mm256_mul_pd(two, t));
    const __m256d small = _mm256_cmp_pd(avx2_abs_pd(eta), tiny, _CMP_LT_OQ);
    if (_mm256_movemask_pd(small) == 0xF) {
        return base;
    }
    const __m256d seta = _mm256_blendv_pd(eta, _mm256_set1_pd(1.0), small);
    // Use atan2(t * sign(eta), |eta|) == atan(t / eta) for all nonzero eta.
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d sign_e = _mm256_and_pd(seta, sign_mask);
    const __m256d ang_at = avx2_atan2_pd(_mm256_xor_pd(t, sign_e), avx2_abs_pd(seta));
    const __m256d ang = _mm256_blendv_pd(_mm256_mul_pd(_mm256_mul_pd(two, eta), ang_at), zero, small);
    return _mm256_add_pd(base, ang);
}

inline __m256d avx2_stream_f1_pd(__m256d t, __m256d eta) noexcept {
    const __m256d tiny = _mm256_set1_pd(1.0e-300);
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d d2 = _mm256_fmadd_pd(t, t, _mm256_mul_pd(eta, eta));
    const __m256d safe = _mm256_max_pd(d2, tiny);
    return _mm256_mul_pd(_mm256_mul_pd(half, d2), _mm256_sub_pd(avx2_log_pd(safe), one));
}

inline void avx2_eval_stream_linear_local(
    __m256d xi, __m256d eta, __m256d len, __m256d inv_len, __m256d& psi1, __m256d& psi2) noexcept {
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d two = _mm256_set1_pd(2.0);
    const __m256d four = _mm256_set1_pd(4.0);
    const __m256d quarter = _mm256_set1_pd(0.25);
    const __m256d tiny = _mm256_set1_pd(1.0e-300);
    const __m256d k = _mm256_set1_pd(laplace2d_inv_4pi<double>());

    const __m256d xc = _mm256_fnmadd_pd(half, len, xi);
    const __m256d rmid2 = _mm256_fmadd_pd(xc, xc, _mm256_mul_pd(eta, eta));
    const __m256d far_mask = _mm256_cmp_pd(rmid2, _mm256_mul_pd(four, _mm256_mul_pd(len, len)), _CMP_GT_OQ);
    const int far_bits = _mm256_movemask_pd(far_mask);

    const __m256d series_mask = _mm256_cmp_pd(
        rmid2, _mm256_mul_pd(_mm256_set1_pd(laplace2d_far_radius2<double>()), _mm256_mul_pd(len, len)),
        _CMP_GT_OQ);
    const int series_bits = _mm256_movemask_pd(series_mask);
    __m256d s_psi1 = _mm256_setzero_pd();
    __m256d s_psi2 = _mm256_setzero_pd();
    if (series_bits != 0) {
        constexpr int nt = laplace2d_far_terms<double>();
        __m256d wr, wi, qr, qi;
        avx2_far_wq(xc, eta, rmid2, len, wr, wi, qr, qi);
        __m256d cr = _mm256_set1_pd(laplace2d_far_coef_t<double>(nt - 1));
        __m256d ci = _mm256_setzero_pd();
        for (int j = nt - 2; j >= 0; --j) {
            avx2_far_horner_step(laplace2d_far_coef_t<double>(j), qr, qi, cr, ci);
        }
        __m256d ur = _mm256_set1_pd(laplace2d_far_coef_u<double>(nt));
        __m256d ui = _mm256_setzero_pd();
        for (int j = nt - 1; j >= 0; --j) {
            avx2_far_horner_step(laplace2d_far_coef_u<double>(j), qr, qi, ur, ui);
        }
        const __m256d t_re = _mm256_fmsub_pd(cr, qr, _mm256_mul_pd(ci, qi));
        const __m256d p0 = _mm256_mul_pd(len, _mm256_fnmadd_pd(two, t_re, avx2_log_pd(rmid2)));
        const __m256d p1l = _mm256_mul_pd(
            _mm256_sub_pd(_mm256_setzero_pd(), len), _mm256_fmsub_pd(wr, ur, _mm256_mul_pd(wi, ui)));
        const __m256d p0h = _mm256_mul_pd(half, p0);
        s_psi1 = _mm256_mul_pd(k, _mm256_sub_pd(p0h, p1l));
        s_psi2 = _mm256_mul_pd(k, _mm256_add_pd(p0h, p1l));
        if (series_bits == 0xF) {
            psi1 = s_psi1;
            psi2 = s_psi2;
            return;
        }
    }

    __m256d f_psi1 = _mm256_setzero_pd();
    __m256d f_psi2 = _mm256_setzero_pd();
    if ((far_bits & ~series_bits) != 0) {
        const __m256d b = _mm256_sub_pd(xi, len);
        const __m256d rb2 = _mm256_max_pd(_mm256_fmadd_pd(b, b, _mm256_mul_pd(eta, eta)), tiny);
        const __m256d ra2 = _mm256_max_pd(_mm256_fmadd_pd(xi, xi, _mm256_mul_pd(eta, eta)), tiny);
        const __m256d arg_raw = _mm256_div_pd(_mm256_mul_pd(_mm256_mul_pd(two, xc), len), rb2);
        const __m256d arg_ok = _mm256_cmp_pd(arg_raw, _mm256_set1_pd(-1.0), _CMP_GT_OQ);
        const __m256d lam = avx2_log1p_pd(_mm256_and_pd(arg_ok, arg_raw));
        const __m256d i0 = avx2_atan2_pd(
            _mm256_mul_pd(eta, len), _mm256_fmadd_pd(eta, eta, _mm256_mul_pd(xi, b)));
        const __m256d log_sum = _mm256_add_pd(avx2_log_pd(ra2), avx2_log_pd(rb2));
        const __m256d p0 = _mm256_fmadd_pd(
            _mm256_mul_pd(two, eta), i0,
            _mm256_fnmadd_pd(two, len, _mm256_fmadd_pd(xc, lam, _mm256_mul_pd(_mm256_mul_pd(half, len), log_sum))));
        const __m256d xc2 = _mm256_mul_pd(xc, xc);
        const __m256d l2 = _mm256_mul_pd(len, len);
        const __m256d e2 = _mm256_mul_pd(eta, eta);
        const __m256d coeff = _mm256_sub_pd(_mm256_fnmadd_pd(quarter, l2, xc2), e2);
        const __m256d p1 = _mm256_fmadd_pd(
            _mm256_mul_pd(_mm256_mul_pd(two, xc), eta), i0,
            _mm256_fnmadd_pd(xc, len, _mm256_mul_pd(_mm256_mul_pd(half, lam), coeff)));
        const __m256d p0h = _mm256_mul_pd(half, p0);
        const __m256d p1l = _mm256_mul_pd(p1, inv_len);
        f_psi1 = _mm256_blendv_pd(_mm256_mul_pd(k, _mm256_sub_pd(p0h, p1l)), s_psi1, series_mask);
        f_psi2 = _mm256_blendv_pd(_mm256_mul_pd(k, _mm256_add_pd(p0h, p1l)), s_psi2, series_mask);
        if (far_bits == 0xF) {
            psi1 = f_psi1;
            psi2 = f_psi2;
            return;
        }
    } else {
        f_psi1 = s_psi1;
        f_psi2 = s_psi2;
    }

    const __m256d b = _mm256_sub_pd(xi, len);
    const __m256d i0 = _mm256_sub_pd(avx2_stream_f0_pd(xi, eta), avx2_stream_f0_pd(b, eta));
    const __m256d df1 = _mm256_sub_pd(avx2_stream_f1_pd(xi, eta), avx2_stream_f1_pd(b, eta));
    const __m256d t_rel = _mm256_mul_pd(xi, inv_len);
    const __m256d df1l = _mm256_mul_pd(df1, inv_len);
    const __m256d n_psi1 = _mm256_mul_pd(k, _mm256_fmadd_pd(_mm256_sub_pd(one, t_rel), i0, df1l));
    const __m256d n_psi2 = _mm256_mul_pd(k, _mm256_fmsub_pd(t_rel, i0, df1l));

    if (far_bits == 0) {
        psi1 = n_psi1;
        psi2 = n_psi2;
    } else {
        psi1 = _mm256_blendv_pd(n_psi1, f_psi1, far_mask);
        psi2 = _mm256_blendv_pd(n_psi2, f_psi2, far_mask);
    }
}

inline __m256d avx2_eval_stream_const_standard(__m256d xi, __m256d eta, __m256d len) noexcept {
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d two = _mm256_set1_pd(2.0);
    const __m256d four = _mm256_set1_pd(4.0);
    const __m256d tiny = _mm256_set1_pd(1.0e-300);

    const __m256d t2 = _mm256_sub_pd(xi, len);
    const __m256d pa = avx2_atan2_pd(eta, xi);
    const __m256d pb = avx2_atan2_pd(eta, t2);
    const __m256d xc = _mm256_fnmadd_pd(half, len, xi);
    const __m256d rmid2 = _mm256_fmadd_pd(xc, xc, _mm256_mul_pd(eta, eta));
    const __m256d far_mask = _mm256_cmp_pd(rmid2, _mm256_mul_pd(four, _mm256_mul_pd(len, len)), _CMP_GT_OQ);
    const int far_bits = _mm256_movemask_pd(far_mask);

    __m256d f_val = _mm256_setzero_pd();
    if (far_bits != 0) {
        const __m256d rb2 = _mm256_max_pd(_mm256_fmadd_pd(t2, t2, _mm256_mul_pd(eta, eta)), tiny);
        const __m256d arg_raw = _mm256_div_pd(_mm256_mul_pd(_mm256_mul_pd(two, xc), len), rb2);
        const __m256d arg_ok = _mm256_cmp_pd(arg_raw, _mm256_set1_pd(-1.0), _CMP_GT_OQ);
        const __m256d lam = avx2_log1p_pd(_mm256_and_pd(arg_ok, arg_raw));
        const __m256d i0 = avx2_atan2_pd(
            _mm256_mul_pd(eta, len), _mm256_fmadd_pd(eta, eta, _mm256_mul_pd(xi, t2)));
        f_val = _mm256_fmadd_pd(
            _mm256_mul_pd(half, eta), lam,
            _mm256_fnmadd_pd(xc, i0, _mm256_mul_pd(_mm256_mul_pd(half, len), _mm256_add_pd(pa, pb))));
        if (far_bits == 0xF) {
            return f_val;
        }
    }

    const __m256d r1 = _mm256_max_pd(_mm256_fmadd_pd(xi, xi, _mm256_mul_pd(eta, eta)), tiny);
    const __m256d r2 = _mm256_max_pd(_mm256_fmadd_pd(t2, t2, _mm256_mul_pd(eta, eta)), tiny);
    const __m256d e_half = _mm256_mul_pd(half, eta);
    const __m256d n1 = _mm256_fmadd_pd(xi, pa, _mm256_mul_pd(e_half, avx2_log_pd(r1)));
    const __m256d n2 = _mm256_fmadd_pd(t2, pb, _mm256_mul_pd(e_half, avx2_log_pd(r2)));
    const __m256d n_val = _mm256_sub_pd(n1, n2);
    if (far_bits == 0) {
        return n_val;
    }
    return _mm256_blendv_pd(n_val, f_val, far_mask);
}

inline __m256d avx2_eval_stream_const_branch(
    __m256d px,
    __m256d py,
    __m256d sx,
    __m256d sy,
    __m256d len,
    __m256d tx,
    __m256d ty,
    __m256d theta,
    StreamBranch2D branch,
    bool include_theta,
    __m256d tol) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d inv_2pi = _mm256_set1_pd(laplace2d_inv_2pi<double>());
    const __m256d two_pi = _mm256_set1_pd(laplace2d_two_pi<double>());
    const __m256d rx = _mm256_sub_pd(px, sx);
    const __m256d ry = _mm256_sub_pd(py, sy);
    const __m256d xi = _mm256_fmadd_pd(rx, tx, _mm256_mul_pd(ry, ty));
    const __m256d eta_raw = _mm256_fnmadd_pd(rx, ty, _mm256_mul_pd(ry, tx));

    if (branch == StreamBranch2D::GlobalNegY) {
        const __m256d at_start = _mm256_and_pd(
            _mm256_cmp_pd(rx, zero, _CMP_EQ_OQ), _mm256_cmp_pd(ry, zero, _CMP_EQ_OQ));
        const __m256d xi_s = _mm256_andnot_pd(at_start, xi);
        const __m256d eta_s = _mm256_andnot_pd(at_start, eta_raw);
        const __m256d val = avx2_eval_stream_const_standard(xi_s, eta_s, len);
        const __m256d phi_g = avx2_atan2_pd(ry, rx);
        const __m256d phi_l = avx2_atan2_pd(eta_raw, xi);
        const __m256d diff = _mm256_sub_pd(_mm256_sub_pd(phi_g, phi_l), theta);
        const __m256d x = _mm256_mul_pd(diff, inv_2pi);
        // Round half away from zero to match std::round.
        const __m256d rne = _mm256_round_pd(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256d eq_half = _mm256_cmp_pd(
            avx2_abs_pd(_mm256_sub_pd(x, rne)), _mm256_set1_pd(0.5), _CMP_EQ_OQ);
        const __m256d toward_zero = _mm256_cmp_pd(avx2_abs_pd(rne), avx2_abs_pd(x), _CMP_LT_OQ);
        const __m256d step = _mm256_or_pd(
            _mm256_set1_pd(1.0), _mm256_and_pd(x, _mm256_set1_pd(-0.0)));
        const __m256d k_raw = _mm256_add_pd(rne, _mm256_and_pd(_mm256_and_pd(eq_half, toward_zero), step));
        const __m256d k = _mm256_andnot_pd(at_start, k_raw);
        const __m256d th_eff = _mm256_fmadd_pd(two_pi, k, theta);
        return _mm256_mul_pd(_mm256_fmadd_pd(th_eff, len, val), inv_2pi);
    }

    const __m256d eta = avx2_clean_eta_pd(eta_raw, len, tol);
    const __m256d val = avx2_eval_stream_const_standard(xi, eta, len);
    const __m256d neg_eta = _mm256_cmp_pd(eta, zero, _CMP_LT_OQ);
    __m256d corr_val = len;
    if (branch == StreamBranch2D::NegNormal) {
        const __m256d x_cl = _mm256_min_pd(_mm256_max_pd(xi, zero), len);
        corr_val = _mm256_sub_pd(len, x_cl);
    }
    const __m256d corr = _mm256_and_pd(neg_eta, corr_val);
    __m256d res = _mm256_fmadd_pd(val, inv_2pi, corr);
    if (include_theta) {
        res = _mm256_fmadd_pd(_mm256_mul_pd(theta, len), inv_2pi, res);
    }
    return res;
}

inline void avx2_eval_vel_linear_global(
    __m256d xi,
    __m256d eta,
    __m256d len,
    __m256d inv_len,
    __m256d tx,
    __m256d ty,
    __m256d& g1x,
    __m256d& g1y,
    __m256d& g2x,
    __m256d& g2y) noexcept {
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d k = _mm256_set1_pd(laplace2d_inv_2pi<double>());
    const __m256d nk = _mm256_set1_pd(-laplace2d_inv_2pi<double>());
    const __m256d e2 = _mm256_mul_pd(eta, eta);
    const __m256d xc = _mm256_fnmadd_pd(half, len, xi);
    const __m256d rmid2 = _mm256_fmadd_pd(xc, xc, e2);
    const __m256d series_mask = _mm256_cmp_pd(
        rmid2, _mm256_mul_pd(_mm256_set1_pd(laplace2d_far_radius2<double>()), _mm256_mul_pd(len, len)),
        _CMP_GT_OQ);
    const int series_bits = _mm256_movemask_pd(series_mask);
    __m256d s_u1 = _mm256_setzero_pd();
    __m256d s_u2 = _mm256_setzero_pd();
    __m256d s_v1 = _mm256_setzero_pd();
    __m256d s_v2 = _mm256_setzero_pd();
    if (series_bits != 0) {
        constexpr int nt = laplace2d_far_terms<double>();
        __m256d wr, wi, qr, qi;
        avx2_far_wq(xc, eta, rmid2, len, wr, wi, qr, qi);
        __m256d br = _mm256_set1_pd(laplace2d_far_coef_s<double>(nt - 1));
        __m256d bi = _mm256_setzero_pd();
        for (int j = nt - 2; j >= 0; --j) {
            avx2_far_horner_step(laplace2d_far_coef_s<double>(j), qr, qi, br, bi);
        }
        const __m256d sr = _mm256_fmsub_pd(br, qr, _mm256_mul_pd(bi, qi));
        const __m256d si = _mm256_fmadd_pd(br, qi, _mm256_mul_pd(bi, qr));
        const __m256d one_sr = _mm256_add_pd(_mm256_set1_pd(1.0), sr);
        const __m256d i0h = _mm256_sub_pd(
            _mm256_setzero_pd(), _mm256_fmadd_pd(wr, si, _mm256_mul_pd(wi, one_sr)));
        const __m256d j0h = _mm256_fmsub_pd(wr, one_sr, _mm256_mul_pd(wi, si));
        s_u1 = _mm256_mul_pd(k, _mm256_add_pd(i0h, si));
        s_u2 = _mm256_mul_pd(k, _mm256_sub_pd(i0h, si));
        s_v1 = _mm256_mul_pd(nk, _mm256_sub_pd(j0h, sr));
        s_v2 = _mm256_mul_pd(nk, _mm256_add_pd(j0h, sr));
    }
    __m256d u1 = s_u1;
    __m256d u2 = s_u2;
    __m256d v1 = s_v1;
    __m256d v2 = s_v2;
    if (series_bits != 0xF) {
        const __m256d t2 = _mm256_sub_pd(xi, len);
        const __m256d r1 = _mm256_fmadd_pd(xi, xi, e2);
        const __m256d r2 = _mm256_fmadd_pd(t2, t2, e2);
        const __m256d i0 = _mm256_sub_pd(avx2_atan2_pd(eta, t2), avx2_atan2_pd(eta, xi));
        const __m256d j0 = _mm256_mul_pd(half, avx2_log_pd(_mm256_div_pd(r1, r2)));
        const __m256d i1 = _mm256_fnmadd_pd(eta, j0, _mm256_mul_pd(xi, i0));
        const __m256d j1 = _mm256_fmadd_pd(eta, i0, _mm256_fmsub_pd(xi, j0, len));
        const __m256d i1l = _mm256_mul_pd(i1, inv_len);
        const __m256d j1l = _mm256_mul_pd(j1, inv_len);
        u1 = _mm256_blendv_pd(_mm256_mul_pd(k, _mm256_sub_pd(i0, i1l)), s_u1, series_mask);
        u2 = _mm256_blendv_pd(_mm256_mul_pd(k, i1l), s_u2, series_mask);
        v1 = _mm256_blendv_pd(_mm256_mul_pd(k, _mm256_sub_pd(j1l, j0)), s_v1, series_mask);
        v2 = _mm256_blendv_pd(_mm256_mul_pd(nk, j1l), s_v2, series_mask);
    }
    g1x = _mm256_fnmadd_pd(v1, ty, _mm256_mul_pd(u1, tx));
    g1y = _mm256_fmadd_pd(v1, tx, _mm256_mul_pd(u1, ty));
    g2x = _mm256_fnmadd_pd(v2, ty, _mm256_mul_pd(u2, tx));
    g2y = _mm256_fmadd_pd(v2, tx, _mm256_mul_pd(u2, ty));
}

inline void avx2_eval_vel_const_global(
    __m256d xi,
    __m256d eta_raw,
    __m256d len,
    __m256d tx,
    __m256d ty,
    __m256d tol,
    __m256d& gx,
    __m256d& gy) noexcept {
    const __m256d inv_4pi = _mm256_set1_pd(laplace2d_inv_4pi<double>());
    const __m256d inv_2pi = _mm256_set1_pd(laplace2d_inv_2pi<double>());
    const __m256d eta = avx2_clean_eta_pd(eta_raw, len, tol);
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d e2 = _mm256_mul_pd(eta, eta);
    const __m256d xc = _mm256_fnmadd_pd(half, len, xi);
    const __m256d rmid2 = _mm256_fmadd_pd(xc, xc, e2);
    const __m256d series_mask = _mm256_cmp_pd(
        rmid2, _mm256_mul_pd(_mm256_set1_pd(laplace2d_far_radius2<double>()), _mm256_mul_pd(len, len)),
        _CMP_GT_OQ);
    const int series_bits = _mm256_movemask_pd(series_mask);
    __m256d s_u = _mm256_setzero_pd();
    __m256d s_v = _mm256_setzero_pd();
    if (series_bits != 0) {
        constexpr int nt = laplace2d_far_terms<double>();
        __m256d wr, wi, qr, qi;
        avx2_far_wq(xc, eta, rmid2, len, wr, wi, qr, qi);
        __m256d br = _mm256_set1_pd(laplace2d_far_coef_s<double>(nt - 1));
        __m256d bi = _mm256_setzero_pd();
        for (int j = nt - 2; j >= 0; --j) {
            avx2_far_horner_step(laplace2d_far_coef_s<double>(j), qr, qi, br, bi);
        }
        const __m256d sr = _mm256_fmsub_pd(br, qr, _mm256_mul_pd(bi, qi));
        const __m256d si = _mm256_fmadd_pd(br, qi, _mm256_mul_pd(bi, qr));
        const __m256d one_sr = _mm256_add_pd(_mm256_set1_pd(1.0), sr);
        const __m256d i0h = _mm256_sub_pd(
            _mm256_setzero_pd(), _mm256_fmadd_pd(wr, si, _mm256_mul_pd(wi, one_sr)));
        const __m256d j0h = _mm256_fmsub_pd(wr, one_sr, _mm256_mul_pd(wi, si));
        const __m256d inv_pi = _mm256_set1_pd(2.0 * laplace2d_inv_2pi<double>());
        s_u = _mm256_mul_pd(j0h, inv_pi);
        s_v = _mm256_mul_pd(i0h, inv_pi);
    }
    __m256d u = s_u;
    __m256d v = s_v;
    if (series_bits != 0xF) {
        const __m256d t2 = _mm256_sub_pd(xi, len);
        const __m256d r1 = _mm256_fmadd_pd(xi, xi, e2);
        const __m256d r2 = _mm256_fmadd_pd(t2, t2, e2);
        const __m256d u_near = _mm256_mul_pd(avx2_log_pd(_mm256_div_pd(r1, r2)), inv_4pi);
        const __m256d v_near = _mm256_mul_pd(
            _mm256_sub_pd(avx2_atan2_pd(eta, t2), avx2_atan2_pd(eta, xi)), inv_2pi);
        u = _mm256_blendv_pd(u_near, s_u, series_mask);
        v = _mm256_blendv_pd(v_near, s_v, series_mask);
    }
    gx = _mm256_fnmadd_pd(v, ty, _mm256_mul_pd(u, tx));
    gy = _mm256_fmadd_pd(v, tx, _mm256_mul_pd(u, ty));
}

inline double hsum4_ordered(__m256d v) noexcept {
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, v);
    return ((tmp[0] + tmp[1]) + tmp[2]) + tmp[3];
}

}  // namespace

void laplace_2d_segment_stream_linear_cpu_avx2(
    const double* targets,
    tenuon::core::Index n_t,
    const double* seg_start,
    const double* seg_end,
    tenuon::core::Index n_s,
    double mirror_y_sign,
    double clean_eta_tol,
    double* out_1,
    double* out_2,
    int num_threads) {
    tenuon::core::validate_num_threads(num_threads);
    if (n_t == 0 || n_s == 0) {
        return;
    }
    const Segment2DSoA s = precompute_segments_2d_soa(seg_start, seg_end, n_s);
    const bool has_mirror = (mirror_y_sign != 0.0);
    const __m256d msign = _mm256_set1_pd(mirror_y_sign);
    const __m256d tol = _mm256_set1_pd(clean_eta_tol);
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(n_t) * static_cast<std::int64_t>(n_s);
    const int nt = (!tenuon::core::get_force_parallel() && total_pairs < 4096) ? 1 : num_threads;
    const auto ns = static_cast<std::size_t>(n_s);

    tenuon::core::parallel_for(
        n_t,
        nt,
        [&](tenuon::core::Index i) {
            const auto ii = static_cast<std::size_t>(i);
            const double px_s = targets[2U * ii];
            const double py_s = targets[2U * ii + 1U];
            const __m256d px = _mm256_set1_pd(px_s);
            const __m256d py = _mm256_set1_pd(py_s);
            double* r1 = out_1 + ii * ns;
            double* r2 = out_2 + ii * ns;
            tenuon::core::Index j = 0;
            for (; j + 4 <= n_s; j += 4) {
                const __m256d sx = _mm256_loadu_pd(s.sx.data() + j);
                const __m256d sy = _mm256_loadu_pd(s.sy.data() + j);
                const __m256d len = _mm256_loadu_pd(s.len.data() + j);
                const __m256d inv_len = _mm256_loadu_pd(s.inv_len.data() + j);
                const __m256d tx = _mm256_loadu_pd(s.tx.data() + j);
                const __m256d ty = _mm256_loadu_pd(s.ty.data() + j);
                const __m256d rx = _mm256_sub_pd(px, sx);
                const __m256d ry = _mm256_sub_pd(py, sy);
                const __m256d xi = _mm256_fmadd_pd(rx, tx, _mm256_mul_pd(ry, ty));
                const __m256d eta = avx2_clean_eta_pd(
                    _mm256_fnmadd_pd(rx, ty, _mm256_mul_pd(ry, tx)), len, tol);
                __m256d p1, p2;
                avx2_eval_stream_linear_local(xi, eta, len, inv_len, p1, p2);
                if (has_mirror) {
                    const __m256d ry_m = _mm256_add_pd(py, sy);
                    const __m256d xi_m = _mm256_fnmadd_pd(ry_m, ty, _mm256_mul_pd(rx, tx));
                    const __m256d eta_m = _mm256_fmadd_pd(ry_m, tx, _mm256_mul_pd(rx, ty));
                    __m256d mp1, mp2;
                    avx2_eval_stream_linear_local(xi_m, eta_m, len, inv_len, mp1, mp2);
                    p1 = _mm256_fmadd_pd(msign, mp1, p1);
                    p2 = _mm256_fmadd_pd(msign, mp2, p2);
                }
                _mm256_storeu_pd(r1 + j, p1);
                _mm256_storeu_pd(r2 + j, p2);
            }
            for (; j < n_s; ++j) {
                const Segment2DGeom<double> g{
                    s.sx[j], s.sy[j], s.len[j], s.inv_len[j], s.tx[j], s.ty[j], s.theta[j]};
                eval_stream_linear_pair(px_s, py_s, g, mirror_y_sign, clean_eta_tol, r1[j], r2[j]);
            }
        },
        tenuon::core::CpuSchedule::Static);
}

void laplace_2d_segment_stream_const_cpu_avx2(
    const double* targets,
    tenuon::core::Index n_t,
    const double* seg_start,
    const double* seg_end,
    tenuon::core::Index n_s,
    StreamBranch2D branch,
    bool include_theta,
    double mirror_y_sign,
    double clean_eta_tol,
    double* out,
    int num_threads) {
    tenuon::core::validate_num_threads(num_threads);
    if (n_t == 0 || n_s == 0) {
        return;
    }
    const Segment2DSoA s = precompute_segments_2d_soa(seg_start, seg_end, n_s);
    const bool has_mirror = (mirror_y_sign != 0.0);
    const __m256d msign = _mm256_set1_pd(mirror_y_sign);
    const __m256d tol = _mm256_set1_pd(clean_eta_tol);
    const __m256d zero = _mm256_setzero_pd();
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(n_t) * static_cast<std::int64_t>(n_s);
    const int nt = (!tenuon::core::get_force_parallel() && total_pairs < 4096) ? 1 : num_threads;
    const auto ns = static_cast<std::size_t>(n_s);

    tenuon::core::parallel_for(
        n_t,
        nt,
        [&](tenuon::core::Index i) {
            const auto ii = static_cast<std::size_t>(i);
            const double px_s = targets[2U * ii];
            const double py_s = targets[2U * ii + 1U];
            const __m256d px = _mm256_set1_pd(px_s);
            const __m256d py = _mm256_set1_pd(py_s);
            double* row = out + ii * ns;
            tenuon::core::Index j = 0;
            for (; j + 4 <= n_s; j += 4) {
                const __m256d sx = _mm256_loadu_pd(s.sx.data() + j);
                const __m256d sy = _mm256_loadu_pd(s.sy.data() + j);
                const __m256d len = _mm256_loadu_pd(s.len.data() + j);
                const __m256d tx = _mm256_loadu_pd(s.tx.data() + j);
                const __m256d ty = _mm256_loadu_pd(s.ty.data() + j);
                const __m256d th = _mm256_loadu_pd(s.theta.data() + j);
                __m256d val = avx2_eval_stream_const_branch(
                    px, py, sx, sy, len, tx, ty, th, branch, include_theta, tol);
                if (has_mirror) {
                    const __m256d mval = avx2_eval_stream_const_branch(
                        px, py, sx, _mm256_sub_pd(zero, sy), len, tx, _mm256_sub_pd(zero, ty),
                        _mm256_sub_pd(zero, th), StreamBranch2D::GlobalNegY, true, tol);
                    val = _mm256_fmadd_pd(msign, mval, val);
                }
                _mm256_storeu_pd(row + j, val);
            }
            for (; j < n_s; ++j) {
                const Segment2DGeom<double> g{
                    s.sx[j], s.sy[j], s.len[j], s.inv_len[j], s.tx[j], s.ty[j], s.theta[j]};
                row[j] = eval_stream_const_pair(
                    px_s, py_s, g, branch, include_theta, mirror_y_sign, clean_eta_tol);
            }
        },
        tenuon::core::CpuSchedule::Static);
}

void laplace_2d_segment_velocity_linear_cpu_avx2(
    const double* targets,
    tenuon::core::Index n_t,
    const double* seg_start,
    const double* seg_end,
    tenuon::core::Index n_s,
    double mirror_y_sign,
    double* out_1,
    double* out_2,
    int num_threads,
    double clean_eta_tol) {
    tenuon::core::validate_num_threads(num_threads);
    if (n_t == 0 || n_s == 0) {
        return;
    }
    const Segment2DSoA& s = precompute_segments_2d_vel_soa(seg_start, seg_end, n_s);
    const bool has_mirror = (mirror_y_sign != 0.0);
    const __m256d msign = _mm256_set1_pd(mirror_y_sign);
    const __m256d tol = _mm256_set1_pd(clean_eta_tol);
    const __m256d zero = _mm256_setzero_pd();
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(n_t) * static_cast<std::int64_t>(n_s);
    const int nt = (!tenuon::core::get_force_parallel() && total_pairs < 4096) ? 1 : num_threads;
    const auto ns = static_cast<std::size_t>(n_s);

    tenuon::core::parallel_for(
        n_t,
        nt,
        [&](tenuon::core::Index i) {
            const auto ii = static_cast<std::size_t>(i);
            const double px_s = targets[2U * ii];
            const double py_s = targets[2U * ii + 1U];
            const __m256d px = _mm256_set1_pd(px_s);
            const __m256d py = _mm256_set1_pd(py_s);
            double* g1x_row = out_1 + (2U * ii) * ns;
            double* g1y_row = out_1 + (2U * ii + 1U) * ns;
            double* g2x_row = out_2 + (2U * ii) * ns;
            double* g2y_row = out_2 + (2U * ii + 1U) * ns;
            tenuon::core::Index j = 0;
            for (; j + 4 <= n_s; j += 4) {
                const __m256d sx = _mm256_loadu_pd(s.sx.data() + j);
                const __m256d sy = _mm256_loadu_pd(s.sy.data() + j);
                const __m256d len = _mm256_loadu_pd(s.len.data() + j);
                const __m256d inv_len = _mm256_loadu_pd(s.inv_len.data() + j);
                const __m256d tx = _mm256_loadu_pd(s.tx.data() + j);
                const __m256d ty = _mm256_loadu_pd(s.ty.data() + j);
                const __m256d rx = _mm256_sub_pd(px, sx);
                const __m256d ry = _mm256_sub_pd(py, sy);
                const __m256d xi = _mm256_fmadd_pd(rx, tx, _mm256_mul_pd(ry, ty));
                const __m256d eta = avx2_clean_eta_pd(
                    _mm256_fnmadd_pd(rx, ty, _mm256_mul_pd(ry, tx)), len, tol);
                __m256d g1x, g1y, g2x, g2y;
                avx2_eval_vel_linear_global(xi, eta, len, inv_len, tx, ty, g1x, g1y, g2x, g2y);
                if (has_mirror) {
                    const __m256d ry_m = _mm256_add_pd(py, sy);
                    const __m256d xi_m = _mm256_fnmadd_pd(ry_m, ty, _mm256_mul_pd(rx, tx));
                    const __m256d eta_m = avx2_clean_eta_pd(
                        _mm256_fmadd_pd(ry_m, tx, _mm256_mul_pd(rx, ty)), len, tol);
                    __m256d h1x, h1y, h2x, h2y;
                    avx2_eval_vel_linear_global(
                        xi_m, eta_m, len, inv_len, tx, _mm256_sub_pd(zero, ty), h1x, h1y, h2x, h2y);
                    g1x = _mm256_fmadd_pd(msign, h1x, g1x);
                    g1y = _mm256_fmadd_pd(msign, h1y, g1y);
                    g2x = _mm256_fmadd_pd(msign, h2x, g2x);
                    g2y = _mm256_fmadd_pd(msign, h2y, g2y);
                }
                _mm256_storeu_pd(g1x_row + j, g1x);
                _mm256_storeu_pd(g1y_row + j, g1y);
                _mm256_storeu_pd(g2x_row + j, g2x);
                _mm256_storeu_pd(g2y_row + j, g2y);
            }
            for (; j < n_s; ++j) {
                const Segment2DGeom<double> g{
                    s.sx[j], s.sy[j], s.len[j], s.inv_len[j], s.tx[j], s.ty[j], 0.0};
                eval_vel_linear_pair(
                    px_s, py_s, g, mirror_y_sign, g1x_row[j], g1y_row[j], g2x_row[j], g2y_row[j], clean_eta_tol);
            }
        },
        tenuon::core::CpuSchedule::Static);
}

void laplace_2d_segment_velocity_const_cpu_avx2(
    const double* targets,
    tenuon::core::Index n_t,
    const double* seg_start,
    const double* seg_end,
    tenuon::core::Index n_s,
    double mirror_y_sign,
    double clean_eta_tol,
    double* out,
    int num_threads) {
    tenuon::core::validate_num_threads(num_threads);
    if (n_t == 0 || n_s == 0) {
        return;
    }
    const Segment2DSoA& s = precompute_segments_2d_vel_soa(seg_start, seg_end, n_s);
    const bool has_mirror = (mirror_y_sign != 0.0);
    const __m256d msign = _mm256_set1_pd(mirror_y_sign);
    const __m256d tol = _mm256_set1_pd(clean_eta_tol);
    const __m256d zero = _mm256_setzero_pd();
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(n_t) * static_cast<std::int64_t>(n_s);
    const int nt = (!tenuon::core::get_force_parallel() && total_pairs < 4096) ? 1 : num_threads;
    const auto ns = static_cast<std::size_t>(n_s);

    tenuon::core::parallel_for(
        n_t,
        nt,
        [&](tenuon::core::Index i) {
            const auto ii = static_cast<std::size_t>(i);
            const double px_s = targets[2U * ii];
            const double py_s = targets[2U * ii + 1U];
            const __m256d px = _mm256_set1_pd(px_s);
            const __m256d py = _mm256_set1_pd(py_s);
            double* gx_row = out + (2U * ii) * ns;
            double* gy_row = out + (2U * ii + 1U) * ns;
            tenuon::core::Index j = 0;
            for (; j + 4 <= n_s; j += 4) {
                const __m256d sx = _mm256_loadu_pd(s.sx.data() + j);
                const __m256d sy = _mm256_loadu_pd(s.sy.data() + j);
                const __m256d len = _mm256_loadu_pd(s.len.data() + j);
                const __m256d tx = _mm256_loadu_pd(s.tx.data() + j);
                const __m256d ty = _mm256_loadu_pd(s.ty.data() + j);
                const __m256d rx = _mm256_sub_pd(px, sx);
                const __m256d ry = _mm256_sub_pd(py, sy);
                const __m256d xi = _mm256_fmadd_pd(rx, tx, _mm256_mul_pd(ry, ty));
                const __m256d eta = _mm256_fnmadd_pd(rx, ty, _mm256_mul_pd(ry, tx));
                __m256d gx, gy;
                avx2_eval_vel_const_global(xi, eta, len, tx, ty, tol, gx, gy);
                if (has_mirror) {
                    const __m256d ry_m = _mm256_add_pd(py, sy);
                    const __m256d xi_m = _mm256_fnmadd_pd(ry_m, ty, _mm256_mul_pd(rx, tx));
                    const __m256d eta_m = _mm256_fmadd_pd(ry_m, tx, _mm256_mul_pd(rx, ty));
                    __m256d hx, hy;
                    avx2_eval_vel_const_global(
                        xi_m, eta_m, len, tx, _mm256_sub_pd(zero, ty), tol, hx, hy);
                    gx = _mm256_fmadd_pd(msign, hx, gx);
                    gy = _mm256_fmadd_pd(msign, hy, gy);
                }
                _mm256_storeu_pd(gx_row + j, gx);
                _mm256_storeu_pd(gy_row + j, gy);
            }
            for (; j < n_s; ++j) {
                const Segment2DGeom<double> g{
                    s.sx[j], s.sy[j], s.len[j], s.inv_len[j], s.tx[j], s.ty[j], 0.0};
                eval_vel_const_pair(px_s, py_s, g, mirror_y_sign, clean_eta_tol, gx_row[j], gy_row[j]);
            }
        },
        tenuon::core::CpuSchedule::Static);
}

void laplace_2d_segment_velocity_eval_cpu_avx2(
    const double* targets,
    tenuon::core::Index n_t,
    const double* seg_start,
    const double* seg_end,
    tenuon::core::Index n_s,
    const double* strength_1,
    const double* strength_2,
    const double* const_strength,
    double mirror_y_linear_sign,
    double mirror_y_const_sign,
    double clean_eta_tol,
    double* out,
    int num_threads) {
    tenuon::core::validate_num_threads(num_threads);
    if (n_t == 0) {
        return;
    }
    if (n_s == 0) {
        const std::size_t total_out = static_cast<std::size_t>(n_t) * 2U;
        for (std::size_t i = 0; i < total_out; ++i) {
            out[i] = 0.0;
        }
        return;
    }
    const bool has_lin = (strength_1 != nullptr && strength_2 != nullptr);
    const bool has_cst = (const_strength != nullptr);
    const bool has_mlin = (mirror_y_linear_sign != 0.0);
    const bool has_mcst = (mirror_y_const_sign != 0.0);
    const __m256d mlin = _mm256_set1_pd(mirror_y_linear_sign);
    const __m256d mcst = _mm256_set1_pd(mirror_y_const_sign);
    const __m256d tol = _mm256_set1_pd(clean_eta_tol);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);

    // Zero-allocation register-only fast path for 1-2 targets.
    if (n_t <= 2) {
        for (tenuon::core::Index i = 0; i < n_t; ++i) {
            const double px_s = targets[2 * i];
            const double py_s = targets[2 * i + 1];
            const __m256d px = _mm256_set1_pd(px_s);
            const __m256d py = _mm256_set1_pd(py_s);
            __m256d ux_v = zero;
            __m256d uy_v = zero;
            tenuon::core::Index j = 0;
            for (; j + 4 <= n_s; j += 4) {
                __m256d sx, sy, ex, ey;
                deinterleave_xy_4(seg_start + 2 * j, sx, sy);
                deinterleave_xy_4(seg_end + 2 * j, ex, ey);
                const __m256d dx = _mm256_sub_pd(ex, sx);
                const __m256d dy = _mm256_sub_pd(ey, sy);
                const __m256d len = _mm256_sqrt_pd(_mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
                const __m256d inv_len = _mm256_div_pd(one, len);
                const __m256d tx = _mm256_mul_pd(dx, inv_len);
                const __m256d ty = _mm256_mul_pd(dy, inv_len);
                const __m256d rx = _mm256_sub_pd(px, sx);
                const __m256d ry = _mm256_sub_pd(py, sy);
                const __m256d xi = _mm256_fmadd_pd(rx, tx, _mm256_mul_pd(ry, ty));
                const __m256d eta = _mm256_fnmadd_pd(rx, ty, _mm256_mul_pd(ry, tx));
                if (has_lin) {
                    __m256d g1x, g1y, g2x, g2y;
                    avx2_eval_vel_linear_global(
                        xi, avx2_clean_eta_pd(eta, len, tol), len, inv_len, tx, ty, g1x, g1y, g2x, g2y);
                    if (has_mlin) {
                        const __m256d ry_m = _mm256_add_pd(py, sy);
                        const __m256d xi_m = _mm256_fnmadd_pd(ry_m, ty, _mm256_mul_pd(rx, tx));
                        const __m256d eta_m = avx2_clean_eta_pd(
                            _mm256_fmadd_pd(ry_m, tx, _mm256_mul_pd(rx, ty)), len, tol);
                        __m256d h1x, h1y, h2x, h2y;
                        avx2_eval_vel_linear_global(
                            xi_m, eta_m, len, inv_len, tx, _mm256_sub_pd(zero, ty), h1x, h1y, h2x, h2y);
                        g1x = _mm256_fmadd_pd(mlin, h1x, g1x);
                        g1y = _mm256_fmadd_pd(mlin, h1y, g1y);
                        g2x = _mm256_fmadd_pd(mlin, h2x, g2x);
                        g2y = _mm256_fmadd_pd(mlin, h2y, g2y);
                    }
                    const __m256d s1 = _mm256_loadu_pd(strength_1 + j);
                    const __m256d s2 = _mm256_loadu_pd(strength_2 + j);
                    ux_v = _mm256_fmadd_pd(s2, g2x, _mm256_fmadd_pd(s1, g1x, ux_v));
                    uy_v = _mm256_fmadd_pd(s2, g2y, _mm256_fmadd_pd(s1, g1y, uy_v));
                }
                if (has_cst) {
                    const __m256d sc = _mm256_loadu_pd(const_strength + j);
                    const __m256d nz_mask = _mm256_cmp_pd(sc, zero, _CMP_NEQ_UQ);
                    if (_mm256_movemask_pd(nz_mask) != 0) {
                        __m256d gx, gy;
                        avx2_eval_vel_const_global(xi, eta, len, tx, ty, tol, gx, gy);
                        if (has_mcst) {
                            const __m256d ry_m = _mm256_add_pd(py, sy);
                            const __m256d xi_m = _mm256_fnmadd_pd(ry_m, ty, _mm256_mul_pd(rx, tx));
                            const __m256d eta_m = _mm256_fmadd_pd(ry_m, tx, _mm256_mul_pd(rx, ty));
                            __m256d hx, hy;
                            avx2_eval_vel_const_global(
                                xi_m, eta_m, len, tx, _mm256_sub_pd(zero, ty), tol, hx, hy);
                            gx = _mm256_fmadd_pd(mcst, hx, gx);
                            gy = _mm256_fmadd_pd(mcst, hy, gy);
                        }
                        gx = _mm256_and_pd(nz_mask, gx);
                        gy = _mm256_and_pd(nz_mask, gy);
                        ux_v = _mm256_fmadd_pd(sc, gx, ux_v);
                        uy_v = _mm256_fmadd_pd(sc, gy, uy_v);
                    }
                }
            }
            double ux = hsum4_ordered(ux_v);
            double uy = hsum4_ordered(uy_v);
            for (; j < n_s; ++j) {
                const Segment2DGeom<double> g = make_segment_2d_geom<double>(
                    seg_start[2 * j], seg_start[2 * j + 1], seg_end[2 * j], seg_end[2 * j + 1]);
                if (has_lin) {
                    double g1x = 0.0;
                    double g1y = 0.0;
                    double g2x = 0.0;
                    double g2y = 0.0;
                    eval_vel_linear_pair(px_s, py_s, g, mirror_y_linear_sign, g1x, g1y, g2x, g2y, clean_eta_tol);
                    ux += strength_1[j] * g1x + strength_2[j] * g2x;
                    uy += strength_1[j] * g1y + strength_2[j] * g2y;
                }
                if (has_cst) {
                    const double sc = const_strength[j];
                    if (sc != 0.0) {
                        double gx = 0.0;
                        double gy = 0.0;
                        eval_vel_const_pair(px_s, py_s, g, mirror_y_const_sign, clean_eta_tol, gx, gy);
                        ux += sc * gx;
                        uy += sc * gy;
                    }
                }
            }
            out[2 * i] = ux;
            out[2 * i + 1] = uy;
        }
        return;
    }

    const Segment2DSoA& s = precompute_segments_2d_vel_soa(seg_start, seg_end, n_s);
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(n_t) * static_cast<std::int64_t>(n_s);
    const int nt = (!tenuon::core::get_force_parallel() && total_pairs < 4096) ? 1 : num_threads;

    tenuon::core::parallel_for(
        n_t,
        nt,
        [&](tenuon::core::Index i) {
            const double px_s = targets[2 * i];
            const double py_s = targets[2 * i + 1];
            const __m256d px = _mm256_set1_pd(px_s);
            const __m256d py = _mm256_set1_pd(py_s);
            __m256d ux_v = zero;
            __m256d uy_v = zero;
            tenuon::core::Index j = 0;
            for (; j + 4 <= n_s; j += 4) {
                const __m256d sx = _mm256_loadu_pd(s.sx.data() + j);
                const __m256d sy = _mm256_loadu_pd(s.sy.data() + j);
                const __m256d len = _mm256_loadu_pd(s.len.data() + j);
                const __m256d inv_len = _mm256_loadu_pd(s.inv_len.data() + j);
                const __m256d tx = _mm256_loadu_pd(s.tx.data() + j);
                const __m256d ty = _mm256_loadu_pd(s.ty.data() + j);
                const __m256d rx = _mm256_sub_pd(px, sx);
                const __m256d ry = _mm256_sub_pd(py, sy);
                const __m256d xi = _mm256_fmadd_pd(rx, tx, _mm256_mul_pd(ry, ty));
                const __m256d eta = _mm256_fnmadd_pd(rx, ty, _mm256_mul_pd(ry, tx));
                if (has_lin) {
                    __m256d g1x, g1y, g2x, g2y;
                    avx2_eval_vel_linear_global(
                        xi, avx2_clean_eta_pd(eta, len, tol), len, inv_len, tx, ty, g1x, g1y, g2x, g2y);
                    if (has_mlin) {
                        const __m256d ry_m = _mm256_add_pd(py, sy);
                        const __m256d xi_m = _mm256_fnmadd_pd(ry_m, ty, _mm256_mul_pd(rx, tx));
                        const __m256d eta_m = avx2_clean_eta_pd(
                            _mm256_fmadd_pd(ry_m, tx, _mm256_mul_pd(rx, ty)), len, tol);
                        __m256d h1x, h1y, h2x, h2y;
                        avx2_eval_vel_linear_global(
                            xi_m, eta_m, len, inv_len, tx, _mm256_sub_pd(zero, ty), h1x, h1y, h2x, h2y);
                        g1x = _mm256_fmadd_pd(mlin, h1x, g1x);
                        g1y = _mm256_fmadd_pd(mlin, h1y, g1y);
                        g2x = _mm256_fmadd_pd(mlin, h2x, g2x);
                        g2y = _mm256_fmadd_pd(mlin, h2y, g2y);
                    }
                    const __m256d s1 = _mm256_loadu_pd(strength_1 + j);
                    const __m256d s2 = _mm256_loadu_pd(strength_2 + j);
                    ux_v = _mm256_fmadd_pd(s2, g2x, _mm256_fmadd_pd(s1, g1x, ux_v));
                    uy_v = _mm256_fmadd_pd(s2, g2y, _mm256_fmadd_pd(s1, g1y, uy_v));
                }
                if (has_cst) {
                    const __m256d sc = _mm256_loadu_pd(const_strength + j);
                    const __m256d nz_mask = _mm256_cmp_pd(sc, zero, _CMP_NEQ_UQ);
                    if (_mm256_movemask_pd(nz_mask) != 0) {
                        __m256d gx, gy;
                        avx2_eval_vel_const_global(xi, eta, len, tx, ty, tol, gx, gy);
                        if (has_mcst) {
                            const __m256d ry_m = _mm256_add_pd(py, sy);
                            const __m256d xi_m = _mm256_fnmadd_pd(ry_m, ty, _mm256_mul_pd(rx, tx));
                            const __m256d eta_m = _mm256_fmadd_pd(ry_m, tx, _mm256_mul_pd(rx, ty));
                            __m256d hx, hy;
                            avx2_eval_vel_const_global(
                                xi_m, eta_m, len, tx, _mm256_sub_pd(zero, ty), tol, hx, hy);
                            gx = _mm256_fmadd_pd(mcst, hx, gx);
                            gy = _mm256_fmadd_pd(mcst, hy, gy);
                        }
                        gx = _mm256_and_pd(nz_mask, gx);
                        gy = _mm256_and_pd(nz_mask, gy);
                        ux_v = _mm256_fmadd_pd(sc, gx, ux_v);
                        uy_v = _mm256_fmadd_pd(sc, gy, uy_v);
                    }
                }
            }
            double ux = hsum4_ordered(ux_v);
            double uy = hsum4_ordered(uy_v);
            for (; j < n_s; ++j) {
                const Segment2DGeom<double> g{
                    s.sx[j], s.sy[j], s.len[j], s.inv_len[j], s.tx[j], s.ty[j], 0.0};
                if (has_lin) {
                    double g1x = 0.0;
                    double g1y = 0.0;
                    double g2x = 0.0;
                    double g2y = 0.0;
                    eval_vel_linear_pair(px_s, py_s, g, mirror_y_linear_sign, g1x, g1y, g2x, g2y, clean_eta_tol);
                    ux += strength_1[j] * g1x + strength_2[j] * g2x;
                    uy += strength_1[j] * g1y + strength_2[j] * g2y;
                }
                if (has_cst) {
                    const double sc = const_strength[j];
                    if (sc != 0.0) {
                        double gx = 0.0;
                        double gy = 0.0;
                        eval_vel_const_pair(px_s, py_s, g, mirror_y_const_sign, clean_eta_tol, gx, gy);
                        ux += sc * gx;
                        uy += sc * gy;
                    }
                }
            }
            out[2 * i] = ux;
            out[2 * i + 1] = uy;
        },
        tenuon::core::CpuSchedule::Static);
}

#else

void laplace_2d_segment_stream_linear_cpu_avx2(
    const double* targets,
    tenuon::core::Index n_t,
    const double* seg_start,
    const double* seg_end,
    tenuon::core::Index n_s,
    double mirror_y_sign,
    double clean_eta_tol,
    double* out_1,
    double* out_2,
    int num_threads) {
    laplace_2d_segment_stream_linear_cpu<double>(
        targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out_1, out_2, num_threads);
}

void laplace_2d_segment_stream_const_cpu_avx2(
    const double* targets,
    tenuon::core::Index n_t,
    const double* seg_start,
    const double* seg_end,
    tenuon::core::Index n_s,
    StreamBranch2D branch,
    bool include_theta,
    double mirror_y_sign,
    double clean_eta_tol,
    double* out,
    int num_threads) {
    laplace_2d_segment_stream_const_cpu<double>(
        targets, n_t, seg_start, seg_end, n_s, branch, include_theta, mirror_y_sign, clean_eta_tol, out, num_threads);
}

void laplace_2d_segment_velocity_linear_cpu_avx2(
    const double* targets,
    tenuon::core::Index n_t,
    const double* seg_start,
    const double* seg_end,
    tenuon::core::Index n_s,
    double mirror_y_sign,
    double* out_1,
    double* out_2,
    int num_threads,
    double clean_eta_tol) {
    laplace_2d_segment_velocity_linear_cpu<double>(
        targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, out_1, out_2, num_threads, clean_eta_tol);
}

void laplace_2d_segment_velocity_const_cpu_avx2(
    const double* targets,
    tenuon::core::Index n_t,
    const double* seg_start,
    const double* seg_end,
    tenuon::core::Index n_s,
    double mirror_y_sign,
    double clean_eta_tol,
    double* out,
    int num_threads) {
    laplace_2d_segment_velocity_const_cpu<double>(
        targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out, num_threads);
}

void laplace_2d_segment_velocity_eval_cpu_avx2(
    const double* targets,
    tenuon::core::Index n_t,
    const double* seg_start,
    const double* seg_end,
    tenuon::core::Index n_s,
    const double* strength_1,
    const double* strength_2,
    const double* const_strength,
    double mirror_y_linear_sign,
    double mirror_y_const_sign,
    double clean_eta_tol,
    double* out,
    int num_threads) {
    laplace_2d_segment_velocity_eval_cpu<double>(
        targets, n_t, seg_start, seg_end, n_s, strength_1, strength_2, const_strength,
        mirror_y_linear_sign, mirror_y_const_sign, clean_eta_tol, out, num_threads);
}

#endif

}  // namespace tenuon::ops::detail
