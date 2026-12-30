// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/laplace_2d_avx512.hpp"
#include "tenuon/ops/laplace_2d_avx2.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

#ifndef TENUON_HAVE_AVX512_DISPATCH
#define TENUON_HAVE_AVX512_DISPATCH 0
#endif

#if TENUON_HAVE_AVX512_DISPATCH
#include <immintrin.h>

#include "tenuon/ops/simd_math_avx512.hpp"
#endif

namespace tenuon::ops::detail {

#if TENUON_HAVE_AVX512_DISPATCH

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

inline void deinterleave_xy_8(
    const double* ptr, __m512d& x_out, __m512d& y_out) noexcept {
    // ptr holds 8 interleaved (x, y) pairs.
    const __m512d a = _mm512_loadu_pd(ptr);
    const __m512d b = _mm512_loadu_pd(ptr + 8);
    const __m512i idx_x = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_y = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    x_out = _mm512_permutex2var_pd(a, idx_x, b);
    y_out = _mm512_permutex2var_pd(a, idx_y, b);
}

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
    const __m512d one = _mm512_set1_pd(1.0);
    std::size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        __m512d x0, y0, x1, y1;
        deinterleave_xy_8(seg_start + 2 * j, x0, y0);
        deinterleave_xy_8(seg_end + 2 * j, x1, y1);
        const __m512d dx = _mm512_sub_pd(x1, x0);
        const __m512d dy = _mm512_sub_pd(y1, y0);
        const __m512d l = _mm512_sqrt_pd(_mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
        const __m512d inv_l = _mm512_div_pd(one, l);
        _mm512_storeu_pd(s.sx.data() + j, x0);
        _mm512_storeu_pd(s.sy.data() + j, y0);
        _mm512_storeu_pd(s.len.data() + j, l);
        _mm512_storeu_pd(s.inv_len.data() + j, inv_l);
        _mm512_storeu_pd(s.tx.data() + j, _mm512_mul_pd(dx, inv_l));
        _mm512_storeu_pd(s.ty.data() + j, _mm512_mul_pd(dy, inv_l));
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

inline __m512d avx512_abs_pd(__m512d x) noexcept {
    return _mm512_andnot_pd(_mm512_set1_pd(-0.0), x);
}

// Far-field series helpers. See the far-field notes in laplace_2d.cuh.
inline void avx512_far_wq(
    __m512d xc, __m512d eta, __m512d rmid2, __m512d len,
    __m512d& wr, __m512d& wi, __m512d& qr, __m512d& qi) noexcept {
    const __m512d s = _mm512_div_pd(_mm512_mul_pd(_mm512_set1_pd(0.5), len), rmid2);
    wr = _mm512_mul_pd(s, xc);
    wi = _mm512_sub_pd(_mm512_setzero_pd(), _mm512_mul_pd(s, eta));
    qr = _mm512_fmsub_pd(wr, wr, _mm512_mul_pd(wi, wi));
    qi = _mm512_mul_pd(_mm512_set1_pd(2.0), _mm512_mul_pd(wr, wi));
}

// Complex Horner step: (ar + i ai) = c + (ar + i ai) (qr + i qi).
inline void avx512_far_horner_step(
    double c, __m512d qr, __m512d qi, __m512d& ar, __m512d& ai) noexcept {
    const __m512d tr = _mm512_fmsub_pd(ar, qr, _mm512_mul_pd(ai, qi));
    ai = _mm512_fmadd_pd(ar, qi, _mm512_mul_pd(ai, qr));
    ar = _mm512_add_pd(_mm512_set1_pd(c), tr);
}

inline __m512d avx512_clean_eta_pd(__m512d eta, __m512d len, __m512d tol) noexcept {
    const __mmask8 mask =
        _mm512_cmp_pd_mask(avx512_abs_pd(eta), _mm512_mul_pd(tol, len), _CMP_LE_OQ);
    return _mm512_maskz_mov_pd(static_cast<__mmask8>(~mask), eta);
}

inline __m512d avx512_stream_f0_pd(__m512d t, __m512d eta) noexcept {
    const __m512d tiny = _mm512_set1_pd(1.0e-300);
    const __m512d two = _mm512_set1_pd(2.0);
    const __m512d d2 = _mm512_fmadd_pd(t, t, _mm512_mul_pd(eta, eta));
    const __m512d safe = _mm512_max_pd(d2, tiny);
    const __m512d log_safe = avx512_log_pd(safe);
    const __m512d base = _mm512_fmsub_pd(t, log_safe, _mm512_mul_pd(two, t));
    const __mmask8 small = _mm512_cmp_pd_mask(avx512_abs_pd(eta), tiny, _CMP_LT_OQ);
    if (small == 0xFFU) {
        return base;
    }
    const __m512d seta = _mm512_mask_blend_pd(small, eta, _mm512_set1_pd(1.0));
    // Use atan2(t * sign(eta), |eta|) == atan(t / eta) for all nonzero eta.
    const __m512d sign_mask = _mm512_set1_pd(-0.0);
    const __m512d sign_e = _mm512_and_pd(seta, sign_mask);
    const __m512d ang_at = avx512_atan2_pd(_mm512_xor_pd(t, sign_e), avx512_abs_pd(seta));
    const __m512d ang = _mm512_maskz_mov_pd(
        static_cast<__mmask8>(~small), _mm512_mul_pd(_mm512_mul_pd(two, eta), ang_at));
    return _mm512_add_pd(base, ang);
}

inline __m512d avx512_stream_f1_pd(__m512d t, __m512d eta) noexcept {
    const __m512d tiny = _mm512_set1_pd(1.0e-300);
    const __m512d half = _mm512_set1_pd(0.5);
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d d2 = _mm512_fmadd_pd(t, t, _mm512_mul_pd(eta, eta));
    const __m512d safe = _mm512_max_pd(d2, tiny);
    return _mm512_mul_pd(_mm512_mul_pd(half, d2), _mm512_sub_pd(avx512_log_pd(safe), one));
}

inline void avx512_eval_stream_linear_local(
    __m512d xi, __m512d eta, __m512d len, __m512d inv_len,
    __m512d& psi1, __m512d& psi2) noexcept {
    const __m512d half = _mm512_set1_pd(0.5);
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d two = _mm512_set1_pd(2.0);
    const __m512d four = _mm512_set1_pd(4.0);
    const __m512d quarter = _mm512_set1_pd(0.25);
    const __m512d tiny = _mm512_set1_pd(1.0e-300);
    const __m512d k = _mm512_set1_pd(laplace2d_inv_4pi<double>());

    const __m512d xc = _mm512_fnmadd_pd(half, len, xi);
    const __m512d rmid2 = _mm512_fmadd_pd(xc, xc, _mm512_mul_pd(eta, eta));
    const __mmask8 far_mask =
        _mm512_cmp_pd_mask(rmid2, _mm512_mul_pd(four, _mm512_mul_pd(len, len)), _CMP_GT_OQ);

    const __mmask8 series_mask = _mm512_cmp_pd_mask(
        rmid2, _mm512_mul_pd(_mm512_set1_pd(laplace2d_far_radius2<double>()), _mm512_mul_pd(len, len)),
        _CMP_GT_OQ);
    __m512d s_psi1 = _mm512_setzero_pd();
    __m512d s_psi2 = _mm512_setzero_pd();
    if (series_mask != 0U) {
        constexpr int nt = laplace2d_far_terms<double>();
        __m512d wr, wi, qr, qi;
        avx512_far_wq(xc, eta, rmid2, len, wr, wi, qr, qi);
        __m512d cr = _mm512_set1_pd(laplace2d_far_coef_t<double>(nt - 1));
        __m512d ci = _mm512_setzero_pd();
        for (int j = nt - 2; j >= 0; --j) {
            avx512_far_horner_step(laplace2d_far_coef_t<double>(j), qr, qi, cr, ci);
        }
        __m512d ur = _mm512_set1_pd(laplace2d_far_coef_u<double>(nt));
        __m512d ui = _mm512_setzero_pd();
        for (int j = nt - 1; j >= 0; --j) {
            avx512_far_horner_step(laplace2d_far_coef_u<double>(j), qr, qi, ur, ui);
        }
        const __m512d t_re = _mm512_fmsub_pd(cr, qr, _mm512_mul_pd(ci, qi));
        const __m512d p0 = _mm512_mul_pd(len, _mm512_fnmadd_pd(two, t_re, avx512_log_pd(rmid2)));
        const __m512d p1l = _mm512_mul_pd(
            _mm512_sub_pd(_mm512_setzero_pd(), len), _mm512_fmsub_pd(wr, ur, _mm512_mul_pd(wi, ui)));
        const __m512d p0h = _mm512_mul_pd(half, p0);
        s_psi1 = _mm512_mul_pd(k, _mm512_sub_pd(p0h, p1l));
        s_psi2 = _mm512_mul_pd(k, _mm512_add_pd(p0h, p1l));
        if (series_mask == 0xFFU) {
            psi1 = s_psi1;
            psi2 = s_psi2;
            return;
        }
    }

    __m512d f_psi1 = _mm512_setzero_pd();
    __m512d f_psi2 = _mm512_setzero_pd();
    if ((far_mask & static_cast<__mmask8>(~series_mask)) != 0U) {
        const __m512d b = _mm512_sub_pd(xi, len);
        const __m512d rb2 = _mm512_max_pd(_mm512_fmadd_pd(b, b, _mm512_mul_pd(eta, eta)), tiny);
        const __m512d ra2 = _mm512_max_pd(_mm512_fmadd_pd(xi, xi, _mm512_mul_pd(eta, eta)), tiny);
        const __m512d arg_raw = _mm512_div_pd(_mm512_mul_pd(_mm512_mul_pd(two, xc), len), rb2);
        const __mmask8 arg_ok = _mm512_cmp_pd_mask(arg_raw, _mm512_set1_pd(-1.0), _CMP_GT_OQ);
        const __m512d lam = avx512_log1p_pd(_mm512_maskz_mov_pd(arg_ok, arg_raw));
        const __m512d i0 = avx512_atan2_pd(
            _mm512_mul_pd(eta, len), _mm512_fmadd_pd(eta, eta, _mm512_mul_pd(xi, b)));
        const __m512d log_sum = _mm512_add_pd(avx512_log_pd(ra2), avx512_log_pd(rb2));
        const __m512d p0 = _mm512_fmadd_pd(
            _mm512_mul_pd(two, eta), i0,
            _mm512_fnmadd_pd(
                two, len,
                _mm512_fmadd_pd(xc, lam, _mm512_mul_pd(_mm512_mul_pd(half, len), log_sum))));
        const __m512d xc2 = _mm512_mul_pd(xc, xc);
        const __m512d l2 = _mm512_mul_pd(len, len);
        const __m512d e2 = _mm512_mul_pd(eta, eta);
        const __m512d coeff = _mm512_sub_pd(_mm512_fnmadd_pd(quarter, l2, xc2), e2);
        const __m512d p1 = _mm512_fmadd_pd(
            _mm512_mul_pd(_mm512_mul_pd(two, xc), eta), i0,
            _mm512_fnmadd_pd(xc, len, _mm512_mul_pd(_mm512_mul_pd(half, lam), coeff)));
        const __m512d p0h = _mm512_mul_pd(half, p0);
        const __m512d p1l = _mm512_mul_pd(p1, inv_len);
        f_psi1 = _mm512_mask_blend_pd(series_mask, _mm512_mul_pd(k, _mm512_sub_pd(p0h, p1l)), s_psi1);
        f_psi2 = _mm512_mask_blend_pd(series_mask, _mm512_mul_pd(k, _mm512_add_pd(p0h, p1l)), s_psi2);
        if (far_mask == 0xFFU) {
            psi1 = f_psi1;
            psi2 = f_psi2;
            return;
        }
    } else {
        f_psi1 = s_psi1;
        f_psi2 = s_psi2;
    }

    const __m512d b = _mm512_sub_pd(xi, len);
    const __m512d i0 = _mm512_sub_pd(avx512_stream_f0_pd(xi, eta), avx512_stream_f0_pd(b, eta));
    const __m512d df1 = _mm512_sub_pd(avx512_stream_f1_pd(xi, eta), avx512_stream_f1_pd(b, eta));
    const __m512d t_rel = _mm512_mul_pd(xi, inv_len);
    const __m512d df1l = _mm512_mul_pd(df1, inv_len);
    const __m512d n_psi1 = _mm512_mul_pd(k, _mm512_fmadd_pd(_mm512_sub_pd(one, t_rel), i0, df1l));
    const __m512d n_psi2 = _mm512_mul_pd(k, _mm512_fmsub_pd(t_rel, i0, df1l));

    if (far_mask == 0U) {
        psi1 = n_psi1;
        psi2 = n_psi2;
    } else {
        psi1 = _mm512_mask_blend_pd(far_mask, n_psi1, f_psi1);
        psi2 = _mm512_mask_blend_pd(far_mask, n_psi2, f_psi2);
    }
}

inline __m512d avx512_eval_stream_const_standard(__m512d xi, __m512d eta, __m512d len) noexcept {
    const __m512d half = _mm512_set1_pd(0.5);
    const __m512d two = _mm512_set1_pd(2.0);
    const __m512d four = _mm512_set1_pd(4.0);
    const __m512d tiny = _mm512_set1_pd(1.0e-300);

    const __m512d t2 = _mm512_sub_pd(xi, len);
    const __m512d pa = avx512_atan2_pd(eta, xi);
    const __m512d pb = avx512_atan2_pd(eta, t2);
    const __m512d xc = _mm512_fnmadd_pd(half, len, xi);
    const __m512d rmid2 = _mm512_fmadd_pd(xc, xc, _mm512_mul_pd(eta, eta));
    const __mmask8 far_mask =
        _mm512_cmp_pd_mask(rmid2, _mm512_mul_pd(four, _mm512_mul_pd(len, len)), _CMP_GT_OQ);

    __m512d f_val = _mm512_setzero_pd();
    if (far_mask != 0U) {
        const __m512d rb2 = _mm512_max_pd(_mm512_fmadd_pd(t2, t2, _mm512_mul_pd(eta, eta)), tiny);
        const __m512d arg_raw = _mm512_div_pd(_mm512_mul_pd(_mm512_mul_pd(two, xc), len), rb2);
        const __mmask8 arg_ok = _mm512_cmp_pd_mask(arg_raw, _mm512_set1_pd(-1.0), _CMP_GT_OQ);
        const __m512d lam = avx512_log1p_pd(_mm512_maskz_mov_pd(arg_ok, arg_raw));
        const __m512d i0 = avx512_atan2_pd(
            _mm512_mul_pd(eta, len), _mm512_fmadd_pd(eta, eta, _mm512_mul_pd(xi, t2)));
        f_val = _mm512_fmadd_pd(
            _mm512_mul_pd(half, eta), lam,
            _mm512_fnmadd_pd(
                xc, i0, _mm512_mul_pd(_mm512_mul_pd(half, len), _mm512_add_pd(pa, pb))));
        if (far_mask == 0xFFU) {
            return f_val;
        }
    }

    const __m512d r1 = _mm512_max_pd(_mm512_fmadd_pd(xi, xi, _mm512_mul_pd(eta, eta)), tiny);
    const __m512d r2 = _mm512_max_pd(_mm512_fmadd_pd(t2, t2, _mm512_mul_pd(eta, eta)), tiny);
    const __m512d e_half = _mm512_mul_pd(half, eta);
    const __m512d n1 = _mm512_fmadd_pd(xi, pa, _mm512_mul_pd(e_half, avx512_log_pd(r1)));
    const __m512d n2 = _mm512_fmadd_pd(t2, pb, _mm512_mul_pd(e_half, avx512_log_pd(r2)));
    const __m512d n_val = _mm512_sub_pd(n1, n2);
    if (far_mask == 0U) {
        return n_val;
    }
    return _mm512_mask_blend_pd(far_mask, n_val, f_val);
}

inline __m512d avx512_eval_stream_const_branch(
    __m512d px,
    __m512d py,
    __m512d sx,
    __m512d sy,
    __m512d len,
    __m512d tx,
    __m512d ty,
    __m512d theta,
    StreamBranch2D branch,
    bool include_theta,
    __m512d tol) noexcept {
    const __m512d zero = _mm512_setzero_pd();
    const __m512d inv_2pi = _mm512_set1_pd(laplace2d_inv_2pi<double>());
    const __m512d two_pi = _mm512_set1_pd(laplace2d_two_pi<double>());
    const __m512d rx = _mm512_sub_pd(px, sx);
    const __m512d ry = _mm512_sub_pd(py, sy);
    const __m512d xi = _mm512_fmadd_pd(rx, tx, _mm512_mul_pd(ry, ty));
    const __m512d eta_raw = _mm512_fnmadd_pd(rx, ty, _mm512_mul_pd(ry, tx));

    if (branch == StreamBranch2D::GlobalNegY) {
        const __mmask8 at_start =
            _mm512_cmp_pd_mask(rx, zero, _CMP_EQ_OQ) & _mm512_cmp_pd_mask(ry, zero, _CMP_EQ_OQ);
        const __m512d xi_s = _mm512_mask_blend_pd(at_start, xi, zero);
        const __m512d eta_s = _mm512_mask_blend_pd(at_start, eta_raw, zero);
        const __m512d val = avx512_eval_stream_const_standard(xi_s, eta_s, len);
        const __m512d phi_g = avx512_atan2_pd(ry, rx);
        const __m512d phi_l = avx512_atan2_pd(eta_raw, xi);
        const __m512d diff = _mm512_sub_pd(_mm512_sub_pd(phi_g, phi_l), theta);
        const __m512d x = _mm512_mul_pd(diff, inv_2pi);
        // Round half away from zero to match std::round.
        const __m512d rne = _mm512_roundscale_pd(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __mmask8 eq_half = _mm512_cmp_pd_mask(
            avx512_abs_pd(_mm512_sub_pd(x, rne)), _mm512_set1_pd(0.5), _CMP_EQ_OQ);
        const __mmask8 toward_zero = _mm512_cmp_pd_mask(avx512_abs_pd(rne), avx512_abs_pd(x), _CMP_LT_OQ);
        const __m512d step = _mm512_or_pd(
            _mm512_set1_pd(1.0), _mm512_and_pd(x, _mm512_set1_pd(-0.0)));
        const __m512d k_raw = _mm512_mask_add_pd(rne, eq_half & toward_zero, rne, step);
        const __m512d k = _mm512_mask_blend_pd(at_start, k_raw, zero);
        const __m512d th_eff = _mm512_fmadd_pd(two_pi, k, theta);
        return _mm512_mul_pd(_mm512_fmadd_pd(th_eff, len, val), inv_2pi);
    }

    const __m512d eta = avx512_clean_eta_pd(eta_raw, len, tol);
    const __m512d val = avx512_eval_stream_const_standard(xi, eta, len);
    const __mmask8 neg_eta = _mm512_cmp_pd_mask(eta, zero, _CMP_LT_OQ);
    __m512d corr_val = len;
    if (branch == StreamBranch2D::NegNormal) {
        const __m512d x_cl = _mm512_min_pd(_mm512_max_pd(xi, zero), len);
        corr_val = _mm512_sub_pd(len, x_cl);
    }
    const __m512d corr = _mm512_maskz_mov_pd(neg_eta, corr_val);
    __m512d res = _mm512_fmadd_pd(val, inv_2pi, corr);
    if (include_theta) {
        res = _mm512_fmadd_pd(_mm512_mul_pd(theta, len), inv_2pi, res);
    }
    return res;
}

inline void avx512_eval_vel_linear_global(
    __m512d xi,
    __m512d eta,
    __m512d len,
    __m512d inv_len,
    __m512d tx,
    __m512d ty,
    __m512d& g1x,
    __m512d& g1y,
    __m512d& g2x,
    __m512d& g2y) noexcept {
    const __m512d half = _mm512_set1_pd(0.5);
    const __m512d k = _mm512_set1_pd(laplace2d_inv_2pi<double>());
    const __m512d nk = _mm512_set1_pd(-laplace2d_inv_2pi<double>());
    const __m512d e2 = _mm512_mul_pd(eta, eta);
    const __m512d xc = _mm512_fnmadd_pd(half, len, xi);
    const __m512d rmid2 = _mm512_fmadd_pd(xc, xc, e2);
    const __mmask8 series_mask = _mm512_cmp_pd_mask(
        rmid2, _mm512_mul_pd(_mm512_set1_pd(laplace2d_far_radius2<double>()), _mm512_mul_pd(len, len)),
        _CMP_GT_OQ);
    __m512d s_u1 = _mm512_setzero_pd();
    __m512d s_u2 = _mm512_setzero_pd();
    __m512d s_v1 = _mm512_setzero_pd();
    __m512d s_v2 = _mm512_setzero_pd();
    if (series_mask != 0U) {
        constexpr int nt = laplace2d_far_terms<double>();
        __m512d wr, wi, qr, qi;
        avx512_far_wq(xc, eta, rmid2, len, wr, wi, qr, qi);
        __m512d br = _mm512_set1_pd(laplace2d_far_coef_s<double>(nt - 1));
        __m512d bi = _mm512_setzero_pd();
        for (int j = nt - 2; j >= 0; --j) {
            avx512_far_horner_step(laplace2d_far_coef_s<double>(j), qr, qi, br, bi);
        }
        const __m512d sr = _mm512_fmsub_pd(br, qr, _mm512_mul_pd(bi, qi));
        const __m512d si = _mm512_fmadd_pd(br, qi, _mm512_mul_pd(bi, qr));
        const __m512d one_sr = _mm512_add_pd(_mm512_set1_pd(1.0), sr);
        const __m512d i0h = _mm512_sub_pd(
            _mm512_setzero_pd(), _mm512_fmadd_pd(wr, si, _mm512_mul_pd(wi, one_sr)));
        const __m512d j0h = _mm512_fmsub_pd(wr, one_sr, _mm512_mul_pd(wi, si));
        s_u1 = _mm512_mul_pd(k, _mm512_add_pd(i0h, si));
        s_u2 = _mm512_mul_pd(k, _mm512_sub_pd(i0h, si));
        s_v1 = _mm512_mul_pd(nk, _mm512_sub_pd(j0h, sr));
        s_v2 = _mm512_mul_pd(nk, _mm512_add_pd(j0h, sr));
    }
    __m512d u1 = s_u1;
    __m512d u2 = s_u2;
    __m512d v1 = s_v1;
    __m512d v2 = s_v2;
    if (series_mask != 0xFFU) {
        const __m512d t2 = _mm512_sub_pd(xi, len);
        const __m512d r1 = _mm512_fmadd_pd(xi, xi, e2);
        const __m512d r2 = _mm512_fmadd_pd(t2, t2, e2);
        const __m512d i0 = _mm512_sub_pd(avx512_atan2_pd(eta, t2), avx512_atan2_pd(eta, xi));
        const __m512d j0 = _mm512_mul_pd(half, avx512_log_pd(_mm512_div_pd(r1, r2)));
        const __m512d i1 = _mm512_fnmadd_pd(eta, j0, _mm512_mul_pd(xi, i0));
        const __m512d j1 = _mm512_fmadd_pd(eta, i0, _mm512_fmsub_pd(xi, j0, len));
        const __m512d i1l = _mm512_mul_pd(i1, inv_len);
        const __m512d j1l = _mm512_mul_pd(j1, inv_len);
        u1 = _mm512_mask_blend_pd(series_mask, _mm512_mul_pd(k, _mm512_sub_pd(i0, i1l)), s_u1);
        u2 = _mm512_mask_blend_pd(series_mask, _mm512_mul_pd(k, i1l), s_u2);
        v1 = _mm512_mask_blend_pd(series_mask, _mm512_mul_pd(k, _mm512_sub_pd(j1l, j0)), s_v1);
        v2 = _mm512_mask_blend_pd(series_mask, _mm512_mul_pd(nk, j1l), s_v2);
    }
    g1x = _mm512_fnmadd_pd(v1, ty, _mm512_mul_pd(u1, tx));
    g1y = _mm512_fmadd_pd(v1, tx, _mm512_mul_pd(u1, ty));
    g2x = _mm512_fnmadd_pd(v2, ty, _mm512_mul_pd(u2, tx));
    g2y = _mm512_fmadd_pd(v2, tx, _mm512_mul_pd(u2, ty));
}

inline void avx512_eval_vel_const_global(
    __m512d xi,
    __m512d eta_raw,
    __m512d len,
    __m512d tx,
    __m512d ty,
    __m512d tol,
    __m512d& gx,
    __m512d& gy) noexcept {
    const __m512d inv_4pi = _mm512_set1_pd(laplace2d_inv_4pi<double>());
    const __m512d inv_2pi = _mm512_set1_pd(laplace2d_inv_2pi<double>());
    const __m512d eta = avx512_clean_eta_pd(eta_raw, len, tol);
    const __m512d half = _mm512_set1_pd(0.5);
    const __m512d e2 = _mm512_mul_pd(eta, eta);
    const __m512d xc = _mm512_fnmadd_pd(half, len, xi);
    const __m512d rmid2 = _mm512_fmadd_pd(xc, xc, e2);
    const __mmask8 series_mask = _mm512_cmp_pd_mask(
        rmid2, _mm512_mul_pd(_mm512_set1_pd(laplace2d_far_radius2<double>()), _mm512_mul_pd(len, len)),
        _CMP_GT_OQ);
    __m512d s_u = _mm512_setzero_pd();
    __m512d s_v = _mm512_setzero_pd();
    if (series_mask != 0U) {
        constexpr int nt = laplace2d_far_terms<double>();
        __m512d wr, wi, qr, qi;
        avx512_far_wq(xc, eta, rmid2, len, wr, wi, qr, qi);
        __m512d br = _mm512_set1_pd(laplace2d_far_coef_s<double>(nt - 1));
        __m512d bi = _mm512_setzero_pd();
        for (int j = nt - 2; j >= 0; --j) {
            avx512_far_horner_step(laplace2d_far_coef_s<double>(j), qr, qi, br, bi);
        }
        const __m512d sr = _mm512_fmsub_pd(br, qr, _mm512_mul_pd(bi, qi));
        const __m512d si = _mm512_fmadd_pd(br, qi, _mm512_mul_pd(bi, qr));
        const __m512d one_sr = _mm512_add_pd(_mm512_set1_pd(1.0), sr);
        const __m512d i0h = _mm512_sub_pd(
            _mm512_setzero_pd(), _mm512_fmadd_pd(wr, si, _mm512_mul_pd(wi, one_sr)));
        const __m512d j0h = _mm512_fmsub_pd(wr, one_sr, _mm512_mul_pd(wi, si));
        const __m512d inv_pi = _mm512_set1_pd(2.0 * laplace2d_inv_2pi<double>());
        s_u = _mm512_mul_pd(j0h, inv_pi);
        s_v = _mm512_mul_pd(i0h, inv_pi);
    }
    __m512d u = s_u;
    __m512d v = s_v;
    if (series_mask != 0xFFU) {
        const __m512d t2 = _mm512_sub_pd(xi, len);
        const __m512d r1 = _mm512_fmadd_pd(xi, xi, e2);
        const __m512d r2 = _mm512_fmadd_pd(t2, t2, e2);
        const __m512d u_near = _mm512_mul_pd(avx512_log_pd(_mm512_div_pd(r1, r2)), inv_4pi);
        const __m512d v_near = _mm512_mul_pd(
            _mm512_sub_pd(avx512_atan2_pd(eta, t2), avx512_atan2_pd(eta, xi)), inv_2pi);
        u = _mm512_mask_blend_pd(series_mask, u_near, s_u);
        v = _mm512_mask_blend_pd(series_mask, v_near, s_v);
    }
    gx = _mm512_fnmadd_pd(v, ty, _mm512_mul_pd(u, tx));
    gy = _mm512_fmadd_pd(v, tx, _mm512_mul_pd(u, ty));
}

inline double hsum8_ordered(__m512d v) noexcept {
    alignas(64) double tmp[8];
    _mm512_store_pd(tmp, v);
    return (((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) +
            ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7])));
}

}  // namespace

void laplace_2d_segment_stream_linear_cpu_avx512(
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
    if (n_s < 8) {
        laplace_2d_segment_stream_linear_cpu_avx2(
            targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out_1, out_2, num_threads);
        return;
    }
    const Segment2DSoA s = precompute_segments_2d_soa(seg_start, seg_end, n_s);
    const bool has_mirror = (mirror_y_sign != 0.0);
    const __m512d msign = _mm512_set1_pd(mirror_y_sign);
    const __m512d tol = _mm512_set1_pd(clean_eta_tol);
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
            const __m512d px = _mm512_set1_pd(px_s);
            const __m512d py = _mm512_set1_pd(py_s);
            double* r1 = out_1 + ii * ns;
            double* r2 = out_2 + ii * ns;
            tenuon::core::Index j = 0;
            for (; j + 8 <= n_s; j += 8) {
                const __m512d sx = _mm512_loadu_pd(s.sx.data() + j);
                const __m512d sy = _mm512_loadu_pd(s.sy.data() + j);
                const __m512d len = _mm512_loadu_pd(s.len.data() + j);
                const __m512d inv_len = _mm512_loadu_pd(s.inv_len.data() + j);
                const __m512d tx = _mm512_loadu_pd(s.tx.data() + j);
                const __m512d ty = _mm512_loadu_pd(s.ty.data() + j);
                const __m512d rx = _mm512_sub_pd(px, sx);
                const __m512d ry = _mm512_sub_pd(py, sy);
                const __m512d xi = _mm512_fmadd_pd(rx, tx, _mm512_mul_pd(ry, ty));
                const __m512d eta = avx512_clean_eta_pd(
                    _mm512_fnmadd_pd(rx, ty, _mm512_mul_pd(ry, tx)), len, tol);
                __m512d p1, p2;
                avx512_eval_stream_linear_local(xi, eta, len, inv_len, p1, p2);
                if (has_mirror) {
                    const __m512d ry_m = _mm512_add_pd(py, sy);
                    const __m512d xi_m = _mm512_fnmadd_pd(ry_m, ty, _mm512_mul_pd(rx, tx));
                    const __m512d eta_m = _mm512_fmadd_pd(ry_m, tx, _mm512_mul_pd(rx, ty));
                    __m512d mp1, mp2;
                    avx512_eval_stream_linear_local(xi_m, eta_m, len, inv_len, mp1, mp2);
                    p1 = _mm512_fmadd_pd(msign, mp1, p1);
                    p2 = _mm512_fmadd_pd(msign, mp2, p2);
                }
                _mm512_storeu_pd(r1 + j, p1);
                _mm512_storeu_pd(r2 + j, p2);
            }
            for (; j < n_s; ++j) {
                const Segment2DGeom<double> g{
                    s.sx[j], s.sy[j], s.len[j], s.inv_len[j], s.tx[j], s.ty[j], s.theta[j]};
                eval_stream_linear_pair(px_s, py_s, g, mirror_y_sign, clean_eta_tol, r1[j], r2[j]);
            }
        },
        tenuon::core::CpuSchedule::Static);
}

void laplace_2d_segment_stream_const_cpu_avx512(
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
    if (n_s < 8) {
        laplace_2d_segment_stream_const_cpu_avx2(
            targets, n_t, seg_start, seg_end, n_s, branch, include_theta,
            mirror_y_sign, clean_eta_tol, out, num_threads);
        return;
    }
    const Segment2DSoA s = precompute_segments_2d_soa(seg_start, seg_end, n_s);
    const bool has_mirror = (mirror_y_sign != 0.0);
    const __m512d msign = _mm512_set1_pd(mirror_y_sign);
    const __m512d tol = _mm512_set1_pd(clean_eta_tol);
    const __m512d zero = _mm512_setzero_pd();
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
            const __m512d px = _mm512_set1_pd(px_s);
            const __m512d py = _mm512_set1_pd(py_s);
            double* row = out + ii * ns;
            tenuon::core::Index j = 0;
            for (; j + 8 <= n_s; j += 8) {
                const __m512d sx = _mm512_loadu_pd(s.sx.data() + j);
                const __m512d sy = _mm512_loadu_pd(s.sy.data() + j);
                const __m512d len = _mm512_loadu_pd(s.len.data() + j);
                const __m512d tx = _mm512_loadu_pd(s.tx.data() + j);
                const __m512d ty = _mm512_loadu_pd(s.ty.data() + j);
                const __m512d th = _mm512_loadu_pd(s.theta.data() + j);
                __m512d val = avx512_eval_stream_const_branch(
                    px, py, sx, sy, len, tx, ty, th, branch, include_theta, tol);
                if (has_mirror) {
                    const __m512d mval = avx512_eval_stream_const_branch(
                        px, py, sx, _mm512_sub_pd(zero, sy), len, tx, _mm512_sub_pd(zero, ty),
                        _mm512_sub_pd(zero, th), StreamBranch2D::GlobalNegY, true, tol);
                    val = _mm512_fmadd_pd(msign, mval, val);
                }
                _mm512_storeu_pd(row + j, val);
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

void laplace_2d_segment_velocity_linear_cpu_avx512(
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
    if (n_s < 8) {
        laplace_2d_segment_velocity_linear_cpu_avx2(
            targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, out_1, out_2, num_threads, clean_eta_tol);
        return;
    }
    const Segment2DSoA& s = precompute_segments_2d_vel_soa(seg_start, seg_end, n_s);
    const bool has_mirror = (mirror_y_sign != 0.0);
    const __m512d msign = _mm512_set1_pd(mirror_y_sign);
    const __m512d tol = _mm512_set1_pd(clean_eta_tol);
    const __m512d zero = _mm512_setzero_pd();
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
            const __m512d px = _mm512_set1_pd(px_s);
            const __m512d py = _mm512_set1_pd(py_s);
            double* g1x_row = out_1 + (2U * ii) * ns;
            double* g1y_row = out_1 + (2U * ii + 1U) * ns;
            double* g2x_row = out_2 + (2U * ii) * ns;
            double* g2y_row = out_2 + (2U * ii + 1U) * ns;
            tenuon::core::Index j = 0;
            for (; j + 8 <= n_s; j += 8) {
                const __m512d sx = _mm512_loadu_pd(s.sx.data() + j);
                const __m512d sy = _mm512_loadu_pd(s.sy.data() + j);
                const __m512d len = _mm512_loadu_pd(s.len.data() + j);
                const __m512d inv_len = _mm512_loadu_pd(s.inv_len.data() + j);
                const __m512d tx = _mm512_loadu_pd(s.tx.data() + j);
                const __m512d ty = _mm512_loadu_pd(s.ty.data() + j);
                const __m512d rx = _mm512_sub_pd(px, sx);
                const __m512d ry = _mm512_sub_pd(py, sy);
                const __m512d xi = _mm512_fmadd_pd(rx, tx, _mm512_mul_pd(ry, ty));
                const __m512d eta = avx512_clean_eta_pd(
                    _mm512_fnmadd_pd(rx, ty, _mm512_mul_pd(ry, tx)), len, tol);
                __m512d g1x, g1y, g2x, g2y;
                avx512_eval_vel_linear_global(xi, eta, len, inv_len, tx, ty, g1x, g1y, g2x, g2y);
                if (has_mirror) {
                    const __m512d ry_m = _mm512_add_pd(py, sy);
                    const __m512d xi_m = _mm512_fnmadd_pd(ry_m, ty, _mm512_mul_pd(rx, tx));
                    const __m512d eta_m = avx512_clean_eta_pd(
                        _mm512_fmadd_pd(ry_m, tx, _mm512_mul_pd(rx, ty)), len, tol);
                    __m512d h1x, h1y, h2x, h2y;
                    avx512_eval_vel_linear_global(
                        xi_m, eta_m, len, inv_len, tx, _mm512_sub_pd(zero, ty), h1x, h1y, h2x, h2y);
                    g1x = _mm512_fmadd_pd(msign, h1x, g1x);
                    g1y = _mm512_fmadd_pd(msign, h1y, g1y);
                    g2x = _mm512_fmadd_pd(msign, h2x, g2x);
                    g2y = _mm512_fmadd_pd(msign, h2y, g2y);
                }
                _mm512_storeu_pd(g1x_row + j, g1x);
                _mm512_storeu_pd(g1y_row + j, g1y);
                _mm512_storeu_pd(g2x_row + j, g2x);
                _mm512_storeu_pd(g2y_row + j, g2y);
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

void laplace_2d_segment_velocity_const_cpu_avx512(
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
    if (n_s < 8) {
        laplace_2d_segment_velocity_const_cpu_avx2(
            targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out, num_threads);
        return;
    }
    const Segment2DSoA& s = precompute_segments_2d_vel_soa(seg_start, seg_end, n_s);
    const bool has_mirror = (mirror_y_sign != 0.0);
    const __m512d msign = _mm512_set1_pd(mirror_y_sign);
    const __m512d tol = _mm512_set1_pd(clean_eta_tol);
    const __m512d zero = _mm512_setzero_pd();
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
            const __m512d px = _mm512_set1_pd(px_s);
            const __m512d py = _mm512_set1_pd(py_s);
            double* gx_row = out + (2U * ii) * ns;
            double* gy_row = out + (2U * ii + 1U) * ns;
            tenuon::core::Index j = 0;
            for (; j + 8 <= n_s; j += 8) {
                const __m512d sx = _mm512_loadu_pd(s.sx.data() + j);
                const __m512d sy = _mm512_loadu_pd(s.sy.data() + j);
                const __m512d len = _mm512_loadu_pd(s.len.data() + j);
                const __m512d tx = _mm512_loadu_pd(s.tx.data() + j);
                const __m512d ty = _mm512_loadu_pd(s.ty.data() + j);
                const __m512d rx = _mm512_sub_pd(px, sx);
                const __m512d ry = _mm512_sub_pd(py, sy);
                const __m512d xi = _mm512_fmadd_pd(rx, tx, _mm512_mul_pd(ry, ty));
                const __m512d eta = _mm512_fnmadd_pd(rx, ty, _mm512_mul_pd(ry, tx));
                __m512d gx, gy;
                avx512_eval_vel_const_global(xi, eta, len, tx, ty, tol, gx, gy);
                if (has_mirror) {
                    const __m512d ry_m = _mm512_add_pd(py, sy);
                    const __m512d xi_m = _mm512_fnmadd_pd(ry_m, ty, _mm512_mul_pd(rx, tx));
                    const __m512d eta_m = _mm512_fmadd_pd(ry_m, tx, _mm512_mul_pd(rx, ty));
                    __m512d hx, hy;
                    avx512_eval_vel_const_global(
                        xi_m, eta_m, len, tx, _mm512_sub_pd(zero, ty), tol, hx, hy);
                    gx = _mm512_fmadd_pd(msign, hx, gx);
                    gy = _mm512_fmadd_pd(msign, hy, gy);
                }
                _mm512_storeu_pd(gx_row + j, gx);
                _mm512_storeu_pd(gy_row + j, gy);
            }
            for (; j < n_s; ++j) {
                const Segment2DGeom<double> g{
                    s.sx[j], s.sy[j], s.len[j], s.inv_len[j], s.tx[j], s.ty[j], 0.0};
                eval_vel_const_pair(px_s, py_s, g, mirror_y_sign, clean_eta_tol, gx_row[j], gy_row[j]);
            }
        },
        tenuon::core::CpuSchedule::Static);
}

void laplace_2d_segment_velocity_eval_cpu_avx512(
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
    // Delegate small target counts to AVX2 to keep the n_t <= 2 register-streaming fast path.
    if (n_t < 8 || n_s < 8) {
        laplace_2d_segment_velocity_eval_cpu_avx2(
            targets, n_t, seg_start, seg_end, n_s, strength_1, strength_2, const_strength,
            mirror_y_linear_sign, mirror_y_const_sign, clean_eta_tol, out, num_threads);
        return;
    }
    const bool has_lin = (strength_1 != nullptr && strength_2 != nullptr);
    const bool has_cst = (const_strength != nullptr);
    const bool has_mlin = (mirror_y_linear_sign != 0.0);
    const bool has_mcst = (mirror_y_const_sign != 0.0);
    const __m512d mlin = _mm512_set1_pd(mirror_y_linear_sign);
    const __m512d mcst = _mm512_set1_pd(mirror_y_const_sign);
    const __m512d tol = _mm512_set1_pd(clean_eta_tol);
    const __m512d zero = _mm512_setzero_pd();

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
            const __m512d px = _mm512_set1_pd(px_s);
            const __m512d py = _mm512_set1_pd(py_s);
            __m512d ux_v = zero;
            __m512d uy_v = zero;
            tenuon::core::Index j = 0;
            for (; j + 8 <= n_s; j += 8) {
                const __m512d sx = _mm512_loadu_pd(s.sx.data() + j);
                const __m512d sy = _mm512_loadu_pd(s.sy.data() + j);
                const __m512d len = _mm512_loadu_pd(s.len.data() + j);
                const __m512d inv_len = _mm512_loadu_pd(s.inv_len.data() + j);
                const __m512d tx = _mm512_loadu_pd(s.tx.data() + j);
                const __m512d ty = _mm512_loadu_pd(s.ty.data() + j);
                const __m512d rx = _mm512_sub_pd(px, sx);
                const __m512d ry = _mm512_sub_pd(py, sy);
                const __m512d xi = _mm512_fmadd_pd(rx, tx, _mm512_mul_pd(ry, ty));
                const __m512d eta = _mm512_fnmadd_pd(rx, ty, _mm512_mul_pd(ry, tx));
                if (has_lin) {
                    __m512d g1x, g1y, g2x, g2y;
                    avx512_eval_vel_linear_global(
                        xi, avx512_clean_eta_pd(eta, len, tol), len, inv_len, tx, ty, g1x, g1y, g2x, g2y);
                    if (has_mlin) {
                        const __m512d ry_m = _mm512_add_pd(py, sy);
                        const __m512d xi_m = _mm512_fnmadd_pd(ry_m, ty, _mm512_mul_pd(rx, tx));
                        const __m512d eta_m = avx512_clean_eta_pd(
                            _mm512_fmadd_pd(ry_m, tx, _mm512_mul_pd(rx, ty)), len, tol);
                        __m512d h1x, h1y, h2x, h2y;
                        avx512_eval_vel_linear_global(
                            xi_m, eta_m, len, inv_len, tx, _mm512_sub_pd(zero, ty), h1x, h1y, h2x, h2y);
                        g1x = _mm512_fmadd_pd(mlin, h1x, g1x);
                        g1y = _mm512_fmadd_pd(mlin, h1y, g1y);
                        g2x = _mm512_fmadd_pd(mlin, h2x, g2x);
                        g2y = _mm512_fmadd_pd(mlin, h2y, g2y);
                    }
                    const __m512d s1 = _mm512_loadu_pd(strength_1 + j);
                    const __m512d s2 = _mm512_loadu_pd(strength_2 + j);
                    ux_v = _mm512_fmadd_pd(s2, g2x, _mm512_fmadd_pd(s1, g1x, ux_v));
                    uy_v = _mm512_fmadd_pd(s2, g2y, _mm512_fmadd_pd(s1, g1y, uy_v));
                }
                if (has_cst) {
                    const __m512d sc = _mm512_loadu_pd(const_strength + j);
                    const __mmask8 nz_mask = _mm512_cmp_pd_mask(sc, zero, _CMP_NEQ_UQ);
                    if (nz_mask != 0U) {
                        __m512d gx, gy;
                        avx512_eval_vel_const_global(xi, eta, len, tx, ty, tol, gx, gy);
                        if (has_mcst) {
                            const __m512d ry_m = _mm512_add_pd(py, sy);
                            const __m512d xi_m = _mm512_fnmadd_pd(ry_m, ty, _mm512_mul_pd(rx, tx));
                            const __m512d eta_m = _mm512_fmadd_pd(ry_m, tx, _mm512_mul_pd(rx, ty));
                            __m512d hx, hy;
                            avx512_eval_vel_const_global(
                                xi_m, eta_m, len, tx, _mm512_sub_pd(zero, ty), tol, hx, hy);
                            gx = _mm512_fmadd_pd(mcst, hx, gx);
                            gy = _mm512_fmadd_pd(mcst, hy, gy);
                        }
                        gx = _mm512_maskz_mov_pd(nz_mask, gx);
                        gy = _mm512_maskz_mov_pd(nz_mask, gy);
                        ux_v = _mm512_fmadd_pd(sc, gx, ux_v);
                        uy_v = _mm512_fmadd_pd(sc, gy, uy_v);
                    }
                }
            }
            double ux = hsum8_ordered(ux_v);
            double uy = hsum8_ordered(uy_v);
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

void laplace_2d_segment_stream_linear_cpu_avx512(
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
    laplace_2d_segment_stream_linear_cpu_avx2(
        targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out_1, out_2, num_threads);
}

void laplace_2d_segment_stream_const_cpu_avx512(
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
    laplace_2d_segment_stream_const_cpu_avx2(
        targets, n_t, seg_start, seg_end, n_s, branch, include_theta, mirror_y_sign, clean_eta_tol, out, num_threads);
}

void laplace_2d_segment_velocity_linear_cpu_avx512(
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
    laplace_2d_segment_velocity_linear_cpu_avx2(
        targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, out_1, out_2, num_threads, clean_eta_tol);
}

void laplace_2d_segment_velocity_const_cpu_avx512(
    const double* targets,
    tenuon::core::Index n_t,
    const double* seg_start,
    const double* seg_end,
    tenuon::core::Index n_s,
    double mirror_y_sign,
    double clean_eta_tol,
    double* out,
    int num_threads) {
    laplace_2d_segment_velocity_const_cpu_avx2(
        targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out, num_threads);
}

void laplace_2d_segment_velocity_eval_cpu_avx512(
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
    laplace_2d_segment_velocity_eval_cpu_avx2(
        targets, n_t, seg_start, seg_end, n_s, strength_1, strength_2, const_strength,
        mirror_y_linear_sign, mirror_y_const_sign, clean_eta_tol, out, num_threads);
}

#endif

}  // namespace tenuon::ops::detail
