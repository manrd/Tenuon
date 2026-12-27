// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/biot_savart_loop_avx2.hpp"
#include "tenuon/ops/cpu_tile_utils.hpp"

#include <cstddef>
#include <cstring>

#ifndef TENUON_HAVE_AVX2_DISPATCH
#define TENUON_HAVE_AVX2_DISPATCH 0
#endif

#if TENUON_HAVE_AVX2_DISPATCH
#include <immintrin.h>
#endif

namespace tenuon::ops::detail {

namespace {

#if TENUON_HAVE_AVX2_DISPATCH

/// Cross product r1 x r2 as r0 x r1 or r0 x r2 with the shorter displacement (see segment_cross
/// in biot_savart.cuh). size1 and size2 are |r1| and |r2|, or their squares.
inline void avx2_segment_cross3(
    __m256d r0x, __m256d r0y, __m256d r0z,
    __m256d r1x, __m256d r1y, __m256d r1z, __m256d size1,
    __m256d r2x, __m256d r2y, __m256d r2z, __m256d size2,
    __m256d& cx, __m256d& cy, __m256d& cz) noexcept {
    const __m256d first = _mm256_cmp_pd(size1, size2, _CMP_LE_OQ);
    const __m256d rx = _mm256_blendv_pd(r2x, r1x, first);
    const __m256d ry = _mm256_blendv_pd(r2y, r1y, first);
    const __m256d rz = _mm256_blendv_pd(r2z, r1z, first);
    cx = _mm256_fmsub_pd(r0y, rz, _mm256_mul_pd(r0z, ry));
    cy = _mm256_fmsub_pd(r0z, rx, _mm256_mul_pd(r0x, rz));
    cz = _mm256_fmsub_pd(r0x, ry, _mm256_mul_pd(r0y, rx));
}

/// 4-wide AVX2+FMA3 FiniteScully segment kernel with precomputed corner displacements and norms.
inline void avx2_seg_scully_4(
    __m256d r1x, __m256d r1y, __m256d r1z,
    __m256d r2x, __m256d r2y, __m256d r2z,
    double r0x_s, double r0y_s, double r0z_s,
    __m256d n1, __m256d n2,
    __m256d rc2,
    __m256d& vx, __m256d& vy, __m256d& vz) noexcept {
    if (r0x_s == 0.0 && r0y_s == 0.0 && r0z_s == 0.0) {
        return;
    }
    const __m256d zero = _mm256_setzero_pd();
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m256d inv_4pi = _mm256_set1_pd(tenuon::core::Math<double>::inv_4pi());
    const __m256d r0x = _mm256_set1_pd(r0x_s);
    const __m256d r0y = _mm256_set1_pd(r0y_s);
    const __m256d r0z = _mm256_set1_pd(r0z_s);
    const __m256d r0_sq = _mm256_set1_pd(r0x_s * r0x_s + r0y_s * r0y_s + r0z_s * r0z_s);

    __m256d cx, cy, cz;
    avx2_segment_cross3(r0x, r0y, r0z, r1x, r1y, r1z, n1, r2x, r2y, r2z, n2, cx, cy, cz);

    const __m256d d01 = _mm256_fmadd_pd(r0z, r1z, _mm256_fmadd_pd(r0y, r1y, _mm256_mul_pd(r0x, r1x)));
    const __m256d d02 = _mm256_fmadd_pd(r0z, r2z, _mm256_fmadd_pd(r0y, r2y, _mm256_mul_pd(r0x, r2x)));
    const __m256d before = _mm256_cmp_pd(d01, zero, _CMP_LT_OQ);
    const __m256d after = _mm256_cmp_pd(d02, zero, _CMP_GT_OQ);
    const __m256d ext_mask = _mm256_or_pd(before, after);
    const int ext_bits = _mm256_movemask_pd(ext_mask);

    const __m256d nn = _mm256_mul_pd(n1, n2);
    const __m256d sum_n = _mm256_add_pd(n1, n2);
    const __m256d dt = _mm256_fmadd_pd(r1z, r2z, _mm256_fmadd_pd(r1y, r2y, _mm256_mul_pd(r1x, r2x)));

    __m256d k_ext = zero;
    if (ext_bits != 0) {
        const __m256d d1 = _mm256_fmadd_pd(r1z, r1z, _mm256_fmadd_pd(r1y, r1y, _mm256_fmadd_pd(r1x, r1x, eps)));
        const __m256d d2 = _mm256_fmadd_pd(r2z, r2z, _mm256_fmadd_pd(r2y, r2y, _mm256_fmadd_pd(r2x, r2x, eps)));
        const __m256d dd = _mm256_blendv_pd(d2, d1, before);
        const __m256d e = _mm256_add_pd(nn, dt);
        const __m256d valid_e = _mm256_cmp_pd(e, eps, _CMP_GT_OQ);
        const __m256d safe_den = _mm256_max_pd(_mm256_mul_pd(nn, e), eps);
        const __m256d scully = _mm256_div_pd(dd, _mm256_add_pd(dd, rc2));
        k_ext = _mm256_and_pd(valid_e, _mm256_mul_pd(inv_4pi, _mm256_mul_pd(_mm256_div_pd(sum_n, safe_den), scully)));
    }

    __m256d k_int = zero;
    if (ext_bits != 0xF) {
        const __m256d cr2 = _mm256_fmadd_pd(cz, cz, _mm256_fmadd_pd(cy, cy, _mm256_mul_pd(cx, cx)));
        const __m256d denom = _mm256_fmadd_pd(rc2, r0_sq, cr2);
        const __m256d valid_d = _mm256_and_pd(
            _mm256_cmp_pd(denom, eps, _CMP_GT_OQ),
            _mm256_cmp_pd(nn, eps, _CMP_GT_OQ));
        const __m256d safe_nn = _mm256_max_pd(nn, eps);
        const __m256d dt_nonneg = _mm256_cmp_pd(dt, zero, _CMP_GE_OQ);
        const __m256d proj_pos = _mm256_div_pd(
            _mm256_mul_pd(sum_n, cr2),
            _mm256_max_pd(_mm256_mul_pd(safe_nn, _mm256_max_pd(_mm256_add_pd(nn, dt), eps)), eps));
        const __m256d proj_neg = _mm256_div_pd(_mm256_mul_pd(sum_n, _mm256_sub_pd(nn, dt)), safe_nn);
        const __m256d proj = _mm256_blendv_pd(proj_neg, proj_pos, dt_nonneg);
        k_int = _mm256_and_pd(valid_d, _mm256_mul_pd(inv_4pi, _mm256_div_pd(proj, _mm256_max_pd(denom, eps))));
    }

    const __m256d k = (ext_bits == 0) ? k_int : ((ext_bits == 0xF) ? k_ext : _mm256_blendv_pd(k_int, k_ext, ext_mask));
    vx = _mm256_fmadd_pd(cx, k, vx);
    vy = _mm256_fmadd_pd(cy, k, vy);
    vz = _mm256_fmadd_pd(cz, k, vz);
}

inline void avx2_closed_loop_straight_4(
    __m256d txv, __m256d tyv, __m256d tzv,
    const ClosedLoopView<double>& loops,
    tenuon::core::Index j,
    __m256d rc2,
    __m256d& vx, __m256d& vy, __m256d& vz) noexcept {
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    const auto c0 = loops.load_corner(j, 0);
    const auto c1 = loops.load_corner(j, 1);
    const auto c2 = loops.load_corner(j, 2);
    const auto c3 = loops.load_corner(j, 3);

    const __m256d r0x = _mm256_sub_pd(txv, _mm256_set1_pd(c0.x));
    const __m256d r0y = _mm256_sub_pd(tyv, _mm256_set1_pd(c0.y));
    const __m256d r0z = _mm256_sub_pd(tzv, _mm256_set1_pd(c0.z));
    const __m256d r1x = _mm256_sub_pd(txv, _mm256_set1_pd(c1.x));
    const __m256d r1y = _mm256_sub_pd(tyv, _mm256_set1_pd(c1.y));
    const __m256d r1z = _mm256_sub_pd(tzv, _mm256_set1_pd(c1.z));
    const __m256d r2x = _mm256_sub_pd(txv, _mm256_set1_pd(c2.x));
    const __m256d r2y = _mm256_sub_pd(tyv, _mm256_set1_pd(c2.y));
    const __m256d r2z = _mm256_sub_pd(tzv, _mm256_set1_pd(c2.z));
    const __m256d r3x = _mm256_sub_pd(txv, _mm256_set1_pd(c3.x));
    const __m256d r3y = _mm256_sub_pd(tyv, _mm256_set1_pd(c3.y));
    const __m256d r3z = _mm256_sub_pd(tzv, _mm256_set1_pd(c3.z));

    const __m256d n0 = _mm256_sqrt_pd(_mm256_fmadd_pd(r0z, r0z, _mm256_fmadd_pd(r0y, r0y, _mm256_fmadd_pd(r0x, r0x, eps))));
    const __m256d n1 = _mm256_sqrt_pd(_mm256_fmadd_pd(r1z, r1z, _mm256_fmadd_pd(r1y, r1y, _mm256_fmadd_pd(r1x, r1x, eps))));
    const __m256d n2 = _mm256_sqrt_pd(_mm256_fmadd_pd(r2z, r2z, _mm256_fmadd_pd(r2y, r2y, _mm256_fmadd_pd(r2x, r2x, eps))));
    const __m256d n3 = _mm256_sqrt_pd(_mm256_fmadd_pd(r3z, r3z, _mm256_fmadd_pd(r3y, r3y, _mm256_fmadd_pd(r3x, r3x, eps))));

    vx = _mm256_setzero_pd();
    vy = _mm256_setzero_pd();
    vz = _mm256_setzero_pd();
    avx2_seg_scully_4(r0x, r0y, r0z, r1x, r1y, r1z, c1.x - c0.x, c1.y - c0.y, c1.z - c0.z, n0, n1, rc2, vx, vy, vz);
    avx2_seg_scully_4(r1x, r1y, r1z, r2x, r2y, r2z, c2.x - c1.x, c2.y - c1.y, c2.z - c1.z, n1, n2, rc2, vx, vy, vz);
    avx2_seg_scully_4(r2x, r2y, r2z, r3x, r3y, r3z, c3.x - c2.x, c3.y - c2.y, c3.z - c2.z, n2, n3, rc2, vx, vy, vz);
    avx2_seg_scully_4(r3x, r3y, r3z, r0x, r0y, r0z, c0.x - c3.x, c0.y - c3.y, c0.z - c3.z, n3, n0, rc2, vx, vy, vz);
}

inline void avx2_closed_loop_side_4(
    __m256d txv, __m256d tyv, __m256d tzv,
    const ClosedLoopView<double>& loops,
    tenuon::core::Index j,
    tenuon::core::Index side,
    tenuon::core::Index cnt,
    tenuon::core::Vec3<double> start_p,
    __m256d rsx, __m256d rsy, __m256d rsz, __m256d ns_,
    tenuon::core::Vec3<double> end_p,
    __m256d rex, __m256d rey, __m256d rez, __m256d ne,
    __m256d rc2,
    __m256d& vx, __m256d& vy, __m256d& vz) noexcept {
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    auto ap = start_p;
    __m256d rax = rsx, ray = rsy, raz = rsz, na = ns_;
    for (tenuon::core::Index s = 0; s < cnt; ++s) {
        const auto bp = loops.load_side_node(j, side, s);
        const __m256d rbx = _mm256_sub_pd(txv, _mm256_set1_pd(bp.x));
        const __m256d rby = _mm256_sub_pd(tyv, _mm256_set1_pd(bp.y));
        const __m256d rbz = _mm256_sub_pd(tzv, _mm256_set1_pd(bp.z));
        const __m256d nb = _mm256_sqrt_pd(_mm256_fmadd_pd(rbz, rbz, _mm256_fmadd_pd(rby, rby, _mm256_fmadd_pd(rbx, rbx, eps))));
        avx2_seg_scully_4(rax, ray, raz, rbx, rby, rbz, bp.x - ap.x, bp.y - ap.y, bp.z - ap.z, na, nb, rc2, vx, vy, vz);
        ap = bp;
        rax = rbx; ray = rby; raz = rbz; na = nb;
    }
    avx2_seg_scully_4(rax, ray, raz, rex, rey, rez, end_p.x - ap.x, end_p.y - ap.y, end_p.z - ap.z, na, ne, rc2, vx, vy, vz);
}

inline void avx2_closed_loop_bent_4(
    __m256d txv, __m256d tyv, __m256d tzv,
    const ClosedLoopView<double>& loops,
    tenuon::core::Index j,
    tenuon::core::Index cnt_r,
    tenuon::core::Index cnt_l,
    __m256d rc2,
    __m256d& vx, __m256d& vy, __m256d& vz) noexcept {
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    const auto c0 = loops.load_corner(j, 0);
    const auto c1 = loops.load_corner(j, 1);
    const auto c2 = loops.load_corner(j, 2);
    const auto c3 = loops.load_corner(j, 3);

    const __m256d r0x = _mm256_sub_pd(txv, _mm256_set1_pd(c0.x));
    const __m256d r0y = _mm256_sub_pd(tyv, _mm256_set1_pd(c0.y));
    const __m256d r0z = _mm256_sub_pd(tzv, _mm256_set1_pd(c0.z));
    const __m256d r1x = _mm256_sub_pd(txv, _mm256_set1_pd(c1.x));
    const __m256d r1y = _mm256_sub_pd(tyv, _mm256_set1_pd(c1.y));
    const __m256d r1z = _mm256_sub_pd(tzv, _mm256_set1_pd(c1.z));
    const __m256d r2x = _mm256_sub_pd(txv, _mm256_set1_pd(c2.x));
    const __m256d r2y = _mm256_sub_pd(tyv, _mm256_set1_pd(c2.y));
    const __m256d r2z = _mm256_sub_pd(tzv, _mm256_set1_pd(c2.z));
    const __m256d r3x = _mm256_sub_pd(txv, _mm256_set1_pd(c3.x));
    const __m256d r3y = _mm256_sub_pd(tyv, _mm256_set1_pd(c3.y));
    const __m256d r3z = _mm256_sub_pd(tzv, _mm256_set1_pd(c3.z));

    const __m256d n0 = _mm256_sqrt_pd(_mm256_fmadd_pd(r0z, r0z, _mm256_fmadd_pd(r0y, r0y, _mm256_fmadd_pd(r0x, r0x, eps))));
    const __m256d n1 = _mm256_sqrt_pd(_mm256_fmadd_pd(r1z, r1z, _mm256_fmadd_pd(r1y, r1y, _mm256_fmadd_pd(r1x, r1x, eps))));
    const __m256d n2 = _mm256_sqrt_pd(_mm256_fmadd_pd(r2z, r2z, _mm256_fmadd_pd(r2y, r2y, _mm256_fmadd_pd(r2x, r2x, eps))));
    const __m256d n3 = _mm256_sqrt_pd(_mm256_fmadd_pd(r3z, r3z, _mm256_fmadd_pd(r3y, r3y, _mm256_fmadd_pd(r3x, r3x, eps))));

    vx = _mm256_setzero_pd();
    vy = _mm256_setzero_pd();
    vz = _mm256_setzero_pd();
    avx2_seg_scully_4(r0x, r0y, r0z, r1x, r1y, r1z, c1.x - c0.x, c1.y - c0.y, c1.z - c0.z, n0, n1, rc2, vx, vy, vz);
    avx2_closed_loop_side_4(txv, tyv, tzv, loops, j, 0, cnt_r, c1, r1x, r1y, r1z, n1, c2, r2x, r2y, r2z, n2, rc2, vx, vy, vz);
    avx2_seg_scully_4(r2x, r2y, r2z, r3x, r3y, r3z, c3.x - c2.x, c3.y - c2.y, c3.z - c2.z, n2, n3, rc2, vx, vy, vz);
    avx2_closed_loop_side_4(txv, tyv, tzv, loops, j, 1, cnt_l, c3, r3x, r3y, r3z, n3, c0, r0x, r0y, r0z, n0, rc2, vx, vy, vz);
}

inline __m256d load_rc2_4(const ClosedLoopView<double>& loops, tenuon::core::Index i_base, tenuon::core::Index j) noexcept {
    if (!loops.rc2_is_2d || loops.rc2 == nullptr) {
        return _mm256_set1_pd(loops.load_rc2(0, j));
    }
    const tenuon::core::Index stride_i = (loops.rc2_cols > 0) ? loops.rc2_cols : loops.size;
    const tenuon::core::Index jc = (loops.rc2_cols > 0) ? (j % loops.rc2_cols) : j;
    const std::size_t stride = static_cast<std::size_t>(stride_i);
    const std::size_t base = static_cast<std::size_t>(i_base) * stride + static_cast<std::size_t>(jc);
    return _mm256_set_pd(
        loops.rc2[base + 3U * stride],
        loops.rc2[base + 2U * stride],
        loops.rc2[base + 1U * stride],
        loops.rc2[base + 0U * stride]);
}

/// 4-wide AVX2+FMA3 FiniteScully semi-infinite ray kernel with precomputed displacement and norm.
inline void avx2_ray_scully_4(
    __m256d rx, __m256d ry, __m256d rz, __m256d rn,
    double dx_s, double dy_s, double dz_s,
    __m256d rc2,
    double sign,
    __m256d& vx, __m256d& vy, __m256d& vz) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m256d inv_4pi = _mm256_set1_pd(sign * tenuon::core::Math<double>::inv_4pi());
    const __m256d dx = _mm256_set1_pd(dx_s);
    const __m256d dy = _mm256_set1_pd(dy_s);
    const __m256d dz = _mm256_set1_pd(dz_s);

    const __m256d cx = _mm256_fmsub_pd(dy, rz, _mm256_mul_pd(dz, ry));
    const __m256d cy = _mm256_fmsub_pd(dz, rx, _mm256_mul_pd(dx, rz));
    const __m256d cz = _mm256_fmsub_pd(dx, ry, _mm256_mul_pd(dy, rx));
    const __m256d dr = _mm256_fmadd_pd(dz, rz, _mm256_fmadd_pd(dy, ry, _mm256_mul_pd(dx, rx)));

    const __m256d neg_mask = _mm256_cmp_pd(dr, zero, _CMP_LT_OQ);
    const int neg_bits = _mm256_movemask_pd(neg_mask);

    __m256d k_neg = zero;
    if (neg_bits != 0) {
        const __m256d r2 = _mm256_fmadd_pd(rz, rz, _mm256_fmadd_pd(ry, ry, _mm256_fmadd_pd(rx, rx, eps)));
        const __m256d denom = _mm256_mul_pd(rn, _mm256_max_pd(_mm256_sub_pd(rn, dr), eps));
        const __m256d valid = _mm256_cmp_pd(denom, eps, _CMP_GT_OQ);
        const __m256d scully = _mm256_div_pd(r2, _mm256_add_pd(r2, rc2));
        k_neg = _mm256_and_pd(valid, _mm256_mul_pd(inv_4pi, _mm256_div_pd(scully, _mm256_max_pd(denom, eps))));
    }

    __m256d k_pos = zero;
    if (neg_bits != 0xF) {
        const __m256d cr2 = _mm256_fmadd_pd(cz, cz, _mm256_fmadd_pd(cy, cy, _mm256_mul_pd(cx, cx)));
        const __m256d denom = _mm256_add_pd(cr2, rc2);
        const __m256d valid = _mm256_cmp_pd(denom, eps, _CMP_GT_OQ);
        const __m256d num = _mm256_add_pd(one, _mm256_div_pd(dr, _mm256_max_pd(rn, eps)));
        k_pos = _mm256_and_pd(valid, _mm256_mul_pd(inv_4pi, _mm256_div_pd(num, _mm256_max_pd(denom, eps))));
    }

    const __m256d k = (neg_bits == 0) ? k_pos : ((neg_bits == 0xF) ? k_neg : _mm256_blendv_pd(k_pos, k_neg, neg_mask));
    vx = _mm256_fmadd_pd(cx, k, vx);
    vy = _mm256_fmadd_pd(cy, k, vy);
    vz = _mm256_fmadd_pd(cz, k, vz);
}

inline void avx2_polyline_diff_4(
    __m256d txv, __m256d tyv, __m256d tzv,
    const PolylineDiffView<double>& src,
    tenuon::core::Index p,
    __m256d rc2,
    __m256d& vx, __m256d& vy, __m256d& vz) noexcept {
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    const tenuon::core::Index nn = src.n_nodes;
    vx = _mm256_setzero_pd();
    vy = _mm256_setzero_pd();
    vz = _mm256_setzero_pd();
    if (nn <= 0) {
        return;
    }
    auto a = src.load_node(p, 0);
    __m256d rax = _mm256_sub_pd(txv, _mm256_set1_pd(a.x));
    __m256d ray = _mm256_sub_pd(tyv, _mm256_set1_pd(a.y));
    __m256d raz = _mm256_sub_pd(tzv, _mm256_set1_pd(a.z));
    __m256d na = _mm256_sqrt_pd(_mm256_fmadd_pd(raz, raz, _mm256_fmadd_pd(ray, ray, _mm256_fmadd_pd(rax, rax, eps))));
    avx2_ray_scully_4(rax, ray, raz, na, src.direction.x, src.direction.y, src.direction.z, rc2, -1.0, vx, vy, vz);
    for (tenuon::core::Index k = 1; k < nn; ++k) {
        const auto b = src.load_node(p, k);
        const __m256d rbx = _mm256_sub_pd(txv, _mm256_set1_pd(b.x));
        const __m256d rby = _mm256_sub_pd(tyv, _mm256_set1_pd(b.y));
        const __m256d rbz = _mm256_sub_pd(tzv, _mm256_set1_pd(b.z));
        const __m256d nb = _mm256_sqrt_pd(_mm256_fmadd_pd(rbz, rbz, _mm256_fmadd_pd(rby, rby, _mm256_fmadd_pd(rbx, rbx, eps))));
        avx2_seg_scully_4(rax, ray, raz, rbx, rby, rbz, b.x - a.x, b.y - a.y, b.z - a.z, na, nb, rc2, vx, vy, vz);
        a = b;
        rax = rbx;
        ray = rby;
        raz = rbz;
        na = nb;
    }
    avx2_ray_scully_4(rax, ray, raz, na, src.direction.x, src.direction.y, src.direction.z, rc2, 1.0, vx, vy, vz);
}

inline __m256d load_polyline_rc2_4(
    const PolylineDiffView<double>& src,
    const TargetCoreView<double>& target_core,
    bool use_cross,
    tenuon::core::Index i_base,
    tenuon::core::Index j) noexcept {
    const double base_rc2 = src.load_rc2(j);
    if (!use_cross) {
        return _mm256_set1_pd(base_rc2);
    }
    const std::int64_t sg = src.load_src_group(j);
    alignas(32) double vals[4];
    for (int lane = 0; lane < 4; ++lane) {
        const tenuon::core::Index i = i_base + lane;
        const std::int64_t tg = (target_core.target_group != nullptr)
            ? static_cast<std::int64_t>(target_core.target_group[i])
            : target_core.target_group_i64[i];
        vals[lane] = base_rc2 + ((tg != sg) ? target_core.target_rc2[i] : 0.0);
    }
    return _mm256_load_pd(vals);
}

#endif  // TENUON_HAVE_AVX2_DISPATCH

}  // namespace

void biot_savart_closed_loop_eval_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    ClosedLoopView<double> loops,
    tenuon::core::Vec3AoS<double> out,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    biot_savart_closed_loop_eval_cpu<double>(targets, loops, out, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = loops.size;
    if (nt <= 0) {
        return;
    }
    if (ns <= 0) {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            out.store(i, tenuon::core::Vec3<double>::zero());
        }
        return;
    }
    constexpr tenuon::core::Index kMaxTargetTile = 32;
    const std::int64_t total_pairs = static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ns);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 1024);
    const tenuon::core::Index target_tile =
        choose_simd_target_tile(nt, effective_tile_threads(num_threads), 3, 4, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;
    const bool has_sides = loops.has_side_nodes();

    auto run_tile = [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len = (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        alignas(32) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
        alignas(32) double ax[kMaxTargetTile], ay[kMaxTargetTile], az[kMaxTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto p = targets.load(i_base + k);
            tx[k] = p.x; ty[k] = p.y; tz[k] = p.z;
            ax[k] = 0.0; ay[k] = 0.0; az[k] = 0.0;
        }
        alignas(32) double ux[4], uy[4], uz[4];

        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const double w_s = loops.load_weight(j);
            const tenuon::core::Index cnt_r = has_sides ? loops.load_side_count(j, 0) : 0;
            const tenuon::core::Index cnt_l = has_sides ? loops.load_side_count(j, 1) : 0;
            const bool is_bent = (cnt_r > 0 || cnt_l > 0);
            const __m256d wv = _mm256_set1_pd(w_s);
            for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                const tenuon::core::Index k = v * 4;
                __m256d vx, vy, vz;
                const __m256d rc2 = load_rc2_4(loops, i_base + k, j);
                if (!is_bent) {
                    avx2_closed_loop_straight_4(
                        _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                        loops, j, rc2, vx, vy, vz);
                } else {
                    avx2_closed_loop_bent_4(
                        _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                        loops, j, cnt_r, cnt_l, rc2, vx, vy, vz);
                }
                _mm256_store_pd(ax + k, _mm256_fmadd_pd(wv, vx, _mm256_load_pd(ax + k)));
                _mm256_store_pd(ay + k, _mm256_fmadd_pd(wv, vy, _mm256_load_pd(ay + k)));
                _mm256_store_pd(az + k, _mm256_fmadd_pd(wv, vz, _mm256_load_pd(az + k)));
            }
            for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                const auto vv = eval_closed_loop_unit(
                    {tx[k], ty[k], tz[k]}, loops, j, loops.load_rc2(i_base + k, j));
                ax[k] += vv.x * w_s; ay[k] += vv.y * w_s; az[k] += vv.z * w_s;
            }
        }
        (void)ux; (void)uy; (void)uz;
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            out.store(i_base + k, {ax[k], ay[k], az[k]});
        }
    };
    run_parallel_tiles(n_tiles, run_par, num_threads, run_tile, tenuon::core::CpuSchedule::Dynamic);
#endif
}

void biot_savart_closed_loop_matrix_cpu_avx2(
    OrientedTargetView<double> targets,
    ClosedLoopView<double> loops,
    tenuon::core::MatrixView<double> out,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    biot_savart_closed_loop_matrix_cpu<double>(targets, loops, out, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = loops.size;
    if (nt <= 0 || ns <= 0) {
        return;
    }
    constexpr tenuon::core::Index kMaxTargetTile = 32;
    constexpr tenuon::core::Index kSrcTile = 16;
    const std::int64_t total_pairs = static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ns);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 1024);
    const tenuon::core::Index target_tile =
        choose_simd_target_tile(nt, effective_tile_threads(num_threads), 3, 4, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;
    const bool row_major = (out.layout == tenuon::core::Layout::RowMajor);
    const bool has_sides = loops.has_side_nodes();

    auto run_tile = [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len = (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        alignas(32) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
        alignas(32) double nx[kMaxTargetTile], ny[kMaxTargetTile], nz[kMaxTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto t = targets.load(i_base + k);
            tx[k] = t.pos.x; ty[k] = t.pos.y; tz[k] = t.pos.z;
            nx[k] = t.normal.x; ny[k] = t.normal.y; nz[k] = t.normal.z;
        }
        alignas(32) double buf[kMaxTargetTile][kSrcTile];
        alignas(32) double tmp[4];

        for (tenuon::core::Index j0 = 0; j0 < ns; j0 += kSrcTile) {
            const tenuon::core::Index j_len = (j0 + kSrcTile <= ns) ? kSrcTile : (ns - j0);
            for (tenuon::core::Index jl = 0; jl < j_len; ++jl) {
                const tenuon::core::Index j = j0 + jl;
                const tenuon::core::Index cnt_r = has_sides ? loops.load_side_count(j, 0) : 0;
                const tenuon::core::Index cnt_l = has_sides ? loops.load_side_count(j, 1) : 0;
                const bool is_bent = (cnt_r > 0 || cnt_l > 0);
                for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                    const tenuon::core::Index k = v * 4;
                    __m256d vx, vy, vz;
                    const __m256d rc2 = load_rc2_4(loops, i_base + k, j);
                    if (!is_bent) {
                        avx2_closed_loop_straight_4(
                            _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                            loops, j, rc2, vx, vy, vz);
                    } else {
                        avx2_closed_loop_bent_4(
                            _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                            loops, j, cnt_r, cnt_l, rc2, vx, vy, vz);
                    }
                    const __m256d vn = _mm256_fmadd_pd(
                        vz, _mm256_load_pd(nz + k),
                        _mm256_fmadd_pd(vy, _mm256_load_pd(ny + k), _mm256_mul_pd(vx, _mm256_load_pd(nx + k))));
                    _mm256_store_pd(tmp, vn);
                    if (row_major) {
                        for (int lane = 0; lane < 4; ++lane) {
                            buf[k + lane][jl] = tmp[lane];
                        }
                    } else {
                        for (int lane = 0; lane < 4; ++lane) {
                            out.at(i_base + k + lane, j) = tmp[lane];
                        }
                    }
                }
                for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                    const auto vv = eval_closed_loop_unit(
                        {tx[k], ty[k], tz[k]}, loops, j, loops.load_rc2(i_base + k, j));
                    const double vn = vv.x * nx[k] + vv.y * ny[k] + vv.z * nz[k];
                    if (row_major) {
                        buf[k][jl] = vn;
                    } else {
                        out.at(i_base + k, j) = vn;
                    }
                }
            }
            if (row_major) {
                const std::size_t j_bytes = static_cast<std::size_t>(j_len) * sizeof(double);
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    std::memcpy(&out.at(i_base + k, j0), buf[k], j_bytes);
                }
            }
        }
    };
    run_parallel_tiles(n_tiles, run_par, num_threads, run_tile, tenuon::core::CpuSchedule::Dynamic);
#endif
}

void biot_savart_closed_loop_tensor_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    ClosedLoopView<double> loops,
    double* TENUON_RESTRICT out,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    biot_savart_closed_loop_tensor_cpu<double>(targets, loops, out, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = loops.size;
    if (nt <= 0 || ns <= 0) {
        return;
    }
    const std::size_t row_stride = static_cast<std::size_t>(ns) * 3U;
    const std::int64_t total_pairs = static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ns);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 1024);
    const bool has_sides = loops.has_side_nodes();

    if (total_pairs < 131072) {
        constexpr tenuon::core::Index kMaxTargetTile = 32;
        constexpr tenuon::core::Index kSrcTile = 16;
        const tenuon::core::Index target_tile =
            choose_simd_target_tile(nt, effective_tile_threads(num_threads), 3, 4, kMaxTargetTile);
        const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;

        auto run_tile = [&](tenuon::core::Index tile_idx) {
            const tenuon::core::Index i_base = tile_idx * target_tile;
            const tenuon::core::Index tile_len = (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
            const tenuon::core::Index n_vec = tile_len / 4;

            alignas(32) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                const auto p = targets.load(i_base + k);
                tx[k] = p.x; ty[k] = p.y; tz[k] = p.z;
            }
            alignas(32) double buf[kMaxTargetTile][kSrcTile * 3];
            alignas(32) double ux[4], uy[4], uz[4];

            for (tenuon::core::Index j0 = 0; j0 < ns; j0 += kSrcTile) {
                const tenuon::core::Index j_len = (j0 + kSrcTile <= ns) ? kSrcTile : (ns - j0);
                for (tenuon::core::Index jl = 0; jl < j_len; ++jl) {
                    const tenuon::core::Index j = j0 + jl;
                    const std::size_t buf_off = static_cast<std::size_t>(jl) * 3U;
                    const tenuon::core::Index cnt_r = has_sides ? loops.load_side_count(j, 0) : 0;
                    const tenuon::core::Index cnt_l = has_sides ? loops.load_side_count(j, 1) : 0;
                    const bool is_bent = (cnt_r > 0 || cnt_l > 0);
                    for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                        const tenuon::core::Index k = v * 4;
                        __m256d vx, vy, vz;
                        const __m256d rc2 = load_rc2_4(loops, i_base + k, j);
                        if (!is_bent) {
                            avx2_closed_loop_straight_4(
                                _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                                loops, j, rc2, vx, vy, vz);
                        } else {
                            avx2_closed_loop_bent_4(
                                _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                                loops, j, cnt_r, cnt_l, rc2, vx, vy, vz);
                        }
                        _mm256_store_pd(ux, vx);
                        _mm256_store_pd(uy, vy);
                        _mm256_store_pd(uz, vz);
                        for (int lane = 0; lane < 4; ++lane) {
                            double* dst = buf[k + lane] + buf_off;
                            dst[0] = ux[lane]; dst[1] = uy[lane]; dst[2] = uz[lane];
                        }
                    }
                    for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                        const auto vv = eval_closed_loop_unit(
                            {tx[k], ty[k], tz[k]}, loops, j, loops.load_rc2(i_base + k, j));
                        double* dst = buf[k] + buf_off;
                        dst[0] = vv.x; dst[1] = vv.y; dst[2] = vv.z;
                    }
                }
                const std::size_t j_bytes = static_cast<std::size_t>(j_len) * 3U * sizeof(double);
                const std::size_t j_col_off = static_cast<std::size_t>(j0) * 3U;
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    std::memcpy(
                        out + static_cast<std::size_t>(i_base + k) * row_stride + j_col_off,
                        buf[k], j_bytes);
                }
            }
        };
        run_parallel_tiles(n_tiles, run_par, num_threads, run_tile, tenuon::core::CpuSchedule::Dynamic);
        return;
    }

    const tenuon::core::Index n_quads = (nt + 3) / 4;

    // Parallelize over 4-target row-quads with direct sequential writes (4 streams per thread).
    auto run_quad = [&](tenuon::core::Index q_idx) {
        const tenuon::core::Index i_base = q_idx * 4;
        const tenuon::core::Index q_len = (i_base + 4 <= nt) ? 4 : (nt - i_base);
        if (q_len == 4) {
            const auto p0 = targets.load(i_base + 0);
            const auto p1 = targets.load(i_base + 1);
            const auto p2 = targets.load(i_base + 2);
            const auto p3 = targets.load(i_base + 3);
            const __m256d txv = _mm256_set_pd(p3.x, p2.x, p1.x, p0.x);
            const __m256d tyv = _mm256_set_pd(p3.y, p2.y, p1.y, p0.y);
            const __m256d tzv = _mm256_set_pd(p3.z, p2.z, p1.z, p0.z);
            double* row0 = out + static_cast<std::size_t>(i_base + 0) * row_stride;
            double* row1 = out + static_cast<std::size_t>(i_base + 1) * row_stride;
            double* row2 = out + static_cast<std::size_t>(i_base + 2) * row_stride;
            double* row3 = out + static_cast<std::size_t>(i_base + 3) * row_stride;
            alignas(32) double ux[4], uy[4], uz[4];
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const tenuon::core::Index cnt_r = has_sides ? loops.load_side_count(j, 0) : 0;
                const tenuon::core::Index cnt_l = has_sides ? loops.load_side_count(j, 1) : 0;
                const __m256d rc2 = load_rc2_4(loops, i_base, j);
                __m256d vx, vy, vz;
                if (cnt_r == 0 && cnt_l == 0) {
                    avx2_closed_loop_straight_4(txv, tyv, tzv, loops, j, rc2, vx, vy, vz);
                } else {
                    avx2_closed_loop_bent_4(txv, tyv, tzv, loops, j, cnt_r, cnt_l, rc2, vx, vy, vz);
                }
                _mm256_store_pd(ux, vx);
                _mm256_store_pd(uy, vy);
                _mm256_store_pd(uz, vz);
                const std::size_t col = static_cast<std::size_t>(j) * 3U;
                row0[col + 0U] = ux[0]; row0[col + 1U] = uy[0]; row0[col + 2U] = uz[0];
                row1[col + 0U] = ux[1]; row1[col + 1U] = uy[1]; row1[col + 2U] = uz[1];
                row2[col + 0U] = ux[2]; row2[col + 1U] = uy[2]; row2[col + 2U] = uz[2];
                row3[col + 0U] = ux[3]; row3[col + 1U] = uy[3]; row3[col + 2U] = uz[3];
            }
        } else {
            for (tenuon::core::Index k = 0; k < q_len; ++k) {
                const tenuon::core::Index i = i_base + k;
                const auto p = targets.load(i);
                double* row_dst = out + static_cast<std::size_t>(i) * row_stride;
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    const auto vv = eval_closed_loop_unit(p, loops, j, loops.load_rc2(i, j));
                    const std::size_t col = static_cast<std::size_t>(j) * 3U;
                    row_dst[col + 0U] = vv.x;
                    row_dst[col + 1U] = vv.y;
                    row_dst[col + 2U] = vv.z;
                }
            }
        }
    };
    run_parallel_tiles(n_quads, run_par, num_threads, run_quad, tenuon::core::CpuSchedule::Static);
#endif
}

void biot_savart_polyline_diff_eval_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    PolylineDiffView<double> src,
    TargetCoreView<double> target_core,
    tenuon::core::Vec3AoS<double> out,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    biot_savart_polyline_diff_eval_cpu<double>(targets, src, target_core, out, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ne = src.size;
    if (nt <= 0) {
        return;
    }
    if (ne <= 0 || src.n_nodes <= 0) {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            out.store(i, tenuon::core::Vec3<double>::zero());
        }
        return;
    }
    const bool use_cross = target_core.use_cross_group && src.has_src_group() &&
                           (target_core.target_group != nullptr || target_core.target_group_i64 != nullptr) &&
                           (target_core.target_rc2 != nullptr);
    constexpr tenuon::core::Index kMaxTargetTile = 32;
    const std::int64_t total_pairs = static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ne);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 256);
    const tenuon::core::Index target_tile =
        choose_simd_target_tile(nt, effective_tile_threads(num_threads), 3, 4, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;

    auto run_tile = [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len = (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        alignas(32) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
        alignas(32) double ax[kMaxTargetTile], ay[kMaxTargetTile], az[kMaxTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto p = targets.load(i_base + k);
            tx[k] = p.x; ty[k] = p.y; tz[k] = p.z;
            ax[k] = 0.0; ay[k] = 0.0; az[k] = 0.0;
        }
        for (tenuon::core::Index j = 0; j < ne; ++j) {
            const tenuon::core::Index p_idx = src.load_path_index(j);
            const double w_s = src.load_weight(j);
            const __m256d wv = _mm256_set1_pd(w_s);
            const std::int64_t sg = use_cross ? src.load_src_group(j) : 0;
            const double base_rc2 = src.load_rc2(j);
            for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                const tenuon::core::Index k = v * 4;
                __m256d vx, vy, vz;
                avx2_polyline_diff_4(
                    _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                    src, p_idx, load_polyline_rc2_4(src, target_core, use_cross, i_base + k, j), vx, vy, vz);
                _mm256_store_pd(ax + k, _mm256_fmadd_pd(wv, vx, _mm256_load_pd(ax + k)));
                _mm256_store_pd(ay + k, _mm256_fmadd_pd(wv, vy, _mm256_load_pd(ay + k)));
                _mm256_store_pd(az + k, _mm256_fmadd_pd(wv, vz, _mm256_load_pd(az + k)));
            }
            for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                const tenuon::core::Index i = i_base + k;
                double rc2 = base_rc2;
                if (use_cross) {
                    const std::int64_t tg = (target_core.target_group != nullptr)
                        ? static_cast<std::int64_t>(target_core.target_group[i])
                        : target_core.target_group_i64[i];
                    if (tg != sg) {
                        rc2 += target_core.target_rc2[i];
                    }
                }
                const auto vv = eval_polyline_diff_unit({tx[k], ty[k], tz[k]}, src, j, rc2);
                ax[k] += vv.x * w_s; ay[k] += vv.y * w_s; az[k] += vv.z * w_s;
            }
        }
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            out.store(i_base + k, {ax[k], ay[k], az[k]});
        }
    };
    run_parallel_tiles(n_tiles, run_par, num_threads, run_tile, tenuon::core::CpuSchedule::Dynamic);
#endif
}

void biot_savart_polyline_diff_tensor_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    PolylineDiffView<double> src,
    TargetCoreView<double> target_core,
    double* TENUON_RESTRICT out,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    biot_savart_polyline_diff_tensor_cpu<double>(targets, src, target_core, out, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ne = src.size;
    if (nt <= 0 || ne <= 0) {
        return;
    }
    const bool use_cross = target_core.use_cross_group && src.has_src_group() &&
                           (target_core.target_group != nullptr || target_core.target_group_i64 != nullptr) &&
                           (target_core.target_rc2 != nullptr);
    const std::size_t row_stride = static_cast<std::size_t>(ne) * 3U;
    constexpr tenuon::core::Index kMaxTargetTile = 32;
    constexpr tenuon::core::Index kSrcTile = 8;
    const std::int64_t total_pairs = static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ne);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 256);
    const tenuon::core::Index target_tile =
        choose_simd_target_tile(nt, effective_tile_threads(num_threads), 3, 4, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;

    auto run_tile = [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len = (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        alignas(32) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto p = targets.load(i_base + k);
            tx[k] = p.x; ty[k] = p.y; tz[k] = p.z;
        }
        alignas(32) double buf[kMaxTargetTile][kSrcTile * 3];
        alignas(32) double ux[4], uy[4], uz[4];

        for (tenuon::core::Index j0 = 0; j0 < ne; j0 += kSrcTile) {
            const tenuon::core::Index j_len = (j0 + kSrcTile <= ne) ? kSrcTile : (ne - j0);
            for (tenuon::core::Index jl = 0; jl < j_len; ++jl) {
                const tenuon::core::Index j = j0 + jl;
                const tenuon::core::Index p_idx = src.load_path_index(j);
                const std::int64_t sg = use_cross ? src.load_src_group(j) : 0;
                const double base_rc2 = src.load_rc2(j);
                const std::size_t buf_off = static_cast<std::size_t>(jl) * 3U;
                for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                    const tenuon::core::Index k = v * 4;
                    __m256d vx, vy, vz;
                    avx2_polyline_diff_4(
                        _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                        src, p_idx, load_polyline_rc2_4(src, target_core, use_cross, i_base + k, j), vx, vy, vz);
                    _mm256_store_pd(ux, vx);
                    _mm256_store_pd(uy, vy);
                    _mm256_store_pd(uz, vz);
                    for (int lane = 0; lane < 4; ++lane) {
                        double* dst = buf[k + lane] + buf_off;
                        dst[0] = ux[lane]; dst[1] = uy[lane]; dst[2] = uz[lane];
                    }
                }
                for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                    const tenuon::core::Index i = i_base + k;
                    double rc2 = base_rc2;
                    if (use_cross) {
                        const std::int64_t tg = (target_core.target_group != nullptr)
                            ? static_cast<std::int64_t>(target_core.target_group[i])
                            : target_core.target_group_i64[i];
                        if (tg != sg) {
                            rc2 += target_core.target_rc2[i];
                        }
                    }
                    const auto vv = eval_polyline_diff_unit({tx[k], ty[k], tz[k]}, src, j, rc2);
                    double* dst = buf[k] + buf_off;
                    dst[0] = vv.x; dst[1] = vv.y; dst[2] = vv.z;
                }
            }
            const std::size_t j_bytes = static_cast<std::size_t>(j_len) * 3U * sizeof(double);
            const std::size_t j_col_off = static_cast<std::size_t>(j0) * 3U;
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                std::memcpy(
                    out + static_cast<std::size_t>(i_base + k) * row_stride + j_col_off,
                    buf[k], j_bytes);
            }
        }
    };
    run_parallel_tiles(n_tiles, run_par, num_threads, run_tile, tenuon::core::CpuSchedule::Dynamic);
#endif
}

}  // namespace tenuon::ops::detail
