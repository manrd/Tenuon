// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/biot_savart_avx2.hpp"

#include <stdexcept>

#ifndef TENUON_HAVE_AVX2_DISPATCH
#define TENUON_HAVE_AVX2_DISPATCH 0
#endif

#if TENUON_HAVE_AVX2_DISPATCH
#include <immintrin.h>
#endif

namespace tenuon::ops::detail {

namespace {

#if TENUON_HAVE_AVX2_DISPATCH

inline __m256d avx2_select(__m256d mask, __m256d a, __m256d b) noexcept {
    return _mm256_blendv_pd(b, a, mask);
}

inline __m256d avx2_dot3(
    __m256d ax, __m256d ay, __m256d az,
    __m256d bx, __m256d by, __m256d bz) noexcept {
    const __m256d p0 = _mm256_mul_pd(ax, bx);
    const __m256d p1 = _mm256_mul_pd(ay, by);
    const __m256d p2 = _mm256_mul_pd(az, bz);
    return _mm256_add_pd(_mm256_add_pd(p0, p1), p2);
}

inline void avx2_cross3(
    __m256d ax, __m256d ay, __m256d az,
    __m256d bx, __m256d by, __m256d bz,
    __m256d& cx, __m256d& cy, __m256d& cz) noexcept {
    cx = _mm256_sub_pd(_mm256_mul_pd(ay, bz), _mm256_mul_pd(az, by));
    cy = _mm256_sub_pd(_mm256_mul_pd(az, bx), _mm256_mul_pd(ax, bz));
    cz = _mm256_sub_pd(_mm256_mul_pd(ax, by), _mm256_mul_pd(ay, bx));
}

inline __m256d avx2_load_rc2_vec(
    double rc2_j,
    tenuon::core::Index i_base,
    tenuon::core::Index j,
    const std::int32_t* src_group,
    const TargetCoreView<double>& target_core) noexcept {
    if (!target_core.use_cross_group ||
        target_core.target_group == nullptr ||
        target_core.target_rc2 == nullptr ||
        src_group == nullptr) {
        return _mm256_set1_pd(rc2_j);
    }
    const std::int32_t sg = src_group[j];
    const double r0 = rc2_j + ((target_core.target_group[i_base + 0] != sg) ? target_core.target_rc2[i_base + 0] : 0.0);
    const double r1 = rc2_j + ((target_core.target_group[i_base + 1] != sg) ? target_core.target_rc2[i_base + 1] : 0.0);
    const double r2 = rc2_j + ((target_core.target_group[i_base + 2] != sg) ? target_core.target_rc2[i_base + 2] : 0.0);
    const double r3 = rc2_j + ((target_core.target_group[i_base + 3] != sg) ? target_core.target_rc2[i_base + 3] : 0.0);
    return _mm256_set_pd(r3, r2, r1, r0);
}

inline void avx2_eval_segment_scully_from_r(
    __m256d r1x, __m256d r1y, __m256d r1z, __m256d d1_raw, __m256d n1,
    __m256d r2x, __m256d r2y, __m256d r2z, __m256d d2_raw, __m256d n2,
    __m256d r0x, __m256d r0y, __m256d r0z, __m256d r0_sq,
    __m256d rc2,
    __m256d& accx, __m256d& accy, __m256d& accz) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());

    __m256d cx, cy, cz;
    avx2_cross3(r1x, r1y, r1z, r2x, r2y, r2z, cx, cy, cz);
    const __m256d cr2 = avx2_dot3(cx, cy, cz, cx, cy, cz);
    const __m256d d1 = _mm256_add_pd(d1_raw, eps);
    const __m256d d2 = _mm256_add_pd(d2_raw, eps);
    const __m256d nn = _mm256_mul_pd(n1, n2);
    const __m256d dt = avx2_dot3(r1x, r1y, r1z, r2x, r2y, r2z);
    const __m256d d01 = avx2_dot3(r0x, r0y, r0z, r1x, r1y, r1z);
    const __m256d d02 = avx2_dot3(r0x, r0y, r0z, r2x, r2y, r2z);
    const __m256d n1_p_n2 = _mm256_add_pd(n1, n2);

    const __m256d m_d01_neg = _mm256_cmp_pd(d01, zero, _CMP_LT_OQ);
    const __m256d m_d02_pos = _mm256_cmp_pd(d02, zero, _CMP_GT_OQ);
    const __m256d m_ext = _mm256_or_pd(m_d01_neg, m_d02_pos);

    // Exterior branch: (n1 + n2) / (nn * (nn + dt)) * (big_d2 / (big_d2 + rc2)).
    const __m256d e = _mm256_add_pd(nn, dt);
    const __m256d big_d2 = avx2_select(m_d01_neg, d1, d2);
    const __m256d scully = _mm256_div_pd(big_d2, _mm256_max_pd(_mm256_add_pd(big_d2, rc2), eps));
    const __m256d ext_den = _mm256_max_pd(_mm256_mul_pd(nn, e), eps);
    const __m256d k_ext_raw = _mm256_mul_pd(_mm256_div_pd(n1_p_n2, ext_den), scully);
    const __m256d k_ext = avx2_select(_mm256_cmp_pd(e, eps, _CMP_GT_OQ), k_ext_raw, zero);

    // Interior branch (cancellation-free): proj / (cr2 + rc2 * r0_sq).
    const __m256d nn_safe = _mm256_max_pd(nn, eps);
    const __m256d e_safe = _mm256_max_pd(e, eps);
    const __m256d proj_pos = _mm256_div_pd(_mm256_mul_pd(n1_p_n2, cr2), _mm256_mul_pd(nn_safe, e_safe));
    const __m256d proj_neg = _mm256_div_pd(_mm256_mul_pd(n1_p_n2, _mm256_sub_pd(nn, dt)), nn_safe);
    const __m256d proj = avx2_select(_mm256_cmp_pd(dt, zero, _CMP_GE_OQ), proj_pos, proj_neg);
    const __m256d denom = _mm256_add_pd(cr2, _mm256_mul_pd(rc2, r0_sq));
    const __m256d k_int_raw = _mm256_div_pd(proj, _mm256_max_pd(denom, eps));
    const __m256d m_int_ok = _mm256_and_pd(
        _mm256_cmp_pd(denom, eps, _CMP_GT_OQ),
        _mm256_cmp_pd(nn, eps, _CMP_GT_OQ));
    const __m256d k_int = avx2_select(m_int_ok, k_int_raw, zero);

    const __m256d k = avx2_select(m_ext, k_ext, k_int);
    accx = _mm256_add_pd(accx, _mm256_mul_pd(cx, k));
    accy = _mm256_add_pd(accy, _mm256_mul_pd(cy, k));
    accz = _mm256_add_pd(accz, _mm256_mul_pd(cz, k));
}

inline void avx2_eval_ray_scully_from_r(
    __m256d rx, __m256d ry, __m256d rz, __m256d d2_raw, __m256d rn,
    __m256d dx, __m256d dy, __m256d dz,
    __m256d rc2,
    bool negate,
    __m256d& accx, __m256d& accy, __m256d& accz) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());

    __m256d cx, cy, cz;
    avx2_cross3(dx, dy, dz, rx, ry, rz, cx, cy, cz);
    const __m256d cr2 = avx2_dot3(cx, cy, cz, cx, cy, cz);
    const __m256d a = avx2_dot3(dx, dy, dz, rx, ry, rz);
    const __m256d d2 = _mm256_add_pd(d2_raw, eps);

    const __m256d m_neg = _mm256_cmp_pd(a, zero, _CMP_LT_OQ);

    // Branch a < 0: (1 / (rn * (rn - a))) * (d2 / (d2 + rc2)).
    const __m256d e = _mm256_mul_pd(rn, _mm256_sub_pd(rn, a));
    const __m256d k_neg_raw = _mm256_mul_pd(
        _mm256_div_pd(one, _mm256_max_pd(e, eps)),
        _mm256_div_pd(d2, _mm256_max_pd(_mm256_add_pd(d2, rc2), eps)));
    const __m256d k_neg = avx2_select(_mm256_cmp_pd(e, eps, _CMP_GT_OQ), k_neg_raw, zero);

    // Branch a >= 0: (1 + a / rn) / (cr2 + rc2).
    const __m256d denom = _mm256_add_pd(cr2, rc2);
    const __m256d k_pos_raw = _mm256_div_pd(
        _mm256_add_pd(one, _mm256_div_pd(a, _mm256_max_pd(rn, eps))),
        _mm256_max_pd(denom, eps));
    const __m256d k_pos = avx2_select(_mm256_cmp_pd(denom, eps, _CMP_GT_OQ), k_pos_raw, zero);

    const __m256d k = avx2_select(m_neg, k_neg, k_pos);
    const __m256d vx = _mm256_mul_pd(cx, k);
    const __m256d vy = _mm256_mul_pd(cy, k);
    const __m256d vz = _mm256_mul_pd(cz, k);
    if (negate) {
        accx = _mm256_sub_pd(accx, vx);
        accy = _mm256_sub_pd(accy, vy);
        accz = _mm256_sub_pd(accz, vz);
    } else {
        accx = _mm256_add_pd(accx, vx);
        accy = _mm256_add_pd(accy, vy);
        accz = _mm256_add_pd(accz, vz);
    }
}

inline void avx2_eval_open_polyline_scully(
    __m256d tx, __m256d ty, __m256d tz,
    const double* TENUON_RESTRICT verts_j,
    tenuon::core::Index n_verts,
    __m256d dx, __m256d dy, __m256d dz,
    __m256d rc2_eff,
    bool include_segments,
    bool include_rays,
    __m256d& out_x, __m256d& out_y, __m256d& out_z) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m256d inv_4pi = _mm256_set1_pd(tenuon::core::Math<double>::inv_4pi());

    __m256d accx = zero;
    __m256d accy = zero;
    __m256d accz = zero;

    if (!include_segments && include_rays) {
        const __m256d rx0 = _mm256_sub_pd(tx, _mm256_set1_pd(verts_j[0]));
        const __m256d ry0 = _mm256_sub_pd(ty, _mm256_set1_pd(verts_j[1]));
        const __m256d rz0 = _mm256_sub_pd(tz, _mm256_set1_pd(verts_j[2]));
        const __m256d d0 = avx2_dot3(rx0, ry0, rz0, rx0, ry0, rz0);
        const __m256d n0 = _mm256_sqrt_pd(_mm256_add_pd(d0, eps));
        avx2_eval_ray_scully_from_r(rx0, ry0, rz0, d0, n0, dx, dy, dz, rc2_eff, true, accx, accy, accz);

        const std::size_t last = static_cast<std::size_t>(n_verts - 1) * 3U;
        const __m256d rxl = _mm256_sub_pd(tx, _mm256_set1_pd(verts_j[last]));
        const __m256d ryl = _mm256_sub_pd(ty, _mm256_set1_pd(verts_j[last + 1U]));
        const __m256d rzl = _mm256_sub_pd(tz, _mm256_set1_pd(verts_j[last + 2U]));
        const __m256d dl = avx2_dot3(rxl, ryl, rzl, rxl, ryl, rzl);
        const __m256d nl = _mm256_sqrt_pd(_mm256_add_pd(dl, eps));
        avx2_eval_ray_scully_from_r(rxl, ryl, rzl, dl, nl, dx, dy, dz, rc2_eff, false, accx, accy, accz);

        out_x = _mm256_mul_pd(accx, inv_4pi);
        out_y = _mm256_mul_pd(accy, inv_4pi);
        out_z = _mm256_mul_pd(accz, inv_4pi);
        return;
    }

    double vpx = verts_j[0];
    double vpy = verts_j[1];
    double vpz = verts_j[2];
    __m256d rpx = _mm256_sub_pd(tx, _mm256_set1_pd(vpx));
    __m256d rpy = _mm256_sub_pd(ty, _mm256_set1_pd(vpy));
    __m256d rpz = _mm256_sub_pd(tz, _mm256_set1_pd(vpz));
    __m256d dp = avx2_dot3(rpx, rpy, rpz, rpx, rpy, rpz);
    __m256d np_ = _mm256_sqrt_pd(_mm256_add_pd(dp, eps));

    if (include_rays) {
        avx2_eval_ray_scully_from_r(rpx, rpy, rpz, dp, np_, dx, dy, dz, rc2_eff, true, accx, accy, accz);
    }

    for (tenuon::core::Index m = 1; m < n_verts; ++m) {
        const std::size_t off = static_cast<std::size_t>(m) * 3U;
        const double vcx = verts_j[off];
        const double vcy = verts_j[off + 1U];
        const double vcz = verts_j[off + 2U];
        const __m256d rcx = _mm256_sub_pd(tx, _mm256_set1_pd(vcx));
        const __m256d rcy = _mm256_sub_pd(ty, _mm256_set1_pd(vcy));
        const __m256d rcz = _mm256_sub_pd(tz, _mm256_set1_pd(vcz));
        const __m256d dc = avx2_dot3(rcx, rcy, rcz, rcx, rcy, rcz);
        const __m256d nc = _mm256_sqrt_pd(_mm256_add_pd(dc, eps));
        const double r0x = vcx - vpx;
        const double r0y = vcy - vpy;
        const double r0z = vcz - vpz;
        const double r0_sq = r0x * r0x + r0y * r0y + r0z * r0z;
        if (r0_sq > 0.0) {
            avx2_eval_segment_scully_from_r(
                rpx, rpy, rpz, dp, np_,
                rcx, rcy, rcz, dc, nc,
                _mm256_set1_pd(r0x), _mm256_set1_pd(r0y), _mm256_set1_pd(r0z),
                _mm256_set1_pd(r0_sq),
                rc2_eff,
                accx, accy, accz);
        }
        vpx = vcx;
        vpy = vcy;
        vpz = vcz;
        rpx = rcx;
        rpy = rcy;
        rpz = rcz;
        dp = dc;
        np_ = nc;
    }

    if (include_rays) {
        avx2_eval_ray_scully_from_r(rpx, rpy, rpz, dp, np_, dx, dy, dz, rc2_eff, false, accx, accy, accz);
    }

    out_x = _mm256_mul_pd(accx, inv_4pi);
    out_y = _mm256_mul_pd(accy, inv_4pi);
    out_z = _mm256_mul_pd(accz, inv_4pi);
}

template <typename Func>
void run_parallel_tiles(
    tenuon::core::Index n_tiles,
    tenuon::core::Index n_rows,
    tenuon::core::Index n_sources,
    int num_threads,
    Func&& fn) {
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(n_rows) * static_cast<std::int64_t>(n_sources);
    if (num_threads == 1 || (num_threads == 0 && total_pairs < kOmpMinPairs)) {
        for (tenuon::core::Index t = 0; t < n_tiles; ++t) {
            fn(t);
        }
    } else if (num_threads > 1) {
        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (tenuon::core::Index t = 0; t < n_tiles; ++t) {
            fn(t);
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (tenuon::core::Index t = 0; t < n_tiles; ++t) {
            fn(t);
        }
    }
}

#endif  // TENUON_HAVE_AVX2_DISPATCH

}  // namespace

void biot_savart_2d_proj_cpu_avx2(
    OrientedTargetView<double> targets,
    Line2DSourceView<double> sources,
    tenuon::core::Vec3<double> axis,
    TargetCoreView<double> target_core,
    double* TENUON_RESTRICT out,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    biot_savart_2d_proj_cpu<double>(targets, sources, axis, target_core, out, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0) {
        return;
    }
    const double inv_2pi_s = 2.0 * tenuon::core::Math<double>::inv_4pi();
    const __m256d inv_2pi = _mm256_set1_pd(inv_2pi_s);
    const __m256d ax = _mm256_set1_pd(axis.x);
    const __m256d ay = _mm256_set1_pd(axis.y);
    const __m256d az = _mm256_set1_pd(axis.z);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d tiny = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());

    constexpr tenuon::core::Index kTargetTile = 32;
    const tenuon::core::Index n_tiles = (nt + kTargetTile - 1) / kTargetTile;

    run_parallel_tiles(n_tiles, nt, ns, num_threads, [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * kTargetTile;
        const tenuon::core::Index tile_len =
            (i_base + kTargetTile <= nt) ? kTargetTile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        alignas(32) double qx[kTargetTile], qy[kTargetTile], qz[kTargetTile];
        alignas(32) double nx[kTargetTile], ny[kTargetTile], nz[kTargetTile];
        alignas(32) double acc[kTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto tgt = targets.load(i_base + k);
            qx[k] = tgt.pos.x;
            qy[k] = tgt.pos.y;
            qz[k] = tgt.pos.z;
            nx[k] = tgt.normal.x;
            ny[k] = tgt.normal.y;
            nz[k] = tgt.normal.z;
            acc[k] = 0.0;
        }

        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const std::size_t off = static_cast<std::size_t>(j) * 3U;
            const __m256d px = _mm256_set1_pd(sources.sources[off]);
            const __m256d py = _mm256_set1_pd(sources.sources[off + 1U]);
            const __m256d pz = _mm256_set1_pd(sources.sources[off + 2U]);
            const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
            const double g_j = sources.strength[j];
            const __m256d g_fac = _mm256_mul_pd(inv_2pi, _mm256_set1_pd(g_j));

            for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                const tenuon::core::Index k = v * 4;
                const __m256d rx = _mm256_sub_pd(_mm256_load_pd(qx + k), px);
                const __m256d ry = _mm256_sub_pd(_mm256_load_pd(qy + k), py);
                const __m256d rz = _mm256_sub_pd(_mm256_load_pd(qz + k), pz);
                __m256d vx, vy, vz;
                avx2_cross3(ax, ay, az, rx, ry, rz, vx, vy, vz);
                const __m256d vn = avx2_dot3(
                    vx, vy, vz, _mm256_load_pd(nx + k), _mm256_load_pd(ny + k), _mm256_load_pd(nz + k));
                const __m256d rc2 = avx2_load_rc2_vec(rc2_j, i_base + k, j, sources.src_group, target_core);
                const __m256d denom = _mm256_add_pd(avx2_dot3(rx, ry, rz, rx, ry, rz), rc2);
                const __m256d fac = _mm256_div_pd(g_fac, _mm256_max_pd(denom, tiny));
                const __m256d term = avx2_select(
                    _mm256_cmp_pd(denom, zero, _CMP_GT_OQ), _mm256_mul_pd(vn, fac), zero);
                _mm256_store_pd(acc + k, _mm256_add_pd(_mm256_load_pd(acc + k), term));
            }
            for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                const tenuon::core::Vec3<double> r{
                    qx[k] - sources.sources[off],
                    qy[k] - sources.sources[off + 1U],
                    qz[k] - sources.sources[off + 2U]};
                const tenuon::core::Vec3<double> v_vec = tenuon::core::cross(axis, r);
                const double rc2_eff = effective_rc2(rc2_j, i_base + k, j, sources.src_group, target_core);
                const double denom = tenuon::core::dot(r, r) + rc2_eff;
                if (denom > 0.0) {
                    const double fac = inv_2pi_s * g_j / denom;
                    acc[k] += (v_vec.x * nx[k] + v_vec.y * ny[k] + v_vec.z * nz[k]) * fac;
                }
            }
        }
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            out[i_base + k] = acc[k];
        }
    });
#endif
}

void biot_savart_open_polyline_eval_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::Vec3AoS<double> out,
    bool include_segments,
    bool include_rays,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    biot_savart_open_polyline_eval_cpu<double>(
        targets, sources, target_core, out, include_segments, include_rays,
        Regularization::FiniteScully, AccumulateMode::Float64, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    validate_open_polyline_args(sources, include_rays);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0) {
        return;
    }
    if (!include_segments && !include_rays) {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            out.store(i, tenuon::core::Vec3<double>::zero());
        }
        return;
    }

    const std::size_t poly_stride = static_cast<std::size_t>(sources.n_verts) * 3U;
    constexpr tenuon::core::Index kTargetTile = 32;
    const tenuon::core::Index n_tiles = (nt + kTargetTile - 1) / kTargetTile;

    run_parallel_tiles(n_tiles, nt, ns, num_threads, [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * kTargetTile;
        const tenuon::core::Index tile_len =
            (i_base + kTargetTile <= nt) ? kTargetTile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        alignas(32) double tx[kTargetTile], ty[kTargetTile], tz[kTargetTile];
        alignas(32) double ax[kTargetTile], ay[kTargetTile], az[kTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto p = targets.load(i_base + k);
            tx[k] = p.x;
            ty[k] = p.y;
            tz[k] = p.z;
            ax[k] = 0.0;
            ay[k] = 0.0;
            az[k] = 0.0;
        }

        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const double* verts_j = sources.vertices + static_cast<std::size_t>(j) * poly_stride;
            const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
            const __m256d dx = _mm256_set1_pd(ray_d.x);
            const __m256d dy = _mm256_set1_pd(ray_d.y);
            const __m256d dz = _mm256_set1_pd(ray_d.z);
            const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
            const double w_j = load_source_weight(sources.weight, j);
            const __m256d wv = _mm256_set1_pd(w_j);

            for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                const tenuon::core::Index k = v * 4;
                const __m256d rc2 = avx2_load_rc2_vec(rc2_j, i_base + k, j, sources.src_group, target_core);
                __m256d vx, vy, vz;
                avx2_eval_open_polyline_scully(
                    _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                    verts_j, sources.n_verts, dx, dy, dz, rc2, include_segments, include_rays,
                    vx, vy, vz);
                _mm256_store_pd(ax + k, _mm256_add_pd(_mm256_load_pd(ax + k), _mm256_mul_pd(vx, wv)));
                _mm256_store_pd(ay + k, _mm256_add_pd(_mm256_load_pd(ay + k), _mm256_mul_pd(vy, wv)));
                _mm256_store_pd(az + k, _mm256_add_pd(_mm256_load_pd(az + k), _mm256_mul_pd(vz, wv)));
            }
            for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                const double rc2_eff = effective_rc2(rc2_j, i_base + k, j, sources.src_group, target_core);
                const auto v_s = eval_biot_savart_open_polyline<double, Regularization::FiniteScully>(
                    {tx[k], ty[k], tz[k]}, verts_j, sources.n_verts, ray_d, rc2_eff,
                    include_segments, include_rays) * w_j;
                ax[k] += v_s.x;
                ay[k] += v_s.y;
                az[k] += v_s.z;
            }
        }
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            out.store(i_base + k, {ax[k], ay[k], az[k]});
        }
    });
#endif
}

void biot_savart_open_polyline_matrix_cpu_avx2(
    OrientedTargetView<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::MatrixView<double> out,
    bool include_segments,
    bool include_rays,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    biot_savart_open_polyline_matrix_cpu<double>(
        targets, sources, target_core, out, include_segments, include_rays,
        Regularization::FiniteScully, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    validate_open_polyline_args(sources, include_rays);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (out.rows != nt) {
        throw std::invalid_argument("out.rows must match targets.size");
    }
    const bool scatter = (sources.col_index != nullptr);
    if (!scatter && out.cols != ns) {
        throw std::invalid_argument("out.cols must match sources.size when col_index is null");
    }
    if (scatter) {
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            if (sources.col_index[j] < 0 || sources.col_index[j] >= out.cols) {
                throw std::invalid_argument("col_index entry is out of range for out.cols");
            }
        }
    }
    if (nt <= 0) {
        return;
    }

    const std::size_t poly_stride = static_cast<std::size_t>(sources.n_verts) * 3U;
    constexpr tenuon::core::Index kTargetTile = 32;
    const tenuon::core::Index n_tiles = (nt + kTargetTile - 1) / kTargetTile;

    run_parallel_tiles(n_tiles, nt, ns, num_threads, [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * kTargetTile;
        const tenuon::core::Index tile_len =
            (i_base + kTargetTile <= nt) ? kTargetTile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        if (scatter) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                for (tenuon::core::Index c = 0; c < out.cols; ++c) {
                    out.at(i_base + k, c) = 0.0;
                }
            }
        }
        if (!include_segments && !include_rays) {
            if (!scatter) {
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    for (tenuon::core::Index j = 0; j < ns; ++j) {
                        out.at(i_base + k, j) = 0.0;
                    }
                }
            }
            return;
        }

        alignas(32) double tx[kTargetTile], ty[kTargetTile], tz[kTargetTile];
        alignas(32) double nx[kTargetTile], ny[kTargetTile], nz[kTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto tgt = targets.load(i_base + k);
            tx[k] = tgt.pos.x;
            ty[k] = tgt.pos.y;
            tz[k] = tgt.pos.z;
            nx[k] = tgt.normal.x;
            ny[k] = tgt.normal.y;
            nz[k] = tgt.normal.z;
        }

        alignas(32) double tmp[4];
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const double* verts_j = sources.vertices + static_cast<std::size_t>(j) * poly_stride;
            const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
            const __m256d dx = _mm256_set1_pd(ray_d.x);
            const __m256d dy = _mm256_set1_pd(ray_d.y);
            const __m256d dz = _mm256_set1_pd(ray_d.z);
            const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
            const double w_j = load_source_weight(sources.weight, j);
            const __m256d wv = _mm256_set1_pd(w_j);
            const tenuon::core::Index dst_col = scatter
                ? static_cast<tenuon::core::Index>(sources.col_index[j])
                : j;

            for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                const tenuon::core::Index k = v * 4;
                const __m256d rc2 = avx2_load_rc2_vec(rc2_j, i_base + k, j, sources.src_group, target_core);
                __m256d vx, vy, vz;
                avx2_eval_open_polyline_scully(
                    _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                    verts_j, sources.n_verts, dx, dy, dz, rc2, include_segments, include_rays,
                    vx, vy, vz);
                const __m256d vn = avx2_dot3(
                    vx, vy, vz, _mm256_load_pd(nx + k), _mm256_load_pd(ny + k), _mm256_load_pd(nz + k));
                _mm256_store_pd(tmp, _mm256_mul_pd(wv, vn));
                if (scatter) {
                    out.at(i_base + k + 0, dst_col) += tmp[0];
                    out.at(i_base + k + 1, dst_col) += tmp[1];
                    out.at(i_base + k + 2, dst_col) += tmp[2];
                    out.at(i_base + k + 3, dst_col) += tmp[3];
                } else {
                    out.at(i_base + k + 0, dst_col) = tmp[0];
                    out.at(i_base + k + 1, dst_col) = tmp[1];
                    out.at(i_base + k + 2, dst_col) = tmp[2];
                    out.at(i_base + k + 3, dst_col) = tmp[3];
                }
            }
            for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                const double rc2_eff = effective_rc2(rc2_j, i_base + k, j, sources.src_group, target_core);
                const auto v_s = eval_biot_savart_open_polyline<double, Regularization::FiniteScully>(
                    {tx[k], ty[k], tz[k]}, verts_j, sources.n_verts, ray_d, rc2_eff,
                    include_segments, include_rays);
                const double val = w_j * (v_s.x * nx[k] + v_s.y * ny[k] + v_s.z * nz[k]);
                if (scatter) {
                    out.at(i_base + k, dst_col) += val;
                } else {
                    out.at(i_base + k, dst_col) = val;
                }
            }
        }
    });
#endif
}

void biot_savart_open_polyline_tensor_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    double* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    biot_savart_open_polyline_tensor_cpu<double>(
        targets, sources, target_core, out, include_segments, include_rays,
        Regularization::FiniteScully, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    validate_open_polyline_args(sources, include_rays);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0 || ns <= 0) {
        return;
    }

    const std::size_t poly_stride = static_cast<std::size_t>(sources.n_verts) * 3U;
    const std::size_t row_stride = static_cast<std::size_t>(ns) * 3U;
    constexpr tenuon::core::Index kTargetTile = 32;
    const tenuon::core::Index n_tiles = (nt + kTargetTile - 1) / kTargetTile;

    run_parallel_tiles(n_tiles, nt, ns, num_threads, [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * kTargetTile;
        const tenuon::core::Index tile_len =
            (i_base + kTargetTile <= nt) ? kTargetTile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        if (!include_segments && !include_rays) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                double* row_out = out + static_cast<std::size_t>(i_base + k) * row_stride;
                for (std::size_t c = 0; c < row_stride; ++c) {
                    row_out[c] = 0.0;
                }
            }
            return;
        }

        alignas(32) double tx[kTargetTile], ty[kTargetTile], tz[kTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto p = targets.load(i_base + k);
            tx[k] = p.x;
            ty[k] = p.y;
            tz[k] = p.z;
        }

        alignas(32) double ux[4], uy[4], uz[4];
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const double* verts_j = sources.vertices + static_cast<std::size_t>(j) * poly_stride;
            const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
            const __m256d dx = _mm256_set1_pd(ray_d.x);
            const __m256d dy = _mm256_set1_pd(ray_d.y);
            const __m256d dz = _mm256_set1_pd(ray_d.z);
            const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
            const double w_j = load_source_weight(sources.weight, j);
            const __m256d wv = _mm256_set1_pd(w_j);
            const std::size_t j_off = static_cast<std::size_t>(j) * 3U;

            for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                const tenuon::core::Index k = v * 4;
                const __m256d rc2 = avx2_load_rc2_vec(rc2_j, i_base + k, j, sources.src_group, target_core);
                __m256d vx, vy, vz;
                avx2_eval_open_polyline_scully(
                    _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                    verts_j, sources.n_verts, dx, dy, dz, rc2, include_segments, include_rays,
                    vx, vy, vz);
                _mm256_store_pd(ux, _mm256_mul_pd(vx, wv));
                _mm256_store_pd(uy, _mm256_mul_pd(vy, wv));
                _mm256_store_pd(uz, _mm256_mul_pd(vz, wv));
                for (int lane = 0; lane < 4; ++lane) {
                    double* dst = out + static_cast<std::size_t>(i_base + k + lane) * row_stride + j_off;
                    dst[0] = ux[lane];
                    dst[1] = uy[lane];
                    dst[2] = uz[lane];
                }
            }
            for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                const double rc2_eff = effective_rc2(rc2_j, i_base + k, j, sources.src_group, target_core);
                const auto v_s = eval_biot_savart_open_polyline<double, Regularization::FiniteScully>(
                    {tx[k], ty[k], tz[k]}, verts_j, sources.n_verts, ray_d, rc2_eff,
                    include_segments, include_rays) * w_j;
                double* dst = out + static_cast<std::size_t>(i_base + k) * row_stride + j_off;
                dst[0] = v_s.x;
                dst[1] = v_s.y;
                dst[2] = v_s.z;
            }
        }
    });
#endif
}

}  // namespace tenuon::ops::detail
