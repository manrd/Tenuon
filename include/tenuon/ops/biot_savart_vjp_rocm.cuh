// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Reverse-mode kernel of the masked open-polyline operator for AMD RDNA GPUs.
//
// The kernel keeps the data flow of vjp_tiled_kernel in biot_savart_vjp.cuh: one lane per
// source, a loop over a slice of the targets, and partial sums for each block that
// vjp_target_finish_kernel and vjp_source_finish_kernel add in a fixed order. Five changes
// reduce its time:
//   - The compact forms of biot_savart_vjp_forms.hpp share the node data of a path.
//   - The gradient sums of a source and the node data of a pair never leave the block.
//   - The sums over the lanes of a wave use one tree for all components. A step gives one
//     half of the components to each lane of a pair, so eight components need eight
//     additions and not forty.
//   - The lanes of a wave exchange the sums of a leg chain. A chain that leaves the wave
//     costs one more evaluation of the legs for each group of 32 sources behind the wave.
//   - In a small float64 problem the four waves of a block have the same 32 sources and
//     different targets. With 128 sources for each block, most waves of the last block would
//     have no source.
//
// A leg with a coincident node, or with a distance or a core radius outside the range of the
// compact forms, uses eval_seg_scully_vjp or eval_ray_scully_vjp in a second pass over the
// target group. The order of all additions is fixed, so the results are repeatable.
//
// vjp_finish_kernel adds the partial sums with one lane for each output value. Small problems
// have many target slices, so one lane for all components of a source took most of the time.

#include <cstdint>
#include <type_traits>

#include "tenuon/ops/biot_savart_fixed.cuh"
#include "tenuon/ops/biot_savart_vjp_forms.hpp"
#include "tenuon/ops/partial_sums.cuh"

#if TENUON_ROCM_DEVICE_COMPILATION

namespace tenuon::ops::detail {

/// Optional parts of a path: none, the leg nodes, or the leg nodes and the leg chains.
enum class PathKind { Plain, Nodes, Chain };

/// Threads of a block: one wave on each SIMD unit of a workgroup processor.
inline constexpr int kVjpBlock = 128;
/// Sources of a block of a small problem. The four waves then have the same sources and
/// different targets.
inline constexpr int kVjpSmallTile = 32;

/// Value of the partner lane, whose number differs in the bits of MASK (1, 2, 4 or 8).
template <unsigned int MASK, typename Real>
__device__ TENUON_FORCEINLINE Real partner_value(Real v) noexcept {
#if TENUON_FIXED_POINT_F64
    // Control value of the lane pattern "row, exclusive or with MASK".
    constexpr unsigned int kControl = 0x160U + MASK;
    if constexpr (sizeof(Real) == sizeof(double)) {
        const std::uint64_t b = __builtin_bit_cast(std::uint64_t, v);
        const int lo = static_cast<int>(static_cast<std::uint32_t>(b));
        const int hi = static_cast<int>(static_cast<std::uint32_t>(b >> 32));
        const auto l = static_cast<std::uint32_t>(__builtin_amdgcn_update_dpp(lo, lo, kControl, 0xF, 0xF, true));
        const auto h = static_cast<std::uint32_t>(__builtin_amdgcn_update_dpp(hi, hi, kControl, 0xF, 0xF, true));
        return __builtin_bit_cast(Real, (static_cast<std::uint64_t>(h) << 32) | l);
    } else {
        const int b = __builtin_bit_cast(int, v);
        return __builtin_bit_cast(Real, __builtin_amdgcn_update_dpp(b, b, kControl, 0xF, 0xF, true));
    }
#else
    return v;
#endif
}

/// Sums over the two groups of 16 lanes. Lane l receives the sum of component l % 8. All
/// lanes of the wave must make this call.
template <typename Real>
__device__ TENUON_FORCEINLINE Real transposed_row_sums(const Real (&v)[8]) noexcept {
    const int lane = static_cast<int>(threadIdx.x);
    const bool b0 = (lane & 1) != 0;
    const bool b1 = (lane & 2) != 0;
    const bool b2 = (lane & 4) != 0;
    Real a[4];
    TENUON_UNROLL
    for (int k = 0; k < 4; ++k) {
        a[k] = (b0 ? v[2 * k + 1] : v[2 * k]) + partner_value<1U>(b0 ? v[2 * k] : v[2 * k + 1]);
    }
    const Real c0 = (b1 ? a[1] : a[0]) + partner_value<2U>(b1 ? a[0] : a[1]);
    const Real c1 = (b1 ? a[3] : a[2]) + partner_value<2U>(b1 ? a[2] : a[3]);
    const Real s = (b2 ? c1 : c0) + partner_value<4U>(b2 ? c0 : c1);
    return s + partner_value<8U>(s);
}

/// Data of one source. The hot loop reads the nodes from registers. The numbers that it reads
/// one time for each target are in shared memory (one row for each thread).
template <typename Real, PathKind KIND>
struct VjpSource {
    using V3 = tenuon::core::Vec3<Real>;
    static constexpr bool kNodes = KIND != PathKind::Plain;
    static constexpr bool kChain = KIND == PathKind::Chain;

    /// Rows of the shared integers: group, own number, edges and matrix column.
    enum Id { GROUP, OWN, EDGE_A, EDGE_B, COLUMN, EDGE_KA, EDGE_KB };
    static constexpr int kIds = kNodes ? 7 : 5;
    /// Legs in the order of the cells L_AB to L_KB.
    enum Length { AB, A, B, KA, KB };
    /// Rows of the shared real numbers: weight, squared lengths of the legs, and ends of the
    /// leg chain.
    static constexpr int kChainEnds = kNodes ? 6 : 4;
    static constexpr int kReals = kChain ? 12 : kChainEnds;

    V3 a, b, at, bt, d;
    V3 ak, bk;
    Real rc2;
    bool is_node;
    int thread;
    std::int64_t (*ids)[kVjpBlock];
    Real (*reals)[kVjpBlock];

    __device__ TENUON_FORCEINLINE void load(const MaskedPolylineView<Real>& s, tenuon::core::Index j) noexcept {
        a = s.load_vec3(s.seg_a, j);
        b = s.load_vec3(s.seg_b, j);
        at = s.load_vec3(s.end_a, j);
        bt = s.load_vec3(s.end_b, j);
        d = s.load_vec3(s.ray_dir, j);
        is_node = kNodes && s.load_has_node(j);
        ak = is_node ? s.load_vec3(s.node_a, j) : at;
        bk = is_node ? s.load_vec3(s.node_b, j) : bt;
        const V3 ae = (kChain && is_node) ? s.load_vec3(s.chain_end_a, j) : at;
        const V3 be = (kChain && is_node) ? s.load_vec3(s.chain_end_b, j) : bt;
        rc2 = s.src_rc2[j];
        ids[GROUP][thread] = s.has_group() ? s.load_group(j) : 0;
        ids[OWN][thread] = s.load_id(j);
        ids[EDGE_A][thread] = s.load_edge_a(j);
        ids[EDGE_B][thread] = s.load_edge_b(j);
        ids[COLUMN][thread] = s.load_col(j);
        if constexpr (kNodes) {
            ids[EDGE_KA][thread] = s.load_edge_ka(j);
            ids[EDGE_KB][thread] = s.load_edge_kb(j);
        }
        reals[0][thread] = (s.weight != nullptr) ? s.weight[j] : Real(1);
        store_length(AB, a, b);
        store_length(A, ak, a);
        store_length(B, b, bk);
        if constexpr (kNodes) {
            store_length(KA, ae, ak);
            store_length(KB, bk, be);
        }
        if constexpr (kChain) {
            store_vec3(kChainEnds, ae);
            store_vec3(kChainEnds + 3, be);
        }
    }

    [[nodiscard]] __device__ TENUON_FORCEINLINE std::int64_t id(Id row) const noexcept { return ids[row][thread]; }
    [[nodiscard]] __device__ TENUON_FORCEINLINE Real weight() const noexcept { return reals[0][thread]; }
    /// Squared length of a leg.
    [[nodiscard]] __device__ TENUON_FORCEINLINE Real length_sq(Length leg) const noexcept {
        return reals[1 + leg][thread];
    }
    /// Ends of the legs behind the leg nodes: the chain ends, or the ends of the path.
    [[nodiscard]] __device__ TENUON_FORCEINLINE V3 far_a() const noexcept {
        return kChain ? load_vec3(kChain ? kChainEnds : 0) : at;
    }
    [[nodiscard]] __device__ TENUON_FORCEINLINE V3 far_b() const noexcept {
        return kChain ? load_vec3(kChain ? kChainEnds + 3 : 0) : bt;
    }

private:
    __device__ TENUON_FORCEINLINE void store_length(Length leg, const V3& p, const V3& q) const noexcept {
        const V3 r = q - p;
        reals[1 + leg][thread] = fused_dot(r, r);
    }
    [[nodiscard]] __device__ TENUON_FORCEINLINE V3 load_vec3(int row) const noexcept {
        return {reals[row][thread], reals[row + 1][thread], reals[row + 2][thread]};
    }
    __device__ TENUON_FORCEINLINE void store_vec3(int row, const V3& v) const noexcept {
        reals[row][thread] = v.x;
        reals[row + 1][thread] = v.y;
        reals[row + 2][thread] = v.z;
    }
};

/// Cells of the gradient sums of a source in shared memory. The first 29 cells have the order
/// of vjp_slot_refs. The factors of the leg vectors (see add_segment_vjp) follow the last
/// used cell.
template <PathKind KIND>
struct VjpCells {
    static constexpr int A = 0, B = 3, AT = 6, BT = 9, D = 12, CORE = 15, WEIGHT = 16;
    static constexpr int AK = 17, BK = 20, AE = 23, BE = 26;
    static constexpr int L_AB = (KIND == PathKind::Plain) ? 17 : (KIND == PathKind::Nodes) ? 23 : 29;
    static constexpr int L_A = L_AB + 1, L_B = L_AB + 2, L_KA = L_AB + 3, L_KB = L_AB + 4;
    static constexpr int COUNT = (KIND == PathKind::Plain) ? L_B + 1 : L_KB + 1;
};

/// Gradient sums of one source (one thread). They stay in shared memory: the pair arithmetic
/// needs the registers, and a sum over the targets costs one read and one write for 32 clocks
/// of float64 arithmetic.
template <typename Real>
struct VjpSourceSums {
    using V3 = tenuon::core::Vec3<Real>;
    Real (*cells)[kVjpBlock];
    int thread;

    __device__ TENUON_FORCEINLINE void add(int c, Real v) const noexcept { cells[c][thread] += v; }
    __device__ TENUON_FORCEINLINE void add(int c, const V3& v) const noexcept {
        cells[c][thread] += v.x;
        cells[c + 1][thread] += v.y;
        cells[c + 2][thread] += v.z;
    }
    __device__ TENUON_FORCEINLINE void subtract(int c, const V3& v) const noexcept {
        cells[c][thread] -= v.x;
        cells[c + 1][thread] -= v.y;
        cells[c + 2][thread] -= v.z;
    }
    [[nodiscard]] __device__ TENUON_FORCEINLINE V3 load(int c) const noexcept {
        return {cells[c][thread], cells[c + 1][thread], cells[c + 2][thread]};
    }
    __device__ TENUON_FORCEINLINE void store(int c, const V3& v) const noexcept {
        cells[c][thread] = v.x;
        cells[c + 1][thread] = v.y;
        cells[c + 2][thread] = v.z;
    }
};

/// Result of a pair for the sums of the target and for the leg chains. The velocities are
/// multiplied by 4 pi.
template <typename Real>
struct VjpPairResult {
    using V3 = tenuon::core::Vec3<Real>;
    V3 g_pos = V3::zero(), v_side = V3::zero(), v_rest = V3::zero();
    Real core = Real(0);
};

/// Legs of a path in the order a-b, end-a, b-end, chain end-end and end-chain end, then the
/// rays from the ends b and a. A bit of the mask is set when the target sees the leg.
struct VjpLegs {
    static constexpr unsigned int AB = 1U, A = 2U, B = 4U, KA = 8U, KB = 16U, RAY_B = 32U, RAY_A = 64U;
    unsigned int mask;
};

/// True for a core radius that the compact forms can use: zero, or a value in their range.
template <typename Real>
[[nodiscard]] __device__ TENUON_FORCEINLINE bool vjp_core_usable(Real rc2) noexcept {
    return vjp_in_range(rc2) != 0U || rc2 == Real(0);
}

/// Bits of the path nodes that the compact forms cannot use for a target.
template <PathKind KIND>
struct VjpNodeBits {
    static constexpr unsigned int A = 1U, B = 2U, AT = 4U, BT = 8U, ALL = 0xffU;
    static constexpr unsigned int AK = (KIND == PathKind::Plain) ? AT : 16U;
    static constexpr unsigned int BK = (KIND == PathKind::Plain) ? BT : 32U;
    static constexpr unsigned int AE = (KIND == PathKind::Chain) ? 64U : AT;
    static constexpr unsigned int BE = (KIND == PathKind::Chain) ? 128U : BT;
};

/// Node at x for the target p. A node outside the range of the compact forms gives a node
/// with finite values and sets its bit.
template <typename Real>
[[nodiscard]] __device__ TENUON_FORCEINLINE PathNode<Real> target_node(
    const tenuon::core::Vec3<Real>& p, const tenuon::core::Vec3<Real>& x, unsigned int bit,
    unsigned int& unusable) noexcept {
    auto r = p - x;
    const Real d = fused_dot(r, r);
    const bool ok = vjp_in_range(d) != 0U;
    unusable |= ok ? 0U : bit;
    r = {ok ? r.x : Real(0), ok ? r.y : Real(0), ok ? r.z : Real(0)};
    return make_path_node(r, ok ? d : Real(1));
}

/// Position p for the next node of a path. The compiler cannot start the arithmetic of this
/// node before it has the value `previous`. Without this order it starts all nodes of the path
/// at once, and the registers cannot hold them.
template <typename Real>
[[nodiscard]] __device__ TENUON_FORCEINLINE tenuon::core::Vec3<Real> next_position(
    tenuon::core::Vec3<Real> p, [[maybe_unused]] Real previous) noexcept {
#if TENUON_FIXED_POINT_F64
    __asm__("" : "+v"(p.x), "+v"(p.y), "+v"(p.z) : "v"(previous));
#endif
    return p;
}

/// Add the gradient of a node to the sums of the target and of the source.
template <typename Real>
__device__ TENUON_FORCEINLINE void close_node(
    const PathNode<Real>& n, const NodeAdjoint<Real>& g, const VjpSourceSums<Real>& acc,
    int cell, tenuon::core::Vec3<Real>& g_pos) noexcept {
    const auto v = g.value(n);
    g_pos += v;
    acc.subtract(cell, v);
}

/// True when a segment is far enough relative to its length that r_a x r_b could
/// suffer cancellation (|r_s| > 16 |r_0|, i.e. min(|r_a|^2, |r_b|^2) > 256 |r_0|^2).
/// Such legs are routed to vjp_pair_reference, which uses r_0 x r_s directly.
template <typename Real>
[[nodiscard]] __device__ TENUON_FORCEINLINE bool vjp_is_short_far(
    Real d0, Real d1, Real length_sq) noexcept {
    return (d0 < d1 ? d0 : d1) > Real(256) * length_sq;
}

/// Legs of a pair that the compact forms cannot evaluate, because a node or the core radius is
/// outside their range, or because a segment leg is short and far (r_a x r_b would cancel).
/// The function uses the reference forms of biot_savart_vjp.cuh, one leg after the other.
template <typename Real, PathKind KIND>
__device__ TENUON_FORCEINLINE void vjp_pair_reference(
    const tenuon::core::Vec3<Real>& p, const VjpSource<Real, KIND>& s, unsigned int legs, Real rc2,
    const tenuon::core::Vec3<Real>& u, const tenuon::core::Vec3<Real>& u_side,
    const VjpSourceSums<Real>& acc, VjpPairResult<Real>& out) noexcept {
    using V3 = tenuon::core::Vec3<Real>;
    using Cell = VjpCells<KIND>;
    using Source = VjpSource<Real, KIND>;
    using Leg = VjpLegs;
    constexpr bool kNodes = KIND != PathKind::Plain;
    constexpr bool kChain = KIND == PathKind::Chain;
    constexpr int kCellAk = kNodes ? Cell::AK : Cell::AT;
    constexpr int kCellBk = kNodes ? Cell::BK : Cell::BT;
    constexpr int kCellAe = kChain ? Cell::AE : Cell::AT;
    constexpr int kCellBe = kChain ? Cell::BE : Cell::BT;
    const Real four_pi = Real(4) * tenuon::core::Math<Real>::pi();
    const bool core_ok = vjp_core_usable(rc2);
    const auto dist_sq = [&](const V3& x) {
        const V3 r = p - x;
        return fused_dot(r, r);
    };
    #pragma unroll 1
    for (unsigned int leg = 1U; leg <= Leg::RAY_A; leg <<= 1) {
        if ((legs & leg) == 0U) {
            continue;
        }
        V3 x0 = s.a, x1 = s.b;
        int c0 = Cell::A, c1 = Cell::B;
        if (leg == Leg::A) {
            x0 = s.ak, x1 = s.a, c0 = kCellAk, c1 = Cell::A;
        } else if (leg == Leg::B) {
            x0 = s.b, x1 = s.bk, c0 = Cell::B, c1 = kCellBk;
        } else if (leg == Leg::KA) {
            x0 = s.far_a(), x1 = s.ak, c0 = kCellAe, c1 = kCellAk;
        } else if (leg == Leg::KB) {
            x0 = s.bk, x1 = s.far_b(), c0 = kCellBk, c1 = kCellBe;
        } else if (leg == Leg::RAY_B) {
            x0 = s.bt, x1 = s.bt, c0 = Cell::BT, c1 = Cell::D;
        } else if (leg == Leg::RAY_A) {
            x0 = s.at, x1 = s.at, c0 = Cell::AT, c1 = Cell::D;
        }
        const Real d0 = dist_sq(x0);
        const Real d1 = dist_sq(x1);
        const bool ok = core_ok && vjp_in_range(d0) != 0U && vjp_in_range(d1) != 0U;
        if (ok) {
            if (leg >= Leg::RAY_B) {
                if constexpr (sizeof(Real) == sizeof(double)) {
                    const V3 r = p - x0;
                    const Real s_dot = fused_dot(s.d, r);
                    const V3 c = fused_cross(s.d, r);
                    const Real z = ((s_dot < Real(0)) ? d0 : fused_dot(c, c)) + rc2;
                    if (!(z > vjp_floor<Real>() && !vjp_rcp_in_range(z))) {
                        continue;
                    }
                } else {
                    continue;
                }
            } else {
                Real len_sq = s.length_sq(Source::AB);
                if (leg == Leg::A) {
                    len_sq = s.length_sq(Source::A);
                } else if (leg == Leg::B) {
                    len_sq = s.length_sq(Source::B);
                } else if constexpr (kNodes) {
                    if (leg == Leg::KA) {
                        len_sq = s.length_sq(Source::KA);
                    } else if (leg == Leg::KB) {
                        len_sq = s.length_sq(Source::KB);
                    }
                }
                bool z_oob = false;
                if constexpr (sizeof(Real) == sizeof(double)) {
                    const V3 ra = p - x0;
                    const V3 rb = p - x1;
                    const Real t = fused_dot(ra, rb);
                    const bool before = d0 < t;
                    const bool after = !before && (d1 < t);
                    const bool outside = before || after;
                    const Real scale = outside ? Real(1) : len_sq;
                    const V3 c = fused_cross(ra, rb);
                    const Real x = outside ? (before ? d0 : d1) : fused_dot(c, c);
                    const Real z = tenuon::core::Math<Real>::mul_add(rc2, scale, x);
                    z_oob = (z > vjp_floor<Real>()) && !vjp_rcp_in_range(z);
                }
                if (!vjp_is_short_far(d0, d1, len_sq) && !z_oob) {
                    continue;
                }
            }
        }
        V3 g0 = V3::zero(), g1 = V3::zero(), g_pos = V3::zero();
        Real core = Real(0);
        if (leg >= Leg::RAY_B) {
            const Real sign = (leg == Leg::RAY_B) ? Real(1) : Real(-1);
            const V3 v = eval_ray_scully_vjp(p, x0, s.d, rc2, vjp_floor<Real>(), u * sign, g_pos, g0, g1, core);
            out.v_rest += v * (sign * four_pi);
        } else {
            const bool rest = !kChain || leg == Leg::AB;
            const V3 v = eval_seg_scully_vjp(
                p, x0, x1, rc2, vjp_floor<Real>(), rest ? u : u_side, g_pos, g0, g1, core);
            out.v_rest += v * (rest ? four_pi : Real(0));
            out.v_side += v * (rest ? Real(0) : four_pi);
        }
        acc.add(c0, g0);
        acc.add(c1, g1);
        acc.add(Cell::CORE, core);
        out.g_pos += g_pos;
        out.core += core;
    }
}

/// Compact hot-path segment VJP matching the pre-short-far register footprint (0 spills
/// across all RDNA and CDNA targets). Short-far legs where r_a x r_b could cancel are
/// skipped here and routed to vjp_pair_reference, which uses r_0 x r_s directly.
template <typename Real>
__device__ TENUON_FORCEINLINE void add_segment_vjp_compact(
    const PathNode<Real>& a, const PathNode<Real>& b, Real length_sq, const CoreRadius<Real>& rc,
    unsigned int leg, bool active, unsigned int& off, const tenuon::core::Vec3<Real>& u,
    NodeAdjoint<Real>& ga, NodeAdjoint<Real>& gb, PairSums<Real>& sums, Real& g_length) noexcept {
    using M = tenuon::core::Math<Real>;
    const auto c = fused_cross(a.r, b.r);
    const Real t = fused_dot(a.r, b.r);
    const Real cc = fused_dot(c, c);
    const bool before = a.d < t;
    const bool after = !before & (b.d < t);
    const bool outside = before | after;
    const bool acute = !(t < Real(0));
    const Real e = M::mul_add(a.n, b.n, M::abs(t));
    const Real scale = outside ? Real(1) : length_sq;
    const Real x = outside ? (before ? a.d : b.d) : cc;
    const Real z = M::mul_add(rc.c, scale, x);
    const bool z_pos = z > vjp_floor<Real>();
    const bool bad = vjp_is_short_far(a.d, b.d, length_sq) || (z_pos && !vjp_rcp_in_range(z));
    off |= (active & bad) ? (leg << 8) : 0U;
    const Real ie = vjp_reciprocal(e);
    const Real iz = ((active & !bad) & z_pos) ? vjp_reciprocal(z) : Real(0);

    const Real gk = fused_dot(u, c);
    const Real j = a.i + b.i;
    const Real q = (acute ? ie : e) * iz;
    const Real qx = acute ? q * x : q;
    const Real gj = gk * j;
    const Real k = j * qx;
    const Real phi = gj * qx;
    const Real psi = gk * qx;
    const Real chi = phi * ie;
    const Real w = gj * q * iz;
    const Real theta = acute ? w * x : w;
    const Real f = w * (acute ? rc.twice * scale : Real(-2));

    const Real chi_t = acute ? chi : -chi;
    ga.s += psi;
    gb.s += psi;
    ga.t = M::mul_add(chi_t, b.n, ga.t);
    gb.t = M::mul_add(chi_t, a.n, gb.t);
    ga.e += before ? f : Real(0);
    gb.e += after ? f : Real(0);
    const Real fc = outside ? Real(0) : f;
    const auto gc = fused_axpy(u, k, c * fc);
    ga.g = fused_cross_add(b.r, gc, fused_axpy(b.r, -chi, ga.g));
    gb.g = fused_cross_add(gc, a.r, fused_axpy(a.r, -chi, gb.g));
    sums.v = fused_axpy(c, k, sums.v);
    sums.core = M::mul_add(-theta, scale, sums.core);
    g_length = M::mul_add(outside ? Real(0) : -theta, rc.twice, g_length);
}

/// Values and gradients of one pair. u and u_side are the adjoint vectors of the path and of
/// the side legs. Without leg chains, the velocity of the side legs is a part of v_rest. The
/// result is not zero when some legs need vjp_pair_reference. Such legs add nothing here.
template <typename Real, PathKind KIND>
[[nodiscard]] __device__ TENUON_FORCEINLINE unsigned int vjp_pair_compact(
    const tenuon::core::Vec3<Real>& p, const VjpSource<Real, KIND>& s, unsigned int legs, Real rc2,
    const tenuon::core::Vec3<Real>& u_full, const tenuon::core::Vec3<Real>& u_side_full,
    const VjpSourceSums<Real>& acc, VjpPairResult<Real>& out) noexcept {
    using V3 = tenuon::core::Vec3<Real>;
    using Node = PathNode<Real>;
    using Adjoint = NodeAdjoint<Real>;
    using Cell = VjpCells<KIND>;
    using Bit = VjpNodeBits<KIND>;
    using Source = VjpSource<Real, KIND>;
    using Leg = VjpLegs;
    constexpr bool kNodes = KIND != PathKind::Plain;
    constexpr bool kChain = KIND == PathKind::Chain;
    const Real scale = tenuon::core::Math<Real>::inv_4pi();
    const CoreRadius<Real> rc{rc2, rc2 + rc2};
    const V3 u = u_full * scale;
    const V3 u_side = kChain ? u_side_full * scale : u;
    // Nodes outside the range of the compact forms (bits 0..7); short-far and out-of-range z legs use bits 8..14.
    unsigned int off = vjp_core_usable(rc2) ? 0U : Bit::ALL;
    const auto sees = [&](unsigned int leg, unsigned int nodes) {
        return ((legs & leg) != 0U) & ((off & nodes) == 0U);
    };
    PairSums<Real> rest = PairSums<Real>::zero();
    PairSums<Real> side = PairSums<Real>::zero();
    PairSums<Real>& inner = kChain ? side : rest;
    V3 g_pos = V3::zero();
    const auto add_leg = [&](unsigned int leg, unsigned int nodes, const Node& n0, const Node& n1,
                             typename VjpSource<Real, KIND>::Length length,
                             const V3& adjoint, Adjoint& g0, Adjoint& g1, PairSums<Real>& sums, int cell) {
        Real g_length = Real(0);
        add_segment_vjp_compact(n0, n1, s.length_sq(length), rc, leg, sees(leg, nodes), off,
                                adjoint, g0, g1, sums, g_length);
        acc.add(cell, g_length);
    };

    // First end of the path. The ray starts at the same node as the first leg, except in a
    // path with leg chains.
    Node prev = target_node(p, s.at, Bit::AT, off);
    Adjoint g_prev = Adjoint::zero();
    {
        V3 g_dir = acc.load(Cell::D);
        add_ray_vjp<true>(prev, s.d, rc, sees(Leg::RAY_A, Bit::AT), u, g_prev, g_dir, rest, &off, Leg::RAY_A << 8);
        acc.store(Cell::D, g_dir);
    }
    int c_prev = Cell::AT;
    if constexpr (kChain) {
        close_node(prev, g_prev, acc, Cell::AT, g_pos);
        prev = target_node(next_position(p, g_pos.x), s.far_a(), Bit::AE, off);
        g_prev = Adjoint::zero();
        c_prev = Cell::AE;
    }
    if constexpr (kNodes) {
        const Node n_ak = target_node(next_position(p, kChain ? g_pos.x : g_prev.s), s.ak, Bit::AK, off);
        Adjoint g_ak = Adjoint::zero();
        add_leg(Leg::KA, Bit::AE | Bit::AK, prev, n_ak, Source::KA, u_side, g_prev, g_ak, inner, Cell::L_KA);
        close_node(prev, g_prev, acc, c_prev, g_pos);
        prev = n_ak;
        g_prev = g_ak;
        c_prev = Cell::AK;
    }
    {
        const Node n_a = target_node(next_position(p, kNodes ? g_pos.x : g_prev.s), s.a, Bit::A, off);
        Adjoint g_a = Adjoint::zero();
        add_leg(Leg::A, Bit::AK | Bit::A, prev, n_a, Source::A, u_side, g_prev, g_a, inner, Cell::L_A);
        close_node(prev, g_prev, acc, c_prev, g_pos);
        const Node n_b = target_node(next_position(p, g_pos.x), s.b, Bit::B, off);
        Adjoint g_b = Adjoint::zero();
        add_leg(Leg::AB, Bit::A | Bit::B, n_a, n_b, Source::AB, u, g_a, g_b, rest, Cell::L_AB);
        close_node(n_a, g_a, acc, Cell::A, g_pos);
        prev = target_node(next_position(p, g_pos.x), kNodes ? s.bk : s.bt, Bit::BK, off);
        g_prev = Adjoint::zero();
        add_leg(Leg::B, Bit::B | Bit::BK, n_b, prev, Source::B, u_side, g_b, g_prev, inner, Cell::L_B);
        close_node(n_b, g_b, acc, Cell::B, g_pos);
    }
    if constexpr (kNodes) {
        const Node n_be = target_node(next_position(p, g_pos.x), s.far_b(), Bit::BE, off);
        Adjoint g_be = Adjoint::zero();
        add_leg(Leg::KB, Bit::BK | Bit::BE, prev, n_be, Source::KB, u_side, g_prev, g_be, inner, Cell::L_KB);
        close_node(prev, g_prev, acc, Cell::BK, g_pos);
        prev = n_be;
        g_prev = g_be;
    }
    if constexpr (kChain) {
        close_node(prev, g_prev, acc, Cell::BE, g_pos);
        prev = target_node(next_position(p, g_pos.x), s.bt, Bit::BT, off);
        g_prev = Adjoint::zero();
    }
    {
        V3 g_dir = acc.load(Cell::D);
        add_ray_vjp<false>(prev, s.d, rc, sees(Leg::RAY_B, Bit::BT), u, g_prev, g_dir, rest, &off, Leg::RAY_B << 8);
        acc.store(Cell::D, g_dir);
    }
    close_node(prev, g_prev, acc, Cell::BT, g_pos);

    out.g_pos = g_pos;
    out.v_side = side.v;
    out.v_rest = rest.v;
    out.core = rest.core + side.core;
    acc.add(Cell::CORE, out.core);
    return off;
}

/// Chain links of the 32 sources of a wave. Bit l is set when source l continues on
/// source l + 1.
struct ChainLinks {
    std::uint32_t mask;
    // Number of chained sources before the first lane and behind the last lane.
    int before, behind;
};

/// Sum of v over a lane and all lanes that its chain reaches. UP = true follows the chain to
/// higher lanes, UP = false to lower lanes.
template <bool UP, typename Real>
__device__ TENUON_FORCEINLINE Real chain_sum(Real v, std::uint32_t links) noexcept {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    // Bit l of reach is set when lane l and the lane at the distance step belong to one chain.
    std::uint32_t reach = UP ? (links & 0x7fffffffU) : (links << 1);
    #pragma unroll 1
    for (int step = 1; step < 32 && reach != 0U; step <<= 1) {
        const Real other = tenuon_shfl(v, (UP ? lane + step : lane - step) & 31);
        v = ((reach >> lane) & 1U) != 0U ? v + other : v;
        reach &= UP ? (reach >> step) : (reach << step);
    }
    return v;
}

/// Single-pass VJP: every pair of source tile sx (TILE sources, one for each thread) and target
/// slice ty. With TILE = 128 a block evaluates one slice. With TILE = 32 each wave of the block
/// evaluates its own slice, so a small number of sources also fills the four SIMD units of a
/// workgroup processor. The layout of the partial sums is the layout of vjp_tiled_kernel.
template <typename Real, PathKind KIND, int TILE>
__global__ void __launch_bounds__(kVjpBlock) vjp_compact_kernel([[maybe_unused]] TiledVjpArgs<Real> by_value) {
#if TENUON_FIXED_POINT_F64
    using tenuon::core::Index;
    using V3 = tenuon::core::Vec3<Real>;
    using Cell = VjpCells<KIND>;
    using Leg = VjpLegs;
    using Source = VjpSource<Real, KIND>;
    constexpr int kSlots = 29;
    // Slices of a block, targets between two barriers, and partial sums of a target (two for
    // each wave).
    constexpr int kSlices = kVjpBlock / TILE;
    constexpr int kGroup = TILE / 8;
    constexpr int kParts = TILE / 16;
    constexpr bool kNodes = KIND != PathKind::Plain;
    constexpr bool kChain = KIND == PathKind::Chain;
    const TiledVjpArgs<Real>& args = tenuon::core::kernel_argument_block(by_value);
    __shared__ Real sh_sum[kSlices][kGroup][kParts][8];
    __shared__ Real sh_acc[Cell::COUNT][kVjpBlock];
    __shared__ Real sh_real[Source::kReals][kVjpBlock];
    __shared__ std::int64_t sh_id[Source::kIds][kVjpBlock];
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread & 31;
    const int wave_of_block = fixed::first_lane(thread >> 5);
    // The wave in its tile, the slice in the block, and the source in the tile.
    const int wave = (kSlices == 1) ? wave_of_block : 0;
    const int share = (kSlices == 1) ? 0 : wave_of_block;
    const int column = thread % TILE;
    const Index sx = static_cast<Index>(blockIdx.x);
    const Index ty = static_cast<Index>(blockIdx.y) * kSlices + share;
    const Index ns = args.sources.size;
    const Index nt = args.targets.size;
    const Index j = sx * TILE + column;
    const bool valid = j < ns;

    Source src;
    src.thread = thread;
    src.ids = sh_id;
    src.reals = sh_real;
    src.load(tenuon::core::reload_kernel_argument(args.sources), valid ? j : ns - 1);
    const VjpSourceSums<Real> acc{sh_acc, thread};
    #pragma unroll 1
    for (int c = 0; c < Cell::COUNT; ++c) {
        sh_acc[c][thread] = Real(0);
    }

    ChainLinks links{0U, 0, 0};
    if constexpr (kChain) {
        const MaskedPolylineView<Real>& s = tenuon::core::reload_kernel_argument(args.sources);
        links.mask = __builtin_amdgcn_ballot_w32(valid && j + 1 < ns && s.load_chain_next(j));
        const Index first = sx * TILE + wave * 32;
        // A wave behind the last source has no chain. Its first index must not be read.
        if (first < ns) {
            #pragma unroll 1
            while (first - links.before > 0 && s.load_chain_next(first - links.before - 1)) {
                ++links.before;
            }
        }
        if ((links.mask >> 31) != 0U) {
            links.behind = 1;
            #pragma unroll 1
            while (first + 32 + links.behind < ns && s.load_chain_next(first + 31 + links.behind)) {
                ++links.behind;
            }
        }
        links.before = fixed::first_lane(links.before);
        links.behind = fixed::first_lane(links.behind);
    }

    // The waves of a block can have different numbers of targets, but they make the same number
    // of steps, because each step has barriers. A slice behind the last target has no targets.
    const Index i0 = ty * args.slice;
    const Index i1 = (i0 + args.slice < nt) ? (i0 + args.slice) : nt;
    #pragma unroll 1
    for (Index g0 = i0; g0 < ((kSlices == 1) ? i1 : i0 + args.slice); g0 += kGroup) {
        const int count = (i1 - g0 < kGroup) ? static_cast<int>(i1 - g0) : kGroup;
        // One target. REFERENCE = false evaluates the pairs with the compact forms.
        // REFERENCE = true adds the legs that the compact forms cannot evaluate. The result is
        // true when a lane of the wave has such a leg.
        const auto add_target = [&]<bool REFERENCE>(int q, std::bool_constant<REFERENCE>) {
            const TiledVjpArgs<Real>& now = tenuon::core::reload_kernel_argument(args);
            const auto t = make_vjp_target_ctx(
                g0 + q, now.targets, now.sources, now.adj_matrix, now.n_cols, now.has_adj_matrix);
            const Real wf = (t.adj_row != nullptr) ? t.adj_row[src.id(Source::COLUMN)] : Real(1);
            const Real cij = valid ? wf * src.weight() : Real(0);
            Real c_side = cij;
            if constexpr (kChain) {
                // Weights of the chained sources in lower lanes and before the wave.
                Real head = Real(0);
                #pragma unroll 1
                for (int k0 = 0; k0 < links.before; k0 += 32) {
                    Real c = Real(0);
                    if (k0 + lane < links.before) {
                        const Index k = sx * TILE + wave * 32 - 1 - k0 - lane;
                        c = ((now.sources.weight != nullptr) ? now.sources.weight[k] : Real(1)) *
                            ((t.adj_row != nullptr) ? t.adj_row[now.sources.load_col(k)] : Real(1));
                    }
                    head += static_cast<Real>(fixed::wave_sum(static_cast<double>(c)));
                }
                c_side = chain_sum<false>((lane == 0) ? c_side + head : c_side, links.mask);
            }
            VjpPairResult<Real> pair;
            const bool other = t.use_cross && (t.tg != src.id(Source::GROUP));
            const Real rc2 = src.rc2 + (other ? t.tg_rc2 : Real(0));
            unsigned int off = 0U;
            if (valid) {
                // A leg between coincident nodes has no velocity and no gradient.
                unsigned int legs = Leg::RAY_A | Leg::RAY_B;
                legs |= (t.own != src.id(Source::OWN) && src.length_sq(Source::AB) > Real(0)) ? Leg::AB : 0U;
                legs |= (t.edge != src.id(Source::EDGE_A) && src.length_sq(Source::A) > Real(0)) ? Leg::A : 0U;
                legs |= (t.edge != src.id(Source::EDGE_B) && src.length_sq(Source::B) > Real(0)) ? Leg::B : 0U;
                if constexpr (kNodes) {
                    legs |= (src.is_node && t.edge != src.id(Source::EDGE_KA) && src.length_sq(Source::KA) > Real(0)) ? Leg::KA : 0U;
                    legs |= (src.is_node && t.edge != src.id(Source::EDGE_KB) && src.length_sq(Source::KB) > Real(0)) ? Leg::KB : 0U;
                }
                if constexpr (REFERENCE) {
                    vjp_pair_reference(t.p, src, legs, rc2, t.x * cij, t.x * c_side, acc, pair);
                } else {
                    off = vjp_pair_compact(t.p, src, legs, rc2, t.x * cij, t.x * c_side, acc, pair);
                }
            }
            V3 v = pair.v_rest;
            if constexpr (kChain) {
                // Velocities of the chained sources in higher lanes and behind the wave.
                V3 side = pair.v_side;
                if (!REFERENCE && links.behind > 0) {
                    V3 tail = V3::zero();
                    #pragma unroll 1
                    for (int k0 = 0; k0 < links.behind; k0 += 32) {
                        V3 leg = V3::zero();
                        if (k0 + lane < links.behind) {
                            leg = vjp_side_legs_fwd(t, now.sources, sx * TILE + wave * 32 + 32 + k0 + lane,
                                                    vjp_floor<Real>());
                        }
                        tail.x += static_cast<Real>(fixed::wave_sum(static_cast<double>(leg.x)));
                        tail.y += static_cast<Real>(fixed::wave_sum(static_cast<double>(leg.y)));
                        tail.z += static_cast<Real>(fixed::wave_sum(static_cast<double>(leg.z)));
                    }
                    if (lane == 31) {
                        side += tail * (Real(4) * tenuon::core::Math<Real>::pi());
                    }
                }
                v += V3{chain_sum<true>(side.x, links.mask), chain_sum<true>(side.y, links.mask),
                        chain_sum<true>(side.z, links.mask)};
            }
            acc.add(Cell::WEIGHT, wf * fused_dot(t.x, v));
            const V3 g_vec = v * cij;
            const Real part = transposed_row_sums<Real>(
                {pair.g_pos.x, pair.g_pos.y, pair.g_pos.z, g_vec.x, g_vec.y, g_vec.z,
                 other ? pair.core : Real(0), Real(0)});
            if ((lane & 8) == 0) {
                Real& cell = sh_sum[share][q][2 * wave + (lane >> 4)][lane & 7];
                cell = REFERENCE ? cell + part : part;
            }
            return __builtin_amdgcn_ballot_w32(off != 0U) != 0U;
        };
        unsigned int again = 0U;
        #pragma unroll 1
        for (int q = 0; q < count; ++q) {
            again |= add_target(q, std::false_type{}) ? (1U << q) : 0U;
        }
        if (again != 0U) [[unlikely]] {
            #pragma unroll 1
            for (int q = 0; q < count; ++q) {
                if (((again >> q) & 1U) != 0U) {
                    (void)add_target(q, std::true_type{});
                }
            }
        }
        // Each thread adds the parts of one component of one target. The volatile statement
        // keeps the address computation in the loop. Before the loop, it would use a vector
        // register while the pairs need all of them.
        __syncthreads();
        int cell = column;
        __asm__ volatile("" : "+v"(cell));
        const int q = cell >> 3;
        const int c = cell & 7;
        if (q < count && c < 7) {
            Real total = sh_sum[share][q][0][c];
            #pragma unroll 1
            for (int h = 1; h < kParts; ++h) {
                total += sh_sum[share][q][h][c];
            }
            if (c >= 3 && c < 6) {
                total *= tenuon::core::Math<Real>::inv_4pi();
            }
            args.tgt_part[(static_cast<std::size_t>(sx) * static_cast<std::size_t>(nt) +
                           static_cast<std::size_t>(g0 + q)) * 7U + static_cast<std::size_t>(c)] = total;
        }
        __syncthreads();
    }

    if (valid) {
        // The gradient of the squared length of a leg acts along the leg. The leg vector is
        // known since the start of the kernel, but it must not stay in registers until here.
        const auto add_leg = [&](const V3& p, const V3& q, int cell, int cp, int cq) {
            const Real factor = sh_acc[cell][thread];
            const V3 r = (next_position(q, factor) - p) * factor;
            acc.subtract(cp, r);
            acc.add(cq, r);
        };
        add_leg(src.a, src.b, Cell::L_AB, Cell::A, Cell::B);
        add_leg(src.ak, src.a, Cell::L_A, kNodes ? Cell::AK : Cell::AT, Cell::A);
        add_leg(src.b, src.bk, Cell::L_B, Cell::B, kNodes ? Cell::BK : Cell::BT);
        if constexpr (kNodes) {
            add_leg(src.far_a(), src.ak, Cell::L_KA, kChain ? Cell::AE : Cell::AT, Cell::AK);
            add_leg(src.bk, src.far_b(), Cell::L_KB, Cell::BK, kChain ? Cell::BE : Cell::BT);
            // Without leg nodes, the legs end at the ends of the path.
            if (!src.is_node) {
                acc.add(Cell::AT, acc.load(Cell::AK));
                acc.add(Cell::BT, acc.load(Cell::BK));
                acc.store(Cell::AK, V3::zero());
                acc.store(Cell::BK, V3::zero());
            }
        }
        sh_acc[Cell::WEIGHT][thread] *= tenuon::core::Math<Real>::inv_4pi();
    }
    if constexpr (kSlices > 1) {
        __syncthreads();
    }
    if (valid) {
        // Add the sums of the slices of the block. Each wave writes a part of the components.
        constexpr int kUsed = kChain ? 29 : (kNodes ? 23 : 17);
        const Index row = fixed::late_value(sx) * TILE + column;
        Real* dst = args.src_part + (static_cast<std::size_t>(blockIdx.y) * static_cast<std::size_t>(ns) +
                                     static_cast<std::size_t>(row)) * kSlots;
        #pragma unroll 1
        for (int c = share; c < kSlots; c += kSlices) {
            Real total = Real(0);
            if (c < kUsed) {
                total = sh_acc[c][column];
                #pragma unroll 1
                for (int k = 1; k < kSlices; ++k) {
                    total += sh_acc[c][k * TILE + column];
                }
            }
            dst[c] = total;
        }
    }
#endif
}

/// Arguments of vjp_finish_kernel.
template <typename Real>
struct VjpFinishArgs {
    tenuon::core::Index nt;
    tenuon::core::Index ns;
    tenuon::core::Index n_tiles;
    tenuon::core::Index n_slices;
    /// Gradient components of a source in use: 17, 23 (leg nodes) or 29 (leg chains).
    std::uint32_t columns;
    const Real* tgt_part;
    const Real* src_part;
    /// Output arrays: target, vector and core of the targets; the five vectors, the core and
    /// the weight of the sources; the two leg nodes and the two chain ends.
    Real* out[14];
};

/// Final sums of the path gradient. Each lane adds the partial sums of one output value.
template <typename Real>
__global__ void vjp_finish_kernel([[maybe_unused]] VjpFinishArgs<Real> by_value) {
#if TENUON_FIXED_POINT_F64
    constexpr std::uint32_t kTarget = 7U;
    constexpr std::uint32_t kSource = 29U;
    const VjpFinishArgs<Real>& args = tenuon::core::kernel_argument_block(by_value);
    std::uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t split = static_cast<std::uint32_t>(args.nt) * kTarget;
    const bool target = e < split;
    e -= target ? 0U : split;
    const std::uint32_t columns = target ? kTarget : args.columns;
    const std::uint32_t row = e / columns;
    const std::uint32_t c = e - row * columns;
    const std::uint32_t rows = static_cast<std::uint32_t>(target ? args.nt : args.ns);
    if (row >= rows) {
        return;
    }
    // Array and component of the column.
    std::uint32_t array = 0U;
    std::uint32_t k = 0U;
    std::uint32_t width = 3U;
    if (target) {
        array = c / 3U;
        k = c % 3U;
        width = (c == 6U) ? 1U : 3U;
    } else if (c == 15U || c == 16U) {
        array = c - 7U;
        width = 1U;
    } else {
        const std::uint32_t v = (c < 15U) ? c : c - 2U;
        array = v / 3U + ((c < 15U) ? 3U : 5U);
        k = v % 3U;
    }
    const std::uint32_t stride = target ? kTarget : kSource;
    const Real total = strided_sum((target ? args.tgt_part : args.src_part) + static_cast<std::size_t>(row) * stride + c,
                                   static_cast<std::size_t>(rows) * stride, target ? args.n_tiles : args.n_slices);
    Real* const out = args.out[array];
    if (out != nullptr) {
        out[static_cast<std::size_t>(row) * width + k] = total;
    }
#endif
}

/// Launch of vjp_compact_kernel for the parts of the path that the sources have.
template <typename Real, int TILE>
void launch_vjp_pairs(const TiledVjpArgs<Real>& args, const dim3& grid, tenuon::core::Stream::NativeHandle cs) {
    if (args.sources.has_chain()) {
        vjp_compact_kernel<Real, PathKind::Chain, TILE><<<grid, kVjpBlock, 0, cs>>>(args);
    } else if (args.sources.has_nodes()) {
        vjp_compact_kernel<Real, PathKind::Nodes, TILE><<<grid, kVjpBlock, 0, cs>>>(args);
    } else {
        vjp_compact_kernel<Real, PathKind::Plain, TILE><<<grid, kVjpBlock, 0, cs>>>(args);
    }
}

/// Launch of the path gradient on an RDNA GPU.
template <typename Real>
void launch_vjp_compact(
    const MaskedTargetView<Real>& targets,
    const MaskedPolylineView<Real>& sources,
    const Real* adj_matrix,
    tenuon::core::Index n_cols,
    bool has_adj_matrix,
    const PolylineVjpOut<Real>& out,
    const tenuon::core::Stream& stream) {
    const auto cs = stream.native_handle();
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    constexpr bool kDouble = sizeof(Real) == sizeof(double);
    const auto split = [&](std::int64_t tile) {
        const std::int64_t per_block = kVjpBlock / tile;
        return balanced_slices((nt + per_block - 1) / per_block, (ns + tile - 1) / tile,
                               tenuon::core::current_device_sm_count(), kDouble ? 0.5 : 8.0, kDouble ? 0.02 : 0.2);
    };
    RowSlices slices = split(kVjpBlock);
    std::int64_t tile = kVjpBlock;
    // The last tile of a small problem has few sources, so most waves of its blocks have no
    // work. Tiles of one wave avoid this. They need four times the memory for the partial sums
    // of the targets, so there is a limit (4 MiB). A float32 kernel gains nothing: the latency
    // of its instructions, and not their number, gives its time for a small problem.
    if constexpr (kDouble) {
        const RowSlices small = split(kVjpSmallTile);
        const std::int64_t values = (ns + kVjpSmallTile - 1) / kVjpSmallTile * nt * 7;
        if (small.time < 0.95 * slices.time && values <= (std::int64_t{4} << 20) / 8) {
            slices = small;
            tile = kVjpSmallTile;
        }
    }
    const std::int64_t n_tiles = (ns + tile - 1) / tile;
    tenuon::core::ScratchArena arena(stream.backend());
    auto tgt_part = arena.allocate<Real>(static_cast<std::size_t>(n_tiles) * static_cast<std::size_t>(nt) * 7U, stream);
    auto src_part = arena.allocate<Real>(static_cast<std::size_t>(slices.count) * static_cast<std::size_t>(ns) * 29U, stream);
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(slices.count));
    const TiledVjpArgs<Real> args{targets, sources, adj_matrix, n_cols, has_adj_matrix,
                                  static_cast<tenuon::core::Index>(slices.size), tgt_part.data(), src_part.data()};
    if constexpr (kDouble) {
        if (tile == kVjpSmallTile) {
            launch_vjp_pairs<Real, kVjpSmallTile>(args, grid, cs);
        }
    }
    if (tile == kVjpBlock) {
        launch_vjp_pairs<Real, kVjpBlock>(args, grid, cs);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
    const std::uint32_t columns = sources.has_chain() ? 29U : (sources.has_nodes() ? 23U : 17U);
    const VjpFinishArgs<Real> finish{
        nt, ns, static_cast<tenuon::core::Index>(n_tiles), static_cast<tenuon::core::Index>(slices.count), columns,
        tgt_part.data(), src_part.data(),
        {out.g_targets, out.g_vec, out.g_target_rc2, out.g_seg_a, out.g_seg_b, out.g_end_a, out.g_end_b, out.g_ray_dir,
         out.g_src_rc2, out.g_weight, out.g_node_a, out.g_node_b, out.g_chain_end_a, out.g_chain_end_b}};
    const std::int64_t values = 7 * static_cast<std::int64_t>(nt) + static_cast<std::int64_t>(columns) * ns;
    vjp_finish_kernel<Real><<<static_cast<int>((values + 127) / 128), 128, 0, cs>>>(finish);
    TENUON_GPU_CHECK(cudaGetLastError());
}

}  // namespace tenuon::ops::detail

#endif  // TENUON_ROCM_DEVICE_COMPILATION
