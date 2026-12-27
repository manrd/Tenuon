// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

#include <concepts>
#include <type_traits>

#include "tenuon/core/config.hpp"

namespace tenuon::interact {

/// Floating-point scalar concept (float or double).
template <typename T>
concept FloatingReal = std::is_floating_point_v<T>;

/// Read-only indexable view exposing `Index size` and `load(Index)`.
template <typename View>
concept ReadableView = requires(const View& v, tenuon::core::Index i) {
    { v.size } -> std::convertible_to<tenuon::core::Index>;
    { v.load(i) };
};

/// Mutable indexable view exposing `Index size` and `store(Index, value)`.
template <typename View, typename Value>
concept WritableView = requires(const View& v, tenuon::core::Index i, const Value& val) {
    { v.size } -> std::convertible_to<tenuon::core::Index>;
    { v.store(i, val) };
};

/// Pairwise reduction functor: y_i = finalize(t_i, sum_j accumulate(acc, t_i, s_j)).
template <typename F>
concept PairwiseReduceFunctor = requires(
    const F& f,
    typename F::acc_type& acc,
    const typename F::target_type& t,
    const typename F::source_type& s) {
    typename F::target_type;
    typename F::source_type;
    typename F::acc_type;
    typename F::output_type;
    { f.zero() } -> std::same_as<typename F::acc_type>;
    { f.accumulate(acc, t, s) };
    { f.finalize(t, acc) } -> std::same_as<typename F::output_type>;
};

/// Pairwise scalar matrix-entry functor: M_{ij} = entry(t_i, s_j).
template <typename F, typename Real>
concept PairwiseAssembleFunctor = FloatingReal<Real> && requires(
    const F& f,
    const typename F::target_type& t,
    const typename F::source_type& s) {
    typename F::target_type;
    typename F::source_type;
    { f.entry(t, s) } -> std::convertible_to<Real>;
};

/// Fused dual-matrix entry functor computing two matrix entries in a single pass.
template <typename F, typename Real>
concept DualAssembleFunctor = FloatingReal<Real> && requires(
    const F& f,
    const typename F::target_type& t,
    const typename F::source_type& s,
    Real& out_a,
    Real& out_b) {
    typename F::target_type;
    typename F::source_type;
    { f.entries(t, s, out_a, out_b) };
};

/// Hook of tiled_reduce() and tiled_assemble() on ROCm. A functor can have its own kernel for some
/// operands. An overload for the type of the functor, in the namespace of the functor, launches
/// this kernel and returns true. Only the launch functions of GPU translation units call the hook,
/// so tiled_reduce() and tiled_assemble() are equal in all translation units.
template <typename Functor, typename... Operands>
[[nodiscard]] constexpr bool launch_own_kernel(const Functor&, const Operands&...) noexcept {
    return false;
}

}  // namespace tenuon::interact
