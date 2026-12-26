// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Clean-room C++20 CPU thread pool for parallel chunk execution without OpenMP
// runtime spin contention. Keeps <thread> and <atomic> out of this header so CUDA
// device translation units can include it cleanly.

#include <type_traits>
#include <utility>

#include "tenuon/core/config.hpp"

namespace tenuon::core {

/// Work partitioning schedule for CPU parallel loops.
enum class CpuSchedule : int {
    Static = 0,
    Dynamic = 1,
};

/// Return the default CPU worker team size (override if set, else OMP_NUM_THREADS or hardware concurrency).
int default_cpu_threads() noexcept;

/// Return the active default CPU worker team size (override if set, else auto).
int get_default_cpu_threads() noexcept;

/// Override the default CPU worker team size. Values <= 0 restore automatic detection.
void set_default_cpu_threads(int n) noexcept;

/// Return the raw CPU thread-count override (0 when automatic detection is active).
int get_default_cpu_threads_override() noexcept;

/// Enable or disable forced parallel execution on small CPU inputs (for testing).
void set_force_parallel(bool enable) noexcept;

/// Return True when forced parallel execution is enabled.
bool get_force_parallel() noexcept;

/// Execute fn(ctx, i) for i in [0, n_chunks) across up to num_threads threads.
/// Passing num_threads <= 0 uses default_cpu_threads().
void parallel_for_chunks(
    Index n_chunks,
    int num_threads,
    void (*fn)(void*, Index),
    void* ctx,
    CpuSchedule schedule = CpuSchedule::Static);

/// Stop and join all idle worker threads. Safe to call multiple times; the pool
/// restarts lazily if parallel_for_chunks is called again afterward.
void shutdown_cpu_pool() noexcept;

/// Convenience wrapper invoking fn(Index chunk_idx) across [0, n_chunks).
template <typename Fn>
inline void parallel_for(
    Index n_chunks,
    int num_threads,
    Fn&& fn,
    CpuSchedule schedule = CpuSchedule::Static) {
    if (n_chunks <= 0) {
        return;
    }
    using FnRef = std::remove_reference_t<Fn>;
    FnRef& fn_ref = fn;
    auto trampoline = [](void* raw_ctx, Index idx) {
        (*static_cast<FnRef*>(raw_ctx))(idx);
    };
    parallel_for_chunks(n_chunks, num_threads, trampoline, &fn_ref, schedule);
}

}  // namespace tenuon::core
