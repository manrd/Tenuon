// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/core/cpu_pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace tenuon::core {

namespace {

inline void cpu_pause() noexcept {
#if defined(_M_X64) || defined(__x86_64__)
    _mm_pause();
#endif
}

int parse_omp_num_threads() noexcept {
    int parsed = 0;
#ifdef _MSC_VER
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, "OMP_NUM_THREADS") == 0 && buf != nullptr) {
        char* end = nullptr;
        const long val = std::strtol(buf, &end, 10);
        if (end != buf && val > 0 && val <= 1024) {
            parsed = static_cast<int>(val);
        }
        std::free(buf);
    }
#else
    if (const char* env = std::getenv("OMP_NUM_THREADS")) {
        char* end = nullptr;
        const long val = std::strtol(env, &end, 10);
        if (end != env && val > 0 && val <= 1024) {
            parsed = static_cast<int>(val);
        }
    }
#endif
    return parsed;
}

int parse_spin_us() noexcept {
    int parsed = 0;
#ifdef _MSC_VER
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, "TENUON_CPU_SPIN_US") == 0 && buf != nullptr) {
        char* end = nullptr;
        const long val = std::strtol(buf, &end, 10);
        if (end != buf) {
            parsed = static_cast<int>(std::clamp<long>(val, 0L, 50000L));
        }
        std::free(buf);
    }
#else
    if (const char* env = std::getenv("TENUON_CPU_SPIN_US")) {
        char* end = nullptr;
        const long val = std::strtol(env, &end, 10);
        if (end != env) {
            parsed = static_cast<int>(std::clamp<long>(val, 0L, 50000L));
        }
    }
#endif
    return parsed;
}

int get_spin_us() noexcept {
    static const int kSpinUs = parse_spin_us();
    return kSpinUs;
}

int compute_default_threads() noexcept {
    if (const int env_threads = parse_omp_num_threads(); env_threads > 0) {
        return env_threads;
    }
    const unsigned int hw = std::thread::hardware_concurrency();
    return std::max(1, static_cast<int>(hw > 0U ? hw : 1U));
}

bool parse_force_parallel_env() noexcept {
    bool enabled = false;
#ifdef _MSC_VER
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, "TENUON_FORCE_PARALLEL") == 0 && buf != nullptr) {
        enabled = (buf[0] == '1' && buf[1] == '\0');
        std::free(buf);
    }
#else
    if (const char* env = std::getenv("TENUON_FORCE_PARALLEL")) {
        enabled = (env[0] == '1' && env[1] == '\0');
    }
#endif
    return enabled;
}

std::atomic<int> g_default_threads_override{0};

std::atomic<bool>& force_parallel_flag() noexcept {
    static std::atomic<bool> flag{parse_force_parallel_env()};
    return flag;
}

thread_local bool g_in_worker = false;

constexpr int kCallerSpinIters = 64;

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)  // Intentional cache-line padding.
#endif

struct alignas(64) WorkerSlot {
    std::atomic<std::uint64_t> run_epoch{0};
    std::thread thread;
};

class CpuPool {
public:
    CpuPool() = default;

    void execute(
        Index n_chunks,
        int eff_threads,
        CpuSchedule schedule,
        void (*fn)(void*, Index),
        void* ctx) {
        const int target_workers = static_cast<int>(
            std::min<std::int64_t>(std::max(1, eff_threads), static_cast<std::int64_t>(n_chunks))) - 1;
        if (target_workers <= 0) {
            for (Index i = 0; i < n_chunks; ++i) {
                fn(ctx, i);
            }
            return;
        }

        std::lock_guard<std::mutex> lock(dispatch_mu_);
        ensure_workers(target_workers);

        n_chunks_ = n_chunks;
        task_fn_ = fn;
        task_ctx_ = ctx;
        task_active_workers_ = target_workers;
        task_schedule_ = schedule;
        first_err_ = nullptr;
        stop_flag_.store(false, std::memory_order_relaxed);
        next_chunk_.store(0, std::memory_order_relaxed);
        active_done_.store(0, std::memory_order_relaxed);

        const std::uint64_t dispatch_epoch = ++epoch_val_;
        for (int w = 0; w < target_workers; ++w) {
            WorkerSlot* slot = workers_[static_cast<std::size_t>(w)].get();
            slot->run_epoch.store(dispatch_epoch, std::memory_order_release);
            slot->run_epoch.notify_one();
        }

        run_chunks_on_thread(0);

        for (int s = 0; s < kCallerSpinIters; ++s) {
            if (active_done_.load(std::memory_order_acquire) == target_workers) {
                break;
            }
            cpu_pause();
        }
        for (;;) {
            const int done = active_done_.load(std::memory_order_acquire);
            if (done == target_workers) {
                break;
            }
            active_done_.wait(done, std::memory_order_acquire);
        }

        task_fn_ = nullptr;
        task_ctx_ = nullptr;
        if (first_err_) {
            std::exception_ptr err = first_err_;
            first_err_ = nullptr;
            std::rethrow_exception(err);
        }
    }

    void shutdown() noexcept {
        std::lock_guard<std::mutex> lock(dispatch_mu_);
        if (workers_.empty()) {
            return;
        }
        stop_flag_.store(true, std::memory_order_release);
        const std::uint64_t stop_epoch = ++epoch_val_;
        for (auto& slot : workers_) {
            slot->run_epoch.store(stop_epoch, std::memory_order_release);
            slot->run_epoch.notify_one();
        }
        for (auto& slot : workers_) {
            if (slot->thread.joinable()) {
                slot->thread.join();
            }
        }
        workers_.clear();
        stop_flag_.store(false, std::memory_order_release);
    }

private:
    void ensure_workers(int needed) {
        while (static_cast<int>(workers_.size()) < needed) {
            const int worker_id = static_cast<int>(workers_.size());
            auto slot = std::make_unique<WorkerSlot>();
            WorkerSlot* raw_slot = slot.get();
            slot->thread = std::thread([this, raw_slot, worker_id]() {
                worker_loop(raw_slot, worker_id);
            });
            workers_.push_back(std::move(slot));
        }
    }

    void run_chunks_on_thread(int thread_id) noexcept {
        struct InWorkerGuard {
            bool prev;
            explicit InWorkerGuard() noexcept : prev(g_in_worker) { g_in_worker = true; }
            ~InWorkerGuard() noexcept { g_in_worker = prev; }
        } guard;
        const Index n = n_chunks_;
        void (*fn)(void*, Index) = task_fn_;
        void* ctx = task_ctx_;
        try {
            if (task_schedule_ == CpuSchedule::Static) {
                const Index total_threads = static_cast<Index>(task_active_workers_ + 1);
                const Index tid = static_cast<Index>(thread_id);
                const Index base = n / total_threads;
                const Index rem = n % total_threads;
                const Index begin = tid * base + std::min(tid, rem);
                const Index end = begin + base + ((tid < rem) ? 1 : 0);
                for (Index i = begin; i < end; ++i) {
                    fn(ctx, i);
                }
            } else {
                for (;;) {
                    const Index i = next_chunk_.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n) {
                        break;
                    }
                    fn(ctx, i);
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> err_lock(err_mu_);
            if (!first_err_) {
                first_err_ = std::current_exception();
            }
        }
    }

    void worker_loop(WorkerSlot* slot, int worker_id) noexcept {
        g_in_worker = true;
        const int spin_us = get_spin_us();
        std::uint64_t seen = 0;
        for (;;) {
            std::uint64_t cur = slot->run_epoch.load(std::memory_order_acquire);
            if (cur == seen && spin_us > 0) {
                const auto deadline =
                    std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
                for (;;) {
                    for (int s = 0; s < 256; ++s) {
                        cpu_pause();
                        cur = slot->run_epoch.load(std::memory_order_acquire);
                        if (cur != seen) {
                            break;
                        }
                    }
                    if (cur != seen || std::chrono::steady_clock::now() >= deadline) {
                        break;
                    }
                }
            }
            while (cur == seen) {
                slot->run_epoch.wait(seen, std::memory_order_acquire);
                cur = slot->run_epoch.load(std::memory_order_acquire);
            }
            seen = cur;
            if (stop_flag_.load(std::memory_order_acquire)) {
                return;
            }
            run_chunks_on_thread(worker_id + 1);
            const int prev = active_done_.fetch_add(1, std::memory_order_acq_rel);
            if (prev + 1 == task_active_workers_) {
                active_done_.notify_one();
            }
        }
    }

    std::mutex dispatch_mu_;
    alignas(64) std::atomic<Index> next_chunk_{0};
    alignas(64) std::atomic<int> active_done_{0};
    std::atomic<bool> stop_flag_{false};
    std::uint64_t epoch_val_{0};
    Index n_chunks_{0};
    void (*task_fn_)(void*, Index){nullptr};
    void* task_ctx_{nullptr};
    int task_active_workers_{0};
    CpuSchedule task_schedule_{CpuSchedule::Static};
    std::mutex err_mu_;
    std::exception_ptr first_err_{nullptr};
    std::vector<std::unique_ptr<WorkerSlot>> workers_;
};

#ifdef _MSC_VER
#pragma warning(pop)
#endif

CpuPool& get_pool() noexcept {
    // Immortal heap singleton so Windows DllMain never joins threads under loader lock.
    static CpuPool* pool = new CpuPool();
    return *pool;
}

}  // namespace

int default_cpu_threads() noexcept {
    const int override_val = g_default_threads_override.load(std::memory_order_relaxed);
    if (override_val > 0) {
        return override_val;
    }
    static const int kDefault = compute_default_threads();
    return kDefault;
}

int get_default_cpu_threads() noexcept {
    return default_cpu_threads();
}

void set_default_cpu_threads(int n) noexcept {
    const int clamped = (n > 0) ? std::min(n, 1024) : 0;
    g_default_threads_override.store(clamped, std::memory_order_relaxed);
}

int get_default_cpu_threads_override() noexcept {
    return g_default_threads_override.load(std::memory_order_relaxed);
}

void set_force_parallel(bool enable) noexcept {
    force_parallel_flag().store(enable, std::memory_order_relaxed);
}

bool get_force_parallel() noexcept {
    return force_parallel_flag().load(std::memory_order_relaxed);
}

void parallel_for_chunks(
    Index n_chunks,
    int num_threads,
    void (*fn)(void*, Index),
    void* ctx,
    CpuSchedule schedule) {
    if (n_chunks <= 0) {
        return;
    }
    if (fn == nullptr) {
        throw std::invalid_argument("parallel_for_chunks callback must not be null.");
    }
    const int eff_threads = (num_threads > 0) ? num_threads : default_cpu_threads();
    if (g_in_worker || n_chunks == 1 || eff_threads <= 1) {
        for (Index i = 0; i < n_chunks; ++i) {
            fn(ctx, i);
        }
        return;
    }
    get_pool().execute(n_chunks, eff_threads, schedule, fn, ctx);
}

void shutdown_cpu_pool() noexcept {
    get_pool().shutdown();
}

}  // namespace tenuon::core
