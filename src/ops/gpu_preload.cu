// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "gpu_preload.hpp"

#include <cstddef>

#include "tenuon/core/gpu_pool.hpp"
#include "tenuon/ops/dispatch.hpp"

namespace tenuon::ops {

#if TENUON_ROCM_ENABLED

void gpu_preload(const tenuon::core::Stream& stream) {
    tenuon::core::require_rocm_stream(stream, "gpu_preload");
#define TENUON_CALL_GPU_PRELOAD(unit) gpu_preload_##unit(stream);
    TENUON_FOR_EACH_GPU_UNIT(TENUON_CALL_GPU_PRELOAD)
#undef TENUON_CALL_GPU_PRELOAD
    (void)tenuon::core::current_device_sm_count();
    (void)tenuon::core::current_device_is_rdna();
    // Some operators need work memory, at most three blocks at a time. Three idle blocks of
    // 2 MiB in the pool serve the first calls, so these calls do not wait for the driver.
    if (tenuon::core::gpu_allocator() == tenuon::core::GpuAllocator::Pool) {
        constexpr std::size_t kBytes = std::size_t{2} << 20U;
        void* blocks[3] = {};
        std::size_t allocated = 0U;
        try {
            for (void*& block : blocks) {
                block = tenuon::core::detail::gpu_allocate(kBytes, stream.native_handle());
                ++allocated;
            }
        } catch (...) {
            for (std::size_t i = 0U; i < allocated; ++i) {
                tenuon::core::detail::gpu_free(blocks[i], stream.native_handle());
            }
            throw;
        }
        for (void* block : blocks) {
            tenuon::core::detail::gpu_free(block, stream.native_handle());
        }
    }
    stream.synchronize();
}

#endif

}  // namespace tenuon::ops
