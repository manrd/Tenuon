// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "gpu_preload.hpp"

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
    stream.synchronize();
}

#endif

}  // namespace tenuon::ops
