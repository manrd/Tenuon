// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Backend selection for the C++ unit tests.
// The tests run their GPU sections on the GPU backend that this build compiles
// (CUDA or ROCm) when that backend detects a device. Without a device, the tests
// run the CPU sections only.

#include "tenuon/core/config.hpp"

namespace tenuon::test {

/// Return the compiled GPU backend that detects a device, or Backend::Cpu.
[[nodiscard]] inline tenuon::core::Backend gpu_backend() noexcept {
    return tenuon::core::resolve_backend(tenuon::core::Backend::Auto);
}

/// Return true when a compiled GPU backend detects a device.
[[nodiscard]] inline bool has_gpu() noexcept {
    return tenuon::core::is_gpu_backend(gpu_backend());
}

/// Return a short label for the active GPU backend.
[[nodiscard]] inline const char* gpu_label() noexcept {
    switch (gpu_backend()) {
        case tenuon::core::Backend::Cuda:
            return "CUDA";
        case tenuon::core::Backend::Rocm:
            return "ROCm";
        default:
            return "none";
    }
}

}  // namespace tenuon::test
