// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "dlpack_utils.hpp"
#include "tenuon/core/config.hpp"
#include "tenuon/core/cpu_pool.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/gpu_pool.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon_build_info.hpp"
#include "tenuon/ops/dispatch.hpp"

namespace nb = nanobind;

namespace tenuon::py {

namespace {

using BufferVariant = std::variant<
    tenuon::core::DeviceBuffer<float>,
    tenuon::core::DeviceBuffer<double>,
    tenuon::core::DeviceBuffer<std::int32_t>>;

struct PyDeviceBuffer {
    std::shared_ptr<BufferVariant> storage;
    std::vector<std::size_t> shape;
    std::string dtype_name;
    tenuon::core::Backend backend;
    int device_id = 0;
    tenuon::core::Stream::NativeHandle last_stream = nullptr;
    std::shared_ptr<tenuon::core::StreamControlBlock> last_stream_control;

    static std::size_t compute_numel(const std::vector<std::size_t>& shp) {
        if (shp.empty()) {
            return 1U;
        }
        std::size_t n = 1U;
        for (std::size_t d : shp) {
            if (d != 0U && n > (std::numeric_limits<std::size_t>::max() / d)) {
                throw std::overflow_error("DeviceBuffer shape product overflows size_t");
            }
            n *= d;
        }
        return n;
    }

    void record_stream(const tenuon::core::Stream& st) noexcept {
        if (tenuon::core::is_gpu_backend(backend) && st.is_valid_gpu()) {
            last_stream = st.native_handle();
            last_stream_control = st.alive_token();
        }
    }

    void ensure_unique_for_realloc(
        std::size_t new_cap,
        bool preserve,
        const tenuon::core::Stream& st) {
        if (new_cap <= capacity() || storage.use_count() <= 1) {
            return;
        }
        // Live DLPack views hold a reference to storage. Allocate a new backing
        // buffer so existing views keep their original memory valid.
        std::shared_ptr<BufferVariant> next;
        std::visit([&](const auto& old_buf) {
            using T = typename std::decay_t<decltype(old_buf)>::value_type;
            tenuon::core::DeviceBuffer<T> fresh(backend);
            fresh.reserve(new_cap, st);
            if (preserve && old_buf.size() > 0U && old_buf.data() != nullptr) {
                fresh.resize(old_buf.size(), st);
                if (backend == tenuon::core::Backend::Cpu) {
                    std::memcpy(fresh.data(), old_buf.data(), old_buf.nbytes());
                } else {
#if TENUON_GPU_ENABLED
                    TENUON_GPU_CHECK(cudaMemcpyAsync(
                        fresh.data(), old_buf.data(), old_buf.nbytes(),
                        cudaMemcpyDeviceToDevice, st.native_handle()));
#endif
                }
            }
            next = std::make_shared<BufferVariant>(std::move(fresh));
        }, *storage);
        storage = std::move(next);
    }

    PyDeviceBuffer(
        const std::vector<std::size_t>& init_shape,
        const std::string& dtype,
        std::size_t init_capacity,
        const std::string& backend_str,
        const tenuon::core::Stream* stream_ptr)
        : shape(init_shape),
          dtype_name(dtype),
          backend(tenuon::core::resolve_backend(parse_backend_name(backend_str))) {
        const std::size_t numel = compute_numel(shape);
        const std::size_t cap = (init_capacity > numel) ? init_capacity : numel;

        tenuon::core::Stream cpu_st(tenuon::core::Backend::Cpu);
        const tenuon::core::Stream& st = tenuon::core::is_gpu_backend(backend)
            ? resolve_gpu_stream_for_py(stream_ptr, backend, "DeviceBuffer::__init__")
            : cpu_st;

        if (dtype == "float32" || dtype == "f32") {
            dtype_name = "float32";
            auto buf = tenuon::core::DeviceBuffer<float>(backend);
            device_id = buf.device_id();
            if (cap > 0U) {
                buf.reserve(cap, st);
            }
            buf.resize(numel, st);
            buf.zero(st);
            storage = std::make_shared<BufferVariant>(std::move(buf));
        } else if (dtype == "float64" || dtype == "f64") {
            dtype_name = "float64";
            auto buf = tenuon::core::DeviceBuffer<double>(backend);
            device_id = buf.device_id();
            if (cap > 0U) {
                buf.reserve(cap, st);
            }
            buf.resize(numel, st);
            buf.zero(st);
            storage = std::make_shared<BufferVariant>(std::move(buf));
        } else if (dtype == "int32" || dtype == "i32") {
            dtype_name = "int32";
            auto buf = tenuon::core::DeviceBuffer<std::int32_t>(backend);
            device_id = buf.device_id();
            if (cap > 0U) {
                buf.reserve(cap, st);
            }
            buf.resize(numel, st);
            buf.zero(st);
            storage = std::make_shared<BufferVariant>(std::move(buf));
        } else {
            throw nb::value_error(
                ("Unsupported dtype '" + dtype + "'; expected 'float32', 'float64', or 'int32'").c_str());
        }
        record_stream(st);
    }

    [[nodiscard]] void* raw_data() const noexcept {
        return std::visit([](auto& buf) -> void* { return buf.data(); }, *storage);
    }

    [[nodiscard]] std::uintptr_t data_ptr() const noexcept {
        return reinterpret_cast<std::uintptr_t>(raw_data());
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return std::visit([](const auto& buf) -> std::size_t { return buf.size(); }, *storage);
    }

    [[nodiscard]] std::size_t capacity() const noexcept {
        return std::visit([](const auto& buf) -> std::size_t { return buf.capacity(); }, *storage);
    }

    [[nodiscard]] std::size_t nbytes() const noexcept {
        return std::visit([](const auto& buf) -> std::size_t { return buf.nbytes(); }, *storage);
    }

    [[nodiscard]] nb::dlpack::dtype dlpack_dtype() const noexcept {
        if (dtype_name == "float32") {
            return nb::dtype<float>();
        }
        if (dtype_name == "float64") {
            return nb::dtype<double>();
        }
        return nb::dtype<std::int32_t>();
    }

    [[nodiscard]] int dlpack_device_type() const noexcept {
        if (backend == tenuon::core::Backend::Cuda) {
            return nb::device::cuda::value;
        }
        if (backend == tenuon::core::Backend::Rocm) {
            return nb::device::rocm::value;
        }
        return nb::device::cpu::value;
    }

    void reserve(std::size_t new_cap, const tenuon::core::Stream* stream_ptr) {
        tenuon::core::Stream cpu_st(tenuon::core::Backend::Cpu);
        const tenuon::core::Stream& st = tenuon::core::is_gpu_backend(backend)
            ? resolve_gpu_stream_for_py(stream_ptr, backend, "DeviceBuffer::reserve")
            : cpu_st;
        ensure_unique_for_realloc(new_cap, /*preserve=*/true, st);
        std::visit([&](auto& buf) { buf.reserve(new_cap, st); }, *storage);
        record_stream(st);
    }

    void resize(const std::vector<std::size_t>& new_shape, const tenuon::core::Stream* stream_ptr) {
        const std::size_t new_numel = compute_numel(new_shape);
        tenuon::core::Stream cpu_st(tenuon::core::Backend::Cpu);
        const tenuon::core::Stream& st = tenuon::core::is_gpu_backend(backend)
            ? resolve_gpu_stream_for_py(stream_ptr, backend, "DeviceBuffer::resize")
            : cpu_st;
        ensure_unique_for_realloc(new_numel, /*preserve=*/true, st);
        std::visit([&](auto& buf) { buf.resize(new_numel, st); }, *storage);
        record_stream(st);
        shape = new_shape;
    }

    void copy_from(const nb::ndarray<nb::ro>& src, const tenuon::core::Stream* stream_ptr) {
        require_c_contiguous(src, "src");
        const auto src_backend = backend_from_dlpack(src, "src");
        if (src.dtype() != dlpack_dtype()) {
            throw nb::value_error("Source array dtype does not match DeviceBuffer dtype");
        }
        const bool dst_gpu = tenuon::core::is_gpu_backend(backend);
        const bool src_gpu = tenuon::core::is_gpu_backend(src_backend);
        if (dst_gpu && src_gpu && src.device_id() != device_id) {
            throw nb::value_error("Source array device_id does not match DeviceBuffer device_id");
        }
        std::vector<std::size_t> new_shape(src.ndim());
        for (std::size_t i = 0; i < src.ndim(); ++i) {
            new_shape[i] = src.shape(i);
        }
        const std::size_t numel = src.size();
        const void* src_ptr = src.data();

        const bool involves_gpu = dst_gpu || src_gpu;
        const auto gpu_backend = dst_gpu ? backend : src_backend;
        tenuon::core::Stream cpu_st(tenuon::core::Backend::Cpu);
        const tenuon::core::Stream& st = involves_gpu
            ? resolve_gpu_stream_for_py(stream_ptr, gpu_backend, "DeviceBuffer::copy_from")
            : cpu_st;

        {
            nb::gil_scoped_release release;
            const bool cpu_self_copy =
                (src_backend == tenuon::core::Backend::Cpu) &&
                (backend == tenuon::core::Backend::Cpu) &&
                (src_ptr != nullptr && src_ptr == raw_data()) &&
                (numel <= capacity());
            if (cpu_self_copy) {
                std::visit([&](auto& buf) { buf.resize(numel, st); }, *storage);
            } else {
                ensure_unique_for_realloc(numel, /*preserve=*/false, st);
                if (src_backend == tenuon::core::Backend::Cpu) {
                    std::visit([&](auto& buf) {
                        using T = typename std::decay_t<decltype(buf)>::value_type;
                        buf.copy_from_host(static_cast<const T*>(src_ptr), numel, st);
                    }, *storage);
                } else {
                    std::visit([&](auto& buf) {
                        buf.resize(numel, st);
#if TENUON_GPU_ENABLED
                        using T = typename std::decay_t<decltype(buf)>::value_type;
                        const cudaMemcpyKind kind = dst_gpu
                            ? cudaMemcpyDeviceToDevice
                            : cudaMemcpyDeviceToHost;
                        if (numel > 0U) {
                            const std::size_t bytes =
                                tenuon::core::checked_byte_size(numel, sizeof(T));
                            TENUON_GPU_CHECK(cudaMemcpyAsync(
                                buf.data(), src_ptr, bytes, kind, st.native_handle()));
                        }
#else
                        throw std::runtime_error(
                            "GPU backend (CUDA or ROCm) is not enabled in this build");
#endif
                    }, *storage);
                }
            }
            // When copying into a CPU buffer from GPU without an explicit stream, synchronize so
            // host reads observe completed transfer data.
            if (backend == tenuon::core::Backend::Cpu && src_gpu && stream_ptr == nullptr) {
                st.synchronize();
            }
        }
        record_stream(st);
        shape = std::move(new_shape);
    }

    void sync_for_dlpack_consumer(nb::object stream_obj) const {
#if TENUON_GPU_ENABLED
        if (!tenuon::core::is_gpu_backend(backend) || stream_obj.is_none()) {
            return;
        }
        const std::int64_t raw_val = nb::cast<std::int64_t>(stream_obj);
        if (raw_val == -1) {
            // DLPack sentinel: no synchronization requested.
            return;
        }
        cudaStream_t prod_handle = nullptr;
        if (last_stream != nullptr &&
            (!last_stream_control ||
             last_stream_control->alive.load(std::memory_order_acquire))) {
            prod_handle = last_stream;
        } else {
            prod_handle = tenuon::core::Stream::thread_blocking_gpu(backend).native_handle();
        }
        cudaStream_t consumer_stream = nullptr;
        if (raw_val == 0) {
            if (backend == tenuon::core::Backend::Rocm) {
                consumer_stream = nullptr;
            } else {
                return;
            }
        } else if (raw_val == 1) {
            consumer_stream = cudaStreamLegacy;
        } else if (raw_val == 2) {
            consumer_stream = cudaStreamPerThread;
        } else if (raw_val > 2) {
            consumer_stream = reinterpret_cast<cudaStream_t>(static_cast<std::uintptr_t>(raw_val));
        } else {
            return;
        }
        if (consumer_stream != prod_handle) {
            cudaEvent_t ev = nullptr;
            TENUON_GPU_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            const cudaError_t rec_err =
                tenuon::core::detail::gpu_record_event(ev, prod_handle);
            const cudaError_t wait_err =
                (rec_err == cudaSuccess) ? cudaStreamWaitEvent(consumer_stream, ev, 0) : rec_err;
            (void)cudaEventDestroy(ev);
            TENUON_GPU_CHECK(wait_err);
        }
#else
        (void)stream_obj;
#endif
    }

    nb::ndarray<> dlpack_view() const {
        auto* keep_alive = new std::shared_ptr<BufferVariant>(storage);
        nb::capsule owner(keep_alive, [](void* p) noexcept {
            delete static_cast<std::shared_ptr<BufferVariant>*>(p);
        });
        return nb::ndarray<>(
            raw_data(),
            shape.size(),
            shape.data(),
            owner,
            nullptr,
            dlpack_dtype(),
            dlpack_device_type(),
            device_id,
            'C');
    }
};

}  // namespace

void bind_core(nb::module_& m) {
    m.def("available_backends", []() {
        std::vector<std::string> list;
        list.emplace_back("cpu");
        if (tenuon::core::has_cuda_backend()) {
            list.emplace_back("cuda");
        }
        if (tenuon::core::has_rocm_backend()) {
            list.emplace_back("rocm");
        }
        return list;
    }, "Return list of available compute backends in this build.");

    m.def("cuda_compiled", []() -> bool {
        return TENUON_CUDA_ENABLED != 0;
    }, "Return True if Tenuon was compiled with CUDA support.");

    m.def("cusolver_compiled", []() -> bool {
#if defined(TENUON_ENABLE_CUSOLVER) && (TENUON_ENABLE_CUSOLVER != 0)
        return true;
#else
        return false;
#endif
    }, "Return True if Tenuon was compiled with cuSOLVER support.");

    m.def("rocm_compiled", []() -> bool {
        return TENUON_ROCM_ENABLED != 0;
    }, "Return True if Tenuon was compiled with ROCm/HIP support.");

    m.def("_gpu_preload", []() {
#if TENUON_ROCM_ENABLED
              nb::gil_scoped_release release;
              tenuon::ops::gpu_preload(tenuon::core::Stream::thread_blocking_rocm());
#endif
          },
          "Load the code objects of all ROCm kernels (one-time cost of the first launches).");
    m.def("gpu_allocator", []() -> std::string { return tenuon::core::gpu_allocator_name(); },
          "Return the GPU allocator of DeviceBuffer and scratch memory: 'pool' or 'async'.");
    m.def("gpu_pool_stats", []() {
              const tenuon::core::GpuPoolStats st = tenuon::core::gpu_pool_stats();
              nb::dict d;
              d["driver_allocations"] = st.driver_allocations;
              d["reused_allocations"] = st.reused_allocations;
              d["cached_bytes"] = st.cached_bytes;
              d["live_bytes"] = st.live_bytes;
              return d;
          },
          "Return statistics of the GPU caching pool of the current device (zeros for 'async').");
    m.def("rocsolver_compiled", []() -> bool {
#if defined(TENUON_ENABLE_ROCSOLVER) && (TENUON_ENABLE_ROCSOLVER != 0)
        return true;
#else
        return false;
#endif
    }, "Return True if Tenuon was compiled with rocSOLVER support.");

    nb::class_<tenuon::core::Stream>(m, "Stream")
        .def("__init__", [](tenuon::core::Stream* self, const std::string& backend, bool blocking) {
            new (self) tenuon::core::Stream(parse_backend_name(backend), blocking);
        }, nb::arg("backend") = "auto", nb::arg("blocking") = false)
        .def_static("from_raw_handle", [](std::uintptr_t ptr, const std::string& backend) {
            auto handle = reinterpret_cast<tenuon::core::Stream::NativeHandle>(ptr);
            return tenuon::core::Stream::from_external(handle, parse_backend_name(backend));
        }, nb::arg("raw_handle"), nb::arg("backend") = "cuda")
        .def("synchronize", &tenuon::core::Stream::synchronize,
             nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("backend", [](const tenuon::core::Stream& s) {
            return backend_name(s.backend());
        })
        .def_prop_ro("raw_handle", &tenuon::core::Stream::raw_handle)
        .def_prop_ro("is_owned", &tenuon::core::Stream::is_owned);

    nb::class_<PyDeviceBuffer>(m, "DeviceBuffer")
        .def(nb::init<const std::vector<std::size_t>&,
                      const std::string&,
                      std::size_t,
                      const std::string&,
                      const tenuon::core::Stream*>(),
             nb::arg("shape"),
             nb::arg("dtype") = "float64",
             nb::arg("capacity") = 0U,
             nb::arg("backend") = "auto",
             nb::arg("stream") = nullptr)
        .def_prop_ro("shape", [](const PyDeviceBuffer& b) {
            nb::list out;
            for (std::size_t d : b.shape) {
                out.append(d);
            }
            return nb::tuple(out);
        })
        .def_prop_ro("dtype", [](const PyDeviceBuffer& b) { return b.dtype_name; })
        .def_prop_ro("backend", [](const PyDeviceBuffer& b) { return backend_name(b.backend); })
        .def_prop_ro("device_id", [](const PyDeviceBuffer& b) { return b.device_id; })
        .def_prop_ro("size", &PyDeviceBuffer::size)
        .def_prop_ro("capacity", &PyDeviceBuffer::capacity)
        .def_prop_ro("nbytes", &PyDeviceBuffer::nbytes)
        .def("data_ptr", &PyDeviceBuffer::data_ptr)
        .def("reserve", &PyDeviceBuffer::reserve,
             nb::arg("capacity"), nb::arg("stream") = nullptr,
             nb::call_guard<nb::gil_scoped_release>())
        .def("resize", &PyDeviceBuffer::resize,
             nb::arg("shape"), nb::arg("stream") = nullptr,
             nb::call_guard<nb::gil_scoped_release>())
        .def("copy_from", &PyDeviceBuffer::copy_from,
             nb::arg("array"), nb::arg("stream") = nullptr)
        .def("_dlpack_view", &PyDeviceBuffer::dlpack_view)
        .def("__dlpack_device__", [](const PyDeviceBuffer& b) {
            return std::make_tuple(b.dlpack_device_type(), b.device_id);
        })
        .def("__dlpack__", [](const PyDeviceBuffer& b,
                              nb::object stream,
                              nb::object /*max_version*/,
                              nb::object /*dl_device*/,
                              nb::object /*copy*/) {
            b.sync_for_dlpack_consumer(stream);
            return b.dlpack_view();
        }, nb::arg("stream") = nb::none(),
           nb::arg("max_version") = nb::none(),
           nb::arg("dl_device") = nb::none(),
           nb::arg("copy") = nb::none());

    m.def("_validate_contiguous", [](const nb::ndarray<>& arr) {
        require_c_contiguous(arr, "array");
        return std::make_tuple(
            backend_name(backend_from_dlpack(arr, "array")),
            reinterpret_cast<std::uintptr_t>(arr.data()),
            arr.size());
    }, nb::arg("array"));

    m.def("_build_metadata", []() {
        nb::dict info;
        info["git_commit"] = std::string(TENUON_GIT_COMMIT);
        info["cuda_architectures"] = std::string(TENUON_CUDA_ARCH_LIST);
        info["rocm_architectures"] = std::string(TENUON_ROCM_ARCH_LIST);
        info["build_type"] = std::string(TENUON_BUILD_TYPE);
        info["fast_math"] = static_cast<bool>(TENUON_FAST_MATH_ENABLED != 0);
        return info;
    }, "Return compiled build metadata dictionary.");

    m.def("get_num_threads", &tenuon::core::get_default_cpu_threads,
          "Return the active default CPU worker team size.");
    m.def("set_num_threads", &tenuon::core::set_default_cpu_threads,
          nb::arg("n"),
          "Override the default CPU worker team size. Values <= 0 restore automatic detection.");
    m.def("_get_num_threads_override", &tenuon::core::get_default_cpu_threads_override,
          "Return the raw CPU thread-count override (0 for automatic detection).");
    m.def("get_force_parallel", &tenuon::core::get_force_parallel,
          "Return True when forced parallel CPU execution on small inputs is enabled.");
    m.def("set_force_parallel", &tenuon::core::set_force_parallel,
          nb::arg("enable"),
          "Enable or disable forced parallel CPU execution on small inputs.");

    m.def("_shutdown_cpu_pool", &tenuon::core::shutdown_cpu_pool);
}

}  // namespace tenuon::py
