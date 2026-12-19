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
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/stream.hpp"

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

    static std::size_t compute_numel(const std::vector<std::size_t>& shp) {
        if (shp.empty()) {
            return 0U;
        }
        std::size_t n = 1U;
        for (std::size_t d : shp) {
            n *= d;
        }
        return n;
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

        tenuon::core::Stream fallback_stream(backend);
        const tenuon::core::Stream& st = (stream_ptr != nullptr) ? *stream_ptr : fallback_stream;

        if (dtype == "float32" || dtype == "f32") {
            dtype_name = "float32";
            auto buf = tenuon::core::DeviceBuffer<float>(backend);
            if (cap > 0U) {
                buf.reserve(cap, st);
            }
            buf.resize(numel, st);
            buf.zero(st);
            storage = std::make_shared<BufferVariant>(std::move(buf));
        } else if (dtype == "float64" || dtype == "f64") {
            dtype_name = "float64";
            auto buf = tenuon::core::DeviceBuffer<double>(backend);
            if (cap > 0U) {
                buf.reserve(cap, st);
            }
            buf.resize(numel, st);
            buf.zero(st);
            storage = std::make_shared<BufferVariant>(std::move(buf));
        } else if (dtype == "int32" || dtype == "i32") {
            dtype_name = "int32";
            auto buf = tenuon::core::DeviceBuffer<std::int32_t>(backend);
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
        if (stream_ptr == nullptr) {
            st.synchronize();
        }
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
        return (backend == tenuon::core::Backend::Cuda)
            ? nb::device::cuda::value
            : nb::device::cpu::value;
    }

    void reserve(std::size_t new_cap, const tenuon::core::Stream* stream_ptr) {
        tenuon::core::Stream fallback_stream(backend);
        const tenuon::core::Stream& st = (stream_ptr != nullptr) ? *stream_ptr : fallback_stream;
        std::visit([&](auto& buf) { buf.reserve(new_cap, st); }, *storage);
        if (stream_ptr == nullptr) {
            st.synchronize();
        }
    }

    void resize(const std::vector<std::size_t>& new_shape, const tenuon::core::Stream* stream_ptr) {
        const std::size_t new_numel = compute_numel(new_shape);
        tenuon::core::Stream fallback_stream(backend);
        const tenuon::core::Stream& st = (stream_ptr != nullptr) ? *stream_ptr : fallback_stream;
        std::visit([&](auto& buf) { buf.resize(new_numel, st); }, *storage);
        shape = new_shape;
        if (stream_ptr == nullptr) {
            st.synchronize();
        }
    }

    void copy_from(const nb::ndarray<>& src, const tenuon::core::Stream* stream_ptr) {
        require_c_contiguous(src, "src");
        const auto src_backend = backend_from_dlpack(src, "src");
        if (src.dtype() != dlpack_dtype()) {
            throw nb::value_error("Source array dtype does not match DeviceBuffer dtype");
        }
        std::vector<std::size_t> new_shape(src.ndim());
        for (std::size_t i = 0; i < src.ndim(); ++i) {
            new_shape[i] = src.shape(i);
        }
        const std::size_t numel = src.size();

        tenuon::core::Stream fallback_stream(backend);
        const tenuon::core::Stream& st = (stream_ptr != nullptr) ? *stream_ptr : fallback_stream;

        if (src_backend == tenuon::core::Backend::Cpu) {
            std::visit([&](auto& buf) {
                using T = typename std::decay_t<decltype(buf)>::value_type;
                buf.copy_from_host(static_cast<const T*>(src.data()), numel, st);
            }, *storage);
        } else {
            // CUDA source -> CPU or CUDA destination
            std::visit([&](auto& buf) {
                using T = typename std::decay_t<decltype(buf)>::value_type;
                buf.resize(numel, st);
#if TENUON_CUDA_ENABLED
                const cudaMemcpyKind kind = (backend == tenuon::core::Backend::Cuda)
                    ? cudaMemcpyDeviceToDevice
                    : cudaMemcpyDeviceToHost;
                if (numel > 0U) {
                    TENUON_CUDA_CHECK(cudaMemcpyAsync(
                        buf.data(), src.data(), numel * sizeof(T), kind, st.native_handle()));
                }
#else
                throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
            }, *storage);
        }
        shape = std::move(new_shape);
        if (stream_ptr == nullptr) {
            st.synchronize();
        }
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
            0,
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

    nb::class_<tenuon::core::Stream>(m, "Stream")
        .def("__init__", [](tenuon::core::Stream* self, const std::string& backend) {
            new (self) tenuon::core::Stream(parse_backend_name(backend));
        }, nb::arg("backend") = "auto")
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
            return std::make_tuple(b.dlpack_device_type(), 0);
        })
        .def("__dlpack__", [](const PyDeviceBuffer& b,
                              nb::object /*stream*/,
                              nb::object /*max_version*/,
                              nb::object /*dl_device*/,
                              nb::object /*copy*/) {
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
}

}  // namespace tenuon::py
