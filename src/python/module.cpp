// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace tenuon::py {
void bind_core(nb::module_& m);
void bind_ops(nb::module_& m);
void bind_laplace(nb::module_& m);
}  // namespace tenuon::py

NB_MODULE(_tenuon, m) {
    m.doc() = "Tenuon C++20/CUDA compute kernel extension";
    tenuon::py::bind_core(m);
    tenuon::py::bind_ops(m);
    tenuon::py::bind_laplace(m);
}
