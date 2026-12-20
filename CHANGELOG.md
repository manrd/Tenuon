# Changelog

All notable changes to Tenuon are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (`A.B.C`). Before version `1.0.0`, a minor version may add or revise public interfaces.

## [Unreleased]

### Added

- Read-only `nanobind` input views (`nb::ndarray<nb::ro>`) across operator bindings so callers can pass immutable arrays without copying.
- Optional CPU `num_threads` parameter across `tenuon.ops` entry points.
- Fused cache-tiled `laplace_polygon_pair_system` operator (CPU OpenMP and CUDA shared-memory kernels) and `eval_laplace_polygon_double_potential`.
- Domain-neutral `biot_savart_2d_proj` and `biot_savart_open_polyline_{eval,matrix,tensor}` operators with shared vertex norms, cross-group regularization radii, and optional direct column scatter.
- Runtime-dispatched strict IEEE-754 AVX2 SIMD kernels (no FMA) for `double` open-polyline and 2-D projected Biot-Savart operators, with `TENUON_DISABLE_AVX2=1` override and `tenuon.cpu_has_avx2()`.

### Changed

- Marked internal conditional accumulator flags with `[[maybe_unused]]` for warning-clean builds under GCC `-Werror`.
- Extracted explicit template helpers for CPU open-polyline regularization dispatch to support MSVC 19.38.

## [0.1.0]

### Added

- Build system based on `scikit-build-core`, CMake, and `nanobind` with strict compiler warnings (`/W4 /WX` on MSVC and `-Wall -Wextra -Wpedantic -Werror` on GCC/Clang).
- `tenuon::core` templated primitives (`Real` as `float` or `double`), `DeviceBuffer` with non-reallocating `reserve()`/`resize()`, `ScratchArena`, explicit `Stream`, and DLPack interoperability.
- `tenuon::interact` physics-agnostic tiled pairwise reduction and assembly primitives with OpenMP CPU mirrors.
- `tenuon::ops` Biot-Savart segment and semi-infinite ray operators (`FiniteScully`, `Algebraic`, and `Cutoff` regularization policies, compensated FP32 accumulation default with optional FP64 accumulation) and 3-D planar polygon Laplace layer potential operators (regrouped solid angle, cancellation-free edge log, plane limits, quadrupole/monopole far-field, Stokes' theorem gradient, FP64 geometry with optional FP32 output cast).
- Optional `DenseLU` (`cusolverDnXgetrf`/`getrs`) behind `TENUON_ENABLE_CUSOLVER`.
- Dual-backend CPU and CUDA test suites, Python parity tests, and zero-spill PTXAS audit script.
