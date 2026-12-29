# Changelog

All notable changes to Tenuon are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (`A.B.C`). Before version `1.0.0`, a minor version may add or revise public interfaces.

## [Unreleased]

## [0.9.8] - 2026-12-29

### Added

- AMD ROCm/HIP backend that builds with the ROCm Clang on Linux, WSL2 and native Windows. The tests ran on an RDNA 3 GPU (gfx1101) and on an RDNA 2 GPU (gfx1034). The build, the run rules and the limits are in `docs/rocm.md`.
- Float64 kernels in fixed-point arithmetic for RDNA GPUs: sums, matrices, tensors and batches of segments, rays, polylines and closed loops, the projected 2D sum, and the potentials of planar polygons. These GPUs run a float64 instruction at 1/16 to 1/32 of the float32 rate.
- Float32 kernels for RDNA GPUs for the same line integrals and batches and for the projected 2D sum. Their sums have an error term. Large float32 matrices, tensors and batches use 64-column line-aligned stores (`line_stores.cuh`). The operators with `accumulate="float64"` and with float64 inputs and float32 results also use these kernels.
- RDNA kernels for the gradients of polylines and of the projected 2D sum, for 2D straight segments, line singularities, block elimination, column lists and large float32 matrix copies.
- `DenseLU` and `dense_lu_batch_solve` on ROCm: blocked kernels for systems with up to 4096 rows in float32 and up to 1024 rows in float64, transposed and batched systems, and `mixed_precision=True` with a float64 refinement. Larger systems use rocSOLVER.
- GPU memory pool with stream order. `TENUON_GPU_ALLOCATOR` selects `pool` (default on ROCm) or `async` (default on CUDA). `tenuon.gpu_allocator()` and `tenuon.gpu_pool_stats()` report the state.
- Load of the GPU code and of the first work memory at import on ROCm. `TENUON_GPU_PRELOAD=0` switches it off.
- Search for the DLL files of the ROCm packages on Windows, with additional folders from `TENUON_DLL_DIRS`.
- `scripts/hip_isa_mix.py` (instruction count of a kernel by class) and `scripts/rocm_roofline.py` (kernel rates against the peak rates of the device).
- `tenuon.capabilities()`, `tenuon.build_info()`, CPU thread and parallel context managers, and public `*_into` operator entry points.
- `rocm-compile-spill` and `cpu-asan-ubsan` CI jobs in `.github/workflows/ci.yml`, and a `cibuildwheel` CPU wheel workflow in `.github/workflows/wheels.yml`.

### Changed

- The segment forms of all backends use the cross product of the segment vector and the shorter displacement. The largest error of a single entry far from a short segment falls from 6.6e-9 to 1.5e-15 in float64, and from more than 1 to 6.4e-7 in float32.
- The VJP operators align their short-far cross product with the forward segment form across CPU, CUDA and ROCm backends.
- The linear 2D segment operators of all backends use a series beyond four segment lengths. Before, the relative error there was up to 4e-4 in float64 and above 1e-2 in float32.
- Non-finite operand behavior (NaN and Inf) is unified across CPU, CUDA and ROCm line-integral and 2D segment operators.
- `laplace_polygon_double_sets` uses a flat CUDA kernel and refined launch grids, and `biot_savart_2d_proj` updates its CUDA small-target split threshold heuristics.
- `tenuon.ops.DenseLU` is a Python subclass of the extension class. It keeps its streams alive and accepts a right-hand side with one row.
- `scripts/check_hip_spills.py` reads the resource remarks of ROCm 7. It fails for scratch memory, a dynamic stack, spilled registers, incomplete records and a log without kernels.
- `benchmarks/bench_ventorum_gate.py --backend rocm` measures each row in a new process, with cold, warm and steady times under equal conditions for all competitors.

### Fixed

- Freed CUDA device buffers safely on thread exit with a deferred freelist instead of touching destroyed thread-local streams.
- Preserved PyTorch CUDA stream ordering and lifetime handling in `DenseLU`.
- Fixed `far_field_mode` consistency and symmetric image `eta_m` handling in the Python wrapper and CPU/GPU kernels.
- The GPU forms of `biot_savart_open_polyline_vjp` and `biot_savart_2d_proj_vjp` write zero gradients when there is no target or no source (CUDA and ROCm).
- The GPU matrices of 2D segments use 64-bit output offsets, so a matrix can have more than 2^31 entries.
- The float64 CPU form of `biot_savart_2d_proj` gave wrong values for three of four targets in Windows builds with MSVC 19.50 (Visual Studio 2026) and `/O2`, if the call had no source groups. This compiler gives wrong code for a loop that fills an array with computed values before a vector load. The AVX2 and AVX-512 forms now use vector operations for these values.
- The AVX2 forms of the 2D segment velocities read an element of an empty array for the last one to three segments. Optimized builds removed this read, but builds without optimization stopped there.
- On Windows, the Python package finds the DLL files of CUDA 13 (`bin/x64`), and `bench_stream_triad` compiles with CUDA 13.

## [0.7.0] - 2026-12-20

### Added

- Runtime-dispatched AVX-512F/DQ CPU feature detection (`cpu_has_avx512`) with `TENUON_DISABLE_AVX512=1` opt-out override and live AVX-512 CI verification tests.
- Clean-room 8-wide FP64 AVX-512F/DQ SIMD math helpers (`simd_math_avx512`) matching the `<= 2 ULP` accuracy standard across 10M-sample tests.
- AVX-512F/DQ FP64 kernels for Biot-Savart (open-polyline, closed-loop, 2-D projected, and VJP), 2-D straight-segment Laplace layer potentials, and 3-D planar Laplace polygon evaluation.
- `laplace_line_singularity_eval` operator for 3-D discrete line monopole and dipole velocity sums across scalar CPU, AVX2+FMA3, AVX-512F/DQ, and shared-memory-tiled CUDA backends, with coincident target-source error checking and C++/Python parity tests.
- Audited `900` zero-spill CUDA kernel compilations across `sm_75`, `sm_80`, and `sm_89` (`0 bytes` stack, local memory, and spill).

### Changed

- Added Python micro-call helper fast paths to reduce dispatch overhead on small workloads.

## [0.6.0] - 2026-12-20

### Added

- Clean-room AVX2+FMA3 `avx2_log1p_pd` SIMD math helper (`<= 2 ULP` overall, `<= 1 ULP` for `|x| <= 0.25`, exact identity blend for `|x| < 5e-17` preserving subnormals and `-0.0`) with 10M-sample ULP tests in `test_simd_math`.
- 2-D straight-segment Laplace layer potential operators: `laplace_2d_segment_stream_linear`, `laplace_2d_segment_stream_const` (`neg_normal`, `pos_tangent`, `global_neg_y` branches), `laplace_2d_segment_velocity_linear`, `laplace_2d_segment_velocity_const`, and `laplace_2d_segment_velocity_eval` (with optional mirror symmetry, zero-skip on `const_strength`, register-streaming AVX2 fast path for `n_t <= 2`, and `thread_local` SoA segment precomputation without `atan2`/`hypot` for `n_t > 2`).
- Structured 3-DOF block-DAG Schur elimination and sparse-dense update operators: `block3_schur_reduce`, `block3_schur_rhs_reduce` (bitwise identical RHS replay via shared `noinline` helpers), `block3_schur_recover`, `sparse_dense_chain_update` (`thread_local` scratch on CPU, two-pass `ScratchArena` on CUDA), and `linear_residual_check` (2x-unrolled AVX2 with lock-free atomic failure flags).
- Zero-spill CUDA kernels for all 10 new operators, verified across `sm_75`, `sm_80`, and `sm_89` (`894` audited kernel compilations, `0 bytes` stack/local memory/spill).
- C++ and Python unit tests covering 2-D stream continuity, curl vs central finite differences, mirror symmetry, `float32`/`float64`, block-DAG solve/replay/singularity handling, sparse-dense chain updates, residual checks, and AVX2 vs scalar agreement.

## [0.5.0] - 2026-12-20

### Added

- `biot_savart_open_polyline_masked_forward` operator for masked 5-part open-polyline Biot-Savart matrix rows and vector sums, with optional intermediate split nodes, continuation chains, and cross-group squared core radii.
- `biot_savart_open_polyline_vjp` and `biot_savart_2d_proj_vjp` deterministic reverse-mode vector-Jacobian product (VJP) operators with fixed row-block partitions that depend only on target count and ascending block reductions, guaranteeing bitwise identical outputs across CPU thread counts.
- Runtime-dispatched 4-wide AVX2+FMA3 kernels for masked forward evaluation (straight, split-node, and chained paths), unchained and single-pass chained open-polyline VJPs, and 2-D projected VJPs.
- Zero-spill CUDA kernels for all three new operators, verified across `sm_75`, `sm_80`, and `sm_89` (`825` audited kernel compilations, `0 bytes` stack/local memory/spill).
- C++ and Python unit tests covering central finite-difference gradient checks, bitwise thread-count invariance (`1`, `2`, `4` threads), AVX2 vs scalar agreement, and cross-group masking.

### Changed

- Rewrote `biot_savart_2d_proj` AVX2 kernel to use register-resident 4-target quads with templated cross-group branching and static chunk partitioning.

## [0.4.0] - 2026-12-20

### Added

- `biot_savart_closed_loop_eval`, `biot_savart_closed_loop_matrix`, and `biot_savart_closed_loop_tensor` operators for closed 4-corner piecewise-linear loops with optional intermediate side-edge polyline nodes, shared corner norms, and scalar, 1-D, 2-D, or periodic squared core radii (`C` dividing `N_s`).
- `biot_savart_polyline_diff_eval` and `biot_savart_polyline_diff_tensor` operators for curved polylines minus reference outgoing semi-infinite rays, with optional cross-group regularization radii.
- Runtime-dispatched 4-wide AVX2+FMA3 kernels for straight and bent closed-loop paths (including direct-write 4-target row-quads for large tensor outputs and dynamic target tiles for smaller cases) and polyline-difference paths.
- Zero-spill CUDA kernels for all five new operators, verified across `sm_80` and `sm_89` with `0 bytes` stack/local memory spills.
- C++ and Python parity tests covering straight and bent loops, periodic core arrays, polyline differences, AVX2 vs scalar agreement, and cross-group regularization.

### Changed

- Added a compact zero-spill 2-vertex ray-segment-ray AVX2 fast path in `biot_savart_open_polyline_matrix` and `biot_savart_open_polyline_tensor` when cross-group cores are disabled.
- Updated `biot_savart_closed_loop_*` docstrings to document periodic `(C,)` and `(N_t, C)` squared core radius arrays.

## [0.3.0] - 2026-12-20

### Added

- `laplace_polygon_double_sets` operator for left-to-right weighted sums of double-layer 3-D planar polygon matrices without materializing intermediate arrays (CPU scalar, AVX2+FMA3, and zero-spill CUDA).
- `laplace_polygon_velocity_single` and `laplace_polygon_velocity_double` gradient tensor operators (`+grad(Phi_S)` and `+grad(Phi_D)`) with strict IEEE-754 near-field AVX2+FMA3 vectorization (exact cutoff path) and zero-spill CUDA shared-memory kernels.
- `matrix_copy_layout` and `matrix_add_layout` cache-tiled operators across all `RowMajor`/`ColMajor` combinations for `float32` and `float64` (CPU scalar, AVX2 4x4 in-register transpose with disjoint static column/row-tile scheduling, and bank-conflict-free `32x33` shared-memory CUDA kernels).
- C++ and Python unit/parity tests covering multi-set sums, velocity gradients (finite differences, AVX2 vs scalar, CUDA blocks, degenerate triangles), and bit-exact layout copy/add operations.

### Fixed

- Used `validate_far_field_ratio` directly inside CUDA launch helpers in `laplace_polygon.cuh` and replaced `std::vector<__m256d>` with `std::vector<double>` in `laplace_polygon_avx2.cpp` to eliminate GCC `-Werror=ignored-attributes`.
- Matched strict IEEE-754 `add`/`mul` rounding in `avx2_near_double_grad_cutoff_4` and `r2` threshold checks so AVX2 agrees with scalar near-edge gradients to machine precision across MSVC and GCC.

## [0.2.0] - 2026-12-20

### Added

- Read-only `nanobind` input views (`nb::ndarray<nb::ro>`) across operator bindings so callers can pass immutable arrays without copying.
- Optional CPU `num_threads` parameter across `tenuon.ops` entry points.
- Fused cache-tiled `laplace_polygon_pair_system` operator (CPU and CUDA shared-memory kernels) and `eval_laplace_polygon_double_potential`.
- Domain-neutral `biot_savart_2d_proj` and `biot_savart_open_polyline_{eval,matrix,tensor}` operators with shared vertex norms, cross-group regularization radii, and optional direct column scatter.
- Zero-pack open-polyline vertex tuple input (`2` to `8` separate `(N, 3)` arrays) and zero-copy `int32`/`int64` index array support.
- Clean-room C++20 `tenuon::core::CpuPool` with per-worker cache-line-aligned slots, static and dynamic scheduling, zero-spin default (`TENUON_CPU_SPIN_US` override), and idempotent shutdown via `atexit`.
- Runtime-dispatched IEEE-754 AVX2+FMA3 SIMD kernels for `double` open-polyline Biot-Savart, 2-D projected Biot-Savart (with precomputed `cross(n, axis)`), and 3-D planar polygon Laplace operators (compact hot far-field quadrupole path, dedicated single-layer matvec path, and vectorized near-field path).
- Clean-room zero-dependency AVX2+FMA3 `log` and `atan2` helpers (`simd_math_avx2.hpp`) verified to `<= 2 ULP` across 10,000,000 samples plus IEEE-754 special values.
- Opt-in `TENUON_MSVC_OPENMP_LLVM` CMake option (default `OFF`) for Windows MSVC builds.

### Changed

- Switched hot CPU Biot-Savart and 3-D Laplace tile loops from OpenMP to `tenuon::core::CpuPool` to eliminate spin-wait contention with external BLAS solvers.
- Added adaptive SIMD-aligned target tile sizing, coherence fast paths in Biot-Savart segment and ray kernels, and source-tiled contiguous output buffers for `tensor` and row-major `matrix` outputs.
- Updated CPUID dispatch to check AVX2, FMA3, and OS XCR0 state, with `TENUON_DISABLE_AVX2=1` scalar fallback and `tenuon.cpu_has_avx2()`.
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
