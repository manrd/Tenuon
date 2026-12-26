# Author: Manuel Alejandro Rodriguez Diaz, PhD
cmake_minimum_required(VERSION 3.22)

project(tenuon VERSION 0.8.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# Build options
option(TENUON_ENABLE_CUDA "Enable NVIDIA CUDA backend" OFF)
option(TENUON_ENABLE_CUSOLVER "Enable optional cuSOLVER dense LU wrapper" OFF)
option(TENUON_ENABLE_ROCM "Enable AMD ROCm/HIP backend" OFF)
option(TENUON_ENABLE_ROCSOLVER "Enable optional rocSOLVER dense LU wrapper" OFF)
option(TENUON_INTERACT_FAST_MATH "Enable --use_fast_math strictly on interact/ops CUDA targets" OFF)
option(TENUON_PTXAS_VERBOSE "Pass --ptxas-options=-v to nvcc for register/spill auditing" OFF)
option(TENUON_HIP_SPILL_VERBOSE "Pass -Rpass-analysis=amdgpu-resource-usage to hipcc for spill auditing" OFF)
option(TENUON_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on Tenuon targets" OFF)
option(TENUON_MSVC_OPENMP_LLVM "Use MSVC /openmp:llvm runtime (libomp140) instead of legacy vcomp140" OFF)
option(TENUON_BUILD_PYTHON "Build nanobind Python extension (_tenuon)" ON)
option(TENUON_BUILD_TESTS "Build C++ unit tests" ON)
option(TENUON_BUILD_BENCHMARKS "Build C++/CUDA microbenchmarks" ON)

if(TENUON_ENABLE_CUDA AND TENUON_ENABLE_ROCM)
    message(FATAL_ERROR "TENUON_ENABLE_CUDA and TENUON_ENABLE_ROCM cannot both be ON.")
endif()

set(TENUON_CUDA_ACTIVE OFF)
if(TENUON_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(CMAKE_CUDA_EXTENSIONS OFF)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
            set(CMAKE_CUDA_ARCHITECTURES "native")
        endif()
        find_package(CUDAToolkit REQUIRED)
        set(TENUON_CUDA_ACTIVE ON)
    else()
        message(FATAL_ERROR "TENUON_ENABLE_CUDA=ON was requested, but no CUDA compiler (nvcc) was found.")
    endif()
endif()

set(TENUON_ROCM_ACTIVE OFF)
if(TENUON_ENABLE_ROCM)
    include(CheckLanguage)
    check_language(HIP)
    if(CMAKE_HIP_COMPILER)
        enable_language(HIP)
        set(CMAKE_HIP_STANDARD 20)
        set(CMAKE_HIP_STANDARD_REQUIRED ON)
        set(CMAKE_HIP_EXTENSIONS OFF)
        find_package(hip REQUIRED)
        if(TENUON_ENABLE_ROCSOLVER)
            find_package(rocblas REQUIRED)
            find_package(rocsolver REQUIRED)
        endif()
        set(TENUON_ROCM_ACTIVE ON)
    else()
        message(FATAL_ERROR "TENUON_ENABLE_ROCM=ON was requested, but no HIP compiler (hipcc) was found.")
    endif()
endif()

find_package(OpenMP)
find_package(Threads REQUIRED)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerFlags)

# ---------------------------------------------------------------------------
# tenuon_core library (strict IEEE-754 always; never uses fast math)
# ---------------------------------------------------------------------------
set(TENUON_CORE_SOURCES
    src/core/stream.cu
    src/core/scratch_arena.cu
)
foreach(src_file IN LISTS TENUON_CORE_SOURCES)
    tenuon_configure_cu_source("${CMAKE_CURRENT_SOURCE_DIR}/${src_file}")
endforeach()

add_library(tenuon_core STATIC ${TENUON_CORE_SOURCES} src/core/cpu_pool.cpp)
add_library(tenuon::core ALIAS tenuon_core)

target_include_directories(tenuon_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_compile_definitions(tenuon_core PUBLIC
    TENUON_ENABLE_CUDA=$<BOOL:${TENUON_CUDA_ACTIVE}>
    TENUON_ENABLE_CUSOLVER=$<AND:$<BOOL:${TENUON_CUDA_ACTIVE}>,$<BOOL:${TENUON_ENABLE_CUSOLVER}>>
    TENUON_ENABLE_ROCM=$<BOOL:${TENUON_ROCM_ACTIVE}>
    TENUON_ENABLE_ROCSOLVER=$<AND:$<BOOL:${TENUON_ROCM_ACTIVE}>,$<BOOL:${TENUON_ENABLE_ROCSOLVER}>>
)

tenuon_apply_cxx_flags(tenuon_core)
tenuon_apply_cuda_flags(tenuon_core OFF)
tenuon_apply_hip_flags(tenuon_core OFF)
target_link_libraries(tenuon_core PUBLIC Threads::Threads)

if(TENUON_CUDA_ACTIVE)
    target_link_libraries(tenuon_core PUBLIC CUDA::cudart)
    if(TENUON_ENABLE_CUSOLVER)
        target_link_libraries(tenuon_core PUBLIC CUDA::cusolver)
    endif()
endif()

if(TENUON_ROCM_ACTIVE)
    target_link_libraries(tenuon_core PUBLIC hip::host)
    if(TENUON_ENABLE_ROCSOLVER)
        target_link_libraries(tenuon_core PUBLIC roc::rocblas roc::rocsolver)
    endif()
endif()

set_target_properties(tenuon_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ---------------------------------------------------------------------------
# tenuon_ops library (CPU + optional CUDA target with per-target fast math)
# ---------------------------------------------------------------------------
set(TENUON_DENSE_LU_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dense_lu.cu")

set(TENUON_OPS_CPU_SOURCES
    src/ops/dispatch_cpu.cpp
    src/ops/biot_savart_avx2.cpp
    src/ops/biot_savart_avx512.cpp
    src/ops/biot_savart_loop_avx2.cpp
    src/ops/biot_savart_vjp_avx2.cpp
    src/ops/laplace_polygon_avx2.cpp
    src/ops/laplace_polygon_avx512.cpp
    src/ops/laplace_2d_avx2.cpp
    src/ops/laplace_2d_avx512.cpp
    src/ops/laplace_singularity_avx2.cpp
    src/ops/laplace_singularity_avx512.cpp
    src/ops/block_elim_avx2.cpp
    src/ops/matrix_layout_avx2.cpp
)
if(NOT TENUON_CUDA_ACTIVE AND NOT TENUON_ROCM_ACTIVE)
    tenuon_configure_cu_source("${TENUON_DENSE_LU_SRC}")
    list(APPEND TENUON_OPS_CPU_SOURCES src/ops/dense_lu.cu)
endif()

set(TENUON_ENABLE_AVX2_DISPATCH OFF)
set(TENUON_ENABLE_AVX512_DISPATCH OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
    set(TENUON_ENABLE_AVX2_DISPATCH ON)
    set(TENUON_ENABLE_AVX512_DISPATCH ON)
    if(MSVC)
        set_source_files_properties(
            src/ops/biot_savart_avx2.cpp
            src/ops/biot_savart_loop_avx2.cpp
            src/ops/biot_savart_vjp_avx2.cpp
            src/ops/laplace_polygon_avx2.cpp
            src/ops/laplace_2d_avx2.cpp
            src/ops/laplace_singularity_avx2.cpp
            src/ops/block_elim_avx2.cpp
            src/ops/matrix_layout_avx2.cpp
            PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
        )
        set_source_files_properties(
            src/ops/biot_savart_avx512.cpp
            src/ops/laplace_polygon_avx512.cpp
            src/ops/laplace_2d_avx512.cpp
            src/ops/laplace_singularity_avx512.cpp
            PROPERTIES COMPILE_OPTIONS "/arch:AVX512"
        )
    else()
        set_source_files_properties(
            src/ops/biot_savart_avx2.cpp
            src/ops/biot_savart_loop_avx2.cpp
            src/ops/biot_savart_vjp_avx2.cpp
            src/ops/laplace_polygon_avx2.cpp
            src/ops/laplace_2d_avx2.cpp
            src/ops/laplace_singularity_avx2.cpp
            src/ops/block_elim_avx2.cpp
            src/ops/matrix_layout_avx2.cpp
            PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-ffp-contract=off"
        )
        set_source_files_properties(
            src/ops/biot_savart_avx512.cpp
            src/ops/laplace_polygon_avx512.cpp
            src/ops/laplace_2d_avx512.cpp
            src/ops/laplace_singularity_avx512.cpp
            PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mfma;-ffp-contract=off"
        )
    endif()
endif()

add_library(tenuon_ops_cpu STATIC ${TENUON_OPS_CPU_SOURCES})
target_link_libraries(tenuon_ops_cpu PUBLIC tenuon_core)
target_compile_definitions(tenuon_ops_cpu PRIVATE
    TENUON_HAVE_AVX2_DISPATCH=$<BOOL:${TENUON_ENABLE_AVX2_DISPATCH}>
    TENUON_HAVE_AVX512_DISPATCH=$<BOOL:${TENUON_ENABLE_AVX512_DISPATCH}>
)
tenuon_apply_cxx_flags(tenuon_ops_cpu)
set_target_properties(tenuon_ops_cpu PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(tenuon_ops INTERFACE)
add_library(tenuon::ops ALIAS tenuon_ops)
target_link_libraries(tenuon_ops INTERFACE tenuon_ops_cpu)

set(TENUON_EXPORT_TARGETS tenuon_core tenuon_ops_cpu tenuon_ops)

if(TENUON_CUDA_ACTIVE)
    add_library(tenuon_ops_cuda STATIC
        src/ops/dispatch_cuda_biot_savart_segment_eval.cu
        src/ops/dispatch_cuda_biot_savart_segment_matrix.cu
        src/ops/dispatch_cuda_biot_savart_ray_eval.cu
        src/ops/dispatch_cuda_biot_savart_ray_matrix.cu
        src/ops/dispatch_cuda_biot_savart_polyline.cu
        src/ops/dispatch_cuda_biot_savart_vjp.cu
        src/ops/dispatch_cuda_biot_savart_loop.cu
        src/ops/dispatch_cuda_laplace_polygon.cu
        src/ops/dispatch_cuda_laplace_2d.cu
        src/ops/dispatch_cuda_block_elim.cu
        src/ops/dispatch_cuda_vec_ops.cu
        src/ops/dispatch_cuda_matrix_layout.cu
        src/ops/dispatch_cuda_line_singularity.cu
        src/ops/dense_lu.cu
    )
    target_link_libraries(tenuon_ops_cuda PUBLIC tenuon_core)
    tenuon_apply_cxx_flags(tenuon_ops_cuda)
    tenuon_apply_cuda_flags(tenuon_ops_cuda ON)
    set_target_properties(tenuon_ops_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(tenuon_ops INTERFACE tenuon_ops_cuda)
    list(APPEND TENUON_EXPORT_TARGETS tenuon_ops_cuda)
endif()

if(TENUON_ROCM_ACTIVE)
    tenuon_configure_cu_source("${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dispatch_cuda_biot_savart_segment_eval.cu")
    tenuon_configure_cu_source("${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dispatch_cuda_biot_savart_segment_matrix.cu")
    tenuon_configure_cu_source("${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dispatch_cuda_biot_savart_ray_eval.cu")
    tenuon_configure_cu_source("${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dispatch_cuda_biot_savart_ray_matrix.cu")
    tenuon_configure_cu_source("${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dispatch_cuda_biot_savart_polyline.cu")
    tenuon_configure_cu_source("${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dispatch_cuda_biot_savart_vjp.cu")
    tenuon_configure_cu_source("${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dispatch_cuda_biot_savart_loop.cu")
    tenuon_configure_cu_source("${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dispatch_cuda_laplace_polygon.cu")
    tenuon_configure_cu_source("${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dispatch_cuda_laplace_2d.cu")
    tenuon_configure_cu_source("${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dispatch_cuda_block_elim.cu")
    tenuon_configure_cu_source("${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dispatch_cuda_vec_ops.cu")
    tenuon_configure_cu_source("${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dispatch_cuda_matrix_layout.cu")
    tenuon_configure_cu_source("${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dispatch_cuda_line_singularity.cu")
    tenuon_configure_cu_source("${TENUON_DENSE_LU_SRC}")
    add_library(tenuon_ops_rocm STATIC
        src/ops/dispatch_cuda_biot_savart_segment_eval.cu
        src/ops/dispatch_cuda_biot_savart_segment_matrix.cu
        src/ops/dispatch_cuda_biot_savart_ray_eval.cu
        src/ops/dispatch_cuda_biot_savart_ray_matrix.cu
        src/ops/dispatch_cuda_biot_savart_polyline.cu
        src/ops/dispatch_cuda_biot_savart_vjp.cu
        src/ops/dispatch_cuda_biot_savart_loop.cu
        src/ops/dispatch_cuda_laplace_polygon.cu
        src/ops/dispatch_cuda_laplace_2d.cu
        src/ops/dispatch_cuda_block_elim.cu
        src/ops/dispatch_cuda_vec_ops.cu
        src/ops/dispatch_cuda_matrix_layout.cu
        src/ops/dispatch_cuda_line_singularity.cu
        src/ops/dense_lu.cu
    )
    target_link_libraries(tenuon_ops_rocm PUBLIC tenuon_core)
    tenuon_apply_cxx_flags(tenuon_ops_rocm)
    tenuon_apply_hip_flags(tenuon_ops_rocm ON)
    set_target_properties(tenuon_ops_rocm PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(tenuon_ops INTERFACE tenuon_ops_rocm)
    list(APPEND TENUON_EXPORT_TARGETS tenuon_ops_rocm)
endif()

# ---------------------------------------------------------------------------
# C++ package installation and find_package(Tenuon) support
# ---------------------------------------------------------------------------
if(NOT SKBUILD)
    install(TARGETS ${TENUON_EXPORT_TARGETS}
        EXPORT TenuonTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(EXPORT TenuonTargets
        FILE TenuonTargets.cmake
        NAMESPACE tenuon::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Tenuon
    )
    configure_package_config_file(
        cmake/TenuonConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/TenuonConfig.cmake"
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Tenuon
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/TenuonConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/TenuonConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/TenuonConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Tenuon
    )
endif()

# ---------------------------------------------------------------------------
# Python extension (_tenuon via nanobind)
# ---------------------------------------------------------------------------
if(TENUON_BUILD_PYTHON)
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_ROOT
    )
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_tenuon
        NB_STATIC
        src/python/module.cpp
        src/python/bind_core.cpp
        src/python/bind_ops.cpp
        src/python/bind_laplace.cpp
    )
    find_program(TENUON_GIT_EXECUTABLE git)
    set(TENUON_GIT_COMMIT_STR "unknown")
    if(TENUON_GIT_EXECUTABLE)
        execute_process(
            COMMAND "${TENUON_GIT_EXECUTABLE}" rev-parse --short HEAD
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            RESULT_VARIABLE TENUON_GIT_RESULT
            OUTPUT_VARIABLE TENUON_GIT_OUTPUT
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(TENUON_GIT_RESULT EQUAL 0 AND NOT TENUON_GIT_OUTPUT STREQUAL "")
            set(TENUON_GIT_COMMIT_STR "${TENUON_GIT_OUTPUT}")
        endif()
    endif()
    set(TENUON_CUDA_ARCH_STR "")
    if(TENUON_CUDA_ACTIVE AND DEFINED CMAKE_CUDA_ARCHITECTURES)
        string(JOIN ";" TENUON_CUDA_ARCH_STR ${CMAKE_CUDA_ARCHITECTURES})
    endif()
    set(TENUON_ROCM_ARCH_STR "")
    if(TENUON_ROCM_ACTIVE AND DEFINED CMAKE_HIP_ARCHITECTURES)
        string(JOIN ";" TENUON_ROCM_ARCH_STR ${CMAKE_HIP_ARCHITECTURES})
    endif()
    if(TENUON_INTERACT_FAST_MATH)
        set(TENUON_FAST_MATH_INT 1)
    else()
        set(TENUON_FAST_MATH_INT 0)
    endif()
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tenuon_build_info.hpp.in"
        "${CMAKE_CURRENT_BINARY_DIR}/generated/tenuon_build_info.hpp"
        @ONLY
    )
    target_include_directories(_tenuon PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(_tenuon PRIVATE tenuon_ops)
    tenuon_apply_cxx_flags(_tenuon)

    install(TARGETS _tenuon LIBRARY DESTINATION tenuon)
endif()

# ---------------------------------------------------------------------------
# C++ / CUDA unit tests
# ---------------------------------------------------------------------------
if(TENUON_BUILD_TESTS)
    enable_testing()

    function(tenuon_add_cpp_test test_name src_rel)
        set(full_src "${CMAKE_CURRENT_SOURCE_DIR}/${src_rel}")
        tenuon_configure_cu_source("${full_src}")
        add_executable(${test_name} "${full_src}")
        target_link_libraries(${test_name} PRIVATE tenuon_ops)
        tenuon_apply_cxx_flags(${test_name})
        tenuon_apply_cuda_flags(${test_name} OFF)
        tenuon_apply_hip_flags(${test_name} OFF)
        add_test(NAME ${test_name} COMMAND ${test_name})
    endfunction()

    tenuon_add_cpp_test(test_core_buffers tests/cpp/test_core_buffers.cu)
    tenuon_add_cpp_test(test_biot_savart tests/cpp/test_biot_savart.cu)
    tenuon_add_cpp_test(test_vec_ops tests/cpp/test_vec_ops.cu)
    tenuon_add_cpp_test(test_laplace_polygon tests/cpp/test_laplace_polygon.cu)
    tenuon_add_cpp_test(test_panel2d_and_block_elim tests/cpp/test_panel2d_and_block_elim.cu)

    add_executable(test_simd_math
        tests/cpp/test_simd_math.cpp
        tests/cpp/test_simd_math_avx512.cpp
    )
    target_link_libraries(test_simd_math PRIVATE tenuon_ops)
    target_compile_definitions(test_simd_math PRIVATE
        TENUON_HAVE_AVX2_DISPATCH=$<BOOL:${TENUON_ENABLE_AVX2_DISPATCH}>
        TENUON_HAVE_AVX512_DISPATCH=$<BOOL:${TENUON_ENABLE_AVX512_DISPATCH}>
    )
    tenuon_apply_cxx_flags(test_simd_math)
    if(TENUON_ENABLE_AVX2_DISPATCH)
        if(MSVC)
            set_source_files_properties(
                tests/cpp/test_simd_math.cpp
                PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
            )
        else()
            set_source_files_properties(
                tests/cpp/test_simd_math.cpp
                PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-ffp-contract=off"
            )
        endif()
    endif()
    if(TENUON_ENABLE_AVX512_DISPATCH)
        if(MSVC)
            set_source_files_properties(
                tests/cpp/test_simd_math_avx512.cpp
                PROPERTIES COMPILE_OPTIONS "/arch:AVX512"
            )
        else()
            set_source_files_properties(
                tests/cpp/test_simd_math_avx512.cpp
                PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mfma;-ffp-contract=off"
            )
        endif()
    endif()
    add_test(NAME test_simd_math COMMAND test_simd_math)
endif()

# ---------------------------------------------------------------------------
# Microbenchmarks
# ---------------------------------------------------------------------------
if(TENUON_BUILD_BENCHMARKS)
    function(tenuon_add_benchmark bench_name src_rel)
        set(full_src "${CMAKE_CURRENT_SOURCE_DIR}/${src_rel}")
        tenuon_configure_cu_source("${full_src}")
        add_executable(${bench_name} "${full_src}")
        target_link_libraries(${bench_name} PRIVATE tenuon_ops)
        tenuon_apply_cxx_flags(${bench_name})
        tenuon_apply_cuda_flags(${bench_name} OFF)
        tenuon_apply_hip_flags(${bench_name} OFF)
    endfunction()

    tenuon_add_benchmark(bench_stream_triad benchmarks/bench_stream_triad.cu)
    tenuon_add_benchmark(bench_biot_savart benchmarks/bench_biot_savart.cu)
    tenuon_add_benchmark(bench_laplace_polygon benchmarks/bench_laplace_polygon.cu)
endif()
