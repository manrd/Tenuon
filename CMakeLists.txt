cmake_minimum_required(VERSION 3.22)

project(tenuon VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build options
option(TENUON_ENABLE_CUDA "Enable NVIDIA CUDA backend (AUTO if not explicitly OFF)" OFF)
option(TENUON_ENABLE_CUSOLVER "Enable optional cuSOLVER dense LU wrapper" OFF)
option(TENUON_INTERACT_FAST_MATH "Enable --use_fast_math strictly on interact/ops CUDA targets" OFF)
option(TENUON_PTXAS_VERBOSE "Pass --ptxas-options=-v to nvcc for register/spill auditing" OFF)
option(TENUON_BUILD_PYTHON "Build nanobind Python extension (_tenuon)" ON)
option(TENUON_BUILD_TESTS "Build C++ unit tests" ON)
option(TENUON_BUILD_BENCHMARKS "Build C++/CUDA microbenchmarks" ON)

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

find_package(OpenMP)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerFlags)

# ---------------------------------------------------------------------------
# tenuon_core library
# ---------------------------------------------------------------------------
set(TENUON_CORE_SOURCES
    src/core/stream.cu
    src/core/scratch_arena.cu
)
foreach(src_file IN LISTS TENUON_CORE_SOURCES)
    tenuon_configure_cu_source("${CMAKE_CURRENT_SOURCE_DIR}/${src_file}")
endforeach()

add_library(tenuon_core STATIC ${TENUON_CORE_SOURCES})
add_library(tenuon::core ALIAS tenuon_core)

target_include_directories(tenuon_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_definitions(tenuon_core PUBLIC
    TENUON_ENABLE_CUDA=$<BOOL:${TENUON_CUDA_ACTIVE}>
    TENUON_ENABLE_CUSOLVER=$<AND:$<BOOL:${TENUON_CUDA_ACTIVE}>,$<BOOL:${TENUON_ENABLE_CUSOLVER}>>
)

tenuon_apply_cxx_flags(tenuon_core)
tenuon_apply_cuda_flags(tenuon_core OFF)

if(TENUON_CUDA_ACTIVE)
    target_link_libraries(tenuon_core PUBLIC CUDA::cudart)
    if(TENUON_ENABLE_CUSOLVER)
        target_link_libraries(tenuon_core PUBLIC CUDA::cusolver)
    endif()
endif()

# Position-independent code required when linking static libraries into Python extension.
set_target_properties(tenuon_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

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
    )
    target_link_libraries(_tenuon PRIVATE tenuon_core)
    tenuon_apply_cxx_flags(_tenuon)

    install(TARGETS _tenuon LIBRARY DESTINATION tenuon)
endif()

# ---------------------------------------------------------------------------
# C++ / CUDA unit tests
# ---------------------------------------------------------------------------
if(TENUON_BUILD_TESTS)
    enable_testing()

    set(TEST_CORE_SRC "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/test_core_buffers.cu")
    tenuon_configure_cu_source("${TEST_CORE_SRC}")

    add_executable(test_core_buffers "${TEST_CORE_SRC}")
    target_link_libraries(test_core_buffers PRIVATE tenuon_core)
    tenuon_apply_cxx_flags(test_core_buffers)
    tenuon_apply_cuda_flags(test_core_buffers OFF)
    add_test(NAME test_core_buffers COMMAND test_core_buffers)
endif()

# ---------------------------------------------------------------------------
# Microbenchmarks
# ---------------------------------------------------------------------------
if(TENUON_BUILD_BENCHMARKS)
    set(BENCH_TRIAD_SRC "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/bench_stream_triad.cu")
    tenuon_configure_cu_source("${BENCH_TRIAD_SRC}")

    add_executable(bench_stream_triad "${BENCH_TRIAD_SRC}")
    target_link_libraries(bench_stream_triad PRIVATE tenuon_core)
    tenuon_apply_cxx_flags(bench_stream_triad)
    tenuon_apply_cuda_flags(bench_stream_triad OFF)
endif()
