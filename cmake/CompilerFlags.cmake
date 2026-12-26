# Author: Manuel Alejandro Rodriguez Diaz, PhD
# Per-target compiler and linker flag helpers for Tenuon.
# Supports Windows MSVC, Linux GCC/Clang, and optional CUDA nvcc.
#
# Floating-Point Policy:
#   - Strict IEEE-754 arithmetic is the default (/fp:precise on MSVC; no fast-math).
#   - Automatic FMA contraction is disabled on device code (--fmad=false on nvcc)
#     so device arithmetic matches host evaluation order bit for bit. Explicit
#     fused operations use Math<Real>::fma on both backends.
#   - Cross-backend numerical parity is verified to < 1e-12 relative L2 in FP64
#     and < 1e-5 in FP32.
#   - HIP uses -ffp-contract=off, the same policy as nvcc and the CPU SIMD sources.
#   - Opt-in fast math (TENUON_INTERACT_FAST_MATH=ON) is scoped strictly to CUDA
#     and HIP interact/ops targets.

include(CheckCXXCompilerFlag)

function(tenuon_apply_cxx_flags target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/W4>
            $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>
            $<$<COMPILE_LANGUAGE:CXX>:/permissive->
            $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
            $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
            $<$<COMPILE_LANGUAGE:CXX>:/fp:precise>
        )
        if(TENUON_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:/WX>
            )
        endif()
    else()
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-Wall>
            $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
            $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
        )
        if(TENUON_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:-Werror>
            )
        endif()
    endif()

    if(OpenMP_CXX_FOUND)
        if(MSVC AND TENUON_MSVC_OPENMP_LLVM)
            target_compile_options(${target_name} PUBLIC
                $<$<COMPILE_LANGUAGE:CXX>:/openmp:llvm>
            )
        else()
            target_link_libraries(${target_name} PUBLIC OpenMP::OpenMP_CXX)
        endif()
    endif()
endfunction()

function(tenuon_apply_cuda_flags target_name allow_fast_math)
    if(NOT TENUON_CUDA_ACTIVE)
        return()
    endif()

    target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
        $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
    )

    if(TENUON_PTXAS_VERBOSE)
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>
        )
    endif()

    if(MSVC)
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/permissive->
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc>
        )
        if(OpenMP_CXX_FOUND)
            if(TENUON_MSVC_OPENMP_LLVM)
                target_compile_options(${target_name} PRIVATE
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp:llvm>
                )
            else()
                target_compile_options(${target_name} PRIVATE
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp>
                )
            endif()
        endif()
    else()
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wextra>
        )
        if(OpenMP_CXX_FOUND)
            target_compile_options(${target_name} PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>
            )
        endif()
    endif()

    # Fast math is opt-in and scoped strictly to interact/ops CUDA targets.
    if(allow_fast_math AND TENUON_INTERACT_FAST_MATH)
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
        )
    endif()
endfunction()

function(tenuon_apply_hip_flags target_name allow_fast_math)
    if(NOT TENUON_ROCM_ACTIVE)
        return()
    endif()

    target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:-Wall>
        $<$<COMPILE_LANGUAGE:HIP>:-Wextra>
        $<$<COMPILE_LANGUAGE:HIP>:-Wpedantic>
    )
    if(TENUON_WARNINGS_AS_ERRORS)
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:HIP>:-Werror>
        )
    endif()

    # Clang for HIP defaults to -ffp-contract=fast-honor-pragmas, which fuses multiply
    # and add across statements. Near-cancelling cross products (target almost on the
    # line of a segment) then round differently from the CPU reference, and FP64 parity
    # misses 1e-12. Use -ffp-contract=off, the same policy as the CPU SIMD sources.
    # Kernels can still call fma() explicitly where an accuracy argument exists.
    target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off>
    )

    # Without a launch bound, HIP assumes blocks of up to 1024 threads and limits the
    # vector registers of a thread so that such a block fits on a compute unit. On
    # RDNA 2 this makes large kernels spill vector registers. The kernels use blocks of
    # at most 256 threads. Kernels with larger blocks need __launch_bounds__.
    target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:--gpu-max-threads-per-block=256>
    )

    # The machine-level loop-invariant code motion of the AMDGPU back end hoists 64-bit
    # constants (for example polynomial coefficients) out of the kernel loops. Each one
    # then holds two SGPRs for the whole loop, and many float64 kernels spill SGPRs. The
    # pass has no measurable effect on the run time of the kernels, so it is off for
    # device code. The loop optimizations of the LLVM IR stay on.
    include(CheckCompilerFlag)
    # Do not link in this check. On Windows, the HIP link step prints a warning about an
    # unused argument, and CMake then reports that the compiler does not accept the flag.
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    check_compiler_flag(HIP "-mllvm=-disable-machine-licm" TENUON_HIP_HAS_DISABLE_MACHINE_LICM)
    unset(CMAKE_TRY_COMPILE_TARGET_TYPE)
    if(TENUON_HIP_HAS_DISABLE_MACHINE_LICM)
        target_compile_options(${target_name} PRIVATE
            "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-Xarch_device -mllvm=-disable-machine-licm>"
        )
    else()
        message(STATUS "The HIP compiler does not accept -mllvm=-disable-machine-licm. "
            "Some float64 kernels can spill SGPRs.")
    endif()

    # ROCm 7 Clang prints per-kernel resource usage with the kernel-resource-usage
    # remark. The older amdgpu-resource-usage name prints nothing.
    if(TENUON_PTXAS_VERBOSE OR TENUON_HIP_SPILL_VERBOSE)
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:HIP>:-Rpass-analysis=kernel-resource-usage>
        )
    endif()

    if(OpenMP_CXX_FOUND AND TENUON_HIP_OPENMP_LIBRARY)
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:HIP>:-fopenmp>
        )
        # Clang emits libomp calls for HIP objects. Link libomp publicly so that
        # consumers of a static HIP library (tests, the Python module) resolve them.
        target_link_libraries(${target_name} PUBLIC "${TENUON_HIP_OPENMP_LIBRARY}")
    elseif(OpenMP_CXX_FOUND)
        # No LLVM OpenMP runtime next to the HIP compiler (possible on Windows): the
        # HIP units compile without OpenMP, and their OpenMP pragmas are ignored.
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:HIP>:-Wno-source-uses-openmp>
        )
    endif()

    # Fast math is opt-in and scoped strictly to interact/ops HIP targets.
    if(allow_fast_math AND TENUON_INTERACT_FAST_MATH)
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:HIP>:-ffast-math>
        )
    endif()
endfunction()

function(tenuon_configure_cu_source file_path)
    # When ROCm is enabled, compile .cu files as HIP translation units.
    # When neither CUDA nor ROCm is enabled, compile .cu files as standard C++20.
    if(TENUON_ROCM_ACTIVE)
        set_source_files_properties(${file_path} PROPERTIES LANGUAGE HIP)
    elseif(NOT TENUON_CUDA_ACTIVE)
        set_source_files_properties(${file_path} PROPERTIES LANGUAGE CXX)
        if(MSVC)
            set_source_files_properties(${file_path} PROPERTIES COMPILE_OPTIONS "/TP")
        else()
            set_source_files_properties(${file_path} PROPERTIES COMPILE_OPTIONS "-x;c++")
        endif()
    endif()
endfunction()
