# Per-target compiler and linker flag helpers for Tenuon.
# Supports Windows MSVC, Linux GCC/Clang, and optional CUDA nvcc.

include(CheckCXXCompilerFlag)

function(tenuon_apply_cxx_flags target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/W4>
            $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>
            $<$<COMPILE_LANGUAGE:CXX>:/permissive->
            $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
            $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
        )
        # Keep strict IEEE-754 floating-point semantics by default.
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/fp:precise>
        )
    else()
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-Wall>
            $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
            $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
        )
    endif()

    if(OpenMP_CXX_FOUND)
        target_link_libraries(${target_name} PUBLIC OpenMP::OpenMP_CXX)
    endif()
endfunction()

function(tenuon_apply_cuda_flags target_name allow_fast_math)
    if(NOT TENUON_CUDA_ACTIVE)
        return()
    endif()

    target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
        $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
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
            target_compile_options(${target_name} PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp>
            )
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

function(tenuon_configure_cu_source file_path)
    # When CUDA is disabled, compile .cu files as standard C++20 translation units.
    if(NOT TENUON_CUDA_ACTIVE)
        set_source_files_properties(${file_path} PROPERTIES LANGUAGE CXX)
        if(MSVC)
            set_source_files_properties(${file_path} PROPERTIES COMPILE_OPTIONS "/TP")
        else()
            set_source_files_properties(${file_path} PROPERTIES COMPILE_OPTIONS "-x;c++")
        endif()
    endif()
endfunction()
