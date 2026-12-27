# AMD ROCm/HIP backend: build and run

This page gives the build and run rules of the ROCm/HIP backend. Measured numbers are in the generated reports (`docs/v0.9_rocm_benchmark_report.md`, `docs/v0.9_gpu_gate_report.md`).

## Requirements

- ROCm 6.x or newer with `hip`, `rocblas` and `rocsolver` (rocBLAS and rocSOLVER are needed only for `DenseLU` and `dense_lu_batch_solve`).
- CMake 3.22 or newer and Ninja.
- The ROCm Clang as both the HIP compiler and the host C++ compiler (see below).

## Compilers

Use the ROCm Clang, not the `hipcc` wrapper. CMake refuses `hipcc` as `CMAKE_HIP_COMPILER`.

Use the same Clang for host C++. Clang assumes that a caller extends 8-bit and 16-bit integer arguments to 32 bits. GCC does not do this, and the x86-64 System V ABI does not require it. A caller from GCC can therefore pass a `Backend` value (an 8-bit enum) with garbage in the upper bits to HIP code from Clang. When a ROCm build gets no C++ compiler, CMake selects the HIP compiler before `project()`. A ROCm build with another C++ compiler stops at configure time with this explanation.

```bash
cmake -S . -B build-rocm -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=<gfx target> \
  -DTENUON_ENABLE_ROCM=ON -DTENUON_ENABLE_ROCSOLVER=ON \
  -DTENUON_HIP_SPILL_VERBOSE=ON -DTENUON_WARNINGS_AS_ERRORS=ON
```

For the Python wheel, scikit-build-core sets its own C++ compiler. Give the ROCm Clang in `CMAKE_ARGS`:

```bash
CMAKE_ARGS="-DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=<gfx target> -DTENUON_ENABLE_ROCM=ON -DTENUON_ENABLE_ROCSOLVER=ON" \
  pip install --no-deps --force-reinstall .
```

## Environment variables

| Variable | Default on ROCm | Effect |
|---|---|---|
| `TENUON_GPU_ALLOCATOR` | `pool` | `pool` or `async`, see "GPU memory allocator". |
| `TENUON_GPU_PRELOAD` | `1` | `0` switches the preload at import off, see "First call". |
| `TENUON_DLL_DIRS` | empty | Additional folders for DLL files on native Windows. |

## Floating-point policy

HIP code compiles with `-ffp-contract=off`, the same policy as the CPU SIMD sources. The Clang default for HIP (`-ffp-contract=fast-honor-pragmas`) joins a multiplication and an addition of different statements. Cross products with a small result then round differently from the CPU reference, and the float64 results do not agree within `1e-12`. Kernels can call `fma()` explicitly where an accuracy argument exists.

## Integer arithmetic in float64 kernels

RDNA GPUs run a float64 instruction at 1/16 to 1/32 of the float32 rate. A 32-bit integer multiply-add with a 64-bit sum is about eight times faster than a float64 instruction. Some float64 kernels therefore use 64-bit fixed-point numbers with a common exponent for each vector. The headers `fixed_point.hpp`, `biot_savart_fixed.hpp`, `biot_savart_fixed_pair.hpp`, `biot_savart_fixed_matrix.cuh`, `laplace_fixed_math.hpp` and `laplace_polygon_fixed.hpp` give the methods and the error bounds. The results have float64 accuracy, and the tests compare them with values of a higher precision.

These kernels run only on RDNA GPUs (gfx10, gfx11 and gfx12). CDNA GPUs have a fast float64 unit and use the float64 kernels. Pairs outside the range of the fixed-point forms go to the float64 reference functions. An infinite or NaN operand gives NaN. In this case the other backends are different: they give an infinite sum for an infinite strength, and no term for an infinite core radius.

The float64 velocity sums and matrices compute a record of each source once and use it for up to eight targets. A target next to a node or next to the line of a source needs more digits than this form has. The kernel evaluates such a pair with the form for single pairs. When most pairs need that form, for example for segments that are much longer than the distance of the targets, a kernel uses only the form for single pairs. The sum is then about two times slower, with the same accuracy.

The matrices use these kernels from about 512 pairs of a target and a source for each SIMD unit. A smaller matrix uses the kernels with one thread for each entry, because their code starts faster. A large matrix adds all parts of an entry in one integer sum and rounds the entry once. With `col_index`, this sum has all sources of the column, in ascending order. The result is deterministic, but its last bits can be different from a float64 sum of the entries of the single sources.

## Float32 line integrals and 2D sums

On RDNA GPUs, the float32 operators for segments, rays, polylines, closed loops and the projected 2D sum have their own kernels, also for batches. Operators with float64 inputs and float32 results use the same kernels. The headers `biot_savart_compact_pair.hpp`, `biot_savart_compact_sums.cuh`, `biot_savart_compact_matrix.cuh`, `biot_savart_compact_projected.cuh` and `biot_savart_batch_compact.cuh` give the formulas and the error estimates.

- **Pairs.** No formula loses digits by cancellation. A pair uses the general form of the CPU backend if the reciprocal of its denominator is not a normal float32 number. This occurs for a target on a source, for a value that is not finite, and for extreme length units. With `regularization="cutoff"`, a target next to the cutoff distance does this too, so all backends make the same decision.
- **Sums.** A kernel adds 16 terms in float32 and then adds this part to a sum with an error term. With `accumulate="float64"`, each term goes to the sum with the error term. The rounding error of the sum thus does not grow with the number of sources.
- **Batches.** All cases of a batch have the same targets and the same sources. A kernel evaluates up to eight cases together. It computes the parts that do not depend on the case, for example the legs of a path, once for these cases.
- **Large outputs.** When a float32 matrix or tensor needs at least 256 KiB for each SIMD unit (28 MB on an RX 7700 XT, 8 MB on an RX 6500 XT), a unit of work computes 64 columns, starts at a 256-byte line, and writes both 128-byte halves directly one after the other (`line_stores.cuh`). Batched matrices and tensors use the same form when all cases have the same alignment.
- **Float64 inputs.** The kernel divides each coordinate into two float32 numbers with at least 48 bits together. The difference of two large coordinates that are near to each other is thus accurate in float32.

These kernels do not use float64 instructions for a normal pair. If float32 accuracy is sufficient, they are the fast path on RDNA GPUs. With large coordinates, give float64 inputs and `out_dtype="float32"`.

Small matrices (less than about 512 pairs of a target and a source for each SIMD unit) and CDNA GPUs use the general kernels.

## Backend branches in shared headers

Do not put a ROCm branch into a function template that a CPU translation unit also instantiates. The program then has two different copies of one function. The linker keeps one of them, and this can be the copy without the branch. Put the branch into a function that only GPU translation units use, for example a function with the suffix `_cuda`. For `tiled_reduce()` and `tiled_assemble()`, add an overload of `launch_own_kernel()` (see `interact/concepts.hpp`).

## GPU memory allocator

`DeviceBuffer` and the work memory of the operators use the allocator that `TENUON_GPU_ALLOCATOR` selects at run time:

- `pool` (default on ROCm): a Tenuon stream-ordered caching pool on top of `hipMalloc`. The same stream can reuse a freed block at once. Another stream can reuse it only when the stream that freed it is idle or does not exist any more.
- `async` (default on CUDA): the allocator of the runtime (`hipMallocAsync` or `cudaMallocAsync`).

With ROCm 7.2 under WSL2, one `hipMallocAsync`, `hipFreeAsync` and synchronization of the stream costs about 6 ms. So the pool is the default for ROCm. `tenuon.gpu_allocator()` and `tenuon.gpu_pool_stats()` report the allocator and the counters of the pool.

A free puts no command on the stream. The usual method, an event record at each free, is slow under WSL2: each event record is a separate submission to the GPU and adds 0.02 to 0.035 ms to the next wait (ROCm 7.2.1). If your code records events between small kernels, it has the same cost.

### Streams that end

A freed block stays in the pool when its stream ends. A Tenuon stream waits for its work before it ends, so other streams can then use the block at once. The pool has these rules for a stream that Tenuon did not create, for example a PyTorch stream in the argument `stream=`:

- Wait for the work of the stream before you destroy it. After the end of the stream, the pool gives its blocks to other streams without a wait. The runtime can also give the handle of a destroyed stream to a new stream.
- While the stream exists, only this stream can use the blocks that it freed. The C++ function `tenuon::core::gpu_pool_trim()` gives them back to the driver.
- `hipStreamPerThread` is one handle, but it names a different stream in each thread. So a free on this handle records an event, and the next user of the block waits for it on the GPU.

The reason for these rules is a fault of the HIP runtime (measured with ROCm 7.2.1 on Linux and ROCm 7.13 on Windows). `hipEventQuery` and `hipEventSynchronize` read the stream object of the event, also after `hipStreamDestroy`. They can then stop the process or never return. `hipEventRecord` with a destroyed stream has the same fault. `hipStreamWaitEvent` on a stream that exists and `hipEventDestroy` are safe. If your code keeps events for longer than their streams, use only these two functions for them.

## First call

The HIP runtime loads a code object at the first launch of one of its kernels. The first memory allocation of a process is also slow (about 0.5 ms with ROCm 7.2 under WSL2). `import tenuon` starts one empty kernel of each translation unit and puts three blocks of 2 MiB into the pool. So the first operator calls do not wait for this work. Set `TENUON_GPU_PRELOAD=0` to keep the import free of GPU work.

## OpenMP

HIP translation units compile with `-fopenmp`, and the ROCm Clang emits calls into the LLVM OpenMP runtime (`libomp`). CMake finds the `libomp` of the HIP compiler and links it to the HIP targets. The installed Python module keeps its folder in the RPATH.

## Spill audit

Build with `-DTENUON_HIP_SPILL_VERBOSE=ON`, save the build log, and run:

```bash
python scripts/check_hip_spills.py <build log> --table
```

The ROCm Clang prints the resources of each kernel with `-Rpass-analysis=kernel-resource-usage`. The audit fails when the log has no kernel record, or when a kernel uses scratch memory, a dynamic stack, or spills of scalar or vector registers.

The build switches one compiler pass off for device code (`-mllvm=-disable-machine-licm`). This pass moves 64-bit constants out of the loops of a kernel. Each constant then holds two scalar registers for the full loop, and this causes most of the scalar spills in float64 kernels.

The result depends on the compiler release and on the GPU target. Run the audit for the compiler and for the targets that you ship.

## Streams

Every operator accepts `stream=` with a `tenuon.Stream`, a PyTorch stream or a CuPy stream. `DenseLU` accepts only a `tenuon.Stream`.

Without this argument, an operator uses a stream that Tenuon creates for the calling thread. The runtime keeps this stream in order with its default stream, and PyTorch uses the default stream. So an operator can use the results of earlier PyTorch operations, and later PyTorch operations can use its results. A stream from `torch.cuda.Stream()` does not have this order. Wait for its work before you use or free its tensors on the default stream.

An operator returns when its kernels are in the queue of the stream. It does not wait for the GPU, because it gives its work memory back on the stream. Only `DenseLU` waits: for the status of the factorization (not with `sync_info=False`), and for the stop test of the refinement with mixed precision. To measure the time of an operator, wait for the stream.

For the shortest calls, give the result array in `out=`. Without it, each call makes a new tensor.

## WSL2

ROCm under WSL2 uses the `librocdxg` runtime library. Set `HSA_ENABLE_DXG_DETECTION=1` for ROCm releases before 7.13. The profiler (`rocprofv3`) and the debugger agent do not run under WSL2, so hardware counters are not available there. ROCm under WSL2 supports RDNA 3 and newer GPUs only. For older GPUs, use a native Windows build.

A small operator call takes 0.08 to 0.10 ms under WSL2, because the start of a kernel and the wait for its end go through the host driver. The kernel itself often needs less than 0.01 ms of this time. Each launch wakes a thread of `librocdxg`, and this thread gives the work to the driver of the host. Every GPU library has this cost: the addition of two small PyTorch tensors and the wait for its end take 0.08 ms on the same computer. On native Windows (ROCm 7.13, Radeon RX 6500 XT), the same addition takes 0.045 ms.

## Native Windows

AMD ships the ROCm SDK for Windows as Python packages, one index for each GPU family (`https://repo.amd.com/rocm/whl/<family>/`, for example `gfx103X-all` for RDNA 2). `rocm[libraries]` gives the runtime, and `rocm[devel]` gives the build files.

Build rules:

- Run the build in an MSVC developer environment (`vcvars64.bat`). The ROCm Clang uses the headers and libraries of MSVC.
- Give the ROCm Clang as `CMAKE_HIP_COMPILER`. With no C++ compiler from the user, CMake uses it for C++ too. CMake does not mix this GNU-like Clang with MSVC in one project.
- Set `HIP_PLATFORM=amd`. Do not set `ROCM_PATH` or `HIP_PATH` to the SDK root, because the Clang then looks for the device libraries in the wrong folder.
- The SDK can come without the LLVM OpenMP runtime. Then the HIP units compile without OpenMP, and CMake prints a status message. To build all units without OpenMP, give `-DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON`.

```bat
set HIP_PLATFORM=amd
cmake -S . -B build-rocm-win -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_HIP_COMPILER=<SDK root>\lib\llvm\bin\clang++.exe ^
  -DCMAKE_HIP_ARCHITECTURES=gfx1032;gfx1034 -DCMAKE_PREFIX_PATH=<SDK root> ^
  -DTENUON_ENABLE_ROCM=ON -DTENUON_ENABLE_ROCSOLVER=ON ^
  -DTENUON_HIP_SPILL_VERBOSE=ON -DTENUON_WARNINGS_AS_ERRORS=ON ^
  -DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON
```

At run time, the C++ executables need the `bin` folders of the `_rocm_sdk_core` and `_rocm_sdk_libraries_<family>` packages on `PATH`. The Python package finds these folders itself. Before it loads `_tenuon`, it adds these folders to the DLL search path: the folders in `TENUON_DLL_DIRS`, the `bin` folders of `HIP_PATH` and `ROCM_PATH`, and the `bin` folders of the `_rocm_sdk_*` packages in `sys.path`. For tests with PyTorch, use the ROCm PyTorch package of the same index.

### Event records and copies to pageable host memory

HIP on native Windows has this fault (measured with ROCm 7.13 on RDNA 2): when the last command of a stream is an event record, a following copy to pageable host memory on that stream can return old device data in place of the results of the kernels before the event. The fault occurs when the kernels get their device pointers inside by-value structs, as all Tenuon views do. The event flags do not change it.

Tenuon records its own events with `tenuon::core::detail::gpu_record_event`, which adds an empty kernel after the record on Windows ROCm. If your code records an event after a Tenuon operation and then copies a result to pageable host memory, synchronize the event or the stream before the copy, or copy to pinned host memory.

## Wave size

RDNA GPUs run the kernels with waves of 32 lanes, and CDNA GPUs run them with waves of 64 lanes. The kernels of the RDNA headers (`*_rocm.cuh`) that exchange values between the lanes of a wave need 32 lanes, and a CDNA GPU does not start them. The other cooperative kernels use a shuffle width of 32 lanes, which is correct for both sizes.
