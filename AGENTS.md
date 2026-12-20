# Rules for AI coding agents

This file defines the working rules of the Tenuon repository for AI coding agents. Read it before you change anything.

## The project

Tenuon is a lean, open-source C++20, CUDA, and Python compute kernel library for scientific continuum mechanics.

## Architectural boundary (always)

- Tenuon is a compute kernel library, not a domain solver.
- **Never** add aerodynamic or domain-specific solver logic to Tenuon. Domain terms such as `VLM`, `LLT`, `3DP`, `wake`, `Kutta`, `wing`, `airfoil`, `Squire`, or `Dirichlet/Neumann BC` must not appear in Tenuon public APIs or C++ headers.
- `tenuon::core` and `tenuon::interact` stay 100% physics-agnostic.
- `tenuon::ops` exposes only pure, domain-neutral mathematical operators (such as Biot-Savart line integrals, 3D planar Laplace layer potentials, fused vector updates, and optional dense LU factorization).

## Engineering invariants (always)

- Template `tenuon::core` types on `Real` (`float` or `double`). Never hardcode `float` or `float3` in `tenuon::core`.
- Ship dual-backend parity (`cpu` with C++20/OpenMP and `cuda`) for every operator, exposed identically in Python.
- Never materialize `O(N^2)` intermediate arrays in pairwise reductions. Stream source tiles through shared memory in `O(N)` memory.
- Avoid per-step allocations in steady loops: support `DeviceBuffer::reserve()` / `resize()` without reallocation while `size <= capacity`, and use `ScratchArena` (`cudaMallocAsync`) for temporary workspaces.
- Keep strict IEEE-754 arithmetic as the default. Scope opt-in fast-math flags strictly to `tenuon_interact` and `tenuon_ops` CUDA targets behind `TENUON_INTERACT_FAST_MATH=OFF`.
- Pass an explicit `tenuon::core::Stream` to every CUDA copy, scratch allocation, and kernel launch. Never implicitly launch on legacy stream 0 or call `cudaDeviceSynchronize()` inside compute primitives.
- Release the Python GIL around every C++/CUDA entry point in `nanobind`.
- Verify zero local-memory spills (`0 bytes lmem`) on all hot CUDA kernels with `--ptxas-options=-v` (`scripts/check_ptxas_spills.py`).
- Enforce warning-clean builds (`/W4 /WX` on MSVC, `-Wall -Wextra -Wpedantic -Werror` on GCC/Clang).
- Never delete, skip, or weaken GPU code or GPU tests when building on a CPU-only host. Keep CUDA code and tests complete and ready to run on a CUDA host.

## Checks

Before committing changes, run:

```bash
ruff check .
cmake --build <build-dir>
ctest --test-dir <build-dir> --output-on-failure
pytest -v tests/python
```

- Every bug fix gets a regression test.
- Every compiled backend must agree with the reference implementation to documented precision tolerances.

## Code standards (always)

- **Language** of comments, docstrings, documents, and commit messages: simple technical English that follows ASD-STE100 (short sentences, active voice, one instruction per sentence).
- **Never** use the em dash character (Unicode U+2014) anywhere: code, comments, documents, or commit messages.
- **Python style**: PEP 8 with NumPy-style docstrings, checked by `ruff check .`.
- **Numbers in documents**: generate every benchmark and verification number with a script from the code. Never type a result by hand.

## Copyright and licenses (never)

- **Never** copy, translate, or closely paraphrase source code from other repositories or software tools (including sibling or external repositories), regardless of license.
- You may inspect other repositories read-only for context, interface conventions, or understanding. Do not copy code structure, comments, or implementation details.
- Implement kernels clean-room from published mathematical methods (papers, books, technical reports) and cite those primary sources in headers and documentation. Keep shared mathematical formulations within reason.
- **Never** add a third-party dependency without maintainer approval. Keep Python dependency versions bounded in `pyproject.toml`.

## Security (never)

- This repository is public. Treat everything you write here as public.
- **Never** commit credentials, API keys, tokens, machine identifiers, local hostnames, or personal data.

## Commits

- Keep one logical change per commit, with a concise commit message explaining what changed and why.
- Verify `git diff --cached --stat` before every commit so no build artifacts or untracked local files enter the commit.
