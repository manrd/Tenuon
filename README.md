# Tenuon

Tenuon is a lean C++20, CUDA, ROCm/HIP, and Python compute kernel library for scientific continuum mechanics.

## Architecture

Tenuon separates execution engines from mathematical operators and keeps all interfaces strictly domain-neutral:

- `tenuon::core`: `Real`-templated device/host buffers, stream-ordered scratch arenas, RAII streams, non-owning POD views, and backend dispatch (`cpu`, `cuda`, and `rocm`).
- `tenuon::interact`: physics-agnostic tiled pairwise reductions (`tiled_reduce`), coalesced dense matrix assembly (`tiled_assemble`), and fused vector operations (`vec_ops`).
- `tenuon::ops`: domain-neutral vector-calculus and Green's-function kernels (regularized Biot-Savart segment and ray integrals, 3D planar polygon Laplace single-layer and double-layer potentials, fused vector updates, and optional dense LU factorization with cuSOLVER or rocSOLVER).
- `tenuon` (Python): `scikit-build-core` + `nanobind` extension with GIL-free entry points and zero-copy DLPack array exchange across NumPy, PyTorch, and CuPy.

## Documentation

- Consumer mathematical and data-layout contract: [docs/ventorum_contract.md](docs/ventorum_contract.md)
- AMD ROCm/HIP build and run rules: [docs/rocm.md](docs/rocm.md)
- Repository engineering rules: [AGENTS.md](AGENTS.md)

## License

MIT License. See [LICENSE](LICENSE).
