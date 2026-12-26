# Consumer Interface Contract (VENTORUM)

This document records the mathematical and data-interface requirements audited from the primary consumer repository (VENTORUM). It defines exact operator formulas, sign conventions, polygon winding rules, array layouts, data types, and dense linear-algebra usage so Tenuon v0.1 stays 100% domain-neutral while achieving numerical parity with the consumer.

All Tenuon C++ headers and Python APIs remain strictly domain-neutral. No aerodynamic or solver-specific terminology appears in Tenuon code.

---

## 1. Required Mathematical Operators

The consumer evaluates the following domain-neutral mathematical kernels:

| Consumer Workload | Tenuon Domain-Neutral Operator (`tenuon::ops`) | Primary Output Shapes |
| --- | --- | --- |
| Finite straight filament induced velocity and normal projection | `biot_savart_segment_eval`, `biot_savart_segment_matrix` | `(N_t, 3)`, `(N_t, N_s)` |
| Semi-infinite straight ray induced velocity and normal projection | `biot_savart_ray_eval`, `biot_savart_ray_matrix` | `(N_t, 3)`, `(N_t, N_s)` |
| Closed polygon boundary loop integral (4-corner or polyline) | Composed from `biot_savart_segment` (and optional fused loop kernel) | `(N_t, 3)`, `(N_t, N_s)` |
| Constant-density planar tri/quad Laplace single-layer and double-layer potentials | `precompute_polygons_3d`, `laplace_polygon_matrices`, `laplace_polygon_eval` | `(N_t, N_p)`, `(N_t,)`, `(N_t, 3)` |
| Matrix-free single-layer multi-column product $B \sigma$ and pair sum $(C_a + s C_b)$ | `laplace_polygon_pair_matrices`, `laplace_polygon_single_matvec` | `(N_t, N_p)`, `(N_t, K)` ($K \le 6$ typical) |
| In-VRAM vector linear combinations and state updates | `axpby`, `axpbypcz`, `fused_update_vec3` | `(N,)`, `(N, 3)` |
| Repeated dense linear solves with one factorized matrix | Optional `DenseLU<Real>` (`TENUON_ENABLE_CUSOLVER`) | Factorize `(N, N)`, solve `(N, K)` |

---

## 2. Mathematical Sign and Winding Conventions

### 2.1 Biot-Savart Line Integrals (Right-Hand Rule)

1. **Finite segment** from $\mathbf{x}_a$ to $\mathbf{x}_b$ with tangent $\mathbf{r}_0 = \mathbf{x}_b - \mathbf{x}_a$, target $\mathbf{x}_p$, relative vectors $\mathbf{r}_1 = \mathbf{x}_p - \mathbf{x}_a$ and $\mathbf{r}_2 = \mathbf{x}_p - \mathbf{x}_b$:
   - Cross-product orientation follows the standard right-hand rule:
     $$\mathbf{c} = \mathbf{r}_1 \times \mathbf{r}_2 = \mathbf{r}_0 \times \mathbf{r}_1$$
   - Example check: for $\mathbf{x}_a = (0, 0, 0)$, $\mathbf{x}_b = (1, 0, 0)$, and $\mathbf{x}_p = (0.5, 1, 0)$, $\mathbf{c} = (0, 0, +1)$ so positive strength induces velocity in $+z$.

2. **Semi-infinite ray** starting at $\mathbf{x}_a$ along unit direction $\hat{\mathbf{d}}$ ($|\hat{\mathbf{d}}| = 1$), relative vector $\mathbf{r} = \mathbf{x}_p - \mathbf{x}_a$:
   - Cross-product orientation follows the same right-hand rule:
     $$\mathbf{c} = \hat{\mathbf{d}} \times \mathbf{r}$$

### 2.2 Regularization Policies for Singular Line Integrals

The audit found two distinct regularization models in use across the consumer, plus the algebraic fallback:

1. **`FiniteScully` (Consumer default for filament and ring kernels):**
   The smoothing radius $r_c \ge 0$ acts on the distance $D$ from the target point to the finite filament (Scully 1975; Vatistas et al. 1991, $n = 1$), multiplying the exact Biot-Savart kernel by $D^2 / (D^2 + r_c^2)$. Both $D^2$ and its first derivative are continuous across segment endpoints.
   - **Finite segment:** Let $d_{01} = \mathbf{r}_0 \cdot \mathbf{r}_1$, $d_{02} = \mathbf{r}_0 \cdot \mathbf{r}_2$, $r_1 = \sqrt{|\mathbf{r}_1|^2 + \epsilon}$, $r_2 = \sqrt{|\mathbf{r}_2|^2 + \epsilon}$.
     - Over the segment ($d_{01} \ge 0$ and $d_{02} \le 0$):
       $$\mathbf{u}(\mathbf{x}_p) = \frac{\Gamma}{4\pi} \, \frac{\mathbf{r}_1 \times \mathbf{r}_2}{|\mathbf{r}_1 \times \mathbf{r}_2|^2 + r_c^2 |\mathbf{r}_0|^2} \, \left(\mathbf{r}_0 \cdot \left(\frac{\mathbf{r}_1}{r_1} - \frac{\mathbf{r}_2}{r_2}\right)\right)$$
       Implementation note: Tenuon evaluates the projection factor $\mathbf{r}_0 \cdot (\mathbf{r}_1 / r_1 - \mathbf{r}_2 / r_2)$ in cancellation-free algebraic form using the exact identity $\mathbf{r}_0 \cdot (\mathbf{r}_1/r_1 - \mathbf{r}_2/r_2) = (r_1 + r_2)(r_1 r_2 - \mathbf{r}_1 \cdot \mathbf{r}_2) / (r_1 r_2)$, replacing $r_1 r_2 - \mathbf{r}_1 \cdot \mathbf{r}_2$ with $|\mathbf{r}_1 \times \mathbf{r}_2|^2 / (r_1 r_2 + \mathbf{r}_1 \cdot \mathbf{r}_2)$ when $\mathbf{r}_1 \cdot \mathbf{r}_2 \ge 0$. This preserves full precision for slender segments ($h \ll L$).
     - Outside the segment ($d_{01} < 0$ or $d_{02} > 0$), with $D^2 = |\mathbf{r}_1|^2$ if $d_{01} < 0$ else $|\mathbf{r}_2|^2$, and $e = r_1 r_2 + \mathbf{r}_1 \cdot \mathbf{r}_2$:
       $$\mathbf{u}(\mathbf{x}_p) = \frac{\Gamma}{4\pi} \, \frac{(\mathbf{r}_1 \times \mathbf{r}_2)(r_1 + r_2)}{r_1 r_2 \, e} \, \frac{D^2}{D^2 + r_c^2}$$
     - Guard denominator against zero with $\epsilon = 10^{-300}$ (FP64) or $\epsilon = 10^{-30}$ (FP32), returning zero when the denominator is at or below $\epsilon$.
   - **Semi-infinite ray:** Let $a = \hat{\mathbf{d}} \cdot \mathbf{r}$, $\mathbf{c} = \hat{\mathbf{d}} \times \mathbf{r}$, $r = \sqrt{|\mathbf{r}|^2 + \epsilon}$.
     - In front of origin ($a \ge 0$):
       $$\mathbf{u}(\mathbf{x}_p) = \frac{\Gamma}{4\pi} \, \frac{\mathbf{c}}{|\mathbf{c}|^2 + r_c^2} \left(1 + \frac{a}{r}\right)$$
     - Behind origin ($a < 0$):
       $$\mathbf{u}(\mathbf{x}_p) = \frac{\Gamma}{4\pi} \, \frac{\mathbf{c}}{r(r - a)} \, \frac{r^2}{r^2 + r_c^2}$$
   - **Optional cross-group pairwise smoothing:** When both source and target carry integer group IDs and per-element radii, pairs with `group_src[j] != group_tgt[i]` combine smoothing radii as $r_{c,\text{eff}}^2 = r_{c,\text{src}}^2 + r_{c,\text{tgt}}^2$; pairs in the same group use $r_{c,\text{src}}^2$.

2. **`Algebraic` (Branchless single-formula option):**
   - Segment: $\frac{\Gamma}{4\pi} \frac{(\mathbf{r}_1 \times \mathbf{r}_2)(r_1 + r_2)}{r_1 r_2(r_1 r_2 + \mathbf{r}_1 \cdot \mathbf{r}_2) + \frac{1}{2} r_c^2 |\mathbf{r}_0|^2 + \epsilon}$.
   - Ray: cancellation-free branchless form with $R_\sigma = \sqrt{|\mathbf{r}|^2 + r_c^2}$.

3. **`Cutoff` (Finite-part singular cutoff for line integrals and planar double-layer boundary gradients):**
   - Segment: evaluates the exact cancellation-free segment kernel (using $|\mathbf{r}_1 \times \mathbf{r}_2|^2 / (r_1 r_2 - \mathbf{r}_1 \cdot \mathbf{r}_2)$ when $\mathbf{r}_1 \cdot \mathbf{r}_2 < 0$) and returns zero if $r_1 \le \tau$, $r_2 \le \tau$, or ($\mathbf{r}_1 \cdot \mathbf{r}_2 < 0$ and $|\mathbf{r}_1 \times \mathbf{r}_2|^2 \le \tau^2 |\mathbf{r}_0|^2$).
   - Ray: evaluates the exact singular ray kernel ($\mathbf{c} / (r(r - a))$ for $a < 0$, or $\mathbf{c}(1 + a/r) / |\mathbf{c}|^2$ for $a \ge 0$) and returns zero if $r \le \tau$ or ($a \ge 0$ and $|\mathbf{c}|^2 \le \tau^2$).

### 2.3 Planar 3D Polygon Laplace Layer Potentials

All signs in the consumer match the following exact conventions:

1. **Vertex winding and frame:**
   - Polygons are supplied as 4 vertices $(\mathbf{p}_0, \mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3)$ in **counter-clockwise (CCW) order when viewed from $+\hat{\mathbf{n}}$**.
   - Triangles set $\mathbf{p}_3 = \mathbf{p}_2$ (and inputs with $\mathbf{p}_3 = \mathbf{p}_0$ are normalized to $\mathbf{p}_3 = \mathbf{p}_2$).
   - Raw normal: $\mathbf{n}_{\text{raw}} = (\mathbf{p}_2 - \mathbf{p}_0) \times (\mathbf{p}_3 - \mathbf{p}_1)$, unit normal $\hat{\mathbf{n}} = \mathbf{n}_{\text{raw}} / |\mathbf{n}_{\text{raw}}|$, area $A = \frac{1}{2} |\mathbf{n}_{\text{raw}}|$.
   - Non-planar quads are projected onto the mean plane through the corner average $\bar{\mathbf{p}} = \frac{1}{4}(\mathbf{p}_0 + \mathbf{p}_1 + \mathbf{p}_2 + \mathbf{p}_3)$ with normal $\hat{\mathbf{n}}$.
   - Reference origin on the plane (collocation point): average of the 3 projected vertices for a triangle, or average of the 4 projected vertices for a quad.
   - Orthonormal right-handed local frame $(\hat{\mathbf{e}}_1, \hat{\mathbf{e}}_2, \hat{\mathbf{n}})$: $\hat{\mathbf{e}}_1$ along $\mathbf{p}_1' - \mathbf{p}_0'$ (fallback $\mathbf{p}_2' - \mathbf{p}_0'$ if degenerate), $\hat{\mathbf{e}}_2 = \hat{\mathbf{n}} \times \hat{\mathbf{e}}_1$.
   - Diameter $D$: maximum pairwise Euclidean distance between the 4 corners.
   - Area centroid $\mathbf{x}_A$ and second moments of area $(Q_{\xi\xi}, Q_{\xi\eta}, Q_{\eta\eta})$ about $\mathbf{x}_A$ in the $(\hat{\mathbf{e}}_1, \hat{\mathbf{e}}_2)$ basis are computed via Green's theorem (shoelace formulas) for the far-field quadrupole expansion.

2. **Gradient sign convention:**
   $$\mathbf{v} = +\nabla \Phi$$
   A unit-strength positive single-layer density pushes $\nabla \Phi_S$ outward from the polygon on both sides.

3. **Potential and gradient formulas:**
   Let $\mathbf{R}_k = \mathbf{x}_p - \mathbf{x}_k$ be the vector from projected corner $k$ to target $\mathbf{x}_p$, with local coordinates $(\xi, \eta, \zeta)$ relative to the reference origin and signed solid angle $\Omega$ positive on the $+\hat{\mathbf{n}}$ side ($\Omega \to +2\pi$ as $\zeta \to 0^+$ inside the polygon, $\Omega \to -2\pi$ as $\zeta \to 0^-$).
   - **Double-layer potential:**
     $$\Phi_D = -\frac{1}{4\pi} \Omega$$
     Approaches $-1/2$ from $+\hat{\mathbf{n}}$ (`PlusNormal`) and $+1/2$ from $-\hat{\mathbf{n}}$ (`MinusNormal`).
   - **Single-layer potential:**
     With $p_k = (\xi - \xi_k) s_k - (\eta - \eta_k) c_k$ and cancellation-free edge log $Q_k = \ln\frac{r_k + r_{k+1} + d_k}{r_k + r_{k+1} - d_k}$:
     $$\Phi_S = \frac{1}{4\pi} \left( \sum_{k=0}^{N_v-1} p_k Q_k + \zeta \Omega \right)$$
     Far-field leading term: $\Phi_S \sim -\frac{A}{4\pi r}$.
   - **Single-layer gradient:**
     $$(\nabla \Phi_S)_{\text{loc}} = \frac{1}{4\pi} \left( \sum_{k=0}^{N_v-1} s_k Q_k,\; \sum_{k=0}^{N_v-1} (-c_k) Q_k,\; \Omega \right)$$
     Far-field leading term: $\nabla \Phi_S \sim +\frac{A}{4\pi r^3} \mathbf{R}_c$.
   - **Double-layer gradient (Stokes' theorem):**
     Equals the closed Biot-Savart line integral around the projected polygon edges in vertex order $(\mathbf{p}_0' \to \mathbf{p}_1' \to \mathbf{p}_2' \to \mathbf{p}_3' \to \mathbf{p}_0')$ with unit circulation and right-hand rule.
   - **On-plane jump limit (`PlaneLimit`):**
     Default consumer limit is `MinusNormal`: for $|\zeta| \le \tau_{\text{plane}}$ (with $\tau_{\text{plane}} = 32 \epsilon_{\text{mach}} (|\mathbf{x}_c| + D)$ in FP64), $\Phi_D$ returns the signed in-plane winding angle divided by $4\pi$: $+1/2$ strictly inside, $0$ outside, $+1/4$ on an open edge, and $\theta / (4\pi)$ at a corner of interior angle $\theta$. `PlusNormal` negates these values, and `PrincipalValue` returns $0$.

4. **Numerical stability guards required for parity:**
   - **Regrouped Van Oosterom-Strackee solid angle:** When $\max(|\text{num}|, |\text{den}|) < (4 \epsilon_{\text{mach}} / 10^{-12}) r_a r_b r_c$ and two dot products sharing corner $a$ are negative, regroup the denominator as $(\mathbf{b} + r_b \hat{\mathbf{u}}) \cdot (\mathbf{c} + r_c \hat{\mathbf{u}})$ with $\hat{\mathbf{u}} = \mathbf{a} / r_a$ to eliminate catastrophic cancellation near thin polygons.
   - **Cancellation-free edge logarithm:** Evaluate $r_a + r_b - d_k = 2 s / (r_a + r_b + d_k)$ using $s = r_a r_b + \mathbf{a} \cdot \mathbf{b}$ when $\mathbf{a} \cdot \mathbf{b} \ge 0$, and $s = ((\mathbf{a}\times\mathbf{b})_z^2 + \zeta^2 d_k^2) / (r_a r_b - \mathbf{a} \cdot \mathbf{b})$ when $\mathbf{a} \cdot \mathbf{b} < 0$, then $Q_k = 2 \ln(r_a + r_b + d_k) - \ln(2 s)$ (returning $0$ if $s \le 0$).
   - **Far-field multipole expansion:** Triggered when $|\mathbf{x}_p - \mathbf{x}_A| > k_{\text{ff}} D$ (default $k_{\text{ff}} = 5.0$; $k_{\text{ff}} = \infty$ forces exact integration). Consumer uses a second-moment (quadrupole) Cartesian expansion about $\mathbf{x}_A$ (Jackson 1999, section 4.1) for $O((D/r)^3)$ accuracy ($O((D/r)^4)$ for parallelograms). Tenuon supports both `Quadrupole` (default for consumer parity) and `Monopole` far-field modes.

---

## 3. Array Shapes, Layouts, and Data Types

| Data Category | Consumer Shape | Consumer Layout | Consumer Dtype | Tenuon Ingestion Policy |
| --- | --- | --- | --- | --- |
| 3D point/vector arrays | `(N, 3)` AoS | C-contiguous | `float64` (primary), `float32` (GPU acceleration) | Zero-copy DLPack ingest of contiguous `(N, 3)` or `(3, N)` SoA; internal GPU staging uses 128B-aligned SoA |
| Quad/tri polygon corners | `(M, 4, 3)` | C-contiguous | `float64` (mandatory for planar geometry & assembly) | Accept `(M, 4, 3)` direct or `(V, 3)` + `(M, 4)` index array |
| Dense 2D influence matrices | `(P, M)` | **C-contiguous (`RowMajor`)** in NumPy and PyTorch GPU; `ColMajor` (`order="F"`) only before CPU `scipy.linalg.lu_factor` | `float64` or `float32` (assembled in FP64 for planar Laplace, optionally cast to FP32 output) | `MatrixView<Real>` supports both `RowMajor` and `ColMajor` with 100% warp-coalesced stores; Python default is `RowMajor`, optional `layout="col_major"` |
| Multi-RHS vectors | `(M, K)` or `(M,)` | C-contiguous | `float64` or `float32` | Accept 1D `(M,)` or 2D `(M, K)` |
| Index / group arrays | `(N,)` | C-contiguous | `int64` (CPU), `int32` (GPU) | Internal kernel `Index = int32_t`; Python bindings accept `int32` directly (zero-copy) and validate bounds if converting `int64` |

### Precision, Accumulation, and FMA Contraction Policy
- **Float32 Biot-Savart accumulation:** By default (`accumulate="auto"`), FP32 pairwise reductions use compensated Neumaier FP32 summation (`NeumaierVec3<float>`). Callers who need full FP64 accumulation over large source counts can pass `accumulate="float64"`.
- **Planar 3D Laplace precision:** Tenuon enforces FP64 geometry and near-field assembly arithmetic. Matrix assembly accepts `out_dtype="float32"` to cast the assembled FP64 values directly to FP32 output arrays without extra copies.
- **IEEE-754 arithmetic and FMA contraction:** Strict IEEE-754 arithmetic is the default (`TENUON_INTERACT_FAST_MATH=OFF`). CUDA compilation retains NVCC default IEEE-754 fused multiply-add contraction (`--fmad=true`, which is IEEE-754 compliant single-rounding FMA). Documented CPU-to-CUDA cross-backend parity tolerances are `< 1e-12` relative (`< 1e-13` absolute) in FP64 and `< 1e-5` relative in FP32.

### Forward-Operator CPU Thread-Count Determinism
- Forward CPU operators parallelize over independent target chunks (or rows) and accumulate each target's source reduction in fixed source index order.
- Outputs are bitwise invariant across CPU thread counts (for example `num_threads=1` versus `num_threads=4`, and with `tenuon.force_parallel(True)` on small inputs).
- Changing thread counts must not alter rounding order for a fixed compiled ISA path.
- Runtime thread-count overrides (`tenuon.set_num_threads(n)` and `with tenuon.num_threads(n):`) adjust the default worker team size when callers pass `num_threads=0` or `num_threads=None`. Passing `n <= 0` restores automatic detection.
- `tenuon.set_force_parallel(enable)` and `with tenuon.force_parallel(enable):` override small-input serial thresholds in `should_run_parallel` and 2D segment CPU dispatch so tests can exercise parallel paths on small inputs.

### Contiguous Layouts and Dtype Contracts
- Native kernels reject non-contiguous arrays rather than silently allocating hidden copies.
- Callers must supply C-contiguous inputs and outputs for 1D arrays, `(N, 3)` vector arrays, `(N, 2)` 2D point arrays, `(M, 4, 3)` corner arrays, and row-major matrices.
- Dense 2D matrix outputs default to C-contiguous (`RowMajor`). Column-major (`ColMajor`, F-contiguous) matrices are accepted where documented (such as `layout="col_major"` and `DenseLU`, which requires F-contiguous `ColMajor` matrices and RHS buffers on GPU).
- Planar 3D Laplace geometry and assembly require `float64` corners (`(M, 4, 3)`). Assembly functions accept `out_dtype="float32"` to cast assembled `float64` values directly into `float32` output buffers without intermediate copies.
- Public `*_into` functions (`biot_savart_2d_proj_into`, `laplace_2d_segment_velocity_eval_into`, `block3_schur_rhs_reduce_into`, `laplace_line_singularity_eval_into`) perform zero extra array allocations. For `block3_schur_rhs_reduce_into`, `order`, `parents`, and `pivots` must be contiguous `int64` arrays and `bad` must be a contiguous `bool` array.

### `Polygon3DGeom` Immutability Contract
- `precompute_polygons_3d` returns an immutable `Polygon3DGeom` snapshot stored in its own `DeviceBuffer` on the target backend.
- The handle retains no pointer or view into the caller's corner array.
- Modifying the source corner array in place after calling `precompute_polygons_3d` does not change an existing `Polygon3DGeom` handle. Callers must call `precompute_polygons_3d` again to reflect updated vertex coordinates.

---

## 4. Dense Linear Solve Requirements

The consumer relies heavily on repeated dense LU solves on the GPU:
- Steady problems factorize `(N, N)` once and solve for `K = 6` right-hand sides plus additional sensitivity columns.
- Float32 GPU solves perform 1 to 2 steps of mixed-precision iterative refinement using a float64 residual product.
- Unsteady problems cache the factorized matrix across steps and apply low-rank Woodbury updates and right-preconditioned GMRES.

Today the consumer calls `torch.linalg.lu_factor` and `torch.linalg.lu_solve`. Providing an optional `tenuon::ops::DenseLU<Real>` wrapper around `cusolverDnXgetrf` / `cusolverDnXgetrs` (guarded by `TENUON_ENABLE_CUSOLVER`) allows zero-PCIe-transfer factorize-once / solve-many workflows without requiring PyTorch.

---

## 5. Repository, Python Environment, and License Compatibility

- **Python floor:** Consumer requires `Python >= 3.11` (CI covers 3.11, 3.12, 3.13). Setting Tenuon's floor to `>= 3.10` (or `>= 3.11`) covers all consumer Python versions plus Ubuntu 22.04 system Python 3.10.
- **Core Python dependencies:** Consumer uses `numpy >= 1.24, < 3` and optional `torch >= 2.2, < 3` (no CuPy installed by default). Tenuon's DLPack tests must therefore verify both NumPy (CPU) and PyTorch CUDA tensors (GPU), with CuPy tested when installed.
- **License:** Consumer uses the **MIT License** (`Copyright (c) 2026 Manuel Alejandro Rodriguez Diaz`). Tenuon uses the **MIT License** for direct compatibility.
