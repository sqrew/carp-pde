# carp-pde

Declarative compile-time **Multi-Scale 3D Sparse Cut-Cell Continuum PDE Compiler (`defpde`)** for Carp, built on [`carp-blas`](../carp-blas) and [`carp-mlas`](../carp-mlas).

Walks a single Carp s-expression PDE law at macro-expansion time (`defndynamic`) and compiles it simultaneously into:
1. **An inline `-O3` C99 `6×6×6`-apron sparse `4×4×4` `AwakeBrick64` + `FOLD_BIT` CPU kernel** (`Solver.step-cpu!` via `deftemplate`, zero interpreter overhead, `:f32` or IEEE-754 `:storage :f16`).
2. **A Dawn/Tint-strict `@workgroup_size(4, 4, 4)` `6×6×6` `var<workgroup>` LDS WGSL compute shader** (`Solver.wgsl`, runnable live in persistent GPU VRAM via `PdeGpuSession` in `:f32` or `50%`-VRAM `:storage :f16` `pack2x16float`).

## Modules & Capabilities

- **`PdeGrid` (`pde_grid.carp` + `pde_runtime.h`)**:
  - **`0`-Byte Vacuum & Quiescent Space**: Backed by `PyramidBlas64` + `RingPool`; unallocated bricks represent exact `P = 0` outer space, and quiescent bricks auto-recycle back to `0` live slots (`sleep-eps`).
  - **`FOLD_BIT` Solid Cut-Cell Obstacles**: 100%-solid `4×4×4` obstacle bricks fold inline into `FOLD_BIT` (`0` `RingPool` slots), while 1-voxel-thick cut-cell bulkheads block `100%` of face/corner flux (`0.0` leakage).
  - **`:storage :f16` (`pack2x16float` Half-Precision Mode)**: Packs pairs of channels into `32-bit` `pack2x16float` words (`50%` RAM & GPU VRAM footprint) while evaluating `6×6×6` LDS stencil math in `f32` registers.
  - **2-Level Sparse Multigrid V-Cycle (`PdeGrid.solve-poisson-vcycle!`)**: Accelerates global variable-conductivity $-\nabla \cdot (\sigma \nabla \phi) = \text{rhs}$ convergence across `4×4×4` fine bricks $\leftrightarrow$ `bdim^3` coarse bricks.
  - **3D Cut-Cell Chorin–Temam Incompressible Projection (`PdeGrid.project-incompressible!`)**: Two-pass defect-corrected Helmholtz–Hodge projection collapsing $\nabla \cdot \mathbf{u} \to 0$ around jagged cut-cell obstacles.
- **`defpde` & `defpipeline` Macro Compiler (`pde_compiler.carp`)**:
  - **3D Differential & Vector Operators**: `laplacian`, `laplacian19` ($O(k^4)$ isotropic), `grad-x/y/z` (supports arbitrary `let`-bound derived expressions via neighbor AST substitution), `curl-x/y/z`, `cross-x/y/z`, `dot3`, `len3`, `smoothstep`, `div-cut`, `div-upwind` (telescopically mass-conserving Rusanov / Local Lax–Friedrichs flux), `advect`, `nbr`, `div-cond`, and `joule-heat` ($I^2 R$).
  - **Physics & Material Intrinsics**: `arrhenius`, `mat-sigma`, `mat-id`, `dt`, `cell-h`, `inv-h`, `dt!`, `next!`, `clamp-nonneg!`, `clamp-range!`, plus `(defpipeline Name [args ...] stages ...)` for declarative multi-stage coupled stepping.
- **`PdeGpuSession` & `PdeWGPU` (`pde_wgpu.carp`)**:
  - Persistent VRAM-resident WebGPU engine (`create`, `upload-fields!`, `step-resident-burst!`, `step-resident-adaptive!`, `download-fields!`, `destroy!`) with pre-built ping-pong bind groups (`bg-ab` / `bg-ba`) executing multi-substep bursts in VRAM with `0` per-substep PCIe field transfers.
- **`PdeCoupling` (`pde_coupling.carp`)**:
  - **3D Cut-Cell Rigid-Body Pressure Wrench (`integrate-wall-wrench`)**: Integrates $\mathbf{F} = \int P \hat{\mathbf{n}}\,dA$ and $\boldsymbol{\tau} = \int (\mathbf{r}-\mathbf{r}_{\text{com}})\times P\hat{\mathbf{n}}\,dA$ (`0` self-force when sealed; exact Newton-3rd-law reaction rocket thrust + off-center spin torque upon hull breach).
  - **Automatic Thin-Wall BLEVE Rock Rupture (`rupture-thin-walls!`)**: Probes local wall thickness $t_{\text{wall}}$ along outward pressure normals and automatically blows open thin weak spots where $P / t_{\text{wall}} > \sigma_{\text{tensile}}$.
- **`PdeMultiscale` (`pde_multiscale.carp`)**:
  - **Open-Space `1/r` Poisson (`solve-open-poisson-fmm!`) & Biot–Savart `curl-inv` (`solve-curl-inv-fmm!`)**: Bridges arbitrary `0`-byte unallocated vacuum gaps between disconnected `AwakeBrick64` islands in $O(N \log N)$ via `carp-mlas` (`MlasTree`) for gravity, signed Coulomb electrostatics, and 3D magnetic / vorticity induction ($\nabla \times \mathbf{B} = \mu_0 \mathbf{J}$).

## Examples

```clojure
(load "../carp-pde/carp-pde.carp")

;; 1. Half-precision (50% VRAM!) 3D Maxwell Electromagnetism (`13` lines -> C99 + RX 580 WGSL)
(defpde MaxwellEM
  [:channels [ex ey ez bx by bz]
   :params   [c-light damp]
   :storage  :f16]
  (let [cxb (curl-x bx by bz) cyb (curl-y bx by bz) czb (curl-z bx by bz)
        cxe (curl-x ex ey ez) cye (curl-y ex ey ez) cze (curl-z ex ey ez)]
    (dt! ex (- (* c-light cxb) (* damp ex)))
    (dt! ey (- (* c-light cyb) (* damp ey)))
    (dt! ez (- (* c-light czb) (* damp ez)))
    (dt! bx (- (neg (* c-light cxe)) (* damp bx)))
    (dt! by (- (neg (* c-light cye)) (* damp by)))
    (dt! bz (- (neg (* c-light cze)) (* damp bz)))))

;; 2. Compressible hull-breach gas blowdown + SS13 Arrhenius Plasma+O2 deflagration
(defpde SpaceAtmos
  [:channels [rho o2 plasma temp vx vy vz]
   :params   [r-gas t-act burn-rate heat-gen c-wave visc]]
  (let [p    (* rho (* r-gas temp))
        burn (* burn-rate (* (arrhenius temp t-act) (* o2 plasma)))
        invr (if (> rho 0.001) (/ 1.0 rho) 0.0)]
    (dt! rho    (neg (div-upwind (* rho vx) (* rho vy) (* rho vz) rho c-wave)))
    (dt! o2     (- (neg (div-upwind (* o2 vx) (* o2 vy) (* o2 vz) o2 c-wave)) burn))
    (dt! plasma (- (neg (div-upwind (* plasma vx) (* plasma vy) (* plasma vz) plasma c-wave)) burn))
    (dt! temp   (+ (* visc (laplacian temp)) (* heat-gen burn)))
    (dt! vx     (- (* (neg (grad-x p)) invr) (* 0.15 vx)))
    (dt! vy     (- (* (neg (grad-y p)) invr) (* 0.15 vy)))
    (dt! vz     (- (* (neg (grad-z p)) invr) (* 0.15 vz)))
    (clamp-nonneg! rho) (clamp-nonneg! o2) (clamp-nonneg! plasma)
    (clamp-range! temp 0.0 5000.0)))
```

## Verification

```bash
CARP_DIR=/home/sqrew/Desktop/Carp-fork carp -x --log-memory test/pde_test.carp
```
