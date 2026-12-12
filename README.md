# carp-pde

Declarative compile-time **3D Sparse Cut-Cell Continuum PDE Compiler (`defpde`)** for Carp, built on [`carp-blas`](../carp-blas).

Walks a single Carp s-expression PDE law at macro-expansion time (`defndynamic`) and compiles it simultaneously into:
1. **An inline `-O3` C99 `6×6×6`-apron sparse `4×4×4` `AwakeBrick64` + `FOLD_BIT` CPU kernel** (`Solver.step-cpu!` via `deftemplate`, zero interpreter overhead).
2. **A Dawn/Tint-strict `@workgroup_size(4, 4, 4)` `6×6×6` `var<workgroup>` LDS WGSL compute shader** (`Solver.wgsl`, runnable live on WebGPU via `PdeWGPU.step-gpu!`).

## Architecture

- **`PdeGrid` (`pde_grid.carp` + `pde_runtime.h`)**:
  - **`0`-Byte Vacuum & Quiescent Space**: Backed by `PyramidBlas64` + `RingPool`; unallocated bricks represent exact `P = 0` vacuum, and quiescent bricks auto-recycle back to `0` live slots (`sleep-eps`).
  - **`FOLD_BIT` Solid Cut-Cell Obstacles**: 100%-solid `4×4×4` obstacle bricks fold inline into `FOLD_BIT` (`0` `RingPool` slots), while 1-voxel-thick cut-cell walls block `100%` of face/corner flux (`0.0` leakage).
  - **Dynamic 18-Neighbor `AwakeBrick64` Frontier Dilation**: Automatically wakes neighboring `4×4×4` bricks ahead of expanding supersonic plumes or wavefronts (`wake-eps`).
  - **Variable-Conductivity Cut-Cell Sparse Poisson Solver (`PdeGrid.solve-poisson!`)**: Solves $-\nabla \cdot (\sigma \nabla \phi) = \text{rhs}$ with exact FVM harmonic face means across material interfaces, zero-flux Neumann insulators, and fixed-potential Dirichlet electrodes.
- **`defpde` Macro Compiler (`pde_compiler.carp`)**:
  - **Cut-Cell Spatial Operators**: `laplacian`, `laplacian19` ($O(k^4)$ isotropic), `grad-x`, `grad-y`, `grad-z` (supports arbitrary derived `let` expressions via neighbor AST substitution), `div-cut`, `div-upwind` (telescopically mass-conserving Rusanov / Local Lax–Friedrichs face flux), `advect`, `nbr`, `div-cond`, and `joule-heat` ($I^2 R$).
  - **Physics & Material Intrinsics**: `arrhenius`, `mat-sigma`, `mat-id`, `dt`, `cell-h`, `inv-h`, `dt!`, `next!`, `clamp-nonneg!`, `clamp-range!`.
- **`PdeWGPU` (`pde_wgpu.carp`)**:
  - Live WebGPU compute bridge (`WGPU.carp`) executing any `(Solver.wgsl)` shader at `@workgroup_size(4, 4, 4)` with lossless 27-bit workgroup frontier-dilation reduction (`< 2e-5` CPU $\leftrightarrow$ GPU parity).

## Example (`14` lines -> C99 + WebGPU)

```clojure
(load "../carp-pde/carp-pde.carp")

;; Compressible hull-breach gas blowdown + SS13 Arrhenius Plasma+O2 deflagration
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
