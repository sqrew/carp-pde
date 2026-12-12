# carp-pde

Declarative compile-time **Multi-Scale 3D Sparse Cut-Cell Continuum PDE Compiler (`defpde`)** for Carp, built on [`carp-blas`](../carp-blas) and [`carp-mlas`](../carp-mlas).

Walks a single Carp s-expression PDE law at macro-expansion time (`defndynamic`) and compiles it simultaneously into:
1. **An inline `-O3` C99 `6×6×6` (`±1`) or auto-promoted `8×8×8` (`±2`) apron sparse `4×4×4` `AwakeBrick64` + `FOLD_BIT` CPU kernel** (`Solver.step-cpu!` via `deftemplate`, `:f32` or `:storage :f16`, `:euler` or Shu–Osher `:integrator :rk2`).
2. **A Dawn/Tint-strict `@workgroup_size(4, 4, 4)` `var<workgroup>` LDS WGSL compute shader** (`Solver.wgsl`, runnable live in persistent GPU VRAM via `PdeGpuSession`).

## Modules & Capabilities

- **`PdeGrid` (`pde_grid.carp` + `pde_runtime.h`)**:
  - **`0`-Byte Vacuum & Quiescent Space**: Backed by `PyramidBlas64` + `RingPool`; unallocated bricks represent exact `P = 0` outer space, and quiescent bricks auto-recycle back to `0` live slots (`sleep-eps`).
  - **Non-Zero `FOLD_BIT` Equilibrium State-Palette Folding (`enable-equilibrium-folding!`, `state-folded-brick-count`)**: Folds calm, uniform non-zero `4×4×4` open rooms (e.g. a sealed `460 kPa, 298 K` pressurized hull) inline into `CPDE_STATE_FOLD_TAG` entries backed by a `64`-entry multi-channel `fold-pal` (`0` `RingPool` slots, `0` active workgroups) while preserve-sleeping cut-cell boundary walls in place (`0.0` mass/energy drift), automatically waking and unfolding upon hull breach or frontier wave arrival.
  - **`FOLD_BIT` Solid Cut-Cell Obstacles**: 100%-solid `4×4×4` obstacle bricks fold inline into `FOLD_BIT` (`0` `RingPool` slots), while 1-voxel-thick cut-cell bulkheads block `100%` of face/corner fluid flux (`0.0` leakage).
  - **Programmable `256`-Material Property LUT (`PdeGrid.set-material!`)**: Per-material `[sigma, thermal_k, tensile_scale, is_dirichlet]` table synced automatically across CPU C99, `defpde` WGSL shaders, Multigrid solvers, and composite wall rupture.
  - **`:storage :f16` (`pack2x16float` Half-Precision Mode)**: Packs pairs of channels into `32-bit` `pack2x16float` words (`50%` RAM & GPU VRAM footprint) while evaluating `6×6×6` / `8×8×8` LDS stencil math in `f32` registers.
  - **2-Level Sparse Multigrid Helmholtz & Implicit Stiff Diffusion (`solve-helmholtz-vcycle!`, `diffuse-implicit!`)**: Unconditionally-stable Backward-Euler stiff conduction/viscosity (`CFL = 100+` in a single step with zero blowup and `0.0` wall leakage) + variable-conductivity Poisson V-cycles.
  - **3D Cut-Cell Chorin–Temam Incompressible Projection (`project-incompressible!`)**: Two-pass defect-corrected Helmholtz–Hodge projection with adjoint-consistent cut-cell wall gradients.
  - **3D Cut-Cell Fast-Sweeping Geodesic Eikonal Solver (`wake-box!`, `solve-eikonal!`)**: Zhao (2005) 8-octant causal Gauss–Seidel Godunov quadratic Eikonal solver ($|\nabla T(\mathbf{x})| = 1 / F(\mathbf{x})$) around `FOLD_BIT` + cut-cell solid walls from `mat-lut` `dirichlet?` seed voxels (`0.0` wall penetration, zero `f32` exponential underflow across arbitrarily long 3D labyrinths, and inhomogeneous refractive/terrain speed fields `speed-ch`).
  - **Physical Domain Coordinates & Cut-Cell Continuous $\mathbb{R}^3$ Evaluation**: World/domain `origin` (`set-origin-pos!`), cut-cell wall-safe trilinear sampling (`eval-at`, `eval-vec3-at`, `eval-grad-at` — excluding solid obstacle corners so walls never drag boundary fluid values toward `0`), raw `64`-bit (`lo32, hi32`) `4×4×4` brick obstacle masks (`set-brick-solid-mask!`), and analytic radial Gaussian / smooth-ball sources (`add-radial!`).
- **`defpde` & `defpipeline` Macro Compiler (`pde_compiler.carp`)**:
  - **Conjugate Solid $\leftrightarrow$ Fluid Channels (`:solid-channels [...]`, `Solver.bind-grid!`, `PdeGrid.set-solid-ambient!`)**: Lets designated fields (e.g. `:solid-channels [temp volt]`) conduct and Joule-heat directly through `solid = 1` walls, Gold feedthrough pins, and resistive heaters into sealed fluid chambers (`div-thermal`, `div-cond`, `joule-heat`, `solve-poisson!`, `solve-helmholtz-vcycle!`) while keeping fluid mass/momentum channels 100% impermeable (`0.0` gas leak) and cold `CPDE_SOLID_FOLD_TAG` wall bricks folded.
  - **Time Integrators**: `:integrator :euler` (default) and `:integrator :rk2` (2-stage Shu–Osher `SSP-RK2(2,2)` strong-stability-preserving Heun predictor-corrector requiring zero extra VRAM buffers).
  - **Automatic `6×6×6` $\to$ `8×8×8` (`±2`-Halo) Promotion**: Automatically widens C99 and WGSL LDS aprons to `8×8×8` (`512` cells) whenever 2nd-order TVD `div-muscl` (Van Leer Monotonized-Central limiter), `advect2`, or 4th-order `biharmonic` ($\nabla^4$) is used.
  - **3D Differential, Hamilton–Jacobi, Nonlinear & Vector Operators**: `laplacian` (supports both raw channels and arbitrary nonlinear expressions like `(laplacian (- (* u (* u u)) u))`), `laplacian19` ($O(k^4)$ isotropic), `biharmonic` ($\nabla^4$), `grad-x/y/z` (arbitrary derived `let` expressions), `curl-x/y/z`, `cross-x/y/z`, `dot3`, `len3`, `smoothstep`, `div-cut`, `div-upwind`, `div-muscl`, `advect`, `advect2`, `nbr`, `div-cond`, `div-thermal`, `joule-heat` ($I^2 R$), plus Godunov / Rouy–Tourin upwind Hamilton–Jacobi & viscosity-solution SDF redistancing (`eikonal-pos`, `eikonal-neg`, `redist-sdf`).
  - **Physics & Material LUT Intrinsics**: `arrhenius`, `mat-sigma`, `mat-kappa`, `mat-tensile`, `mat-id`, `dt`, `cell-h`, `inv-h`, `dt!`, `next!`, `clamp-nonneg!`, `clamp-range!`.
- **`PdeGpuSession` & `PdeWGPU` (`pde_wgpu.carp`)**:
  - Persistent VRAM-resident WebGPU engine (`create-ex`, `upload-fields!`, `step-resident-noblock!`, `sync-lifecycle-from-gpu!`, `step-resident-burst!`, `step-resident-adaptive!`, `flush-dirty-slots!`, `solve-helmholtz-resident!`, `project-incompressible-resident!`, `download-fields!`, `destroy!`) featuring **zero-stall `step-resident-noblock!` dispatches** (`0` synchronous readbacks for 60 FPS browser `requestAnimationFrame` loops), surgical `RingPool` slot uploads on fold/unfold/breach, and **pre-compiled & cached `:f32` and `:storage :f16` (`pack2x16float`) GPU Helmholtz/Poisson & Chorin–Temam pipelines**, plus zero-copy VRAM buffer handle getters (`active-buffer`, `scratch-buffer`, `nav-buffer`) for direct external compute/raymarcher binding.
- **`PdeCoupling` (`pde_coupling.carp`)**:
  - **3D Cut-Cell Rigid-Body Pressure Wrench (`integrate-wall-wrench`)**: Exact `0` self-force when sealed; exact Newton-3rd-law reaction rocket thrust + off-center spin torque upon hull breach (in physical `origin`-offset coordinates).
  - **LUT-Weighted Composite Laminate Wall Rupture (`rupture-thin-walls!`)**: Integrates `mat_lut[m].tensile_scale` across wall thickness (`P / eff_strength > tensile_limit`) so brittle Glass viewports blow out before Titanium bulkheads.
  - **Moving-Wall Swept Piston Compression (`advance-piston-box!`, `inject-wall-velocity!`)**: Imparts moving/rotating rigid-body normal velocity $\mathbf{v}_{\text{lin}} + \boldsymbol{\omega}\times(\mathbf{r}-\mathbf{r}_{\text{com}})$, adiabatic $P\,dV$ heating, and 100%-mass-conserving swept-cell piston compression + wake opening.
- **`PdeMultiscale` (`pde_multiscale.carp`)**:
  - **Open-Space `1/r` Poisson (`solve-open-poisson-fmm!`) & Biot–Savart `curl-inv` (`solve-curl-inv-fmm!`)**: Bridges arbitrary `0`-byte unallocated vacuum gaps via `carp-mlas` (`MlasTree`) for gravity, signed Coulomb electrostatics, and 3D magnetic / vorticity induction ($\nabla \times \mathbf{B} = \mu_0 \mathbf{J}$).
  - **Multi-Patch Cross-Scale & Hybrid Gridless Coupling (`append-scalar-moments!`, `append-vector-moments!`, `eval-tree-poisson!`, `eval-tree-curl-inv!`)**: Couples multiple `PdeGrid` patches of arbitrary physical `origin`s and different voxel spacings `cell-h` (with `skip-owner` self-exclusion) together with gridless `carp-mlas` objects (`MlasVortexCloud` Kelvin rings, point black holes, multipole pockets) in a single shared `MlasTree`.

## Examples

```clojure
(load "../carp-pde/carp-pde.carp")

;; 1. 3D Quantum Schrödinger Wavepacket with 2-stage Shu-Osher SSP-RK2 (`7` LOC -> C99 + WebGPU)
(defpde SchrodingerRK2
  [:channels   [psi-r psi-i pot]
   :params     [hbar]
   :integrator :rk2]
  (dt! psi-r (+ (* (* -0.5 hbar) (laplacian psi-i)) (* pot psi-i)))
  (dt! psi-i (- (* (*  0.5 hbar) (laplacian psi-r)) (* pot psi-r))))

;; 2. 4th-Order Nonlinear Cahn-Hilliard Spinodal Phase Separation (auto-promoted 8x8x8 apron!)
(defpde CahnHilliard
  [:channels   [u]
   :params     [mob gamma-ch]
   :integrator :rk2]
  (let [mu (- (* u (* u u)) u)]
    (dt! u (* mob (- (laplacian mu) (* gamma-ch (biharmonic u)))))))

;; 3. Half-precision (50% VRAM!) 3D Maxwell Electromagnetism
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
```

## Verification

```bash
CARP_DIR=/home/sqrew/Desktop/Carp-fork carp -x --log-memory test/pde_test.carp
```
