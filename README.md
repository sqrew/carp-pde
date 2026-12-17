# carp-pde

Declarative compile-time **Multi-Scale 3D Sparse Cut-Cell Continuum PDE Compiler (`defpde`)** for Carp, built on [`carp-blas`](../carp-blas) and [`carp-mlas`](../carp-mlas).

Walks a single Carp s-expression PDE law at macro-expansion time (`defndynamic`) and compiles it simultaneously into:
1. **An inline `-O3` C99 `6×6×6` (`±1`) or auto-promoted `8×8×8` (`±2`) apron sparse `4×4×4` `AwakeBrick64` + `FOLD_BIT` CPU kernel** (`Solver.step-cpu!` & `Solver.step-cfl-cpu!` via `deftemplate`, `:f32` or `:storage :f16`, `:euler`, 2-stage `SSP-RK2`, or 3-stage Shu–Osher `:integrator :rk3`).
2. **A Dawn/Tint-strict `@workgroup_size(4, 4, 4)` `var<workgroup>` LDS WGSL compute shader** (`Solver.wgsl`, runnable live in persistent GPU VRAM via `PdeGpuSession`).

## Modules & Capabilities

- **`PdeGrid` (`pde_grid.carp` + `pde_runtime.h`)**:
  - **`0`-Byte Vacuum & Quiescent Space**: Backed by `PyramidBlas64` + `RingPool`; unallocated bricks represent exact `P = 0` outer space, and quiescent bricks auto-recycle back to `0` live slots (`sleep-eps`).
  - **Non-Zero `FOLD_BIT` Equilibrium State-Palette Folding (`enable-equilibrium-folding!`, `state-folded-brick-count`)**: Folds calm, uniform non-zero `4×4×4` open rooms (e.g. a sealed `460 kPa, 298 K` pressurized hull) inline into `CPDE_STATE_FOLD_TAG` entries backed by a `64`-entry multi-channel `fold-pal` (`0` `RingPool` slots, `0` active workgroups) while preserve-sleeping cut-cell boundary walls in place (`0.0` mass/energy drift), automatically waking and unfolding upon hull breach or frontier wave arrival.
  - **Smooth Sub-Voxel SDF Cut-Cell Embedded Boundaries & `FOLD_BIT` Deep-Solid Folding (`set-sdf!`, `get-sdf`, `cut-volume`, `cut-aperture`, `fill-sdf-plane!`, `fill-sdf-sphere!`, `sum-volume-weighted`)**: Continuous per-voxel signed-distance narrowband (`sdf-pool`, defaulting at `0u` to bit-exact binary `{0, 1}` compatibility) encoding open fluid volume fractions $\beta_i \in \{0\} \cup [0.15, 1.0]$ and symmetric CFL-guarded face apertures $\alpha_{ij} = \alpha_{ji} \in [0, 1]$ ($\alpha_{ij}/\beta_i \le 2.0$, eliminating $90^\circ$ staircase artifacts with zero small-cell CFL blowup and exact telescopic $\sum_i \beta_i u_i$ conservation), while folding deep interior solid `4×4×4` bricks (`d/h <= -1.55`) inline into `FOLD_BIT` (`0` `RingPool` slots) and blocking `100%` of face/corner fluid flux (`0.0` leakage).
  - **Programmable `256`-Material Property LUT (`PdeGrid.set-material-props!`, `PdeGrid.set-material!`, `PdeGrid.set-medium-ionization!`)**: Generic signed per-material `[prop0, prop1, prop2, is_dirichlet]` table (`(mat-prop 0..2)`, plus domain aliases `mat-sigma`, `mat-kappa`, `mat-tensile`) synced automatically across CPU C99, `defpde` WGSL shaders, `PdeAsyncSession`, Multigrid solvers, and composite wall rupture—with unit-blind `0.0` medium conductivity by default and opt-in field-driven medium breakdown via `set-medium-ionization!`.
  - **`:storage :f16` (`pack2x16float` Half-Precision Mode)**: Packs pairs of channels into `32-bit` `pack2x16float` words (`50%` RAM & GPU VRAM footprint) while evaluating `6×6×6` / `8×8×8` LDS stencil math in `f32` registers.
  - **Matrix-Free 3-Level Algebraic Galerkin `PCG` / `MGCG` & Parallel Red-Black `SOR` (`solve-helmholtz-pcg!`, `solve-poisson-pcg!`, `diffuse-implicit-pcg!`, `project-incompressible-pcg!`, `solve-helmholtz-rbsor!`)**: Assembles the exact symmetric positive-(semi)definite 7-point cut-cell / variable-`mat-lut` / conjugate-`:solid-channels` / `FOLD_BIT` operator over only the free DOFs, coarsens via cut-cell & 1-voxel-wire-safe connected components inside `2×2×2` octants and `4×4×4` bricks ($A_c = P^T A P$, `0.0` cross-bulkhead leak, full multigrid transport along 1-voxel Gold wires), projects multi-room pure-Neumann nullspaces, and exits early when $\|b - A\phi\|_\infty \le \text{tol}$ (`0–1` iterations warm-started).
  - **2-Level Sparse Multigrid Helmholtz & Implicit Stiff Diffusion (`solve-helmholtz-vcycle!`, `diffuse-implicit!`)**: Unconditionally-stable Backward-Euler stiff conduction/viscosity (`CFL = 100+` in a single step with zero blowup and `0.0` wall leakage) + cut-cell/wire-connected brick V-cycles.
  - **3D Cut-Cell Chorin–Temam Incompressible Projection (`project-incompressible!`, `project-incompressible-pcg!`)**: Two-pass defect-corrected Helmholtz–Hodge projection with adjoint-consistent cut-cell wall gradients.
  - **Unconditional High-CFL Wall-Safe Semi-Lagrangian & Clamped MacCormack (BFECC) Characteristic Advection (`advect-sl!`, `advect-maccormack!`, `wake-advect-frontier!`)**: Walks global $O(1)$ `dir[]` sparse `4×4×4` brick pointers along 2-stage RK2 midpoint streamlines at arbitrary `CFL >> 1` (`CFL = 5..15` across multiple bricks in a single step), clips trajectories via 3-axis $\le 0.5$-voxel wall-sliding sub-marches (`0.0` cross-bulkhead teleportation across 1-voxel walls + free-slip tangential wall gliding), evaluates open-corner-renormalized cut-cell trilinear stencils across `CPDE_STATE_FOLD_TAG` / `0`-byte vacuum bricks, wakes downstream sparse frontier corridors ahead of fast jets, and sharpens via 2-pass Clamped MacCormack (`[u_min, u_max]` 8-corner departure clamp for `0.0` overshoot/undershoot with automatic cut-cell boundary fallback).
  - **3D Cut-Cell Fast-Sweeping Geodesic Eikonal Solver (`wake-box!`, `solve-eikonal!`)**: Zhao (2005) 8-octant causal Gauss–Seidel Godunov quadratic Eikonal solver ($|\nabla T(\mathbf{x})| = 1 / F(\mathbf{x})$) around `FOLD_BIT` + cut-cell solid walls from `mat-lut` `dirichlet?` seed voxels (`0.0` wall penetration, zero `f32` exponential underflow across arbitrarily long 3D labyrinths, and inhomogeneous refractive/terrain speed fields `speed-ch`).
  - **Zero-Copy Brick-Pointer ALE Window Transport (`center-of-mass`, `shift-bricks!`, `recenter-ale!`)**: Co-moving ALE window recentering that permutes only `dir[]` pointers in $O(\text{bdim}^3)$ (`0` field buffer copies, `0` advection blur across CPU and GPU VRAM).
  - **Physical Domain Coordinates & Cut-Cell Continuous $\mathbb{R}^3$ Evaluation**: World/domain `origin` (`set-origin-pos!`), cut-cell wall-safe trilinear sampling (`eval-at`, `eval-vec3-at`, `eval-grad-at` — excluding solid obstacle corners so walls never drag boundary fluid values toward `0`), raw `64`-bit (`lo32, hi32`) `4×4×4` brick obstacle masks (`set-brick-solid-mask!`), and analytic radial Gaussian / smooth-ball sources (`add-radial!`).
- **`defpde` & Dual-Target `defpipeline` Macro Compiler (`pde_compiler.carp`)**:
  - **Conjugate Solid $\leftrightarrow$ Fluid Channels (`:solid-channels [...]`, `Solver.bind-grid!`, `PdeGrid.set-solid-ambient!`)**: Lets designated fields (e.g. `:solid-channels [temp volt sdf]`) conduct and Joule-heat directly through `solid = 1` walls, Gold feedthrough pins, and blowable Obsidian fuses into sealed fluid chambers (`div-thermal`, `div-cond`, `joule-heat`, `solve-poisson-mg-resident!`) while keeping fluid mass/momentum channels 100% impermeable (`0.0` gas leak) and cold `CPDE_SOLID_FOLD_TAG` wall bricks folded.
  - **Time Integrators, Unconditional Exponential Integrators (`relax!`, `decay!`, `etd1!`), & First-Class Auto-CFL Substepping**: `:integrator :euler` (default), `:integrator :rk2` (2-stage Shu–Osher `SSP-RK2(2,2)`), and `:integrator :rk3` (3-stage Shu–Osher `SSP-RK3(3,3)` strong-stability-preserving TVD Runge–Kutta with lazy `0`-overhead stage-0 snapshotting in `:f32` and `:storage :f16`), analytic integrating-factor / 1st-order Exponential Time Differencing statements (`(relax! ch target rate)`, `(decay! ch rate)`, `(etd1! ch forcing target rate)` — unconditionally stable at `rate * dt = 10^6+` with a `0/0`-free Taylor $\varphi_1$ limit as `rate * dt -> 0`), plus declarative `(cfl-speed! expr)` wave-speed reduction (`Solver.max-cfl-speed`, `Solver.step-cfl-cpu!`, `PdeGpuSession.max-cfl-speed-resident!`, `PdeGpuSession.step-cfl-resident!`) that cruises at `1` step when calm and automatically substeps during hypersonic blasts without `NaN` blowups.
  - **Automatic `6×6×6` $\to$ `8×8×8` (`±2`-Halo) Promotion**: Automatically widens C99 and WGSL LDS aprons to `8×8×8` (`512` cells) whenever 2nd-order TVD `div-muscl` (Van Leer Monotonized-Central limiter), sharp free-surface `div-vof` (Donor-Acceptor interface-compressing Volume-of-Fluid), `advect2`, or 4th-order `biharmonic` ($\nabla^4$) is used.
  - **3D Differential, Free-Surface VOF, Characteristic Backtrace, Hamilton–Jacobi, Nonlinear & Vector Operators**: `laplacian` (supports both raw channels and arbitrary nonlinear expressions like `(laplacian (- (* u (* u u)) u))`), `laplacian19` ($O(k^4)$ isotropic), `biharmonic` ($\nabla^4$), `grad-x/y/z` (arbitrary derived `let` expressions), `curl-x/y/z`, `cross-x/y/z`, `dot3`, `len3`, `smoothstep`, `div-cut`, `div-upwind`, `div-muscl`, `div-vof` (`(div-vof vx vy vz alpha c-sharp)` mass-conserving free-surface VOF with Donor-Acceptor anti-diffusive compression), `advect`, `advect2`, `backtrace` / `advect-sl` (`(backtrace q vx vy vz)` unconditional global-`dir[]` wall-clipped Semi-Lagrangian backtrace, auto-upgrading to 2-stage RK2 midpoint streamlines when `vx vy vz` are channels), `nbr`, `div-cond`, `div-thermal`, `joule-heat` ($I^2 R$), plus Godunov / Rouy–Tourin upwind Hamilton–Jacobi, viscosity-solution SDF redistancing, and inhomogeneous 3D cut-cell quadratic geodesic Eikonal relaxation (`eikonal-pos`, `eikonal-neg`, `redist-sdf`, `eikonal-solve`).
  - **Declarative Dual-Target & Single-Encoder Async `(defpipeline Name [:channels [...] :solver PrimaryPde] ...)` Compiler**: Compiles multi-stage coupled multiphysics loops (`step-pde!`, `step-pde-noblock!`, `sync-lifecycle!`, `step-cfl!`, `advect-sl!`, `advect-maccormack!`, `solve-helmholtz-mg!`, `solve-poisson-mg!`, `diffuse-implicit-mg!`, `project-incompressible-mg!`, `recenter-ale!`, `far-field-poisson!`, `far-field-biot-savart!`) simultaneously into CPU (`Name.step-cpu!`), persistent VRAM-resident WebGPU (`Name.create-session`, `Name.step-resident!`, `Name.step-gpu!`), and **single-`WGPUCommandEncoder` non-blocking `MapRead` async pipelines** (`Name.create-async-session`, `Name.submit-async!`, `Name.harvest-async!`, `Name.async-ready?`, `Name.destroy-async!`) for zero-stall 60 FPS WebAssembly / browser frames.
  - **Embedded-Boundary, Physics & Material LUT Intrinsics**: `(cut-vol)`, `(cut-sdf)`, `(cut-nx)`, `(cut-ny)`, `(cut-nz)`, `(mat-prop 0..2)`, `mat-sigma`, `mat-kappa`, `mat-tensile`, `mat-id`, `arrhenius`, `dt`, `cell-h`, `inv-h`, `dt!`, `next!`, `relax!`, `decay!`, `etd1!`, `clamp-nonneg!`, `clamp-range!`.
- **`PdeGpuSession`, `PdeAsyncSession` & `PdeWGPU` (`pde_wgpu.carp` + `pde_wgpu_async.h`)**:
  - Persistent VRAM-resident WebGPU engine (`create-rk`, `create-ex`, `upload-fields!`, `step-resident-noblock!`, `sync-lifecycle-from-gpu!`, `step-resident-burst!`, `step-resident-adaptive!`, `max-cfl-speed-resident!`, `step-cfl-resident!`, `advect-sl-resident!`, `advect-maccormack-resident!`, `flush-dirty-slots!`, `solve-helmholtz-mg-resident!`, `solve-poisson-mg-resident!`, `diffuse-implicit-mg-resident!`, `project-incompressible-mg-resident!`, `recenter-ale-resident!`, `solve-helmholtz-rbsor-resident!`, `solve-poisson-rbsor-resident!`, `solve-helmholtz-resident!`, `project-incompressible-resident!`, `download-fields!`, `destroy!`) and single-encoder `PdeAsyncSession` (`create`, `create-pipeline`, `submit-burst!`, `submit-pipeline!`, `harvest!`, `poll!`, `ready?`, `in-flight?`, `reset!`, `destroy!`) featuring **2-Level Galerkin GPU Multigrid V-cycles** (with 64-bit `SWAR dilate64` intra-brick connected-component wire/bulkhead isolation, single-workgroup `@workgroup_size(4,4,4)` coarse solver, `:f16`-safe Backward-Euler IMEX diffusion, and Napov–Notay over-relaxed prolongation), **2-Pass Clamped MacCormack (`:f32` & `:storage :f16`)**, **zero-stall non-blocking `MapRead` compact active-brick gather**, and zero-copy VRAM buffer handle getters (`active-buffer`, `scratch-buffer`, `nav-buffer`).
- **`PdeCoupling` (`pde_coupling.carp` + `pde_coupling.h`)**:
  - **3D Cut-Cell Rigid-Body Pressure Wrench (`integrate-wall-wrench`)**: Exact `0` self-force when sealed; exact Newton-3rd-law reaction rocket thrust + off-center spin torque upon hull breach (in physical `origin`-offset coordinates).
  - **LUT-Weighted Composite Laminate Wall Rupture (`rupture-thin-walls!`)**: Integrates `mat_lut[m].tensile_scale` across wall thickness (`P / eff_strength > tensile_limit`) so brittle Glass viewports blow out before Titanium bulkheads.
  - **Moving-Wall Swept Piston Compression (`advance-piston-box!`, `inject-wall-velocity!`)**: Imparts moving/rotating rigid-body normal velocity $\mathbf{v}_{\text{lin}} + \boldsymbol{\omega}\times(\mathbf{r}-\mathbf{r}_{\text{com}})$, adiabatic $P\,dV$ heating, and 100%-mass-conserving swept-cell piston compression + wake opening.
  - **Optional 32-Bit `BlasVoxel` Matter Bridge (`sync-from-voxel-blas!`, `writeback-to-voxel-blas!`, `writeback-to-voxel-blas-resident!`)**: Unpacks and writes back quantized `mat_id | sdf_q8 | temp_q7 | damage_q5` `RingPool` voxel words (with exterior `+sdf_q8 > 0` narrowband air-halo isolation and CPU/GPU Stefan phase-change melting) without coupling `PdeGrid` or `PdeGpuSession` to game voxel codecs.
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
