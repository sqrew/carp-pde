#ifndef CARP_PDE_RUNTIME_H
#define CARP_PDE_RUNTIME_H

/* ============================================================================
 * carp-pde / pde_runtime.h
 * Sparse `4x4x4` (`AwakeBrick64` + `FOLD_BIT` Solid Cut-Cell) Multi-Channel
 * `6x6x6`-Apron PDE Runtime & Sparse Cut-Cell Poisson / Electrode Solver.
 *
 * Design:
 *   - Arbitrary `n_ch >= 1` `float` (or `:storage :f16` `pack2x16float`) channels
 *     per voxel inside active `4x4x4` bricks (`0` bytes in `P = 0` vacuum /
 *     quiescent space; `0` pool slots for 100%-solid `FOLD_BIT` obstacle bricks!).
 *   - Ping-pong out-of-place brick stepping (`src_pool -> dst_pool` across ONLY
 *     `n_active` awake bricks) guarantees 100% order-independence & exact flux
 *     antisymmetry across `4x4x4` brick faces on both CPU and 64-thread WebGPU.
 *   - Shared `6x6x6` (`216`-cell) / `8x8x8` (`512`-cell) apron loader populates
 *     `apron_u[ch][avox]`, `apron_solid[avox]`, and `apron_mat[avox]` with identical
 *     boundary rules to the generated `@workgroup_size(4, 4, 4)` WGSL compute shader.
 * ============================================================================ */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../carp-slab/carp_interop.h"

#define CPDE_STACK_CH        16   /* Inline stack fast-path threshold; larger `n_ch` auto-allocates on heap */
#define CPDE_BRICK_DIM       4
#define CPDE_BRICK_VOX       64
#define CPDE_APRON_DIM       6
#define CPDE_APRON_VOX       216
#define CPDE_APRON8_DIM      8
#define CPDE_APRON8_VOX      512
#define CPDE_MAT_LUT_WORDS   1024 /* 256 materials * 4 floats: [sigma, kappa, tensile_scale, is_dirichlet] */
#define CPDE_FOLD_PAL_CAP    64
#define CPDE_WALL_KIN_CAP    8
#define CPDE_WALL_KIN_STRIDE 10
#define CPDE_WALL_KIN_WORDS  80   /* 8 moving-wall slots * 10 floats: [mat_id, vx, vy, vz, ox, oy, oz, px_g, py_g, pz_g] */
#define CPDE_FOLD_BIT        0x80000000u
#define CPDE_PAYLOAD30       0x3FFFFFFFu
#define CPDE_FOLD_TAG_MASK   0x3FFF0000u
#define CPDE_SOLID_FOLD_TAG  0x3FFF0000u /* Upper tag for 100%-solid FOLD_BIT bricks; low 8 bits = mat_id */
#define CPDE_STATE_FOLD_TAG  0x3FFE0000u /* Upper tag for 100%-open uniform non-zero FOLD_BIT bricks; low 6 bits = pal_id */

/* Explicit channel-set bitmask (`solid_mask`, `conserve_mask`, `reflux_mask`):
 * `0` = none, `-1` = all channels `0..n_ch-1` (any `n_ch >= 1`), else bit `ch` (`0..30`). */
static inline bool cpde_bits_has_ch(int mask, int ch) {
    if (mask == 0) return false;
    if (mask == -1) return true;
    if (ch < 0 || ch >= 32) return false;
    return (((uint32_t)mask >> (uint32_t)ch) & 1u) != 0u;
}

/* Optional channel filter mask (`ch_mask`, `adv_mask`):
 * `0` or `-1` = all channels `0..n_ch-1` (any `n_ch >= 1`!), else bit `ch` (`0..30`). */
static inline bool cpde_filter_has_ch(int mask, int ch) {
    if (mask == 0 || mask == -1) return true;
    if (ch < 0 || ch >= 32) return false;
    return (((uint32_t)mask >> (uint32_t)ch) & 1u) != 0u;
}

static inline int cpde_apron_idx(int sx, int sy, int sz) {
    return (sz * CPDE_APRON_DIM + sy) * CPDE_APRON_DIM + sx;
}

static inline int cpde_apron_idx_d(int adim, int sx, int sy, int sz) {
    return (sz * adim + sy) * adim + sx;
}

static inline int cpde_local_bit(int lx, int ly, int lz) {
    return (lz << 4) | (ly << 2) | lx;
}

static inline int cpde_wrap_coord(int c, int n) {
    int r = c % n;
    return (r < 0) ? (r + n) : r;
}

static inline bool cpde_hdr_bit(const uint32_t* hdr8, int word_pair_offset, int bit) {
    uint32_t w = hdr8[word_pair_offset + (bit >> 5)];
    return ((w >> (uint32_t)(bit & 31)) & 1u) != 0u;
}

/* Built-in physics helpers shared identically between C99 & WGSL codegen */
static inline float cpde_arrhenius(float temp, float t_act) {
    if (temp <= 0.22f * t_act || temp <= 1.0f) return 0.0f;
    float x = -t_act / fmaxf(1.0f, temp);
    return (x < -40.0f) ? 0.0f : expf(x);
}

/* Unconditionally-stable analytic exponential decay `exp(-max(0, rate) * max(0, dt))` (`0.0` for `x >= 80`) */
static inline float cpde_exp_decay(float rate, float dt) {
    float x = fmaxf(0.0f, rate) * fmaxf(0.0f, dt);
    return (x >= 80.0f) ? 0.0f : expf(-x);
}

/* Exact 1st-order Exponential Time Differencing (`ETD1`) for stiff driven relaxation `du/dt = forcing - rate * (u - target)`:
 *   - Smoothly reduces to Forward Euler `u + dt * forcing` as `rate * dt -> 0` (via 3-term Taylor `phi_1`).
 *   - Smoothly converges to exact steady state `target + forcing / rate` in 1 step even at `rate * dt = 10^8`! */
static inline float cpde_etd1(float u_cur, float forcing, float target, float rate, float dt) {
    float r_pos  = fmaxf(0.0f, rate);
    float dt_pos = fmaxf(0.0f, dt);
    float x      = r_pos * dt_pos;
    if (x <= 1.0e-3f) {
        float phi1 = 1.0f - x * (0.5f - (1.0f / 6.0f) * x);
        float e    = 1.0f - x * phi1;
        return target + (u_cur - target) * e + (dt_pos * phi1) * forcing;
    }
    float e    = (x >= 80.0f) ? 0.0f : expf(-x);
    float phi1 = (1.0f - e) / x;
    return target + (u_cur - target) * e + (dt_pos * phi1) * forcing;
}

/* Built-in fallback material conductivity table (used only when `mat_lut == NULL`) */
static inline float cpde_mat_sigma(int mat_id, float field_val) {
    (void)field_val;
    if (mat_id == 7 || mat_id == 20 || mat_id == 21) return 1.0f;
    if (mat_id == 5) return 0.18f;
    if (mat_id == 9) return 0.06f;
    return 0.0f;
}

static inline float cpde_clamp(float x, float lo, float hi) {
    if (!(x >= lo)) return lo; /* Scrubs NaN -> lo in both C99 and WebAssembly f32.min/max! */
    return (x > hi) ? hi : x;
}

static inline float cpde_smoothstep(float e0, float e1, float x) {
    float t = cpde_clamp((x - e0) / fmaxf(1e-6f, e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

/* Van Leer Monotonized-Central (MC) TVD slope limiter for 2nd-order crisp `div-muscl` & `advect2`! */
static inline float cpde_mc_lim(float dm, float dp) {
    if (dm * dp <= 0.0f) return 0.0f;
    float c = 0.5f * (dm + dp);
    float m = 2.0f * fminf(fabsf(dm), fabsf(dp));
    float mag = fminf(fabsf(c), m);
    return (c >= 0.0f) ? mag : -mag;
}

/* Programmable 256-Material Property LUT (`[prop0/sigma, prop1/kappa, prop2/tensile, is_dirichlet]` per mat_id)
 * plus 4-float opt-in medium breakdown/ionization tail at `lut[1024..1027]` (`[thresh, inv_span, peak, 0.0f]`). */
static inline void cpde_init_default_mat_lut(float* lut) {
    for (int m = 0; m < 256; m++) {
        lut[m * 4 + 0] = 0.0f;                      /* prop0 / sigma */
        lut[m * 4 + 1] = (m == 0) ? 1.0f : 0.15f;   /* prop1 / thermal_k */
        lut[m * 4 + 2] = 1.0f;                      /* prop2 / tensile_scale */
        lut[m * 4 + 3] = 0.0f;                      /* is_dirichlet */
    }
    /* Backwards-compatible default material table */
    lut[5  * 4 + 0] = 0.18f; lut[5  * 4 + 1] = 0.60f; lut[5  * 4 + 2] = 0.85f; /* Resistive spark filament */
    lut[7  * 4 + 0] = 1.00f; lut[7  * 4 + 1] = 2.50f; lut[7  * 4 + 2] = 1.50f; /* Gold conductor */
    lut[9  * 4 + 0] = 0.06f; lut[9  * 4 + 1] = 0.80f; lut[9  * 4 + 2] = 0.10f; /* Electrolyte / water */
    lut[20 * 4 + 0] = 1.00f; lut[20 * 4 + 1] = 2.50f; lut[20 * 4 + 2] = 2.00f; lut[20 * 4 + 3] = 1.0f; /* +V Anode */
    lut[21 * 4 + 0] = 1.00f; lut[21 * 4 + 1] = 2.50f; lut[21 * 4 + 2] = 2.00f; lut[21 * 4 + 3] = 1.0f; /* 0V Ground */
    /* Medium (`mat == 0`) breakdown / ionization disabled (`0.0f`) by default */
    lut[1024] = 0.0f;
    lut[1025] = 0.0f;
    lut[1026] = 0.0f;
    lut[1027] = 0.0f;
}

static inline float cpde_lut_prop(const float* mat_lut, int mat_id, int prop_idx) {
    if (!mat_lut) return 0.0f;
    return mat_lut[(mat_id & 255) * 4 + (prop_idx & 3)];
}

static inline float cpde_lut_sigma(const float* mat_lut, int mat_id, float field_val) {
    if (!mat_lut) return cpde_mat_sigma(mat_id, field_val);
    int m = mat_id & 255;
    float s0 = mat_lut[m * 4 + 0];
    if (s0 > 0.0f) return s0;
    float ion_peak = mat_lut[1026];
    if (m == 0 && ion_peak > 0.0f) {
        float ion_th = mat_lut[1024];
        if (field_val > ion_th) {
            float u = fminf(1.0f, (field_val - ion_th) * mat_lut[1025]);
            return ion_peak * u * u;
        }
    }
    return 0.0f;
}

static inline float cpde_lut_kappa(const float* mat_lut, int mat_id) {
    if (!mat_lut) return 1.0f;
    return mat_lut[(mat_id & 255) * 4 + 1];
}

static inline float cpde_lut_tensile(const float* mat_lut, int mat_id) {
    if (!mat_lut) return 1.0f;
    return fmaxf(1e-4f, mat_lut[(mat_id & 255) * 4 + 2]);
}

static inline bool cpde_lut_is_dirichlet(const float* mat_lut, int mat_id) {
    if (!mat_lut) return (mat_id == 20 || mat_id == 21);
    return mat_lut[(mat_id & 255) * 4 + 3] > 0.5f;
}

/* ============================================================================
 * Smooth Sub-Voxel SDF Cut-Cell Embedded-Boundary Primitives (`sdf_q8`)
 *   - `sq == 0`      : binary fallback (`is_sol ? -1.0f : +1.0f`, exact `{0, 1}` apertures!)
 *   - `sq in 1..255` : `d_vox = (sq - 128) / 64.0f` in `[-1.984375, +1.984375]` (`128` => `d = 0`)
 *   - `cpde_cut_vol` : open fluid volume fraction `beta in {0} U [0.15, 1.0]`
 *   - `cpde_cut_aperture` : symmetric face area fraction `alpha_ij == alpha_ji in [0, 1]`
 *     capped by `2 * min(beta_i, beta_j)` for unconditional small-cell explicit CFL stability
 *     AND exact telescopic volume-weighted conservation `Delta sum(beta_i * u_i) == 0`!
 * ============================================================================ */
static inline uint8_t cpde_encode_sdf_vox(float d_vox) {
    float c = cpde_clamp(d_vox, -1.984375f, 1.984375f);
    int q = (int)floorf(128.0f + 64.0f * c + 0.5f);
    return (uint8_t)(q < 1 ? 1 : (q > 255 ? 255 : q));
}

static inline float cpde_decode_sdf_vox(uint8_t sq, uint8_t is_sol) {
    if (sq == 0u) return is_sol ? -1.0f : 1.0f;
    return ((float)((int)sq - 128)) * (1.0f / 64.0f);
}

static inline float cpde_cut_vol(uint8_t is_sol, float d_vox) {
    if (is_sol) return 0.0f;
    return cpde_clamp(0.5f + d_vox, 0.15f, 1.0f);
}

static inline float cpde_cut_cap_inv(uint8_t is_sol, float d_vox) {
    if (is_sol) return 0.0f;
    return 1.0f / cpde_clamp(0.5f + d_vox, 0.15f, 1.0f);
}

static inline float cpde_cut_aperture(uint8_t sol_a, float d_a, uint8_t sol_b, float d_b) {
    if (sol_a || sol_b) return 0.0f;
    float b_a = cpde_clamp(0.5f + d_a, 0.15f, 1.0f);
    float b_b = cpde_clamp(0.5f + d_b, 0.15f, 1.0f);
    float ap  = cpde_clamp(0.5f + 0.5f * (d_a + d_b), 0.0f, 1.0f);
    float cap = 2.0f * fminf(b_a, b_b);
    return fminf(ap, cap);
}

static inline float cpde_cut_cfl_scale(
    uint8_t sol_c, float d_c,
    uint8_t sol_xp, float d_xp, uint8_t sol_xm, float d_xm,
    uint8_t sol_yp, float d_yp, uint8_t sol_ym, float d_ym,
    uint8_t sol_zp, float d_zp, uint8_t sol_zm, float d_zm
) {
    if (sol_c) return 1.0f;
    float cap_inv = cpde_cut_cap_inv(sol_c, d_c);
    if (cap_inv <= 1.0001f) return 1.0f;
    float sx = cpde_cut_aperture(sol_c, d_c, sol_xp, d_xp) + cpde_cut_aperture(sol_c, d_c, sol_xm, d_xm);
    float sy = cpde_cut_aperture(sol_c, d_c, sol_yp, d_yp) + cpde_cut_aperture(sol_c, d_c, sol_ym, d_ym);
    float sz = cpde_cut_aperture(sol_c, d_c, sol_zp, d_zp) + cpde_cut_aperture(sol_c, d_c, sol_zm, d_zm);
    float smax = fmaxf(sx, fmaxf(sy, sz));
    return fmaxf(1.0f, 0.5f * cap_inv * smax);
}

static inline float cpde_cut_normal_comp(const float* sdf_ap, int adim, int sx, int sy, int sz, int comp) {
    int sxp = (sx + 1 < adim) ? (sx + 1) : (adim - 1), sxm = (sx > 0) ? (sx - 1) : 0;
    int syp = (sy + 1 < adim) ? (sy + 1) : (adim - 1), sym = (sy > 0) ? (sy - 1) : 0;
    int szp = (sz + 1 < adim) ? (sz + 1) : (adim - 1), szm = (sz > 0) ? (sz - 1) : 0;
    float gx = (sdf_ap[cpde_apron_idx_d(adim, sxp, sy, sz)] - sdf_ap[cpde_apron_idx_d(adim, sxm, sy, sz)]) / (float)(sxp - sxm);
    float gy = (sdf_ap[cpde_apron_idx_d(adim, sx, syp, sz)] - sdf_ap[cpde_apron_idx_d(adim, sx, sym, sz)]) / (float)(syp - sym);
    float gz = (sdf_ap[cpde_apron_idx_d(adim, sx, sy, szp)] - sdf_ap[cpde_apron_idx_d(adim, sx, sy, szm)]) / (float)(szp - szm);
    float gl2 = gx * gx + gy * gy + gz * gz;
    if (gl2 <= 1.0e-8f) return 0.0f;
    float inv_l = 1.0f / sqrtf(gl2);
    return ((comp == 0) ? gx : ((comp == 1) ? gy : gz)) * inv_l;
}

/* Sub-voxel embedded solid boundary surface-area-to-open-volume density `|Delta alpha| / (beta * h)` (`1/m`).
 * By Gauss's divergence theorem on cut-cell face apertures, `sum_i (beta_i * h^3) * cut_area_i` integrates
 * embedded planar/curved SDF wall surface area without `sqrt(2)` / `sqrt(3)` staircase inflation, while
 * handling 1-voxel-wide pinched slits (`sol[+d] && sol[-d]`). */
static inline float cpde_cut_area_density(
    const uint8_t* sol_ap, const float* sdf_ap,
    int adim, int sx, int sy, int sz, float inv_h
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    int sxp = (sx + 1 < adim) ? (sx + 1) : (adim - 1), sxm = (sx > 0) ? (sx - 1) : 0;
    int syp = (sy + 1 < adim) ? (sy + 1) : (adim - 1), sym = (sy > 0) ? (sy - 1) : 0;
    int szp = (sz + 1 < adim) ? (sz + 1) : (adim - 1), szm = (sz > 0) ? (sz - 1) : 0;
    int ixp = cpde_apron_idx_d(adim, sxp, sy, sz), ixm = cpde_apron_idx_d(adim, sxm, sy, sz);
    int iyp = cpde_apron_idx_d(adim, sx, syp, sz), iym = cpde_apron_idx_d(adim, sx, sym, sz);
    int izp = cpde_apron_idx_d(adim, sx, sy, szp), izm = cpde_apron_idx_d(adim, sx, sy, szm);
    float dc  = sdf_ap[ic];
    float axp = cpde_cut_aperture(0u, dc, sol_ap[ixp], sdf_ap[ixp]);
    float axm = cpde_cut_aperture(0u, dc, sol_ap[ixm], sdf_ap[ixm]);
    float ayp = cpde_cut_aperture(0u, dc, sol_ap[iyp], sdf_ap[iyp]);
    float aym = cpde_cut_aperture(0u, dc, sol_ap[iym], sdf_ap[iym]);
    float azp = cpde_cut_aperture(0u, dc, sol_ap[izp], sdf_ap[izp]);
    float azm = cpde_cut_aperture(0u, dc, sol_ap[izm], sdf_ap[izm]);
    float dax = axp - axm, day = ayp - aym, daz = azp - azm;
    float pinch = ((sol_ap[ixp] && sol_ap[ixm]) ? 2.0f : 0.0f)
                + ((sol_ap[iyp] && sol_ap[iym]) ? 2.0f : 0.0f)
                + ((sol_ap[izp] && sol_ap[izm]) ? 2.0f : 0.0f);
    float area_vox = sqrtf(dax * dax + day * day + daz * daz) + pinch;
    return area_vox * cpde_cut_cap_inv(0u, dc) * inv_h;
}

static inline float cpde_harm_pos(float a, float b) {
    return (a > 1.0e-12f && b > 1.0e-12f) ? ((2.0f * a * b) / (a + b)) : 0.0f;
}

static inline float cpde_op_div_var6(
    float kc, float uc,
    float axp, float kxp, float uxp,
    float axm, float kxm, float uxm,
    float ayp, float kyp, float uyp,
    float aym, float kym, float uym,
    float azp, float kzp, float uzp,
    float azm, float kzm, float uzm,
    float cap_inv, float inv_h2
) {
    float fx = axp * cpde_harm_pos(kc, kxp) * (uxp - uc) + axm * cpde_harm_pos(kc, kxm) * (uxm - uc);
    float fy = ayp * cpde_harm_pos(kc, kyp) * (uyp - uc) + aym * cpde_harm_pos(kc, kym) * (uym - uc);
    float fz = azp * cpde_harm_pos(kc, kzp) * (uzp - uc) + azm * cpde_harm_pos(kc, kzm) * (uzm - uc);
    return (fx + fy + fz) * (cap_inv * inv_h2);
}

static inline float cpde_strain_mag(
    float gxx, float gxy, float gxz,
    float gyx, float gyy, float gyz,
    float gzx, float gzy, float gzz
) {
    float sxy = gxy + gyx;
    float sxz = gxz + gzx;
    float syz = gyz + gzy;
    return sqrtf(2.0f * (gxx * gxx + gyy * gyy + gzz * gzz) + sxy * sxy + sxz * sxz + syz * syz);
}

static inline float cpde_viscous_comp(
    float muc, float uc,
    float anp,  float munp,  float unp,
    float anm,  float munm,  float unm,
    float at1p, float mut1p, float ut1p, float gt1c, float gt1p,
    float at1m, float mut1m, float ut1m, float gt1m,
    float at2p, float mut2p, float ut2p, float gt2c, float gt2p,
    float at2m, float mut2m, float ut2m, float gt2m,
    float cap_inv, float inv_h, float inv_h2
) {
    float mn_p  = anp  * cpde_harm_pos(muc, munp);
    float mn_m  = anm  * cpde_harm_pos(muc, munm);
    float mt1_p = at1p * cpde_harm_pos(muc, mut1p);
    float mt1_m = at1m * cpde_harm_pos(muc, mut1m);
    float mt2_p = at2p * cpde_harm_pos(muc, mut2p);
    float mt2_m = at2m * cpde_harm_pos(muc, mut2m);
    float fn  = 2.0f * (mn_p * (unp - uc) + mn_m * (unm - uc)) * inv_h2;
    float ft1 = (mt1_p * (ut1p - uc) + mt1_m * (ut1m - uc)) * inv_h2
              + (mt1_p * (0.5f * (gt1c + gt1p)) - mt1_m * (0.5f * (gt1m + gt1c))) * inv_h;
    float ft2 = (mt2_p * (ut2p - uc) + mt2_m * (ut2m - uc)) * inv_h2
              + (mt2_p * (0.5f * (gt2c + gt2p)) - mt2_m * (0.5f * (gt2m + gt2c))) * inv_h;
    return (fn + ft1 + ft2) * cap_inv;
}

/* ============================================================================
 * Tag-Indexed 6-DOF Moving Cut-Cell Wall Kinematics (`u . n = v_wall . n`)
 *   - Up to `CPDE_WALL_KIN_CAP = 8` solid material/body tags (`mat_id in 1..255`),
 *     each storing `[mat_id, vlin_x, vlin_y, vlin_z, omg_x, omg_y, omg_z, piv_x_g, piv_y_g, piv_z_g]`
 *     where `(piv_x_g, piv_y_g, piv_z_g) = world_pivot - grid.origin`.
 *   - Exact FVM cut-face plane flux `F_{+-d} = alpha_{+-d} u_{+-d} + (1 - alpha_{+-d}) v_{wall,d}(x_{f,+-d})`
 *     preserves `div(v_wall) == 0` to machine precision on arbitrary tilted/curved smooth SDF boundaries!
 * ============================================================================ */
static inline void cpde_eval_wall_vel_mat(
    const float* wall_kin, int n_wkin, int mat_id,
    float rx_g, float ry_g, float rz_g,
    float* out_vx, float* out_vy, float* out_vz
) {
    *out_vx = 0.0f; *out_vy = 0.0f; *out_vz = 0.0f;
    if (!wall_kin || n_wkin <= 0 || mat_id <= 0) return;
    const int lim = (n_wkin < CPDE_WALL_KIN_CAP) ? n_wkin : CPDE_WALL_KIN_CAP;
    for (int s = 0; s < lim; s++) {
        const float* wk = &wall_kin[s * CPDE_WALL_KIN_STRIDE];
        int mid = (int)(wk[0] + 0.5f);
        if (mid == mat_id) {
            float dx = rx_g - wk[7], dy = ry_g - wk[8], dz = rz_g - wk[9];
            *out_vx = wk[1] + (wk[5] * dz - wk[6] * dy);
            *out_vy = wk[2] + (wk[6] * dx - wk[4] * dz);
            *out_vz = wk[3] + (wk[4] * dy - wk[5] * dx);
            return;
        }
    }
}

static inline int cpde_face_solid_mat_apron(
    const uint8_t* sol_ap, const uint8_t* mat_ap,
    int adim, int sx, int sy, int sz, int inb
) {
    if (sol_ap[inb]) return (int)mat_ap[inb];
    const int ad1 = adim - 1;
    int best_d2 = 100;
    int best_m  = 0;
    int nbx = inb % adim, ntp = inb / adim, nby = ntp % adim, nbz = ntp / adim;
    for (int dz = -1; dz <= 1; dz++) {
        int qz = sz + dz;
        if (qz < 0 || qz > ad1) continue;
        for (int dy = -1; dy <= 1; dy++) {
            int qy = sy + dy;
            if (qy < 0 || qy > ad1) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int qx = sx + dx;
                if (qx < 0 || qx > ad1) continue;
                int qi = cpde_apron_idx_d(adim, qx, qy, qz);
                if (sol_ap[qi]) {
                    int d2 = (dx * dx + dy * dy + dz * dz) * 2
                           + ((qx - nbx) * (qx - nbx) + (qy - nby) * (qy - nby) + (qz - nbz) * (qz - nbz));
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_m  = (int)mat_ap[qi];
                    }
                }
            }
        }
    }
    return best_m;
}

static inline float cpde_wall_vel_face_apron(
    const float* wall_kin, int n_wkin,
    const uint8_t* sol_ap, const uint8_t* mat_ap,
    int adim, int sx, int sy, int sz, int inb,
    int axis, float face_off,
    int gx, int gy, int gz, float cell_h
) {
    if (!wall_kin || n_wkin <= 0) return 0.0f;
    int mid = cpde_face_solid_mat_apron(sol_ap, mat_ap, adim, sx, sy, sz, inb);
    if (mid <= 0) return 0.0f;
    float rx = ((float)gx + 0.5f + ((axis == 0) ? face_off : 0.0f)) * cell_h;
    float ry = ((float)gy + 0.5f + ((axis == 1) ? face_off : 0.0f)) * cell_h;
    float rz = ((float)gz + 0.5f + ((axis == 2) ? face_off : 0.0f)) * cell_h;
    float wx, wy, wz;
    cpde_eval_wall_vel_mat(wall_kin, n_wkin, mid, rx, ry, rz, &wx, &wy, &wz);
    return (axis == 0) ? wx : ((axis == 1) ? wy : wz);
}

static inline float cpde_wall_vel_cell_comp_apron(
    const float* wall_kin, int n_wkin,
    const uint8_t* sol_ap, const uint8_t* mat_ap, const float* sdf_ap,
    int adim, int halo, int bx, int by, int bz, int ai,
    float cell_h, int comp
) {
    if (!wall_kin || n_wkin <= 0) return 0.0f;
    int sx = ai % adim, tp = ai / adim, sy = tp % adim, sz = tp / adim;
    int gx = bx * 4 + sx - halo, gy = by * 4 + sy - halo, gz = bz * 4 + sz - halo;
    float rx = ((float)gx + 0.5f) * cell_h;
    float ry = ((float)gy + 0.5f) * cell_h;
    float rz = ((float)gz + 0.5f) * cell_h;
    if (sol_ap[ai]) {
        float wx, wy, wz;
        cpde_eval_wall_vel_mat(wall_kin, n_wkin, (int)mat_ap[ai], rx, ry, rz, &wx, &wy, &wz);
        return (comp == 0) ? wx : ((comp == 1) ? wy : wz);
    }
    const int ad1 = adim - 1;
    const int nb6[6] = {
        cpde_apron_idx_d(adim, (sx + 1 <= ad1) ? (sx + 1) : ad1, sy, sz),
        cpde_apron_idx_d(adim, (sx - 1 >= 0)   ? (sx - 1) : 0,   sy, sz),
        cpde_apron_idx_d(adim, sx, (sy + 1 <= ad1) ? (sy + 1) : ad1, sz),
        cpde_apron_idx_d(adim, sx, (sy - 1 >= 0)   ? (sy - 1) : 0,   sz),
        cpde_apron_idx_d(adim, sx, sy, (sz + 1 <= ad1) ? (sz + 1) : ad1),
        cpde_apron_idx_d(adim, sx, sy, (sz - 1 >= 0)   ? (sz - 1) : 0)
    };
    const int ax6[6]  = {0, 0, 1, 1, 2, 2};
    const float of6[6] = {0.5f, -0.5f, 0.5f, -0.5f, 0.5f, -0.5f};
    float dc = sdf_ap ? sdf_ap[ai] : 1.0f;
    float w_sum = 0.0f, v_sum = 0.0f;
    for (int d = 0; d < 6; d++) {
        int inb = nb6[d];
        float ap = sdf_ap ? cpde_cut_aperture(0u, dc, sol_ap[inb], sdf_ap[inb]) : (sol_ap[inb] ? 0.0f : 1.0f);
        float bw = 1.0f - ap;
        if (bw <= 1.0e-6f) continue;
        int mid = cpde_face_solid_mat_apron(sol_ap, mat_ap, adim, sx, sy, sz, inb);
        if (mid <= 0) { w_sum += bw; continue; }
        float fx = rx + ((ax6[d] == 0) ? (of6[d] * cell_h) : 0.0f);
        float fy = ry + ((ax6[d] == 1) ? (of6[d] * cell_h) : 0.0f);
        float fz = rz + ((ax6[d] == 2) ? (of6[d] * cell_h) : 0.0f);
        float wx, wy, wz;
        cpde_eval_wall_vel_mat(wall_kin, n_wkin, mid, fx, fy, fz, &wx, &wy, &wz);
        float vc = (comp == 0) ? wx : ((comp == 1) ? wy : wz);
        w_sum += bw;
        v_sum += bw * vc;
    }
    return (w_sum > 1.0e-6f) ? (v_sum / w_sum) : 0.0f;
}

static inline float cpde_op_div_moving_axis_d(
    float vc, float vp, float vm,
    const uint8_t* sol_ap, const uint8_t* mat_ap, const float* sdf_ap,
    const float* wall_kin, int n_wkin,
    int adim, int sx, int sy, int sz, int ic, int ip, int im,
    int axis, int gx, int gy, int gz, float cell_h
) {
    float dc  = sdf_ap ? sdf_ap[ic] : 1.0f;
    float app = sdf_ap ? cpde_cut_aperture(sol_ap[ic], dc, sol_ap[ip], sdf_ap[ip]) : (sol_ap[ip] ? 0.0f : 1.0f);
    float apm = sdf_ap ? cpde_cut_aperture(sol_ap[ic], dc, sol_ap[im], sdf_ap[im]) : (sol_ap[im] ? 0.0f : 1.0f);
    float fp  = app * (0.5f * (vc + vp));
    float fm  = apm * (0.5f * (vm + vc));
    if (n_wkin > 0 && wall_kin) {
        if (app < 0.999999f) fp += (1.0f - app) * cpde_wall_vel_face_apron(wall_kin, n_wkin, sol_ap, mat_ap, adim, sx, sy, sz, ip, axis,  0.5f, gx, gy, gz, cell_h);
        if (apm < 0.999999f) fm += (1.0f - apm) * cpde_wall_vel_face_apron(wall_kin, n_wkin, sol_ap, mat_ap, adim, sx, sy, sz, im, axis, -0.5f, gx, gy, gz, cell_h);
    }
    return fp - fm;
}

static inline void cpde_voxel_sol_sdf_global(
    const uint32_t* dir, const uint32_t* headers, const uint8_t* sdf_pool,
    int bdim, int wall_mode, int vx_raw, int vy_raw, int vz_raw,
    uint8_t* out_sol, float* out_dvox
) {
    const int gvox = bdim * 4;
    bool oob = (vx_raw < 0 || vx_raw >= gvox || vy_raw < 0 || vy_raw >= gvox || vz_raw < 0 || vz_raw >= gvox);
    if (oob && wall_mode != 0) {
        uint8_t s = (wall_mode == 1) ? 1u : 0u;
        *out_sol  = s;
        *out_dvox = s ? -1.0f : 1.0f;
        return;
    }
    int vx = (wall_mode == 0) ? cpde_wrap_coord(vx_raw, gvox) : vx_raw;
    int vy = (wall_mode == 0) ? cpde_wrap_coord(vy_raw, gvox) : vy_raw;
    int vz = (wall_mode == 0) ? cpde_wrap_coord(vz_raw, gvox) : vz_raw;
    uint32_t sl = dir[((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2)];
    if (sl == 0u) {
        *out_sol = 0u; *out_dvox = 1.0f;
    } else if ((sl & CPDE_FOLD_BIT) != 0u) {
        bool s = (((sl & CPDE_PAYLOAD30) & CPDE_FOLD_TAG_MASK) == CPDE_SOLID_FOLD_TAG);
        *out_sol  = s ? 1u : 0u;
        *out_dvox = s ? -1.5f : 1.5f;
    } else {
        uint32_t pid = sl & CPDE_PAYLOAD30;
        int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
        uint8_t s = cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit) ? 1u : 0u;
        uint8_t sq = sdf_pool ? sdf_pool[(size_t)pid * 64u + (size_t)bit] : 0u;
        *out_sol  = s;
        *out_dvox = cpde_decode_sdf_vox(sq, s);
    }
}

static inline double cpde_voxel_cut_area_global(
    const uint32_t* dir, const uint32_t* headers, const uint8_t* sdf_pool,
    int bdim, int wall_mode, double cell_h, int vx, int vy, int vz
) {
    uint8_t sc, sxp, sxm, syp, sym, szp, szm;
    float   dc, dxp, dxm, dyp, dym, dzp, dzm;
    cpde_voxel_sol_sdf_global(dir, headers, sdf_pool, bdim, wall_mode, vx,     vy,     vz,     &sc,  &dc);
    if (sc) return 0.0;
    cpde_voxel_sol_sdf_global(dir, headers, sdf_pool, bdim, wall_mode, vx + 1, vy,     vz,     &sxp, &dxp);
    cpde_voxel_sol_sdf_global(dir, headers, sdf_pool, bdim, wall_mode, vx - 1, vy,     vz,     &sxm, &dxm);
    cpde_voxel_sol_sdf_global(dir, headers, sdf_pool, bdim, wall_mode, vx,     vy + 1, vz,     &syp, &dyp);
    cpde_voxel_sol_sdf_global(dir, headers, sdf_pool, bdim, wall_mode, vx,     vy - 1, vz,     &sym, &dym);
    cpde_voxel_sol_sdf_global(dir, headers, sdf_pool, bdim, wall_mode, vx,     vy,     vz + 1, &szp, &dzp);
    cpde_voxel_sol_sdf_global(dir, headers, sdf_pool, bdim, wall_mode, vx,     vy,     vz - 1, &szm, &dzm);
    float axp = cpde_cut_aperture(0u, dc, sxp, dxp), axm = cpde_cut_aperture(0u, dc, sxm, dxm);
    float ayp = cpde_cut_aperture(0u, dc, syp, dyp), aym = cpde_cut_aperture(0u, dc, sym, dym);
    float azp = cpde_cut_aperture(0u, dc, szp, dzp), azm = cpde_cut_aperture(0u, dc, szm, dzm);
    float dax = axp - axm, day = ayp - aym, daz = azp - azm;
    float pinch = ((sxp && sxm) ? 2.0f : 0.0f) + ((syp && sym) ? 2.0f : 0.0f) + ((szp && szm) ? 2.0f : 0.0f);
    float area_vox = sqrtf(dax * dax + day * day + daz * daz) + pinch;
    return (double)(area_vox * cpde_cut_cap_inv(0u, dc)) / fmax(1.0e-12, cell_h);
}

/* Domain-agnostic parallel observable reduction over channel `ch` across empty, active, sleeping,
 * AND `CPDE_STATE_FOLD_TAG` / conjugate `:solid-channels` bricks:
 *   `out5[0]` = `sum_i (beta_i * u_i)`     (cut-cell volume-weighted signed integral, voxel units)
 *   `out5[1]` = `sum_i (beta_i * |u_i|)`   (cut-cell volume-weighted L1 norm, voxel units)
 *   `out5[2]` = `sum_i (beta_i * u_i^2)`   (cut-cell volume-weighted L2^2 energy, voxel units)
 *   `out5[3]` = `min_i u_i`                (exact pointwise minimum over open/participating cells)
 *   `out5[4]` = `max_i u_i`                (exact pointwise maximum over open/participating cells) */
static inline void cpde_reduce_channel_c(
    const uint32_t* dir, const uint32_t* headers, const float* src_f,
    const uint8_t* sdf_pool, const float* fold_pal, const float* solid_amb,
    int solid_ch_mask, int nb, int n_ch, int ch, double* out5
) {
    if (!out5) return;
    out5[0] = 0.0; out5[1] = 0.0; out5[2] = 0.0; out5[3] = 0.0; out5[4] = 0.0;
    if (!dir || !headers || !src_f || ch < 0 || ch >= n_ch || nb <= 0) return;
    const bool is_sch = cpde_bits_has_ch(solid_ch_mask, ch);
    double s_vol = 0.0, s_l1 = 0.0, s_l2 = 0.0;
    double vmin  = 1.0e300, vmax = -1.0e300;
    bool   any   = false;

    for (int bi = 0; bi < nb; bi++) {
        uint32_t sl = dir[bi];
        if (sl == 0u) {
            if (!any) { vmin = 0.0; vmax = 0.0; any = true; }
            else { if (0.0 < vmin) vmin = 0.0; if (0.0 > vmax) vmax = 0.0; }
            continue;
        }
        if ((sl & CPDE_FOLD_BIT) != 0u) {
            uint32_t pay = sl & CPDE_PAYLOAD30;
            uint32_t tag = pay & CPDE_FOLD_TAG_MASK;
            double uv = 0.0;
            bool   ok = false;
            if (tag == CPDE_STATE_FOLD_TAG && fold_pal) {
                uv = (double)fold_pal[(size_t)(pay & 0x3Fu) * (size_t)n_ch + (size_t)ch];
                ok = true;
            } else if (tag == CPDE_SOLID_FOLD_TAG) {
                if (is_sch && solid_amb) { uv = (double)solid_amb[ch]; ok = true; }
            } else {
                uv = (ch == 0) ? ((double)(pay & 0xFFFFu) * (1.0 / 256.0)) : 0.0;
                ok = true;
            }
            if (ok) {
                s_vol += 64.0 * uv;
                s_l1  += 64.0 * fabs(uv);
                s_l2  += 64.0 * (uv * uv);
                if (!any) { vmin = uv; vmax = uv; any = true; }
                else { if (uv < vmin) vmin = uv; if (uv > vmax) vmax = uv; }
            }
        } else {
            uint32_t pid = sl & CPDE_PAYLOAD30;
            const uint32_t* h8 = &headers[(size_t)pid * 8u];
            size_t base = ((size_t)pid * (size_t)n_ch + (size_t)ch) * 64u;
            size_t sbas = (size_t)pid * 64u;
            for (int bit = 0; bit < 64; bit++) {
                bool is_sol = cpde_hdr_bit(h8, 2, bit);
                if (!is_sch && is_sol) continue;
                double beta = 1.0;
                if (!is_sch) {
                    uint8_t sq = sdf_pool ? sdf_pool[sbas + (size_t)bit] : 0u;
                    beta = (double)cpde_cut_vol(0u, cpde_decode_sdf_vox(sq, 0u));
                }
                double uv = (double)src_f[base + (size_t)bit];
                s_vol += beta * uv;
                s_l1  += beta * fabs(uv);
                s_l2  += beta * (uv * uv);
                if (!any) { vmin = uv; vmax = uv; any = true; }
                else { if (uv < vmin) vmin = uv; if (uv > vmax) vmax = uv; }
            }
        }
    }
    out5[0] = s_vol;
    out5[1] = s_l1;
    out5[2] = s_l2;
    out5[3] = any ? vmin : 0.0;
    out5[4] = any ? vmax : 0.0;
}

/* ----------------------------------------------------------------------------
 * Populate `6x6x6` (`216`-cell) Halo Apron for Brick `bi = (bx, by, bz)`
 *
 * Layout in `src_words` (`RingPool` float storage cast from `uint32_t*`):
 *   For slot `pid` (`1 <= pid < pool_cap`), channel `ch` (`0 <= ch < n_ch`),
 *   and local voxel `bit` (`0 <= bit < 64`):
 *     `src_f[((size_t)pid * (size_t)n_ch + (size_t)ch) * 64u + (size_t)bit]`
 *
 * Layout in `mat_pool` (`uint8_t` array of `pool_cap * 64`):
 *   `mat_pool[(size_t)pid * 64u + (size_t)bit]` = material ID (`0 = open medium`,
 *   `1..255 = solid or embedded conductor material`, while `hdr[pid*8 + 2..3]`
 *   stores the impermeable fluid/wave `solid` bitmask!).
 *   Wait: notice separating `mat_id` (`mat_pool`) from impermeable `solid` bitmask
 *   allows BOTH impermeable solid walls (`solid = 1`, e.g. Basalt bulkhead) AND
 *   permeable/conductive medium tags (`solid = 0, mat = 7` Gold wire or `mat = 5`
 *   spark-plug filament inside an electro-thermal field)!
 * ---------------------------------------------------------------------------- */
static inline void cpde_load_apron6_sdf(
    const uint32_t* dir,
    const uint32_t* headers,
    const float*    src_f,
    const uint8_t*  mat_pool,
    const uint8_t*  sdf_pool,
    int             bdim,
    int             n_ch,
    int             wall_mode,
    int             bx,
    int             by,
    int             bz,
    float           (*apron_u)[CPDE_APRON_VOX],
    uint8_t         apron_solid[CPDE_APRON_VOX],
    uint8_t         apron_mat[CPDE_APRON_VOX],
    float           apron_sdf[CPDE_APRON_VOX]
) {
    const int gvox = bdim * 4;
    for (int sz = 0; sz < 6; sz++) {
        int vz_raw = bz * 4 + sz - 1;
        for (int sy = 0; sy < 6; sy++) {
            int vy_raw = by * 4 + sy - 1;
            for (int sx = 0; sx < 6; sx++) {
                int vx_raw = bx * 4 + sx - 1;
                int aidx = cpde_apron_idx(sx, sy, sz);

                bool oob = (vx_raw < 0 || vx_raw >= gvox ||
                            vy_raw < 0 || vy_raw >= gvox ||
                            vz_raw < 0 || vz_raw >= gvox);
                if (oob && wall_mode != 0) {
                    uint8_t s = (wall_mode == 1) ? 1u : 0u;
                    apron_solid[aidx] = s;
                    apron_mat[aidx]   = s;
                    if (apron_sdf) apron_sdf[aidx] = s ? -1.0f : 1.0f;
                    for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                    continue;
                }

                int vx = (wall_mode == 0) ? cpde_wrap_coord(vx_raw, gvox) : vx_raw;
                int vy = (wall_mode == 0) ? cpde_wrap_coord(vy_raw, gvox) : vy_raw;
                int vz = (wall_mode == 0) ? cpde_wrap_coord(vz_raw, gvox) : vz_raw;

                int nbx = vx >> 2, nby = vy >> 2, nbz = vz >> 2;
                int lx  = vx & 3,  ly  = vy & 3,  lz  = vz & 3;
                int bit = cpde_local_bit(lx, ly, lz);
                int nbi = (nbz * bdim + nby) * bdim + nbx;
                uint32_t sl = dir[nbi];

                if (sl == 0u) {
                    apron_solid[aidx] = 0u;
                    apron_mat[aidx]   = 0u;
                    if (apron_sdf) apron_sdf[aidx] = 1.0f;
                    for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                } else if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    if ((pay & 0x3FFF0000u) == CPDE_SOLID_FOLD_TAG) {
                        apron_solid[aidx] = 1u;
                        apron_mat[aidx]   = (uint8_t)(pay & 0xFFu);
                        if (apron_sdf) apron_sdf[aidx] = -1.5f;
                        for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                    } else {
                        apron_solid[aidx] = 0u;
                        apron_mat[aidx]   = 0u;
                        if (apron_sdf) apron_sdf[aidx] = 1.5f;
                        float val0 = (float)(pay & 0xFFFFu) * (1.0f / 256.0f);
                        apron_u[0][aidx] = val0;
                        for (int c = 1; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                    }
                } else {
                    uint32_t pid = sl & CPDE_PAYLOAD30;
                    const uint32_t* hdr8 = &headers[(size_t)pid * 8u];
                    uint8_t is_sol = cpde_hdr_bit(hdr8, 2, bit) ? 1u : 0u;
                    uint8_t sq = sdf_pool ? sdf_pool[(size_t)pid * 64u + (size_t)bit] : 0u;
                    apron_solid[aidx] = is_sol;
                    apron_mat[aidx]   = mat_pool[(size_t)pid * 64u + (size_t)bit];
                    if (apron_sdf) apron_sdf[aidx] = cpde_decode_sdf_vox(sq, is_sol);
                    if (is_sol) {
                        for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                    } else {
                        size_t base = (size_t)pid * (size_t)n_ch * 64u + (size_t)bit;
                        for (int c = 0; c < n_ch; c++) {
                            apron_u[c][aidx] = src_f[base + (size_t)c * 64u];
                        }
                    }
                }
            }
        }
    }
}

static inline void cpde_load_apron6(
    const uint32_t* dir,
    const uint32_t* headers,
    const float*    src_f,
    const uint8_t*  mat_pool,
    int             bdim,
    int             n_ch,
    int             wall_mode,
    int             bx,
    int             by,
    int             bz,
    float           (*apron_u)[CPDE_APRON_VOX],
    uint8_t         apron_solid[CPDE_APRON_VOX],
    uint8_t         apron_mat[CPDE_APRON_VOX]
) {
    cpde_load_apron6_sdf(dir, headers, src_f, mat_pool, NULL, bdim, n_ch, wall_mode,
                         bx, by, bz, apron_u, apron_solid, apron_mat, NULL);
}

/* ----------------------------------------------------------------------------
 * Cut-Cell Stencil Helper Macros / Inline Primitives Used by `defpde` C99 Codegen
 * ---------------------------------------------------------------------------- */

/* 6-face cut-cell conservative Laplacian: `0.0` flux across any solid neighbor! */
static inline float cpde_op_laplacian6(
    const float u_ap[CPDE_APRON_VOX],
    const uint8_t sol_ap[CPDE_APRON_VOX],
    int sx, int sy, int sz, float inv_h2
) {
    int ic = cpde_apron_idx(sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    float uc = u_ap[ic];
    int ixp = cpde_apron_idx(sx + 1, sy, sz), ixm = cpde_apron_idx(sx - 1, sy, sz);
    int iyp = cpde_apron_idx(sx, sy + 1, sz), iym = cpde_apron_idx(sx, sy - 1, sz);
    int izp = cpde_apron_idx(sx, sy, sz + 1), izm = cpde_apron_idx(sx, sy, sz - 1);
    float sum = 0.0f;
    if (!sol_ap[ixp]) sum += (u_ap[ixp] - uc);
    if (!sol_ap[ixm]) sum += (u_ap[ixm] - uc);
    if (!sol_ap[iyp]) sum += (u_ap[iyp] - uc);
    if (!sol_ap[iym]) sum += (u_ap[iym] - uc);
    if (!sol_ap[izp]) sum += (u_ap[izp] - uc);
    if (!sol_ap[izm]) sum += (u_ap[izm] - uc);
    return sum * inv_h2;
}

/* 19-point O(k^4)-isotropic cut-cell Laplacian (`min(b_a, b_b)` corner-leak-proof edge gates!) */
static inline float cpde_op_laplacian19(
    const float u_ap[CPDE_APRON_VOX],
    const uint8_t sol_ap[CPDE_APRON_VOX],
    int sx, int sy, int sz, float inv_h2
) {
    int ic = cpde_apron_idx(sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    float uc = u_ap[ic];
    int ixp = cpde_apron_idx(sx + 1, sy, sz), ixm = cpde_apron_idx(sx - 1, sy, sz);
    int iyp = cpde_apron_idx(sx, sy + 1, sz), iym = cpde_apron_idx(sx, sy - 1, sz);
    int izp = cpde_apron_idx(sx, sy, sz + 1), izm = cpde_apron_idx(sx, sy, sz - 1);

    int bxp = !sol_ap[ixp], bxm = !sol_ap[ixm];
    int byp = !sol_ap[iyp], bym = !sol_ap[iym];
    int bzp = !sol_ap[izp], bzm = !sol_ap[izm];

    float f_flux = 0.0f;
    if (bxp) f_flux += u_ap[ixp] - uc;
    if (bxm) f_flux += u_ap[ixm] - uc;
    if (byp) f_flux += u_ap[iyp] - uc;
    if (bym) f_flux += u_ap[iym] - uc;
    if (bzp) f_flux += u_ap[izp] - uc;
    if (bzm) f_flux += u_ap[izm] - uc;

    float e_flux = 0.0f;
    #define CPDE_EDGE_ADD(ga, gb, dx, dy, dz) \
        do { \
            int ie = cpde_apron_idx(sx + (dx), sy + (dy), sz + (dz)); \
            if ((ga) && (gb) && !sol_ap[ie]) e_flux += (u_ap[ie] - uc); \
        } while (0)
    CPDE_EDGE_ADD(bxp, byp,  1,  1,  0);
    CPDE_EDGE_ADD(bxp, bym,  1, -1,  0);
    CPDE_EDGE_ADD(bxm, byp, -1,  1,  0);
    CPDE_EDGE_ADD(bxm, bym, -1, -1,  0);
    CPDE_EDGE_ADD(bxp, bzp,  1,  0,  1);
    CPDE_EDGE_ADD(bxp, bzm,  1,  0, -1);
    CPDE_EDGE_ADD(bxm, bzp, -1,  0,  1);
    CPDE_EDGE_ADD(bxm, bzm, -1,  0, -1);
    CPDE_EDGE_ADD(byp, bzp,  0,  1,  1);
    CPDE_EDGE_ADD(byp, bzm,  0,  1, -1);
    CPDE_EDGE_ADD(bym, bzp,  0, -1,  1);
    CPDE_EDGE_ADD(bym, bzm,  0, -1, -1);
    #undef CPDE_EDGE_ADD

    return ((2.0f * f_flux + e_flux) * (1.0f / 6.0f)) * inv_h2;
}

/* Cut-cell zero-flux-wall gradient along X, Y, Z:
 * If neighbor `xp` is solid, substitutes `u_xp = u_c` (`dp/dn = 0` at wall!),
 * and divides by `2*h` (or `h` at one-sided boundary? Wait: using `(u_xp_eff - u_xm_eff) * 0.5 / h`
 * keeps momentum reflection smooth and zero-drift!). */
static inline float cpde_op_grad_x(const float u_ap[CPDE_APRON_VOX], const uint8_t sol_ap[CPDE_APRON_VOX],
                                   int sx, int sy, int sz, float inv_h) {
    int ic = cpde_apron_idx(sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    int ip = cpde_apron_idx(sx + 1, sy, sz), im = cpde_apron_idx(sx - 1, sy, sz);
    float up = sol_ap[ip] ? u_ap[ic] : u_ap[ip];
    float um = sol_ap[im] ? u_ap[ic] : u_ap[im];
    return (up - um) * 0.5f * inv_h;
}

static inline float cpde_op_grad_y(const float u_ap[CPDE_APRON_VOX], const uint8_t sol_ap[CPDE_APRON_VOX],
                                   int sx, int sy, int sz, float inv_h) {
    int ic = cpde_apron_idx(sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    int ip = cpde_apron_idx(sx, sy + 1, sz), im = cpde_apron_idx(sx, sy - 1, sz);
    float up = sol_ap[ip] ? u_ap[ic] : u_ap[ip];
    float um = sol_ap[im] ? u_ap[ic] : u_ap[im];
    return (up - um) * 0.5f * inv_h;
}

static inline float cpde_op_grad_z(const float u_ap[CPDE_APRON_VOX], const uint8_t sol_ap[CPDE_APRON_VOX],
                                   int sx, int sy, int sz, float inv_h) {
    int ic = cpde_apron_idx(sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    int ip = cpde_apron_idx(sx, sy, sz + 1), im = cpde_apron_idx(sx, sy, sz - 1);
    float up = sol_ap[ip] ? u_ap[ic] : u_ap[ip];
    float um = sol_ap[im] ? u_ap[ic] : u_ap[im];
    return (up - um) * 0.5f * inv_h;
}

/* Upwind convective derivative `v . grad(q)` inside the `6x6x6` cut-cell apron */
static inline float cpde_op_advect(
    const float q_ap[CPDE_APRON_VOX],
    const uint8_t sol_ap[CPDE_APRON_VOX],
    int sx, int sy, int sz,
    float vx, float vy, float vz, float inv_h
) {
    int ic = cpde_apron_idx(sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    float qc = q_ap[ic];
    int ixp = cpde_apron_idx(sx + 1, sy, sz), ixm = cpde_apron_idx(sx - 1, sy, sz);
    int iyp = cpde_apron_idx(sx, sy + 1, sz), iym = cpde_apron_idx(sx, sy - 1, sz);
    int izp = cpde_apron_idx(sx, sy, sz + 1), izm = cpde_apron_idx(sx, sy, sz - 1);
    float qxp = sol_ap[ixp] ? qc : q_ap[ixp], qxm = sol_ap[ixm] ? qc : q_ap[ixm];
    float qyp = sol_ap[iyp] ? qc : q_ap[iyp], qym = sol_ap[iym] ? qc : q_ap[iym];
    float qzp = sol_ap[izp] ? qc : q_ap[izp], qzm = sol_ap[izm] ? qc : q_ap[izm];
    float dx = (vx >= 0.0f) ? (qc - qxm) : (qxp - qc);
    float dy = (vy >= 0.0f) ? (qc - qym) : (qyp - qc);
    float dz = (vz >= 0.0f) ? (qc - qzm) : (qzp - qc);
    return (vx * dx + vy * dy + vz * dz) * inv_h;
}

/* Conservative FVM harmonic-mean variable-conductivity divergence `div( sigma * grad(phi) )` */
static inline float cpde_c_div_cond(
    const float phi_ap[CPDE_APRON_VOX],
    const float tmp_ap[CPDE_APRON_VOX],
    const uint8_t sol_ap[CPDE_APRON_VOX],
    const uint8_t mat_ap[CPDE_APRON_VOX],
    int sx, int sy, int sz, float inv_h2
) {
    int ic = cpde_apron_idx(sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    float sig_c = cpde_mat_sigma((int)mat_ap[ic], tmp_ap[ic]);
    if (sig_c <= 1e-7f) return 0.0f;
    float pc = phi_ap[ic];
    const int nb6[6] = {
        cpde_apron_idx(sx + 1, sy, sz), cpde_apron_idx(sx - 1, sy, sz),
        cpde_apron_idx(sx, sy + 1, sz), cpde_apron_idx(sx, sy - 1, sz),
        cpde_apron_idx(sx, sy, sz + 1), cpde_apron_idx(sx, sy, sz - 1)
    };
    float flux = 0.0f;
    for (int d = 0; d < 6; d++) {
        int inb = nb6[d];
        if (sol_ap[inb]) continue;
        float sig_n = cpde_mat_sigma((int)mat_ap[inb], tmp_ap[inb]);
        if (sig_n <= 1e-7f) continue;
        float sig_f = (2.0f * sig_c * sig_n) / (sig_c + sig_n);
        flux += sig_f * (phi_ap[inb] - pc);
    }
    return flux * inv_h2;
}

/* Face-consistent FVM Joule heating power `J . E = (1/sigma_c) * |J_avg|^2 ~ 0.5 * sum_f sigma_f (dphi/h)^2` */
static inline float cpde_c_joule_heat(
    const float phi_ap[CPDE_APRON_VOX],
    const float tmp_ap[CPDE_APRON_VOX],
    const uint8_t sol_ap[CPDE_APRON_VOX],
    const uint8_t mat_ap[CPDE_APRON_VOX],
    int sx, int sy, int sz, float inv_h2
) {
    int ic = cpde_apron_idx(sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    /* Keep fixed-voltage ideal battery terminals cool; heat resistive wires & filaments! */
    if (mat_ap[ic] == 20u || mat_ap[ic] == 21u) return 0.0f;
    float sig_c = cpde_mat_sigma((int)mat_ap[ic], tmp_ap[ic]);
    if (sig_c <= 1e-7f) return 0.0f;
    float pc = phi_ap[ic];
    const int nb6[6] = {
        cpde_apron_idx(sx + 1, sy, sz), cpde_apron_idx(sx - 1, sy, sz),
        cpde_apron_idx(sx, sy + 1, sz), cpde_apron_idx(sx, sy - 1, sz),
        cpde_apron_idx(sx, sy, sz + 1), cpde_apron_idx(sx, sy, sz - 1)
    };
    float power = 0.0f;
    for (int d = 0; d < 6; d++) {
        int inb = nb6[d];
        if (sol_ap[inb]) continue;
        float sig_n = cpde_mat_sigma((int)mat_ap[inb], tmp_ap[inb]);
        if (sig_n <= 1e-7f) continue;
        float sig_f = (2.0f * sig_c * sig_n) / (sig_c + sig_n);
        float dp = phi_ap[inb] - pc;
        /* Current density across face is J_f = sig_f * dp / h; local power density (J_f^2 / sig_c) * 0.5!
         * Notice: when current I flows from thick Gold (sig=1.0) into thin Filament (sig=0.18),
         * `J_f^2 / sig_c` heats the resistive Filament `5.5x` hotter than the Gold lead (`I^2 * R`!!)! */
        float j_f = sig_f * dp;
        power += 0.5f * (j_f * j_f) / sig_c;
    }
    return power * inv_h2;
}

/* ----------------------------------------------------------------------------
 * Sparse Cut-Cell Variable-Coefficient Poisson / Elliptic Relaxation Sweep!
 *
 * Solves `-div( sigma_eff * grad(phi) ) = rhs` (or uniform `-laplacian(phi) = rhs`
 * when `use_mat_sigma == 0`) across all active `4x4x4` bricks:
 *   - Impermeable `solid` voxels act as zero-flux Neumann insulator boundaries (`0.0` leak!).
 *   - Fixed-potential Dirichlet electrode voxels (`dirichlet_mask` or `mat == 20` `+V`
 *     and `mat == 21` `0 V` ground!) hold their prescribed potential `phi` unchanged!
 *   - Out-of-place Jacobi relaxation (`phi_ch` read from `src_f` -> written to `dst_f`,
 *     preserving all other channels `c != phi_ch` untouched) so it is 100% order-independent!
 * ---------------------------------------------------------------------------- */
static inline double cpde_poisson_jacobi_sweep(
    const uint32_t* dir,
    const uint32_t* headers,
    const float*    src_f,
    float*          dst_f,
    const uint8_t*  mat_pool,
    int             bdim,
    int             n_ch,
    int             wall_mode,
    const int*      active_bricks,
    int             n_active,
    int             phi_ch,
    int             rhs_ch,        /* -1 if RHS == 0 (pure Laplace / Ohm steady voltage!) */
    int             temp_ch,       /* channel index for temperature if `use_mat_sigma != 0`, else -1 */
    int             use_mat_sigma, /* 0 = uniform conductivity 1.0; 1 = harmonic face mean of `cpde_mat_sigma` */
    float           cell_h,
    float           omega          /* Damped Jacobi relaxation factor (e.g. `0.85f`) */
) {
    float apron_u_stk[CPDE_STACK_CH][CPDE_APRON_VOX];
    float (*apron_u)[CPDE_APRON_VOX] = (n_ch <= CPDE_STACK_CH)
        ? apron_u_stk
        : (float (*)[CPDE_APRON_VOX])malloc((size_t)n_ch * CPDE_APRON_VOX * sizeof(float));
    if (!apron_u) return 0.0;
    uint8_t apron_sol[CPDE_APRON_VOX];
    uint8_t apron_mat[CPDE_APRON_VOX];
    const float h2 = cell_h * cell_h;
    double max_delta = 0.0;
    const int bd2 = bdim * bdim;

    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;

        int bz = bi / bd2;
        int rem = bi - bz * bd2;
        int by = rem / bdim;
        int bx = rem - by * bdim;

        cpde_load_apron6(dir, headers, src_f, mat_pool, bdim, n_ch, wall_mode,
                         bx, by, bz, apron_u, apron_sol, apron_mat);

        size_t slot_base = (size_t)pid * (size_t)n_ch * 64u;
        /* Copy non-phi channels verbatim */
        for (int c = 0; c < n_ch; c++) {
            if (c == phi_ch) continue;
            memcpy(&dst_f[slot_base + (size_t)c * 64u],
                   &src_f[slot_base + (size_t)c * 64u],
                   64u * sizeof(float));
        }

        float* out_phi = &dst_f[slot_base + (size_t)phi_ch * 64u];
        for (int lz = 0; lz < 4; lz++) {
            int sz = lz + 1;
            for (int ly = 0; ly < 4; ly++) {
                int sy = ly + 1;
                for (int lx = 0; lx < 4; lx++) {
                    int sx = lx + 1;
                    int bit = cpde_local_bit(lx, ly, lz);
                    int ic = cpde_apron_idx(sx, sy, sz);

                    if (apron_sol[ic]) {
                        out_phi[bit] = 0.0f;
                        continue;
                    }
                    uint8_t m_me = apron_mat[ic];
                    /* `mat 20` / `mat 21` are Dirichlet fixed-voltage anode/cathode terminals! */
                    if (m_me == 20u || m_me == 21u) {
                        out_phi[bit] = apron_u[phi_ch][ic];
                        continue;
                    }

                    float t_me = (temp_ch >= 0) ? apron_u[temp_ch][ic] : 295.0f;
                    float sig_me = use_mat_sigma
                        ? ((m_me == 20u || m_me == 21u) ? 1.0f : cpde_mat_sigma((int)m_me, t_me))
                        : 1.0f;
                    if (use_mat_sigma && sig_me <= 1e-7f) {
                        out_phi[bit] = 0.0f;
                        continue;
                    }

                    const int nb6[6] = {
                        cpde_apron_idx(sx + 1, sy, sz), cpde_apron_idx(sx - 1, sy, sz),
                        cpde_apron_idx(sx, sy + 1, sz), cpde_apron_idx(sx, sy - 1, sz),
                        cpde_apron_idx(sx, sy, sz + 1), cpde_apron_idx(sx, sy, sz - 1)
                    };
                    float w_sum = 0.0f;
                    float p_sum = 0.0f;
                    for (int d = 0; d < 6; d++) {
                        int inb = nb6[d];
                        if (apron_sol[inb]) continue;
                        float w_f = 1.0f;
                        if (use_mat_sigma) {
                            uint8_t m_nb = apron_mat[inb];
                            float t_nb = (temp_ch >= 0) ? apron_u[temp_ch][inb] : 295.0f;
                            float sig_nb = (m_nb == 20u || m_nb == 21u)
                                ? 1.0f
                                : cpde_mat_sigma((int)m_nb, t_nb);
                            if (sig_nb <= 1e-7f) continue;
                            /* Exact FVM harmonic mean across material interfaces! */
                            w_f = (2.0f * sig_me * sig_nb) / (sig_me + sig_nb);
                        }
                        w_sum += w_f;
                        p_sum += w_f * apron_u[phi_ch][inb];
                    }

                    float rhs_v = (rhs_ch >= 0) ? apron_u[rhs_ch][ic] : 0.0f;
                    float p_old = apron_u[phi_ch][ic];
                    float p_new = p_old;
                    if (w_sum > 1e-8f) {
                        float p_gs = (p_sum + h2 * rhs_v) / w_sum;
                        p_new = (1.0f - omega) * p_old + omega * p_gs;
                    }
                    double dlt = fabs((double)(p_new - p_old));
                    if (dlt > max_delta) max_delta = dlt;
                    out_phi[bit] = p_new;
                }
            }
        }
    }
    if (apron_u != apron_u_stk) free(apron_u);
    return max_delta;
}

/* ============================================================================
 * FREAKY-OUTTY UPGRADE A: IEEE-754 HALF-PRECISION (`pack2x16float`) CODEC
 * & `6x6x6` `f16` APRON LOADER (`50%` VRAM & RAM BANDWIDTH!)
 * ============================================================================ */

static inline void cpde_pack_f32_buf_to_f16(
    const float* src_f, uint32_t* dst_h, int pool_cap, int n_ch
) {
    const int n_pairs = (n_ch + 1) >> 1;
    for (int pid = 0; pid < pool_cap; pid++) {
        size_t f_base = (size_t)pid * (size_t)n_ch * 64u;
        size_t h_base = (size_t)pid * (size_t)n_pairs * 64u;
        for (int pr = 0; pr < n_pairs; pr++) {
            int c0 = pr * 2, c1 = c0 + 1;
            for (int bit = 0; bit < 64; bit++) {
                float v0 = src_f[f_base + (size_t)c0 * 64u + (size_t)bit];
                float v1 = (c1 < n_ch) ? src_f[f_base + (size_t)c1 * 64u + (size_t)bit] : 0.0f;
                dst_h[h_base + (size_t)pr * 64u + (size_t)bit] = cinterop_pack2x16(v0, v1);
            }
        }
    }
}

static inline void cpde_unpack_f16_buf_to_f32(
    const uint32_t* src_h, float* dst_f, int pool_cap, int n_ch
) {
    const int n_pairs = (n_ch + 1) >> 1;
    for (int pid = 0; pid < pool_cap; pid++) {
        size_t f_base = (size_t)pid * (size_t)n_ch * 64u;
        size_t h_base = (size_t)pid * (size_t)n_pairs * 64u;
        for (int pr = 0; pr < n_pairs; pr++) {
            int c0 = pr * 2, c1 = c0 + 1;
            for (int bit = 0; bit < 64; bit++) {
                float v0, v1;
                cinterop_unpack2x16(src_h[h_base + (size_t)pr * 64u + (size_t)bit], &v0, &v1);
                dst_f[f_base + (size_t)c0 * 64u + (size_t)bit] = v0;
                if (c1 < n_ch) dst_f[f_base + (size_t)c1 * 64u + (size_t)bit] = v1;
            }
        }
    }
}

static inline void cpde_load_apron6_f16(
    const uint32_t* dir,
    const uint32_t* headers,
    const uint32_t* src_h,
    const uint8_t*  mat_pool,
    int             bdim,
    int             n_ch,
    int             wall_mode,
    int             bx,
    int             by,
    int             bz,
    float           (*apron_u)[CPDE_APRON_VOX],
    uint8_t         apron_solid[CPDE_APRON_VOX],
    uint8_t         apron_mat[CPDE_APRON_VOX]
) {
    const int gvox = bdim * 4;
    const int n_pairs = (n_ch + 1) >> 1;
    for (int sz = 0; sz < 6; sz++) {
        int vz_raw = bz * 4 + sz - 1;
        for (int sy = 0; sy < 6; sy++) {
            int vy_raw = by * 4 + sy - 1;
            for (int sx = 0; sx < 6; sx++) {
                int vx_raw = bx * 4 + sx - 1;
                int aidx = cpde_apron_idx(sx, sy, sz);
                bool oob = (vx_raw < 0 || vx_raw >= gvox ||
                            vy_raw < 0 || vy_raw >= gvox ||
                            vz_raw < 0 || vz_raw >= gvox);
                if (oob && wall_mode != 0) {
                    apron_solid[aidx] = (wall_mode == 1) ? 1u : 0u;
                    apron_mat[aidx]   = (wall_mode == 1) ? 1u : 0u;
                    for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                    continue;
                }
                int vx = (wall_mode == 0) ? cpde_wrap_coord(vx_raw, gvox) : vx_raw;
                int vy = (wall_mode == 0) ? cpde_wrap_coord(vy_raw, gvox) : vy_raw;
                int vz = (wall_mode == 0) ? cpde_wrap_coord(vz_raw, gvox) : vz_raw;
                int nbx = vx >> 2, nby = vy >> 2, nbz = vz >> 2;
                int lx  = vx & 3,  ly  = vy & 3,  lz  = vz & 3;
                int bit = cpde_local_bit(lx, ly, lz);
                uint32_t sl = dir[(nbz * bdim + nby) * bdim + nbx];
                if (sl == 0u) {
                    apron_solid[aidx] = 0u; apron_mat[aidx] = 0u;
                    for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                } else if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    if ((pay & 0x3FFF0000u) == CPDE_SOLID_FOLD_TAG) {
                        apron_solid[aidx] = 1u;
                        apron_mat[aidx]   = (uint8_t)(pay & 0xFFu);
                        for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                    } else {
                        apron_solid[aidx] = 0u; apron_mat[aidx] = 0u;
                        apron_u[0][aidx] = (float)(pay & 0xFFFFu) * (1.0f / 256.0f);
                        for (int c = 1; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                    }
                } else {
                    uint32_t pid = sl & CPDE_PAYLOAD30;
                    bool is_sol = cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit);
                    apron_solid[aidx] = is_sol ? 1u : 0u;
                    apron_mat[aidx]   = mat_pool[(size_t)pid * 64u + (size_t)bit];
                    if (is_sol) {
                        for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                    } else {
                        size_t h_base = (size_t)pid * (size_t)n_pairs * 64u + (size_t)bit;
                        for (int pr = 0; pr < n_pairs; pr++) {
                            float v0, v1;
                            cinterop_unpack2x16(src_h[h_base + (size_t)pr * 64u], &v0, &v1);
                            apron_u[pr * 2][aidx] = v0;
                            if (pr * 2 + 1 < n_ch) apron_u[pr * 2 + 1][aidx] = v1;
                        }
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * FREAKY-OUTTY UPGRADE B: 2-LEVEL SPARSE BRICK-AVERAGE MULTIGRID V-CYCLE
 * & CHORIN-TEMAM HELMHOLTZ-HODGE INCOMPRESSIBLE VELOCITY PROJECTION!
 * ============================================================================ */

static inline void cpde_poisson_coarse_correct_c(
    const uint32_t* dir,
    const uint32_t* headers,
    float*          phi_buf, /* In-place coarse correction on active `src_f` */
    const uint8_t*  mat_pool,
    int             bdim,
    int             n_ch,
    int             wall_mode,
    const int*      active_bricks,
    int             n_active,
    int             phi_ch,
    int             rhs_ch,
    int             temp_ch,
    int             use_mat_sigma,
    float           cell_h,
    int             coarse_sweeps
) {
    const int nb = bdim * bdim * bdim;
    const int bd2 = bdim * bdim;
    const float inv_h2 = 1.0f / (cell_h * cell_h);
    const float h_coarse2 = (4.0f * cell_h) * (4.0f * cell_h);

    float* c_rhs  = (float*)calloc((size_t)nb, sizeof(float));
    float* c_sig  = (float*)calloc((size_t)nb, sizeof(float));
    float* c_err  = (float*)calloc((size_t)nb, sizeof(float));
    uint8_t* c_dir = (uint8_t*)calloc((size_t)nb, sizeof(uint8_t)); /* 1 = active open, 2 = pinned Dirichlet */
    if (!c_rhs || !c_sig || !c_err || !c_dir) {
        free(c_rhs); free(c_sig); free(c_err); free(c_dir);
        return;
    }

    float apron_u_stk[CPDE_STACK_CH][CPDE_APRON_VOX];
    float (*apron_u)[CPDE_APRON_VOX] = (n_ch <= CPDE_STACK_CH)
        ? apron_u_stk
        : (float (*)[CPDE_APRON_VOX])malloc((size_t)n_ch * CPDE_APRON_VOX * sizeof(float));
    if (!apron_u) {
        free(c_rhs); free(c_sig); free(c_err); free(c_dir);
        return;
    }
    uint8_t apron_sol[CPDE_APRON_VOX];
    uint8_t apron_mat[CPDE_APRON_VOX];

    /* 1. Restrict fine open-cell residual `r = rhs + div(sigma * grad(phi))` onto `bdim^3` brick grid */
    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        int bz = bi / bd2, rem = bi - bz * bd2;
        int by = rem / bdim, bx = rem - by * bdim;

        cpde_load_apron6(dir, headers, phi_buf, mat_pool, bdim, n_ch, wall_mode,
                         bx, by, bz, apron_u, apron_sol, apron_mat);

        double r_sum = 0.0, s_sum = 0.0;
        int open_cnt = 0;
        bool has_pin = false;

        for (int lz = 0; lz < 4; lz++) {
            int sz = lz + 1;
            for (int ly = 0; ly < 4; ly++) {
                int sy = ly + 1;
                for (int lx = 0; lx < 4; lx++) {
                    int sx = lx + 1;
                    int ic = cpde_apron_idx(sx, sy, sz);
                    if (apron_sol[ic]) continue;
                    uint8_t m_me = apron_mat[ic];
                    if (m_me == 20u || m_me == 21u) { has_pin = true; continue; }

                    float t_me = (temp_ch >= 0) ? apron_u[temp_ch][ic] : 295.0f;
                    float sig_me = use_mat_sigma ? cpde_mat_sigma((int)m_me, t_me) : 1.0f;
                    if (use_mat_sigma && sig_me <= 1e-7f) continue;

                    const int nb6[6] = {
                        cpde_apron_idx(sx + 1, sy, sz), cpde_apron_idx(sx - 1, sy, sz),
                        cpde_apron_idx(sx, sy + 1, sz), cpde_apron_idx(sx, sy - 1, sz),
                        cpde_apron_idx(sx, sy, sz + 1), cpde_apron_idx(sx, sy, sz - 1)
                    };
                    float lap = 0.0f;
                    for (int d = 0; d < 6; d++) {
                        int inb = nb6[d];
                        if (apron_sol[inb]) continue;
                        float wf = 1.0f;
                        if (use_mat_sigma) {
                            uint8_t m_nb = apron_mat[inb];
                            float t_nb = (temp_ch >= 0) ? apron_u[temp_ch][inb] : 295.0f;
                            float sig_nb = cpde_mat_sigma((int)m_nb, t_nb);
                            if (sig_nb <= 1e-7f) continue;
                            wf = (2.0f * sig_me * sig_nb) / (sig_me + sig_nb);
                        }
                        lap += wf * (apron_u[phi_ch][inb] - apron_u[phi_ch][ic]);
                    }
                    float rhs_v = (rhs_ch >= 0) ? apron_u[rhs_ch][ic] : 0.0f;
                    r_sum += (double)(rhs_v + lap * inv_h2);
                    s_sum += (double)sig_me;
                    open_cnt++;
                }
            }
        }
        if (has_pin) {
            c_dir[bi] = 2u;
            c_sig[bi] = 1.0f;
            c_rhs[bi] = 0.0f;
        } else if (open_cnt > 0) {
            c_dir[bi] = 1u;
            c_rhs[bi] = (float)(r_sum / (double)open_cnt);
            c_sig[bi] = (float)(s_sum / (double)open_cnt);
        }
    }

    /* 2. Solve `-div_H( c_sig * grad_H(c_err) ) = c_rhs` on `bdim^3` via SOR! */
    const int sweeps = (coarse_sweeps > 1) ? coarse_sweeps : 24;
    for (int sw = 0; sw < sweeps; sw++) {
        for (int bz = 0; bz < bdim; bz++) {
            for (int by = 0; by < bdim; by++) {
                for (int bx = 0; bx < bdim; bx++) {
                    int bi = (bz * bdim + by) * bdim + bx;
                    if (c_dir[bi] != 1u) continue;
                    float sm = c_sig[bi];
                    if (sm <= 1e-7f) continue;

                    const int dx6[6] = {1, -1, 0, 0, 0, 0};
                    const int dy6[6] = {0, 0, 1, -1, 0, 0};
                    const int dz6[6] = {0, 0, 0, 0, 1, -1};
                    float wsum = 0.0f, esum = 0.0f;
                    for (int d = 0; d < 6; d++) {
                        int nx = bx + dx6[d], ny = by + dy6[d], nz = bz + dz6[d];
                        bool oob = (nx < 0 || nx >= bdim || ny < 0 || ny >= bdim || nz < 0 || nz >= bdim);
                        if (oob) {
                            if (wall_mode == 0) {
                                nx = cpde_wrap_coord(nx, bdim);
                                ny = cpde_wrap_coord(ny, bdim);
                                nz = cpde_wrap_coord(nz, bdim);
                            } else if (wall_mode == 2) {
                                /* Open vacuum Dirichlet 0 boundary! */
                                wsum += sm;
                                continue;
                            } else {
                                continue; /* Closed Neumann box */
                            }
                        }
                        int nbi = (nz * bdim + ny) * bdim + nx;
                        if (c_dir[nbi] == 0u) {
                            /* Unallocated `dir[nbi] == 0` bricks supply `apron_sol=0, phi=0` on the fine grid! */
                            if (dir[nbi] == 0u && !use_mat_sigma) wsum += sm;
                            continue;
                        }
                        float sn = c_sig[nbi];
                        if (sn <= 1e-7f) continue;
                        float wf = (2.0f * sm * sn) / (sm + sn);
                        wsum += wf;
                        esum += wf * c_err[nbi];
                    }
                    if (wsum > 1e-8f) {
                        float gs = (esum + h_coarse2 * c_rhs[bi]) / wsum;
                        c_err[bi] = 0.25f * c_err[bi] + 0.75f * gs;
                    }
                }
            }
        }
    }

    /* 3. Prolongate trilinear-smoothed coarse correction back onto fine open non-Dirichlet cells */
    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        if (c_dir[bi] != 1u) continue;
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        const uint32_t* hdr8 = &headers[(size_t)pid * 8u];
        float* fphi = &phi_buf[((size_t)pid * (size_t)n_ch + (size_t)phi_ch) * 64u];
        float corr = 0.85f * c_err[bi];
        for (int bit = 0; bit < 64; bit++) {
            if (cpde_hdr_bit(hdr8, 2, bit)) continue;
            uint8_t m = mat_pool[(size_t)pid * 64u + (size_t)bit];
            if (m == 20u || m == 21u) continue;
            if (use_mat_sigma && cpde_mat_sigma((int)m, 295.0f) <= 1e-7f) continue;
            fphi[bit] += corr;
        }
    }

    if (apron_u != apron_u_stk) free(apron_u);
    free(c_rhs); free(c_sig); free(c_err); free(c_dir);
}

/* Compute RHS `rhs_ch = -(1 / dt) * div_moving(vx, vy, vz)` and zero initial `p_ch` for Chorin projection */
static inline void cpde_vel_divergence_c(
    const uint32_t* dir,
    const uint32_t* headers,
    float*          buf_f,
    const uint8_t*  mat_pool,
    const uint8_t*  sdf_pool,
    const float*    wall_kin,
    int             n_wkin,
    int             bdim,
    int             n_ch,
    int             wall_mode,
    const int*      active_bricks,
    int             n_active,
    int             vx_ch, int vy_ch, int vz_ch,
    int             p_ch, int rhs_ch,
    float           cell_h, float dt
) {
    float apron_u_stk[CPDE_STACK_CH][CPDE_APRON_VOX];
    float (*apron_u)[CPDE_APRON_VOX] = (n_ch <= CPDE_STACK_CH)
        ? apron_u_stk
        : (float (*)[CPDE_APRON_VOX])malloc((size_t)n_ch * CPDE_APRON_VOX * sizeof(float));
    if (!apron_u) return;
    uint8_t apron_sol[CPDE_APRON_VOX];
    uint8_t apron_mat[CPDE_APRON_VOX];
    float apron_sdf[CPDE_APRON_VOX];
    const int bd2 = bdim * bdim;
    const float inv_h_dt = 1.0f / (cell_h * fmaxf(1e-6f, dt));

    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        int bz = bi / bd2, rem = bi - bz * bd2;
        int by = rem / bdim, bx = rem - by * bdim;

        cpde_load_apron6_sdf(dir, headers, buf_f, mat_pool, sdf_pool, bdim, n_ch, wall_mode,
                             bx, by, bz, apron_u, apron_sol, apron_mat, apron_sdf);

        float* out_p   = &buf_f[((size_t)pid * (size_t)n_ch + (size_t)p_ch) * 64u];
        float* out_rhs = &buf_f[((size_t)pid * (size_t)n_ch + (size_t)rhs_ch) * 64u];
        for (int lz = 0; lz < 4; lz++) {
            int sz = lz + 1;
            int gz = bz * 4 + lz;
            for (int ly = 0; ly < 4; ly++) {
                int sy = ly + 1;
                int gy = by * 4 + ly;
                for (int lx = 0; lx < 4; lx++) {
                    int sx = lx + 1;
                    int gx = bx * 4 + lx;
                    int bit = cpde_local_bit(lx, ly, lz);
                    int ic = cpde_apron_idx(sx, sy, sz);
                    out_p[bit] = 0.0f;
                    if (apron_sol[ic]) { out_rhs[bit] = 0.0f; continue; }

                    int ixp = cpde_apron_idx(sx + 1, sy, sz), ixm = cpde_apron_idx(sx - 1, sy, sz);
                    int iyp = cpde_apron_idx(sx, sy + 1, sz), iym = cpde_apron_idx(sx, sy - 1, sz);
                    int izp = cpde_apron_idx(sx, sy, sz + 1), izm = cpde_apron_idx(sx, sy, sz - 1);

                    float dc   = apron_sdf[ic];
                    float cinv = cpde_cut_cap_inv(0u, dc);
                    float fx = cpde_op_div_moving_axis_d(apron_u[vx_ch][ic], apron_u[vx_ch][ixp], apron_u[vx_ch][ixm],
                                                         apron_sol, apron_mat, apron_sdf, wall_kin, n_wkin,
                                                         6, sx, sy, sz, ic, ixp, ixm, 0, gx, gy, gz, cell_h);
                    float fy = cpde_op_div_moving_axis_d(apron_u[vy_ch][ic], apron_u[vy_ch][iyp], apron_u[vy_ch][iym],
                                                         apron_sol, apron_mat, apron_sdf, wall_kin, n_wkin,
                                                         6, sx, sy, sz, ic, iyp, iym, 1, gx, gy, gz, cell_h);
                    float fz = cpde_op_div_moving_axis_d(apron_u[vz_ch][ic], apron_u[vz_ch][izp], apron_u[vz_ch][izm],
                                                         apron_sol, apron_mat, apron_sdf, wall_kin, n_wkin,
                                                         6, sx, sy, sz, ic, izp, izm, 2, gx, gy, gz, cell_h);

                    out_rhs[bit] = -(fx + fy + fz) * (cinv * inv_h_dt);
                }
            }
        }
    }
    if (apron_u != apron_u_stk) free(apron_u);
}

/* Measure exact FVM cut-cell `max |div_moving(u)|` across all active open cells (`u . n = v_wall . n` on moving walls!) */
static inline double cpde_vel_max_divergence_c(
    const uint32_t* dir,
    const uint32_t* headers,
    const float*    buf_f,
    const uint8_t*  mat_pool,
    const uint8_t*  sdf_pool,
    const float*    wall_kin,
    int             n_wkin,
    int             bdim,
    int             n_ch,
    int             wall_mode,
    const int*      active_bricks,
    int             n_active,
    int             vx_ch, int vy_ch, int vz_ch,
    float           cell_h
) {
    float apron_u_stk[CPDE_STACK_CH][CPDE_APRON_VOX];
    float (*apron_u)[CPDE_APRON_VOX] = (n_ch <= CPDE_STACK_CH)
        ? apron_u_stk
        : (float (*)[CPDE_APRON_VOX])malloc((size_t)n_ch * CPDE_APRON_VOX * sizeof(float));
    if (!apron_u) return 0.0;
    uint8_t apron_sol[CPDE_APRON_VOX];
    uint8_t apron_mat[CPDE_APRON_VOX];
    float apron_sdf[CPDE_APRON_VOX];
    const int bd2 = bdim * bdim;
    const float inv_h = 1.0f / cell_h;
    double max_div = 0.0;

    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        int bz = bi / bd2, rem = bi - bz * bd2;
        int by = rem / bdim, bx = rem - by * bdim;
        cpde_load_apron6_sdf(dir, headers, buf_f, mat_pool, sdf_pool, bdim, n_ch, wall_mode,
                             bx, by, bz, apron_u, apron_sol, apron_mat, apron_sdf);
        for (int lz = 0; lz < 4; lz++) {
            int sz = lz + 1;
            int gz = bz * 4 + lz;
            for (int ly = 0; ly < 4; ly++) {
                int sy = ly + 1;
                int gy = by * 4 + ly;
                for (int lx = 0; lx < 4; lx++) {
                    int sx = lx + 1;
                    int gx = bx * 4 + lx;
                    int ic = cpde_apron_idx(sx, sy, sz);
                    if (apron_sol[ic]) continue;
                    int ixp = cpde_apron_idx(sx + 1, sy, sz), ixm = cpde_apron_idx(sx - 1, sy, sz);
                    int iyp = cpde_apron_idx(sx, sy + 1, sz), iym = cpde_apron_idx(sx, sy - 1, sz);
                    int izp = cpde_apron_idx(sx, sy, sz + 1), izm = cpde_apron_idx(sx, sy, sz - 1);
                    float cinv = cpde_cut_cap_inv(0u, apron_sdf[ic]);
                    float fx = cpde_op_div_moving_axis_d(apron_u[vx_ch][ic], apron_u[vx_ch][ixp], apron_u[vx_ch][ixm],
                                                         apron_sol, apron_mat, apron_sdf, wall_kin, n_wkin,
                                                         6, sx, sy, sz, ic, ixp, ixm, 0, gx, gy, gz, cell_h);
                    float fy = cpde_op_div_moving_axis_d(apron_u[vy_ch][ic], apron_u[vy_ch][iyp], apron_u[vy_ch][iym],
                                                         apron_sol, apron_mat, apron_sdf, wall_kin, n_wkin,
                                                         6, sx, sy, sz, ic, iyp, iym, 1, gx, gy, gz, cell_h);
                    float fz = cpde_op_div_moving_axis_d(apron_u[vz_ch][ic], apron_u[vz_ch][izp], apron_u[vz_ch][izm],
                                                         apron_sol, apron_mat, apron_sdf, wall_kin, n_wkin,
                                                         6, sx, sy, sz, ic, izp, izm, 2, gx, gy, gz, cell_h);
                    double dv = fabs((double)(fx + fy + fz) * (double)(cinv * inv_h));
                    if (dv > max_div) max_div = dv;
                }
            }
        }
    }
    if (apron_u != apron_u_stk) free(apron_u);
    return max_div;
}

static inline float cpde_vel_proj_axis(
    float u_old, const float p_ap[CPDE_APRON_VOX],
    const uint8_t sol_ap[CPDE_APRON_VOX], const uint8_t mat_ap[CPDE_APRON_VOX], const float sdf_ap[CPDE_APRON_VOX],
    const float* wall_kin, int n_wkin,
    int sx, int sy, int sz, int ic, int ip, int im,
    int axis, int gx, int gy, int gz, float cell_h, float dt_inv_h
) {
    float dc = sdf_ap[ic];
    float ap = cpde_cut_aperture(sol_ap[ic], dc, sol_ap[ip], sdf_ap[ip]);
    float am = cpde_cut_aperture(sol_ap[ic], dc, sol_ap[im], sdf_ap[im]);
    float asum = ap + am;
    if (asum <= 1.0e-6f) {
        if (!wall_kin || n_wkin <= 0) return 0.0f;
        float vp = cpde_wall_vel_face_apron(wall_kin, n_wkin, sol_ap, mat_ap, 6, sx, sy, sz, ip, axis,  0.5f, gx, gy, gz, cell_h);
        float vm = cpde_wall_vel_face_apron(wall_kin, n_wkin, sol_ap, mat_ap, 6, sx, sy, sz, im, axis, -0.5f, gx, gy, gz, cell_h);
        return 0.5f * (vp + vm);
    }
    return u_old - dt_inv_h * ((ap * (p_ap[ip] - p_ap[ic]) + am * (p_ap[ic] - p_ap[im])) / asum);
}

/* Subtract cut-cell consistent `dt * grad_cut(p_ch)` from `(vx_ch, vy_ch, vz_ch)` and return post-projection `max |div_moving u|` */
static inline double cpde_vel_subtract_grad_p_c(
    const uint32_t* dir,
    const uint32_t* headers,
    float*          buf_f,
    const uint8_t*  mat_pool,
    const uint8_t*  sdf_pool,
    const float*    wall_kin,
    int             n_wkin,
    int             bdim,
    int             n_ch,
    int             wall_mode,
    const int*      active_bricks,
    int             n_active,
    int             vx_ch, int vy_ch, int vz_ch, int p_ch,
    float           cell_h, float dt
) {
    float apron_u_stk[CPDE_STACK_CH][CPDE_APRON_VOX];
    float (*apron_u)[CPDE_APRON_VOX] = (n_ch <= CPDE_STACK_CH)
        ? apron_u_stk
        : (float (*)[CPDE_APRON_VOX])malloc((size_t)n_ch * CPDE_APRON_VOX * sizeof(float));
    if (!apron_u) return 0.0;
    uint8_t apron_sol[CPDE_APRON_VOX];
    uint8_t apron_mat[CPDE_APRON_VOX];
    float apron_sdf[CPDE_APRON_VOX];
    const int bd2 = bdim * bdim;
    const float dt_inv_h = dt / cell_h;

    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        int bz = bi / bd2, rem = bi - bz * bd2;
        int by = rem / bdim, bx = rem - by * bdim;

        cpde_load_apron6_sdf(dir, headers, buf_f, mat_pool, sdf_pool, bdim, n_ch, wall_mode,
                             bx, by, bz, apron_u, apron_sol, apron_mat, apron_sdf);

        float* ux = &buf_f[((size_t)pid * (size_t)n_ch + (size_t)vx_ch) * 64u];
        float* uy = &buf_f[((size_t)pid * (size_t)n_ch + (size_t)vy_ch) * 64u];
        float* uz = &buf_f[((size_t)pid * (size_t)n_ch + (size_t)vz_ch) * 64u];

        for (int lz = 0; lz < 4; lz++) {
            int sz = lz + 1;
            int gz = bz * 4 + lz;
            for (int ly = 0; ly < 4; ly++) {
                int sy = ly + 1;
                int gy = by * 4 + ly;
                for (int lx = 0; lx < 4; lx++) {
                    int sx = lx + 1;
                    int gx = bx * 4 + lx;
                    int bit = cpde_local_bit(lx, ly, lz);
                    int ic = cpde_apron_idx(sx, sy, sz);
                    if (apron_sol[ic]) { ux[bit] = 0.0f; uy[bit] = 0.0f; uz[bit] = 0.0f; continue; }
                    int ixp = cpde_apron_idx(sx + 1, sy, sz), ixm = cpde_apron_idx(sx - 1, sy, sz);
                    int iyp = cpde_apron_idx(sx, sy + 1, sz), iym = cpde_apron_idx(sx, sy - 1, sz);
                    int izp = cpde_apron_idx(sx, sy, sz + 1), izm = cpde_apron_idx(sx, sy, sz - 1);
                    ux[bit] = cpde_vel_proj_axis(apron_u[vx_ch][ic], apron_u[p_ch], apron_sol, apron_mat, apron_sdf, wall_kin, n_wkin, sx, sy, sz, ic, ixp, ixm, 0, gx, gy, gz, cell_h, dt_inv_h);
                    uy[bit] = cpde_vel_proj_axis(apron_u[vy_ch][ic], apron_u[p_ch], apron_sol, apron_mat, apron_sdf, wall_kin, n_wkin, sx, sy, sz, ic, iyp, iym, 1, gx, gy, gz, cell_h, dt_inv_h);
                    uz[bit] = cpde_vel_proj_axis(apron_u[vz_ch][ic], apron_u[p_ch], apron_sol, apron_mat, apron_sdf, wall_kin, n_wkin, sx, sy, sz, ic, izp, izm, 2, gx, gy, gz, cell_h, dt_inv_h);
                }
            }
        }
    }

    if (apron_u != apron_u_stk) free(apron_u);
    return cpde_vel_max_divergence_c(dir, headers, buf_f, mat_pool, sdf_pool, wall_kin, n_wkin, bdim, n_ch, wall_mode,
                                     active_bricks, n_active, vx_ch, vy_ch, vz_ch, cell_h);
}

/* ============================================================================
 * FREAKY-OUTTY UPGRADE C: 3D CUT-CELL RIGID-BODY PRESSURE FORCE & TORQUE
 * INTEGRATOR (`F = int P n dA`, `tau = int (r - r_com) x P n dA`) &
 * AUTOMATIC THIN-WALL BLEVE ROCK RUPTURE SCANNER!
 * ============================================================================ */

static inline bool cpde_is_voxel_solid_global(
    const uint32_t* dir, const uint32_t* headers, int bdim, int wall_mode, int vx, int vy, int vz
) {
    int gvox = bdim * 4;
    if (vx < 0 || vx >= gvox || vy < 0 || vy >= gvox || vz < 0 || vz >= gvox) {
        return (wall_mode == 1);
    }
    int bi = ((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2);
    uint32_t sl = dir[bi];
    if (sl == 0u) return false;
    if ((sl & CPDE_FOLD_BIT) != 0u) {
        return (((sl & CPDE_PAYLOAD30) & 0x3FFF0000u) == CPDE_SOLID_FOLD_TAG);
    }
    uint32_t pid = sl & CPDE_PAYLOAD30;
    int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
    return cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit);
}

static inline float cpde_eval_pressure_cell(
    const float* src_f, int n_ch, uint32_t pid, int bit,
    int p_or_rho_ch, int temp_ch, float r_gas
) {
    float v0 = src_f[((size_t)pid * (size_t)n_ch + (size_t)p_or_rho_ch) * 64u + (size_t)bit];
    if (temp_ch >= 0 && r_gas > 0.0f) {
        float tk = src_f[((size_t)pid * (size_t)n_ch + (size_t)temp_ch) * 64u + (size_t)bit];
        return v0 * r_gas * tk;
    }
    return v0;
}

static inline float cpde_eval_pressure_fold(
    const float* fold_pal, int n_ch, int pal_id, int p_or_rho_ch, int temp_ch, float r_gas
) {
    if (!fold_pal || n_ch <= 0) return 0.0f;
    size_t b = (size_t)(pal_id & 63) * (size_t)n_ch;
    float v0 = fold_pal[b + (size_t)p_or_rho_ch];
    if (temp_ch >= 0 && r_gas > 0.0f) {
        return v0 * r_gas * fold_pal[b + (size_t)temp_ch];
    }
    return v0;
}

/* Writes `out_wrench6 = [Fx, Fy, Fz, Tx, Ty, Tz]` integrated over all fluid->solid faces
 * inside `[x0..x1] x [y0..y1] x [z0..z1]` about center of mass `(com_x, com_y, com_z)`! */
static inline void cpde_integrate_wall_wrench_ex(
    const uint32_t* dir,
    const uint32_t* headers,
    const float*    src_f,
    const float*    fold_pal,
    const uint8_t*  sdf_pool,
    int             bdim,
    int             n_ch,
    int             wall_mode,
    int             p_or_rho_ch,
    int             temp_ch, /* -1 if `p_or_rho_ch` is direct pressure; >=0 for ideal gas `rho * R * T` */
    double          r_gas,
    double          cell_h,
    int             x0, int x1, int y0, int y1, int z0, int z1,
    double          com_x, double com_y, double com_z,
    double*         out_wrench6
) {
    double fx = 0.0, fy = 0.0, fz = 0.0;
    double tx = 0.0, ty = 0.0, tz = 0.0;
    const int gvox = bdim * 4;
    const double area = cell_h * cell_h;
    const int dx6[6] = {1, -1, 0, 0, 0, 0};
    const int dy6[6] = {0, 0, 1, -1, 0, 0};
    const int dz6[6] = {0, 0, 0, 0, 1, -1};

    int xa = (x0 < 0) ? 0 : x0, xb = (x1 >= gvox) ? (gvox - 1) : x1;
    int ya = (y0 < 0) ? 0 : y0, yb = (y1 >= gvox) ? (gvox - 1) : y1;
    int za = (z0 < 0) ? 0 : z0, zb = (z1 >= gvox) ? (gvox - 1) : z1;

    for (int vz = za; vz <= zb; vz++) {
        for (int vy = ya; vy <= yb; vy++) {
            for (int vx = xa; vx <= xb; vx++) {
                int bi = ((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2);
                uint32_t sl = dir[bi];
                if (sl == 0u) continue;
                double p_val = 0.0;
                float d_me   = 1.0f;
                if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    if ((pay & CPDE_FOLD_TAG_MASK) == CPDE_STATE_FOLD_TAG) {
                        p_val = (double)cpde_eval_pressure_fold(fold_pal, n_ch, (int)(pay & 0x3Fu), p_or_rho_ch, temp_ch, (float)r_gas);
                        d_me  = 1.5f;
                    } else {
                        continue;
                    }
                } else {
                    uint32_t pid = sl & CPDE_PAYLOAD30;
                    int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                    if (cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit)) continue; /* Skip solid cell itself */
                    p_val = (double)cpde_eval_pressure_cell(src_f, n_ch, pid, bit, p_or_rho_ch, temp_ch, (float)r_gas);
                    uint8_t sq = sdf_pool ? sdf_pool[(size_t)pid * 64u + (size_t)bit] : 0u;
                    d_me = cpde_decode_sdf_vox(sq, 0u);
                }
                if (fabs(p_val) <= 1e-12) continue;

                /* Gauss divergence over open cut-cell volume: blocked face fraction `(1 - alpha_d)` exerts `p * (1 - alpha_d) * area`
                 * onto the embedded solid boundary! Telescopes to exact `0.0` self-force in any closed curved/angled cavity! */
                for (int d = 0; d < 6; d++) {
                    int swx = vx + dx6[d], swy = vy + dy6[d], swz = vz + dz6[d];
                    if (swx < xa || swx > xb || swy < ya || swy > yb || swz < za || swz > zb) continue;
                    uint8_t n_sol = 0u;
                    float   n_dv  = 1.0f;
                    cpde_voxel_sol_sdf_global(dir, headers, sdf_pool, bdim, wall_mode, swx, swy, swz, &n_sol, &n_dv);
                    double blocked = 1.0 - (double)cpde_cut_aperture(0u, d_me, n_sol, n_dv);
                    if (blocked <= 1.0e-7) continue;

                    double fmag = p_val * area * blocked;
                    double dfx = fmag * (double)dx6[d];
                    double dfy = fmag * (double)dy6[d];
                    double dfz = fmag * (double)dz6[d];
                    double fcx = ((double)vx + 0.5 + 0.5 * (double)dx6[d]) * cell_h - com_x;
                    double fcy = ((double)vy + 0.5 + 0.5 * (double)dy6[d]) * cell_h - com_y;
                    double fcz = ((double)vz + 0.5 + 0.5 * (double)dz6[d]) * cell_h - com_z;

                    fx += dfx; fy += dfy; fz += dfz;
                    tx += (fcy * dfz - fcz * dfy);
                    ty += (fcz * dfx - fcx * dfz);
                    tz += (fcx * dfy - fcy * dfx);
                }
            }
        }
    }
    out_wrench6[0] = fx; out_wrench6[1] = fy; out_wrench6[2] = fz;
    out_wrench6[3] = tx; out_wrench6[4] = ty; out_wrench6[5] = tz;
}

static inline void cpde_integrate_wall_wrench_c(
    const uint32_t* dir, const uint32_t* headers, const float* src_f,
    int bdim, int n_ch, int wall_mode, int p_or_rho_ch, int temp_ch,
    double r_gas, double cell_h,
    int x0, int x1, int y0, int y1, int z0, int z1,
    double com_x, double com_y, double com_z, double* out_wrench6
) {
    cpde_integrate_wall_wrench_ex(dir, headers, src_f, NULL, NULL, bdim, n_ch, wall_mode, p_or_rho_ch, temp_ch,
                                  r_gas, cell_h, x0, x1, y0, y1, z0, z1, com_x, com_y, com_z, out_wrench6);
}

/* Scans solid wall voxels bordering pressurized cavities inside `[x0..x1]x[y0..y1]x[z0..z1]`.
 * Probes up to `max_thickness` voxels along the outward pressure normal to measure wall thickness `t_wall`,
 * computes hoop/bending stress `sigma_wall = P / t_wall`, and outputs up to `max_out` `(vx, vy, vz)` triples
 * of the highest-stressed wall voxels exceeding `tensile_limit` (so thin weak spots ALWAYS blow out first!). */
static inline int cpde_scan_thin_wall_ruptures_c(
    const uint32_t* dir,
    const uint32_t* headers,
    const float*    src_f,
    int             bdim,
    int             n_ch,
    int             wall_mode,
    int             p_or_rho_ch,
    int             temp_ch,
    double          r_gas,
    double          tensile_limit,
    int             max_thickness,
    int             x0, int x1, int y0, int y1, int z0, int z1,
    int*            out_xyz3,
    int             max_out
) {
    if (max_out <= 0) return 0;
    const int gvox = bdim * 4;
    const int mth = (max_thickness < 1) ? 1 : ((max_thickness > 16) ? 16 : max_thickness);
    const int dx6[6] = {1, -1, 0, 0, 0, 0};
    const int dy6[6] = {0, 0, 1, -1, 0, 0};
    const int dz6[6] = {0, 0, 0, 0, 1, -1};

    double* best_stress = (double*)calloc((size_t)max_out, sizeof(double));
    int n_found = 0;

    int xa = (x0 < 0) ? 0 : x0, xb = (x1 >= gvox) ? (gvox - 1) : x1;
    int ya = (y0 < 0) ? 0 : y0, yb = (y1 >= gvox) ? (gvox - 1) : y1;
    int za = (z0 < 0) ? 0 : z0, zb = (z1 >= gvox) ? (gvox - 1) : z1;

    for (int vz = za; vz <= zb; vz++) {
        for (int vy = ya; vy <= yb; vy++) {
            for (int vx = xa; vx <= xb; vx++) {
                int bi = ((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2);
                uint32_t sl = dir[bi];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                if (cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit)) continue;

                double p_val = (double)cpde_eval_pressure_cell(src_f, n_ch, pid, bit, p_or_rho_ch, temp_ch, (float)r_gas);
                if (p_val <= tensile_limit) continue;

                for (int d = 0; d < 6; d++) {
                    int wx = vx + dx6[d], wy = vy + dy6[d], wz = vz + dz6[d];
                    if (!cpde_is_voxel_solid_global(dir, headers, bdim, wall_mode, wx, wy, wz)) continue;

                    /* Count contiguous solid voxels along outward normal `(dx6[d], dy6[d], dz6[d])` */
                    int thick = 1;
                    while (thick <= mth) {
                        int px = vx + dx6[d] * (thick + 1);
                        int py = vy + dy6[d] * (thick + 1);
                        int pz = vz + dz6[d] * (thick + 1);
                        if (!cpde_is_voxel_solid_global(dir, headers, bdim, wall_mode, px, py, pz)) break;
                        thick++;
                    }
                    double stress = p_val / (double)thick;
                    if (stress <= tensile_limit) continue;

                    /* Deduplicate `(wx, wy, wz)` & insert sorted by highest stress! */
                    bool dup = false;
                    for (int k = 0; k < n_found; k++) {
                        if (out_xyz3[k * 3 + 0] == wx && out_xyz3[k * 3 + 1] == wy && out_xyz3[k * 3 + 2] == wz) {
                            if (stress > best_stress[k]) best_stress[k] = stress;
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;

                    if (n_found < max_out) {
                        int ins = n_found++;
                        best_stress[ins] = stress;
                        out_xyz3[ins * 3 + 0] = wx;
                        out_xyz3[ins * 3 + 1] = wy;
                        out_xyz3[ins * 3 + 2] = wz;
                    } else {
                        int min_i = 0;
                        for (int k = 1; k < max_out; k++) {
                            if (best_stress[k] < best_stress[min_i]) min_i = k;
                        }
                        if (stress > best_stress[min_i]) {
                            best_stress[min_i] = stress;
                            out_xyz3[min_i * 3 + 0] = wx;
                            out_xyz3[min_i * 3 + 1] = wy;
                            out_xyz3[min_i * 3 + 2] = wz;
                        }
                    }
                }
            }
        }
    }
    free(best_stress);
    return n_found;
}

/* ============================================================================
 * FREAKY-OUTTY v3 UPGRADES:
 *   1. Generalized `6x6x6` (`halo=1`) & `8x8x8` (`halo=2`) Apron Loaders +
 *      2nd-Order TVD `advect2`, 4th-Order `biharmonic` (`nabla^4`), and
 *      Programmable `256`-Material LUT Operators (`div_cond`, `div_thermal`, `joule_heat`).
 *   2. Unconditionally-Stable Implicit Stiff Helmholtz `(alpha - div(k grad)) u = rhs`
 *      2-Level Sparse Multigrid V-Cycle (`cpde_helmholtz_jacobi_sweep` + coarse SOR).
 *   3. LUT-Weighted Composite Laminate Wall Rupture & Moving-Wall Piston Injection!
 * ============================================================================ */

static inline void cpde_load_apron_conj(
    const uint32_t* dir, const uint32_t* headers, const float* src_f,
    const uint8_t* mat_pool, const uint8_t* sdf_pool,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    int bdim, int n_ch, int wall_mode, int bx, int by, int bz,
    int adim, int halo,
    float (*apron_u)[CPDE_APRON8_VOX],
    uint8_t apron_solid[CPDE_APRON8_VOX],
    uint8_t apron_mat[CPDE_APRON8_VOX],
    float apron_sdf[CPDE_APRON8_VOX]
) {
    const int gvox = bdim * 4;
    for (int sz = 0; sz < adim; sz++) {
        int vz_raw = bz * 4 + sz - halo;
        for (int sy = 0; sy < adim; sy++) {
            int vy_raw = by * 4 + sy - halo;
            for (int sx = 0; sx < adim; sx++) {
                int vx_raw = bx * 4 + sx - halo;
                int aidx = cpde_apron_idx_d(adim, sx, sy, sz);
                bool oob = (vx_raw < 0 || vx_raw >= gvox ||
                            vy_raw < 0 || vy_raw >= gvox ||
                            vz_raw < 0 || vz_raw >= gvox);
                if (oob && wall_mode != 0) {
                    uint8_t s = (wall_mode == 1) ? 1u : 0u;
                    apron_solid[aidx] = s;
                    apron_mat[aidx]   = s;
                    if (apron_sdf) apron_sdf[aidx] = s ? -1.0f : 1.0f;
                    for (int c = 0; c < n_ch; c++) {
                        apron_u[c][aidx] = (wall_mode == 1 && cpde_bits_has_ch(solid_mask, c) && solid_amb) ? solid_amb[c] : 0.0f;
                    }
                    continue;
                }
                int vx = (wall_mode == 0) ? cpde_wrap_coord(vx_raw, gvox) : vx_raw;
                int vy = (wall_mode == 0) ? cpde_wrap_coord(vy_raw, gvox) : vy_raw;
                int vz = (wall_mode == 0) ? cpde_wrap_coord(vz_raw, gvox) : vz_raw;
                int nbx = vx >> 2, nby = vy >> 2, nbz = vz >> 2;
                int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                uint32_t sl = dir[(nbz * bdim + nby) * bdim + nbx];
                if (sl == 0u) {
                    apron_solid[aidx] = 0u; apron_mat[aidx] = 0u;
                    if (apron_sdf) apron_sdf[aidx] = 1.0f;
                    for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                } else if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    uint32_t tag = pay & CPDE_FOLD_TAG_MASK;
                    if (tag == CPDE_SOLID_FOLD_TAG) {
                        apron_solid[aidx] = 1u;
                        apron_mat[aidx]   = (uint8_t)(pay & 0xFFu);
                        if (apron_sdf) apron_sdf[aidx] = -1.5f;
                        for (int c = 0; c < n_ch; c++) {
                            apron_u[c][aidx] = (cpde_bits_has_ch(solid_mask, c) && solid_amb) ? solid_amb[c] : 0.0f;
                        }
                    } else if (tag == CPDE_STATE_FOLD_TAG) {
                        apron_solid[aidx] = 0u; apron_mat[aidx] = 0u;
                        if (apron_sdf) apron_sdf[aidx] = 1.5f;
                        size_t pal_id = (size_t)(pay & 0x3Fu);
                        for (int c = 0; c < n_ch; c++) {
                            apron_u[c][aidx] = fold_pal ? fold_pal[pal_id * (size_t)n_ch + (size_t)c] : 0.0f;
                        }
                    } else {
                        apron_solid[aidx] = 0u; apron_mat[aidx] = 0u;
                        if (apron_sdf) apron_sdf[aidx] = 1.5f;
                        apron_u[0][aidx] = (float)(pay & 0xFFFFu) * (1.0f / 256.0f);
                        for (int c = 1; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                    }
                } else {
                    uint32_t pid = sl & CPDE_PAYLOAD30;
                    uint8_t is_sol = cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit) ? 1u : 0u;
                    uint8_t sq = sdf_pool ? sdf_pool[(size_t)pid * 64u + (size_t)bit] : 0u;
                    apron_solid[aidx] = is_sol;
                    apron_mat[aidx]   = mat_pool[(size_t)pid * 64u + (size_t)bit];
                    if (apron_sdf) apron_sdf[aidx] = cpde_decode_sdf_vox(sq, is_sol);
                    size_t base = (size_t)pid * (size_t)n_ch * 64u + (size_t)bit;
                    if (is_sol) {
                        for (int c = 0; c < n_ch; c++) {
                            apron_u[c][aidx] = cpde_bits_has_ch(solid_mask, c) ? src_f[base + (size_t)c * 64u] : 0.0f;
                        }
                    } else {
                        for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = src_f[base + (size_t)c * 64u];
                    }
                }
            }
        }
    }
}

static inline void cpde_load_apron_ex(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, const uint8_t* mat_pool,
    int bdim, int n_ch, int wall_mode, int bx, int by, int bz,
    int adim, int halo,
    float (*apron_u)[CPDE_APRON8_VOX],
    uint8_t apron_solid[CPDE_APRON8_VOX],
    uint8_t apron_mat[CPDE_APRON8_VOX]
) {
    cpde_load_apron_conj(dir, headers, src_f, mat_pool, NULL, NULL, NULL, 0,
                         bdim, n_ch, wall_mode, bx, by, bz, adim, halo,
                         apron_u, apron_solid, apron_mat, NULL);
}

static inline void cpde_load_apron_f16_conj(
    const uint32_t* dir, const uint32_t* headers, const uint32_t* src_h,
    const uint8_t* mat_pool, const uint8_t* sdf_pool,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    int bdim, int n_ch, int wall_mode, int bx, int by, int bz,
    int adim, int halo,
    float (*apron_u)[CPDE_APRON8_VOX],
    uint8_t apron_solid[CPDE_APRON8_VOX],
    uint8_t apron_mat[CPDE_APRON8_VOX],
    float apron_sdf[CPDE_APRON8_VOX]
) {
    const int gvox = bdim * 4;
    const int n_pairs = (n_ch + 1) >> 1;
    for (int sz = 0; sz < adim; sz++) {
        int vz_raw = bz * 4 + sz - halo;
        for (int sy = 0; sy < adim; sy++) {
            int vy_raw = by * 4 + sy - halo;
            for (int sx = 0; sx < adim; sx++) {
                int vx_raw = bx * 4 + sx - halo;
                int aidx = cpde_apron_idx_d(adim, sx, sy, sz);
                bool oob = (vx_raw < 0 || vx_raw >= gvox ||
                            vy_raw < 0 || vy_raw >= gvox ||
                            vz_raw < 0 || vz_raw >= gvox);
                if (oob && wall_mode != 0) {
                    uint8_t s = (wall_mode == 1) ? 1u : 0u;
                    apron_solid[aidx] = s;
                    apron_mat[aidx]   = s;
                    if (apron_sdf) apron_sdf[aidx] = s ? -1.0f : 1.0f;
                    for (int c = 0; c < n_ch; c++) {
                        apron_u[c][aidx] = (wall_mode == 1 && cpde_bits_has_ch(solid_mask, c) && solid_amb) ? solid_amb[c] : 0.0f;
                    }
                    continue;
                }
                int vx = (wall_mode == 0) ? cpde_wrap_coord(vx_raw, gvox) : vx_raw;
                int vy = (wall_mode == 0) ? cpde_wrap_coord(vy_raw, gvox) : vy_raw;
                int vz = (wall_mode == 0) ? cpde_wrap_coord(vz_raw, gvox) : vz_raw;
                int nbx = vx >> 2, nby = vy >> 2, nbz = vz >> 2;
                int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                uint32_t sl = dir[(nbz * bdim + nby) * bdim + nbx];
                if (sl == 0u) {
                    apron_solid[aidx] = 0u; apron_mat[aidx] = 0u;
                    if (apron_sdf) apron_sdf[aidx] = 1.0f;
                    for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                } else if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    uint32_t tag = pay & CPDE_FOLD_TAG_MASK;
                    if (tag == CPDE_SOLID_FOLD_TAG) {
                        apron_solid[aidx] = 1u;
                        apron_mat[aidx]   = (uint8_t)(pay & 0xFFu);
                        if (apron_sdf) apron_sdf[aidx] = -1.5f;
                        for (int c = 0; c < n_ch; c++) {
                            apron_u[c][aidx] = (cpde_bits_has_ch(solid_mask, c) && solid_amb) ? solid_amb[c] : 0.0f;
                        }
                    } else if (tag == CPDE_STATE_FOLD_TAG) {
                        apron_solid[aidx] = 0u; apron_mat[aidx] = 0u;
                        if (apron_sdf) apron_sdf[aidx] = 1.5f;
                        size_t pal_id = (size_t)(pay & 0x3Fu);
                        for (int c = 0; c < n_ch; c++) {
                            apron_u[c][aidx] = fold_pal ? fold_pal[pal_id * (size_t)n_ch + (size_t)c] : 0.0f;
                        }
                    } else {
                        apron_solid[aidx] = 0u; apron_mat[aidx] = 0u;
                        if (apron_sdf) apron_sdf[aidx] = 1.5f;
                        apron_u[0][aidx] = (float)(pay & 0xFFFFu) * (1.0f / 256.0f);
                        for (int c = 1; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                    }
                } else {
                    uint32_t pid = sl & CPDE_PAYLOAD30;
                    uint8_t is_sol = cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit) ? 1u : 0u;
                    uint8_t sq = sdf_pool ? sdf_pool[(size_t)pid * 64u + (size_t)bit] : 0u;
                    apron_solid[aidx] = is_sol;
                    apron_mat[aidx]   = mat_pool[(size_t)pid * 64u + (size_t)bit];
                    if (apron_sdf) apron_sdf[aidx] = cpde_decode_sdf_vox(sq, is_sol);
                    size_t h_base = (size_t)pid * (size_t)n_pairs * 64u + (size_t)bit;
                    if (is_sol && solid_mask == 0) {
                        for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                    } else {
                        for (int pr = 0; pr < n_pairs; pr++) {
                            float v0, v1;
                            cinterop_unpack2x16(src_h[h_base + (size_t)pr * 64u], &v0, &v1);
                            int c0 = pr * 2, c1 = c0 + 1;
                            apron_u[c0][aidx] = (!is_sol || cpde_bits_has_ch(solid_mask, c0)) ? v0 : 0.0f;
                            if (c1 < n_ch) apron_u[c1][aidx] = (!is_sol || cpde_bits_has_ch(solid_mask, c1)) ? v1 : 0.0f;
                        }
                    }
                }
            }
        }
    }
}

static inline void cpde_load_apron_f16_ex(
    const uint32_t* dir, const uint32_t* headers, const uint32_t* src_h, const uint8_t* mat_pool,
    int bdim, int n_ch, int wall_mode, int bx, int by, int bz,
    int adim, int halo,
    float (*apron_u)[CPDE_APRON8_VOX],
    uint8_t apron_solid[CPDE_APRON8_VOX],
    uint8_t apron_mat[CPDE_APRON8_VOX]
) {
    cpde_load_apron_f16_conj(dir, headers, src_h, mat_pool, NULL, NULL, NULL, 0,
                             bdim, n_ch, wall_mode, bx, by, bz, adim, halo,
                             apron_u, apron_solid, apron_mat, NULL);
}

static inline float cpde_op_laplacian6_d(
    const float* u_ap, const uint8_t* sol_ap, const float* sdf_ap,
    int adim, int sx, int sy, int sz, float inv_h2
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    float uc = u_ap[ic];
    float dc = sdf_ap ? sdf_ap[ic] : 1.0f;
    float cinv = sdf_ap ? cpde_cut_cap_inv(0u, dc) : 1.0f;
    int ixp = cpde_apron_idx_d(adim, sx + 1, sy, sz), ixm = cpde_apron_idx_d(adim, sx - 1, sy, sz);
    int iyp = cpde_apron_idx_d(adim, sx, sy + 1, sz), iym = cpde_apron_idx_d(adim, sx, sy - 1, sz);
    int izp = cpde_apron_idx_d(adim, sx, sy, sz + 1), izm = cpde_apron_idx_d(adim, sx, sy, sz - 1);
    float sum = 0.0f;
    if (!sol_ap[ixp]) sum += (sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[ixp]) : 1.0f) * (u_ap[ixp] - uc);
    if (!sol_ap[ixm]) sum += (sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[ixm]) : 1.0f) * (u_ap[ixm] - uc);
    if (!sol_ap[iyp]) sum += (sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[iyp]) : 1.0f) * (u_ap[iyp] - uc);
    if (!sol_ap[iym]) sum += (sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[iym]) : 1.0f) * (u_ap[iym] - uc);
    if (!sol_ap[izp]) sum += (sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[izp]) : 1.0f) * (u_ap[izp] - uc);
    if (!sol_ap[izm]) sum += (sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[izm]) : 1.0f) * (u_ap[izm] - uc);
    return sum * (cinv * inv_h2);
}

static inline float cpde_op_laplacian19_d(
    const float* u_ap, const uint8_t* sol_ap, const float* sdf_ap,
    int adim, int sx, int sy, int sz, float inv_h2
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    float uc = u_ap[ic];
    int ixp = cpde_apron_idx_d(adim, sx + 1, sy, sz), ixm = cpde_apron_idx_d(adim, sx - 1, sy, sz);
    int iyp = cpde_apron_idx_d(adim, sx, sy + 1, sz), iym = cpde_apron_idx_d(adim, sx, sy - 1, sz);
    int izp = cpde_apron_idx_d(adim, sx, sy, sz + 1), izm = cpde_apron_idx_d(adim, sx, sy, sz - 1);
    if (sdf_ap) {
        float dc = sdf_ap[ic];
        float bc = cpde_cut_vol(0u, dc);
        float axp = cpde_cut_aperture(0u, dc, sol_ap[ixp], sdf_ap[ixp]);
        float axm = cpde_cut_aperture(0u, dc, sol_ap[ixm], sdf_ap[ixm]);
        float ayp = cpde_cut_aperture(0u, dc, sol_ap[iyp], sdf_ap[iyp]);
        float aym = cpde_cut_aperture(0u, dc, sol_ap[iym], sdf_ap[iym]);
        float azp = cpde_cut_aperture(0u, dc, sol_ap[izp], sdf_ap[izp]);
        float azm = cpde_cut_aperture(0u, dc, sol_ap[izm], sdf_ap[izm]);
        bool has_partial = (bc < 0.999f)
            || (!sol_ap[ixp] && axp < 0.999f) || (!sol_ap[ixm] && axm < 0.999f)
            || (!sol_ap[iyp] && ayp < 0.999f) || (!sol_ap[iym] && aym < 0.999f)
            || (!sol_ap[izp] && azp < 0.999f) || (!sol_ap[izm] && azm < 0.999f);
        if (has_partial) {
            float sum = axp * (u_ap[ixp] - uc) + axm * (u_ap[ixm] - uc)
                      + ayp * (u_ap[iyp] - uc) + aym * (u_ap[iym] - uc)
                      + azp * (u_ap[izp] - uc) + azm * (u_ap[izm] - uc);
            return (sum / bc) * inv_h2;
        }
    }
    int bxp = !sol_ap[ixp], bxm = !sol_ap[ixm];
    int byp = !sol_ap[iyp], bym = !sol_ap[iym];
    int bzp = !sol_ap[izp], bzm = !sol_ap[izm];
    float f_flux = 0.0f;
    if (bxp) f_flux += u_ap[ixp] - uc;
    if (bxm) f_flux += u_ap[ixm] - uc;
    if (byp) f_flux += u_ap[iyp] - uc;
    if (bym) f_flux += u_ap[iym] - uc;
    if (bzp) f_flux += u_ap[izp] - uc;
    if (bzm) f_flux += u_ap[izm] - uc;
    float e_flux = 0.0f;
    #define CPDE_EDGE_D(ga, gb, dx, dy, dz) \
        do { \
            int ie = cpde_apron_idx_d(adim, sx + (dx), sy + (dy), sz + (dz)); \
            if ((ga) && (gb) && !sol_ap[ie]) e_flux += (u_ap[ie] - uc); \
        } while (0)
    CPDE_EDGE_D(bxp, byp,  1,  1,  0); CPDE_EDGE_D(bxp, bym,  1, -1,  0);
    CPDE_EDGE_D(bxm, byp, -1,  1,  0); CPDE_EDGE_D(bxm, bym, -1, -1,  0);
    CPDE_EDGE_D(bxp, bzp,  1,  0,  1); CPDE_EDGE_D(bxp, bzm,  1,  0, -1);
    CPDE_EDGE_D(bxm, bzp, -1,  0,  1); CPDE_EDGE_D(bxm, bzm, -1,  0, -1);
    CPDE_EDGE_D(byp, bzp,  0,  1,  1); CPDE_EDGE_D(byp, bzm,  0,  1, -1);
    CPDE_EDGE_D(bym, bzp,  0, -1,  1); CPDE_EDGE_D(bym, bzm,  0, -1, -1);
    #undef CPDE_EDGE_D
    return ((2.0f * f_flux + e_flux) * (1.0f / 6.0f)) * inv_h2;
}

/* 4th-order cut-cell Biharmonic `nabla^4 u = lap6(lap6(u))` inside `8x8x8` (`adim=8`) apron! */
static inline float cpde_op_biharmonic_d(
    const float* u_ap, const uint8_t* sol_ap, const float* sdf_ap,
    int adim, int sx, int sy, int sz, float inv_h2
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    float dc = sdf_ap ? sdf_ap[ic] : 1.0f;
    float cinv = sdf_ap ? cpde_cut_cap_inv(0u, dc) : 1.0f;
    float lc = cpde_op_laplacian6_d(u_ap, sol_ap, sdf_ap, adim, sx, sy, sz, inv_h2);
    float s  = 0.0f;
    int ixp = cpde_apron_idx_d(adim, sx + 1, sy, sz), ixm = cpde_apron_idx_d(adim, sx - 1, sy, sz);
    int iyp = cpde_apron_idx_d(adim, sx, sy + 1, sz), iym = cpde_apron_idx_d(adim, sx, sy - 1, sz);
    int izp = cpde_apron_idx_d(adim, sx, sy, sz + 1), izm = cpde_apron_idx_d(adim, sx, sy, sz - 1);
    if (!sol_ap[ixp]) s += (sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[ixp]) : 1.0f) * (cpde_op_laplacian6_d(u_ap, sol_ap, sdf_ap, adim, sx + 1, sy, sz, inv_h2) - lc);
    if (!sol_ap[ixm]) s += (sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[ixm]) : 1.0f) * (cpde_op_laplacian6_d(u_ap, sol_ap, sdf_ap, adim, sx - 1, sy, sz, inv_h2) - lc);
    if (!sol_ap[iyp]) s += (sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[iyp]) : 1.0f) * (cpde_op_laplacian6_d(u_ap, sol_ap, sdf_ap, adim, sx, sy + 1, sz, inv_h2) - lc);
    if (!sol_ap[iym]) s += (sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[iym]) : 1.0f) * (cpde_op_laplacian6_d(u_ap, sol_ap, sdf_ap, adim, sx, sy - 1, sz, inv_h2) - lc);
    if (!sol_ap[izp]) s += (sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[izp]) : 1.0f) * (cpde_op_laplacian6_d(u_ap, sol_ap, sdf_ap, adim, sx, sy, sz + 1, inv_h2) - lc);
    if (!sol_ap[izm]) s += (sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[izm]) : 1.0f) * (cpde_op_laplacian6_d(u_ap, sol_ap, sdf_ap, adim, sx, sy, sz - 1, inv_h2) - lc);
    return s * (cinv * inv_h2);
}

static inline float cpde_op_advect_d(
    const float* q_ap, const uint8_t* sol_ap, const float* sdf_ap, int adim,
    int sx, int sy, int sz, float vx, float vy, float vz, float inv_h
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    float qc = q_ap[ic];
    float dc = sdf_ap ? sdf_ap[ic] : 1.0f;
    int ixp = cpde_apron_idx_d(adim, sx + 1, sy, sz), ixm = cpde_apron_idx_d(adim, sx - 1, sy, sz);
    int iyp = cpde_apron_idx_d(adim, sx, sy + 1, sz), iym = cpde_apron_idx_d(adim, sx, sy - 1, sz);
    int izp = cpde_apron_idx_d(adim, sx, sy, sz + 1), izm = cpde_apron_idx_d(adim, sx, sy, sz - 1);
    float ax = (vx >= 0.0f)
        ? (sdf_ap ? cpde_cut_aperture(0u, dc, sol_ap[ixm], sdf_ap[ixm]) : (sol_ap[ixm] ? 0.0f : 1.0f)) * (qc - q_ap[ixm])
        : (sdf_ap ? cpde_cut_aperture(0u, dc, sol_ap[ixp], sdf_ap[ixp]) : (sol_ap[ixp] ? 0.0f : 1.0f)) * (q_ap[ixp] - qc);
    float ay = (vy >= 0.0f)
        ? (sdf_ap ? cpde_cut_aperture(0u, dc, sol_ap[iym], sdf_ap[iym]) : (sol_ap[iym] ? 0.0f : 1.0f)) * (qc - q_ap[iym])
        : (sdf_ap ? cpde_cut_aperture(0u, dc, sol_ap[iyp], sdf_ap[iyp]) : (sol_ap[iyp] ? 0.0f : 1.0f)) * (q_ap[iyp] - qc);
    float az = (vz >= 0.0f)
        ? (sdf_ap ? cpde_cut_aperture(0u, dc, sol_ap[izm], sdf_ap[izm]) : (sol_ap[izm] ? 0.0f : 1.0f)) * (qc - q_ap[izm])
        : (sdf_ap ? cpde_cut_aperture(0u, dc, sol_ap[izp], sdf_ap[izp]) : (sol_ap[izp] ? 0.0f : 1.0f)) * (q_ap[izp] - qc);
    return (vx * ax + vy * ay + vz * az) * inv_h;
}

/* 2nd-order TVD MC-limited convective derivative `v . grad_muscl(q)` inside `8x8x8` (`adim=8`) apron! */
static inline float cpde_advect2_axis(
    const float* q_ap, const uint8_t* sol_ap, const float* sdf_ap,
    int imm, int im, int ic, int ip, int ipp, float vel
) {
    float qc = q_ap[ic];
    float dc = sdf_ap ? sdf_ap[ic] : 1.0f;
    float qp = sol_ap[ip] ? qc : q_ap[ip];
    float qm = sol_ap[im] ? qc : q_ap[im];
    if (vel >= 0.0f) {
        if (sol_ap[im]) return 0.0f;
        float ap = sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[im]) : 1.0f;
        float sc = sol_ap[ip]  ? 0.0f : cpde_mc_lim(qc - qm, qp - qc);
        float sm = sol_ap[imm] ? 0.0f : cpde_mc_lim(qm - q_ap[imm], qc - qm);
        return (vel * ap) * ((qc + 0.5f * sc) - (qm + 0.5f * sm));
    } else {
        if (sol_ap[ip]) return 0.0f;
        float ap = sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[ip]) : 1.0f;
        float sc = sol_ap[im]  ? 0.0f : cpde_mc_lim(qc - qm, qp - qc);
        float sp = sol_ap[ipp] ? 0.0f : cpde_mc_lim(qp - qc, q_ap[ipp] - qp);
        return (vel * ap) * ((qp - 0.5f * sp) - (qc - 0.5f * sc));
    }
}

static inline float cpde_op_advect2_d(
    const float* q_ap, const uint8_t* sol_ap, const float* sdf_ap, int adim,
    int sx, int sy, int sz, float vx, float vy, float vz, float inv_h
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    float ax = cpde_advect2_axis(q_ap, sol_ap, sdf_ap,
        cpde_apron_idx_d(adim, sx - 2, sy, sz), cpde_apron_idx_d(adim, sx - 1, sy, sz), ic,
        cpde_apron_idx_d(adim, sx + 1, sy, sz), cpde_apron_idx_d(adim, sx + 2, sy, sz), vx);
    float ay = cpde_advect2_axis(q_ap, sol_ap, sdf_ap,
        cpde_apron_idx_d(adim, sx, sy - 2, sz), cpde_apron_idx_d(adim, sx, sy - 1, sz), ic,
        cpde_apron_idx_d(adim, sx, sy + 1, sz), cpde_apron_idx_d(adim, sx, sy + 2, sz), vy);
    float az = cpde_advect2_axis(q_ap, sol_ap, sdf_ap,
        cpde_apron_idx_d(adim, sx, sy, sz - 2), cpde_apron_idx_d(adim, sx, sy, sz - 1), ic,
        cpde_apron_idx_d(adim, sx, sy, sz + 1), cpde_apron_idx_d(adim, sx, sy, sz + 2), vz);
    return (ax + ay + az) * inv_h;
}

/* Exact telescopically mass-conserving 2nd-order TVD MC-MUSCL face flux `alpha_f * F_{L,R}`! */
static inline float cpde_muscl_face_flux(
    const float* q_ap, const uint8_t* sol_ap, const float* sdf_ap,
    int iL0, int iL, int iR, int iR1,
    float vL, float vR, float cL, float cR
) {
    if (sol_ap[iL] || sol_ap[iR]) return 0.0f;
    float ap   = sdf_ap ? cpde_cut_aperture(0u, sdf_ap[iL], 0u, sdf_ap[iR]) : 1.0f;
    float qL_c = q_ap[iL], qR_c = q_ap[iR];
    float sL   = sol_ap[iL0] ? 0.0f : cpde_mc_lim(qL_c - q_ap[iL0], qR_c - qL_c);
    float sR   = sol_ap[iR1] ? 0.0f : cpde_mc_lim(qR_c - qL_c, q_ap[iR1] - qR_c);
    float qL   = qL_c + 0.5f * sL;
    float qR   = qR_c - 0.5f * sR;
    float vf   = 0.5f * (vL + vR);
    float cf   = fmaxf(fabsf(vf), 0.5f * (cL + cR));
    return ap * (0.5f * vf * (qL + qR) - 0.5f * cf * (qR - qL));
}

static inline float cpde_c_div_cond_lut_ex(
    const float* phi_ap, const float* tmp_ap, const uint8_t* sol_ap, const uint8_t* mat_ap,
    const float* sdf_ap, const float* mat_lut, int adim, int sx, int sy, int sz, float inv_h2, int allow_sol
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (!allow_sol && sol_ap[ic]) return 0.0f;
    float sig_c = cpde_lut_sigma(mat_lut, (int)mat_ap[ic], tmp_ap[ic]);
    if (sig_c <= 1e-7f) return 0.0f;
    float pc = phi_ap[ic];
    float dc = sdf_ap ? sdf_ap[ic] : 1.0f;
    float cinv = (!allow_sol && sdf_ap) ? cpde_cut_cap_inv(0u, dc) : 1.0f;
    const int nb6[6] = {
        cpde_apron_idx_d(adim, sx + 1, sy, sz), cpde_apron_idx_d(adim, sx - 1, sy, sz),
        cpde_apron_idx_d(adim, sx, sy + 1, sz), cpde_apron_idx_d(adim, sx, sy - 1, sz),
        cpde_apron_idx_d(adim, sx, sy, sz + 1), cpde_apron_idx_d(adim, sx, sy, sz - 1)
    };
    float flux = 0.0f;
    for (int d = 0; d < 6; d++) {
        int inb = nb6[d];
        if (!allow_sol && sol_ap[inb]) continue;
        int m_nb = (int)mat_ap[inb];
        float sig_n = cpde_lut_is_dirichlet(mat_lut, m_nb) ? fmaxf(1.0f, cpde_lut_sigma(mat_lut, m_nb, tmp_ap[inb]))
                                                           : cpde_lut_sigma(mat_lut, m_nb, tmp_ap[inb]);
        if (sig_n <= 1e-7f) continue;
        float ap = (!allow_sol && sdf_ap) ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[inb]) : 1.0f;
        float sig_f = ap * (2.0f * sig_c * sig_n) / (sig_c + sig_n);
        flux += sig_f * (phi_ap[inb] - pc);
    }
    return flux * (cinv * inv_h2);
}

static inline float cpde_c_div_cond_lut(
    const float* phi_ap, const float* tmp_ap, const uint8_t* sol_ap, const uint8_t* mat_ap,
    const float* mat_lut, int adim, int sx, int sy, int sz, float inv_h2
) {
    return cpde_c_div_cond_lut_ex(phi_ap, tmp_ap, sol_ap, mat_ap, NULL, mat_lut, adim, sx, sy, sz, inv_h2, 0);
}

static inline float cpde_c_div_thermal_lut_ex(
    const float* tmp_ap, const uint8_t* sol_ap, const uint8_t* mat_ap,
    const float* sdf_ap, const float* mat_lut, int adim, int sx, int sy, int sz, float inv_h2, int allow_sol
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (!allow_sol && sol_ap[ic]) return 0.0f;
    float kc = cpde_lut_kappa(mat_lut, (int)mat_ap[ic]);
    if (kc <= 1e-7f) return 0.0f;
    float tc = tmp_ap[ic];
    float dc = sdf_ap ? sdf_ap[ic] : 1.0f;
    float cinv = (!allow_sol && sdf_ap) ? cpde_cut_cap_inv(0u, dc) : 1.0f;
    const int nb6[6] = {
        cpde_apron_idx_d(adim, sx + 1, sy, sz), cpde_apron_idx_d(adim, sx - 1, sy, sz),
        cpde_apron_idx_d(adim, sx, sy + 1, sz), cpde_apron_idx_d(adim, sx, sy - 1, sz),
        cpde_apron_idx_d(adim, sx, sy, sz + 1), cpde_apron_idx_d(adim, sx, sy, sz - 1)
    };
    float flux = 0.0f;
    for (int d = 0; d < 6; d++) {
        int inb = nb6[d];
        if (!allow_sol && sol_ap[inb]) continue;
        float kn = cpde_lut_kappa(mat_lut, (int)mat_ap[inb]);
        if (kn <= 1e-7f) continue;
        float ap = (!allow_sol && sdf_ap) ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[inb]) : 1.0f;
        float kf = ap * (2.0f * kc * kn) / (kc + kn);
        flux += kf * (tmp_ap[inb] - tc);
    }
    return flux * (cinv * inv_h2);
}

static inline float cpde_c_div_thermal_lut(
    const float* tmp_ap, const uint8_t* sol_ap, const uint8_t* mat_ap,
    const float* mat_lut, int adim, int sx, int sy, int sz, float inv_h2
) {
    return cpde_c_div_thermal_lut_ex(tmp_ap, sol_ap, mat_ap, NULL, mat_lut, adim, sx, sy, sz, inv_h2, 0);
}

static inline float cpde_c_joule_heat_lut_ex(
    const float* phi_ap, const float* tmp_ap, const uint8_t* sol_ap, const uint8_t* mat_ap,
    const float* mat_lut, int adim, int sx, int sy, int sz, float inv_h2, int allow_sol
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if ((!allow_sol && sol_ap[ic]) || cpde_lut_is_dirichlet(mat_lut, (int)mat_ap[ic])) return 0.0f;
    float sig_c = cpde_lut_sigma(mat_lut, (int)mat_ap[ic], tmp_ap[ic]);
    if (sig_c <= 1e-7f) return 0.0f;
    float pc = phi_ap[ic];
    const int nb6[6] = {
        cpde_apron_idx_d(adim, sx + 1, sy, sz), cpde_apron_idx_d(adim, sx - 1, sy, sz),
        cpde_apron_idx_d(adim, sx, sy + 1, sz), cpde_apron_idx_d(adim, sx, sy - 1, sz),
        cpde_apron_idx_d(adim, sx, sy, sz + 1), cpde_apron_idx_d(adim, sx, sy, sz - 1)
    };
    float power = 0.0f;
    for (int d = 0; d < 6; d++) {
        int inb = nb6[d];
        if (!allow_sol && sol_ap[inb]) continue;
        int m_nb = (int)mat_ap[inb];
        float sig_n = cpde_lut_is_dirichlet(mat_lut, m_nb) ? fmaxf(1.0f, cpde_lut_sigma(mat_lut, m_nb, tmp_ap[inb]))
                                                           : cpde_lut_sigma(mat_lut, m_nb, tmp_ap[inb]);
        if (sig_n <= 1e-7f) continue;
        float sig_f = (2.0f * sig_c * sig_n) / (sig_c + sig_n);
        float j_f = sig_f * (phi_ap[inb] - pc);
        power += 0.5f * (j_f * j_f) / sig_c;
    }
    return power * inv_h2;
}

static inline float cpde_c_joule_heat_lut(
    const float* phi_ap, const float* tmp_ap, const uint8_t* sol_ap, const uint8_t* mat_ap,
    const float* mat_lut, int adim, int sx, int sy, int sz, float inv_h2
) {
    return cpde_c_joule_heat_lut_ex(phi_ap, tmp_ap, sol_ap, mat_ap, mat_lut, adim, sx, sy, sz, inv_h2, 0);
}

/* ============================================================================
 * HAMILTON-JACOBI, GODUNOV UPWIND EIKONAL & SDF REDISTANCING OPERATORS
 *   - `cpde_op_eikonal_d(..., sign_dir >= 0)`: Rouy-Tourin / Godunov upwind
 *     positive-speed gradient norm `|grad^+ u|` (`d_t u + V |grad^+ u| = 0`, `V > 0`).
 *   - `cpde_op_eikonal_d(..., sign_dir <  0)`: Godunov negative-speed gradient norm `|grad^- u|`.
 *   - `cpde_op_redist_sdf_d`: Peng-Sussman-Smereka-Osher viscosity-solution SDF
 *     redistancing RHS `s(d0, |grad d|) * (1 - |grad_G d|)` converging arbitrary
 *     rough masks/steps to unit-Lipschitz `|grad d| = 1` without shifting `d = 0`!
 *   - `cpde_solve_eikonal_fsm_c`: Zhao (2005) 3D 8-Octant Alternating Gauss-Seidel
 *     Fast-Sweeping Cut-Cell Geodesic Eikonal Solver (`|grad T| = 1 / F(x)`).
 * ============================================================================ */
#define CPDE_EIKONAL_INF 1.0e6f

static inline float cpde_op_eikonal_d(
    const float* u_ap, const uint8_t* sol_ap, int adim,
    int sx, int sy, int sz, float inv_h, int sign_dir, int allow_sol
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (!allow_sol && sol_ap[ic]) return 0.0f;
    float uc = u_ap[ic];
    int ixp = cpde_apron_idx_d(adim, sx + 1, sy, sz), ixm = cpde_apron_idx_d(adim, sx - 1, sy, sz);
    int iyp = cpde_apron_idx_d(adim, sx, sy + 1, sz), iym = cpde_apron_idx_d(adim, sx, sy - 1, sz);
    int izp = cpde_apron_idx_d(adim, sx, sy, sz + 1), izm = cpde_apron_idx_d(adim, sx, sy, sz - 1);

    float dmx = (!allow_sol && sol_ap[ixm]) ? 0.0f : (uc - u_ap[ixm]) * inv_h;
    float dpx = (!allow_sol && sol_ap[ixp]) ? 0.0f : (u_ap[ixp] - uc) * inv_h;
    float dmy = (!allow_sol && sol_ap[iym]) ? 0.0f : (uc - u_ap[iym]) * inv_h;
    float dpy = (!allow_sol && sol_ap[iyp]) ? 0.0f : (u_ap[iyp] - uc) * inv_h;
    float dmz = (!allow_sol && sol_ap[izm]) ? 0.0f : (uc - u_ap[izm]) * inv_h;
    float dpz = (!allow_sol && sol_ap[izp]) ? 0.0f : (u_ap[izp] - uc) * inv_h;

    float gx, gy, gz;
    if (sign_dir >= 0) {
        gx = fmaxf(fmaxf(dmx, 0.0f), fmaxf(-dpx, 0.0f));
        gy = fmaxf(fmaxf(dmy, 0.0f), fmaxf(-dpy, 0.0f));
        gz = fmaxf(fmaxf(dmz, 0.0f), fmaxf(-dpz, 0.0f));
    } else {
        gx = fmaxf(fmaxf(-dmx, 0.0f), fmaxf(dpx, 0.0f));
        gy = fmaxf(fmaxf(-dmy, 0.0f), fmaxf(dpy, 0.0f));
        gz = fmaxf(fmaxf(-dmz, 0.0f), fmaxf(dpz, 0.0f));
    }
    return sqrtf(gx * gx + gy * gy + gz * gz);
}

static inline float cpde_op_redist_sdf_d(
    const float* d_ap, const float* d0_ap, const uint8_t* sol_ap, int adim,
    int sx, int sy, int sz, float cell_h, float inv_h, int allow_sol
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (!allow_sol && sol_ap[ic]) return 0.0f;
    float d0c = d0_ap[ic];
    if (fabsf(d0c) <= 1e-12f) return -d_ap[ic] * inv_h;

    int ixp = cpde_apron_idx_d(adim, sx + 1, sy, sz), ixm = cpde_apron_idx_d(adim, sx - 1, sy, sz);
    int iyp = cpde_apron_idx_d(adim, sx, sy + 1, sz), iym = cpde_apron_idx_d(adim, sx, sy - 1, sz);
    int izp = cpde_apron_idx_d(adim, sx, sy, sz + 1), izm = cpde_apron_idx_d(adim, sx, sy, sz - 1);

    float inv_th2 = 0.0f;
    float ad0c = fabsf(d0c);
    #define CPDE_RS_AXIS(ip, im) \
        do { \
            float best_inv = 0.0f; \
            if ((allow_sol || !sol_ap[ip]) && (d0c * d0_ap[ip] <= 0.0f)) { \
                float th = fmaxf(1e-4f, ad0c / fmaxf(1e-12f, ad0c + fabsf(d0_ap[ip]))); \
                best_inv = 1.0f / (th * th); \
            } \
            if ((allow_sol || !sol_ap[im]) && (d0c * d0_ap[im] <= 0.0f)) { \
                float th = fmaxf(1e-4f, ad0c / fmaxf(1e-12f, ad0c + fabsf(d0_ap[im]))); \
                float inv2 = 1.0f / (th * th); \
                if (inv2 > best_inv) best_inv = inv2; \
            } \
            inv_th2 += best_inv; \
        } while (0)
    CPDE_RS_AXIS(ixp, ixm);
    CPDE_RS_AXIS(iyp, iym);
    CPDE_RS_AXIS(izp, izm);
    #undef CPDE_RS_AXIS

    if (inv_th2 > 0.0f) {
        float sgn = (d0c >= 0.0f) ? 1.0f : -1.0f;
        float d_sub = (sgn * cell_h) / sqrtf(inv_th2);
        return (d_sub - d_ap[ic]) * inv_h;
    }

    int sdir = (d0c >= 0.0f) ? 1 : -1;
    float g = cpde_op_eikonal_d(d_ap, sol_ap, adim, sx, sy, sz, inv_h, sdir, allow_sol);
    float s = (d0c >= 0.0f) ? 1.0f : -1.0f;
    return s * (1.0f - g);
}

static inline float cpde_eikonal_read_nb(
    const uint32_t* dir, const uint32_t* headers, const float* buf_f,
    const uint8_t* mat_pool, const float* mat_lut, const float* fold_pal,
    int bdim, int n_ch, int wall_mode, int dist_ch, bool conj_dist,
    int vx_raw, int vy_raw, int vz_raw
) {
    const int gvox = bdim * 4;
    if (vx_raw < 0 || vx_raw >= gvox || vy_raw < 0 || vy_raw >= gvox || vz_raw < 0 || vz_raw >= gvox) {
        if (wall_mode != 0) return CPDE_EIKONAL_INF;
    }
    int vx = (wall_mode == 0) ? cpde_wrap_coord(vx_raw, gvox) : vx_raw;
    int vy = (wall_mode == 0) ? cpde_wrap_coord(vy_raw, gvox) : vy_raw;
    int vz = (wall_mode == 0) ? cpde_wrap_coord(vz_raw, gvox) : vz_raw;

    int nbi = ((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2);
    uint32_t sl = dir[nbi];
    if (sl == 0u) return CPDE_EIKONAL_INF;
    if ((sl & CPDE_FOLD_BIT) != 0u) {
        uint32_t pay = sl & CPDE_PAYLOAD30;
        if ((pay & CPDE_FOLD_TAG_MASK) == CPDE_STATE_FOLD_TAG && fold_pal) {
            return fold_pal[(size_t)(pay & 0x3Fu) * (size_t)n_ch + (size_t)dist_ch];
        }
        return CPDE_EIKONAL_INF;
    }
    uint32_t pid = sl & CPDE_PAYLOAD30;
    const uint32_t* hdr8 = &headers[(size_t)pid * 8u];
    int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
    if (!conj_dist && cpde_hdr_bit(hdr8, 2, bit)) return CPDE_EIKONAL_INF;
    int m = (int)mat_pool[(size_t)pid * 64u + (size_t)bit];
    bool is_act = (hdr8[4] != 0u) || (hdr8[5] != 0u);
    if (!is_act && !cpde_lut_is_dirichlet(mat_lut, m)) return CPDE_EIKONAL_INF;
    return buf_f[((size_t)pid * (size_t)n_ch + (size_t)dist_ch) * 64u + (size_t)bit];
}

static inline double cpde_solve_eikonal_fsm_c(
    const uint32_t* dir, const uint32_t* headers, float* buf_f, float* dst_f,
    const uint8_t* mat_pool, const float* mat_lut, const float* fold_pal,
    int bdim, int n_ch, int wall_mode, int solid_mask,
    int dist_ch, int speed_ch, float cell_h, int sweeps, int reset_non_seeds
) {
    if (dist_ch < 0 || dist_ch >= n_ch || cell_h <= 1e-12f) return 0.0;
    const int nb = bdim * bdim * bdim;
    const bool conj_dist = cpde_bits_has_ch(solid_mask, dist_ch);
    const float inf_cut = CPDE_EIKONAL_INF * 0.5f;

    if (reset_non_seeds != 0) {
        for (int bi = 0; bi < nb; bi++) {
            uint32_t sl = dir[bi];
            if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
            uint32_t pid = sl & CPDE_PAYLOAD30;
            const uint32_t* hdr8 = &headers[(size_t)pid * 8u];
            if (hdr8[4] == 0u && hdr8[5] == 0u) continue;
            float* tf = &buf_f[((size_t)pid * (size_t)n_ch + (size_t)dist_ch) * 64u];
            for (int bit = 0; bit < 64; bit++) {
                if (!conj_dist && cpde_hdr_bit(hdr8, 2, bit)) {
                    tf[bit] = 0.0f;
                    continue;
                }
                int m = (int)mat_pool[(size_t)pid * 64u + (size_t)bit];
                if (!cpde_lut_is_dirichlet(mat_lut, m)) {
                    tf[bit] = CPDE_EIKONAL_INF;
                }
            }
        }
    }

    const int n_sw = (sweeps > 1) ? sweeps : 8;
    double last_delta = 0.0;

    for (int sw = 0; sw < n_sw; sw++) {
        int oct = sw & 7;
        int sx_step = (oct & 1) ? -1 : 1;
        int sy_step = (oct & 2) ? -1 : 1;
        int sz_step = (oct & 4) ? -1 : 1;
        int bx_beg  = (sx_step > 0) ? 0 : (bdim - 1);
        int by_beg  = (sy_step > 0) ? 0 : (bdim - 1);
        int bz_beg  = (sz_step > 0) ? 0 : (bdim - 1);
        int lx_beg  = (sx_step > 0) ? 0 : 3;
        int ly_beg  = (sy_step > 0) ? 0 : 3;
        int lz_beg  = (sz_step > 0) ? 0 : 3;

        double max_d = 0.0;
        for (int bz = bz_beg; bz >= 0 && bz < bdim; bz += sz_step) {
            for (int by = by_beg; by >= 0 && by < bdim; by += sy_step) {
                for (int bx = bx_beg; bx >= 0 && bx < bdim; bx += sx_step) {
                    int bi = (bz * bdim + by) * bdim + bx;
                    uint32_t sl = dir[bi];
                    if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                    uint32_t pid = sl & CPDE_PAYLOAD30;
                    const uint32_t* hdr8 = &headers[(size_t)pid * 8u];
                    if (hdr8[4] == 0u && hdr8[5] == 0u) continue;

                    float* tf = &buf_f[((size_t)pid * (size_t)n_ch + (size_t)dist_ch) * 64u];
                    const float* sf = (speed_ch >= 0 && speed_ch < n_ch)
                        ? &buf_f[((size_t)pid * (size_t)n_ch + (size_t)speed_ch) * 64u]
                        : NULL;

                    for (int lz = lz_beg; lz >= 0 && lz < 4; lz += sz_step) {
                        int vz = bz * 4 + lz;
                        for (int ly = ly_beg; ly >= 0 && ly < 4; ly += sy_step) {
                            int vy = by * 4 + ly;
                            for (int lx = lx_beg; lx >= 0 && lx < 4; lx += sx_step) {
                                int bit = cpde_local_bit(lx, ly, lz);
                                if (!conj_dist && cpde_hdr_bit(hdr8, 2, bit)) continue;
                                int m = (int)mat_pool[(size_t)pid * 64u + (size_t)bit];
                                if (cpde_lut_is_dirichlet(mat_lut, m)) continue;

                                int vx = bx * 4 + lx;
                                float txm = (lx > 0)
                                    ? ((!conj_dist && cpde_hdr_bit(hdr8, 2, bit - 1)) ? CPDE_EIKONAL_INF : tf[bit - 1])
                                    : cpde_eikonal_read_nb(dir, headers, buf_f, mat_pool, mat_lut, fold_pal, bdim, n_ch, wall_mode, dist_ch, conj_dist, vx - 1, vy, vz);
                                float txp = (lx < 3)
                                    ? ((!conj_dist && cpde_hdr_bit(hdr8, 2, bit + 1)) ? CPDE_EIKONAL_INF : tf[bit + 1])
                                    : cpde_eikonal_read_nb(dir, headers, buf_f, mat_pool, mat_lut, fold_pal, bdim, n_ch, wall_mode, dist_ch, conj_dist, vx + 1, vy, vz);
                                float tym = (ly > 0)
                                    ? ((!conj_dist && cpde_hdr_bit(hdr8, 2, bit - 4)) ? CPDE_EIKONAL_INF : tf[bit - 4])
                                    : cpde_eikonal_read_nb(dir, headers, buf_f, mat_pool, mat_lut, fold_pal, bdim, n_ch, wall_mode, dist_ch, conj_dist, vx, vy - 1, vz);
                                float typ = (ly < 3)
                                    ? ((!conj_dist && cpde_hdr_bit(hdr8, 2, bit + 4)) ? CPDE_EIKONAL_INF : tf[bit + 4])
                                    : cpde_eikonal_read_nb(dir, headers, buf_f, mat_pool, mat_lut, fold_pal, bdim, n_ch, wall_mode, dist_ch, conj_dist, vx, vy + 1, vz);
                                float tzm = (lz > 0)
                                    ? ((!conj_dist && cpde_hdr_bit(hdr8, 2, bit - 16)) ? CPDE_EIKONAL_INF : tf[bit - 16])
                                    : cpde_eikonal_read_nb(dir, headers, buf_f, mat_pool, mat_lut, fold_pal, bdim, n_ch, wall_mode, dist_ch, conj_dist, vx, vy, vz - 1);
                                float tzp = (lz < 3)
                                    ? ((!conj_dist && cpde_hdr_bit(hdr8, 2, bit + 16)) ? CPDE_EIKONAL_INF : tf[bit + 16])
                                    : cpde_eikonal_read_nb(dir, headers, buf_f, mat_pool, mat_lut, fold_pal, bdim, n_ch, wall_mode, dist_ch, conj_dist, vx, vy, vz + 1);

                                float a1 = fminf(txm, txp);
                                float a2 = fminf(tym, typ);
                                float a3 = fminf(tzm, tzp);
                                if (a1 > a2) { float t = a1; a1 = a2; a2 = t; }
                                if (a2 > a3) { float t = a2; a2 = a3; a3 = t; }
                                if (a1 > a2) { float t = a1; a1 = a2; a2 = t; }
                                if (a1 >= inf_cut) continue;

                                float spd = sf ? fmaxf(1e-6f, sf[bit]) : 1.0f;
                                float slw = cell_h / spd;
                                float slw2 = slw * slw;

                                float t_new = a1 + slw;
                                if (a2 < inf_cut && t_new > a2) {
                                    float da = a2 - a1;
                                    float disc2 = 2.0f * slw2 - da * da;
                                    if (disc2 >= 0.0f) {
                                        t_new = 0.5f * (a1 + a2 + sqrtf(disc2));
                                    }
                                    if (a3 < inf_cut && t_new > a3) {
                                        float sum3 = a1 + a2 + a3;
                                        float sq3  = a1 * a1 + a2 * a2 + a3 * a3;
                                        float disc3 = sum3 * sum3 - 3.0f * (sq3 - slw2);
                                        if (disc3 >= 0.0f) {
                                            float t3 = (sum3 + sqrtf(disc3)) * (1.0f / 3.0f);
                                            if (t3 > a3) t_new = t3;
                                        }
                                    }
                                }

                                float t_old = tf[bit];
                                if (t_new < t_old) {
                                    double dlt = (double)(t_old - t_new);
                                    if (t_old < inf_cut && dlt > max_d) max_d = dlt;
                                    else if (t_old >= inf_cut && (double)t_new > max_d) max_d = (double)t_new;
                                    tf[bit] = t_new;
                                }
                            }
                        }
                    }
                }
            }
        }
        last_delta = max_d;
    }

    if (dst_f) {
        for (int bi = 0; bi < nb; bi++) {
            uint32_t sl = dir[bi];
            if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
            uint32_t pid = sl & CPDE_PAYLOAD30;
            size_t off = ((size_t)pid * (size_t)n_ch + (size_t)dist_ch) * 64u;
            memcpy(&dst_f[off], &buf_f[off], 64u * sizeof(float));
        }
    }
    return last_delta;
}

/* Generalized Variable-Coefficient Helmholtz / Poisson Fine Jacobi Sweep (supports Smooth SDF Cut-Cells, Conjugate `:solid-channels` & `FOLD_BIT` state palette!) */
static inline double cpde_helmholtz_jacobi_sweep_ex(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, float* dst_f,
    const uint8_t* mat_pool, const uint8_t* sdf_pool, const float* mat_lut,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    int bdim, int n_ch, int wall_mode, const int* active_bricks, int n_active,
    int phi_ch, int rhs_ch, int temp_ch, int lut_mode,
    float helm_alpha, float coeff_scale, float cell_h, float omega
) {
    float apron_u_stk[CPDE_STACK_CH][CPDE_APRON8_VOX];
    float (*apron_u)[CPDE_APRON8_VOX] = (n_ch <= CPDE_STACK_CH)
        ? apron_u_stk
        : (float (*)[CPDE_APRON8_VOX])malloc((size_t)n_ch * CPDE_APRON8_VOX * sizeof(float));
    if (!apron_u) return 0.0;
    uint8_t apron_sol[CPDE_APRON8_VOX];
    uint8_t apron_mat[CPDE_APRON8_VOX];
    float apron_sdf[CPDE_APRON8_VOX];
    const float h2 = cell_h * cell_h;
    const float diag_h = fmaxf(0.0f, helm_alpha) * h2;
    const int bd2 = bdim * bdim;
    const bool conj_phi = cpde_bits_has_ch(solid_mask, phi_ch);
    double max_delta = 0.0;

    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        int bz = bi / bd2, rem = bi - bz * bd2;
        int by = rem / bdim, bx = rem - by * bdim;

        cpde_load_apron_conj(dir, headers, src_f, mat_pool, sdf_pool, fold_pal, solid_amb, solid_mask,
                             bdim, n_ch, wall_mode, bx, by, bz, 6, 1,
                             apron_u, apron_sol, apron_mat, apron_sdf);

        size_t slot_base = (size_t)pid * (size_t)n_ch * 64u;
        for (int c = 0; c < n_ch; c++) {
            if (c == phi_ch) continue;
            memcpy(&dst_f[slot_base + (size_t)c * 64u],
                   &src_f[slot_base + (size_t)c * 64u], 64u * sizeof(float));
        }

        float* out_phi = &dst_f[slot_base + (size_t)phi_ch * 64u];
        for (int lz = 0; lz < 4; lz++) {
            int sz = lz + 1;
            for (int ly = 0; ly < 4; ly++) {
                int sy = ly + 1;
                for (int lx = 0; lx < 4; lx++) {
                    int sx = lx + 1;
                    int bit = cpde_local_bit(lx, ly, lz);
                    int ic = cpde_apron_idx(sx, sy, sz);
                    if (apron_sol[ic] && !conj_phi) { out_phi[bit] = 0.0f; continue; }

                    int m_me = (int)apron_mat[ic];
                    if (lut_mode == 1 && cpde_lut_is_dirichlet(mat_lut, m_me)) {
                        out_phi[bit] = apron_u[phi_ch][ic];
                        continue;
                    }
                    float t_me = (temp_ch >= 0) ? apron_u[temp_ch][ic] : 295.0f;
                    float sig_me = coeff_scale;
                    if (lut_mode == 1) sig_me *= cpde_lut_sigma(mat_lut, m_me, t_me);
                    else if (lut_mode == 2) sig_me *= cpde_lut_kappa(mat_lut, m_me);
                    if (lut_mode != 0 && sig_me <= 1e-7f && diag_h <= 1e-8f) {
                        out_phi[bit] = apron_u[phi_ch][ic];
                        continue;
                    }

                    float d_me    = apron_sdf[ic];
                    float beta_me = conj_phi ? 1.0f : cpde_cut_vol(apron_sol[ic], d_me);

                    const int nb6[6] = {
                        cpde_apron_idx(sx + 1, sy, sz), cpde_apron_idx(sx - 1, sy, sz),
                        cpde_apron_idx(sx, sy + 1, sz), cpde_apron_idx(sx, sy - 1, sz),
                        cpde_apron_idx(sx, sy, sz + 1), cpde_apron_idx(sx, sy, sz - 1)
                    };
                    float w_sum = 0.0f, p_sum = 0.0f;
                    for (int d = 0; d < 6; d++) {
                        int inb = nb6[d];
                        if (apron_sol[inb] && !conj_phi) continue;
                        float ap_f = conj_phi ? 1.0f : cpde_cut_aperture(apron_sol[ic], d_me, apron_sol[inb], apron_sdf[inb]);
                        if (ap_f <= 1e-7f) continue;
                        float w_f = coeff_scale;
                        if (lut_mode != 0) {
                            int m_nb = (int)apron_mat[inb];
                            float t_nb = (temp_ch >= 0) ? apron_u[temp_ch][inb] : 295.0f;
                            float sig_nb = coeff_scale;
                            if (lut_mode == 1) {
                                sig_nb *= cpde_lut_is_dirichlet(mat_lut, m_nb) ? 1.0f : cpde_lut_sigma(mat_lut, m_nb, t_nb);
                            } else {
                                sig_nb *= cpde_lut_kappa(mat_lut, m_nb);
                            }
                            if (sig_nb <= 1e-7f || sig_me <= 1e-7f) continue;
                            w_f = (2.0f * sig_me * sig_nb) / (sig_me + sig_nb);
                        }
                        w_f *= ap_f;
                        w_sum += w_f;
                        p_sum += w_f * apron_u[phi_ch][inb];
                    }

                    float rhs_v = (rhs_ch >= 0 && (!apron_sol[ic] || conj_phi))
                        ? src_f[slot_base + (size_t)rhs_ch * 64u + (size_t)bit]
                        : ((rhs_ch >= 0) ? apron_u[rhs_ch][ic] : 0.0f);
                    float p_old = apron_u[phi_ch][ic];
                    float denom = beta_me * diag_h + w_sum;
                    float p_new = p_old;
                    if (denom > 1e-8f) {
                        float p_gs = (p_sum + (beta_me * h2) * rhs_v) / denom;
                        p_new = (1.0f - omega) * p_old + omega * p_gs;
                    }
                    double dlt = fabs((double)(p_new - p_old));
                    if (dlt > max_delta) max_delta = dlt;
                    out_phi[bit] = p_new;
                }
            }
        }
    }
    if (apron_u != apron_u_stk) free(apron_u);
    return max_delta;
}

static inline double cpde_helmholtz_jacobi_sweep(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, float* dst_f,
    const uint8_t* mat_pool, const float* mat_lut,
    int bdim, int n_ch, int wall_mode, const int* active_bricks, int n_active,
    int phi_ch, int rhs_ch, int temp_ch, int lut_mode,
    float helm_alpha, float coeff_scale, float cell_h, float omega
) {
    return cpde_helmholtz_jacobi_sweep_ex(dir, headers, src_f, dst_f, mat_pool, NULL, mat_lut,
                                          NULL, NULL, 0, bdim, n_ch, wall_mode, active_bricks, n_active,
                                          phi_ch, rhs_ch, temp_ch, lut_mode, helm_alpha, coeff_scale, cell_h, omega);
}

/* Query a single voxel's `(is_sol, mat_id, d_vox, phi_val, temp_val)` matching `cpde_load_apron_conj` boundary semantics! */
static inline void cpde_ellip_sample_voxel(
    const uint32_t* dir, const uint32_t* headers, const float* buf_f,
    const uint8_t* mat_pool, const uint8_t* sdf_pool,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    int bdim, int n_ch, int wall_mode, int phi_ch, int temp_ch,
    int vx_raw, int vy_raw, int vz_raw,
    uint8_t* out_sol, uint8_t* out_mat, float* out_dvox, float* out_phi, float* out_tmp
) {
    const int gvox = bdim * 4;
    const bool conj_phi = cpde_bits_has_ch(solid_mask, phi_ch);
    const bool conj_tmp = (temp_ch >= 0) && cpde_bits_has_ch(solid_mask, temp_ch);
    bool oob = (vx_raw < 0 || vx_raw >= gvox || vy_raw < 0 || vy_raw >= gvox || vz_raw < 0 || vz_raw >= gvox);
    if (oob && wall_mode != 0) {
        uint8_t s = (wall_mode == 1) ? 1u : 0u;
        *out_sol  = s;
        *out_mat  = s;
        *out_dvox = s ? -1.0f : 1.0f;
        *out_phi  = (wall_mode == 1 && conj_phi && solid_amb) ? solid_amb[phi_ch] : 0.0f;
        *out_tmp  = (wall_mode == 1 && conj_tmp && solid_amb) ? solid_amb[temp_ch] : 0.0f;
        return;
    }
    int vx = (wall_mode == 0) ? cpde_wrap_coord(vx_raw, gvox) : vx_raw;
    int vy = (wall_mode == 0) ? cpde_wrap_coord(vy_raw, gvox) : vy_raw;
    int vz = (wall_mode == 0) ? cpde_wrap_coord(vz_raw, gvox) : vz_raw;
    int nbi = ((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2);
    int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
    uint32_t sl = dir[nbi];
    if (sl == 0u) {
        *out_sol = 0u; *out_mat = 0u; *out_dvox = 1.0f; *out_phi = 0.0f; *out_tmp = 0.0f;
    } else if ((sl & CPDE_FOLD_BIT) != 0u) {
        uint32_t pay = sl & CPDE_PAYLOAD30;
        uint32_t tag = pay & CPDE_FOLD_TAG_MASK;
        if (tag == CPDE_SOLID_FOLD_TAG) {
            *out_sol  = 1u;
            *out_mat  = (uint8_t)(pay & 0xFFu);
            *out_dvox = -1.5f;
            *out_phi  = (conj_phi && solid_amb) ? solid_amb[phi_ch] : 0.0f;
            *out_tmp  = (conj_tmp && solid_amb) ? solid_amb[temp_ch] : 0.0f;
        } else if (tag == CPDE_STATE_FOLD_TAG) {
            size_t pal_id = (size_t)(pay & 0x3Fu);
            *out_sol  = 0u; *out_mat = 0u; *out_dvox = 1.5f;
            *out_phi  = fold_pal ? fold_pal[pal_id * (size_t)n_ch + (size_t)phi_ch] : 0.0f;
            *out_tmp  = (temp_ch >= 0 && fold_pal) ? fold_pal[pal_id * (size_t)n_ch + (size_t)temp_ch] : 295.0f;
        } else {
            *out_sol  = 0u; *out_mat = 0u; *out_dvox = 1.5f;
            *out_phi  = (phi_ch == 0) ? ((float)(pay & 0xFFFFu) * (1.0f / 256.0f)) : 0.0f;
            *out_tmp  = (temp_ch == 0) ? ((float)(pay & 0xFFFFu) * (1.0f / 256.0f)) : 0.0f;
        }
    } else {
        uint32_t pid = sl & CPDE_PAYLOAD30;
        uint8_t is_sol = cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit) ? 1u : 0u;
        uint8_t sq = sdf_pool ? sdf_pool[(size_t)pid * 64u + (size_t)bit] : 0u;
        *out_sol  = is_sol;
        *out_mat  = mat_pool[(size_t)pid * 64u + (size_t)bit];
        *out_dvox = cpde_decode_sdf_vox(sq, is_sol);
        size_t base = (size_t)pid * (size_t)n_ch * 64u + (size_t)bit;
        *out_phi = (!is_sol || conj_phi) ? buf_f[base + (size_t)phi_ch * 64u] : 0.0f;
        *out_tmp = (temp_ch >= 0) ? ((!is_sol || conj_tmp) ? buf_f[base + (size_t)temp_ch * 64u] : 0.0f) : 295.0f;
    }
}

/* Sync ONLY `phi_ch` across active unfolded bricks from `src_f -> dst_f` (`0` wasted copies of other channels!) */
static inline void cpde_sync_active_channel_c(
    const uint32_t* dir, const float* src_f, float* dst_f,
    int n_ch, const int* active_bricks, int n_active, int ch
) {
    if (!dst_f || dst_f == src_f || ch < 0 || ch >= n_ch) return;
    for (int a = 0; a < n_active; a++) {
        uint32_t sl = dir[active_bricks[a]];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        size_t off = ((size_t)pid * (size_t)n_ch + (size_t)ch) * 64u;
        memcpy(&dst_f[off], &src_f[off], 64u * sizeof(float));
    }
}

/* In-Place 2-Color Red-Black Gauss-Seidel / SOR Helmholtz & Poisson Sweep!
 *   - Updates Red `(lx + ly + lz) & 1 == 0` across all active bricks, then Black `(lx + ly + lz) & 1 == 1`!
 *   - `0` `memcpy`s of non-`phi` channels; returns exact pre-update PDE residual `max |rhs - L(phi)|`! */
static inline double cpde_helmholtz_rbsor_sweep_ex(
    const uint32_t* dir, const uint32_t* headers, float* phi_buf,
    const uint8_t* mat_pool, const uint8_t* sdf_pool, const float* mat_lut,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    int bdim, int n_ch, int wall_mode, const int* active_bricks, int n_active,
    int phi_ch, int rhs_ch, int temp_ch, int lut_mode,
    float helm_alpha, float coeff_scale, float cell_h, float omega
) {
    if (phi_ch < 0 || phi_ch >= n_ch || cell_h <= 1e-12f || n_active <= 0) return 0.0;
    const float h2 = cell_h * cell_h;
    const float inv_h2 = 1.0f / h2;
    const float diag_h = fmaxf(0.0f, helm_alpha) * h2;
    const int bd2 = bdim * bdim;
    const bool conj_phi = cpde_bits_has_ch(solid_mask, phi_ch);
    const bool conj_rhs = (rhs_ch >= 0) && cpde_bits_has_ch(solid_mask, rhs_ch);
    const bool conj_tmp = (temp_ch >= 0) && cpde_bits_has_ch(solid_mask, temp_ch);

    float ap_phi[CPDE_APRON_VOX];
    float ap_tmp[CPDE_APRON_VOX];
    float ap_sdf[CPDE_APRON_VOX];
    uint8_t ap_sol[CPDE_APRON_VOX];
    uint8_t ap_mat[CPDE_APRON_VOX];
    double max_res = 0.0;

    for (int color = 0; color <= 1; color++) {
        for (int a = 0; a < n_active; a++) {
            int bi = active_bricks[a];
            uint32_t sl = dir[bi];
            if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
            uint32_t pid = sl & CPDE_PAYLOAD30;
            const uint32_t* hdr8 = &headers[(size_t)pid * 8u];
            int bz = bi / bd2, rem = bi - bz * bd2;
            int by = rem / bdim, bx = rem - by * bdim;

            for (int sz = 0; sz < 6; sz++) {
                int vz_r = bz * 4 + sz - 1;
                for (int sy = 0; sy < 6; sy++) {
                    int vy_r = by * 4 + sy - 1;
                    for (int sx = 0; sx < 6; sx++) {
                        int vx_r = bx * 4 + sx - 1;
                        int aidx = cpde_apron_idx(sx, sy, sz);
                        if (sx >= 1 && sx <= 4 && sy >= 1 && sy <= 4 && sz >= 1 && sz <= 4) {
                            int bit = cpde_local_bit(sx - 1, sy - 1, sz - 1);
                            uint8_t is_s = cpde_hdr_bit(hdr8, 2, bit) ? 1u : 0u;
                            uint8_t sq = sdf_pool ? sdf_pool[(size_t)pid * 64u + (size_t)bit] : 0u;
                            ap_sol[aidx] = is_s;
                            ap_mat[aidx] = mat_pool[(size_t)pid * 64u + (size_t)bit];
                            ap_sdf[aidx] = cpde_decode_sdf_vox(sq, is_s);
                            size_t sb = (size_t)pid * (size_t)n_ch * 64u + (size_t)bit;
                            ap_phi[aidx] = (!is_s || conj_phi) ? phi_buf[sb + (size_t)phi_ch * 64u] : 0.0f;
                            ap_tmp[aidx] = (temp_ch >= 0) ? ((!is_s || conj_tmp) ? phi_buf[sb + (size_t)temp_ch * 64u] : 0.0f) : 295.0f;
                        } else {
                            cpde_ellip_sample_voxel(dir, headers, phi_buf, mat_pool, sdf_pool, fold_pal, solid_amb, solid_mask,
                                                    bdim, n_ch, wall_mode, phi_ch, temp_ch,
                                                    vx_r, vy_r, vz_r,
                                                    &ap_sol[aidx], &ap_mat[aidx], &ap_sdf[aidx], &ap_phi[aidx], &ap_tmp[aidx]);
                        }
                    }
                }
            }

            size_t slot_base = (size_t)pid * (size_t)n_ch * 64u;
            float* out_phi = &phi_buf[slot_base + (size_t)phi_ch * 64u];
            const float* in_rhs = (rhs_ch >= 0) ? &phi_buf[slot_base + (size_t)rhs_ch * 64u] : NULL;

            for (int lz = 0; lz < 4; lz++) {
                int sz = lz + 1;
                for (int ly = 0; ly < 4; ly++) {
                    int sy = ly + 1;
                    for (int lx = 0; lx < 4; lx++) {
                        if (((lx + ly + lz) & 1) != color) continue;
                        int sx = lx + 1;
                        int bit = cpde_local_bit(lx, ly, lz);
                        int ic = cpde_apron_idx(sx, sy, sz);
                        if (ap_sol[ic] && !conj_phi) { out_phi[bit] = 0.0f; continue; }

                        int m_me = (int)ap_mat[ic];
                        if (lut_mode == 1 && cpde_lut_is_dirichlet(mat_lut, m_me)) continue;

                        float sig_me = coeff_scale;
                        if (lut_mode == 1) sig_me *= cpde_lut_sigma(mat_lut, m_me, ap_tmp[ic]);
                        else if (lut_mode == 2) sig_me *= cpde_lut_kappa(mat_lut, m_me);
                        if (lut_mode != 0 && sig_me <= 1e-7f && diag_h <= 1e-8f) continue;

                        float d_me    = ap_sdf[ic];
                        float beta_me = conj_phi ? 1.0f : cpde_cut_vol(ap_sol[ic], d_me);

                        const int nb6[6] = {
                            cpde_apron_idx(sx + 1, sy, sz), cpde_apron_idx(sx - 1, sy, sz),
                            cpde_apron_idx(sx, sy + 1, sz), cpde_apron_idx(sx, sy - 1, sz),
                            cpde_apron_idx(sx, sy, sz + 1), cpde_apron_idx(sx, sy, sz - 1)
                        };
                        float w_sum = 0.0f, p_sum = 0.0f;
                        for (int d = 0; d < 6; d++) {
                            int inb = nb6[d];
                            if (ap_sol[inb] && !conj_phi) continue;
                            float ap_f = conj_phi ? 1.0f : cpde_cut_aperture(ap_sol[ic], d_me, ap_sol[inb], ap_sdf[inb]);
                            if (ap_f <= 1e-7f) continue;
                            float w_f = coeff_scale;
                            if (lut_mode != 0) {
                                int m_nb = (int)ap_mat[inb];
                                float sig_nb = coeff_scale;
                                if (lut_mode == 1) sig_nb *= cpde_lut_is_dirichlet(mat_lut, m_nb) ? 1.0f : cpde_lut_sigma(mat_lut, m_nb, ap_tmp[inb]);
                                else sig_nb *= cpde_lut_kappa(mat_lut, m_nb);
                                if (sig_nb <= 1e-7f || sig_me <= 1e-7f) continue;
                                w_f = (2.0f * sig_me * sig_nb) / (sig_me + sig_nb);
                            }
                            w_f *= ap_f;
                            w_sum += w_f;
                            p_sum += w_f * ap_phi[inb];
                        }

                        float rhs_v = (in_rhs && (!ap_sol[ic] || conj_phi || conj_rhs)) ? in_rhs[bit] : 0.0f;
                        float p_old = ap_phi[ic];
                        float denom = beta_me * diag_h + w_sum;
                        if (denom > 1e-8f) {
                            float p_gs = (p_sum + (beta_me * h2) * rhs_v) / denom;
                            double r_pde = fabs((double)denom * (double)(p_gs - p_old) * (double)(inv_h2 / fmaxf(0.15f, beta_me)));
                            if (r_pde > max_res) max_res = r_pde;
                            float p_new = (1.0f - omega) * p_old + omega * p_gs;
                            out_phi[bit] = p_new;
                            ap_phi[ic] = p_new;
                        }
                    }
                }
            }
        }
    }
    return max_res;
}

/* ============================================================================
 * MATRIX-FREE COMPACT-DOF 3-LEVEL GALERKIN MULTIGRID-PRECONDITIONED CG (`MGCG`)
 *   - Assembles the exact symmetric positive-(semi)definite 7-point cut-cell /
 *     variable-`mat-lut` / conjugate-`:solid-channels` / `FOLD_BIT` operator
 *     over ONLY the `N <= 64 * n_active` free DOFs (`0` channel `memcpy`s!).
 *   - Coarsens via cut-cell & 1-voxel-wire-safe connected components inside
 *     `2x2x2` octants (Level 1) and `4x4x4` bricks (Level 2) with exact
 *     Galerkin coarse operators `A_c = P^T A P` (`0.0` cross-bulkhead leak,
 *     full multigrid transport even along 1-voxel Gold wires & streamers!).
 *   - Automatically detects multi-room pure-Neumann nullspaces (`helm_alpha = 0`
 *     with no Dirichlet pins) and enforces double-precision zero-mean
 *     compatibility so Chorin projections in sealed cavities never drift!
 *   - Exits early as soon as `||b - A x||_inf <= tol` (`0-2` iters warm-start!).
 * ============================================================================ */
typedef struct {
    int      n;
    int*     row_ptr;
    int*     col_idx;
    double*  val;
    double*  diag;
} CpdeCsrGraph;

static inline void cpde_csr_free(CpdeCsrGraph* g) {
    if (!g) return;
    free(g->row_ptr);
    free(g->col_idx);
    free(g->val);
    free(g->diag);
    g->row_ptr = NULL; g->col_idx = NULL; g->val = NULL; g->diag = NULL; g->n = 0;
}

/* Build Galerkin coarse CSR `A_c = P^T A_f P` from fine CSR `A_f` and surjective map `f2c[0..n_f) -> [0..n_c)` */
static inline bool cpde_build_galerkin_csr(
    const CpdeCsrGraph* af, const int* f2c, int n_c, CpdeCsrGraph* ac
) {
    ac->n = n_c;
    ac->row_ptr = (int*)calloc((size_t)(n_c + 1), sizeof(int));
    ac->diag    = (double*)calloc((size_t)(n_c > 0 ? n_c : 1), sizeof(double));
    ac->col_idx = NULL;
    ac->val     = NULL;
    if (!ac->row_ptr || !ac->diag) { cpde_csr_free(ac); return false; }
    if (n_c <= 0) return true;

    /* Count upper bound of off-diagonal entries per coarse row */
    int* c_deg = (int*)calloc((size_t)n_c, sizeof(int));
    if (!c_deg) { cpde_csr_free(ac); return false; }
    for (int i = 0; i < af->n; i++) {
        int ci = f2c[i];
        double d_acc = af->diag[i];
        for (int e = af->row_ptr[i]; e < af->row_ptr[i + 1]; e++) {
            int cj = f2c[af->col_idx[e]];
            if (cj == ci) d_acc -= af->val[e];
            else c_deg[ci]++;
        }
        ac->diag[ci] += d_acc;
    }

    int total_raw = 0;
    for (int c = 0; c < n_c; c++) {
        ac->row_ptr[c] = total_raw;
        total_raw += c_deg[c];
        c_deg[c] = ac->row_ptr[c];
    }
    ac->row_ptr[n_c] = total_raw;

    int* raw_col = (int*)malloc((size_t)(total_raw > 0 ? total_raw : 1) * sizeof(int));
    double* raw_val = (double*)malloc((size_t)(total_raw > 0 ? total_raw : 1) * sizeof(double));
    if (!raw_col || !raw_val) {
        free(c_deg); free(raw_col); free(raw_val); cpde_csr_free(ac); return false;
    }

    for (int i = 0; i < af->n; i++) {
        int ci = f2c[i];
        for (int e = af->row_ptr[i]; e < af->row_ptr[i + 1]; e++) {
            int cj = f2c[af->col_idx[e]];
            if (cj != ci) {
                int pos = c_deg[ci]++;
                raw_col[pos] = cj;
                raw_val[pos] = af->val[e];
            }
        }
    }
    free(c_deg);

    /* Deduplicate & sum weights per coarse row in O(nnz) using a stamp table! */
    int* mark_pos = (int*)malloc((size_t)n_c * sizeof(int));
    int* mark_row = (int*)malloc((size_t)n_c * sizeof(int));
    if (!mark_pos || !mark_row) {
        free(mark_pos); free(mark_row); free(raw_col); free(raw_val); cpde_csr_free(ac); return false;
    }
    for (int c = 0; c < n_c; c++) mark_row[c] = -1;

    int nnz_uniq = 0;
    for (int c = 0; c < n_c; c++) {
        int rbeg = ac->row_ptr[c], rend = ac->row_ptr[c + 1];
        ac->row_ptr[c] = nnz_uniq;
        for (int k = rbeg; k < rend; k++) {
            int cj = raw_col[k];
            double w = raw_val[k];
            if (mark_row[cj] == c) {
                raw_val[mark_pos[cj]] += w;
            } else {
                mark_row[cj] = c;
                mark_pos[cj] = nnz_uniq;
                raw_col[nnz_uniq] = cj;
                raw_val[nnz_uniq] = w;
                nnz_uniq++;
            }
        }
    }
    ac->row_ptr[n_c] = nnz_uniq;
    free(mark_pos);
    free(mark_row);
    ac->col_idx = raw_col;
    ac->val     = raw_val;
    return true;
}

static inline void cpde_csr_gs_forward(const CpdeCsrGraph* g, const double* rhs, double* x, int sweeps) {
    for (int sw = 0; sw < sweeps; sw++) {
        for (int i = 0; i < g->n; i++) {
            double d = g->diag[i];
            if (d <= 1e-14) continue;
            double s = rhs[i];
            for (int e = g->row_ptr[i]; e < g->row_ptr[i + 1]; e++) s += g->val[e] * x[g->col_idx[e]];
            x[i] = s / d;
        }
    }
}

static inline void cpde_csr_gs_backward(const CpdeCsrGraph* g, const double* rhs, double* x, int sweeps) {
    for (int sw = 0; sw < sweeps; sw++) {
        for (int i = g->n - 1; i >= 0; i--) {
            double d = g->diag[i];
            if (d <= 1e-14) continue;
            double s = rhs[i];
            for (int e = g->row_ptr[i]; e < g->row_ptr[i + 1]; e++) s += g->val[e] * x[g->col_idx[e]];
            x[i] = s / d;
        }
    }
}

static inline void cpde_csr_restrict_res(
    const CpdeCsrGraph* af, const double* rf, const double* xf, const int* f2c, int n_c, double* rc
) {
    for (int c = 0; c < n_c; c++) rc[c] = 0.0;
    for (int i = 0; i < af->n; i++) {
        double ax = af->diag[i] * xf[i];
        for (int e = af->row_ptr[i]; e < af->row_ptr[i + 1]; e++) ax -= af->val[e] * xf[af->col_idx[e]];
        rc[f2c[i]] += (rf[i] - ax);
    }
}

static inline double cpde_solve_helmholtz_pcg_ex(
    const uint32_t* dir, const uint32_t* headers, float* phi_buf, float* dst_sync_buf,
    const uint8_t* mat_pool, const uint8_t* sdf_pool, const float* mat_lut,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    int bdim, int n_ch, int wall_mode, const int* active_bricks, int n_active,
    int phi_ch, int rhs_ch, int temp_ch, int lut_mode,
    double helm_alpha, double coeff_scale, double cell_h,
    int max_iters, double tol, int* out_iters
) {
    if (out_iters) *out_iters = 0;
    if (phi_ch < 0 || phi_ch >= n_ch || cell_h <= 1e-12 || n_active <= 0) return 0.0;

    const int nb = bdim * bdim * bdim;
    const int bd2 = bdim * bdim;
    const int gvox = bdim * 4;
    const double inv_h2 = 1.0 / (cell_h * cell_h);
    const double alpha_pos = (helm_alpha > 0.0) ? helm_alpha : 0.0;
    const bool conj_phi = cpde_bits_has_ch(solid_mask, phi_ch);
    const bool conj_rhs = (rhs_ch >= 0) && cpde_bits_has_ch(solid_mask, rhs_ch);
    const bool conj_tmp = (temp_ch >= 0) && cpde_bits_has_ch(solid_mask, temp_ch);

    int* brick_to_act = (int*)malloc((size_t)nb * sizeof(int));
    int* cell_dof     = (int*)malloc((size_t)n_active * 64u * sizeof(int));
    if (!brick_to_act || !cell_dof) {
        free(brick_to_act); free(cell_dof);
        return 0.0;
    }
    for (int i = 0; i < nb; i++) brick_to_act[i] = -1;
    for (int i = 0; i < n_active * 64; i++) cell_dof[i] = -1;

    int max_dofs = n_active * 64;
    int*      dof_act = (int*)malloc((size_t)max_dofs * sizeof(int));
    uint32_t* dof_pid = (uint32_t*)malloc((size_t)max_dofs * sizeof(uint32_t));
    uint8_t*  dof_bit = (uint8_t*)malloc((size_t)max_dofs * sizeof(uint8_t));
    double*   dof_sig = (double*)malloc((size_t)max_dofs * sizeof(double));
    float*    dof_sdf = (float*)malloc((size_t)max_dofs * sizeof(float));
    if (!dof_act || !dof_pid || !dof_bit || !dof_sig || !dof_sdf) {
        free(brick_to_act); free(cell_dof);
        free(dof_act); free(dof_pid); free(dof_bit); free(dof_sig); free(dof_sdf);
        return 0.0;
    }

    int n_dofs = 0;
    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        if (bi < 0 || bi >= nb) continue;
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        brick_to_act[bi] = a;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        const uint32_t* hdr8 = &headers[(size_t)pid * 8u];
        size_t sbase = (size_t)pid * (size_t)n_ch * 64u;

        for (int bit = 0; bit < 64; bit++) {
            uint8_t is_sol = cpde_hdr_bit(hdr8, 2, bit) ? 1u : 0u;
            if (is_sol && !conj_phi) {
                phi_buf[sbase + (size_t)phi_ch * 64u + (size_t)bit] = 0.0f;
                continue;
            }
            int m_me = (int)mat_pool[(size_t)pid * 64u + (size_t)bit];
            if (lut_mode == 1 && cpde_lut_is_dirichlet(mat_lut, m_me)) continue;

            float t_me = (temp_ch >= 0)
                ? ((!is_sol || conj_tmp) ? phi_buf[sbase + (size_t)temp_ch * 64u + (size_t)bit] : 0.0f)
                : 295.0f;
            double sig_me = coeff_scale;
            if (lut_mode == 1) sig_me *= (double)cpde_lut_sigma(mat_lut, m_me, t_me);
            else if (lut_mode == 2) sig_me *= (double)cpde_lut_kappa(mat_lut, m_me);
            if (lut_mode != 0 && sig_me <= 1e-7 && alpha_pos <= 1e-10) continue;

            uint8_t sq = sdf_pool ? sdf_pool[(size_t)pid * 64u + (size_t)bit] : 0u;
            int id = n_dofs++;
            cell_dof[a * 64 + bit] = id;
            dof_act[id] = a;
            dof_pid[id] = pid;
            dof_bit[id] = (uint8_t)bit;
            dof_sig[id] = sig_me;
            dof_sdf[id] = cpde_decode_sdf_vox(sq, is_sol);
        }
    }

    if (n_dofs == 0) {
        cpde_sync_active_channel_c(dir, phi_buf, dst_sync_buf, n_ch, active_bricks, n_active, phi_ch);
        free(brick_to_act); free(cell_dof);
        free(dof_act); free(dof_pid); free(dof_bit); free(dof_sig); free(dof_sdf);
        return 0.0;
    }

    /* Assemble fine CSR graph `af` (`<= 6` off-diagonals per row), RHS `b`, and warm-start `x` */
    CpdeCsrGraph af;
    af.n       = n_dofs;
    af.row_ptr = (int*)malloc((size_t)(n_dofs + 1) * sizeof(int));
    af.col_idx = (int*)malloc((size_t)(n_dofs * 6) * sizeof(int));
    af.val     = (double*)malloc((size_t)(n_dofs * 6) * sizeof(double));
    af.diag    = (double*)malloc((size_t)n_dofs * sizeof(double));
    double* b_vec  = (double*)malloc((size_t)n_dofs * sizeof(double));
    double* x_vec  = (double*)malloc((size_t)n_dofs * sizeof(double));
    double* pin_w  = (double*)malloc((size_t)n_dofs * sizeof(double));
    if (!af.row_ptr || !af.col_idx || !af.val || !af.diag || !b_vec || !x_vec || !pin_w) {
        cpde_csr_free(&af);
        free(b_vec); free(x_vec); free(pin_w);
        free(brick_to_act); free(cell_dof);
        free(dof_act); free(dof_pid); free(dof_bit); free(dof_sig); free(dof_sdf);
        return 0.0;
    }

    const int dx6[6] = {1, -1, 0, 0, 0, 0};
    const int dy6[6] = {0, 0, 1, -1, 0, 0};
    const int dz6[6] = {0, 0, 0, 0, 1, -1};
    int nnz_f = 0;

    for (int id = 0; id < n_dofs; id++) {
        af.row_ptr[id] = nnz_f;
        int a   = dof_act[id];
        int bi  = active_bricks[a];
        uint32_t pid = dof_pid[id];
        int bit = (int)dof_bit[id];
        int bz  = bi / bd2, rem = bi - bz * bd2;
        int by  = rem / bdim, bx = rem - by * bdim;
        int lx  = bit & 3, ly = (bit >> 2) & 3, lz = (bit >> 4) & 3;
        int vx0 = bx * 4 + lx, vy0 = by * 4 + ly, vz0 = bz * 4 + lz;

        size_t sbase = (size_t)pid * (size_t)n_ch * 64u + (size_t)bit;
        uint8_t is_sol_me = cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit) ? 1u : 0u;
        float d_me = dof_sdf[id];
        double beta_me = conj_phi ? 1.0 : (double)cpde_cut_vol(is_sol_me, d_me);

        x_vec[id] = (double)phi_buf[sbase + (size_t)phi_ch * 64u];
        double rhs_v = (rhs_ch >= 0 && (!is_sol_me || conj_phi || conj_rhs))
            ? (beta_me * (double)phi_buf[sbase + (size_t)rhs_ch * 64u])
            : 0.0;

        double sig_me = dof_sig[id];
        double d_acc  = beta_me * alpha_pos;
        double p_acc  = beta_me * alpha_pos;

        for (int d = 0; d < 6; d++) {
            int nvx_r = vx0 + dx6[d], nvy_r = vy0 + dy6[d], nvz_r = vz0 + dz6[d];
            bool oob = (nvx_r < 0 || nvx_r >= gvox || nvy_r < 0 || nvy_r >= gvox || nvz_r < 0 || nvz_r >= gvox);
            int nb_id = -1;
            if (!oob || wall_mode == 0) {
                int nvx = (wall_mode == 0) ? cpde_wrap_coord(nvx_r, gvox) : nvx_r;
                int nvy = (wall_mode == 0) ? cpde_wrap_coord(nvy_r, gvox) : nvy_r;
                int nvz = (wall_mode == 0) ? cpde_wrap_coord(nvz_r, gvox) : nvz_r;
                int nbi = ((nvz >> 2) * bdim + (nvy >> 2)) * bdim + (nvx >> 2);
                int na_idx = brick_to_act[nbi];
                if (na_idx >= 0) {
                    int nbit = cpde_local_bit(nvx & 3, nvy & 3, nvz & 3);
                    nb_id = cell_dof[na_idx * 64 + nbit];
                }
            }

            if (nb_id >= 0) {
                if (nb_id == id) continue; /* periodic 1-cell self-wrap guard */
                double ap_f = conj_phi ? 1.0 : (double)cpde_cut_aperture(0u, d_me, 0u, dof_sdf[nb_id]);
                if (ap_f <= 1e-7) continue;
                double sig_nb = dof_sig[nb_id];
                double wf = coeff_scale;
                if (lut_mode != 0) {
                    if (sig_me <= 1e-7 || sig_nb <= 1e-7) continue;
                    wf = (2.0 * sig_me * sig_nb) / (sig_me + sig_nb);
                }
                double wt = (ap_f * wf) * inv_h2;
                if (wt <= 0.0) continue;
                int merged = -1;
                for (int e = af.row_ptr[id]; e < nnz_f; e++) {
                    if (af.col_idx[e] == nb_id) { merged = e; break; }
                }
                if (merged >= 0) {
                    af.val[merged] += wt;
                } else {
                    af.col_idx[nnz_f] = nb_id;
                    af.val[nnz_f]     = wt;
                    nnz_f++;
                }
                d_acc += wt;
            } else {
                uint8_t n_sol = 0u, n_mat = 0u;
                float n_dv = 1.0f, n_phi = 0.0f, n_tmp = 295.0f;
                cpde_ellip_sample_voxel(dir, headers, phi_buf, mat_pool, sdf_pool, fold_pal, solid_amb, solid_mask,
                                        bdim, n_ch, wall_mode, phi_ch, temp_ch,
                                        nvx_r, nvy_r, nvz_r,
                                        &n_sol, &n_mat, &n_dv, &n_phi, &n_tmp);
                if (n_sol && !conj_phi) continue;
                double ap_f = conj_phi ? 1.0 : (double)cpde_cut_aperture(0u, d_me, n_sol, n_dv);
                if (ap_f <= 1e-7) continue;
                double wf = coeff_scale;
                if (lut_mode != 0) {
                    double sig_nb = coeff_scale;
                    if (lut_mode == 1) {
                        sig_nb *= cpde_lut_is_dirichlet(mat_lut, (int)n_mat)
                            ? 1.0
                            : (double)cpde_lut_sigma(mat_lut, (int)n_mat, n_tmp);
                    } else {
                        sig_nb *= (double)cpde_lut_kappa(mat_lut, (int)n_mat);
                    }
                    if (sig_me <= 1e-7 || sig_nb <= 1e-7) continue;
                    wf = (2.0 * sig_me * sig_nb) / (sig_me + sig_nb);
                }
                double wt = (ap_f * wf) * inv_h2;
                if (wt <= 0.0) continue;
                d_acc += wt;
                p_acc += wt;
                rhs_v += wt * (double)n_phi;
            }
        }

        if (d_acc <= 1e-14) {
            af.diag[id] = 1.0;
            b_vec[id]   = x_vec[id];
            pin_w[id]   = 1.0;
        } else {
            af.diag[id] = d_acc;
            b_vec[id]   = rhs_v;
            pin_w[id]   = p_acc;
        }
    }
    af.row_ptr[n_dofs] = nnz_f;
    free(brick_to_act);
    free(dof_pid);
    free(dof_sig);
    free(dof_sdf);

    /* Detect pure-Neumann connected components (`helm_alpha == 0`, zero boundary pins) */
    int  n_neu_comps = 0;
    int* neu_offs    = NULL;
    int* neu_nodes   = NULL;
    if (alpha_pos <= 1e-10) {
        int* vis   = (int*)calloc((size_t)n_dofs, sizeof(int));
        int* queue = (int*)malloc((size_t)n_dofs * sizeof(int));
        neu_offs   = (int*)malloc((size_t)(n_dofs + 1) * sizeof(int));
        neu_nodes  = (int*)malloc((size_t)n_dofs * sizeof(int));
        if (vis && queue && neu_offs && neu_nodes) {
            int neu_used = 0;
            neu_offs[0] = 0;
            for (int s = 0; s < n_dofs; s++) {
                if (vis[s]) continue;
                int qh = 0, qt = 0;
                vis[s] = 1;
                queue[qt++] = s;
                double p_sum = 0.0, d_max = 0.0;
                while (qh < qt) {
                    int u = queue[qh++];
                    p_sum += pin_w[u];
                    if (af.diag[u] > d_max) d_max = af.diag[u];
                    for (int e = af.row_ptr[u]; e < af.row_ptr[u + 1]; e++) {
                        int v = af.col_idx[e];
                        if (!vis[v]) { vis[v] = 1; queue[qt++] = v; }
                    }
                }
                if (qt >= 2 && p_sum <= 1e-9 * fmax(1.0, d_max)) {
                    double b_mean = 0.0, x_mean = 0.0;
                    for (int k = 0; k < qt; k++) {
                        b_mean += b_vec[queue[k]];
                        x_mean += x_vec[queue[k]];
                    }
                    b_mean /= (double)qt;
                    x_mean /= (double)qt;
                    for (int k = 0; k < qt; k++) {
                        int u = queue[k];
                        b_vec[u] -= b_mean;
                        x_vec[u] -= x_mean;
                        neu_nodes[neu_used++] = u;
                    }
                    n_neu_comps++;
                    neu_offs[n_neu_comps] = neu_used;
                }
            }
        }
        free(vis);
        free(queue);
    }
    free(pin_w);

    /* Level 1 Coarsening: AMG Strong-Connection + Cut-Cell/Wire-Safe `2x2x2` Octant Aggregates!
     * Only aggregates `(u, v)` when `w_uv >= 0.25 * max(max_off[u], max_off[v])` so `10^4:1` Gold/Resistor
     * material jumps inside the same octant or brick NEVER smear across coarse prolongation! */
    int*    f2c1     = (int*)malloc((size_t)n_dofs * sizeof(int));
    int*    c1_brick = (int*)malloc((size_t)n_dofs * sizeof(int));
    double* f_maxoff = (double*)calloc((size_t)n_dofs, sizeof(double));
    if (!f2c1 || !c1_brick || !f_maxoff) {
        free(f2c1); free(c1_brick); free(f_maxoff); free(neu_offs); free(neu_nodes);
        free(cell_dof); free(dof_act); free(dof_bit);
        cpde_csr_free(&af); free(b_vec); free(x_vec);
        return 0.0;
    }
    for (int i = 0; i < n_dofs; i++) {
        f2c1[i] = -1;
        double mo = 0.0;
        for (int e = af.row_ptr[i]; e < af.row_ptr[i + 1]; e++) {
            if (af.val[e] > mo) mo = af.val[e];
        }
        f_maxoff[i] = mo;
    }

    int n_c1 = 0;
    for (int i = 0; i < n_dofs; i++) {
        if (f2c1[i] >= 0) continue;
        int a0   = dof_act[i];
        int bit0 = (int)dof_bit[i];
        int oct0 = (((bit0 >> 4) & 2) << 1) | ((bit0 >> 2) & 2) | ((bit0 & 2) >> 1);
        int cid  = n_c1++;
        c1_brick[cid] = a0;
        int q[8];
        int qh = 0, qt = 0;
        f2c1[i] = cid;
        q[qt++] = i;
        while (qh < qt) {
            int u = q[qh++];
            for (int e = af.row_ptr[u]; e < af.row_ptr[u + 1]; e++) {
                int v = af.col_idx[e];
                if (f2c1[v] >= 0 || dof_act[v] != a0) continue;
                double w_uv = af.val[e];
                if (w_uv < 0.25 * fmax(f_maxoff[u], f_maxoff[v])) continue;
                int bv = (int)dof_bit[v];
                int ov = (((bv >> 4) & 2) << 1) | ((bv >> 2) & 2) | ((bv & 2) >> 1);
                if (ov == oct0 && qt < 8) {
                    f2c1[v] = cid;
                    q[qt++] = v;
                }
            }
        }
    }
    free(f_maxoff);
    free(cell_dof);
    free(dof_act);
    free(dof_bit);

    CpdeCsrGraph ac1;
    if (!cpde_build_galerkin_csr(&af, f2c1, n_c1, &ac1)) {
        free(f2c1); free(c1_brick); free(neu_offs); free(neu_nodes);
        cpde_csr_free(&af); free(b_vec); free(x_vec);
        return 0.0;
    }

    /* Level 2 Coarsening: AMG Strong-Connection Aggregates inside the same `4x4x4` Brick! */
    int*    c1_to_c2  = (int*)malloc((size_t)(n_c1 > 0 ? n_c1 : 1) * sizeof(int));
    int*    c2_sbrick = (int*)malloc((size_t)(n_c1 > 0 ? n_c1 : 1) * sizeof(int));
    double* c1_maxoff = (double*)calloc((size_t)(n_c1 > 0 ? n_c1 : 1), sizeof(double));
    for (int c = 0; c < n_c1; c++) {
        c1_to_c2[c] = -1;
        double mo = 0.0;
        for (int e = ac1.row_ptr[c]; e < ac1.row_ptr[c + 1]; e++) {
            if (ac1.val[e] > mo) mo = ac1.val[e];
        }
        c1_maxoff[c] = mo;
    }
    int n_c2 = 0;
    const int sbdim = (bdim + 1) >> 1;
    for (int c = 0; c < n_c1; c++) {
        if (c1_to_c2[c] >= 0) continue;
        int a0  = c1_brick[c];
        int bi0 = active_bricks[a0];
        int bz0 = bi0 / bd2, rem0 = bi0 - bz0 * bd2;
        int by0 = rem0 / bdim, bx0 = rem0 - by0 * bdim;
        int cid = n_c2++;
        c2_sbrick[cid] = (((bz0 >> 1) * sbdim) + (by0 >> 1)) * sbdim + (bx0 >> 1);
        int q[64];
        int qh = 0, qt = 0;
        c1_to_c2[c] = cid;
        q[qt++] = c;
        while (qh < qt) {
            int u = q[qh++];
            for (int e = ac1.row_ptr[u]; e < ac1.row_ptr[u + 1]; e++) {
                int v = ac1.col_idx[e];
                if (c1_to_c2[v] >= 0 || c1_brick[v] != a0) continue;
                if (ac1.val[e] < 0.25 * fmax(c1_maxoff[u], c1_maxoff[v])) continue;
                if (qt < 64) { c1_to_c2[v] = cid; q[qt++] = v; }
            }
        }
    }
    free(c1_maxoff);
    free(c1_brick);

    CpdeCsrGraph ac2;
    if (!cpde_build_galerkin_csr(&ac1, c1_to_c2, n_c2, &ac2)) {
        cpde_csr_free(&ac1); free(c1_to_c2); free(c2_sbrick); free(f2c1); free(neu_offs); free(neu_nodes);
        cpde_csr_free(&af); free(b_vec); free(x_vec);
        return 0.0;
    }

    /* Level 3 Coarsening: AMG Strong-Connection Aggregates inside `8x8x8` (`2x2x2`-brick) Super-Bricks! */
    int*    c2_to_c3  = (int*)malloc((size_t)(n_c2 > 0 ? n_c2 : 1) * sizeof(int));
    double* c2_maxoff = (double*)calloc((size_t)(n_c2 > 0 ? n_c2 : 1), sizeof(double));
    for (int c = 0; c < n_c2; c++) {
        c2_to_c3[c] = -1;
        double mo = 0.0;
        for (int e = ac2.row_ptr[c]; e < ac2.row_ptr[c + 1]; e++) {
            if (ac2.val[e] > mo) mo = ac2.val[e];
        }
        c2_maxoff[c] = mo;
    }
    int n_c3 = 0;
    for (int c = 0; c < n_c2; c++) {
        if (c2_to_c3[c] >= 0) continue;
        int sb0 = c2_sbrick[c];
        int cid = n_c3++;
        int q[64];
        int qh = 0, qt = 0;
        c2_to_c3[c] = cid;
        q[qt++] = c;
        while (qh < qt) {
            int u = q[qh++];
            for (int e = ac2.row_ptr[u]; e < ac2.row_ptr[u + 1]; e++) {
                int v = ac2.col_idx[e];
                if (c2_to_c3[v] >= 0 || c2_sbrick[v] != sb0) continue;
                if (ac2.val[e] < 0.25 * fmax(c2_maxoff[u], c2_maxoff[v])) continue;
                if (qt < 64) { c2_to_c3[v] = cid; q[qt++] = v; }
            }
        }
    }
    free(c2_maxoff);
    free(c2_sbrick);

    CpdeCsrGraph ac3;
    if (!cpde_build_galerkin_csr(&ac2, c2_to_c3, n_c3, &ac3)) {
        cpde_csr_free(&ac2); cpde_csr_free(&ac1);
        free(c2_to_c3); free(c1_to_c2); free(f2c1); free(neu_offs); free(neu_nodes);
        cpde_csr_free(&af); free(b_vec); free(x_vec);
        return 0.0;
    }

    /* Allocate PCG + 4-Level Palindrome-Symmetric AMG V-cycle vectors */
    double* r_vec  = (double*)malloc((size_t)n_dofs * sizeof(double));
    double* z_vec  = (double*)malloc((size_t)n_dofs * sizeof(double));
    double* p_vec  = (double*)malloc((size_t)n_dofs * sizeof(double));
    double* ap_vec = (double*)malloc((size_t)n_dofs * sizeof(double));
    double* r1_vec = (double*)malloc((size_t)(n_c1 > 0 ? n_c1 : 1) * sizeof(double));
    double* e1_vec = (double*)malloc((size_t)(n_c1 > 0 ? n_c1 : 1) * sizeof(double));
    double* r2_vec = (double*)malloc((size_t)(n_c2 > 0 ? n_c2 : 1) * sizeof(double));
    double* e2_vec = (double*)malloc((size_t)(n_c2 > 0 ? n_c2 : 1) * sizeof(double));
    double* r3_vec = (double*)malloc((size_t)(n_c3 > 0 ? n_c3 : 1) * sizeof(double));
    double* e3_vec = (double*)malloc((size_t)(n_c3 > 0 ? n_c3 : 1) * sizeof(double));

    double max_r = 0.0;
    int iters_done = 0;

    if (r_vec && z_vec && p_vec && ap_vec && r1_vec && e1_vec && r2_vec && e2_vec && r3_vec && e3_vec) {
        /* Initial residual `r = b - A x` */
        for (int i = 0; i < n_dofs; i++) {
            double ax = af.diag[i] * x_vec[i];
            for (int e = af.row_ptr[i]; e < af.row_ptr[i + 1]; e++) ax -= af.val[e] * x_vec[af.col_idx[e]];
            double ri = b_vec[i] - ax;
            r_vec[i] = ri;
            if (fabs(ri) > max_r) max_r = fabs(ri);
        }

        const int nit = (max_iters > 0) ? max_iters : 40;
        if (!(tol > 0.0 && max_r <= tol) && max_r > 1e-30) {
            #define CPDE_APPLY_MGCG_PRECOND() \
                do { \
                    memset(z_vec, 0, (size_t)n_dofs * sizeof(double)); \
                    cpde_csr_gs_forward(&af, r_vec, z_vec, 2); \
                    cpde_csr_restrict_res(&af, r_vec, z_vec, f2c1, n_c1, r1_vec); \
                    memset(e1_vec, 0, (size_t)n_c1 * sizeof(double)); \
                    cpde_csr_gs_forward(&ac1, r1_vec, e1_vec, 2); \
                    cpde_csr_restrict_res(&ac1, r1_vec, e1_vec, c1_to_c2, n_c2, r2_vec); \
                    memset(e2_vec, 0, (size_t)n_c2 * sizeof(double)); \
                    cpde_csr_gs_forward(&ac2, r2_vec, e2_vec, 2); \
                    cpde_csr_restrict_res(&ac2, r2_vec, e2_vec, c2_to_c3, n_c3, r3_vec); \
                    memset(e3_vec, 0, (size_t)n_c3 * sizeof(double)); \
                    for (int _csw = 0; _csw < 28; _csw++) { \
                        cpde_csr_gs_forward(&ac3, r3_vec, e3_vec, 1); \
                        cpde_csr_gs_backward(&ac3, r3_vec, e3_vec, 1); \
                    } \
                    for (int _c2 = 0; _c2 < n_c2; _c2++) e2_vec[_c2] += e3_vec[c2_to_c3[_c2]]; \
                    cpde_csr_gs_backward(&ac2, r2_vec, e2_vec, 2); \
                    for (int _c1 = 0; _c1 < n_c1; _c1++) e1_vec[_c1] += e2_vec[c1_to_c2[_c1]]; \
                    cpde_csr_gs_backward(&ac1, r1_vec, e1_vec, 2); \
                    for (int _i = 0; _i < n_dofs; _i++) z_vec[_i] += e1_vec[f2c1[_i]]; \
                    cpde_csr_gs_backward(&af, r_vec, z_vec, 2); \
                    for (int _nc = 0; _nc < n_neu_comps; _nc++) { \
                        int _cb = neu_offs[_nc], _ce = neu_offs[_nc + 1]; \
                        double _zm = 0.0; \
                        for (int _k = _cb; _k < _ce; _k++) _zm += z_vec[neu_nodes[_k]]; \
                        _zm /= (double)(_ce - _cb); \
                        for (int _k = _cb; _k < _ce; _k++) z_vec[neu_nodes[_k]] -= _zm; \
                    } \
                } while (0)

            CPDE_APPLY_MGCG_PRECOND();
            double rz = 0.0;
            for (int i = 0; i < n_dofs; i++) {
                p_vec[i] = z_vec[i];
                rz += r_vec[i] * z_vec[i];
            }

            for (int it = 1; it <= nit; it++) {
                double pAp = 0.0;
                for (int i = 0; i < n_dofs; i++) {
                    double s = af.diag[i] * p_vec[i];
                    for (int e = af.row_ptr[i]; e < af.row_ptr[i + 1]; e++) s -= af.val[e] * p_vec[af.col_idx[e]];
                    ap_vec[i] = s;
                    pAp += p_vec[i] * s;
                }
                if (pAp <= 1e-30 || rz <= 1e-30) break;

                double alpha_cg = rz / pAp;
                max_r = 0.0;
                for (int i = 0; i < n_dofs; i++) {
                    x_vec[i] += alpha_cg * p_vec[i];
                    r_vec[i] -= alpha_cg * ap_vec[i];
                    double ar = fabs(r_vec[i]);
                    if (ar > max_r) max_r = ar;
                }
                iters_done = it;
                if ((tol > 0.0 && max_r <= tol) || it == nit) break;

                CPDE_APPLY_MGCG_PRECOND();
                double rz_new = 0.0;
                for (int i = 0; i < n_dofs; i++) rz_new += r_vec[i] * z_vec[i];
                if (rz_new <= 1e-30) break;
                double beta_cg = rz_new / rz;
                for (int i = 0; i < n_dofs; i++) p_vec[i] = z_vec[i] + beta_cg * p_vec[i];
                rz = rz_new;
            }
            #undef CPDE_APPLY_MGCG_PRECOND
        }

        for (int nc = 0; nc < n_neu_comps; nc++) {
            int cb = neu_offs[nc], ce = neu_offs[nc + 1];
            double xm = 0.0;
            for (int k = cb; k < ce; k++) xm += x_vec[neu_nodes[k]];
            xm /= (double)(ce - cb);
            for (int k = cb; k < ce; k++) x_vec[neu_nodes[k]] -= xm;
        }
    }

    /* Scatter converged `x_vec` back into `phi_buf` and sync `dst_sync_buf` */
    int wr_id = 0;
    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        if (bi < 0 || bi >= nb) continue;
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        const uint32_t* hdr8 = &headers[(size_t)pid * 8u];
        size_t sbase = (size_t)pid * (size_t)n_ch * 64u;
        for (int bit = 0; bit < 64; bit++) {
            bool is_sol = cpde_hdr_bit(hdr8, 2, bit);
            if (is_sol && !conj_phi) continue;
            int m_me = (int)mat_pool[(size_t)pid * 64u + (size_t)bit];
            if (lut_mode == 1 && cpde_lut_is_dirichlet(mat_lut, m_me)) continue;
            float t_me = (temp_ch >= 0)
                ? ((!is_sol || conj_tmp) ? phi_buf[sbase + (size_t)temp_ch * 64u + (size_t)bit] : 0.0f)
                : 295.0f;
            double sig_me = coeff_scale;
            if (lut_mode == 1) sig_me *= (double)cpde_lut_sigma(mat_lut, m_me, t_me);
            else if (lut_mode == 2) sig_me *= (double)cpde_lut_kappa(mat_lut, m_me);
            if (lut_mode != 0 && sig_me <= 1e-7 && alpha_pos <= 1e-10) continue;
            phi_buf[sbase + (size_t)phi_ch * 64u + (size_t)bit] = (float)x_vec[wr_id++];
        }
    }
    cpde_sync_active_channel_c(dir, phi_buf, dst_sync_buf, n_ch, active_bricks, n_active, phi_ch);
    if (out_iters) *out_iters = iters_done;

    free(r_vec); free(z_vec); free(p_vec); free(ap_vec);
    free(r1_vec); free(e1_vec); free(r2_vec); free(e2_vec); free(r3_vec); free(e3_vec);
    cpde_csr_free(&ac3); cpde_csr_free(&ac2); cpde_csr_free(&ac1); cpde_csr_free(&af);
    free(c2_to_c3); free(c1_to_c2); free(f2c1); free(neu_offs); free(neu_nodes);
    free(b_vec); free(x_vec);
    return max_r;
}

/* Check whether all `1`-bits of a 64-bit conductive mask inside a `4x4x4` brick form ONE 6-connected component! */
static inline bool cpde_brick_mask64_connected(uint64_t mask) {
    if (mask == 0ull) return false;
    int first = 0;
    while (((mask >> first) & 1ull) == 0ull) first++;
    uint64_t vis = 1ull << first;
    uint64_t frontier = vis;
    const uint64_t not_x0 = 0xEEEEEEEEEEEEEEEEull; /* lx != 0 */
    const uint64_t not_x3 = 0x7777777777777777ull; /* lx != 3 */
    const uint64_t not_y0 = 0xFFF0FFF0FFF0FFF0ull; /* ly != 0 */
    const uint64_t not_y3 = 0x0FFF0FFF0FFF0FFFull; /* ly != 3 */
    while (frontier != 0ull) {
        uint64_t nxt = ((frontier & not_x3) << 1) | ((frontier & not_x0) >> 1)
                     | ((frontier & not_y3) << 4) | ((frontier & not_y0) >> 4)
                     | (frontier << 16)           | (frontier >> 16);
        nxt &= (mask & ~vis);
        vis |= nxt;
        frontier = nxt;
    }
    return (vis == mask);
}

static inline bool cpde_brick_faces_connected64(uint64_t m_me, uint64_t m_nb, int d) {
    switch (d) {
        case 0: return (((m_me & 0x8888888888888888ull) >> 3) & (m_nb & 0x1111111111111111ull)) != 0ull; /* +X */
        case 1: return (((m_me & 0x1111111111111111ull) << 3) & (m_nb & 0x8888888888888888ull)) != 0ull; /* -X */
        case 2: return (((m_me & 0xF000F000F000F000ull) >> 12) & (m_nb & 0x000F000F000F000Full)) != 0ull; /* +Y */
        case 3: return (((m_me & 0x000F000F000F000Full) << 12) & (m_nb & 0xF000F000F000F000ull)) != 0ull; /* -Y */
        case 4: return ((m_me >> 48) & (m_nb & 0x000000000000FFFFull)) != 0ull; /* +Z */
        default: return (((m_me & 0x000000000000FFFFull) << 48) & m_nb) != 0ull; /* -Z */
    }
}

static inline void cpde_rk3_copy_live_f32_c(
    const uint32_t* dir, int nb, const float* src_f, float* dst_c, int n_ch
) {
    const size_t slot_floats = (size_t)n_ch * 64u;
    const size_t slot_bytes  = slot_floats * sizeof(float);
    for (int bi = 0; bi < nb; bi++) {
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        size_t off = (size_t)(sl & CPDE_PAYLOAD30) * slot_floats;
        memcpy(&dst_c[off], &src_f[off], slot_bytes);
    }
}

static inline void cpde_rk3_copy_live_f16_c(
    const uint32_t* dir, int nb, const uint32_t* src_h, uint32_t* dst_c, int n_ch
) {
    const int n_pairs = (n_ch + 1) >> 1;
    const size_t slot_words = (size_t)n_pairs * 64u;
    const size_t slot_bytes = slot_words * sizeof(uint32_t);
    for (int bi = 0; bi < nb; bi++) {
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        size_t off = (size_t)(sl & CPDE_PAYLOAD30) * slot_words;
        memcpy(&dst_c[off], &src_h[off], slot_bytes);
    }
}

static inline void cpde_helmholtz_coarse_correct_c(
    const uint32_t* dir, const uint32_t* headers, float* phi_buf,
    const uint8_t* mat_pool, const uint8_t* sdf_pool, const float* mat_lut,
    int bdim, int n_ch, int wall_mode, const int* active_bricks, int n_active,
    int phi_ch, int rhs_ch, int temp_ch, int lut_mode,
    float helm_alpha, float coeff_scale, float cell_h, int coarse_sweeps
) {
    const int nb = bdim * bdim * bdim;
    const int bd2 = bdim * bdim;
    const float inv_h2 = 1.0f / (cell_h * cell_h);
    const float h_coarse2 = (4.0f * cell_h) * (4.0f * cell_h);
    const float alpha_pos = fmaxf(0.0f, helm_alpha);

    float*    c_rhs  = (float*)calloc((size_t)nb, sizeof(float));
    float*    c_sig  = (float*)calloc((size_t)nb, sizeof(float));
    float*    c_vol  = (float*)calloc((size_t)nb, sizeof(float));
    float*    c_err  = (float*)calloc((size_t)nb, sizeof(float));
    uint8_t*  c_dir  = (uint8_t*)calloc((size_t)nb, sizeof(uint8_t));
    uint64_t* c_mask = (uint64_t*)calloc((size_t)nb, sizeof(uint64_t));
    if (!c_rhs || !c_sig || !c_vol || !c_err || !c_dir || !c_mask) {
        free(c_rhs); free(c_sig); free(c_vol); free(c_err); free(c_dir); free(c_mask);
        return;
    }

    float apron_u_stk[CPDE_STACK_CH][CPDE_APRON_VOX];
    float (*apron_u)[CPDE_APRON_VOX] = (n_ch <= CPDE_STACK_CH)
        ? apron_u_stk
        : (float (*)[CPDE_APRON_VOX])malloc((size_t)n_ch * CPDE_APRON_VOX * sizeof(float));
    if (!apron_u) {
        free(c_rhs); free(c_sig); free(c_vol); free(c_err); free(c_dir); free(c_mask);
        return;
    }
    uint8_t apron_sol[CPDE_APRON_VOX];
    uint8_t apron_mat[CPDE_APRON_VOX];
    float apron_sdf[CPDE_APRON_VOX];

    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        int bz = bi / bd2, rem = bi - bz * bd2;
        int by = rem / bdim, bx = rem - by * bdim;
        cpde_load_apron6_sdf(dir, headers, phi_buf, mat_pool, sdf_pool, bdim, n_ch, wall_mode,
                             bx, by, bz, apron_u, apron_sol, apron_mat, apron_sdf);

        double r_sum = 0.0, s_sum = 0.0, vol_sum = 0.0;
        int open_cnt = 0;
        bool has_pin = false;
        uint64_t bmask = 0ull;

        for (int lz = 0; lz < 4; lz++) {
            int sz = lz + 1;
            for (int ly = 0; ly < 4; ly++) {
                int sy = ly + 1;
                for (int lx = 0; lx < 4; lx++) {
                    int sx = lx + 1;
                    int bit = cpde_local_bit(lx, ly, lz);
                    int ic = cpde_apron_idx(sx, sy, sz);
                    if (apron_sol[ic]) continue;
                    int m_me = (int)apron_mat[ic];
                    if (lut_mode == 1 && cpde_lut_is_dirichlet(mat_lut, m_me)) {
                        has_pin = true;
                        bmask |= (1ull << bit);
                        continue;
                    }

                    float t_me = (temp_ch >= 0) ? apron_u[temp_ch][ic] : 295.0f;
                    float sig_me = coeff_scale;
                    if (lut_mode == 1) sig_me *= cpde_lut_sigma(mat_lut, m_me, t_me);
                    else if (lut_mode == 2) sig_me *= cpde_lut_kappa(mat_lut, m_me);
                    if (lut_mode != 0 && sig_me <= 1e-7f && alpha_pos <= 1e-8f) continue;

                    bmask |= (1ull << bit);
                    float d_me = apron_sdf[ic];
                    float beta_me = cpde_cut_vol(0u, d_me);
                    const int nb6[6] = {
                        cpde_apron_idx(sx + 1, sy, sz), cpde_apron_idx(sx - 1, sy, sz),
                        cpde_apron_idx(sx, sy + 1, sz), cpde_apron_idx(sx, sy - 1, sz),
                        cpde_apron_idx(sx, sy, sz + 1), cpde_apron_idx(sx, sy, sz - 1)
                    };
                    float lap = 0.0f;
                    for (int d = 0; d < 6; d++) {
                        int inb = nb6[d];
                        if (apron_sol[inb]) continue;
                        float ap_f = cpde_cut_aperture(0u, d_me, 0u, apron_sdf[inb]);
                        if (ap_f <= 1e-7f) continue;
                        float wf = coeff_scale;
                        if (lut_mode != 0) {
                            int m_nb = (int)apron_mat[inb];
                            float t_nb = (temp_ch >= 0) ? apron_u[temp_ch][inb] : 295.0f;
                            float sig_nb = coeff_scale;
                            if (lut_mode == 1) sig_nb *= cpde_lut_is_dirichlet(mat_lut, m_nb) ? 1.0f : cpde_lut_sigma(mat_lut, m_nb, t_nb);
                            else sig_nb *= cpde_lut_kappa(mat_lut, m_nb);
                            if (sig_nb <= 1e-7f || sig_me <= 1e-7f) continue;
                            wf = (2.0f * sig_me * sig_nb) / (sig_me + sig_nb);
                        }
                        lap += (ap_f * wf) * (apron_u[phi_ch][inb] - apron_u[phi_ch][ic]);
                    }
                    float rhs_v = (rhs_ch >= 0) ? apron_u[rhs_ch][ic] : 0.0f;
                    float phi_c = apron_u[phi_ch][ic];
                    r_sum += (double)(beta_me * (rhs_v - alpha_pos * phi_c) + lap * inv_h2);
                    s_sum += (double)(beta_me * sig_me);
                    vol_sum += (double)beta_me;
                    open_cnt++;
                }
            }
        }
        c_mask[bi] = bmask;
        if (has_pin) {
            c_dir[bi] = 2u; c_sig[bi] = 1.0f; c_vol[bi] = 1.0f; c_rhs[bi] = 0.0f;
        } else if (open_cnt > 0 && vol_sum > 1.0e-5 && cpde_brick_mask64_connected(bmask)) {
            /* Cut-cell & 1-voxel-wire-safe coarse restriction: include any brick whose conductive
             * cells form a single connected component, and gate inter-brick coupling on shared open faces! */
            float vfrac = (float)(vol_sum * (1.0 / 64.0));
            c_dir[bi] = 1u;
            c_vol[bi] = vfrac;
            c_rhs[bi] = (float)(r_sum * (1.0 / 64.0));
            c_sig[bi] = (float)(s_sum * (1.0 / 64.0));
        }
    }

    const int sweeps = (coarse_sweeps > 1) ? coarse_sweeps : 24;
    for (int sw = 0; sw < sweeps; sw++) {
        for (int bz = 0; bz < bdim; bz++) {
            for (int by = 0; by < bdim; by++) {
                for (int bx = 0; bx < bdim; bx++) {
                    int bi = (bz * bdim + by) * bdim + bx;
                    if (c_dir[bi] != 1u) continue;
                    float sm = c_sig[bi];
                    float diag_c = alpha_pos * h_coarse2 * c_vol[bi];
                    if (sm <= 1e-7f && diag_c <= 1e-8f) continue;

                    const int dx6[6] = {1, -1, 0, 0, 0, 0};
                    const int dy6[6] = {0, 0, 1, -1, 0, 0};
                    const int dz6[6] = {0, 0, 0, 0, 1, -1};
                    float wsum = 0.0f, esum = 0.0f;
                    for (int d = 0; d < 6; d++) {
                        int nx = bx + dx6[d], ny = by + dy6[d], nz = bz + dz6[d];
                        bool oob = (nx < 0 || nx >= bdim || ny < 0 || ny >= bdim || nz < 0 || nz >= bdim);
                        if (oob) {
                            if (wall_mode == 0) {
                                nx = cpde_wrap_coord(nx, bdim);
                                ny = cpde_wrap_coord(ny, bdim);
                                nz = cpde_wrap_coord(nz, bdim);
                            } else if (wall_mode == 2) {
                                wsum += sm; continue;
                            } else {
                                continue;
                            }
                        }
                        int nbi = (nz * bdim + ny) * bdim + nx;
                        if (c_dir[nbi] == 0u) {
                            if (dir[nbi] == 0u && lut_mode == 0 && alpha_pos <= 1e-8f &&
                                cpde_brick_faces_connected64(c_mask[bi], ~0ull, d)) {
                                wsum += sm;
                            }
                            continue;
                        }
                        if (!cpde_brick_faces_connected64(c_mask[bi], c_mask[nbi], d)) continue;
                        float sn = c_sig[nbi];
                        if (sn <= 1e-7f || sm <= 1e-7f) continue;
                        float wf = (2.0f * sm * sn) / (sm + sn);
                        wsum += wf;
                        esum += wf * c_err[nbi];
                    }
                    float denom = diag_c + wsum;
                    if (denom > 1e-8f) {
                        float gs = (esum + h_coarse2 * c_rhs[bi]) / denom;
                        c_err[bi] = 0.25f * c_err[bi] + 0.75f * gs;
                    }
                }
            }
        }
    }

    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        if (c_dir[bi] != 1u) continue;
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        const uint32_t* hdr8 = &headers[(size_t)pid * 8u];
        float* fphi = &phi_buf[((size_t)pid * (size_t)n_ch + (size_t)phi_ch) * 64u];
        float corr = 0.85f * c_err[bi];
        for (int bit = 0; bit < 64; bit++) {
            if (cpde_hdr_bit(hdr8, 2, bit)) continue;
            int m = (int)mat_pool[(size_t)pid * 64u + (size_t)bit];
            if (lut_mode == 1 && cpde_lut_is_dirichlet(mat_lut, m)) continue;
            float t_cell = (temp_ch >= 0) ? phi_buf[((size_t)pid * (size_t)n_ch + (size_t)temp_ch) * 64u + (size_t)bit] : 0.0f;
            if (lut_mode == 1 && cpde_lut_sigma(mat_lut, m, t_cell) <= 1e-7f && alpha_pos <= 1e-8f) continue;
            fphi[bit] += corr;
        }
    }

    if (apron_u != apron_u_stk) free(apron_u);
    free(c_rhs); free(c_sig); free(c_vol); free(c_err); free(c_dir); free(c_mask);
}

/* Query global material ID of voxel `(vx, vy, vz)` (handling `FOLD_BIT` solid folded bricks!) */
static inline int cpde_get_voxel_mat_global(
    const uint32_t* dir, const uint8_t* mat_pool, int bdim, int wall_mode, int vx, int vy, int vz
) {
    int gvox = bdim * 4;
    if (vx < 0 || vx >= gvox || vy < 0 || vy >= gvox || vz < 0 || vz >= gvox) {
        return (wall_mode == 1) ? 1 : 0;
    }
    int bi = ((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2);
    uint32_t sl = dir[bi];
    if (sl == 0u) return 0;
    if ((sl & CPDE_FOLD_BIT) != 0u) {
        uint32_t pay = sl & CPDE_PAYLOAD30;
        return ((pay & 0x3FFF0000u) == CPDE_SOLID_FOLD_TAG) ? (int)(pay & 0xFFu) : 0;
    }
    uint32_t pid = sl & CPDE_PAYLOAD30;
    int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
    return (int)mat_pool[(size_t)pid * 64u + (size_t)bit];
}

/* LUT-weighted laminate thin-wall rupture scanner:
 * Integrates `eff_strength = sum_{step=1..thick} mat_lut[mat_step].tensile_scale` along outward normal,
 * blowing out walls where `P / eff_strength > tensile_limit` (so brittle Glass viewports blow before Titanium!). */
static inline int cpde_scan_thin_wall_ruptures_lut_ex(
    const uint32_t* dir, const uint32_t* headers, const float* src_f,
    const uint8_t* mat_pool, const float* mat_lut, const float* fold_pal,
    int bdim, int n_ch, int wall_mode,
    int p_or_rho_ch, int temp_ch, double r_gas, double tensile_limit, int max_thickness,
    int x0, int x1, int y0, int y1, int z0, int z1,
    int* out_xyz3, int max_out
) {
    if (max_out <= 0) return 0;
    const int gvox = bdim * 4;
    const int mth = (max_thickness < 1) ? 1 : ((max_thickness > 16) ? 16 : max_thickness);
    const int dx6[6] = {1, -1, 0, 0, 0, 0};
    const int dy6[6] = {0, 0, 1, -1, 0, 0};
    const int dz6[6] = {0, 0, 0, 0, 1, -1};

    double* best_stress = (double*)calloc((size_t)max_out, sizeof(double));
    int n_found = 0;

    int xa = (x0 < 0) ? 0 : x0, xb = (x1 >= gvox) ? (gvox - 1) : x1;
    int ya = (y0 < 0) ? 0 : y0, yb = (y1 >= gvox) ? (gvox - 1) : y1;
    int za = (z0 < 0) ? 0 : z0, zb = (z1 >= gvox) ? (gvox - 1) : z1;

    for (int vz = za; vz <= zb; vz++) {
        for (int vy = ya; vy <= yb; vy++) {
            for (int vx = xa; vx <= xb; vx++) {
                int bi = ((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2);
                uint32_t sl = dir[bi];
                if (sl == 0u) continue;
                double p_val = 0.0;
                if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    if ((pay & CPDE_FOLD_TAG_MASK) == CPDE_STATE_FOLD_TAG) {
                        p_val = (double)cpde_eval_pressure_fold(fold_pal, n_ch, (int)(pay & 0x3Fu), p_or_rho_ch, temp_ch, (float)r_gas);
                    } else {
                        continue;
                    }
                } else {
                    uint32_t pid = sl & CPDE_PAYLOAD30;
                    int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                    if (cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit)) continue;
                    p_val = (double)cpde_eval_pressure_cell(src_f, n_ch, pid, bit, p_or_rho_ch, temp_ch, (float)r_gas);
                }
                if (p_val <= 1e-8) continue;

                for (int d = 0; d < 6; d++) {
                    int wx = vx + dx6[d], wy = vy + dy6[d], wz = vz + dz6[d];
                    if (!cpde_is_voxel_solid_global(dir, headers, bdim, wall_mode, wx, wy, wz)) continue;

                    int m0 = cpde_get_voxel_mat_global(dir, mat_pool, bdim, wall_mode, wx, wy, wz);
                    double eff_strength = (double)cpde_lut_tensile(mat_lut, m0);
                    int thick = 1;
                    while (thick <= mth) {
                        int px = vx + dx6[d] * (thick + 1);
                        int py = vy + dy6[d] * (thick + 1);
                        int pz = vz + dz6[d] * (thick + 1);
                        if (!cpde_is_voxel_solid_global(dir, headers, bdim, wall_mode, px, py, pz)) break;
                        int mp = cpde_get_voxel_mat_global(dir, mat_pool, bdim, wall_mode, px, py, pz);
                        eff_strength += (double)cpde_lut_tensile(mat_lut, mp);
                        thick++;
                    }
                    double stress = p_val / fmax(1e-4, eff_strength);
                    if (stress <= tensile_limit) continue;

                    bool dup = false;
                    for (int k = 0; k < n_found; k++) {
                        if (out_xyz3[k * 3 + 0] == wx && out_xyz3[k * 3 + 1] == wy && out_xyz3[k * 3 + 2] == wz) {
                            if (stress > best_stress[k]) best_stress[k] = stress;
                            dup = true; break;
                        }
                    }
                    if (dup) continue;

                    if (n_found < max_out) {
                        int ins = n_found++;
                        best_stress[ins] = stress;
                        out_xyz3[ins * 3 + 0] = wx; out_xyz3[ins * 3 + 1] = wy; out_xyz3[ins * 3 + 2] = wz;
                    } else {
                        int min_i = 0;
                        for (int k = 1; k < max_out; k++) {
                            if (best_stress[k] < best_stress[min_i]) min_i = k;
                        }
                        if (stress > best_stress[min_i]) {
                            best_stress[min_i] = stress;
                            out_xyz3[min_i * 3 + 0] = wx; out_xyz3[min_i * 3 + 1] = wy; out_xyz3[min_i * 3 + 2] = wz;
                        }
                    }
                }
            }
        }
    }
    free(best_stress);
    return n_found;
}

static inline int cpde_scan_thin_wall_ruptures_lut_c(
    const uint32_t* dir, const uint32_t* headers, const float* src_f,
    const uint8_t* mat_pool, const float* mat_lut,
    int bdim, int n_ch, int wall_mode,
    int p_or_rho_ch, int temp_ch, double r_gas, double tensile_limit, int max_thickness,
    int x0, int x1, int y0, int y1, int z0, int z1,
    int* out_xyz3, int max_out
) {
    return cpde_scan_thin_wall_ruptures_lut_ex(dir, headers, src_f, mat_pool, mat_lut, NULL,
                                               bdim, n_ch, wall_mode, p_or_rho_ch, temp_ch, r_gas,
                                               tensile_limit, max_thickness, x0, x1, y0, y1, z0, z1, out_xyz3, max_out);
}

/* Continuous Moving-Wall Normal Velocity & Adiabatic `P dV` Boundary Condition (`u_wall . n != 0`)!
 * For every open fluid cell bordering a solid voxel inside `[x0..x1]x[y0..y1]x[z0..z1]`:
 *   `u_w(r_f) = v_lin + omega_ang x (r_f - com)`
 *   Projects normal fluid velocity `(vx, vy, vz)` onto `u_n = u_w . n_wall_to_fluid`,
 *   and applies sub-voxel adiabatic compression work `dT = (gamma - 1) * T * (u_n * dt / h)`! */
static inline int cpde_inject_moving_wall_c(
    const uint32_t* dir, const uint32_t* headers, float* buf_f,
    int bdim, int n_ch, int wall_mode,
    int x0, int x1, int y0, int y1, int z0, int z1,
    double vlin_x, double vlin_y, double vlin_z,
    double omg_x, double omg_y, double omg_z,
    double com_x, double com_y, double com_z,
    int rho_ch, int temp_ch, int vx_ch, int vy_ch, int vz_ch,
    double gamma_gas, double cell_h, double dt
) {
    const int gvox = bdim * 4;
    const int dx6[6] = {1, -1, 0, 0, 0, 0};
    const int dy6[6] = {0, 0, 1, -1, 0, 0};
    const int dz6[6] = {0, 0, 0, 0, 1, -1};
    int xa = (x0 - 1 < 0) ? 0 : (x0 - 1), xb = (x1 + 1 >= gvox) ? (gvox - 1) : (x1 + 1);
    int ya = (y0 - 1 < 0) ? 0 : (y0 - 1), yb = (y1 + 1 >= gvox) ? (gvox - 1) : (y1 + 1);
    int za = (z0 - 1 < 0) ? 0 : (z0 - 1), zb = (z1 + 1 >= gvox) ? (gvox - 1) : (z1 + 1);
    int touched = 0;

    for (int vz = za; vz <= zb; vz++) {
        for (int vy = ya; vy <= yb; vy++) {
            for (int vx = xa; vx <= xb; vx++) {
                int bi = ((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2);
                uint32_t sl = dir[bi];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                if (cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit)) continue;
                size_t sbase = (size_t)pid * (size_t)n_ch * 64u;

                for (int d = 0; d < 6; d++) {
                    int swx = vx + dx6[d], swy = vy + dy6[d], swz = vz + dz6[d];
                    if (swx < x0 || swx > x1 || swy < y0 || swy > y1 || swz < z0 || swz > z1) continue;
                    if (!cpde_is_voxel_solid_global(dir, headers, bdim, wall_mode, swx, swy, swz)) continue;

                    /* Outward normal pointing FROM solid wall `(swx,swy,swz)` INTO fluid cell `(vx,vy,vz)` is `-d6`! */
                    double nx = -(double)dx6[d], ny = -(double)dy6[d], nz = -(double)dz6[d];
                    double rx = ((double)vx + 0.5 + 0.5 * (double)dx6[d]) * cell_h - com_x;
                    double ry = ((double)vy + 0.5 + 0.5 * (double)dy6[d]) * cell_h - com_y;
                    double rz = ((double)vz + 0.5 + 0.5 * (double)dz6[d]) * cell_h - com_z;

                    double uwx = vlin_x + (omg_y * rz - omg_z * ry);
                    double uwy = vlin_y + (omg_z * rx - omg_x * rz);
                    double uwz = vlin_z + (omg_x * ry - omg_y * rx);
                    double un  = uwx * nx + uwy * ny + uwz * nz;

                    if (vx_ch >= 0 && vy_ch >= 0 && vz_ch >= 0) {
                        float* pvx = &buf_f[sbase + (size_t)vx_ch * 64u + (size_t)bit];
                        float* pvy = &buf_f[sbase + (size_t)vy_ch * 64u + (size_t)bit];
                        float* pvz = &buf_f[sbase + (size_t)vz_ch * 64u + (size_t)bit];
                        double vfn = (double)(*pvx) * nx + (double)(*pvy) * ny + (double)(*pvz) * nz;
                        double dv  = un - vfn;
                        *pvx = (float)((double)(*pvx) + dv * nx);
                        *pvy = (float)((double)(*pvy) + dv * ny);
                        *pvz = (float)((double)(*pvz) + dv * nz);
                    }
                    if (un > 0.0 && temp_ch >= 0 && gamma_gas > 1.0) {
                        float* ptk = &buf_f[sbase + (size_t)temp_ch * 64u + (size_t)bit];
                        double comp = fmin(0.5, (un * dt) / fmax(1e-6, cell_h));
                        *ptk = (float)((double)(*ptk) * (1.0 + (gamma_gas - 1.0) * comp));
                    }
                    if (un > 0.0 && rho_ch >= 0 && vx_ch < 0) {
                        float* prho = &buf_f[sbase + (size_t)rho_ch * 64u + (size_t)bit];
                        double comp = fmin(0.5, (un * dt) / fmax(1e-6, cell_h));
                        *prho = (float)((double)(*prho) * (1.0 + comp));
                    }
                    touched++;
                }
            }
        }
    }
    return touched;
}

/* Cut-cell wall-safe trilinear evaluation of channel `ch` at continuous domain point `(wx, wy, wz)`!
 * Solid corner voxels (`is_solid == true`) are excluded from the 8-corner interpolation weights
 * (`sum(w_open * u) / sum(w_open)`) so solid bulkheads NEVER drag adjacent boundary fluid values toward 0! */
static inline double cpde_eval_trilinear_ex(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, const float* fold_pal,
    int bdim, int n_ch, int wall_mode, int ch,
    double ox, double oy, double oz, double cell_h,
    double wx, double wy, double wz
) {
    if (ch < 0 || ch >= n_ch || cell_h <= 1e-12) return 0.0;
    const int gvox = bdim * 4;
    double ux = ((wx - ox) / cell_h) - 0.5;
    double uy = ((wy - oy) / cell_h) - 0.5;
    double uz = ((wz - oz) / cell_h) - 0.5;
    int i0 = (int)floor(ux), j0 = (int)floor(uy), k0 = (int)floor(uz);
    double fx = ux - (double)i0, fy = uy - (double)j0, fz = uz - (double)k0;

    double w_sum = 0.0, v_sum = 0.0;
    for (int dz = 0; dz <= 1; dz++) {
        double wz_w = dz ? fz : (1.0 - fz);
        int vz_r = k0 + dz;
        for (int dy = 0; dy <= 1; dy++) {
            double wy_w = wz_w * (dy ? fy : (1.0 - fy));
            int vy_r = j0 + dy;
            for (int dx = 0; dx <= 1; dx++) {
                double w = wy_w * (dx ? fx : (1.0 - fx));
                if (w <= 0.0) continue;
                int vx_r = i0 + dx;
                bool oob = (vx_r < 0 || vx_r >= gvox || vy_r < 0 || vy_r >= gvox || vz_r < 0 || vz_r >= gvox);
                if (oob && wall_mode != 0) {
                    if (wall_mode == 1) continue; /* Solid box wall excluded from fluid average */
                    w_sum += w;                   /* Open `0.0` vacuum outside */
                    continue;
                }
                int vx = (wall_mode == 0) ? cpde_wrap_coord(vx_r, gvox) : vx_r;
                int vy = (wall_mode == 0) ? cpde_wrap_coord(vy_r, gvox) : vy_r;
                int vz = (wall_mode == 0) ? cpde_wrap_coord(vz_r, gvox) : vz_r;
                int bi = ((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2);
                uint32_t sl = dir[bi];
                if (sl == 0u) {
                    w_sum += w;
                } else if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    uint32_t tag = pay & CPDE_FOLD_TAG_MASK;
                    if (tag == CPDE_SOLID_FOLD_TAG) continue;
                    w_sum += w;
                    if (tag == CPDE_STATE_FOLD_TAG) {
                        if (fold_pal) v_sum += w * (double)fold_pal[(size_t)(pay & 0x3Fu) * (size_t)n_ch + (size_t)ch];
                    } else if (ch == 0) {
                        v_sum += w * ((double)(pay & 0xFFFFu) * (1.0 / 256.0));
                    }
                } else {
                    uint32_t pid = sl & CPDE_PAYLOAD30;
                    int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                    if (cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit)) continue;
                    w_sum += w;
                    v_sum += w * (double)src_f[((size_t)pid * (size_t)n_ch + (size_t)ch) * 64u + (size_t)bit];
                }
            }
        }
    }
    return (w_sum > 1e-12) ? (v_sum / w_sum) : 0.0;
}

static inline double cpde_eval_trilinear_c(
    const uint32_t* dir, const uint32_t* headers, const float* src_f,
    int bdim, int n_ch, int wall_mode, int ch,
    double ox, double oy, double oz, double cell_h,
    double wx, double wy, double wz
) {
    return cpde_eval_trilinear_ex(dir, headers, src_f, NULL, bdim, n_ch, wall_mode, ch, ox, oy, oz, cell_h, wx, wy, wz);
}

/* Activity / frontier-wake metric for channel `ch` at apron cell `ic`:
 *   - Classic mode (`fold_eps <= 0.0`): `|fin_v|` on open cells; deviation/change from `solid_amb` on solid cells!
 *   - Equilibrium-folding mode (`fold_eps > 0.0`): temporal change `8 * |fin_v - old_v|` + open-face spatial gradient
 *     `0.5 * max_{open nb6} |fin_v - u_nb|`, dropping to `0.0` in calm uniform pressurized rooms (`460 kPa, 298 K`)! */
static inline float cpde_eq_metric_c(
    float fin_v, int ch, int ic,
    const float (*ap_u)[CPDE_APRON8_VOX],
    const uint8_t ap_sol[CPDE_APRON8_VOX],
    const float* solid_amb,
    int ixp, int ixm, int iyp, int iym, int izp, int izm,
    float fold_eps
) {
    if (fold_eps <= 0.0f) {
        if (!ap_sol[ic]) return fabsf(fin_v);
        float amb = solid_amb ? solid_amb[ch] : 0.0f;
        float da  = fabsf(fin_v - amb);
        float dt  = 8.0f * fabsf(fin_v - ap_u[ch][ic]);
        return (dt > da) ? dt : da;
    }
    float dv = 8.0f * fabsf(fin_v - ap_u[ch][ic]);
    if (!ap_sol[ic]) {
        float g = 0.0f;
        if (!ap_sol[ixp]) { float d = fabsf(fin_v - ap_u[ch][ixp]); if (d > g) g = d; }
        if (!ap_sol[ixm]) { float d = fabsf(fin_v - ap_u[ch][ixm]); if (d > g) g = d; }
        if (!ap_sol[iyp]) { float d = fabsf(fin_v - ap_u[ch][iyp]); if (d > g) g = d; }
        if (!ap_sol[iym]) { float d = fabsf(fin_v - ap_u[ch][iym]); if (d > g) g = d; }
        if (!ap_sol[izp]) { float d = fabsf(fin_v - ap_u[ch][izp]); if (d > g) g = d; }
        if (!ap_sol[izm]) { float d = fabsf(fin_v - ap_u[ch][izm]); if (d > g) g = d; }
        dv += 0.5f * g;
    }
    return dv;
}

/* ============================================================================
 * v8 UPGRADES:
 *   1. Conservative Interface-Compressing Volume-of-Fluid (`div-vof`) Face Flux
 *   2. Inhomogeneous 3D Cut-Cell Godunov Quadratic Eikonal (`eikonal-solve`)
 *   3. Fast Physical-Space Mass & Center-of-Mass Reduction (`cpde_channel_com_c`)
 *   4. Quantized `PyramidBlas64` 32-Bit Voxel-Word Sync & Stefan Melt Codec
 * ============================================================================ */

static inline float cpde_vof_clamped(const float* q, const uint8_t* sol, int idx, float fallback) {
    return sol[idx] ? fallback : cpde_clamp(q[idx], 0.0f, 1.0f);
}

/* 3D Conservative Olsson-Kreiss / OpenFOAM Interface-Compressing VOF Face Flux across `(sxL,syL,szL) -> +axis`!
 * Requires `halo = 2` (`8x8x8` apron) so upwind `iL0`, downwind `iR1`, and transverse `±1` normals are all in-bounds. */
static inline float cpde_vof_face_flux(
    const float*   ap_q,
    const uint8_t* ap_sol,
    const float*   ap_sdf,
    int            adim,
    int            sxL,
    int            syL,
    int            szL,
    int            axis, /* 0 = X, 1 = Y, 2 = Z */
    float          vL,
    float          vR,
    float          cL,
    float          cR
) {
    const int dx = (axis == 0) ? 1 : 0;
    const int dy = (axis == 1) ? 1 : 0;
    const int dz = (axis == 2) ? 1 : 0;
    const int sxR = sxL + dx, syR = syL + dy, szR = szL + dz;
    const int iL  = cpde_apron_idx_d(adim, sxL, syL, szL);
    const int iR  = cpde_apron_idx_d(adim, sxR, syR, szR);
    if (ap_sol[iL] || ap_sol[iR]) return 0.0f;
    const float ap_f = ap_sdf ? cpde_cut_aperture(0u, ap_sdf[iL], 0u, ap_sdf[iR]) : 1.0f;

    const int iL0 = cpde_apron_idx_d(adim, sxL - dx, syL - dy, szL - dz);
    const int iR1 = cpde_apron_idx_d(adim, sxR + dx, syR + dy, szR + dz);
    const float aL = cpde_clamp(ap_q[iL], 0.0f, 1.0f);
    const float aR = cpde_clamp(ap_q[iR], 0.0f, 1.0f);
    const float vf = 0.5f * (vL + vR);

    float a_adv;
    if (vf >= 0.0f) {
        float sL = ap_sol[iL0] ? 0.0f : cpde_mc_lim(aL - cpde_clamp(ap_q[iL0], 0.0f, 1.0f), aR - aL);
        a_adv = cpde_clamp(aL + 0.5f * sL, 0.0f, 1.0f);
    } else {
        float sR = ap_sol[iR1] ? 0.0f : cpde_mc_lim(aR - aL, cpde_clamp(ap_q[iR1], 0.0f, 1.0f) - aR);
        a_adv = cpde_clamp(aR - 0.5f * sR, 0.0f, 1.0f);
    }
    const float f_adv = vf * a_adv;

    const float cf   = fmaxf(0.0f, 0.5f * (cL + cR));
    const float vabs = fabsf(vf);
    if (cf <= 1.0e-12f || vabs <= 1.0e-12f) return ap_f * f_adv;

    const int t1x = (axis == 0) ? 0 : 1, t1y = (axis == 0) ? 1 : 0, t1z = 0;
    const int t2x = 0, t2y = (axis == 2) ? 1 : 0, t2z = (axis == 2) ? 0 : 1;

    const float aLp1 = cpde_vof_clamped(ap_q, ap_sol, cpde_apron_idx_d(adim, sxL + t1x, syL + t1y, szL + t1z), aL);
    const float aLm1 = cpde_vof_clamped(ap_q, ap_sol, cpde_apron_idx_d(adim, sxL - t1x, syL - t1y, szL - t1z), aL);
    const float aRp1 = cpde_vof_clamped(ap_q, ap_sol, cpde_apron_idx_d(adim, sxR + t1x, syR + t1y, szR + t1z), aR);
    const float aRm1 = cpde_vof_clamped(ap_q, ap_sol, cpde_apron_idx_d(adim, sxR - t1x, syR - t1y, szR - t1z), aR);

    const float aLp2 = cpde_vof_clamped(ap_q, ap_sol, cpde_apron_idx_d(adim, sxL + t2x, syL + t2y, szL + t2z), aL);
    const float aLm2 = cpde_vof_clamped(ap_q, ap_sol, cpde_apron_idx_d(adim, sxL - t2x, syL - t2y, szL - t2z), aL);
    const float aRp2 = cpde_vof_clamped(ap_q, ap_sol, cpde_apron_idx_d(adim, sxR + t2x, syR + t2y, szR + t2z), aR);
    const float aRm2 = cpde_vof_clamped(ap_q, ap_sol, cpde_apron_idx_d(adim, sxR - t2x, syR - t2y, szR - t2z), aR);

    const float gd  = aR - aL;
    const float gt1 = 0.25f * ((aLp1 - aLm1) + (aRp1 - aRm1));
    const float gt2 = 0.25f * ((aLp2 - aLm2) + (aRp2 - aRm2));
    const float nd  = gd / sqrtf(gd * gd + gt1 * gt1 + gt2 * gt2 + 1.0e-10f);
    const float da  = (nd >= 0.0f) ? (aL * (1.0f - aR)) : (aR * (1.0f - aL));
    return ap_f * (f_adv + (cf * vabs * da) * nd);
}

/* 3D Inhomogeneous Cut-Cell Godunov Quadratic Causal Eikonal Step (`|grad u(x)| = cost_val`)!
 * Preserves `cpde_lut_is_dirichlet` seed voxels identically and relaxes `u <- min(u, T_godunov)`. */
static inline float cpde_op_eikonal_solve_d(
    const float*   ap_u,
    const uint8_t* ap_sol,
    const uint8_t* ap_mat,
    const float*   mat_lut,
    int            adim,
    int            sx,
    int            sy,
    int            sz,
    float          cell_h,
    float          cost_val,
    bool           allow_sol
) {
    const int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (!allow_sol && ap_sol[ic]) return 0.0f;
    const float uc = ap_u[ic];
    if (cpde_lut_is_dirichlet(mat_lut, (int)ap_mat[ic])) return uc;

    const float inf_v = 1.0e10f;
    const int ixp = cpde_apron_idx_d(adim, sx + 1, sy, sz), ixm = cpde_apron_idx_d(adim, sx - 1, sy, sz);
    const int iyp = cpde_apron_idx_d(adim, sx, sy + 1, sz), iym = cpde_apron_idx_d(adim, sx, sy - 1, sz);
    const int izp = cpde_apron_idx_d(adim, sx, sy, sz + 1), izm = cpde_apron_idx_d(adim, sx, sy, sz - 1);

    const float txp = (allow_sol || !ap_sol[ixp]) ? ap_u[ixp] : inf_v;
    const float txm = (allow_sol || !ap_sol[ixm]) ? ap_u[ixm] : inf_v;
    const float typ = (allow_sol || !ap_sol[iyp]) ? ap_u[iyp] : inf_v;
    const float tym = (allow_sol || !ap_sol[iym]) ? ap_u[iym] : inf_v;
    const float tzp = (allow_sol || !ap_sol[izp]) ? ap_u[izp] : inf_v;
    const float tzm = (allow_sol || !ap_sol[izm]) ? ap_u[izm] : inf_v;

    const float ax = fminf(txp, txm);
    const float ay = fminf(typ, tym);
    const float az = fminf(tzp, tzm);

    const float s0 = fminf(ax, ay), s1 = fmaxf(ax, ay);
    const float a1 = fminf(s0, az), t1 = fmaxf(s0, az);
    const float a2 = fminf(s1, t1), a3 = fmaxf(s1, t1);
    if (a1 >= 0.5e10f) return uc;

    const float w = fmaxf(1.0e-6f, cost_val) * cell_h;
    float t = a1 + w;
    if (t > a2) {
        float d2 = 2.0f * w * w - (a2 - a1) * (a2 - a1);
        t = 0.5f * (a1 + a2 + sqrtf(fmaxf(0.0f, d2)));
        if (t > a3) {
            float d12 = a1 - a2, d23 = a2 - a3, d31 = a3 - a1;
            float d3  = 3.0f * w * w - (d12 * d12 + d23 * d23 + d31 * d31);
            if (d3 >= 0.0f) {
                t = (a1 + a2 + a3 + sqrtf(d3)) * (1.0f / 3.0f);
            }
        }
    }
    return fminf(uc, t);
}

/* Compute positive open-cell mass & physical Center of Mass `[total_mass, com_x, com_y, com_z]` for ALE tracking! */
static inline void cpde_channel_com_c(
    const uint32_t* dir,
    const uint32_t* headers,
    const float*    src_f,
    const float*    fold_pal,
    const uint8_t*  sdf_pool,
    int             bdim,
    int             n_ch,
    int             mass_ch,
    double          ox,
    double          oy,
    double          oz,
    double          cell_h,
    double*         out_mcom4
) {
    const double half_span = 0.5 * (double)(bdim * 4) * cell_h;
    out_mcom4[0] = 0.0;
    out_mcom4[1] = ox + half_span;
    out_mcom4[2] = oy + half_span;
    out_mcom4[3] = oz + half_span;
    if (!dir || !headers || !src_f || mass_ch < 0 || mass_ch >= n_ch) return;

    const double vol = cell_h * cell_h * cell_h;
    double m_sum = 0.0, wx_sum = 0.0, wy_sum = 0.0, wz_sum = 0.0;

    for (int bz = 0; bz < bdim; bz++) {
        for (int by = 0; by < bdim; by++) {
            for (int bx = 0; bx < bdim; bx++) {
                int bi = (bz * bdim + by) * bdim + bx;
                uint32_t sl = dir[bi];
                if (sl == 0u) continue;
                if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    uint32_t tag = pay & CPDE_FOLD_TAG_MASK;
                    if (tag == CPDE_SOLID_FOLD_TAG) continue;
                    double mv = 0.0;
                    if (tag == CPDE_STATE_FOLD_TAG && fold_pal) {
                        mv = (double)fold_pal[(size_t)(pay & 0x3Fu) * (size_t)n_ch + (size_t)mass_ch];
                    } else if (mass_ch == 0) {
                        mv = (double)(pay & 0xFFFFu) * (1.0 / 256.0);
                    }
                    if (mv > 1.0e-9) {
                        double bm = mv * 64.0 * vol;
                        m_sum  += bm;
                        wx_sum += bm * (ox + ((double)(bx * 4) + 2.0) * cell_h);
                        wy_sum += bm * (oy + ((double)(by * 4) + 2.0) * cell_h);
                        wz_sum += bm * (oz + ((double)(bz * 4) + 2.0) * cell_h);
                    }
                } else {
                    uint32_t pid = sl & CPDE_PAYLOAD30;
                    const uint32_t* h8 = &headers[(size_t)pid * 8u];
                    const float* ch_p  = &src_f[((size_t)pid * (size_t)n_ch + (size_t)mass_ch) * 64u];
                    const uint8_t* sp  = sdf_pool ? &sdf_pool[(size_t)pid * 64u] : NULL;
                    for (int lz = 0; lz < 4; lz++) {
                        double wz = oz + ((double)(bz * 4 + lz) + 0.5) * cell_h;
                        for (int ly = 0; ly < 4; ly++) {
                            double wy = oy + ((double)(by * 4 + ly) + 0.5) * cell_h;
                            for (int lx = 0; lx < 4; lx++) {
                                int bit = cpde_local_bit(lx, ly, lz);
                                if (cpde_hdr_bit(h8, 2, bit)) continue;
                                double mv = (double)ch_p[bit];
                                if (mv > 1.0e-9) {
                                    uint8_t sq = sp ? sp[bit] : 0u;
                                    double beta = (double)cpde_cut_vol(0u, cpde_decode_sdf_vox(sq, 0u));
                                    double dm = mv * beta * vol;
                                    m_sum  += dm;
                                    wx_sum += dm * (ox + ((double)(bx * 4 + lx) + 0.5) * cell_h);
                                    wy_sum += dm * wy;
                                    wz_sum += dm * wz;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    out_mcom4[0] = m_sum;
    if (m_sum > 1.0e-12) {
        double inv_m = 1.0 / m_sum;
        out_mcom4[1] = wx_sum * inv_m;
        out_mcom4[2] = wy_sum * inv_m;
        out_mcom4[3] = wz_sum * inv_m;
    }
}

/* ============================================================================
 * UNCONDITIONAL WALL-SAFE SEMI-LAGRANGIAN & CLAMPED MACCORMACK (BFECC) ENGINE
 *
 * Properties:
 *   - Unconditionally stable at `CFL >> 1` (e.g. `CFL = 5..15` in a single step)
 *     by walking global `O(1)` `dir[]` sparse `4x4x4` brick pointers directly.
 *   - 3-axis `<= 0.5`-voxel wall-sliding streamline ray clipper (`cpde_clip_ray_vox`)
 *     guarantees `0.0` cross-bulkhead teleportation across 1-voxel walls or
 *     pinched diagonal corners while allowing tangential free-slip wall gliding.
 *   - Cut-cell open-corner-renormalized trilinear stencil (`CpdeCharStencil`)
 *     excludes solid corners (`0.0` wall drag), supports `CPDE_STATE_FOLD_TAG`
 *     (`fold_pal`), `CPDE_SOLID_FOLD_TAG`, `0`-byte vacuum bricks, `:f32`, and
 *     `:storage :f16` (`pack2x16float`).
 *   - 2-Pass Clamped MacCormack (Selle et al. 2008) cancels `O(dx^2 / dt)`
 *     trilinear numerical diffusion, clamps strictly to the 8-corner departure
 *     `[u_min, u_max]` (`0.0` overshoot / undershoot), and reverts cleanly to
 *     1st-order Semi-Lagrangian whenever forward or reverse rays touch a wall.
 * ============================================================================ */

static inline bool cpde_is_solid_char_vox(
    const uint32_t* dir, const uint32_t* headers,
    int bdim, int wall_mode, int vx_raw, int vy_raw, int vz_raw
) {
    const int gvox = bdim * 4;
    bool oob = (vx_raw < 0 || vx_raw >= gvox ||
                vy_raw < 0 || vy_raw >= gvox ||
                vz_raw < 0 || vz_raw >= gvox);
    if (oob) {
        if (wall_mode != 0) return (wall_mode == 1);
    }
    int vx = (wall_mode == 0) ? cpde_wrap_coord(vx_raw, gvox) : vx_raw;
    int vy = (wall_mode == 0) ? cpde_wrap_coord(vy_raw, gvox) : vy_raw;
    int vz = (wall_mode == 0) ? cpde_wrap_coord(vz_raw, gvox) : vz_raw;
    uint32_t sl = dir[((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2)];
    if (sl == 0u) return false;
    if ((sl & CPDE_FOLD_BIT) != 0u) {
        return (((sl & CPDE_PAYLOAD30) & CPDE_FOLD_TAG_MASK) == CPDE_SOLID_FOLD_TAG);
    }
    uint32_t pid = sl & CPDE_PAYLOAD30;
    int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
    return cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit);
}

static inline float cpde_read_f16_chan_cell(const uint32_t* buf_h, int n_ch, uint32_t pid, int ch, int bit) {
    int npairs = (n_ch + 1) >> 1;
    int pr = ch >> 1;
    float v0, v1;
    cinterop_unpack2x16(buf_h[((size_t)pid * (size_t)npairs + (size_t)pr) * 64u + (size_t)bit], &v0, &v1);
    return ((ch & 1) != 0) ? v1 : v0;
}

/* Wall-sliding `<= 0.5`-voxel sub-stepped streamline clipper starting at open cell center `p0`.
 * By induction, `(floorf(out_px), floorf(out_py), floorf(out_pz))` is ALWAYS an open voxel! */
static inline void cpde_clip_ray_vox(
    const uint32_t* dir, const uint32_t* headers,
    int bdim, int wall_mode,
    float p0x, float p0y, float p0z,
    float dx, float dy, float dz,
    float* out_px, float* out_py, float* out_pz,
    bool* out_hit_wall
) {
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    if (dist <= 1.0e-6f) {
        *out_px = p0x; *out_py = p0y; *out_pz = p0z;
        *out_hit_wall = false;
        return;
    }
    if (dist > 64.0f) {
        float sc = 64.0f / dist;
        dx *= sc; dy *= sc; dz *= sc;
        dist = 64.0f;
    }
    int n_steps = (int)ceilf(dist * 2.0f);
    if (n_steps < 1) n_steps = 1;
    if (n_steps > 128) n_steps = 128;
    float inv_n = 1.0f / (float)n_steps;
    float sx = dx * inv_n, sy = dy * inv_n, sz = dz * inv_n;
    float cx = p0x, cy = p0y, cz = p0z;
    bool hit = false;

    for (int s = 0; s < n_steps; s++) {
        if (sx != 0.0f) {
            float nx = cx + sx;
            int ivx = (int)floorf(nx), ivy = (int)floorf(cy), ivz = (int)floorf(cz);
            if (!cpde_is_solid_char_vox(dir, headers, bdim, wall_mode, ivx, ivy, ivz)) {
                cx = nx;
            } else {
                hit = true; sx = 0.0f;
            }
        }
        if (sy != 0.0f) {
            float ny = cy + sy;
            int ivx = (int)floorf(cx), ivy = (int)floorf(ny), ivz = (int)floorf(cz);
            if (!cpde_is_solid_char_vox(dir, headers, bdim, wall_mode, ivx, ivy, ivz)) {
                cy = ny;
            } else {
                hit = true; sy = 0.0f;
            }
        }
        if (sz != 0.0f) {
            float nz = cz + sz;
            int ivx = (int)floorf(cx), ivy = (int)floorf(cy), ivz = (int)floorf(nz);
            if (!cpde_is_solid_char_vox(dir, headers, bdim, wall_mode, ivx, ivy, ivz)) {
                cz = nz;
            } else {
                hit = true; sz = 0.0f;
            }
        }
        if (sx == 0.0f && sy == 0.0f && sz == 0.0f) break;
    }
    *out_px = cx; *out_py = cy; *out_pz = cz;
    *out_hit_wall = hit;
}

static inline int cpde_fdiv4(int v) {
    return (v >= 0) ? (v >> 2) : -(((-v - 1) >> 2) + 1);
}

/* Pre-decoded 8-corner open-cell trilinear stencil at voxel-space point `(px, py, pz)`:
 *   `kind[k]`: `0` = zero vacuum / ignored solid (`w == 0`), `1` = unfolded `pid[k], bit[k], awake[k]`,
 *              `2` = `CPDE_STATE_FOLD_TAG` palette `pid[k] = pal_id`, `3` = legacy ch0 fold `leg_v0[k]`. */
typedef struct CpdeCharStencil {
    float    w[8];
    uint32_t pid[8];
    uint8_t  bit[8];
    uint8_t  kind[8];
    uint8_t  awake[8];
    float    leg_v0[8];
    bool     near_bdy;
} CpdeCharStencil;

static inline void cpde_build_char_stencil(
    const uint32_t* dir, const uint32_t* headers,
    int bdim, int wall_mode,
    float px, float py, float pz,
    CpdeCharStencil* st
) {
    const int gvox = bdim * 4;
    float ux = px - 0.5f, uy = py - 0.5f, uz = pz - 0.5f;
    int i0 = (int)floorf(ux), j0 = (int)floorf(uy), k0 = (int)floorf(uz);
    float fx = ux - (float)i0, fy = uy - (float)j0, fz = uz - (float)k0;

    float w_sum = 0.0f;
    bool near_bdy = false;
    int k = 0;
    for (int dz = 0; dz <= 1; dz++) {
        float wz_w = dz ? fz : (1.0f - fz);
        int vz_r = k0 + dz;
        for (int dy = 0; dy <= 1; dy++) {
            float wy_w = wz_w * (dy ? fy : (1.0f - fy));
            int vy_r = j0 + dy;
            for (int dx = 0; dx <= 1; dx++, k++) {
                float w = wy_w * (dx ? fx : (1.0f - fx));
                st->w[k] = 0.0f;
                st->pid[k] = 0u;
                st->bit[k] = 0u;
                st->kind[k] = 0u;
                st->awake[k] = 0u;
                st->leg_v0[k] = 0.0f;

                int vx_r = i0 + dx;
                bool oob = (vx_r < 0 || vx_r >= gvox ||
                            vy_r < 0 || vy_r >= gvox ||
                            vz_r < 0 || vz_r >= gvox);
                if (oob && wall_mode != 0) {
                    near_bdy = true;
                    if (wall_mode == 1) continue; /* Solid wall excluded from fluid average */
                    if (w > 0.0f) {
                        st->w[k] = w;
                        w_sum += w;
                    }
                    continue;
                }
                int vx = (wall_mode == 0) ? cpde_wrap_coord(vx_r, gvox) : vx_r;
                int vy = (wall_mode == 0) ? cpde_wrap_coord(vy_r, gvox) : vy_r;
                int vz = (wall_mode == 0) ? cpde_wrap_coord(vz_r, gvox) : vz_r;
                uint32_t sl = dir[((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2)];
                if (sl == 0u) {
                    if (w > 0.0f) {
                        st->w[k] = w;
                        w_sum += w;
                    }
                } else if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    uint32_t tag = pay & CPDE_FOLD_TAG_MASK;
                    if (tag == CPDE_SOLID_FOLD_TAG) {
                        near_bdy = true;
                        continue;
                    }
                    if (w > 0.0f) {
                        st->w[k] = w;
                        w_sum += w;
                        if (tag == CPDE_STATE_FOLD_TAG) {
                            st->kind[k] = 2u;
                            st->pid[k]  = pay & 0x3Fu;
                        } else {
                            st->kind[k]   = 3u;
                            st->leg_v0[k] = (float)(pay & 0xFFFFu) * (1.0f / 256.0f);
                        }
                    }
                } else {
                    uint32_t pid = sl & CPDE_PAYLOAD30;
                    const uint32_t* hdr8 = &headers[(size_t)pid * 8u];
                    int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                    if (cpde_hdr_bit(hdr8, 2, bit)) {
                        near_bdy = true;
                        continue;
                    }
                    if (w > 0.0f) {
                        st->w[k]     = w;
                        st->pid[k]   = pid;
                        st->bit[k]   = (uint8_t)bit;
                        st->kind[k]  = 1u;
                        st->awake[k] = ((hdr8[4] | hdr8[5]) != 0u) ? 1u : 0u;
                        w_sum += w;
                    }
                }
            }
        }
    }
    st->near_bdy = near_bdy;
    if (w_sum > 1.0e-7f) {
        float inv_w = 1.0f / w_sum;
        for (int c = 0; c < 8; c++) st->w[c] *= inv_w;
    }
}

static inline float cpde_eval_char_stencil_f32(
    const CpdeCharStencil* st, const float* buf_f, const float* fold_pal,
    int n_ch, int ch, float* out_min, float* out_max
) {
    float acc = 0.0f;
    float vmin = 1.0e30f, vmax = -1.0e30f;
    bool any = false;
    for (int k = 0; k < 8; k++) {
        float w = st->w[k];
        if (w <= 0.0f) continue;
        float v = 0.0f;
        uint8_t kd = st->kind[k];
        if (kd == 1u) {
            v = buf_f[((size_t)st->pid[k] * (size_t)n_ch + (size_t)ch) * 64u + (size_t)st->bit[k]];
        } else if (kd == 2u) {
            if (fold_pal) v = fold_pal[(size_t)st->pid[k] * (size_t)n_ch + (size_t)ch];
        } else if (kd == 3u) {
            if (ch == 0) v = st->leg_v0[k];
        }
        acc += w * v;
        if (!any) { vmin = vmax = v; any = true; }
        else {
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
    }
    if (!any) { vmin = vmax = 0.0f; }
    if (out_min) *out_min = vmin;
    if (out_max) *out_max = vmax;
    return acc;
}

/* MacCormack Pass 2 `hat` sampler with automatic fallback to `src_f` for preserve-slept (`awake == 0`) bricks! */
static inline float cpde_eval_char_stencil_hat_f32(
    const CpdeCharStencil* st, const float* hat_f, const float* src_f, const float* fold_pal,
    int n_ch, int ch
) {
    float acc = 0.0f;
    for (int k = 0; k < 8; k++) {
        float w = st->w[k];
        if (w <= 0.0f) continue;
        float v = 0.0f;
        uint8_t kd = st->kind[k];
        if (kd == 1u) {
            const float* bf = (st->awake[k] != 0u) ? hat_f : src_f;
            v = bf[((size_t)st->pid[k] * (size_t)n_ch + (size_t)ch) * 64u + (size_t)st->bit[k]];
        } else if (kd == 2u) {
            if (fold_pal) v = fold_pal[(size_t)st->pid[k] * (size_t)n_ch + (size_t)ch];
        } else if (kd == 3u) {
            if (ch == 0) v = st->leg_v0[k];
        }
        acc += w * v;
    }
    return acc;
}

static inline float cpde_eval_char_stencil_f16(
    const CpdeCharStencil* st, const uint32_t* buf_h, const float* fold_pal,
    int n_ch, int ch, float* out_min, float* out_max
) {
    float acc = 0.0f;
    float vmin = 1.0e30f, vmax = -1.0e30f;
    bool any = false;
    for (int k = 0; k < 8; k++) {
        float w = st->w[k];
        if (w <= 0.0f) continue;
        float v = 0.0f;
        uint8_t kd = st->kind[k];
        if (kd == 1u) {
            v = cpde_read_f16_chan_cell(buf_h, n_ch, st->pid[k], ch, (int)st->bit[k]);
        } else if (kd == 2u) {
            if (fold_pal) v = fold_pal[(size_t)st->pid[k] * (size_t)n_ch + (size_t)ch];
        } else if (kd == 3u) {
            if (ch == 0) v = st->leg_v0[k];
        }
        acc += w * v;
        if (!any) { vmin = vmax = v; any = true; }
        else {
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
    }
    if (!any) { vmin = vmax = 0.0f; }
    if (out_min) *out_min = vmin;
    if (out_max) *out_max = vmax;
    return acc;
}

static inline float cpde_eval_char_stencil_hat_f16(
    const CpdeCharStencil* st, const uint32_t* hat_h, const uint32_t* src_h, const float* fold_pal,
    int n_ch, int ch
) {
    float acc = 0.0f;
    for (int k = 0; k < 8; k++) {
        float w = st->w[k];
        if (w <= 0.0f) continue;
        float v = 0.0f;
        uint8_t kd = st->kind[k];
        if (kd == 1u) {
            const uint32_t* bh = (st->awake[k] != 0u) ? hat_h : src_h;
            v = cpde_read_f16_chan_cell(bh, n_ch, st->pid[k], ch, (int)st->bit[k]);
        } else if (kd == 2u) {
            if (fold_pal) v = fold_pal[(size_t)st->pid[k] * (size_t)n_ch + (size_t)ch];
        } else if (kd == 3u) {
            if (ch == 0) v = st->leg_v0[k];
        }
        acc += w * v;
    }
    return acc;
}

/* Inline `defpde` `(backtrace q vx vy vz)` C99 primitives (`:f32` & `:storage :f16`)! */
static inline float cpde_op_backtrace_vel_f32(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, const float* fold_pal,
    int bdim, int n_ch, int wall_mode,
    int gx, int gy, int gz,
    int q_ch, float vx, float vy, float vz, float dt_over_h
) {
    float p0x = (float)gx + 0.5f, p0y = (float)gy + 0.5f, p0z = (float)gz + 0.5f;
    float px, py, pz;
    bool hit = false;
    cpde_clip_ray_vox(dir, headers, bdim, wall_mode, p0x, p0y, p0z,
                      -vx * dt_over_h, -vy * dt_over_h, -vz * dt_over_h,
                      &px, &py, &pz, &hit);
    CpdeCharStencil st;
    cpde_build_char_stencil(dir, headers, bdim, wall_mode, px, py, pz, &st);
    return cpde_eval_char_stencil_f32(&st, src_f, fold_pal, n_ch, q_ch, NULL, NULL);
}

static inline float cpde_op_backtrace_vel_f16(
    const uint32_t* dir, const uint32_t* headers, const uint32_t* src_h, const float* fold_pal,
    int bdim, int n_ch, int wall_mode,
    int gx, int gy, int gz,
    int q_ch, float vx, float vy, float vz, float dt_over_h
) {
    float p0x = (float)gx + 0.5f, p0y = (float)gy + 0.5f, p0z = (float)gz + 0.5f;
    float px, py, pz;
    bool hit = false;
    cpde_clip_ray_vox(dir, headers, bdim, wall_mode, p0x, p0y, p0z,
                      -vx * dt_over_h, -vy * dt_over_h, -vz * dt_over_h,
                      &px, &py, &pz, &hit);
    CpdeCharStencil st;
    cpde_build_char_stencil(dir, headers, bdim, wall_mode, px, py, pz, &st);
    return cpde_eval_char_stencil_f16(&st, src_h, fold_pal, n_ch, q_ch, NULL, NULL);
}

static inline float cpde_op_backtrace_rk2_f32(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, const float* fold_pal,
    int bdim, int n_ch, int wall_mode,
    int gx, int gy, int gz,
    int q_ch, int vx_ch, int vy_ch, int vz_ch,
    float vx0, float vy0, float vz0, float dt_over_h
) {
    float p0x = (float)gx + 0.5f, p0y = (float)gy + 0.5f, p0z = (float)gz + 0.5f;
    float pmx, pmy, pmz;
    bool hm = false;
    cpde_clip_ray_vox(dir, headers, bdim, wall_mode, p0x, p0y, p0z,
                      -0.5f * dt_over_h * vx0, -0.5f * dt_over_h * vy0, -0.5f * dt_over_h * vz0,
                      &pmx, &pmy, &pmz, &hm);
    CpdeCharStencil stm;
    cpde_build_char_stencil(dir, headers, bdim, wall_mode, pmx, pmy, pmz, &stm);
    float vmx = cpde_eval_char_stencil_f32(&stm, src_f, fold_pal, n_ch, vx_ch, NULL, NULL);
    float vmy = cpde_eval_char_stencil_f32(&stm, src_f, fold_pal, n_ch, vy_ch, NULL, NULL);
    float vmz = cpde_eval_char_stencil_f32(&stm, src_f, fold_pal, n_ch, vz_ch, NULL, NULL);
    float px, py, pz;
    bool hf = false;
    cpde_clip_ray_vox(dir, headers, bdim, wall_mode, p0x, p0y, p0z,
                      -dt_over_h * vmx, -dt_over_h * vmy, -dt_over_h * vmz,
                      &px, &py, &pz, &hf);
    CpdeCharStencil st;
    cpde_build_char_stencil(dir, headers, bdim, wall_mode, px, py, pz, &st);
    return cpde_eval_char_stencil_f32(&st, src_f, fold_pal, n_ch, q_ch, NULL, NULL);
}

static inline float cpde_op_backtrace_rk2_f16(
    const uint32_t* dir, const uint32_t* headers, const uint32_t* src_h, const float* fold_pal,
    int bdim, int n_ch, int wall_mode,
    int gx, int gy, int gz,
    int q_ch, int vx_ch, int vy_ch, int vz_ch,
    float vx0, float vy0, float vz0, float dt_over_h
) {
    float p0x = (float)gx + 0.5f, p0y = (float)gy + 0.5f, p0z = (float)gz + 0.5f;
    float pmx, pmy, pmz;
    bool hm = false;
    cpde_clip_ray_vox(dir, headers, bdim, wall_mode, p0x, p0y, p0z,
                      -0.5f * dt_over_h * vx0, -0.5f * dt_over_h * vy0, -0.5f * dt_over_h * vz0,
                      &pmx, &pmy, &pmz, &hm);
    CpdeCharStencil stm;
    cpde_build_char_stencil(dir, headers, bdim, wall_mode, pmx, pmy, pmz, &stm);
    float vmx = cpde_eval_char_stencil_f16(&stm, src_h, fold_pal, n_ch, vx_ch, NULL, NULL);
    float vmy = cpde_eval_char_stencil_f16(&stm, src_h, fold_pal, n_ch, vy_ch, NULL, NULL);
    float vmz = cpde_eval_char_stencil_f16(&stm, src_h, fold_pal, n_ch, vz_ch, NULL, NULL);
    float px, py, pz;
    bool hf = false;
    cpde_clip_ray_vox(dir, headers, bdim, wall_mode, p0x, p0y, p0z,
                      -dt_over_h * vmx, -dt_over_h * vmy, -dt_over_h * vmz,
                      &px, &py, &pz, &hf);
    CpdeCharStencil st;
    cpde_build_char_stencil(dir, headers, bdim, wall_mode, px, py, pz, &st);
    return cpde_eval_char_stencil_f16(&st, src_h, fold_pal, n_ch, q_ch, NULL, NULL);
}

/* High-CFL Downstream Brick-Corridor Scanner:
 * For active bricks containing open voxels with non-quiescent values and displacement `|v| * dt / h > 0.25`,
 * marches forward along `+v * dt / h` (clipping against solid obstacles so bricks behind sealed 1-voxel walls
 * are NEVER woken!) and marks all traversed + 6-face-adjacent downstream bricks in `out_brick_marks[0..bdim^3)`. */
static inline int cpde_scan_advect_frontier_c(
    const uint32_t* dir, const uint32_t* headers,
    const float* src_f, const uint32_t* src_h,
    int bdim, int n_ch, int wall_mode,
    const int* active_bricks, int n_active,
    int vx_ch, int vy_ch, int vz_ch, int adv_mask,
    double cell_h, double dt, double wake_eps,
    uint8_t* out_brick_marks
) {
    if (!dir || !headers || (!src_f && !src_h) || !out_brick_marks || bdim <= 0 || cell_h <= 1e-12 || fabs(dt) <= 1e-12) return 0;
    if (vx_ch < 0 || vx_ch >= n_ch || vy_ch < 0 || vy_ch >= n_ch || vz_ch < 0 || vz_ch >= n_ch) return 0;
    const int nb   = bdim * bdim * bdim;
    const int bd2  = bdim * bdim;
    const int gvox = bdim * 4;
    memset(out_brick_marks, 0, (size_t)nb);

    const float doh  = (float)(dt / cell_h);
    const float weps = (float)wake_eps;
    int n_marked = 0;

    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        const uint32_t* hdr8 = &headers[(size_t)pid * 8u];
        int bz = bi / bd2, rem = bi - bz * bd2;
        int by = rem / bdim, bx = rem - by * bdim;
        size_t sbase = (size_t)pid * (size_t)n_ch * 64u;

        for (int lz = 0; lz < 4; lz++) {
            for (int ly = 0; ly < 4; ly++) {
                for (int lx = 0; lx < 4; lx++) {
                    int bit = cpde_local_bit(lx, ly, lz);
                    if (cpde_hdr_bit(hdr8, 2, bit)) continue;

                    float pk = 0.0f;
                    for (int c = 0; c < n_ch; c++) {
                        if (!cpde_filter_has_ch(adv_mask, c)) continue;
                        float cv = src_h
                            ? cpde_read_f16_chan_cell(src_h, n_ch, pid, c, bit)
                            : src_f[sbase + (size_t)c * 64u + (size_t)bit];
                        float av = fabsf(cv);
                        if (av > pk) pk = av;
                    }
                    if (pk <= weps) continue;

                    float vx = src_h ? cpde_read_f16_chan_cell(src_h, n_ch, pid, vx_ch, bit) : src_f[sbase + (size_t)vx_ch * 64u + (size_t)bit];
                    float vy = src_h ? cpde_read_f16_chan_cell(src_h, n_ch, pid, vy_ch, bit) : src_f[sbase + (size_t)vy_ch * 64u + (size_t)bit];
                    float vz = src_h ? cpde_read_f16_chan_cell(src_h, n_ch, pid, vz_ch, bit) : src_f[sbase + (size_t)vz_ch * 64u + (size_t)bit];
                    float dx = vx * doh, dy = vy * doh, dz = vz * doh;
                    float dist = sqrtf(dx * dx + dy * dy + dz * dz);
                    if (dist <= 0.25f) continue;
                    if (dist > 64.0f) {
                        float sc = 64.0f / dist;
                        dx *= sc; dy *= sc; dz *= sc; dist = 64.0f;
                    }

                    int n_st = (int)ceilf(dist);
                    if (n_st < 1) n_st = 1;
                    float inv_s = 1.0f / (float)n_st;
                    float sx = dx * inv_s, sy = dy * inv_s, sz = dz * inv_s;
                    float cx = (float)(bx * 4 + lx) + 0.5f;
                    float cy = (float)(by * 4 + ly) + 0.5f;
                    float cz = (float)(bz * 4 + lz) + 0.5f;

                    for (int s = 0; s < n_st; s++) {
                        float nx = cx + sx, ny = cy + sy, nz = cz + sz;
                        int ivx = (int)floorf(nx), ivy = (int)floorf(ny), ivz = (int)floorf(nz);
                        if (cpde_is_solid_char_vox(dir, headers, bdim, wall_mode, ivx, ivy, ivz)) break;
                        cx = nx; cy = ny; cz = nz;

                        bool oob = (ivx < 0 || ivx >= gvox || ivy < 0 || ivy >= gvox || ivz < 0 || ivz >= gvox);
                        if (oob && wall_mode != 0) break;
                        int wvx = (wall_mode == 0) ? cpde_wrap_coord(ivx, gvox) : ivx;
                        int wvy = (wall_mode == 0) ? cpde_wrap_coord(ivy, gvox) : ivy;
                        int wvz = (wall_mode == 0) ? cpde_wrap_coord(ivz, gvox) : ivz;
                        int hbx = wvx >> 2, hby = wvy >> 2, hbz = wvz >> 2;

                        const int ox7[7] = {0, 1, -1, 0, 0, 0, 0};
                        const int oy7[7] = {0, 0, 0, 1, -1, 0, 0};
                        const int oz7[7] = {0, 0, 0, 0, 0, 1, -1};
                        for (int d = 0; d < 7; d++) {
                            int mbx = hbx + ox7[d], mby = hby + oy7[d], mbz = hbz + oz7[d];
                            if (wall_mode == 0) {
                                mbx = cpde_wrap_coord(mbx, bdim);
                                mby = cpde_wrap_coord(mby, bdim);
                                mbz = cpde_wrap_coord(mbz, bdim);
                            } else if (mbx < 0 || mbx >= bdim || mby < 0 || mby >= bdim || mbz < 0 || mbz >= bdim) {
                                continue;
                            }
                            /* Only pad 6 neighbors if the neighbor brick is NOT a folded solid wall */
                            int mbi = (mbz * bdim + mby) * bdim + mbx;
                            uint32_t msl = dir[mbi];
                            if ((msl & CPDE_FOLD_BIT) != 0u &&
                                ((msl & CPDE_PAYLOAD30) & CPDE_FOLD_TAG_MASK) == CPDE_SOLID_FOLD_TAG) {
                                continue;
                            }
                            if (!out_brick_marks[mbi]) {
                                out_brick_marks[mbi] = 1u;
                                n_marked++;
                            }
                        }
                    }
                }
            }
        }
    }
    return n_marked;
}

/* Encode wall-clipped high-CFL downstream brick corridor reach into non-negative 30-bit `dil_mask` (`bits < 30`,
 * guaranteeing IEEE-754 `bitcast<f32>` is NEVER `NaN`/`Inf`):
 *   - 18 standard `3x3x3` face+edge bits (`13 + cx + cy*3 + cz*9`), PLUS
 *   - 6 independent signed long-range (`>= 2` bricks) corridor bits:
 *     `bit 27 = +X`, `bit 28 = -X`, `bit 29 = +Y`, `bit 13 = -Y`, `bit 24 = +Z`, `bit 26 = -Z`. */
static inline int cpde_adv_corridor_dil(
    const uint32_t* dir, const uint32_t* headers,
    int bdim, int wall_mode, int bx, int by, int bz,
    float p0x, float p0y, float p0z,
    float ddx, float ddy, float ddz,
    int dil_mask
) {
    if (ddx * ddx + ddy * ddy + ddz * ddz <= 0.0625f) return dil_mask;
    float pnx, pny, pnz;
    bool hn = false;
    cpde_clip_ray_vox(dir, headers, bdim, wall_mode, p0x, p0y, p0z, ddx, ddy, ddz, &pnx, &pny, &pnz, &hn);
    int dbx = cpde_fdiv4((int)floorf(pnx)) - bx;
    int dby = cpde_fdiv4((int)floorf(pny)) - by;
    int dbz = cpde_fdiv4((int)floorf(pnz)) - bz;
    int cx  = (dbx < -1) ? -1 : ((dbx > 1) ? 1 : dbx);
    int cy  = (dby < -1) ? -1 : ((dby > 1) ? 1 : dby);
    int cz  = (dbz < -1) ? -1 : ((dbz > 1) ? 1 : dbz);
    if (cx != 0) dil_mask |= (1 << (13 + cx));
    if (cy != 0) dil_mask |= (1 << (13 + cy * 3));
    if (cz != 0) dil_mask |= (1 << (13 + cz * 9));
    if (cx != 0 && cy != 0) dil_mask |= (1 << (13 + cx + cy * 3));
    if (cx != 0 && cz != 0) dil_mask |= (1 << (13 + cx + cz * 9));
    if (cy != 0 && cz != 0) dil_mask |= (1 << (13 + cy * 3 + cz * 9));
    if (dbx >= 2)  dil_mask |= (1 << 27);
    if (dbx <= -2) dil_mask |= (1 << 28);
    if (dby >= 2)  dil_mask |= (1 << 29);
    if (dby <= -2) dil_mask |= (1 << 13);
    if (dbz >= 2)  dil_mask |= (1 << 24);
    if (dbz <= -2) dil_mask |= (1 << 26);
    return dil_mask;
}

/* Unified `:f32` Characteristic Advection Pass (`pass_mode`: `0` = 1-pass RK2 Semi-Lagrangian `src -> dst`,
 * `1` = MacCormack Pass 1 `src -> dst`, `2` = Clamped MacCormack Pass 2 `(src, hat) -> dst`).
 * Returns peak characteristic speed `max(|v|)`. */
static inline double cpde_advect_char_f32_c(
    const uint32_t* dir, const uint32_t* headers,
    const float* src_f, const float* hat_f, float* dst_f,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    int bdim, int n_ch, int wall_mode,
    const int* active_bricks, int n_active,
    int vx_ch, int vy_ch, int vz_ch, int adv_mask, int pass_mode,
    double cell_h, double dt, double wake_eps, double fold_eps,
    int* out_dil, double* out_peaks
) {
    if (!dir || !headers || !src_f || !dst_f || bdim <= 0 || cell_h <= 1e-12) return 0.0;
    const int   bd2   = bdim * bdim;
    const float doh   = (float)(dt / cell_h);
    const float weps  = (float)wake_eps;
    const float feps  = (float)fold_eps;
    double max_spd    = 0.0;

    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) {
            if (out_dil) out_dil[a] = 0;
            if (out_peaks) out_peaks[a] = 0.0;
            continue;
        }
        uint32_t pid = sl & CPDE_PAYLOAD30;
        const uint32_t* hdr8 = &headers[(size_t)pid * 8u];
        int bz = bi / bd2, rem = bi - bz * bd2;
        int by = rem / bdim, bx = rem - by * bdim;
        size_t sbase = (size_t)pid * (size_t)n_ch * 64u;
        int dil_mask = 0;
        float bpeak  = 0.0f;

        for (int lz = 0; lz < 4; lz++) {
            for (int ly = 0; ly < 4; ly++) {
                for (int lx = 0; lx < 4; lx++) {
                    const bool  do_life = (pass_mode == 0 || pass_mode == 3);
                    const float dir_sgn = (pass_mode == 2) ? 1.0f : -1.0f;
                    int bit = cpde_local_bit(lx, ly, lz);
                    if (cpde_hdr_bit(hdr8, 2, bit)) {
                        for (int c = 0; c < n_ch; c++) {
                            bool conj = cpde_bits_has_ch(solid_mask, c);
                            float fv = conj ? src_f[sbase + (size_t)c * 64u + (size_t)bit] : 0.0f;
                            dst_f[sbase + (size_t)c * 64u + (size_t)bit] = fv;
                            if (conj && do_life) {
                                float amb = solid_amb ? solid_amb[c] : 0.0f;
                                float da  = fabsf(fv - amb);
                                if (da > bpeak) bpeak = da;
                            }
                        }
                        continue;
                    }

                    float vx0 = src_f[sbase + (size_t)vx_ch * 64u + (size_t)bit];
                    float vy0 = src_f[sbase + (size_t)vy_ch * 64u + (size_t)bit];
                    float vz0 = src_f[sbase + (size_t)vz_ch * 64u + (size_t)bit];
                    double spd = sqrt((double)vx0 * (double)vx0 + (double)vy0 * (double)vy0 + (double)vz0 * (double)vz0);
                    if (spd > max_spd) max_spd = spd;

                    float p0x = (float)(bx * 4 + lx) + 0.5f;
                    float p0y = (float)(by * 4 + ly) + 0.5f;
                    float p0z = (float)(bz * 4 + lz) + 0.5f;

                    /* Unified RK2 Midpoint Characteristic Trace (`-v*dt/h` for modes `0,1,3`; `+v*dt/h` for mode `2`) */
                    float pmx, pmy, pmz, pdx, pdy, pdz;
                    bool hm = false, hf = false;
                    cpde_clip_ray_vox(dir, headers, bdim, wall_mode, p0x, p0y, p0z,
                                      0.5f * dir_sgn * doh * vx0, 0.5f * dir_sgn * doh * vy0, 0.5f * dir_sgn * doh * vz0,
                                      &pmx, &pmy, &pmz, &hm);
                    CpdeCharStencil stm;
                    cpde_build_char_stencil(dir, headers, bdim, wall_mode, pmx, pmy, pmz, &stm);
                    float vmx = cpde_eval_char_stencil_f32(&stm, src_f, fold_pal, n_ch, vx_ch, NULL, NULL);
                    float vmy = cpde_eval_char_stencil_f32(&stm, src_f, fold_pal, n_ch, vy_ch, NULL, NULL);
                    float vmz = cpde_eval_char_stencil_f32(&stm, src_f, fold_pal, n_ch, vz_ch, NULL, NULL);

                    cpde_clip_ray_vox(dir, headers, bdim, wall_mode, p0x, p0y, p0z,
                                      dir_sgn * doh * vmx, dir_sgn * doh * vmy, dir_sgn * doh * vmz,
                                      &pdx, &pdy, &pdz, &hf);
                    CpdeCharStencil st_char;
                    cpde_build_char_stencil(dir, headers, bdim, wall_mode, pdx, pdy, pdz, &st_char);
                    bool near_wall = hm || hf || st_char.near_bdy;

                    float cell_pk = 0.0f;
                    float adv_pk  = 0.0f;
                    float fvx = 0.0f, fvy = 0.0f, fvz = 0.0f;
                    for (int c = 0; c < n_ch; c++) {
                        float u_old = src_f[sbase + (size_t)c * 64u + (size_t)bit];
                        float fin = u_old;
                        float umin = u_old, umax = u_old;
                        bool is_adv = cpde_filter_has_ch(adv_mask, c);
                        if (is_adv) {
                            if (pass_mode <= 1) {
                                fin = cpde_eval_char_stencil_f32(&st_char, src_f, fold_pal, n_ch, c, &umin, &umax);
                            } else if (pass_mode == 2) {
                                if (near_wall) {
                                    fin = u_old;
                                } else {
                                    float u_chk = cpde_eval_char_stencil_hat_f32(&st_char, hat_f, src_f, fold_pal, n_ch, c);
                                    fin = u_old + 0.5f * (u_old - u_chk);
                                }
                            } else {
                                float u_sl = cpde_eval_char_stencil_f32(&st_char, src_f, fold_pal, n_ch, c, &umin, &umax);
                                if (near_wall) {
                                    fin = u_sl;
                                } else {
                                    float u_bf = cpde_eval_char_stencil_hat_f32(&st_char, hat_f, src_f, fold_pal, n_ch, c);
                                    fin = cpde_clamp(u_bf, umin, umax);
                                }
                            }
                        }
                        if (c == vx_ch) fvx = fin;
                        if (c == vy_ch) fvy = fin;
                        if (c == vz_ch) fvz = fin;
                        dst_f[sbase + (size_t)c * 64u + (size_t)bit] = fin;

                        if (do_life) {
                            float av = (feps <= 0.0f)
                                ? fabsf(fin)
                                : (8.0f * fabsf(fin - u_old) + (umax - umin));
                            if (av > cell_pk) cell_pk = av;
                            if (is_adv && av > adv_pk) adv_pk = av;
                        }
                    }

                    if (do_life) {
                        if (cell_pk > bpeak) bpeak = cell_pk;
                        if (cell_pk > weps) {
                            int ox = (lx == 0) ? -1 : ((lx == 3) ? 1 : 0);
                            int oy = (ly == 0) ? -1 : ((ly == 3) ? 1 : 0);
                            int oz = (lz == 0) ? -1 : ((lz == 3) ? 1 : 0);
                            if (ox != 0) dil_mask |= (1 << (13 + ox));
                            if (oy != 0) dil_mask |= (1 << (13 + oy * 3));
                            if (oz != 0) dil_mask |= (1 << (13 + oz * 9));
                            if (ox != 0 && oy != 0) dil_mask |= (1 << (13 + ox + oy * 3));
                            if (ox != 0 && oz != 0) dil_mask |= (1 << (13 + ox + oz * 9));
                            if (oy != 0 && oz != 0) dil_mask |= (1 << (13 + oy * 3 + oz * 9));
                        }
                        if (adv_pk > weps) {
                            dil_mask = cpde_adv_corridor_dil(
                                dir, headers, bdim, wall_mode, bx, by, bz,
                                p0x, p0y, p0z,
                                doh * fvx, doh * fvy, doh * fvz,
                                dil_mask);
                        }
                    }
                }
            }
        }
        if (pass_mode == 0 || pass_mode == 3) {
            if (out_dil)   out_dil[a]   = dil_mask;
            if (out_peaks) out_peaks[a] = (double)bpeak;
        }
    }
    return max_spd;
}

/* Unified `:storage :f16` (`pack2x16float`) Characteristic Advection Pass (`0` = SL, `1` = MC Pass 1, `2` = MC Pass 2)! */
static inline double cpde_advect_char_f16_c(
    const uint32_t* dir, const uint32_t* headers,
    const uint32_t* src_h, const uint32_t* hat_h, uint32_t* dst_h,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    int bdim, int n_ch, int wall_mode,
    const int* active_bricks, int n_active,
    int vx_ch, int vy_ch, int vz_ch, int adv_mask, int pass_mode,
    double cell_h, double dt, double wake_eps, double fold_eps,
    int* out_dil, double* out_peaks
) {
    if (!dir || !headers || !src_h || !dst_h || bdim <= 0 || cell_h <= 1e-12) return 0.0;
    const int   bd2    = bdim * bdim;
    const int   npairs = (n_ch + 1) >> 1;
    const float doh    = (float)(dt / cell_h);
    const float weps   = (float)wake_eps;
    const float feps   = (float)fold_eps;
    double max_spd     = 0.0;

    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) {
            if (out_dil) out_dil[a] = 0;
            if (out_peaks) out_peaks[a] = 0.0;
            continue;
        }
        uint32_t pid = sl & CPDE_PAYLOAD30;
        const uint32_t* hdr8 = &headers[(size_t)pid * 8u];
        int bz = bi / bd2, rem = bi - bz * bd2;
        int by = rem / bdim, bx = rem - by * bdim;
        size_t hbase = (size_t)pid * (size_t)npairs * 64u;
        int dil_mask = 0;
        float bpeak  = 0.0f;

        for (int lz = 0; lz < 4; lz++) {
            for (int ly = 0; ly < 4; ly++) {
                for (int lx = 0; lx < 4; lx++) {
                    const bool  do_life = (pass_mode == 0 || pass_mode == 3);
                    const float dir_sgn = (pass_mode == 2) ? 1.0f : -1.0f;
                    int bit = cpde_local_bit(lx, ly, lz);

                    if (cpde_hdr_bit(hdr8, 2, bit)) {
                        for (int pr = 0; pr < npairs; pr++) {
                            float v0, v1;
                            cinterop_unpack2x16(src_h[hbase + (size_t)pr * 64u + (size_t)bit], &v0, &v1);
                            int c0 = pr * 2, c1 = c0 + 1;
                            bool conj0 = cpde_bits_has_ch(solid_mask, c0);
                            bool conj1 = (c1 < n_ch) && cpde_bits_has_ch(solid_mask, c1);
                            float s0 = conj0 ? v0 : 0.0f;
                            float s1 = conj1 ? v1 : 0.0f;
                            if (conj0 && do_life) {
                                float amb0 = solid_amb ? solid_amb[c0] : 0.0f;
                                float da0  = fabsf(s0 - amb0);
                                if (da0 > bpeak) bpeak = da0;
                            }
                            if (conj1 && do_life) {
                                float amb1 = solid_amb ? solid_amb[c1] : 0.0f;
                                float da1  = fabsf(s1 - amb1);
                                if (da1 > bpeak) bpeak = da1;
                            }
                            dst_h[hbase + (size_t)pr * 64u + (size_t)bit] = cinterop_pack2x16(s0, s1);
                        }
                        continue;
                    }

                    float vx0 = cpde_read_f16_chan_cell(src_h, n_ch, pid, vx_ch, bit);
                    float vy0 = cpde_read_f16_chan_cell(src_h, n_ch, pid, vy_ch, bit);
                    float vz0 = cpde_read_f16_chan_cell(src_h, n_ch, pid, vz_ch, bit);
                    double spd = sqrt((double)vx0 * (double)vx0 + (double)vy0 * (double)vy0 + (double)vz0 * (double)vz0);
                    if (spd > max_spd) max_spd = spd;

                    float p0x = (float)(bx * 4 + lx) + 0.5f;
                    float p0y = (float)(by * 4 + ly) + 0.5f;
                    float p0z = (float)(bz * 4 + lz) + 0.5f;

                    float pmx, pmy, pmz, pdx, pdy, pdz;
                    bool hm = false, hf = false;
                    cpde_clip_ray_vox(dir, headers, bdim, wall_mode, p0x, p0y, p0z,
                                      0.5f * dir_sgn * doh * vx0, 0.5f * dir_sgn * doh * vy0, 0.5f * dir_sgn * doh * vz0,
                                      &pmx, &pmy, &pmz, &hm);
                    CpdeCharStencil stm;
                    cpde_build_char_stencil(dir, headers, bdim, wall_mode, pmx, pmy, pmz, &stm);
                    float vmx = cpde_eval_char_stencil_f16(&stm, src_h, fold_pal, n_ch, vx_ch, NULL, NULL);
                    float vmy = cpde_eval_char_stencil_f16(&stm, src_h, fold_pal, n_ch, vy_ch, NULL, NULL);
                    float vmz = cpde_eval_char_stencil_f16(&stm, src_h, fold_pal, n_ch, vz_ch, NULL, NULL);

                    cpde_clip_ray_vox(dir, headers, bdim, wall_mode, p0x, p0y, p0z,
                                      dir_sgn * doh * vmx, dir_sgn * doh * vmy, dir_sgn * doh * vmz,
                                      &pdx, &pdy, &pdz, &hf);
                    CpdeCharStencil st_char;
                    cpde_build_char_stencil(dir, headers, bdim, wall_mode, pdx, pdy, pdz, &st_char);
                    bool near_wall = hm || hf || st_char.near_bdy;

                    float cell_pk = 0.0f;
                    float adv_pk  = 0.0f;
                    float qvx = 0.0f, qvy = 0.0f, qvz = 0.0f;
                    for (int pr = 0; pr < npairs; pr++) {
                        float u0, u1;
                        cinterop_unpack2x16(src_h[hbase + (size_t)pr * 64u + (size_t)bit], &u0, &u1);
                        int c0 = pr * 2, c1 = c0 + 1;
                        float fin0 = u0, umin0 = u0, umax0 = u0;
                        bool adv0 = cpde_filter_has_ch(adv_mask, c0);
                        if (adv0) {
                            if (pass_mode <= 1) {
                                fin0 = cpde_eval_char_stencil_f16(&st_char, src_h, fold_pal, n_ch, c0, &umin0, &umax0);
                            } else if (pass_mode == 2) {
                                if (!near_wall) {
                                    float u_chk = cpde_eval_char_stencil_hat_f16(&st_char, hat_h, src_h, fold_pal, n_ch, c0);
                                    fin0 = u0 + 0.5f * (u0 - u_chk);
                                }
                            } else {
                                float u_sl = cpde_eval_char_stencil_f16(&st_char, src_h, fold_pal, n_ch, c0, &umin0, &umax0);
                                if (near_wall) fin0 = u_sl;
                                else fin0 = cpde_clamp(cpde_eval_char_stencil_hat_f16(&st_char, hat_h, src_h, fold_pal, n_ch, c0), umin0, umax0);
                            }
                        }
                        float sprd0 = umax0 - umin0;

                        float fin1 = 0.0f, sprd1 = 0.0f;
                        bool adv1 = false;
                        if (c1 < n_ch) {
                            fin1 = u1;
                            float umin1 = u1, umax1 = u1;
                            adv1 = cpde_filter_has_ch(adv_mask, c1);
                            if (adv1) {
                                if (pass_mode <= 1) {
                                    fin1 = cpde_eval_char_stencil_f16(&st_char, src_h, fold_pal, n_ch, c1, &umin1, &umax1);
                                } else if (pass_mode == 2) {
                                    if (!near_wall) {
                                        float u_chk = cpde_eval_char_stencil_hat_f16(&st_char, hat_h, src_h, fold_pal, n_ch, c1);
                                        fin1 = u1 + 0.5f * (u1 - u_chk);
                                    }
                                } else {
                                    float u_sl = cpde_eval_char_stencil_f16(&st_char, src_h, fold_pal, n_ch, c1, &umin1, &umax1);
                                    if (near_wall) fin1 = u_sl;
                                    else fin1 = cpde_clamp(cpde_eval_char_stencil_hat_f16(&st_char, hat_h, src_h, fold_pal, n_ch, c1), umin1, umax1);
                                }
                            }
                            sprd1 = umax1 - umin1;
                        }

                        uint32_t pkw = cinterop_pack2x16(fin0, fin1);
                        dst_h[hbase + (size_t)pr * 64u + (size_t)bit] = pkw;
                        if (do_life) {
                            float q0, q1;
                            cinterop_unpack2x16(pkw, &q0, &q1);
                            if (c0 == vx_ch) qvx = q0;
                            if (c0 == vy_ch) qvy = q0;
                            if (c0 == vz_ch) qvz = q0;
                            float a0 = (feps <= 0.0f) ? fabsf(q0) : (8.0f * fabsf(q0 - u0) + sprd0);
                            if (a0 > cell_pk) cell_pk = a0;
                            if (adv0 && a0 > adv_pk) adv_pk = a0;
                            if (c1 < n_ch) {
                                if (c1 == vx_ch) qvx = q1;
                                if (c1 == vy_ch) qvy = q1;
                                if (c1 == vz_ch) qvz = q1;
                                float a1 = (feps <= 0.0f) ? fabsf(q1) : (8.0f * fabsf(q1 - u1) + sprd1);
                                if (a1 > cell_pk) cell_pk = a1;
                                if (adv1 && a1 > adv_pk) adv_pk = a1;
                            }
                        }
                    }

                    if (do_life) {
                        if (cell_pk > bpeak) bpeak = cell_pk;
                        if (cell_pk > weps) {
                            int ox = (lx == 0) ? -1 : ((lx == 3) ? 1 : 0);
                            int oy = (ly == 0) ? -1 : ((ly == 3) ? 1 : 0);
                            int oz = (lz == 0) ? -1 : ((lz == 3) ? 1 : 0);
                            if (ox != 0) dil_mask |= (1 << (13 + ox));
                            if (oy != 0) dil_mask |= (1 << (13 + oy * 3));
                            if (oz != 0) dil_mask |= (1 << (13 + oz * 9));
                            if (ox != 0 && oy != 0) dil_mask |= (1 << (13 + ox + oy * 3));
                            if (ox != 0 && oz != 0) dil_mask |= (1 << (13 + ox + oz * 9));
                            if (oy != 0 && oz != 0) dil_mask |= (1 << (13 + oy * 3 + oz * 9));
                        }
                        if (adv_pk > weps) {
                            dil_mask = cpde_adv_corridor_dil(
                                dir, headers, bdim, wall_mode, bx, by, bz,
                                p0x, p0y, p0z,
                                doh * qvx, doh * qvy, doh * qvz,
                                dil_mask);
                        }
                    }
                }
            }
        }
        if (pass_mode == 0 || pass_mode == 3) {
            if (out_dil)   out_dil[a]   = dil_mask;
            if (out_peaks) out_peaks[a] = (double)bpeak;
        }
    }
    return max_spd;
}

/* ============================================================================
 * 2-Way Telescoping / Nested `PdeGrid` Coupling:
 *   1. Sub-Voxel SDF & Binary Cut-Cell Geometry Refinement (`cpde_sample_nested_geom_brick_c`)
 *   2. Wall-Safe Coarse -> Fine Halo & Seed Prolongation (`:f32` & `:storage :f16`)
 *   3. Beta-Weighted Fine -> Coarse Conservative & Intensive Restriction (`:f32` & `:storage :f16`)
 *   4. PDE-Blind Exact 2-Way Berger-Colella Seam Refluxing (`Phi_f - Phi_c` on 1-cell ring)
 * ============================================================================ */

static inline void cpde_voxel_geom_detail_global(
    const uint32_t* dir, const uint32_t* headers,
    const uint8_t* mat_pool, const uint8_t* sdf_pool,
    int bdim, int wall_mode, int vx_raw, int vy_raw, int vz_raw,
    uint8_t* out_sol, uint8_t* out_mat, uint8_t* out_has_sdf, float* out_dvox
) {
    const int gvox = bdim * 4;
    bool oob = (vx_raw < 0 || vx_raw >= gvox || vy_raw < 0 || vy_raw >= gvox || vz_raw < 0 || vz_raw >= gvox);
    if (oob && wall_mode != 0) {
        uint8_t s = (wall_mode == 1) ? 1u : 0u;
        *out_sol = s; *out_mat = s; *out_has_sdf = 0u; *out_dvox = s ? -1.0f : 1.0f;
        return;
    }
    int vx = (wall_mode == 0) ? cpde_wrap_coord(vx_raw, gvox) : vx_raw;
    int vy = (wall_mode == 0) ? cpde_wrap_coord(vy_raw, gvox) : vy_raw;
    int vz = (wall_mode == 0) ? cpde_wrap_coord(vz_raw, gvox) : vz_raw;
    uint32_t sl = dir[((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2)];
    if (sl == 0u) {
        *out_sol = 0u; *out_mat = 0u; *out_has_sdf = 0u; *out_dvox = 1.5f;
        return;
    }
    if ((sl & CPDE_FOLD_BIT) != 0u) {
        uint32_t pay = sl & CPDE_PAYLOAD30;
        bool is_s = ((pay & CPDE_FOLD_TAG_MASK) == CPDE_SOLID_FOLD_TAG);
        *out_sol = is_s ? 1u : 0u;
        *out_mat = is_s ? (uint8_t)(pay & 0xFFu) : 0u;
        *out_has_sdf = 0u;
        *out_dvox = is_s ? -1.5f : 1.5f;
        return;
    }
    uint32_t pid = sl & CPDE_PAYLOAD30;
    int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
    uint8_t is_s = cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit) ? 1u : 0u;
    uint8_t mv   = mat_pool ? mat_pool[(size_t)pid * 64u + (size_t)bit] : (is_s ? 1u : 0u);
    uint8_t sq   = sdf_pool ? sdf_pool[(size_t)pid * 64u + (size_t)bit] : 0u;
    *out_sol = is_s;
    *out_mat = mv;
    *out_has_sdf = (sq != 0u) ? 1u : 0u;
    *out_dvox = cpde_decode_sdf_vox(sq, is_s);
}

/* Refine coarse cut-cell geometry onto fine `4x4x4` brick `(fbx, fby, fbz)`:
 *   - Returns `2` if all 64 fine voxels are deep solid (`mode == 1` or `dv <= -1.55`) with uniform `out_mat[0]`.
 *   - Returns `0` if all 64 fine voxels are deep open vacuum (`mode == 0` or `dv >= 1.65`) with `mat == 0`.
 *   - Returns `1` otherwise (`out_mode[b]`: `0` = binary open, `1` = binary solid, `2` = smooth SDF `out_dv[b]`). */
static inline int cpde_sample_nested_geom_brick_c(
    const uint32_t* dir_c, const uint32_t* hdr_c,
    const uint8_t* mp_c, const uint8_t* sp_c,
    int bdim_c, int wm_c,
    double ox_c, double oy_c, double oz_c, double h_c,
    double ox_f, double oy_f, double oz_f, double h_f,
    int fbx, int fby, int fbz,
    uint8_t* out_mode, float* out_dv, uint8_t* out_mat
) {
    if (!dir_c || !hdr_c || h_c <= 1e-12 || h_f <= 1e-12) return 0;
    const double inv_hc = 1.0 / h_c;
    const double hc_over_hf = h_c / h_f;
    bool all_open_vac = true;
    bool all_deep_sol = true;
    uint8_t first_mat = 0u;

    for (int lz = 0; lz < 4; lz++) {
        for (int ly = 0; ly < 4; ly++) {
            for (int lx = 0; lx < 4; lx++) {
                int bit = cpde_local_bit(lx, ly, lz);
                double wx = ox_f + ((double)(fbx * 4 + lx) + 0.5) * h_f;
                double wy = oy_f + ((double)(fby * 4 + ly) + 0.5) * h_f;
                double wz = oz_f + ((double)(fbz * 4 + lz) + 0.5) * h_f;
                double ucx = (wx - ox_c) * inv_hc;
                double ucy = (wy - oy_c) * inv_hc;
                double ucz = (wz - oz_c) * inv_hc;
                int ncx = (int)floor(ucx), ncy = (int)floor(ucy), ncz = (int)floor(ucz);

                double sx = ucx - 0.5, sy = ucy - 0.5, sz = ucz - 0.5;
                int i0 = (int)floor(sx), j0 = (int)floor(sy), k0 = (int)floor(sz);
                float fx = (float)(sx - (double)i0), fy = (float)(sy - (double)j0), fz = (float)(sz - (double)k0);

                bool any_sdf = false;
                float d_acc = 0.0f;
                float best_sol_w = -1.0f;
                uint8_t best_sol_mat = 1u;

                for (int dz = 0; dz <= 1; dz++) {
                    float wz_w = dz ? fz : (1.0f - fz);
                    for (int dy = 0; dy <= 1; dy++) {
                        float wy_w = wz_w * (dy ? fy : (1.0f - fy));
                        for (int dx = 0; dx <= 1; dx++) {
                            float w = wy_w * (dx ? fx : (1.0f - fx));
                            uint8_t c_sol = 0u, c_mat = 0u, c_hs = 0u;
                            float c_dv = 1.5f;
                            cpde_voxel_geom_detail_global(
                                dir_c, hdr_c, mp_c, sp_c, bdim_c, wm_c,
                                i0 + dx, j0 + dy, k0 + dz,
                                &c_sol, &c_mat, &c_hs, &c_dv);
                            if (c_hs) any_sdf = true;
                            d_acc += w * c_dv;
                            if (c_sol && c_mat != 0u && w > best_sol_w) {
                                best_sol_w   = w;
                                best_sol_mat = c_mat;
                            }
                        }
                    }
                }

                if (any_sdf) {
                    float dv_f = (float)((double)d_acc * hc_over_hf);
                    uint8_t c_sol = 0u, c_mat = 0u, c_hs = 0u;
                    float c_dv = 1.5f;
                    cpde_voxel_geom_detail_global(
                        dir_c, hdr_c, mp_c, sp_c, bdim_c, wm_c,
                        ncx, ncy, ncz, &c_sol, &c_mat, &c_hs, &c_dv);
                    uint8_t fmat = (dv_f <= -0.35f)
                        ? ((best_sol_w >= 0.0f) ? best_sol_mat : ((c_mat != 0u) ? c_mat : 1u))
                        : ((!c_sol && c_mat != 0u) ? c_mat : 0u);
                    out_mode[bit] = 2u;
                    out_dv[bit]   = dv_f;
                    out_mat[bit]  = fmat;
                    if (bit == 0) first_mat = fmat;
                    if (!(dv_f >= 1.65f && fmat == 0u)) all_open_vac = false;
                    if (!(dv_f <= -1.55f && fmat == first_mat && fmat != 0u)) all_deep_sol = false;
                } else {
                    uint8_t c_sol = 0u, c_mat = 0u, c_hs = 0u;
                    float c_dv = 1.5f;
                    cpde_voxel_geom_detail_global(
                        dir_c, hdr_c, mp_c, sp_c, bdim_c, wm_c,
                        ncx, ncy, ncz, &c_sol, &c_mat, &c_hs, &c_dv);
                    uint8_t fmat = c_sol ? ((c_mat != 0u) ? c_mat : 1u) : c_mat;
                    out_mode[bit] = c_sol ? 1u : 0u;
                    out_dv[bit]   = c_sol ? -1.5f : 1.5f;
                    out_mat[bit]  = fmat;
                    if (bit == 0) first_mat = fmat;
                    if (c_sol || fmat != 0u) all_open_vac = false;
                    if (!c_sol || fmat != first_mat || fmat == 0u) all_deep_sol = false;
                }
            }
        }
    }
    if (all_deep_sol && first_mat != 0u) return 2;
    if (all_open_vac) return 0;
    return 1;
}

/* Compute maximal coarse-cell index box `[cx0, cx1) x [cy0, cy1) x [cz0, cz1)` inscribed inside
 * `g-fine`'s evolved core `[O_f + collar_vox * h_f, O_f + (fdim - collar_vox) * h_f]`. */
static inline bool cpde_nested_inscribed_coarse_box(
    int bdim_c, double ox_c, double oy_c, double oz_c, double h_c,
    int bdim_f, double ox_f, double oy_f, double oz_f, double h_f,
    int collar_vox,
    int* out_cx0, int* out_cx1,
    int* out_cy0, int* out_cy1,
    int* out_cz0, int* out_cz1
) {
    const int cdim = bdim_c * 4;
    const int fdim = bdim_f * 4;
    const int col  = (collar_vox > 0) ? collar_vox : 0;
    if (cdim <= 0 || fdim <= 2 * col || h_c <= 1e-12 || h_f <= 1e-12) {
        *out_cx0 = *out_cx1 = *out_cy0 = *out_cy1 = *out_cz0 = *out_cz1 = 0;
        return false;
    }
    const double eps    = 1.0e-5 * h_f;
    const double inv_hc = 1.0 / h_c;
    const double bmin_x = ox_f + (double)col * h_f;
    const double bmax_x = ox_f + (double)(fdim - col) * h_f;
    const double bmin_y = oy_f + (double)col * h_f;
    const double bmax_y = oy_f + (double)(fdim - col) * h_f;
    const double bmin_z = oz_f + (double)col * h_f;
    const double bmax_z = oz_f + (double)(fdim - col) * h_f;

    int cx0 = (int)ceil((bmin_x - eps - ox_c) * inv_hc);
    int cx1 = (int)floor((bmax_x + eps - ox_c) * inv_hc);
    int cy0 = (int)ceil((bmin_y - eps - oy_c) * inv_hc);
    int cy1 = (int)floor((bmax_y + eps - oy_c) * inv_hc);
    int cz0 = (int)ceil((bmin_z - eps - oz_c) * inv_hc);
    int cz1 = (int)floor((bmax_z + eps - oz_c) * inv_hc);

    if (cx0 < 0) cx0 = 0;
    if (cx1 > cdim) cx1 = cdim;
    if (cy0 < 0) cy0 = 0;
    if (cy1 > cdim) cy1 = cdim;
    if (cz0 < 0) cz0 = 0;
    if (cz1 > cdim) cz1 = cdim;

    *out_cx0 = cx0; *out_cx1 = cx1;
    *out_cy0 = cy0; *out_cy1 = cy1;
    *out_cz0 = cz0; *out_cz1 = cz1;
    return (cx0 < cx1) && (cy0 < cy1) && (cz0 < cz1);
}

static inline bool cpde_fine_brick_in_collar(int fbx, int fby, int fbz, int bdim_f, int collar_vox) {
    if (collar_vox <= 0) return true;
    const int fdim = bdim_f * 4;
    const int vx0 = fbx * 4, vx3 = vx0 + 3;
    const int vy0 = fby * 4, vy3 = vy0 + 3;
    const int vz0 = fbz * 4, vz3 = vz0 + 3;
    return (vx0 < collar_vox) || (vx3 >= fdim - collar_vox) ||
           (vy0 < collar_vox) || (vy3 >= fdim - collar_vox) ||
           (vz0 < collar_vox) || (vz3 >= fdim - collar_vox);
}

static inline bool cpde_brick_is_awake_or_solid_fold(
    const uint32_t* dir, const uint32_t* hdr, int bdim, int bx, int by, int bz
) {
    if (bx < 0 || bx >= bdim || by < 0 || by >= bdim || bz < 0 || bz >= bdim) return true;
    uint32_t sl = dir[(bz * bdim + by) * bdim + bx];
    if (sl == 0u) return false;
    if ((sl & CPDE_FOLD_BIT) != 0u) {
        return (((sl & CPDE_PAYLOAD30) & CPDE_FOLD_TAG_MASK) == CPDE_SOLID_FOLD_TAG);
    }
    uint32_t pid = sl & CPDE_PAYLOAD30;
    const uint32_t* h8 = &hdr[(size_t)pid * 8u];
    return (h8[4] | h8[5]) != 0u;
}

static inline bool cpde_brick_or_nbr6_needs_wake(
    const uint32_t* dir, const uint32_t* hdr, int bdim, int bx, int by, int bz
) {
    if (!cpde_brick_is_awake_or_solid_fold(dir, hdr, bdim, bx, by, bz)) return true;
    if (!cpde_brick_is_awake_or_solid_fold(dir, hdr, bdim, bx - 1, by, bz)) return true;
    if (!cpde_brick_is_awake_or_solid_fold(dir, hdr, bdim, bx + 1, by, bz)) return true;
    if (!cpde_brick_is_awake_or_solid_fold(dir, hdr, bdim, bx, by - 1, bz)) return true;
    if (!cpde_brick_is_awake_or_solid_fold(dir, hdr, bdim, bx, by + 1, bz)) return true;
    if (!cpde_brick_is_awake_or_solid_fold(dir, hdr, bdim, bx, by, bz - 1)) return true;
    if (!cpde_brick_is_awake_or_solid_fold(dir, hdr, bdim, bx, by, bz + 1)) return true;
    return false;
}

/* Scan fine bricks overlapping the prolongation domain (`collar_vox <= 0` => full,
 * `collar_vox > 0` => outer collar) whose brick OR 6-neighbor halo is asleep/folded/empty,
 * and mark `out_wake_f[fbi] = 1` when `g-coarse` carries `|u| > wake_eps_f`. */
static inline int cpde_scan_prolong_wake_c(
    const uint32_t* dir_c, const uint32_t* hdr_c,
    const float* src_c_f, const uint32_t* src_c_h, const float* fpal_c,
    int bdim_c, int n_ch, int wm_c,
    double ox_c, double oy_c, double oz_c, double h_c,
    const uint32_t* dir_f, const uint32_t* hdr_f, const float* fpal_f,
    int bdim_f, double ox_f, double oy_f, double oz_f, double h_f,
    int ch_mask, int collar_vox, double wake_eps_f,
    uint8_t* out_wake_f
) {
    if (!dir_c || !hdr_c || (!src_c_f && !src_c_h) || !dir_f || !hdr_f || !out_wake_f) return 0;
    if (bdim_c <= 0 || bdim_f <= 0 || h_c <= 1e-12 || h_f <= 1e-12 || n_ch <= 0) return 0;
    const int nbf  = bdim_f * bdim_f * bdim_f;
    const int fdim = bdim_f * 4;
    memset(out_wake_f, 0, (size_t)nbf);
    bool any_ch = false;
    for (int c = 0; c < n_ch; c++) { if (cpde_filter_has_ch(ch_mask, c)) { any_ch = true; break; } }
    if (!any_ch) return 0;

    const double inv_hc = 1.0 / h_c;
    const float  weps   = (float)wake_eps_f;
    int n_woken = 0;

    for (int fbz = 0; fbz < bdim_f; fbz++) {
        for (int fby = 0; fby < bdim_f; fby++) {
            for (int fbx = 0; fbx < bdim_f; fbx++) {
                if (!cpde_fine_brick_in_collar(fbx, fby, fbz, bdim_f, collar_vox)) continue;
                int fbi = (fbz * bdim_f + fby) * bdim_f + fbx;
                uint32_t fsl = dir_f[fbi];
                bool is_stfold = false;
                uint32_t st_pal = 0u;
                const uint32_t* fhdr8 = NULL;
                if (fsl != 0u) {
                    if ((fsl & CPDE_FOLD_BIT) != 0u) {
                        uint32_t pay = fsl & CPDE_PAYLOAD30;
                        if ((pay & CPDE_FOLD_TAG_MASK) == CPDE_SOLID_FOLD_TAG) continue;
                        if ((pay & CPDE_FOLD_TAG_MASK) == CPDE_STATE_FOLD_TAG) {
                            is_stfold = true;
                            st_pal = pay & 0x3Fu;
                        }
                    } else {
                        uint32_t fpid = fsl & CPDE_PAYLOAD30;
                        fhdr8 = &hdr_f[(size_t)fpid * 8u];
                    }
                }
                if (!cpde_brick_or_nbr6_needs_wake(dir_f, hdr_f, bdim_f, fbx, fby, fbz)) continue;

                bool wake_this = false;
                for (int lz = 0; lz < 4 && !wake_this; lz++) {
                    int fz = fbz * 4 + lz;
                    for (int ly = 0; ly < 4 && !wake_this; ly++) {
                        int fy = fby * 4 + ly;
                        for (int lx = 0; lx < 4 && !wake_this; lx++) {
                            int fx = fbx * 4 + lx;
                            if (collar_vox > 0 &&
                                fx >= collar_vox && fx < fdim - collar_vox &&
                                fy >= collar_vox && fy < fdim - collar_vox &&
                                fz >= collar_vox && fz < fdim - collar_vox) {
                                continue;
                            }
                            int bit = cpde_local_bit(lx, ly, lz);
                            if (fhdr8 && cpde_hdr_bit(fhdr8, 2, bit)) continue;

                            float pcx = (float)(((ox_f + ((double)fx + 0.5) * h_f) - ox_c) * inv_hc);
                            float pcy = (float)(((oy_f + ((double)fy + 0.5) * h_f) - oy_c) * inv_hc);
                            float pcz = (float)(((oz_f + ((double)fz + 0.5) * h_f) - oz_c) * inv_hc);
                            CpdeCharStencil st;
                            cpde_build_char_stencil(dir_c, hdr_c, bdim_c, wm_c, pcx, pcy, pcz, &st);
                            float wtot = 0.0f;
                            for (int k = 0; k < 8; k++) wtot += st.w[k];
                            if (wtot <= 0.5f) continue;

                            for (int c = 0; c < n_ch; c++) {
                                if (!cpde_filter_has_ch(ch_mask, c)) continue;
                                float vc = src_c_h
                                    ? cpde_eval_char_stencil_f16(&st, src_c_h, fpal_c, n_ch, c, NULL, NULL)
                                    : cpde_eval_char_stencil_f32(&st, src_c_f, fpal_c, n_ch, c, NULL, NULL);
                                float base_v = (is_stfold && fpal_f)
                                    ? fpal_f[(size_t)st_pal * (size_t)n_ch + (size_t)c]
                                    : 0.0f;
                                if (fabsf(vc - base_v) > weps) {
                                    wake_this = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (wake_this) {
                    out_wake_f[fbi] = 1u;
                    n_woken++;
                }
            }
        }
    }
    return n_woken;
}

/* Wall-Safe Trilinear Coarse -> Fine Prolongation (`:f32`)!
 *   - `collar_vox <= 0`: seeds all open fine cells `[0..fdim)^3`.
 *   - `collar_vox > 0` : updates only outer `collar_vox` fine boundary collar cells. */
static inline int cpde_prolongate_nested_f32_c(
    const uint32_t* dir_c, const uint32_t* hdr_c, const float* src_c, const float* fpal_c,
    int bdim_c, int n_ch, int wm_c,
    double ox_c, double oy_c, double oz_c, double h_c,
    const uint32_t* dir_f, const uint32_t* hdr_f, float* dst_f,
    int bdim_f, int solid_mask_f,
    double ox_f, double oy_f, double oz_f, double h_f,
    int ch_mask, int collar_vox
) {
    if (!dir_c || !hdr_c || !src_c || !dir_f || !hdr_f || !dst_f) return 0;
    if (bdim_c <= 0 || bdim_f <= 0 || h_c <= 1e-12 || h_f <= 1e-12 || n_ch <= 0) return 0;
    const int fdim  = bdim_f * 4;
    bool any_ch = false;
    for (int c = 0; c < n_ch; c++) { if (cpde_filter_has_ch(ch_mask, c)) { any_ch = true; break; } }
    if (!any_ch) return 0;
    const double inv_hc = 1.0 / h_c;
    int touched_bricks = 0;

    for (int fbz = 0; fbz < bdim_f; fbz++) {
        for (int fby = 0; fby < bdim_f; fby++) {
            for (int fbx = 0; fbx < bdim_f; fbx++) {
                if (!cpde_fine_brick_in_collar(fbx, fby, fbz, bdim_f, collar_vox)) continue;
                int fbi = (fbz * bdim_f + fby) * bdim_f + fbx;
                uint32_t fsl = dir_f[fbi];
                if (fsl == 0u || (fsl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t fpid = fsl & CPDE_PAYLOAD30;
                const uint32_t* fhdr8 = &hdr_f[(size_t)fpid * 8u];
                size_t fbase = (size_t)fpid * (size_t)n_ch * 64u;
                bool any_vox = false;

                for (int lz = 0; lz < 4; lz++) {
                    int fz = fbz * 4 + lz;
                    for (int ly = 0; ly < 4; ly++) {
                        int fy = fby * 4 + ly;
                        for (int lx = 0; lx < 4; lx++) {
                            int fx = fbx * 4 + lx;
                            if (collar_vox > 0 &&
                                fx >= collar_vox && fx < fdim - collar_vox &&
                                fy >= collar_vox && fy < fdim - collar_vox &&
                                fz >= collar_vox && fz < fdim - collar_vox) {
                                continue;
                            }
                            int bit = cpde_local_bit(lx, ly, lz);
                            bool is_sol = cpde_hdr_bit(fhdr8, 2, bit);
                            if (is_sol && solid_mask_f == 0) continue;

                            float pcx = (float)(((ox_f + ((double)fx + 0.5) * h_f) - ox_c) * inv_hc);
                            float pcy = (float)(((oy_f + ((double)fy + 0.5) * h_f) - oy_c) * inv_hc);
                            float pcz = (float)(((oz_f + ((double)fz + 0.5) * h_f) - oz_c) * inv_hc);
                            CpdeCharStencil st;
                            cpde_build_char_stencil(dir_c, hdr_c, bdim_c, wm_c, pcx, pcy, pcz, &st);
                            float wtot = 0.0f;
                            for (int k = 0; k < 8; k++) wtot += st.w[k];
                            if (wtot <= 0.5f) continue;

                            for (int c = 0; c < n_ch; c++) {
                                if (!cpde_filter_has_ch(ch_mask, c)) continue;
                                if (is_sol && !cpde_bits_has_ch(solid_mask_f, c)) continue;
                                dst_f[fbase + (size_t)c * 64u + (size_t)bit] =
                                    cpde_eval_char_stencil_f32(&st, src_c, fpal_c, n_ch, c, NULL, NULL);
                            }
                            any_vox = true;
                        }
                    }
                }
                if (any_vox) touched_bricks++;
            }
        }
    }
    return touched_bricks;
}

/* Wall-Safe Trilinear Coarse -> Fine Prolongation (`:storage :f16` `pack2x16float`)! */
static inline int cpde_prolongate_nested_f16_c(
    const uint32_t* dir_c, const uint32_t* hdr_c, const uint32_t* src_c_h, const float* fpal_c,
    int bdim_c, int n_ch, int wm_c,
    double ox_c, double oy_c, double oz_c, double h_c,
    const uint32_t* dir_f, const uint32_t* hdr_f, uint32_t* dst_f_h,
    int bdim_f, int solid_mask_f,
    double ox_f, double oy_f, double oz_f, double h_f,
    int ch_mask, int collar_vox
) {
    if (!dir_c || !hdr_c || !src_c_h || !dir_f || !hdr_f || !dst_f_h) return 0;
    if (bdim_c <= 0 || bdim_f <= 0 || h_c <= 1e-12 || h_f <= 1e-12 || n_ch <= 0) return 0;
    const int fdim   = bdim_f * 4;
    const int npairs = (n_ch + 1) >> 1;
    bool any_ch = false;
    for (int c = 0; c < n_ch; c++) { if (cpde_filter_has_ch(ch_mask, c)) { any_ch = true; break; } }
    if (!any_ch) return 0;
    const double inv_hc = 1.0 / h_c;
    int touched_bricks = 0;

    for (int fbz = 0; fbz < bdim_f; fbz++) {
        for (int fby = 0; fby < bdim_f; fby++) {
            for (int fbx = 0; fbx < bdim_f; fbx++) {
                if (!cpde_fine_brick_in_collar(fbx, fby, fbz, bdim_f, collar_vox)) continue;
                int fbi = (fbz * bdim_f + fby) * bdim_f + fbx;
                uint32_t fsl = dir_f[fbi];
                if (fsl == 0u || (fsl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t fpid = fsl & CPDE_PAYLOAD30;
                const uint32_t* fhdr8 = &hdr_f[(size_t)fpid * 8u];
                size_t hbase = (size_t)fpid * (size_t)npairs * 64u;
                bool any_vox = false;

                for (int lz = 0; lz < 4; lz++) {
                    int fz = fbz * 4 + lz;
                    for (int ly = 0; ly < 4; ly++) {
                        int fy = fby * 4 + ly;
                        for (int lx = 0; lx < 4; lx++) {
                            int fx = fbx * 4 + lx;
                            if (collar_vox > 0 &&
                                fx >= collar_vox && fx < fdim - collar_vox &&
                                fy >= collar_vox && fy < fdim - collar_vox &&
                                fz >= collar_vox && fz < fdim - collar_vox) {
                                continue;
                            }
                            int bit = cpde_local_bit(lx, ly, lz);
                            bool is_sol = cpde_hdr_bit(fhdr8, 2, bit);
                            if (is_sol && solid_mask_f == 0) continue;

                            float pcx = (float)(((ox_f + ((double)fx + 0.5) * h_f) - ox_c) * inv_hc);
                            float pcy = (float)(((oy_f + ((double)fy + 0.5) * h_f) - oy_c) * inv_hc);
                            float pcz = (float)(((oz_f + ((double)fz + 0.5) * h_f) - oz_c) * inv_hc);
                            CpdeCharStencil st;
                            cpde_build_char_stencil(dir_c, hdr_c, bdim_c, wm_c, pcx, pcy, pcz, &st);
                            float wtot = 0.0f;
                            for (int k = 0; k < 8; k++) wtot += st.w[k];
                            if (wtot <= 0.5f) continue;

                            for (int pr = 0; pr < npairs; pr++) {
                                float v0, v1;
                                cinterop_unpack2x16(dst_f_h[hbase + (size_t)pr * 64u + (size_t)bit], &v0, &v1);
                                int c0 = pr * 2, c1 = c0 + 1;
                                if (cpde_filter_has_ch(ch_mask, c0) && (!is_sol || cpde_bits_has_ch(solid_mask_f, c0))) {
                                    v0 = cpde_eval_char_stencil_f16(&st, src_c_h, fpal_c, n_ch, c0, NULL, NULL);
                                }
                                if (c1 < n_ch) {
                                    if (cpde_filter_has_ch(ch_mask, c1) && (!is_sol || cpde_bits_has_ch(solid_mask_f, c1))) {
                                        v1 = cpde_eval_char_stencil_f16(&st, src_c_h, fpal_c, n_ch, c1, NULL, NULL);
                                    }
                                } else {
                                    v1 = 0.0f;
                                }
                                dst_f_h[hbase + (size_t)pr * 64u + (size_t)bit] = cinterop_pack2x16(v0, v1);
                            }
                            any_vox = true;
                        }
                    }
                }
                if (any_vox) touched_bricks++;
            }
        }
    }
    return touched_bricks;
}

/* Scan coarse bricks overlapping `g-fine`'s core (`+ 1-cell reflux ring` when `include_ring != 0`)
 * that need to be woken before restriction / seam refluxing! */
static inline int cpde_scan_restrict_wake_c(
    const uint32_t* dir_c, const uint32_t* hdr_c,
    int bdim_c, double ox_c, double oy_c, double oz_c, double h_c,
    const uint32_t* dir_f,
    int bdim_f, double ox_f, double oy_f, double oz_f, double h_f,
    int collar_vox, int include_ring,
    uint8_t* out_wake_c
) {
    if (!dir_c || !hdr_c || !dir_f || !out_wake_c || bdim_c <= 0 || bdim_f <= 0) return 0;
    const int nbc = bdim_c * bdim_c * bdim_c;
    memset(out_wake_c, 0, (size_t)nbc);
    int cx0, cx1, cy0, cy1, cz0, cz1;
    if (!cpde_nested_inscribed_coarse_box(
            bdim_c, ox_c, oy_c, oz_c, h_c,
            bdim_f, ox_f, oy_f, oz_f, h_f, collar_vox,
            &cx0, &cx1, &cy0, &cy1, &cz0, &cz1)) {
        return 0;
    }

    bool any_fine_open = false;
    const int nbf = bdim_f * bdim_f * bdim_f;
    for (int i = 0; i < nbf; i++) {
        uint32_t fsl = dir_f[i];
        if (fsl == 0u) continue;
        if ((fsl & CPDE_FOLD_BIT) != 0u &&
            ((fsl & CPDE_PAYLOAD30) & CPDE_FOLD_TAG_MASK) == CPDE_SOLID_FOLD_TAG) {
            continue;
        }
        any_fine_open = true;
        break;
    }
    if (!any_fine_open) return 0;

    const int pad  = (include_ring != 0) ? 1 : 0;
    const int cdim = bdim_c * 4;
    int vx0 = (cx0 - pad > 0) ? (cx0 - pad) : 0;
    int vx1 = (cx1 - 1 + pad < cdim - 1) ? (cx1 - 1 + pad) : (cdim - 1);
    int vy0 = (cy0 - pad > 0) ? (cy0 - pad) : 0;
    int vy1 = (cy1 - 1 + pad < cdim - 1) ? (cy1 - 1 + pad) : (cdim - 1);
    int vz0 = (cz0 - pad > 0) ? (cz0 - pad) : 0;
    int vz1 = (cz1 - 1 + pad < cdim - 1) ? (cz1 - 1 + pad) : (cdim - 1);
    if (vx0 > vx1 || vy0 > vy1 || vz0 > vz1) return 0;

    const double inv_hf = 1.0 / h_f;
    const double pad_w  = (double)pad * h_c;
    int n_woken = 0;
    for (int cbz = (vz0 >> 2); cbz <= (vz1 >> 2); cbz++) {
        for (int cby = (vy0 >> 2); cby <= (vy1 >> 2); cby++) {
            for (int cbx = (vx0 >> 2); cbx <= (vx1 >> 2); cbx++) {
                int cbi = (cbz * bdim_c + cby) * bdim_c + cbx;
                uint32_t csl = dir_c[cbi];
                if (csl != 0u && (csl & CPDE_FOLD_BIT) != 0u) {
                    if (((csl & CPDE_PAYLOAD30) & CPDE_FOLD_TAG_MASK) == CPDE_SOLID_FOLD_TAG) continue;
                }
                if (!cpde_brick_or_nbr6_needs_wake(dir_c, hdr_c, bdim_c, cbx, cby, cbz)) continue;

                double bx_min = ox_c + (double)(cbx * 4) * h_c - pad_w;
                double bx_max = ox_c + (double)(cbx * 4 + 4) * h_c + pad_w;
                double by_min = oy_c + (double)(cby * 4) * h_c - pad_w;
                double by_max = oy_c + (double)(cby * 4 + 4) * h_c + pad_w;
                double bz_min = oz_c + (double)(cbz * 4) * h_c - pad_w;
                double bz_max = oz_c + (double)(cbz * 4 + 4) * h_c + pad_w;

                int fbx0 = (int)floor((bx_min - ox_f) * inv_hf) >> 2;
                int fbx1 = (int)ceil((bx_max - ox_f) * inv_hf) >> 2;
                int fby0 = (int)floor((by_min - oy_f) * inv_hf) >> 2;
                int fby1 = (int)ceil((by_max - oy_f) * inv_hf) >> 2;
                int fbz0 = (int)floor((bz_min - oz_f) * inv_hf) >> 2;
                int fbz1 = (int)ceil((bz_max - oz_f) * inv_hf) >> 2;
                if (fbx0 < 0) fbx0 = 0;
                if (fbx1 >= bdim_f) fbx1 = bdim_f - 1;
                if (fby0 < 0) fby0 = 0;
                if (fby1 >= bdim_f) fby1 = bdim_f - 1;
                if (fbz0 < 0) fbz0 = 0;
                if (fbz1 >= bdim_f) fbz1 = bdim_f - 1;

                bool has_active_fine = false;
                for (int fz = fbz0; fz <= fbz1 && !has_active_fine; fz++) {
                    for (int fy = fby0; fy <= fby1 && !has_active_fine; fy++) {
                        for (int fx = fbx0; fx <= fbx1 && !has_active_fine; fx++) {
                            uint32_t fsl = dir_f[(fz * bdim_f + fy) * bdim_f + fx];
                            if (fsl == 0u) continue;
                            if ((fsl & CPDE_FOLD_BIT) != 0u &&
                                ((fsl & CPDE_PAYLOAD30) & CPDE_FOLD_TAG_MASK) == CPDE_SOLID_FOLD_TAG) {
                                continue;
                            }
                            has_active_fine = true;
                        }
                    }
                }
                if (has_active_fine) {
                    out_wake_c[cbi] = 1u;
                    n_woken++;
                }
            }
        }
    }
    return n_woken;
}

/* Beta-Weighted Conservative & Intensive Fine -> Coarse Restriction (`:f32`)!
 *   - Channels in `conserve_mask` preserve exact cut-cell integral `h_c^3 * beta_c * u_c == sum(V_{f cap c} * beta_f * u_f)`.
 *   - Channels outside `conserve_mask` compute intensive volume-weighted average `sum(w_ov * beta_f * u_f) / sum(w_ov * beta_f)`. */
static inline int cpde_restrict_nested_f32_c(
    const uint32_t* dir_f, const uint32_t* hdr_f, const float* src_f,
    const float* fpal_f, const uint8_t* sp_f,
    int bdim_f, int n_ch,
    double ox_f, double oy_f, double oz_f, double h_f,
    const uint32_t* dir_c, const uint32_t* hdr_c, float* dst_c,
    const uint8_t* sp_c,
    int bdim_c,
    double ox_c, double oy_c, double oz_c, double h_c,
    int collar_vox, int ch_mask, int conserve_mask
) {
    if (!dir_f || !hdr_f || !src_f || !dir_c || !hdr_c || !dst_c || n_ch <= 0) return 0;
    int cx0, cx1, cy0, cy1, cz0, cz1;
    if (!cpde_nested_inscribed_coarse_box(
            bdim_c, ox_c, oy_c, oz_c, h_c,
            bdim_f, ox_f, oy_f, oz_f, h_f, collar_vox,
            &cx0, &cx1, &cy0, &cy1, &cz0, &cz1)) {
        return 0;
    }
    bool any_ch = false;
    for (int c = 0; c < n_ch; c++) { if (cpde_filter_has_ch(ch_mask, c)) { any_ch = true; break; } }
    if (!any_ch) return 0;
    const int fdim   = bdim_f * 4;
    const double inv_hf  = 1.0 / h_f;
    const double inv_hc3 = 1.0 / (h_c * h_c * h_c);
    double acc_stk[CPDE_STACK_CH];
    double* acc = (n_ch <= CPDE_STACK_CH) ? acc_stk : (double*)malloc((size_t)n_ch * sizeof(double));
    if (!acc) return 0;
    int restricted_cells = 0;

    for (int cz = cz0; cz < cz1; cz++) {
        double zc0 = oz_c + (double)cz * h_c;
        double zc1 = zc0 + h_c;
        int fz0 = (int)floor((zc0 - oz_f) * inv_hf);
        int fz1 = (int)ceil((zc1 - oz_f) * inv_hf);
        if (fz0 < 0) fz0 = 0;
        if (fz1 > fdim) fz1 = fdim;

        for (int cy = cy0; cy < cy1; cy++) {
            double yc0 = oy_c + (double)cy * h_c;
            double yc1 = yc0 + h_c;
            int fy0 = (int)floor((yc0 - oy_f) * inv_hf);
            int fy1 = (int)ceil((yc1 - oy_f) * inv_hf);
            if (fy0 < 0) fy0 = 0;
            if (fy1 > fdim) fy1 = fdim;

            for (int cx = cx0; cx < cx1; cx++) {
                int cbi = ((cz >> 2) * bdim_c + (cy >> 2)) * bdim_c + (cx >> 2);
                uint32_t csl = dir_c[cbi];
                if (csl == 0u || (csl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t cpid = csl & CPDE_PAYLOAD30;
                const uint32_t* chdr8 = &hdr_c[(size_t)cpid * 8u];
                int cbit = cpde_local_bit(cx & 3, cy & 3, cz & 3);
                if (cpde_hdr_bit(chdr8, 2, cbit)) continue;

                uint8_t csq = sp_c ? sp_c[(size_t)cpid * 64u + (size_t)cbit] : 0u;
                double beta_c = (double)cpde_cut_vol(0u, cpde_decode_sdf_vox(csq, 0u));

                double xc0 = ox_c + (double)cx * h_c;
                double xc1 = xc0 + h_c;
                int fx0 = (int)floor((xc0 - ox_f) * inv_hf);
                int fx1 = (int)ceil((xc1 - ox_f) * inv_hf);
                if (fx0 < 0) fx0 = 0;
                if (fx1 > fdim) fx1 = fdim;

                double b_sum = 0.0;
                for (int c = 0; c < n_ch; c++) acc[c] = 0.0;

                for (int fz = fz0; fz < fz1; fz++) {
                    double zf0 = oz_f + (double)fz * h_f;
                    double lz_ov = fmin(zc1, zf0 + h_f) - fmax(zc0, zf0);
                    if (lz_ov <= 0.0) continue;
                    for (int fy = fy0; fy < fy1; fy++) {
                        double yf0 = oy_f + (double)fy * h_f;
                        double ly_ov = fmin(yc1, yf0 + h_f) - fmax(yc0, yf0);
                        if (ly_ov <= 0.0) continue;
                        double yz_ov = lz_ov * ly_ov;
                        for (int fx = fx0; fx < fx1; fx++) {
                            double xf0 = ox_f + (double)fx * h_f;
                            double lx_ov = fmin(xc1, xf0 + h_f) - fmax(xc0, xf0);
                            if (lx_ov <= 0.0) continue;
                            double w_ov = (lx_ov * yz_ov) * inv_hc3;

                            uint32_t fsl = dir_f[((fz >> 2) * bdim_f + (fy >> 2)) * bdim_f + (fx >> 2)];
                            if (fsl == 0u) {
                                b_sum += w_ov;
                                continue;
                            }
                            if ((fsl & CPDE_FOLD_BIT) != 0u) {
                                uint32_t pay = fsl & CPDE_PAYLOAD30;
                                uint32_t tag = pay & CPDE_FOLD_TAG_MASK;
                                if (tag == CPDE_SOLID_FOLD_TAG) continue;
                                b_sum += w_ov;
                                if (tag == CPDE_STATE_FOLD_TAG && fpal_f) {
                                    uint32_t pal = pay & 0x3Fu;
                                    for (int c = 0; c < n_ch; c++) {
                                        if (cpde_filter_has_ch(ch_mask, c)) {
                                            acc[c] += w_ov * (double)fpal_f[(size_t)pal * (size_t)n_ch + (size_t)c];
                                        }
                                    }
                                } else if (cpde_filter_has_ch(ch_mask, 0)) {
                                    acc[0] += w_ov * ((double)(pay & 0xFFFFu) * (1.0 / 256.0));
                                }
                            } else {
                                uint32_t fpid = fsl & CPDE_PAYLOAD30;
                                int fbit = cpde_local_bit(fx & 3, fy & 3, fz & 3);
                                if (cpde_hdr_bit(&hdr_f[(size_t)fpid * 8u], 2, fbit)) continue;
                                uint8_t fsq = sp_f ? sp_f[(size_t)fpid * 64u + (size_t)fbit] : 0u;
                                double beta_f = (double)cpde_cut_vol(0u, cpde_decode_sdf_vox(fsq, 0u));
                                double wb = w_ov * beta_f;
                                b_sum += wb;
                                size_t fbase = (size_t)fpid * (size_t)n_ch * 64u + (size_t)fbit;
                                for (int c = 0; c < n_ch; c++) {
                                    if (cpde_filter_has_ch(ch_mask, c)) {
                                        acc[c] += wb * (double)src_f[fbase + (size_t)c * 64u];
                                    }
                                }
                            }
                        }
                    }
                }

                size_t cbase = (size_t)cpid * (size_t)n_ch * 64u + (size_t)cbit;
                for (int c = 0; c < n_ch; c++) {
                    if (!cpde_filter_has_ch(ch_mask, c)) continue;
                    bool cons = cpde_bits_has_ch(conserve_mask, c);
                    double out_v = cons
                        ? (acc[c] / fmax(1.0e-7, beta_c))
                        : ((b_sum > 1.0e-7) ? (acc[c] / b_sum) : 0.0);
                    dst_c[cbase + (size_t)c * 64u] = (float)out_v;
                }
                restricted_cells++;
            }
        }
    }
    if (acc != acc_stk) free(acc);
    return restricted_cells;
}

/* Beta-Weighted Conservative & Intensive Fine -> Coarse Restriction (`:storage :f16` `pack2x16float`)! */
static inline int cpde_restrict_nested_f16_c(
    const uint32_t* dir_f, const uint32_t* hdr_f, const uint32_t* src_f_h,
    const float* fpal_f, const uint8_t* sp_f,
    int bdim_f, int n_ch,
    double ox_f, double oy_f, double oz_f, double h_f,
    const uint32_t* dir_c, const uint32_t* hdr_c, uint32_t* dst_c_h,
    const uint8_t* sp_c,
    int bdim_c,
    double ox_c, double oy_c, double oz_c, double h_c,
    int collar_vox, int ch_mask, int conserve_mask
) {
    if (!dir_f || !hdr_f || !src_f_h || !dir_c || !hdr_c || !dst_c_h || n_ch <= 0) return 0;
    int cx0, cx1, cy0, cy1, cz0, cz1;
    if (!cpde_nested_inscribed_coarse_box(
            bdim_c, ox_c, oy_c, oz_c, h_c,
            bdim_f, ox_f, oy_f, oz_f, h_f, collar_vox,
            &cx0, &cx1, &cy0, &cy1, &cz0, &cz1)) {
        return 0;
    }
    const int npairs = (n_ch + 1) >> 1;
    bool any_ch = false;
    for (int c = 0; c < n_ch; c++) { if (cpde_filter_has_ch(ch_mask, c)) { any_ch = true; break; } }
    if (!any_ch) return 0;
    const int fdim   = bdim_f * 4;
    const double inv_hf  = 1.0 / h_f;
    const double inv_hc3 = 1.0 / (h_c * h_c * h_c);
    double acc_stk[CPDE_STACK_CH];
    double* acc = (n_ch <= CPDE_STACK_CH) ? acc_stk : (double*)malloc((size_t)n_ch * sizeof(double));
    if (!acc) return 0;
    int restricted_cells = 0;

    for (int cz = cz0; cz < cz1; cz++) {
        double zc0 = oz_c + (double)cz * h_c;
        double zc1 = zc0 + h_c;
        int fz0 = (int)floor((zc0 - oz_f) * inv_hf);
        int fz1 = (int)ceil((zc1 - oz_f) * inv_hf);
        if (fz0 < 0) fz0 = 0;
        if (fz1 > fdim) fz1 = fdim;

        for (int cy = cy0; cy < cy1; cy++) {
            double yc0 = oy_c + (double)cy * h_c;
            double yc1 = yc0 + h_c;
            int fy0 = (int)floor((yc0 - oy_f) * inv_hf);
            int fy1 = (int)ceil((yc1 - oy_f) * inv_hf);
            if (fy0 < 0) fy0 = 0;
            if (fy1 > fdim) fy1 = fdim;

            for (int cx = cx0; cx < cx1; cx++) {
                int cbi = ((cz >> 2) * bdim_c + (cy >> 2)) * bdim_c + (cx >> 2);
                uint32_t csl = dir_c[cbi];
                if (csl == 0u || (csl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t cpid = csl & CPDE_PAYLOAD30;
                const uint32_t* chdr8 = &hdr_c[(size_t)cpid * 8u];
                int cbit = cpde_local_bit(cx & 3, cy & 3, cz & 3);
                if (cpde_hdr_bit(chdr8, 2, cbit)) continue;

                uint8_t csq = sp_c ? sp_c[(size_t)cpid * 64u + (size_t)cbit] : 0u;
                double beta_c = (double)cpde_cut_vol(0u, cpde_decode_sdf_vox(csq, 0u));

                double xc0 = ox_c + (double)cx * h_c;
                double xc1 = xc0 + h_c;
                int fx0 = (int)floor((xc0 - ox_f) * inv_hf);
                int fx1 = (int)ceil((xc1 - ox_f) * inv_hf);
                if (fx0 < 0) fx0 = 0;
                if (fx1 > fdim) fx1 = fdim;

                double b_sum = 0.0;
                for (int c = 0; c < n_ch; c++) acc[c] = 0.0;

                for (int fz = fz0; fz < fz1; fz++) {
                    double zf0 = oz_f + (double)fz * h_f;
                    double lz_ov = fmin(zc1, zf0 + h_f) - fmax(zc0, zf0);
                    if (lz_ov <= 0.0) continue;
                    for (int fy = fy0; fy < fy1; fy++) {
                        double yf0 = oy_f + (double)fy * h_f;
                        double ly_ov = fmin(yc1, yf0 + h_f) - fmax(yc0, yf0);
                        if (ly_ov <= 0.0) continue;
                        double yz_ov = lz_ov * ly_ov;
                        for (int fx = fx0; fx < fx1; fx++) {
                            double xf0 = ox_f + (double)fx * h_f;
                            double lx_ov = fmin(xc1, xf0 + h_f) - fmax(xc0, xf0);
                            if (lx_ov <= 0.0) continue;
                            double w_ov = (lx_ov * yz_ov) * inv_hc3;

                            uint32_t fsl = dir_f[((fz >> 2) * bdim_f + (fy >> 2)) * bdim_f + (fx >> 2)];
                            if (fsl == 0u) {
                                b_sum += w_ov;
                                continue;
                            }
                            if ((fsl & CPDE_FOLD_BIT) != 0u) {
                                uint32_t pay = fsl & CPDE_PAYLOAD30;
                                uint32_t tag = pay & CPDE_FOLD_TAG_MASK;
                                if (tag == CPDE_SOLID_FOLD_TAG) continue;
                                b_sum += w_ov;
                                if (tag == CPDE_STATE_FOLD_TAG && fpal_f) {
                                    uint32_t pal = pay & 0x3Fu;
                                    for (int c = 0; c < n_ch; c++) {
                                        if (cpde_filter_has_ch(ch_mask, c)) {
                                            acc[c] += w_ov * (double)fpal_f[(size_t)pal * (size_t)n_ch + (size_t)c];
                                        }
                                    }
                                } else if (cpde_filter_has_ch(ch_mask, 0)) {
                                    acc[0] += w_ov * ((double)(pay & 0xFFFFu) * (1.0 / 256.0));
                                }
                            } else {
                                uint32_t fpid = fsl & CPDE_PAYLOAD30;
                                int fbit = cpde_local_bit(fx & 3, fy & 3, fz & 3);
                                if (cpde_hdr_bit(&hdr_f[(size_t)fpid * 8u], 2, fbit)) continue;
                                uint8_t fsq = sp_f ? sp_f[(size_t)fpid * 64u + (size_t)fbit] : 0u;
                                double beta_f = (double)cpde_cut_vol(0u, cpde_decode_sdf_vox(fsq, 0u));
                                double wb = w_ov * beta_f;
                                b_sum += wb;
                                for (int c = 0; c < n_ch; c++) {
                                    if (cpde_filter_has_ch(ch_mask, c)) {
                                        acc[c] += wb * (double)cpde_read_f16_chan_cell(src_f_h, n_ch, fpid, c, fbit);
                                    }
                                }
                            }
                        }
                    }
                }

                size_t chbase = (size_t)cpid * (size_t)npairs * 64u;
                for (int pr = 0; pr < npairs; pr++) {
                    float v0, v1;
                    cinterop_unpack2x16(dst_c_h[chbase + (size_t)pr * 64u + (size_t)cbit], &v0, &v1);
                    int c0 = pr * 2, c1 = c0 + 1;
                    if (cpde_filter_has_ch(ch_mask, c0)) {
                        bool cons0 = cpde_bits_has_ch(conserve_mask, c0);
                        v0 = (float)(cons0 ? (acc[c0] / fmax(1.0e-7, beta_c)) : ((b_sum > 1.0e-7) ? (acc[c0] / b_sum) : 0.0));
                    }
                    if (c1 < n_ch) {
                        if (cpde_filter_has_ch(ch_mask, c1)) {
                            bool cons1 = cpde_bits_has_ch(conserve_mask, c1);
                            v1 = (float)(cons1 ? (acc[c1] / fmax(1.0e-7, beta_c)) : ((b_sum > 1.0e-7) ? (acc[c1] / b_sum) : 0.0));
                        }
                    } else {
                        v1 = 0.0f;
                    }
                    dst_c_h[chbase + (size_t)pr * 64u + (size_t)cbit] = cinterop_pack2x16(v0, v1);
                }
                restricted_cells++;
            }
        }
    }
    if (acc != acc_stk) free(acc);
    return restricted_cells;
}

/* Return bounding volume `(cx1 - cx0 + 2) * (cy1 - cy0 + 2) * (cz1 - cz0 + 2)` of the 1-coarse-cell reflux ring box. */
static inline int cpde_nested_seam_ring_vol_c(
    int bdim_c, double ox_c, double oy_c, double oz_c, double h_c,
    int bdim_f, double ox_f, double oy_f, double oz_f, double h_f,
    int collar_vox
) {
    int cx0, cx1, cy0, cy1, cz0, cz1;
    if (!cpde_nested_inscribed_coarse_box(
            bdim_c, ox_c, oy_c, oz_c, h_c,
            bdim_f, ox_f, oy_f, oz_f, h_f, collar_vox,
            &cx0, &cx1, &cy0, &cy1, &cz0, &cz1)) {
        return 0;
    }
    return (cx1 - cx0 + 2) * (cy1 - cy0 + 2) * (cz1 - cz0 + 2);
}

/* Integrate signed coarse mass `sum_{c in [cx0..cx1)} h_c^3 * beta_c * u_c` for all channels `0..n_ch-1`. */
static inline void cpde_nested_coarse_core_mass_c(
    const uint32_t* dir_c, const uint32_t* hdr_c, const float* src_c,
    const float* fpal_c, const uint8_t* sp_c,
    int bdim_c, int n_ch, double ox_c, double oy_c, double oz_c, double h_c,
    int bdim_f, double ox_f, double oy_f, double oz_f, double h_f,
    int collar_vox, double* out_mass
) {
    if (!out_mass || n_ch <= 0) return;
    for (int c = 0; c < n_ch; c++) out_mass[c] = 0.0;
    if (!dir_c || !hdr_c || !src_c) return;
    int cx0, cx1, cy0, cy1, cz0, cz1;
    if (!cpde_nested_inscribed_coarse_box(
            bdim_c, ox_c, oy_c, oz_c, h_c,
            bdim_f, ox_f, oy_f, oz_f, h_f, collar_vox,
            &cx0, &cx1, &cy0, &cy1, &cz0, &cz1)) {
        return;
    }
    const double vol_c = h_c * h_c * h_c;
    for (int cz = cz0; cz < cz1; cz++) {
        for (int cy = cy0; cy < cy1; cy++) {
            for (int cx = cx0; cx < cx1; cx++) {
                uint32_t sl = dir_c[((cz >> 2) * bdim_c + (cy >> 2)) * bdim_c + (cx >> 2)];
                if (sl == 0u) continue;
                if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    uint32_t tag = pay & CPDE_FOLD_TAG_MASK;
                    if (tag == CPDE_SOLID_FOLD_TAG) continue;
                    if (tag == CPDE_STATE_FOLD_TAG && fpal_c) {
                        uint32_t pal = pay & 0x3Fu;
                        for (int c = 0; c < n_ch; c++) {
                            out_mass[c] += vol_c * (double)fpal_c[(size_t)pal * (size_t)n_ch + (size_t)c];
                        }
                    } else {
                        out_mass[0] += vol_c * ((double)(pay & 0xFFFFu) * (1.0 / 256.0));
                    }
                } else {
                    uint32_t pid = sl & CPDE_PAYLOAD30;
                    int bit = cpde_local_bit(cx & 3, cy & 3, cz & 3);
                    if (cpde_hdr_bit(&hdr_c[(size_t)pid * 8u], 2, bit)) continue;
                    uint8_t sq = sp_c ? sp_c[(size_t)pid * 64u + (size_t)bit] : 0u;
                    double beta = (double)cpde_cut_vol(0u, cpde_decode_sdf_vox(sq, 0u));
                    double dv = vol_c * beta;
                    size_t fbase = (size_t)pid * (size_t)n_ch * 64u + (size_t)bit;
                    for (int c = 0; c < n_ch; c++) {
                        out_mass[c] += dv * (double)src_c[fbase + (size_t)c * 64u];
                    }
                }
            }
        }
    }
}

/* Integrate fine exterior collar mass `sum_{f} V_{f \ Omega_seam} * beta_f * u_f` across `0..n_ch-1`
 * AND bin each fine collar cell into its nearest coarse ring cell `[cx0-1..cx1] x [cy0-1..cy1] x [cz0-1..cz1]`. */
static inline void cpde_nested_collar_ring_mass_c(
    const uint32_t* dir_f, const uint32_t* hdr_f, const float* src_f,
    const float* fpal_f, const uint8_t* sp_f,
    int bdim_f, int n_ch, double ox_f, double oy_f, double oz_f, double h_f,
    int bdim_c, double ox_c, double oy_c, double oz_c, double h_c,
    int collar_vox,
    double* out_collar_mass, double* out_ring_mass, int ring_cap_cells
) {
    if (!out_collar_mass || n_ch <= 0) return;
    for (int c = 0; c < n_ch; c++) out_collar_mass[c] = 0.0;
    if (out_ring_mass && ring_cap_cells > 0) {
        memset(out_ring_mass, 0, (size_t)ring_cap_cells * (size_t)n_ch * sizeof(double));
    }
    if (!dir_f || !hdr_f || !src_f) return;
    int cx0, cx1, cy0, cy1, cz0, cz1;
    if (!cpde_nested_inscribed_coarse_box(
            bdim_c, ox_c, oy_c, oz_c, h_c,
            bdim_f, ox_f, oy_f, oz_f, h_f, collar_vox,
            &cx0, &cx1, &cy0, &cy1, &cz0, &cz1)) {
        return;
    }

    const double sx0 = ox_c + (double)cx0 * h_c, sx1 = ox_c + (double)cx1 * h_c;
    const double sy0 = oy_c + (double)cy0 * h_c, sy1 = oy_c + (double)cy1 * h_c;
    const double sz0 = oz_c + (double)cz0 * h_c, sz1 = oz_c + (double)cz1 * h_c;
    const double vol_f  = h_f * h_f * h_f;
    const double inv_hc = 1.0 / h_c;
    const int rx_dim = cx1 - cx0 + 2;
    const int ry_dim = cy1 - cy0 + 2;
    const int rz_dim = cz1 - cz0 + 2;
    const int r_vol  = rx_dim * ry_dim * rz_dim;

    for (int fbz = 0; fbz < bdim_f; fbz++) {
        double bz0 = oz_f + (double)(fbz * 4) * h_f;
        double bz1 = bz0 + 4.0 * h_f;
        for (int fby = 0; fby < bdim_f; fby++) {
            double by0 = oy_f + (double)(fby * 4) * h_f;
            double by1 = by0 + 4.0 * h_f;
            for (int fbx = 0; fbx < bdim_f; fbx++) {
                double bx0 = ox_f + (double)(fbx * 4) * h_f;
                double bx1 = bx0 + 4.0 * h_f;
                if (bx0 >= sx0 + 1e-9 && bx1 <= sx1 - 1e-9 &&
                    by0 >= sy0 + 1e-9 && by1 <= sy1 - 1e-9 &&
                    bz0 >= sz0 + 1e-9 && bz1 <= sz1 - 1e-9) {
                    continue;
                }
                uint32_t fsl = dir_f[(fbz * bdim_f + fby) * bdim_f + fbx];
                if (fsl == 0u) continue;
                bool is_fold = (fsl & CPDE_FOLD_BIT) != 0u;
                uint32_t pay = fsl & CPDE_PAYLOAD30;
                if (is_fold && (pay & CPDE_FOLD_TAG_MASK) == CPDE_SOLID_FOLD_TAG) continue;

                const uint32_t* fhdr8 = is_fold ? NULL : &hdr_f[(size_t)pay * 8u];
                for (int lz = 0; lz < 4; lz++) {
                    int fz = fbz * 4 + lz;
                    double z0 = oz_f + (double)fz * h_f, z1 = z0 + h_f;
                    double iz = fmax(0.0, fmin(sz1, z1) - fmax(sz0, z0));
                    for (int ly = 0; ly < 4; ly++) {
                        int fy = fby * 4 + ly;
                        double y0 = oy_f + (double)fy * h_f, y1 = y0 + h_f;
                        double iy = fmax(0.0, fmin(sy1, y1) - fmax(sy0, y0));
                        for (int lx = 0; lx < 4; lx++) {
                            int fx = fbx * 4 + lx;
                            double x0 = ox_f + (double)fx * h_f, x1 = x0 + h_f;
                            double ix = fmax(0.0, fmin(sx1, x1) - fmax(sx0, x0));
                            double v_ext = vol_f - (ix * iy * iz);
                            if (v_ext <= 1.0e-15 * vol_f) continue;

                            int bit = cpde_local_bit(lx, ly, lz);
                            if (!is_fold && cpde_hdr_bit(fhdr8, 2, bit)) continue;
                            double beta = 1.0;
                            if (!is_fold) {
                                uint8_t sq = sp_f ? sp_f[(size_t)pay * 64u + (size_t)bit] : 0u;
                                beta = (double)cpde_cut_vol(0u, cpde_decode_sdf_vox(sq, 0u));
                            }
                            double dv = v_ext * beta;

                            int rix = (int)floor(((0.5 * (x0 + x1)) - ox_c) * inv_hc) - (cx0 - 1);
                            int riy = (int)floor(((0.5 * (y0 + y1)) - oy_c) * inv_hc) - (cy0 - 1);
                            int riz = (int)floor(((0.5 * (z0 + z1)) - oz_c) * inv_hc) - (cz0 - 1);
                            if (rix < 0) rix = 0;
                            if (rix >= rx_dim) rix = rx_dim - 1;
                            if (riy < 0) riy = 0;
                            if (riy >= ry_dim) riy = ry_dim - 1;
                            if (riz < 0) riz = 0;
                            if (riz >= rz_dim) riz = rz_dim - 1;
                            int r_idx = (riz * ry_dim + riy) * rx_dim + rix;

                            for (int c = 0; c < n_ch; c++) {
                                double uv = 0.0;
                                if (is_fold) {
                                    if ((pay & CPDE_FOLD_TAG_MASK) == CPDE_STATE_FOLD_TAG && fpal_f) {
                                        uv = (double)fpal_f[(size_t)(pay & 0x3Fu) * (size_t)n_ch + (size_t)c];
                                    } else if (c == 0) {
                                        uv = (double)(pay & 0xFFFFu) * (1.0 / 256.0);
                                    }
                                } else {
                                    uv = (double)src_f[((size_t)pay * (size_t)n_ch + (size_t)c) * 64u + (size_t)bit];
                                }
                                double dm = dv * uv;
                                out_collar_mass[c] += dm;
                                if (out_ring_mass && r_vol <= ring_cap_cells) {
                                    out_ring_mass[(size_t)r_idx * (size_t)n_ch + (size_t)c] += dm;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/* Apply exact 2-way Berger-Colella seam reflux `delta_phi[c] = Phi_f[c] - Phi_c[c]` onto the 1-coarse-cell
 * open ring surrounding `[cx0..cx1) x [cy0..cy1) x [cz0..cz1)`, weighted locally by `ring_df` flux activity! */
static inline void cpde_nested_apply_reflux_c(
    const uint32_t* dir_c, const uint32_t* hdr_c, float* dst_c, const uint8_t* sp_c,
    int bdim_c, int n_ch, int wm_c,
    double ox_c, double oy_c, double oz_c, double h_c,
    int bdim_f, double ox_f, double oy_f, double oz_f, double h_f,
    int collar_vox, int reflux_mask,
    const double* delta_phi8, const double* ring_df, int ring_cap_cells
) {
    if (!dir_c || !hdr_c || !dst_c || !delta_phi8 || n_ch <= 0 || reflux_mask == 0) return;
    int cx0, cx1, cy0, cy1, cz0, cz1;
    if (!cpde_nested_inscribed_coarse_box(
            bdim_c, ox_c, oy_c, oz_c, h_c,
            bdim_f, ox_f, oy_f, oz_f, h_f, collar_vox,
            &cx0, &cx1, &cy0, &cy1, &cz0, &cz1)) {
        return;
    }
    const int cdim   = bdim_c * 4;
    const int rx_dim = cx1 - cx0 + 2;
    const int ry_dim = cy1 - cy0 + 2;
    const int rz_dim = cz1 - cz0 + 2;
    const int r_vol  = rx_dim * ry_dim * rz_dim;
    const double vol_c = h_c * h_c * h_c;

    for (int c = 0; c < n_ch; c++) {
        if (!cpde_bits_has_ch(reflux_mask, c)) continue;
        double dphi = delta_phi8[c];
        if (fabs(dphi) <= 1.0e-15) continue;
        double sgn = (dphi >= 0.0) ? 1.0 : -1.0;

        double act_w_sum  = 0.0;
        double beta_w_sum = 0.0;

        for (int riz = 0; riz < rz_dim; riz++) {
            int cz_raw = (cz0 - 1) + riz;
            for (int riy = 0; riy < ry_dim; riy++) {
                int cy_raw = (cy0 - 1) + riy;
                for (int rix = 0; rix < rx_dim; rix++) {
                    int cx_raw = (cx0 - 1) + rix;
                    if (cx_raw >= cx0 && cx_raw < cx1 &&
                        cy_raw >= cy0 && cy_raw < cy1 &&
                        cz_raw >= cz0 && cz_raw < cz1) {
                        continue;
                    }
                    bool oob = (cx_raw < 0 || cx_raw >= cdim || cy_raw < 0 || cy_raw >= cdim || cz_raw < 0 || cz_raw >= cdim);
                    if (oob && wm_c != 0) continue;
                    int cx = (wm_c == 0) ? cpde_wrap_coord(cx_raw, cdim) : cx_raw;
                    int cy = (wm_c == 0) ? cpde_wrap_coord(cy_raw, cdim) : cy_raw;
                    int cz = (wm_c == 0) ? cpde_wrap_coord(cz_raw, cdim) : cz_raw;

                    uint32_t csl = dir_c[((cz >> 2) * bdim_c + (cy >> 2)) * bdim_c + (cx >> 2)];
                    if (csl == 0u || (csl & CPDE_FOLD_BIT) != 0u) continue;
                    uint32_t cpid = csl & CPDE_PAYLOAD30;
                    int cbit = cpde_local_bit(cx & 3, cy & 3, cz & 3);
                    if (cpde_hdr_bit(&hdr_c[(size_t)cpid * 8u], 2, cbit)) continue;

                    uint8_t csq = sp_c ? sp_c[(size_t)cpid * 64u + (size_t)cbit] : 0u;
                    double beta_c = (double)cpde_cut_vol(0u, cpde_decode_sdf_vox(csq, 0u));
                    beta_w_sum += beta_c;

                    if (ring_df && r_vol <= ring_cap_cells) {
                        int r_idx = (riz * ry_dim + riy) * rx_dim + rix;
                        double df = sgn * ring_df[(size_t)r_idx * (size_t)n_ch + (size_t)c];
                        if (df > 0.0) act_w_sum += df;
                    }
                }
            }
        }

        if (beta_w_sum <= 1.0e-12) continue;
        bool use_act = (act_w_sum > 1.0e-14);
        double norm_inv = 1.0 / (use_act ? act_w_sum : beta_w_sum);

        for (int riz = 0; riz < rz_dim; riz++) {
            int cz_raw = (cz0 - 1) + riz;
            for (int riy = 0; riy < ry_dim; riy++) {
                int cy_raw = (cy0 - 1) + riy;
                for (int rix = 0; rix < rx_dim; rix++) {
                    int cx_raw = (cx0 - 1) + rix;
                    if (cx_raw >= cx0 && cx_raw < cx1 &&
                        cy_raw >= cy0 && cy_raw < cy1 &&
                        cz_raw >= cz0 && cz_raw < cz1) {
                        continue;
                    }
                    bool oob = (cx_raw < 0 || cx_raw >= cdim || cy_raw < 0 || cy_raw >= cdim || cz_raw < 0 || cz_raw >= cdim);
                    if (oob && wm_c != 0) continue;
                    int cx = (wm_c == 0) ? cpde_wrap_coord(cx_raw, cdim) : cx_raw;
                    int cy = (wm_c == 0) ? cpde_wrap_coord(cy_raw, cdim) : cy_raw;
                    int cz = (wm_c == 0) ? cpde_wrap_coord(cz_raw, cdim) : cz_raw;

                    uint32_t csl = dir_c[((cz >> 2) * bdim_c + (cy >> 2)) * bdim_c + (cx >> 2)];
                    if (csl == 0u || (csl & CPDE_FOLD_BIT) != 0u) continue;
                    uint32_t cpid = csl & CPDE_PAYLOAD30;
                    int cbit = cpde_local_bit(cx & 3, cy & 3, cz & 3);
                    if (cpde_hdr_bit(&hdr_c[(size_t)cpid * 8u], 2, cbit)) continue;

                    uint8_t csq = sp_c ? sp_c[(size_t)cpid * 64u + (size_t)cbit] : 0u;
                    double beta_c = (double)cpde_cut_vol(0u, cpde_decode_sdf_vox(csq, 0u));

                    double w = beta_c;
                    if (use_act) {
                        int r_idx = (riz * ry_dim + riy) * rx_dim + rix;
                        double df = sgn * ring_df[(size_t)r_idx * (size_t)n_ch + (size_t)c];
                        w = (df > 0.0) ? df : 0.0;
                    }
                    if (w <= 0.0) continue;

                    double dm_cell = dphi * (w * norm_inv);
                    double du_cell = dm_cell / (vol_c * fmax(1.0e-7, beta_c));
                    size_t idx = ((size_t)cpid * (size_t)n_ch + (size_t)c) * 64u + (size_t)cbit;
                    dst_c[idx] = (float)((double)dst_c[idx] + du_cell);
                }
            }
        }
    }
}

/* Precompute race-free per-ring-cell GPU reflux increments `out_du[r_idx * (n_ch + 1) + 0..n_ch]`:
 *   - `out_du[r_idx * (n_ch + 1) + 0]` = `1.0f` if `r_idx` is the unique canonical owner of `(cpid, cbit)` with non-zero reflux, else `0.0f`
 *   - `out_du[r_idx * (n_ch + 1) + 1 + c]` = exact `du_cell` increment for channel `c` (`0..n_ch-1`)
 * Returns the number of canonical coarse ring cells with non-zero reflux (`0` => skip GPU dispatch). */
static inline int cpde_nested_prepare_reflux_du_c(
    const uint32_t* dir_c, const uint32_t* hdr_c, const uint8_t* sp_c,
    int bdim_c, int pcap_c, int n_ch, int wm_c,
    double ox_c, double oy_c, double oz_c, double h_c,
    int bdim_f, double ox_f, double oy_f, double oz_f, double h_f,
    int collar_vox, int reflux_mask,
    const double* delta_phi, const double* ring_df, int ring_cap_cells,
    float* out_du
) {
    if (!dir_c || !hdr_c || !delta_phi || !out_du || n_ch <= 0 || pcap_c <= 0 || reflux_mask == 0) return 0;
    int cx0, cx1, cy0, cy1, cz0, cz1;
    if (!cpde_nested_inscribed_coarse_box(
            bdim_c, ox_c, oy_c, oz_c, h_c,
            bdim_f, ox_f, oy_f, oz_f, h_f, collar_vox,
            &cx0, &cx1, &cy0, &cy1, &cz0, &cz1)) {
        return 0;
    }
    const int cdim   = bdim_c * 4;
    const int rx_dim = cx1 - cx0 + 2;
    const int ry_dim = cy1 - cy0 + 2;
    const int rz_dim = cz1 - cz0 + 2;
    const int r_vol  = rx_dim * ry_dim * rz_dim;
    const size_t stride = (size_t)(n_ch + 1);
    memset(out_du, 0, (size_t)r_vol * stride * sizeof(float));

    const size_t n_slots = (size_t)pcap_c * 64u;
    int* slot_owner = (int*)malloc(n_slots * sizeof(int));
    if (!slot_owner) return 0;
    for (size_t i = 0; i < n_slots; i++) slot_owner[i] = -1;

    const double vol_c = h_c * h_c * h_c;
    int n_owners = 0;

    for (int c = 0; c < n_ch; c++) {
        if (!cpde_bits_has_ch(reflux_mask, c)) continue;
        double dphi = delta_phi[c];
        if (fabs(dphi) <= 1.0e-15) continue;
        double sgn = (dphi >= 0.0) ? 1.0 : -1.0;

        double act_w_sum  = 0.0;
        double beta_w_sum = 0.0;

        for (int riz = 0; riz < rz_dim; riz++) {
            int cz_raw = (cz0 - 1) + riz;
            for (int riy = 0; riy < ry_dim; riy++) {
                int cy_raw = (cy0 - 1) + riy;
                for (int rix = 0; rix < rx_dim; rix++) {
                    int cx_raw = (cx0 - 1) + rix;
                    if (cx_raw >= cx0 && cx_raw < cx1 &&
                        cy_raw >= cy0 && cy_raw < cy1 &&
                        cz_raw >= cz0 && cz_raw < cz1) {
                        continue;
                    }
                    bool oob = (cx_raw < 0 || cx_raw >= cdim || cy_raw < 0 || cy_raw >= cdim || cz_raw < 0 || cz_raw >= cdim);
                    if (oob && wm_c != 0) continue;
                    int cx = (wm_c == 0) ? cpde_wrap_coord(cx_raw, cdim) : cx_raw;
                    int cy = (wm_c == 0) ? cpde_wrap_coord(cy_raw, cdim) : cy_raw;
                    int cz = (wm_c == 0) ? cpde_wrap_coord(cz_raw, cdim) : cz_raw;

                    uint32_t csl = dir_c[((cz >> 2) * bdim_c + (cy >> 2)) * bdim_c + (cx >> 2)];
                    if (csl == 0u || (csl & CPDE_FOLD_BIT) != 0u) continue;
                    uint32_t cpid = csl & CPDE_PAYLOAD30;
                    int cbit = cpde_local_bit(cx & 3, cy & 3, cz & 3);
                    if (cpde_hdr_bit(&hdr_c[(size_t)cpid * 8u], 2, cbit)) continue;

                    uint8_t csq = sp_c ? sp_c[(size_t)cpid * 64u + (size_t)cbit] : 0u;
                    double beta_c = (double)cpde_cut_vol(0u, cpde_decode_sdf_vox(csq, 0u));
                    beta_w_sum += beta_c;

                    if (ring_df && r_vol <= ring_cap_cells) {
                        int r_idx = (riz * ry_dim + riy) * rx_dim + rix;
                        double df = sgn * ring_df[(size_t)r_idx * (size_t)n_ch + (size_t)c];
                        if (df > 0.0) act_w_sum += df;
                    }
                }
            }
        }

        if (beta_w_sum <= 1.0e-12) continue;
        bool use_act = (act_w_sum > 1.0e-14);
        double norm_inv = 1.0 / (use_act ? act_w_sum : beta_w_sum);

        for (int riz = 0; riz < rz_dim; riz++) {
            int cz_raw = (cz0 - 1) + riz;
            for (int riy = 0; riy < ry_dim; riy++) {
                int cy_raw = (cy0 - 1) + riy;
                for (int rix = 0; rix < rx_dim; rix++) {
                    int cx_raw = (cx0 - 1) + rix;
                    if (cx_raw >= cx0 && cx_raw < cx1 &&
                        cy_raw >= cy0 && cy_raw < cy1 &&
                        cz_raw >= cz0 && cz_raw < cz1) {
                        continue;
                    }
                    bool oob = (cx_raw < 0 || cx_raw >= cdim || cy_raw < 0 || cy_raw >= cdim || cz_raw < 0 || cz_raw >= cdim);
                    if (oob && wm_c != 0) continue;
                    int cx = (wm_c == 0) ? cpde_wrap_coord(cx_raw, cdim) : cx_raw;
                    int cy = (wm_c == 0) ? cpde_wrap_coord(cy_raw, cdim) : cy_raw;
                    int cz = (wm_c == 0) ? cpde_wrap_coord(cz_raw, cdim) : cz_raw;

                    uint32_t csl = dir_c[((cz >> 2) * bdim_c + (cy >> 2)) * bdim_c + (cx >> 2)];
                    if (csl == 0u || (csl & CPDE_FOLD_BIT) != 0u) continue;
                    uint32_t cpid = csl & CPDE_PAYLOAD30;
                    if ((int)cpid >= pcap_c) continue;
                    int cbit = cpde_local_bit(cx & 3, cy & 3, cz & 3);
                    if (cpde_hdr_bit(&hdr_c[(size_t)cpid * 8u], 2, cbit)) continue;

                    uint8_t csq = sp_c ? sp_c[(size_t)cpid * 64u + (size_t)cbit] : 0u;
                    double beta_c = (double)cpde_cut_vol(0u, cpde_decode_sdf_vox(csq, 0u));

                    int r_idx = (riz * ry_dim + riy) * rx_dim + rix;
                    double w = beta_c;
                    if (use_act) {
                        double df = sgn * ring_df[(size_t)r_idx * (size_t)n_ch + (size_t)c];
                        w = (df > 0.0) ? df : 0.0;
                    }
                    if (w <= 0.0) continue;

                    double dm_cell = dphi * (w * norm_inv);
                    double du_cell = dm_cell / (vol_c * fmax(1.0e-7, beta_c));
                    size_t key = (size_t)cpid * 64u + (size_t)cbit;
                    int own = slot_owner[key];
                    if (own < 0) {
                        own = r_idx;
                        slot_owner[key] = own;
                        out_du[(size_t)own * stride + 0u] = 1.0f;
                        n_owners++;
                    }
                    out_du[(size_t)own * stride + 1u + (size_t)c] += (float)du_cell;
                }
            }
        }
    }
    free(slot_owner);
    return n_owners;
}

/* Signed composite multi-resolution integral `int_{Omega_c \ Omega_seam} beta_c u_c dV + int_{Omega_seam} beta_f u_f dV`! */
static inline double cpde_composite_nested_mass_c(
    const uint32_t* dir_c, const uint32_t* hdr_c, const float* src_c,
    const float* fpal_c, const uint8_t* sp_c,
    int bdim_c, int n_ch, double ox_c, double oy_c, double oz_c, double h_c,
    const uint32_t* dir_f, const uint32_t* hdr_f, const float* src_f,
    const float* fpal_f, const uint8_t* sp_f,
    int bdim_f, double ox_f, double oy_f, double oz_f, double h_f,
    int collar_vox, int ch
) {
    if (!dir_c || !hdr_c || !src_c || !dir_f || !hdr_f || !src_f || ch < 0 || ch >= n_ch) return 0.0;
    int cx0 = 0, cx1 = 0, cy0 = 0, cy1 = 0, cz0 = 0, cz1 = 0;
    bool has_seam = cpde_nested_inscribed_coarse_box(
        bdim_c, ox_c, oy_c, oz_c, h_c,
        bdim_f, ox_f, oy_f, oz_f, h_f, collar_vox,
        &cx0, &cx1, &cy0, &cy1, &cz0, &cz1);

    const double vol_c = h_c * h_c * h_c;
    double m_total = 0.0;

    for (int cbz = 0; cbz < bdim_c; cbz++) {
        for (int cby = 0; cby < bdim_c; cby++) {
            for (int cbx = 0; cbx < bdim_c; cbx++) {
                uint32_t sl = dir_c[(cbz * bdim_c + cby) * bdim_c + cbx];
                if (sl == 0u) continue;
                bool is_fold = (sl & CPDE_FOLD_BIT) != 0u;
                uint32_t pay = sl & CPDE_PAYLOAD30;
                if (is_fold && (pay & CPDE_FOLD_TAG_MASK) == CPDE_SOLID_FOLD_TAG) continue;
                const uint32_t* h8 = is_fold ? NULL : &hdr_c[(size_t)pay * 8u];

                for (int lz = 0; lz < 4; lz++) {
                    int cz = cbz * 4 + lz;
                    for (int ly = 0; ly < 4; ly++) {
                        int cy = cby * 4 + ly;
                        for (int lx = 0; lx < 4; lx++) {
                            int cx = cbx * 4 + lx;
                            if (has_seam &&
                                cx >= cx0 && cx < cx1 &&
                                cy >= cy0 && cy < cy1 &&
                                cz >= cz0 && cz < cz1) {
                                continue;
                            }
                            int bit = cpde_local_bit(lx, ly, lz);
                            if (!is_fold && cpde_hdr_bit(h8, 2, bit)) continue;
                            double beta = 1.0;
                            double uv   = 0.0;
                            if (is_fold) {
                                if ((pay & CPDE_FOLD_TAG_MASK) == CPDE_STATE_FOLD_TAG && fpal_c) {
                                    uv = (double)fpal_c[(size_t)(pay & 0x3Fu) * (size_t)n_ch + (size_t)ch];
                                } else if (ch == 0) {
                                    uv = (double)(pay & 0xFFFFu) * (1.0 / 256.0);
                                }
                            } else {
                                uint8_t sq = sp_c ? sp_c[(size_t)pay * 64u + (size_t)bit] : 0u;
                                beta = (double)cpde_cut_vol(0u, cpde_decode_sdf_vox(sq, 0u));
                                uv   = (double)src_c[((size_t)pay * (size_t)n_ch + (size_t)ch) * 64u + (size_t)bit];
                            }
                            m_total += vol_c * beta * uv;
                        }
                    }
                }
            }
        }
    }

    if (!has_seam) return m_total;

    const double sx0 = ox_c + (double)cx0 * h_c, sx1 = ox_c + (double)cx1 * h_c;
    const double sy0 = oy_c + (double)cy0 * h_c, sy1 = oy_c + (double)cy1 * h_c;
    const double sz0 = oz_c + (double)cz0 * h_c, sz1 = oz_c + (double)cz1 * h_c;

    for (int fbz = 0; fbz < bdim_f; fbz++) {
        for (int fby = 0; fby < bdim_f; fby++) {
            for (int fbx = 0; fbx < bdim_f; fbx++) {
                uint32_t fsl = dir_f[(fbz * bdim_f + fby) * bdim_f + fbx];
                if (fsl == 0u) continue;
                bool is_fold = (fsl & CPDE_FOLD_BIT) != 0u;
                uint32_t pay = fsl & CPDE_PAYLOAD30;
                if (is_fold && (pay & CPDE_FOLD_TAG_MASK) == CPDE_SOLID_FOLD_TAG) continue;
                const uint32_t* fh8 = is_fold ? NULL : &hdr_f[(size_t)pay * 8u];

                for (int lz = 0; lz < 4; lz++) {
                    double z0 = oz_f + (double)(fbz * 4 + lz) * h_f;
                    double iz = fmax(0.0, fmin(sz1, z0 + h_f) - fmax(sz0, z0));
                    if (iz <= 0.0) continue;
                    for (int ly = 0; ly < 4; ly++) {
                        double y0 = oy_f + (double)(fby * 4 + ly) * h_f;
                        double iy = fmax(0.0, fmin(sy1, y0 + h_f) - fmax(sy0, y0));
                        if (iy <= 0.0) continue;
                        for (int lx = 0; lx < 4; lx++) {
                            double x0 = ox_f + (double)(fbx * 4 + lx) * h_f;
                            double ix = fmax(0.0, fmin(sx1, x0 + h_f) - fmax(sx0, x0));
                            if (ix <= 0.0) continue;
                            double v_in = ix * iy * iz;
                            int bit = cpde_local_bit(lx, ly, lz);
                            if (!is_fold && cpde_hdr_bit(fh8, 2, bit)) continue;
                            double beta = 1.0;
                            double uv   = 0.0;
                            if (is_fold) {
                                if ((pay & CPDE_FOLD_TAG_MASK) == CPDE_STATE_FOLD_TAG && fpal_f) {
                                    uv = (double)fpal_f[(size_t)(pay & 0x3Fu) * (size_t)n_ch + (size_t)ch];
                                } else if (ch == 0) {
                                    uv = (double)(pay & 0xFFFFu) * (1.0 / 256.0);
                                }
                            } else {
                                uint8_t sq = sp_f ? sp_f[(size_t)pay * 64u + (size_t)bit] : 0u;
                                beta = (double)cpde_cut_vol(0u, cpde_decode_sdf_vox(sq, 0u));
                                uv   = (double)src_f[((size_t)pay * (size_t)n_ch + (size_t)ch) * 64u + (size_t)bit];
                            }
                            m_total += v_in * beta * uv;
                        }
                    }
                }
            }
        }
    }
    return m_total;
}

#include "pde_adjoint_runtime.h"

#endif /* CARP_PDE_RUNTIME_H */
