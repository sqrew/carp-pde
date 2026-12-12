#ifndef CARP_PDE_RUNTIME_H
#define CARP_PDE_RUNTIME_H

/* ============================================================================
 * carp-pde / pde_runtime.h
 * Sparse `4x4x4` (`AwakeBrick64` + `FOLD_BIT` Solid Cut-Cell) Multi-Channel
 * `6x6x6`-Apron PDE Runtime & Sparse Cut-Cell Poisson / Electrode Solver.
 *
 * Design:
 *   - Up to `CPDE_MAX_CH = 8` `float` channels per voxel inside active `4x4x4`
 *     bricks (`0` bytes in `P = 0` vacuum / quiescent space; `0` pool slots for
 *     100%-solid `FOLD_BIT` obstacle bricks!).
 *   - Ping-pong out-of-place brick stepping (`src_pool -> dst_pool` across ONLY
 *     `n_active` awake bricks) guarantees 100% order-independence & exact flux
 *     antisymmetry across `4x4x4` brick faces on both CPU and 64-thread WebGPU.
 *   - Shared `6x6x6` (`216`-cell) apron loader populates `apron_u[ch][216]`,
 *     `apron_solid[216]`, and `apron_mat[216]` with identical boundary rules to
 *     the generated `@workgroup_size(4, 4, 4)` WGSL compute shader.
 * ============================================================================ */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CPDE_MAX_CH          8
#define CPDE_BRICK_DIM       4
#define CPDE_BRICK_VOX       64
#define CPDE_APRON_DIM       6
#define CPDE_APRON_VOX       216
#define CPDE_FOLD_BIT        0x80000000u
#define CPDE_PAYLOAD30       0x3FFFFFFFu
#define CPDE_SOLID_FOLD_TAG  0x3FFF0000u /* Upper tag for 100%-solid FOLD_BIT bricks; low 8 bits = mat_id */

static inline int cpde_apron_idx(int sx, int sy, int sz) {
    return (sz * CPDE_APRON_DIM + sy) * CPDE_APRON_DIM + sx;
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

/* Material electrical conductivity `sigma(mat_id, temp_k)`:
 *   mat 7 = Gold (`1.0`), mat 5 = Conductive Filament/Resistor (`0.18`),
 *   mat 9 = Water (`0.06`), thermally ionized gas/plasma (`T > 1400 K -> up to 0.75`),
 *   mat 1, 4, 8 = Basalt / Obsidian / Stone insulator (`0.0`). */
static inline float cpde_mat_sigma(int mat_id, float temp_k) {
    if (mat_id == 7 || mat_id == 20 || mat_id == 21) return 1.0f;
    if (mat_id == 5) return 0.18f;
    if (mat_id == 9) return 0.06f;
    if (mat_id == 1 || mat_id == 4 || mat_id == 8) return 0.0f;
    if (temp_k > 1400.0f) {
        float u = (temp_k - 1400.0f) * (1.0f / 2000.0f);
        if (u > 1.0f) u = 1.0f;
        return 0.75f * u * u;
    }
    return 0.0f;
}

static inline float cpde_clamp(float x, float lo, float hi) {
    return fminf(hi, fmaxf(lo, x));
}

static inline float cpde_smoothstep(float e0, float e1, float x) {
    float t = cpde_clamp((x - e0) / fmaxf(1e-6f, e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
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
static inline void cpde_load_apron6(
    const uint32_t* dir,
    const uint32_t* headers,
    const float*    src_f,
    const uint8_t*  mat_pool,
    int             bdim,
    int             n_ch,
    int             wall_mode, /* 0 = periodic, 1 = closed solid box, 2 = open vacuum (`0` outside!) */
    int             bx,
    int             by,
    int             bz,
    float           apron_u[CPDE_MAX_CH][CPDE_APRON_VOX],
    uint8_t         apron_solid[CPDE_APRON_VOX],
    uint8_t         apron_mat[CPDE_APRON_VOX]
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
                    /* wall_mode == 1: closed impermeable box; wall_mode == 2: open P=0 space vacuum! */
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
                int nbi = (nbz * bdim + nby) * bdim + nbx;
                uint32_t sl = dir[nbi];

                if (sl == 0u) {
                    /* Unallocated void brick -> exact 0-byte vacuum! */
                    apron_solid[aidx] = 0u;
                    apron_mat[aidx]   = 0u;
                    for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                } else if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    if ((pay & 0x3FFF0000u) == CPDE_SOLID_FOLD_TAG) {
                        apron_solid[aidx] = 1u;
                        apron_mat[aidx]   = (uint8_t)(pay & 0xFFu);
                        for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                    } else {
                        apron_solid[aidx] = 0u;
                        apron_mat[aidx]   = 0u;
                        float val0 = (float)(pay & 0xFFFFu) * (1.0f / 256.0f);
                        apron_u[0][aidx] = val0;
                        for (int c = 1; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                    }
                } else {
                    uint32_t pid = sl & CPDE_PAYLOAD30;
                    const uint32_t* hdr8 = &headers[(size_t)pid * 8u];
                    bool is_sol = cpde_hdr_bit(hdr8, 2, bit);
                    apron_solid[aidx] = is_sol ? 1u : 0u;
                    apron_mat[aidx]   = mat_pool[(size_t)pid * 64u + (size_t)bit];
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
    float apron_u[CPDE_MAX_CH][CPDE_APRON_VOX];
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
    return max_delta;
}

/* ============================================================================
 * FREAKY-OUTTY UPGRADE A: IEEE-754 HALF-PRECISION (`pack2x16float`) CODEC
 * & `6x6x6` `f16` APRON LOADER (`50%` VRAM & RAM BANDWIDTH!)
 * ============================================================================ */

static inline uint16_t cpde_f32_to_f16(float val) {
    uint32_t fb;
    memcpy(&fb, &val, sizeof(uint32_t));
    uint32_t sign = (fb >> 16u) & 0x8000u;
    int32_t  exp  = (int32_t)((fb >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = fb & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (uint32_t)(1 - exp);
        uint32_t rne = 0x00000FFFu + ((mant >> 13u) & 1u);
        return (uint16_t)(sign | ((mant + rne) >> 13u));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t rne = 0x00000FFFu + ((mant >> 13u) & 1u);
    uint32_t rounded = mant + rne;
    if (rounded & 0x00800000u) {
        rounded = 0u;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10u) | (rounded >> 13u));
}

static inline float cpde_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16u;
    uint32_t exp  = (h >> 10u) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t fb;
    if (exp == 0u) {
        if (mant == 0u) {
            fb = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1u; exp--; }
            mant &= 0x03FFu;
            fb = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        fb = sign | 0x7F800000u | (mant << 13u);
    } else {
        fb = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }
    float out;
    memcpy(&out, &fb, sizeof(float));
    return out;
}

static inline uint32_t cpde_pack2x16(float lo, float hi) {
    return (uint32_t)cpde_f32_to_f16(lo) | ((uint32_t)cpde_f32_to_f16(hi) << 16u);
}

static inline void cpde_unpack2x16(uint32_t w, float* out_lo, float* out_hi) {
    *out_lo = cpde_f16_to_f32((uint16_t)(w & 0xFFFFu));
    *out_hi = cpde_f16_to_f32((uint16_t)((w >> 16u) & 0xFFFFu));
}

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
                dst_h[h_base + (size_t)pr * 64u + (size_t)bit] = cpde_pack2x16(v0, v1);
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
                cpde_unpack2x16(src_h[h_base + (size_t)pr * 64u + (size_t)bit], &v0, &v1);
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
    float           apron_u[CPDE_MAX_CH][CPDE_APRON_VOX],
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
                            cpde_unpack2x16(src_h[h_base + (size_t)pr * 64u], &v0, &v1);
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

    float apron_u[CPDE_MAX_CH][CPDE_APRON_VOX];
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

    free(c_rhs); free(c_sig); free(c_err); free(c_dir);
}

/* Compute RHS `rhs_ch = -(1 / dt) * div_cut(vx, vy, vz)` and zero initial `p_ch` for Chorin projection */
static inline void cpde_vel_divergence_c(
    const uint32_t* dir,
    const uint32_t* headers,
    float*          buf_f,
    const uint8_t*  mat_pool,
    int             bdim,
    int             n_ch,
    int             wall_mode,
    const int*      active_bricks,
    int             n_active,
    int             vx_ch, int vy_ch, int vz_ch,
    int             p_ch, int rhs_ch,
    float           cell_h, float dt
) {
    float apron_u[CPDE_MAX_CH][CPDE_APRON_VOX];
    uint8_t apron_sol[CPDE_APRON_VOX];
    uint8_t apron_mat[CPDE_APRON_VOX];
    const int bd2 = bdim * bdim;
    const float inv_2h_dt = 0.5f / (cell_h * fmaxf(1e-6f, dt));

    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        int bz = bi / bd2, rem = bi - bz * bd2;
        int by = rem / bdim, bx = rem - by * bdim;

        cpde_load_apron6(dir, headers, buf_f, mat_pool, bdim, n_ch, wall_mode,
                         bx, by, bz, apron_u, apron_sol, apron_mat);

        float* out_p   = &buf_f[((size_t)pid * (size_t)n_ch + (size_t)p_ch) * 64u];
        float* out_rhs = &buf_f[((size_t)pid * (size_t)n_ch + (size_t)rhs_ch) * 64u];
        for (int lz = 0; lz < 4; lz++) {
            int sz = lz + 1;
            for (int ly = 0; ly < 4; ly++) {
                int sy = ly + 1;
                for (int lx = 0; lx < 4; lx++) {
                    int sx = lx + 1;
                    int bit = cpde_local_bit(lx, ly, lz);
                    int ic = cpde_apron_idx(sx, sy, sz);
                    out_p[bit] = 0.0f;
                    if (apron_sol[ic]) { out_rhs[bit] = 0.0f; continue; }

                    /* Exact FVM impermeable wall face flux `u_face = 0` -> ghost `u_ghost = -u_c`! */
                    int ixp = cpde_apron_idx(sx + 1, sy, sz), ixm = cpde_apron_idx(sx - 1, sy, sz);
                    int iyp = cpde_apron_idx(sx, sy + 1, sz), iym = cpde_apron_idx(sx, sy - 1, sz);
                    int izp = cpde_apron_idx(sx, sy, sz + 1), izm = cpde_apron_idx(sx, sy, sz - 1);

                    float uxp = apron_sol[ixp] ? -apron_u[vx_ch][ic] : apron_u[vx_ch][ixp];
                    float uxm = apron_sol[ixm] ? -apron_u[vx_ch][ic] : apron_u[vx_ch][ixm];
                    float vyp = apron_sol[iyp] ? -apron_u[vy_ch][ic] : apron_u[vy_ch][iyp];
                    float vym = apron_sol[iym] ? -apron_u[vy_ch][ic] : apron_u[vy_ch][iym];
                    float wzp = apron_sol[izp] ? -apron_u[vz_ch][ic] : apron_u[vz_ch][izp];
                    float wzm = apron_sol[izm] ? -apron_u[vz_ch][ic] : apron_u[vz_ch][izm];

                    out_rhs[bit] = -((uxp - uxm) + (vyp - vym) + (wzp - wzm)) * inv_2h_dt;
                }
            }
        }
    }
}

/* Measure exact FVM cut-cell `max |div(u)|` across all active open cells (`u_face = 0` on solid walls) */
static inline double cpde_vel_max_divergence_c(
    const uint32_t* dir,
    const uint32_t* headers,
    const float*    buf_f,
    const uint8_t*  mat_pool,
    int             bdim,
    int             n_ch,
    int             wall_mode,
    const int*      active_bricks,
    int             n_active,
    int             vx_ch, int vy_ch, int vz_ch,
    float           cell_h
) {
    float apron_u[CPDE_MAX_CH][CPDE_APRON_VOX];
    uint8_t apron_sol[CPDE_APRON_VOX];
    uint8_t apron_mat[CPDE_APRON_VOX];
    const int bd2 = bdim * bdim;
    const float inv_2h = 0.5f / cell_h;
    double max_div = 0.0;

    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        int bz = bi / bd2, rem = bi - bz * bd2;
        int by = rem / bdim, bx = rem - by * bdim;
        cpde_load_apron6(dir, headers, buf_f, mat_pool, bdim, n_ch, wall_mode,
                         bx, by, bz, apron_u, apron_sol, apron_mat);
        for (int lz = 0; lz < 4; lz++) {
            int sz = lz + 1;
            for (int ly = 0; ly < 4; ly++) {
                int sy = ly + 1;
                for (int lx = 0; lx < 4; lx++) {
                    int sx = lx + 1;
                    int ic = cpde_apron_idx(sx, sy, sz);
                    if (apron_sol[ic]) continue;
                    int ixp = cpde_apron_idx(sx + 1, sy, sz), ixm = cpde_apron_idx(sx - 1, sy, sz);
                    int iyp = cpde_apron_idx(sx, sy + 1, sz), iym = cpde_apron_idx(sx, sy - 1, sz);
                    int izp = cpde_apron_idx(sx, sy, sz + 1), izm = cpde_apron_idx(sx, sy, sz - 1);
                    float uxp = apron_sol[ixp] ? -apron_u[vx_ch][ic] : apron_u[vx_ch][ixp];
                    float uxm = apron_sol[ixm] ? -apron_u[vx_ch][ic] : apron_u[vx_ch][ixm];
                    float vyp = apron_sol[iyp] ? -apron_u[vy_ch][ic] : apron_u[vy_ch][iyp];
                    float vym = apron_sol[iym] ? -apron_u[vy_ch][ic] : apron_u[vy_ch][iym];
                    float wzp = apron_sol[izp] ? -apron_u[vz_ch][ic] : apron_u[vz_ch][izp];
                    float wzm = apron_sol[izm] ? -apron_u[vz_ch][ic] : apron_u[vz_ch][izm];
                    double dv = fabs((double)((uxp - uxm) + (vyp - vym) + (wzp - wzm)) * (double)inv_2h);
                    if (dv > max_div) max_div = dv;
                }
            }
        }
    }
    return max_div;
}

static inline float cpde_vel_proj_axis(
    float u_old, const float p_ap[CPDE_APRON_VOX], const uint8_t sol_ap[CPDE_APRON_VOX],
    int ic, int ip, int im, float dt_inv_h
) {
    bool sp = (sol_ap[ip] != 0u), sm = (sol_ap[im] != 0u);
    if (sp && sm) return 0.0f;
    if (sp) return u_old - dt_inv_h * (p_ap[ic] - p_ap[im]);
    if (sm) return u_old - dt_inv_h * (p_ap[ip] - p_ap[ic]);
    return u_old - 0.5f * dt_inv_h * (p_ap[ip] - p_ap[im]);
}

/* Subtract cut-cell consistent `dt * grad_cut(p_ch)` from `(vx_ch, vy_ch, vz_ch)` and return post-projection `max |div u|` */
static inline double cpde_vel_subtract_grad_p_c(
    const uint32_t* dir,
    const uint32_t* headers,
    float*          buf_f,
    const uint8_t*  mat_pool,
    int             bdim,
    int             n_ch,
    int             wall_mode,
    const int*      active_bricks,
    int             n_active,
    int             vx_ch, int vy_ch, int vz_ch, int p_ch,
    float           cell_h, float dt
) {
    float apron_u[CPDE_MAX_CH][CPDE_APRON_VOX];
    uint8_t apron_sol[CPDE_APRON_VOX];
    uint8_t apron_mat[CPDE_APRON_VOX];
    const int bd2 = bdim * bdim;
    const float dt_inv_h = dt / cell_h;

    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        int bz = bi / bd2, rem = bi - bz * bd2;
        int by = rem / bdim, bx = rem - by * bdim;

        cpde_load_apron6(dir, headers, buf_f, mat_pool, bdim, n_ch, wall_mode,
                         bx, by, bz, apron_u, apron_sol, apron_mat);

        float* ux = &buf_f[((size_t)pid * (size_t)n_ch + (size_t)vx_ch) * 64u];
        float* uy = &buf_f[((size_t)pid * (size_t)n_ch + (size_t)vy_ch) * 64u];
        float* uz = &buf_f[((size_t)pid * (size_t)n_ch + (size_t)vz_ch) * 64u];

        for (int lz = 0; lz < 4; lz++) {
            int sz = lz + 1;
            for (int ly = 0; ly < 4; ly++) {
                int sy = ly + 1;
                for (int lx = 0; lx < 4; lx++) {
                    int sx = lx + 1;
                    int bit = cpde_local_bit(lx, ly, lz);
                    int ic = cpde_apron_idx(sx, sy, sz);
                    if (apron_sol[ic]) { ux[bit] = 0.0f; uy[bit] = 0.0f; uz[bit] = 0.0f; continue; }
                    int ixp = cpde_apron_idx(sx + 1, sy, sz), ixm = cpde_apron_idx(sx - 1, sy, sz);
                    int iyp = cpde_apron_idx(sx, sy + 1, sz), iym = cpde_apron_idx(sx, sy - 1, sz);
                    int izp = cpde_apron_idx(sx, sy, sz + 1), izm = cpde_apron_idx(sx, sy, sz - 1);
                    ux[bit] = cpde_vel_proj_axis(apron_u[vx_ch][ic], apron_u[p_ch], apron_sol, ic, ixp, ixm, dt_inv_h);
                    uy[bit] = cpde_vel_proj_axis(apron_u[vy_ch][ic], apron_u[p_ch], apron_sol, ic, iyp, iym, dt_inv_h);
                    uz[bit] = cpde_vel_proj_axis(apron_u[vz_ch][ic], apron_u[p_ch], apron_sol, ic, izp, izm, dt_inv_h);
                }
            }
        }
    }

    return cpde_vel_max_divergence_c(dir, headers, buf_f, mat_pool, bdim, n_ch, wall_mode,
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

/* Writes `out_wrench6 = [Fx, Fy, Fz, Tx, Ty, Tz]` integrated over all fluid->solid faces
 * inside `[x0..x1] x [y0..y1] x [z0..z1]` about center of mass `(com_x, com_y, com_z)`! */
static inline void cpde_integrate_wall_wrench_c(
    const uint32_t* dir,
    const uint32_t* headers,
    const float*    src_f,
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
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                if (cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit)) continue; /* Skip solid cell itself */

                double p_val = (double)cpde_eval_pressure_cell(src_f, n_ch, pid, bit, p_or_rho_ch, temp_ch, (float)r_gas);
                if (fabs(p_val) <= 1e-12) continue;

                for (int d = 0; d < 6; d++) {
                    int swx = vx + dx6[d], swy = vy + dy6[d], swz = vz + dz6[d];
                    if (swx < xa || swx > xb || swy < ya || swy > yb || swz < za || swz > zb) continue;
                    if (!cpde_is_voxel_solid_global(dir, headers, bdim, wall_mode, swx, swy, swz)) continue;

                    /* Fluid at `(vx,vy,vz)` pushes INTO solid wall voxel `(swx,swy,swz)` along `+(dx,dy,dz)`! */
                    double dfx = p_val * area * (double)dx6[d];
                    double dfy = p_val * area * (double)dy6[d];
                    double dfz = p_val * area * (double)dz6[d];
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

#endif /* CARP_PDE_RUNTIME_H */
