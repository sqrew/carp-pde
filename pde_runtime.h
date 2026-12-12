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

#endif /* CARP_PDE_RUNTIME_H */
