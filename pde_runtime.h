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
#define CPDE_APRON8_DIM      8
#define CPDE_APRON8_VOX      512
#define CPDE_MAT_LUT_WORDS   1024 /* 256 materials * 4 floats: [sigma, kappa, tensile_scale, is_dirichlet] */
#define CPDE_FOLD_PAL_CAP    64
#define CPDE_FOLD_PAL_WORDS  512  /* 64 state-palette slots * 8 channels */
#define CPDE_FOLD_BIT        0x80000000u
#define CPDE_PAYLOAD30       0x3FFFFFFFu
#define CPDE_FOLD_TAG_MASK   0x3FFF0000u
#define CPDE_SOLID_FOLD_TAG  0x3FFF0000u /* Upper tag for 100%-solid FOLD_BIT bricks; low 8 bits = mat_id */
#define CPDE_STATE_FOLD_TAG  0x3FFE0000u /* Upper tag for 100%-open uniform non-zero FOLD_BIT bricks; low 6 bits = pal_id */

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

/* Van Leer Monotonized-Central (MC) TVD slope limiter for 2nd-order crisp `div-muscl` & `advect2`! */
static inline float cpde_mc_lim(float dm, float dp) {
    if (dm * dp <= 0.0f) return 0.0f;
    float c = 0.5f * (dm + dp);
    float m = 2.0f * fminf(fabsf(dm), fabsf(dp));
    float mag = fminf(fabsf(c), m);
    return (c >= 0.0f) ? mag : -mag;
}

/* Programmable 256-Material Property LUT (`[sigma, thermal_k, tensile_scale, is_dirichlet]` per mat_id) */
static inline void cpde_init_default_mat_lut(float* lut) {
    for (int m = 0; m < 256; m++) {
        lut[m * 4 + 0] = 0.0f;                      /* sigma */
        lut[m * 4 + 1] = (m == 0) ? 1.0f : 0.15f;   /* thermal_k */
        lut[m * 4 + 2] = 1.0f;                      /* tensile_scale */
        lut[m * 4 + 3] = 0.0f;                      /* is_dirichlet */
    }
    /* Backwards-compatible default material table */
    lut[5  * 4 + 0] = 0.18f; lut[5  * 4 + 1] = 0.60f; lut[5  * 4 + 2] = 0.85f; /* Resistive spark filament */
    lut[7  * 4 + 0] = 1.00f; lut[7  * 4 + 1] = 2.50f; lut[7  * 4 + 2] = 1.50f; /* Gold conductor */
    lut[9  * 4 + 0] = 0.06f; lut[9  * 4 + 1] = 0.80f; lut[9  * 4 + 2] = 0.10f; /* Electrolyte / water */
    lut[20 * 4 + 0] = 1.00f; lut[20 * 4 + 1] = 2.50f; lut[20 * 4 + 2] = 2.00f; lut[20 * 4 + 3] = 1.0f; /* +V Anode */
    lut[21 * 4 + 0] = 1.00f; lut[21 * 4 + 1] = 2.50f; lut[21 * 4 + 2] = 2.00f; lut[21 * 4 + 3] = 1.0f; /* 0V Ground */
}

static inline float cpde_lut_sigma(const float* mat_lut, int mat_id, float temp_k) {
    if (!mat_lut) return cpde_mat_sigma(mat_id, temp_k);
    int m = mat_id & 255;
    float s0 = mat_lut[m * 4 + 0];
    if (s0 > 0.0f) return s0;
    if (m == 0 && temp_k > 1400.0f) {
        float u = fminf(1.0f, (temp_k - 1400.0f) * (1.0f / 2000.0f));
        return 0.75f * u * u;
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

static inline float cpde_eval_pressure_fold(
    const float* fold_pal, int pal_id, int p_or_rho_ch, int temp_ch, float r_gas
) {
    if (!fold_pal) return 0.0f;
    int b = (pal_id & 63) * CPDE_MAX_CH;
    float v0 = fold_pal[b + p_or_rho_ch];
    if (temp_ch >= 0 && r_gas > 0.0f) {
        return v0 * r_gas * fold_pal[b + temp_ch];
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
                if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    if ((pay & CPDE_FOLD_TAG_MASK) == CPDE_STATE_FOLD_TAG) {
                        p_val = (double)cpde_eval_pressure_fold(fold_pal, (int)(pay & 0x3Fu), p_or_rho_ch, temp_ch, (float)r_gas);
                    } else {
                        continue;
                    }
                } else {
                    uint32_t pid = sl & CPDE_PAYLOAD30;
                    int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                    if (cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit)) continue; /* Skip solid cell itself */
                    p_val = (double)cpde_eval_pressure_cell(src_f, n_ch, pid, bit, p_or_rho_ch, temp_ch, (float)r_gas);
                }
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

static inline void cpde_integrate_wall_wrench_c(
    const uint32_t* dir, const uint32_t* headers, const float* src_f,
    int bdim, int n_ch, int wall_mode, int p_or_rho_ch, int temp_ch,
    double r_gas, double cell_h,
    int x0, int x1, int y0, int y1, int z0, int z1,
    double com_x, double com_y, double com_z, double* out_wrench6
) {
    cpde_integrate_wall_wrench_ex(dir, headers, src_f, NULL, bdim, n_ch, wall_mode, p_or_rho_ch, temp_ch,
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
    const uint32_t* dir, const uint32_t* headers, const float* src_f, const uint8_t* mat_pool,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    int bdim, int n_ch, int wall_mode, int bx, int by, int bz,
    int adim, int halo,
    float apron_u[CPDE_MAX_CH][CPDE_APRON8_VOX],
    uint8_t apron_solid[CPDE_APRON8_VOX],
    uint8_t apron_mat[CPDE_APRON8_VOX]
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
                    apron_solid[aidx] = (wall_mode == 1) ? 1u : 0u;
                    apron_mat[aidx]   = (wall_mode == 1) ? 1u : 0u;
                    for (int c = 0; c < n_ch; c++) {
                        apron_u[c][aidx] = (wall_mode == 1 && (solid_mask & (1 << c)) != 0 && solid_amb) ? solid_amb[c] : 0.0f;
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
                    for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                } else if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    uint32_t tag = pay & CPDE_FOLD_TAG_MASK;
                    if (tag == CPDE_SOLID_FOLD_TAG) {
                        apron_solid[aidx] = 1u;
                        apron_mat[aidx]   = (uint8_t)(pay & 0xFFu);
                        for (int c = 0; c < n_ch; c++) {
                            apron_u[c][aidx] = ((solid_mask & (1 << c)) != 0 && solid_amb) ? solid_amb[c] : 0.0f;
                        }
                    } else if (tag == CPDE_STATE_FOLD_TAG) {
                        apron_solid[aidx] = 0u; apron_mat[aidx] = 0u;
                        int pal_id = (int)(pay & 0x3Fu);
                        for (int c = 0; c < n_ch; c++) {
                            apron_u[c][aidx] = fold_pal ? fold_pal[pal_id * CPDE_MAX_CH + c] : 0.0f;
                        }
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
                    size_t base = (size_t)pid * (size_t)n_ch * 64u + (size_t)bit;
                    if (is_sol) {
                        for (int c = 0; c < n_ch; c++) {
                            apron_u[c][aidx] = ((solid_mask & (1 << c)) != 0) ? src_f[base + (size_t)c * 64u] : 0.0f;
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
    float apron_u[CPDE_MAX_CH][CPDE_APRON8_VOX],
    uint8_t apron_solid[CPDE_APRON8_VOX],
    uint8_t apron_mat[CPDE_APRON8_VOX]
) {
    cpde_load_apron_conj(dir, headers, src_f, mat_pool, NULL, NULL, 0,
                         bdim, n_ch, wall_mode, bx, by, bz, adim, halo,
                         apron_u, apron_solid, apron_mat);
}

static inline void cpde_load_apron_f16_conj(
    const uint32_t* dir, const uint32_t* headers, const uint32_t* src_h, const uint8_t* mat_pool,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    int bdim, int n_ch, int wall_mode, int bx, int by, int bz,
    int adim, int halo,
    float apron_u[CPDE_MAX_CH][CPDE_APRON8_VOX],
    uint8_t apron_solid[CPDE_APRON8_VOX],
    uint8_t apron_mat[CPDE_APRON8_VOX]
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
                    apron_solid[aidx] = (wall_mode == 1) ? 1u : 0u;
                    apron_mat[aidx]   = (wall_mode == 1) ? 1u : 0u;
                    for (int c = 0; c < n_ch; c++) {
                        apron_u[c][aidx] = (wall_mode == 1 && (solid_mask & (1 << c)) != 0 && solid_amb) ? solid_amb[c] : 0.0f;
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
                    for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                } else if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    uint32_t tag = pay & CPDE_FOLD_TAG_MASK;
                    if (tag == CPDE_SOLID_FOLD_TAG) {
                        apron_solid[aidx] = 1u;
                        apron_mat[aidx]   = (uint8_t)(pay & 0xFFu);
                        for (int c = 0; c < n_ch; c++) {
                            apron_u[c][aidx] = ((solid_mask & (1 << c)) != 0 && solid_amb) ? solid_amb[c] : 0.0f;
                        }
                    } else if (tag == CPDE_STATE_FOLD_TAG) {
                        apron_solid[aidx] = 0u; apron_mat[aidx] = 0u;
                        int pal_id = (int)(pay & 0x3Fu);
                        for (int c = 0; c < n_ch; c++) {
                            apron_u[c][aidx] = fold_pal ? fold_pal[pal_id * CPDE_MAX_CH + c] : 0.0f;
                        }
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
                    size_t h_base = (size_t)pid * (size_t)n_pairs * 64u + (size_t)bit;
                    if (is_sol && solid_mask == 0) {
                        for (int c = 0; c < n_ch; c++) apron_u[c][aidx] = 0.0f;
                    } else {
                        for (int pr = 0; pr < n_pairs; pr++) {
                            float v0, v1;
                            cpde_unpack2x16(src_h[h_base + (size_t)pr * 64u], &v0, &v1);
                            int c0 = pr * 2, c1 = c0 + 1;
                            apron_u[c0][aidx] = (!is_sol || (solid_mask & (1 << c0)) != 0) ? v0 : 0.0f;
                            if (c1 < n_ch) apron_u[c1][aidx] = (!is_sol || (solid_mask & (1 << c1)) != 0) ? v1 : 0.0f;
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
    float apron_u[CPDE_MAX_CH][CPDE_APRON8_VOX],
    uint8_t apron_solid[CPDE_APRON8_VOX],
    uint8_t apron_mat[CPDE_APRON8_VOX]
) {
    cpde_load_apron_f16_conj(dir, headers, src_h, mat_pool, NULL, NULL, 0,
                             bdim, n_ch, wall_mode, bx, by, bz, adim, halo,
                             apron_u, apron_solid, apron_mat);
}

static inline float cpde_op_laplacian6_d(
    const float* u_ap, const uint8_t* sol_ap, int adim, int sx, int sy, int sz, float inv_h2
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    float uc = u_ap[ic];
    int ixp = cpde_apron_idx_d(adim, sx + 1, sy, sz), ixm = cpde_apron_idx_d(adim, sx - 1, sy, sz);
    int iyp = cpde_apron_idx_d(adim, sx, sy + 1, sz), iym = cpde_apron_idx_d(adim, sx, sy - 1, sz);
    int izp = cpde_apron_idx_d(adim, sx, sy, sz + 1), izm = cpde_apron_idx_d(adim, sx, sy, sz - 1);
    float sum = 0.0f;
    if (!sol_ap[ixp]) sum += (u_ap[ixp] - uc);
    if (!sol_ap[ixm]) sum += (u_ap[ixm] - uc);
    if (!sol_ap[iyp]) sum += (u_ap[iyp] - uc);
    if (!sol_ap[iym]) sum += (u_ap[iym] - uc);
    if (!sol_ap[izp]) sum += (u_ap[izp] - uc);
    if (!sol_ap[izm]) sum += (u_ap[izm] - uc);
    return sum * inv_h2;
}

static inline float cpde_op_laplacian19_d(
    const float* u_ap, const uint8_t* sol_ap, int adim, int sx, int sy, int sz, float inv_h2
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    float uc = u_ap[ic];
    int ixp = cpde_apron_idx_d(adim, sx + 1, sy, sz), ixm = cpde_apron_idx_d(adim, sx - 1, sy, sz);
    int iyp = cpde_apron_idx_d(adim, sx, sy + 1, sz), iym = cpde_apron_idx_d(adim, sx, sy - 1, sz);
    int izp = cpde_apron_idx_d(adim, sx, sy, sz + 1), izm = cpde_apron_idx_d(adim, sx, sy, sz - 1);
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
    const float* u_ap, const uint8_t* sol_ap, int adim, int sx, int sy, int sz, float inv_h2
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    float lc = cpde_op_laplacian6_d(u_ap, sol_ap, adim, sx, sy, sz, inv_h2);
    float s  = 0.0f;
    if (!sol_ap[cpde_apron_idx_d(adim, sx + 1, sy, sz)]) s += cpde_op_laplacian6_d(u_ap, sol_ap, adim, sx + 1, sy, sz, inv_h2) - lc;
    if (!sol_ap[cpde_apron_idx_d(adim, sx - 1, sy, sz)]) s += cpde_op_laplacian6_d(u_ap, sol_ap, adim, sx - 1, sy, sz, inv_h2) - lc;
    if (!sol_ap[cpde_apron_idx_d(adim, sx, sy + 1, sz)]) s += cpde_op_laplacian6_d(u_ap, sol_ap, adim, sx, sy + 1, sz, inv_h2) - lc;
    if (!sol_ap[cpde_apron_idx_d(adim, sx, sy - 1, sz)]) s += cpde_op_laplacian6_d(u_ap, sol_ap, adim, sx, sy - 1, sz, inv_h2) - lc;
    if (!sol_ap[cpde_apron_idx_d(adim, sx, sy, sz + 1)]) s += cpde_op_laplacian6_d(u_ap, sol_ap, adim, sx, sy, sz + 1, inv_h2) - lc;
    if (!sol_ap[cpde_apron_idx_d(adim, sx, sy, sz - 1)]) s += cpde_op_laplacian6_d(u_ap, sol_ap, adim, sx, sy, sz - 1, inv_h2) - lc;
    return s * inv_h2;
}

static inline float cpde_op_advect_d(
    const float* q_ap, const uint8_t* sol_ap, int adim,
    int sx, int sy, int sz, float vx, float vy, float vz, float inv_h
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    float qc = q_ap[ic];
    int ixp = cpde_apron_idx_d(adim, sx + 1, sy, sz), ixm = cpde_apron_idx_d(adim, sx - 1, sy, sz);
    int iyp = cpde_apron_idx_d(adim, sx, sy + 1, sz), iym = cpde_apron_idx_d(adim, sx, sy - 1, sz);
    int izp = cpde_apron_idx_d(adim, sx, sy, sz + 1), izm = cpde_apron_idx_d(adim, sx, sy, sz - 1);
    float qxp = sol_ap[ixp] ? qc : q_ap[ixp], qxm = sol_ap[ixm] ? qc : q_ap[ixm];
    float qyp = sol_ap[iyp] ? qc : q_ap[iyp], qym = sol_ap[iym] ? qc : q_ap[iym];
    float qzp = sol_ap[izp] ? qc : q_ap[izp], qzm = sol_ap[izm] ? qc : q_ap[izm];
    float dx = (vx >= 0.0f) ? (qc - qxm) : (qxp - qc);
    float dy = (vy >= 0.0f) ? (qc - qym) : (qyp - qc);
    float dz = (vz >= 0.0f) ? (qc - qzm) : (qzp - qc);
    return (vx * dx + vy * dy + vz * dz) * inv_h;
}

/* 2nd-order TVD MC-limited convective derivative `v . grad_muscl(q)` inside `8x8x8` (`adim=8`) apron! */
static inline float cpde_advect2_axis(
    const float* q_ap, const uint8_t* sol_ap, int imm, int im, int ic, int ip, int ipp, float vel
) {
    float qc = q_ap[ic];
    float qp = sol_ap[ip] ? qc : q_ap[ip];
    float qm = sol_ap[im] ? qc : q_ap[im];
    if (vel >= 0.0f) {
        if (sol_ap[im]) return 0.0f;
        float sc = sol_ap[ip]  ? 0.0f : cpde_mc_lim(qc - qm, qp - qc);
        float sm = sol_ap[imm] ? 0.0f : cpde_mc_lim(qm - q_ap[imm], qc - qm);
        float q_fp = qc + 0.5f * sc;
        float q_fm = qm + 0.5f * sm;
        return vel * (q_fp - q_fm);
    } else {
        if (sol_ap[ip]) return 0.0f;
        float sc = sol_ap[im]  ? 0.0f : cpde_mc_lim(qc - qm, qp - qc);
        float sp = sol_ap[ipp] ? 0.0f : cpde_mc_lim(qp - qc, q_ap[ipp] - qp);
        float q_fp = qp - 0.5f * sp;
        float q_fm = qc - 0.5f * sc;
        return vel * (q_fp - q_fm);
    }
}

static inline float cpde_op_advect2_d(
    const float* q_ap, const uint8_t* sol_ap, int adim,
    int sx, int sy, int sz, float vx, float vy, float vz, float inv_h
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return 0.0f;
    float ax = cpde_advect2_axis(q_ap, sol_ap,
        cpde_apron_idx_d(adim, sx - 2, sy, sz), cpde_apron_idx_d(adim, sx - 1, sy, sz), ic,
        cpde_apron_idx_d(adim, sx + 1, sy, sz), cpde_apron_idx_d(adim, sx + 2, sy, sz), vx);
    float ay = cpde_advect2_axis(q_ap, sol_ap,
        cpde_apron_idx_d(adim, sx, sy - 2, sz), cpde_apron_idx_d(adim, sx, sy - 1, sz), ic,
        cpde_apron_idx_d(adim, sx, sy + 1, sz), cpde_apron_idx_d(adim, sx, sy + 2, sz), vy);
    float az = cpde_advect2_axis(q_ap, sol_ap,
        cpde_apron_idx_d(adim, sx, sy, sz - 2), cpde_apron_idx_d(adim, sx, sy, sz - 1), ic,
        cpde_apron_idx_d(adim, sx, sy, sz + 1), cpde_apron_idx_d(adim, sx, sy, sz + 2), vz);
    return (ax + ay + az) * inv_h;
}

/* Exact telescopically mass-conserving 2nd-order TVD MC-MUSCL face flux pair `(F_{i+1/2} - F_{i-1/2})`! */
static inline float cpde_muscl_face_flux(
    const float* q_ap, const uint8_t* sol_ap,
    int iL0, int iL, int iR, int iR1,
    float vL, float vR, float cL, float cR
) {
    if (sol_ap[iL] || sol_ap[iR]) return 0.0f;
    float qL_c = q_ap[iL], qR_c = q_ap[iR];
    float sL   = sol_ap[iL0] ? 0.0f : cpde_mc_lim(qL_c - q_ap[iL0], qR_c - qL_c);
    float sR   = sol_ap[iR1] ? 0.0f : cpde_mc_lim(qR_c - qL_c, q_ap[iR1] - qR_c);
    float qL   = qL_c + 0.5f * sL;
    float qR   = qR_c - 0.5f * sR;
    float vf   = 0.5f * (vL + vR);
    float cf   = fmaxf(fabsf(vf), 0.5f * (cL + cR));
    return 0.5f * vf * (qL + qR) - 0.5f * cf * (qR - qL);
}

static inline float cpde_c_div_cond_lut_ex(
    const float* phi_ap, const float* tmp_ap, const uint8_t* sol_ap, const uint8_t* mat_ap,
    const float* mat_lut, int adim, int sx, int sy, int sz, float inv_h2, int allow_sol
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (!allow_sol && sol_ap[ic]) return 0.0f;
    float sig_c = cpde_lut_sigma(mat_lut, (int)mat_ap[ic], tmp_ap[ic]);
    if (sig_c <= 1e-7f) return 0.0f;
    float pc = phi_ap[ic];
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
        float sig_f = (2.0f * sig_c * sig_n) / (sig_c + sig_n);
        flux += sig_f * (phi_ap[inb] - pc);
    }
    return flux * inv_h2;
}

static inline float cpde_c_div_cond_lut(
    const float* phi_ap, const float* tmp_ap, const uint8_t* sol_ap, const uint8_t* mat_ap,
    const float* mat_lut, int adim, int sx, int sy, int sz, float inv_h2
) {
    return cpde_c_div_cond_lut_ex(phi_ap, tmp_ap, sol_ap, mat_ap, mat_lut, adim, sx, sy, sz, inv_h2, 0);
}

static inline float cpde_c_div_thermal_lut_ex(
    const float* tmp_ap, const uint8_t* sol_ap, const uint8_t* mat_ap,
    const float* mat_lut, int adim, int sx, int sy, int sz, float inv_h2, int allow_sol
) {
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (!allow_sol && sol_ap[ic]) return 0.0f;
    float kc = cpde_lut_kappa(mat_lut, (int)mat_ap[ic]);
    if (kc <= 1e-7f) return 0.0f;
    float tc = tmp_ap[ic];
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
        float kf = (2.0f * kc * kn) / (kc + kn);
        flux += kf * (tmp_ap[inb] - tc);
    }
    return flux * inv_h2;
}

static inline float cpde_c_div_thermal_lut(
    const float* tmp_ap, const uint8_t* sol_ap, const uint8_t* mat_ap,
    const float* mat_lut, int adim, int sx, int sy, int sz, float inv_h2
) {
    return cpde_c_div_thermal_lut_ex(tmp_ap, sol_ap, mat_ap, mat_lut, adim, sx, sy, sz, inv_h2, 0);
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
            return fold_pal[(pay & 0x3Fu) * CPDE_MAX_CH + (uint32_t)dist_ch];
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
    const bool conj_dist = ((solid_mask & (1 << dist_ch)) != 0);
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

/* Generalized Variable-Coefficient Helmholtz / Poisson Fine Jacobi Sweep (supports Conjugate `:solid-channels` & `FOLD_BIT` state palette!) */
static inline double cpde_helmholtz_jacobi_sweep_ex(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, float* dst_f,
    const uint8_t* mat_pool, const float* mat_lut,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    int bdim, int n_ch, int wall_mode, const int* active_bricks, int n_active,
    int phi_ch, int rhs_ch, int temp_ch, int lut_mode,
    float helm_alpha, float coeff_scale, float cell_h, float omega
) {
    float apron_u[CPDE_MAX_CH][CPDE_APRON8_VOX];
    uint8_t apron_sol[CPDE_APRON8_VOX];
    uint8_t apron_mat[CPDE_APRON8_VOX];
    const float h2 = cell_h * cell_h;
    const float diag_h = fmaxf(0.0f, helm_alpha) * h2;
    const int bd2 = bdim * bdim;
    const bool conj_phi = ((solid_mask & (1 << phi_ch)) != 0);
    double max_delta = 0.0;

    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        int bz = bi / bd2, rem = bi - bz * bd2;
        int by = rem / bdim, bx = rem - by * bdim;

        cpde_load_apron_conj(dir, headers, src_f, mat_pool, fold_pal, solid_amb, solid_mask,
                             bdim, n_ch, wall_mode, bx, by, bz, 6, 1,
                             apron_u, apron_sol, apron_mat);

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

                    const int nb6[6] = {
                        cpde_apron_idx(sx + 1, sy, sz), cpde_apron_idx(sx - 1, sy, sz),
                        cpde_apron_idx(sx, sy + 1, sz), cpde_apron_idx(sx, sy - 1, sz),
                        cpde_apron_idx(sx, sy, sz + 1), cpde_apron_idx(sx, sy, sz - 1)
                    };
                    float w_sum = 0.0f, p_sum = 0.0f;
                    for (int d = 0; d < 6; d++) {
                        int inb = nb6[d];
                        if (apron_sol[inb] && !conj_phi) continue;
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
                        w_sum += w_f;
                        p_sum += w_f * apron_u[phi_ch][inb];
                    }

                    float rhs_v = (rhs_ch >= 0) ? apron_u[rhs_ch][ic] : 0.0f;
                    float p_old = apron_u[phi_ch][ic];
                    float denom = diag_h + w_sum;
                    float p_new = p_old;
                    if (denom > 1e-8f) {
                        float p_gs = (p_sum + h2 * rhs_v) / denom;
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

static inline double cpde_helmholtz_jacobi_sweep(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, float* dst_f,
    const uint8_t* mat_pool, const float* mat_lut,
    int bdim, int n_ch, int wall_mode, const int* active_bricks, int n_active,
    int phi_ch, int rhs_ch, int temp_ch, int lut_mode,
    float helm_alpha, float coeff_scale, float cell_h, float omega
) {
    return cpde_helmholtz_jacobi_sweep_ex(dir, headers, src_f, dst_f, mat_pool, mat_lut,
                                          NULL, NULL, 0, bdim, n_ch, wall_mode, active_bricks, n_active,
                                          phi_ch, rhs_ch, temp_ch, lut_mode, helm_alpha, coeff_scale, cell_h, omega);
}

static inline void cpde_helmholtz_coarse_correct_c(
    const uint32_t* dir, const uint32_t* headers, float* phi_buf,
    const uint8_t* mat_pool, const float* mat_lut,
    int bdim, int n_ch, int wall_mode, const int* active_bricks, int n_active,
    int phi_ch, int rhs_ch, int temp_ch, int lut_mode,
    float helm_alpha, float coeff_scale, float cell_h, int coarse_sweeps
) {
    const int nb = bdim * bdim * bdim;
    const int bd2 = bdim * bdim;
    const float inv_h2 = 1.0f / (cell_h * cell_h);
    const float h_coarse2 = (4.0f * cell_h) * (4.0f * cell_h);
    const float alpha_pos = fmaxf(0.0f, helm_alpha);
    const float diag_coarse = alpha_pos * h_coarse2;

    float* c_rhs  = (float*)calloc((size_t)nb, sizeof(float));
    float* c_sig  = (float*)calloc((size_t)nb, sizeof(float));
    float* c_err  = (float*)calloc((size_t)nb, sizeof(float));
    uint8_t* c_dir = (uint8_t*)calloc((size_t)nb, sizeof(uint8_t));
    if (!c_rhs || !c_sig || !c_err || !c_dir) {
        free(c_rhs); free(c_sig); free(c_err); free(c_dir);
        return;
    }

    float apron_u[CPDE_MAX_CH][CPDE_APRON_VOX];
    uint8_t apron_sol[CPDE_APRON_VOX];
    uint8_t apron_mat[CPDE_APRON_VOX];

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
                    int m_me = (int)apron_mat[ic];
                    if (lut_mode == 1 && cpde_lut_is_dirichlet(mat_lut, m_me)) { has_pin = true; continue; }

                    float t_me = (temp_ch >= 0) ? apron_u[temp_ch][ic] : 295.0f;
                    float sig_me = coeff_scale;
                    if (lut_mode == 1) sig_me *= cpde_lut_sigma(mat_lut, m_me, t_me);
                    else if (lut_mode == 2) sig_me *= cpde_lut_kappa(mat_lut, m_me);
                    if (lut_mode != 0 && sig_me <= 1e-7f && alpha_pos <= 1e-8f) continue;

                    const int nb6[6] = {
                        cpde_apron_idx(sx + 1, sy, sz), cpde_apron_idx(sx - 1, sy, sz),
                        cpde_apron_idx(sx, sy + 1, sz), cpde_apron_idx(sx, sy - 1, sz),
                        cpde_apron_idx(sx, sy, sz + 1), cpde_apron_idx(sx, sy, sz - 1)
                    };
                    float lap = 0.0f;
                    for (int d = 0; d < 6; d++) {
                        int inb = nb6[d];
                        if (apron_sol[inb]) continue;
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
                        lap += wf * (apron_u[phi_ch][inb] - apron_u[phi_ch][ic]);
                    }
                    float rhs_v = (rhs_ch >= 0) ? apron_u[rhs_ch][ic] : 0.0f;
                    float phi_c = apron_u[phi_ch][ic];
                    r_sum += (double)(rhs_v - alpha_pos * phi_c + lap * inv_h2);
                    s_sum += (double)sig_me;
                    open_cnt++;
                }
            }
        }
        if (has_pin) {
            c_dir[bi] = 2u; c_sig[bi] = 1.0f; c_rhs[bi] = 0.0f;
        } else if (open_cnt == 64) {
            /* EB-AMR Cut-Cell Rule: restrict/prolongate coarse brick modes ONLY on full 64-cell open bricks
             * so a 1-voxel solid bulkhead splitting a `4x4x4` brick NEVER couples two sealed rooms on the coarse grid! */
            c_dir[bi] = 1u;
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
                    if (sm <= 1e-7f && diag_coarse <= 1e-8f) continue;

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
                            if (dir[nbi] == 0u && lut_mode == 0 && alpha_pos <= 1e-8f) wsum += sm;
                            continue;
                        }
                        float sn = c_sig[nbi];
                        if (sn <= 1e-7f || sm <= 1e-7f) continue;
                        float wf = (2.0f * sm * sn) / (sm + sn);
                        wsum += wf;
                        esum += wf * c_err[nbi];
                    }
                    float denom = diag_coarse + wsum;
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
            if (lut_mode == 1 && cpde_lut_sigma(mat_lut, m, 295.0f) <= 1e-7f && alpha_pos <= 1e-8f) continue;
            fphi[bit] += corr;
        }
    }

    free(c_rhs); free(c_sig); free(c_err); free(c_dir);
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
                        p_val = (double)cpde_eval_pressure_fold(fold_pal, (int)(pay & 0x3Fu), p_or_rho_ch, temp_ch, (float)r_gas);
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
                        if (fold_pal) v_sum += w * (double)fold_pal[(pay & 0x3Fu) * CPDE_MAX_CH + (uint32_t)ch];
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
    const float ap_u[CPDE_MAX_CH][CPDE_APRON8_VOX],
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

#endif /* CARP_PDE_RUNTIME_H */
