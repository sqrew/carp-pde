#ifndef CARP_PDE_COUPLING_H
#define CARP_PDE_COUPLING_H

/* ============================================================================
 * carp-pde / pde_coupling.h
 * Optional 32-Bit `BlasVoxel` (`mat_id [0..7] | sdf_q8 [8..15] | temp_q7 [16..22]
 * | damage_q5 [23..27] | phase [28..30]`) Matter-Codec & Stefan Melt Writeback
 * Helpers for `PdeCoupling` (`pde_coupling.carp`).
 *
 * Kept separate from `pde_runtime.h` so `carp-pde`'s core PDE runtime and
 * `PdeGrid` stay 100% unit-blind and game-codec-blind.
 * ============================================================================ */

#include "pde_runtime.h"

static inline uint32_t cpde_pack_voxel_word(
    uint32_t raw_old, int mat_id, float sdf_vox, float temp_k, float dmg01, float dith01
) {
    uint32_t phase_bits = raw_old & 0x70000000u;
    uint32_t m8 = (uint32_t)(mat_id & 255);
    int sq = (int)floorf(128.0f + 80.0f * cpde_clamp(sdf_vox, -1.58f, 1.58f) + 0.5f);
    if (sq < 1) sq = 1;
    if (sq > 255) sq = 255;
    int tq = 0;
    if (temp_k > 304.0f) {
        tq = (int)floorf((temp_k - 300.0f) * 0.05f + dith01);
        if (tq < 0) tq = 0;
        if (tq > 127) tq = 127;
    }
    int dq = (int)floorf(cpde_clamp(dmg01, 0.0f, 1.0f) * 31.0f + 0.5f);
    if (dq < 0) dq = 0;
    if (dq > 31) dq = 31;
    return phase_bits | ((uint32_t)dq << 23u) | ((uint32_t)tq << 16u) | ((uint32_t)sq << 8u) | m8;
}

static inline int cpde_writeback_voxel_pool_c(
    const uint32_t* pde_dir,
    float*          pde_buf,
    int             n_ch,
    int             temp_ch,
    int             sdf_ch,
    int             dmg_ch,
    const float*    tmelt_lut,
    double          melt_rate,
    double          dt,
    const uint32_t* vox_dir,
    uint32_t*       vox_hdr,
    uint32_t*       vox_pool,
    int             bdim
) {
    if (!pde_dir || !pde_buf || !vox_dir || !vox_hdr || !vox_pool) return 0;
    const int nb = bdim * bdim * bdim;
    int modified = 0;

    for (int bi = 0; bi < nb; bi++) {
        uint32_t psl = pde_dir[bi];
        uint32_t vsl = vox_dir[bi];
        if (psl == 0u || (psl & CPDE_FOLD_BIT) != 0u) continue;
        if (vsl == 0u || (vsl & CPDE_FOLD_BIT) != 0u) continue;

        uint32_t ppid = psl & CPDE_PAYLOAD30;
        uint32_t vpid = vsl & CPDE_PAYLOAD30;
        uint32_t* vh8 = &vox_hdr[(size_t)vpid * 8u];
        uint32_t* vcells = &vox_pool[(size_t)vpid * 64u];
        size_t pbase = (size_t)ppid * (size_t)n_ch * 64u;

        for (int bit = 0; bit < 64; bit++) {
            if (!cpde_hdr_bit(vh8, 0, bit)) continue;
            uint32_t raw = vcells[bit];
            if (raw == 0u) continue;

            int mat = (int)(raw & 255u);
            float sdf_v = ((float)((raw >> 8u) & 255u) - 128.0f) * (1.0f / 80.0f);
            int tq_old  = (int)((raw >> 16u) & 127u);
            float tk_v  = (tq_old == 0) ? 295.0f : (300.0f + 20.0f * (float)tq_old);
            float dmg_v = (float)((raw >> 23u) & 31u) * (1.0f / 31.0f);

            if (temp_ch >= 0 && temp_ch < n_ch) tk_v  = pde_buf[pbase + (size_t)temp_ch * 64u + (size_t)bit];
            if (sdf_ch  >= 0 && sdf_ch  < n_ch) sdf_v = pde_buf[pbase + (size_t)sdf_ch  * 64u + (size_t)bit];
            if (dmg_ch  >= 0 && dmg_ch  < n_ch) dmg_v = pde_buf[pbase + (size_t)dmg_ch  * 64u + (size_t)bit];

            /* Stefan phase-change melting (`tk_v > tmelt_lut[mat]`) erodes solid SDF & opens blown fuses! */
            if (tmelt_lut && melt_rate > 0.0 && dt > 0.0 && mat > 0) {
                float tm = tmelt_lut[mat & 255];
                if (tm > 100.0f && tk_v > tm) {
                    float over = (tk_v - tm) / fmaxf(50.0f, 0.25f * tm);
                    sdf_v += (float)(melt_rate * dt) * (0.35f + over);
                    if (sdf_ch >= 0 && sdf_ch < n_ch) {
                        pde_buf[pbase + (size_t)sdf_ch * 64u + (size_t)bit] = sdf_v;
                    }
                }
            }

            if (sdf_v > 1.18f) {
                /* Voxel completely melted open -> clear occupancy & solid header bits! */
                vcells[bit] = 0u;
                uint32_t msk = ~(1u << (uint32_t)(bit & 31));
                int woff = bit >> 5;
                vh8[0 + woff] &= msk;
                vh8[2 + woff] &= msk;
                vh8[4 + woff] &= msk;
                modified++;
            } else {
                uint32_t h = (uint32_t)(bi * 64 + bit) * 0x9E3779B9u;
                h ^= (h >> 16u);
                float dith = (float)(h & 0xFFFFu) * (1.0f / 65536.0f);
                uint32_t nw = cpde_pack_voxel_word(raw, mat, sdf_v, tk_v, dmg_v, dith);
                if (nw != raw) {
                    vcells[bit] = nw;
                    uint32_t bit_m = 1u << (uint32_t)(bit & 31);
                    int woff = bit >> 5;
                    if (sdf_v <= 0.0f) vh8[2 + woff] |= bit_m;
                    else               vh8[2 + woff] &= ~bit_m;
                    modified++;
                }
            }
        }
    }
    return modified;
}

#endif /* CARP_PDE_COUPLING_H */
