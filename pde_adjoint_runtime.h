#ifndef CARP_PDE_ADJOINT_RUNTIME_H
#define CARP_PDE_ADJOINT_RUNTIME_H

/* ============================================================================
 * carp-pde / pde_adjoint_runtime.h
 * First-Class Discrete Adjoint Runtime, Cut-Cell Shape / Material LUT VJPs,
 * Sparse Checkpointing Helpers, Differentiable Objectives & Zero-Checkpoint
 * Implicit / Elliptic / Incompressible Projection Adjoint Solvers.
 * ============================================================================ */

#define CPDE_APRON12_DIM 12
#define CPDE_APRON12_VOX 1728

/* ----------------------------------------------------------------------------
 * 1. Exact Piecewise Derivatives of Cut-Cell Geometry & Material LUT Primitives
 * ---------------------------------------------------------------------------- */

static inline float cpde_d_cut_vol(uint8_t is_sol, float d_vox) {
    if (is_sol) return 0.0f;
    return (d_vox > -0.35f && d_vox < 0.5f) ? 1.0f : 0.0f;
}

static inline float cpde_d_cut_cap_inv(uint8_t is_sol, float d_vox) {
    if (is_sol) return 0.0f;
    if (d_vox > -0.35f && d_vox < 0.5f) {
        float b = 0.5f + d_vox;
        return -1.0f / (b * b);
    }
    return 0.0f;
}

static inline void cpde_d_cut_ap_ab(
    uint8_t sol_a, float d_a, uint8_t sol_b, float d_b,
    float* out_da, float* out_db
) {
    *out_da = 0.0f;
    *out_db = 0.0f;
    if (sol_a || sol_b) return;
    float b_a = cpde_clamp(0.5f + d_a, 0.15f, 1.0f);
    float b_b = cpde_clamp(0.5f + d_b, 0.15f, 1.0f);
    float r   = 0.5f + 0.5f * (d_a + d_b);
    float ap  = cpde_clamp(r, 0.0f, 1.0f);
    float cap = 2.0f * fminf(b_a, b_b);
    if (ap <= cap) {
        if (r > 0.0f && r < 1.0f) {
            *out_da = 0.5f;
            *out_db = 0.5f;
        }
    } else {
        if (b_a <= b_b) {
            if (d_a > -0.35f && d_a < 0.5f) *out_da = 2.0f;
        } else {
            if (d_b > -0.35f && d_b < 0.5f) *out_db = 2.0f;
        }
    }
}

static inline void cpde_acc_sdf_target(
    int ai, int target_ic, float w, float* io_dsdf
) {
    if (io_dsdf && ai == target_ic) *io_dsdf += w;
}

static inline void cpde_vjp_ap_target(
    const uint8_t* sol_ap, const float* sdf_ap,
    int ia, int ib, int target_ic, float adj_ap, float* io_dsdf
) {
    if (!io_dsdf || !sdf_ap || adj_ap == 0.0f) return;
    if (ia != target_ic && ib != target_ic) return;
    float da, db;
    cpde_d_cut_ap_ab(sol_ap[ia], sdf_ap[ia], sol_ap[ib], sdf_ap[ib], &da, &db);
    if (ia == target_ic) *io_dsdf += adj_ap * da;
    if (ib == target_ic) *io_dsdf += adj_ap * db;
}

static inline void cpde_vjp_cap_inv_target(
    const uint8_t* sol_ap, const float* sdf_ap,
    int ic, int target_ic, float adj_cinv, float* io_dsdf
) {
    if (!io_dsdf || !sdf_ap || ic != target_ic || adj_cinv == 0.0f) return;
    if (!sol_ap[ic]) *io_dsdf += adj_cinv * cpde_d_cut_cap_inv(0u, sdf_ap[ic]);
}

static inline void cpde_vjp_cut_norm_d(
    const float* sdf_ap, int adim, int sx, int sy, int sz, int comp,
    int target_ic, float adj, float* io_dsdf
) {
    if (!io_dsdf || !sdf_ap || adj == 0.0f) return;
    int sxp = (sx + 1 < adim) ? (sx + 1) : (adim - 1), sxm = (sx > 0) ? (sx - 1) : 0;
    int syp = (sy + 1 < adim) ? (sy + 1) : (adim - 1), sym = (sy > 0) ? (sy - 1) : 0;
    int szp = (sz + 1 < adim) ? (sz + 1) : (adim - 1), szm = (sz > 0) ? (sz - 1) : 0;
    int ixp = cpde_apron_idx_d(adim, sxp, sy, sz), ixm = cpde_apron_idx_d(adim, sxm, sy, sz);
    int iyp = cpde_apron_idx_d(adim, sx, syp, sz), iym = cpde_apron_idx_d(adim, sx, sym, sz);
    int izp = cpde_apron_idx_d(adim, sx, sy, szp), izm = cpde_apron_idx_d(adim, sx, sy, szm);
    float wx = 1.0f / (float)(sxp - sxm);
    float wy = 1.0f / (float)(syp - sym);
    float wz = 1.0f / (float)(szp - szm);
    float gx = (sdf_ap[ixp] - sdf_ap[ixm]) * wx;
    float gy = (sdf_ap[iyp] - sdf_ap[iym]) * wy;
    float gz = (sdf_ap[izp] - sdf_ap[izm]) * wz;
    float gl2 = gx * gx + gy * gy + gz * gz;
    if (gl2 <= 1.0e-8f) return;
    float inv_l  = 1.0f / sqrtf(gl2);
    float inv_l3 = inv_l / gl2;
    float gc = (comp == 0) ? gx : ((comp == 1) ? gy : gz);
    float dgx = adj * (((comp == 0) ? inv_l : 0.0f) - gc * gx * inv_l3);
    float dgy = adj * (((comp == 1) ? inv_l : 0.0f) - gc * gy * inv_l3);
    float dgz = adj * (((comp == 2) ? inv_l : 0.0f) - gc * gz * inv_l3);
    if (ixp == target_ic) *io_dsdf += dgx * wx;
    if (ixm == target_ic) *io_dsdf -= dgx * wx;
    if (iyp == target_ic) *io_dsdf += dgy * wy;
    if (iym == target_ic) *io_dsdf -= dgy * wy;
    if (izp == target_ic) *io_dsdf += dgz * wz;
    if (izm == target_ic) *io_dsdf -= dgz * wz;
}

static inline void cpde_vjp_cut_area_d(
    const uint8_t* sol_ap, const float* sdf_ap,
    int adim, int sx, int sy, int sz, float inv_h,
    int target_ic, float adj, float* io_dsdf
) {
    if (!io_dsdf || !sdf_ap || adj == 0.0f) return;
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return;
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
    float nrm2 = dax * dax + day * day + daz * daz;
    float nrm  = sqrtf(nrm2);
    float cinv = cpde_cut_cap_inv(0u, dc);
    float area_vox = nrm + pinch;
    cpde_vjp_cap_inv_target(sol_ap, sdf_ap, ic, target_ic, adj * area_vox * inv_h, io_dsdf);
    if (nrm > 1.0e-8f) {
        float sc = (adj * cinv * inv_h) / nrm;
        cpde_vjp_ap_target(sol_ap, sdf_ap, ic, ixp, target_ic,  sc * dax, io_dsdf);
        cpde_vjp_ap_target(sol_ap, sdf_ap, ic, ixm, target_ic, -sc * dax, io_dsdf);
        cpde_vjp_ap_target(sol_ap, sdf_ap, ic, iyp, target_ic,  sc * day, io_dsdf);
        cpde_vjp_ap_target(sol_ap, sdf_ap, ic, iym, target_ic, -sc * day, io_dsdf);
        cpde_vjp_ap_target(sol_ap, sdf_ap, ic, izp, target_ic,  sc * daz, io_dsdf);
        cpde_vjp_ap_target(sol_ap, sdf_ap, ic, izm, target_ic, -sc * daz, io_dsdf);
    }
}

static inline float cpde_d_harm_da(float a, float b) {
    if (a <= 1.0e-12f || b <= 1.0e-12f) return 0.0f;
    float s = a + b;
    return (2.0f * b * b) / (s * s);
}

static inline float cpde_d_harm_db(float a, float b) {
    if (a <= 1.0e-12f || b <= 1.0e-12f) return 0.0f;
    float s = a + b;
    return (2.0f * a * a) / (s * s);
}

static inline void cpde_vjp_lut_sigma(
    const float* mat_lut, int mat_id, float field_val, float adj_sig,
    float* out_dfield, double* io_grad_lut
) {
    if (out_dfield) *out_dfield = 0.0f;
    if (!mat_lut || adj_sig == 0.0f) return;
    int m = mat_id & 255;
    float s0 = mat_lut[m * 4 + 0];
    if (s0 > 0.0f) {
        if (io_grad_lut) io_grad_lut[m * 4 + 0] += (double)adj_sig;
        return;
    }
    float ion_peak = mat_lut[1026];
    if (m == 0 && ion_peak > 0.0f) {
        float ion_th = mat_lut[1024];
        float inv_sp = mat_lut[1025];
        if (field_val > ion_th) {
            float raw = (field_val - ion_th) * inv_sp;
            float u   = fminf(1.0f, raw);
            if (io_grad_lut) io_grad_lut[1026] += (double)(adj_sig * u * u);
            if (raw < 1.0f) {
                float du = 2.0f * ion_peak * u;
                if (out_dfield) *out_dfield = adj_sig * du * inv_sp;
                if (io_grad_lut) {
                    io_grad_lut[1024] -= (double)(adj_sig * du * inv_sp);
                    io_grad_lut[1025] += (double)(adj_sig * du * (field_val - ion_th));
                }
            }
        }
    }
}

/* ----------------------------------------------------------------------------
 * 2. Exact Scalar & Stencil Operator VJP Primitives (Shared with C99 Codegen)
 * ---------------------------------------------------------------------------- */

static inline void cpde_vjp_arrhenius(
    float temp, float t_act, float adj, float* d_temp, float* d_tact
) {
    *d_temp = 0.0f;
    *d_tact = 0.0f;
    if (adj == 0.0f || temp <= 0.22f * t_act || temp <= 1.0f) return;
    float x = -t_act / temp;
    if (x < -40.0f) return;
    float e = expf(x);
    *d_temp = adj * e * (t_act / (temp * temp));
    *d_tact = adj * e * (-1.0f / temp);
}

static inline void cpde_vjp_etd1(
    float u_cur, float forcing, float target, float rate, float dt, float adj,
    float* d_u, float* d_f, float* d_t, float* d_r
) {
    float r_pos  = fmaxf(0.0f, rate);
    float dt_pos = fmaxf(0.0f, dt);
    float x      = r_pos * dt_pos;
    float e, phi1, de_dx, dphi1_dx;
    if (x <= 1.0e-3f) {
        phi1     = 1.0f - x * (0.5f - (1.0f / 6.0f) * x);
        e        = 1.0f - x * phi1;
        dphi1_dx = -0.5f + (1.0f / 3.0f) * x;
        de_dx    = -phi1 - x * dphi1_dx;
    } else if (x >= 80.0f) {
        e        = 0.0f;
        phi1     = 1.0f / x;
        de_dx    = 0.0f;
        dphi1_dx = -1.0f / (x * x);
    } else {
        e        = expf(-x);
        phi1     = (1.0f - e) / x;
        de_dx    = -e;
        dphi1_dx = (x * e - (1.0f - e)) / (x * x);
    }
    *d_u = adj * e;
    *d_t = adj * (1.0f - e);
    *d_f = adj * (dt_pos * phi1);
    float dy_dx = (u_cur - target) * de_dx + dt_pos * forcing * dphi1_dx;
    *d_r = (rate > 0.0f && dt > 0.0f) ? (adj * dy_dx * dt_pos) : 0.0f;
}

static inline void cpde_vjp_smoothstep(
    float e0, float e1, float x, float adj,
    float* de0, float* de1, float* dx
) {
    *de0 = 0.0f; *de1 = 0.0f; *dx = 0.0f;
    if (adj == 0.0f) return;
    float span = e1 - e0;
    float w    = fmaxf(1.0e-6f, span);
    float raw  = (x - e0) / w;
    if (raw <= 0.0f || raw >= 1.0f) return;
    float g = adj * (6.0f * raw * (1.0f - raw)) / w;
    *dx = g;
    if (span > 1.0e-6f) {
        *de0 = -g * (1.0f - raw);
        *de1 = -g * raw;
    }
}

static inline void cpde_vjp_mc_lim(
    float dm, float dp, float adj, float* d_dm, float* d_dp
) {
    *d_dm = 0.0f; *d_dp = 0.0f;
    if (adj == 0.0f || dm * dp <= 0.0f) return;
    float c   = 0.5f * (dm + dp);
    float adm = fabsf(dm), adp = fabsf(dp);
    float ac  = fabsf(c);
    float m   = 2.0f * fminf(adm, adp);
    float sgn = (c >= 0.0f) ? 1.0f : -1.0f;
    if (ac <= m) {
        *d_dm = 0.5f * adj;
        *d_dp = 0.5f * adj;
    } else if (adm <= adp) {
        float sdm = (dm >= 0.0f) ? 1.0f : -1.0f;
        *d_dm = adj * sgn * 2.0f * sdm;
    } else {
        float sdp = (dp >= 0.0f) ? 1.0f : -1.0f;
        *d_dp = adj * sgn * 2.0f * sdp;
    }
}

/* VJP of `cpde_op_laplacian19_d` wrt `u_ap` (at `target_ic`) and `sdf_ap` (at `target_ic`) */
static inline void cpde_vjp_lap19_d(
    const float* u_ap, const uint8_t* sol_ap, const float* sdf_ap,
    int adim, int sx, int sy, int sz, float inv_h2,
    int target_ic, float adj, float* io_du, float* io_dsdf
) {
    if (adj == 0.0f) return;
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return;
    float uc = u_ap[ic];
    int ixp = cpde_apron_idx_d(adim, sx + 1, sy, sz), ixm = cpde_apron_idx_d(adim, sx - 1, sy, sz);
    int iyp = cpde_apron_idx_d(adim, sx, sy + 1, sz), iym = cpde_apron_idx_d(adim, sx, sy - 1, sz);
    int izp = cpde_apron_idx_d(adim, sx, sy, sz + 1), izm = cpde_apron_idx_d(adim, sx, sy, sz - 1);
    if (sdf_ap) {
        float dc  = sdf_ap[ic];
        float bc  = cpde_cut_vol(0u, dc);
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
            float cinv = 1.0f / bc;
            float sc   = adj * cinv * inv_h2;
            float sum  = axp * (u_ap[ixp] - uc) + axm * (u_ap[ixm] - uc)
                       + ayp * (u_ap[iyp] - uc) + aym * (u_ap[iym] - uc)
                       + azp * (u_ap[izp] - uc) + azm * (u_ap[izm] - uc);
            if (ixp == target_ic) *io_du += sc * axp;
            if (ixm == target_ic) *io_du += sc * axm;
            if (iyp == target_ic) *io_du += sc * ayp;
            if (iym == target_ic) *io_du += sc * aym;
            if (izp == target_ic) *io_du += sc * azp;
            if (izm == target_ic) *io_du += sc * azm;
            if (ic  == target_ic) *io_du -= sc * (axp + axm + ayp + aym + azp + azm);
            if (io_dsdf) {
                cpde_vjp_cap_inv_target(sol_ap, sdf_ap, ic, target_ic, adj * sum * inv_h2, io_dsdf);
                cpde_vjp_ap_target(sol_ap, sdf_ap, ic, ixp, target_ic, sc * (u_ap[ixp] - uc), io_dsdf);
                cpde_vjp_ap_target(sol_ap, sdf_ap, ic, ixm, target_ic, sc * (u_ap[ixm] - uc), io_dsdf);
                cpde_vjp_ap_target(sol_ap, sdf_ap, ic, iyp, target_ic, sc * (u_ap[iyp] - uc), io_dsdf);
                cpde_vjp_ap_target(sol_ap, sdf_ap, ic, iym, target_ic, sc * (u_ap[iym] - uc), io_dsdf);
                cpde_vjp_ap_target(sol_ap, sdf_ap, ic, izp, target_ic, sc * (u_ap[izp] - uc), io_dsdf);
                cpde_vjp_ap_target(sol_ap, sdf_ap, ic, izm, target_ic, sc * (u_ap[izm] - uc), io_dsdf);
            }
            return;
        }
    }
    int bxp = !sol_ap[ixp], bxm = !sol_ap[ixm];
    int byp = !sol_ap[iyp], bym = !sol_ap[iym];
    int bzp = !sol_ap[izp], bzm = !sol_ap[izm];
    float wf = adj * (2.0f / 6.0f) * inv_h2;
    float we = adj * (1.0f / 6.0f) * inv_h2;
    float c_sum = 0.0f;
    if (bxp) { if (ixp == target_ic) *io_du += wf; c_sum += wf; }
    if (bxm) { if (ixm == target_ic) *io_du += wf; c_sum += wf; }
    if (byp) { if (iyp == target_ic) *io_du += wf; c_sum += wf; }
    if (bym) { if (iym == target_ic) *io_du += wf; c_sum += wf; }
    if (bzp) { if (izp == target_ic) *io_du += wf; c_sum += wf; }
    if (bzm) { if (izm == target_ic) *io_du += wf; c_sum += wf; }
    #define CPDE_VJP_EDGE19(ga, gb, dx, dy, dz) \
        do { \
            int ie = cpde_apron_idx_d(adim, sx + (dx), sy + (dy), sz + (dz)); \
            if ((ga) && (gb) && !sol_ap[ie]) { if (ie == target_ic) *io_du += we; c_sum += we; } \
        } while (0)
    CPDE_VJP_EDGE19(bxp, byp,  1,  1,  0); CPDE_VJP_EDGE19(bxp, bym,  1, -1,  0);
    CPDE_VJP_EDGE19(bxm, byp, -1,  1,  0); CPDE_VJP_EDGE19(bxm, bym, -1, -1,  0);
    CPDE_VJP_EDGE19(bxp, bzp,  1,  0,  1); CPDE_VJP_EDGE19(bxp, bzm,  1,  0, -1);
    CPDE_VJP_EDGE19(bxm, bzp, -1,  0,  1); CPDE_VJP_EDGE19(bxm, bzm, -1,  0, -1);
    CPDE_VJP_EDGE19(byp, bzp,  0,  1,  1); CPDE_VJP_EDGE19(byp, bzm,  0,  1, -1);
    CPDE_VJP_EDGE19(bym, bzp,  0, -1,  1); CPDE_VJP_EDGE19(bym, bzm,  0, -1, -1);
    #undef CPDE_VJP_EDGE19
    if (ic == target_ic) *io_du -= c_sum;
}

static inline void cpde_vjp_lap6_chan_d(
    const float* u_ap, const uint8_t* sol_ap, const float* sdf_ap,
    int adim, int sx, int sy, int sz, float inv_h2,
    int target_ic, float adj, float* io_du, float* io_dsdf
) {
    if (adj == 0.0f) return;
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return;
    float uc   = u_ap[ic];
    float dc   = sdf_ap ? sdf_ap[ic] : 1.0f;
    float cinv = sdf_ap ? cpde_cut_cap_inv(0u, dc) : 1.0f;
    float sc   = adj * cinv * inv_h2;
    const int nb6[6] = {
        cpde_apron_idx_d(adim, sx + 1, sy, sz), cpde_apron_idx_d(adim, sx - 1, sy, sz),
        cpde_apron_idx_d(adim, sx, sy + 1, sz), cpde_apron_idx_d(adim, sx, sy - 1, sz),
        cpde_apron_idx_d(adim, sx, sy, sz + 1), cpde_apron_idx_d(adim, sx, sy, sz - 1)
    };
    float sum = 0.0f, asum = 0.0f;
    for (int d = 0; d < 6; d++) {
        int inb = nb6[d];
        if (sol_ap[inb]) continue;
        float ap = sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[inb]) : 1.0f;
        float df = u_ap[inb] - uc;
        sum  += ap * df;
        asum += ap;
        if (inb == target_ic) *io_du += sc * ap;
        if (io_dsdf && sdf_ap) cpde_vjp_ap_target(sol_ap, sdf_ap, ic, inb, target_ic, sc * df, io_dsdf);
    }
    if (ic == target_ic) *io_du -= sc * asum;
    if (io_dsdf && sdf_ap) cpde_vjp_cap_inv_target(sol_ap, sdf_ap, ic, target_ic, adj * sum * inv_h2, io_dsdf);
}

static inline void cpde_vjp_biharmonic_d(
    const float* u_ap, const uint8_t* sol_ap, const float* sdf_ap,
    int adim, int sx, int sy, int sz, float inv_h2,
    int target_ic, float adj, float* io_du, float* io_dsdf
) {
    if (adj == 0.0f) return;
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return;
    float dc   = sdf_ap ? sdf_ap[ic] : 1.0f;
    float cinv = sdf_ap ? cpde_cut_cap_inv(0u, dc) : 1.0f;
    float lc   = cpde_op_laplacian6_d(u_ap, sol_ap, sdf_ap, adim, sx, sy, sz, inv_h2);
    float sc   = adj * cinv * inv_h2;
    const int dx6[6] = {1, -1, 0, 0, 0, 0};
    const int dy6[6] = {0, 0, 1, -1, 0, 0};
    const int dz6[6] = {0, 0, 0, 0, 1, -1};
    float sum = 0.0f, asum = 0.0f;
    for (int d = 0; d < 6; d++) {
        int nsx = sx + dx6[d], nsy = sy + dy6[d], nsz = sz + dz6[d];
        int inb = cpde_apron_idx_d(adim, nsx, nsy, nsz);
        if (sol_ap[inb]) continue;
        float ap = sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[inb]) : 1.0f;
        float ln = cpde_op_laplacian6_d(u_ap, sol_ap, sdf_ap, adim, nsx, nsy, nsz, inv_h2);
        sum  += ap * (ln - lc);
        asum += ap;
        cpde_vjp_lap6_chan_d(u_ap, sol_ap, sdf_ap, adim, nsx, nsy, nsz, inv_h2, target_ic, sc * ap, io_du, io_dsdf);
        if (io_dsdf && sdf_ap) cpde_vjp_ap_target(sol_ap, sdf_ap, ic, inb, target_ic, sc * (ln - lc), io_dsdf);
    }
    cpde_vjp_lap6_chan_d(u_ap, sol_ap, sdf_ap, adim, sx, sy, sz, inv_h2, target_ic, -sc * asum, io_du, io_dsdf);
    if (io_dsdf && sdf_ap) cpde_vjp_cap_inv_target(sol_ap, sdf_ap, ic, target_ic, adj * sum * inv_h2, io_dsdf);
}

static inline void cpde_vjp_advect_d(
    const float* q_ap, const uint8_t* sol_ap, const float* sdf_ap, int adim,
    int sx, int sy, int sz, float vx, float vy, float vz, float inv_h,
    int target_ic, float adj,
    float* io_dq, float* out_dvx, float* out_dvy, float* out_dvz, float* io_dsdf
) {
    *out_dvx = 0.0f; *out_dvy = 0.0f; *out_dvz = 0.0f;
    if (adj == 0.0f) return;
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return;
    float qc = q_ap[ic];
    float dc = sdf_ap ? sdf_ap[ic] : 1.0f;
    float sc = adj * inv_h;
    int ixp = cpde_apron_idx_d(adim, sx + 1, sy, sz), ixm = cpde_apron_idx_d(adim, sx - 1, sy, sz);
    int iyp = cpde_apron_idx_d(adim, sx, sy + 1, sz), iym = cpde_apron_idx_d(adim, sx, sy - 1, sz);
    int izp = cpde_apron_idx_d(adim, sx, sy, sz + 1), izm = cpde_apron_idx_d(adim, sx, sy, sz - 1);

    #define CPDE_VJP_ADV1_AX(vel, ip, im, out_dv) \
        do { \
            if ((vel) >= 0.0f) { \
                float ap = sdf_ap ? cpde_cut_aperture(0u, dc, sol_ap[im], sdf_ap[im]) : (sol_ap[im] ? 0.0f : 1.0f); \
                float dq = qc - q_ap[im]; \
                *(out_dv) = sc * ap * dq; \
                float wq = sc * (vel) * ap; \
                if (ic == target_ic) *io_dq += wq; \
                if ((im) == target_ic) *io_dq -= wq; \
                if (io_dsdf && sdf_ap) cpde_vjp_ap_target(sol_ap, sdf_ap, ic, (im), target_ic, sc * (vel) * dq, io_dsdf); \
            } else { \
                float ap = sdf_ap ? cpde_cut_aperture(0u, dc, sol_ap[ip], sdf_ap[ip]) : (sol_ap[ip] ? 0.0f : 1.0f); \
                float dq = q_ap[ip] - qc; \
                *(out_dv) = sc * ap * dq; \
                float wq = sc * (vel) * ap; \
                if ((ip) == target_ic) *io_dq += wq; \
                if (ic == target_ic) *io_dq -= wq; \
                if (io_dsdf && sdf_ap) cpde_vjp_ap_target(sol_ap, sdf_ap, ic, (ip), target_ic, sc * (vel) * dq, io_dsdf); \
            } \
        } while (0)
    CPDE_VJP_ADV1_AX(vx, ixp, ixm, out_dvx);
    CPDE_VJP_ADV1_AX(vy, iyp, iym, out_dvy);
    CPDE_VJP_ADV1_AX(vz, izp, izm, out_dvz);
    #undef CPDE_VJP_ADV1_AX
}

static inline void cpde_vjp_advect2_axis(
    const float* q_ap, const uint8_t* sol_ap, const float* sdf_ap,
    int imm, int im, int ic, int ip, int ipp, float vel,
    int target_ic, float adj, float* io_dq, float* out_dvel, float* io_dsdf
) {
    *out_dvel = 0.0f;
    if (adj == 0.0f) return;
    float qc = q_ap[ic];
    float dc = sdf_ap ? sdf_ap[ic] : 1.0f;
    float qp = sol_ap[ip] ? qc : q_ap[ip];
    float qm = sol_ap[im] ? qc : q_ap[im];
    float d_qc = 0.0f, d_qp = 0.0f, d_qm = 0.0f;
    if (vel >= 0.0f) {
        if (sol_ap[im]) return;
        float ap = sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[im]) : 1.0f;
        float sc = sol_ap[ip]  ? 0.0f : cpde_mc_lim(qc - qm, qp - qc);
        float sm = sol_ap[imm] ? 0.0f : cpde_mc_lim(qm - q_ap[imm], qc - qm);
        float diff = (qc + 0.5f * sc) - (qm + 0.5f * sm);
        *out_dvel = adj * ap * diff;
        if (io_dsdf && sdf_ap) cpde_vjp_ap_target(sol_ap, sdf_ap, ic, im, target_ic, adj * vel * diff, io_dsdf);
        float w = adj * vel * ap;
        d_qc += w;
        d_qm -= w;
        if (!sol_ap[ip]) {
            float d1, d2;
            cpde_vjp_mc_lim(qc - qm, qp - qc, 0.5f * w, &d1, &d2);
            d_qc += d1 - d2; d_qm -= d1; d_qp += d2;
        }
        if (!sol_ap[imm]) {
            float d1, d2;
            cpde_vjp_mc_lim(qm - q_ap[imm], qc - qm, -0.5f * w, &d1, &d2);
            d_qm += d1 - d2; d_qc += d2;
            if (imm == target_ic) *io_dq -= d1;
        }
    } else {
        if (sol_ap[ip]) return;
        float ap = sdf_ap ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[ip]) : 1.0f;
        float sc = sol_ap[im]  ? 0.0f : cpde_mc_lim(qc - qm, qp - qc);
        float sp = sol_ap[ipp] ? 0.0f : cpde_mc_lim(qp - qc, q_ap[ipp] - qp);
        float diff = (qp - 0.5f * sp) - (qc - 0.5f * sc);
        *out_dvel = adj * ap * diff;
        if (io_dsdf && sdf_ap) cpde_vjp_ap_target(sol_ap, sdf_ap, ic, ip, target_ic, adj * vel * diff, io_dsdf);
        float w = adj * vel * ap;
        d_qp += w;
        d_qc -= w;
        if (!sol_ap[im]) {
            float d1, d2;
            cpde_vjp_mc_lim(qc - qm, qp - qc, 0.5f * w, &d1, &d2);
            d_qc += d1 - d2; d_qm -= d1; d_qp += d2;
        }
        if (!sol_ap[ipp]) {
            float d1, d2;
            cpde_vjp_mc_lim(qp - qc, q_ap[ipp] - qp, -0.5f * w, &d1, &d2);
            d_qp += d1 - d2; d_qc -= d1;
            if (ipp == target_ic) *io_dq += d2;
        }
    }
    if (sol_ap[ip]) d_qc += d_qp; else if (ip == target_ic) *io_dq += d_qp;
    if (sol_ap[im]) d_qc += d_qm; else if (im == target_ic) *io_dq += d_qm;
    if (ic == target_ic) *io_dq += d_qc;
}

static inline void cpde_vjp_advect2_d(
    const float* q_ap, const uint8_t* sol_ap, const float* sdf_ap, int adim,
    int sx, int sy, int sz, float vx, float vy, float vz, float inv_h,
    int target_ic, float adj,
    float* io_dq, float* out_dvx, float* out_dvy, float* out_dvz, float* io_dsdf
) {
    *out_dvx = 0.0f; *out_dvy = 0.0f; *out_dvz = 0.0f;
    if (adj == 0.0f) return;
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (sol_ap[ic]) return;
    float sc = adj * inv_h;
    cpde_vjp_advect2_axis(q_ap, sol_ap, sdf_ap,
        cpde_apron_idx_d(adim, sx - 2, sy, sz), cpde_apron_idx_d(adim, sx - 1, sy, sz), ic,
        cpde_apron_idx_d(adim, sx + 1, sy, sz), cpde_apron_idx_d(adim, sx + 2, sy, sz),
        vx, target_ic, sc, io_dq, out_dvx, io_dsdf);
    cpde_vjp_advect2_axis(q_ap, sol_ap, sdf_ap,
        cpde_apron_idx_d(adim, sx, sy - 2, sz), cpde_apron_idx_d(adim, sx, sy - 1, sz), ic,
        cpde_apron_idx_d(adim, sx, sy + 1, sz), cpde_apron_idx_d(adim, sx, sy + 2, sz),
        vy, target_ic, sc, io_dq, out_dvy, io_dsdf);
    cpde_vjp_advect2_axis(q_ap, sol_ap, sdf_ap,
        cpde_apron_idx_d(adim, sx, sy, sz - 2), cpde_apron_idx_d(adim, sx, sy, sz - 1), ic,
        cpde_apron_idx_d(adim, sx, sy, sz + 1), cpde_apron_idx_d(adim, sx, sy, sz + 2),
        vz, target_ic, sc, io_dq, out_dvz, io_dsdf);
}

static inline void cpde_vjp_muscl_face(
    const float* q_ap, const uint8_t* sol_ap, const float* sdf_ap,
    int iL0, int iL, int iR, int iR1,
    float vL, float vR, float cL, float cR,
    int target_ic, float adj,
    float* io_dq, float* io_dvL, float* io_dvR, float* io_dcL, float* io_dcR, float* io_dsdf
) {
    if (adj == 0.0f || sol_ap[iL] || sol_ap[iR]) return;
    float ap   = sdf_ap ? cpde_cut_aperture(0u, sdf_ap[iL], 0u, sdf_ap[iR]) : 1.0f;
    float qL_c = q_ap[iL], qR_c = q_ap[iR];
    float sL   = sol_ap[iL0] ? 0.0f : cpde_mc_lim(qL_c - q_ap[iL0], qR_c - qL_c);
    float sR   = sol_ap[iR1] ? 0.0f : cpde_mc_lim(qR_c - qL_c, q_ap[iR1] - qR_c);
    float qL   = qL_c + 0.5f * sL;
    float qR   = qR_c - 0.5f * sR;
    float vf   = 0.5f * (vL + vR);
    float avf  = fabsf(vf);
    float cav  = 0.5f * (cL + cR);
    float cf   = fmaxf(avf, cav);
    float raw  = 0.5f * vf * (qL + qR) - 0.5f * cf * (qR - qL);

    if (io_dsdf && sdf_ap) cpde_vjp_ap_target(sol_ap, sdf_ap, iL, iR, target_ic, adj * raw, io_dsdf);
    float g = adj * ap;
    float d_vf = g * 0.5f * (qL + qR);
    float d_cf = -g * 0.5f * (qR - qL);
    float d_qL = g * 0.5f * (vf + cf);
    float d_qR = g * 0.5f * (vf - cf);

    if (avf >= cav) {
        if (vf > 0.0f) d_vf += d_cf;
        else if (vf < 0.0f) d_vf -= d_cf;
    } else {
        *io_dcL += 0.5f * d_cf;
        *io_dcR += 0.5f * d_cf;
    }
    *io_dvL += 0.5f * d_vf;
    *io_dvR += 0.5f * d_vf;

    float dq_L = d_qL, dq_R = d_qR;
    if (!sol_ap[iL0]) {
        float d1, d2;
        cpde_vjp_mc_lim(qL_c - q_ap[iL0], qR_c - qL_c, 0.5f * d_qL, &d1, &d2);
        dq_L += d1 - d2;
        dq_R += d2;
        if (iL0 == target_ic) *io_dq -= d1;
    }
    if (!sol_ap[iR1]) {
        float d1, d2;
        cpde_vjp_mc_lim(qR_c - qL_c, q_ap[iR1] - qR_c, -0.5f * d_qR, &d1, &d2);
        dq_R += d1 - d2;
        dq_L -= d1;
        if (iR1 == target_ic) *io_dq += d2;
    }
    if (iL == target_ic) *io_dq += dq_L;
    if (iR == target_ic) *io_dq += dq_R;
}

static inline void cpde_vjp_vof_clamped_acc(
    const float* ap_q, const uint8_t* ap_sol, int idx, int fb_idx,
    int target_ic, float adj, float* io_dq
) {
    if (adj == 0.0f) return;
    int use_i = ap_sol[idx] ? fb_idx : idx;
    if (use_i == target_ic) {
        float q = ap_q[use_i];
        if (q >= 0.0f && q <= 1.0f) *io_dq += adj;
    }
}

static inline void cpde_vjp_vof_face(
    const float* ap_q, const uint8_t* ap_sol, const float* ap_sdf,
    int adim, int sxL, int syL, int szL, int axis,
    float vL, float vR, float cL, float cR,
    int target_ic, float adj,
    float* io_dq, float* io_dvL, float* io_dvR, float* io_dcL, float* io_dcR, float* io_dsdf
) {
    if (adj == 0.0f) return;
    const int dx = (axis == 0) ? 1 : 0;
    const int dy = (axis == 1) ? 1 : 0;
    const int dz = (axis == 2) ? 1 : 0;
    const int sxR = sxL + dx, syR = syL + dy, szR = szL + dz;
    const int iL  = cpde_apron_idx_d(adim, sxL, syL, szL);
    const int iR  = cpde_apron_idx_d(adim, sxR, syR, szR);
    if (ap_sol[iL] || ap_sol[iR]) return;

    const float ap_f = ap_sdf ? cpde_cut_aperture(0u, ap_sdf[iL], 0u, ap_sdf[iR]) : 1.0f;
    const int iL0 = cpde_apron_idx_d(adim, sxL - dx, syL - dy, szL - dz);
    const int iR1 = cpde_apron_idx_d(adim, sxR + dx, syR + dy, szR + dz);
    const float aL = cpde_clamp(ap_q[iL], 0.0f, 1.0f);
    const float aR = cpde_clamp(ap_q[iR], 0.0f, 1.0f);
    const float vf = 0.5f * (vL + vR);

    float sL = 0.0f, sR = 0.0f, raw_adv = 0.0f, a_adv = 0.0f;
    if (vf >= 0.0f) {
        sL = ap_sol[iL0] ? 0.0f : cpde_mc_lim(aL - cpde_clamp(ap_q[iL0], 0.0f, 1.0f), aR - aL);
        raw_adv = aL + 0.5f * sL;
        a_adv   = cpde_clamp(raw_adv, 0.0f, 1.0f);
    } else {
        sR = ap_sol[iR1] ? 0.0f : cpde_mc_lim(aR - aL, cpde_clamp(ap_q[iR1], 0.0f, 1.0f) - aR);
        raw_adv = aR - 0.5f * sR;
        a_adv   = cpde_clamp(raw_adv, 0.0f, 1.0f);
    }
    const float f_adv = vf * a_adv;
    const float cf_raw = 0.5f * (cL + cR);
    const float cf    = fmaxf(0.0f, cf_raw);
    const float vabs  = fabsf(vf);

    float comp_term = 0.0f;
    float d_aL = 0.0f, d_aR = 0.0f, d_vf = 0.0f;
    float g = adj * ap_f;

    if (cf > 1.0e-12f && vabs > 1.0e-12f) {
        const int t1x = (axis == 0) ? 0 : 1, t1y = (axis == 0) ? 1 : 0, t1z = 0;
        const int t2x = 0, t2y = (axis == 2) ? 1 : 0, t2z = (axis == 2) ? 0 : 1;
        int iLp1 = cpde_apron_idx_d(adim, sxL + t1x, syL + t1y, szL + t1z);
        int iLm1 = cpde_apron_idx_d(adim, sxL - t1x, syL - t1y, szL - t1z);
        int iRp1 = cpde_apron_idx_d(adim, sxR + t1x, syR + t1y, szR + t1z);
        int iRm1 = cpde_apron_idx_d(adim, sxR - t1x, syR - t1y, szR - t1z);
        int iLp2 = cpde_apron_idx_d(adim, sxL + t2x, syL + t2y, szL + t2z);
        int iLm2 = cpde_apron_idx_d(adim, sxL - t2x, syL - t2y, szL - t2z);
        int iRp2 = cpde_apron_idx_d(adim, sxR + t2x, syR + t2y, szR + t2z);
        int iRm2 = cpde_apron_idx_d(adim, sxR - t2x, syR - t2y, szR - t2z);
        float aLp1 = cpde_vof_clamped(ap_q, ap_sol, iLp1, aL), aLm1 = cpde_vof_clamped(ap_q, ap_sol, iLm1, aL);
        float aRp1 = cpde_vof_clamped(ap_q, ap_sol, iRp1, aR), aRm1 = cpde_vof_clamped(ap_q, ap_sol, iRm1, aR);
        float aLp2 = cpde_vof_clamped(ap_q, ap_sol, iLp2, aL), aLm2 = cpde_vof_clamped(ap_q, ap_sol, iLm2, aL);
        float aRp2 = cpde_vof_clamped(ap_q, ap_sol, iRp2, aR), aRm2 = cpde_vof_clamped(ap_q, ap_sol, iRm2, aR);
        float gd   = aR - aL;
        float gt1  = 0.25f * ((aLp1 - aLm1) + (aRp1 - aRm1));
        float gt2  = 0.25f * ((aLp2 - aLm2) + (aRp2 - aRm2));
        float den2 = gd * gd + gt1 * gt1 + gt2 * gt2 + 1.0e-10f;
        float inv_den = 1.0f / sqrtf(den2);
        float nd   = gd * inv_den;
        float da   = (nd >= 0.0f) ? (aL * (1.0f - aR)) : (aR * (1.0f - aL));
        comp_term  = (cf * vabs * da) * nd;

        if (cf_raw > 0.0f) {
            float d_cf = g * vabs * da * nd;
            *io_dcL += 0.5f * d_cf;
            *io_dcR += 0.5f * d_cf;
        }
        d_vf += g * cf * da * nd * ((vf >= 0.0f) ? 1.0f : -1.0f);
        float d_da = g * cf * vabs * nd;
        float d_nd = g * cf * vabs * da;
        if (nd >= 0.0f) { d_aL += d_da * (1.0f - aR); d_aR -= d_da * aL; }
        else            { d_aR += d_da * (1.0f - aL); d_aL -= d_da * aR; }

        float inv_den3 = inv_den / den2;
        float d_gd  = d_nd * (inv_den - gd * gd * inv_den3);
        float d_gt1 = -d_nd * gd * gt1 * inv_den3;
        float d_gt2 = -d_nd * gd * gt2 * inv_den3;
        d_aR += d_gd; d_aL -= d_gd;
        cpde_vjp_vof_clamped_acc(ap_q, ap_sol, iLp1, iL, target_ic,  0.25f * d_gt1, io_dq);
        cpde_vjp_vof_clamped_acc(ap_q, ap_sol, iLm1, iL, target_ic, -0.25f * d_gt1, io_dq);
        cpde_vjp_vof_clamped_acc(ap_q, ap_sol, iRp1, iR, target_ic,  0.25f * d_gt1, io_dq);
        cpde_vjp_vof_clamped_acc(ap_q, ap_sol, iRm1, iR, target_ic, -0.25f * d_gt1, io_dq);
        cpde_vjp_vof_clamped_acc(ap_q, ap_sol, iLp2, iL, target_ic,  0.25f * d_gt2, io_dq);
        cpde_vjp_vof_clamped_acc(ap_q, ap_sol, iLm2, iL, target_ic, -0.25f * d_gt2, io_dq);
        cpde_vjp_vof_clamped_acc(ap_q, ap_sol, iRp2, iR, target_ic,  0.25f * d_gt2, io_dq);
        cpde_vjp_vof_clamped_acc(ap_q, ap_sol, iRm2, iR, target_ic, -0.25f * d_gt2, io_dq);
    }

    if (io_dsdf && ap_sdf) cpde_vjp_ap_target(ap_sol, ap_sdf, iL, iR, target_ic, adj * (f_adv + comp_term), io_dsdf);
    d_vf += g * a_adv;
    *io_dvL += 0.5f * d_vf;
    *io_dvR += 0.5f * d_vf;

    if (raw_adv >= 0.0f && raw_adv <= 1.0f) {
        float d_aadv = g * vf;
        if (vf >= 0.0f) {
            d_aL += d_aadv;
            if (!ap_sol[iL0]) {
                float d1, d2;
                cpde_vjp_mc_lim(aL - cpde_clamp(ap_q[iL0], 0.0f, 1.0f), aR - aL, 0.5f * d_aadv, &d1, &d2);
                d_aL += d1 - d2; d_aR += d2;
                if (iL0 == target_ic && ap_q[iL0] >= 0.0f && ap_q[iL0] <= 1.0f) *io_dq -= d1;
            }
        } else {
            d_aR += d_aadv;
            if (!ap_sol[iR1]) {
                float d1, d2;
                cpde_vjp_mc_lim(aR - aL, cpde_clamp(ap_q[iR1], 0.0f, 1.0f) - aR, -0.5f * d_aadv, &d1, &d2);
                d_aR += d1 - d2; d_aL -= d1;
                if (iR1 == target_ic && ap_q[iR1] >= 0.0f && ap_q[iR1] <= 1.0f) *io_dq += d2;
            }
        }
    }
    if (iL == target_ic && ap_q[iL] >= 0.0f && ap_q[iL] <= 1.0f) *io_dq += d_aL;
    if (iR == target_ic && ap_q[iR] >= 0.0f && ap_q[iR] <= 1.0f) *io_dq += d_aR;
}

static inline void cpde_vjp_div_cond_d(
    const float* phi_ap, const float* tmp_ap, const uint8_t* sol_ap, const uint8_t* mat_ap,
    const float* sdf_ap, const float* mat_lut, int adim, int sx, int sy, int sz,
    float inv_h2, int allow_sol, int target_ic, float adj,
    float* io_dphi, float* io_dtmp, float* io_dsdf, double* io_grad_lut
) {
    if (adj == 0.0f) return;
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (!allow_sol && sol_ap[ic]) return;
    int m_c = (int)mat_ap[ic];
    float sig_c = cpde_lut_sigma(mat_lut, m_c, tmp_ap[ic]);
    if (sig_c <= 1.0e-7f) return;
    float pc   = phi_ap[ic];
    float dc   = sdf_ap ? sdf_ap[ic] : 1.0f;
    float cinv = (!allow_sol && sdf_ap) ? cpde_cut_cap_inv(0u, dc) : 1.0f;
    float sc   = adj * cinv * inv_h2;
    const int nb6[6] = {
        cpde_apron_idx_d(adim, sx + 1, sy, sz), cpde_apron_idx_d(adim, sx - 1, sy, sz),
        cpde_apron_idx_d(adim, sx, sy + 1, sz), cpde_apron_idx_d(adim, sx, sy - 1, sz),
        cpde_apron_idx_d(adim, sx, sy, sz + 1), cpde_apron_idx_d(adim, sx, sy, sz - 1)
    };
    float flux = 0.0f, d_sig_c = 0.0f;
    for (int d = 0; d < 6; d++) {
        int inb = nb6[d];
        if (!allow_sol && sol_ap[inb]) continue;
        int m_nb = (int)mat_ap[inb];
        bool is_dir = cpde_lut_is_dirichlet(mat_lut, m_nb);
        float raw_sn = cpde_lut_sigma(mat_lut, m_nb, tmp_ap[inb]);
        float sig_n  = is_dir ? fmaxf(1.0f, raw_sn) : raw_sn;
        if (sig_n <= 1.0e-7f) continue;
        float ap = (!allow_sol && sdf_ap) ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[inb]) : 1.0f;
        float hm = (2.0f * sig_c * sig_n) / (sig_c + sig_n);
        float dp = phi_ap[inb] - pc;
        flux += ap * hm * dp;
        if (inb == target_ic) *io_dphi += sc * ap * hm;
        if (ic  == target_ic) *io_dphi -= sc * ap * hm;
        if (!allow_sol && io_dsdf && sdf_ap) cpde_vjp_ap_target(sol_ap, sdf_ap, ic, inb, target_ic, sc * hm * dp, io_dsdf);
        float d_hm = sc * ap * dp;
        d_sig_c += d_hm * cpde_d_harm_da(sig_c, sig_n);
        if (!is_dir || raw_sn > 1.0f) {
            float d_sn = d_hm * cpde_d_harm_db(sig_c, sig_n);
            float d_tn = 0.0f;
            cpde_vjp_lut_sigma(mat_lut, m_nb, tmp_ap[inb], d_sn, &d_tn, io_grad_lut);
            if (inb == target_ic) *io_dtmp += d_tn;
        }
    }
    if (!allow_sol && io_dsdf && sdf_ap) cpde_vjp_cap_inv_target(sol_ap, sdf_ap, ic, target_ic, adj * flux * inv_h2, io_dsdf);
    {
        float d_tc = 0.0f;
        cpde_vjp_lut_sigma(mat_lut, m_c, tmp_ap[ic], d_sig_c, &d_tc, io_grad_lut);
        if (ic == target_ic) *io_dtmp += d_tc;
    }
}

static inline void cpde_vjp_div_thermal_d(
    const float* tmp_ap, const uint8_t* sol_ap, const uint8_t* mat_ap,
    const float* sdf_ap, const float* mat_lut, int adim, int sx, int sy, int sz,
    float inv_h2, int allow_sol, int target_ic, float adj,
    float* io_dtmp, float* io_dsdf, double* io_grad_lut
) {
    if (adj == 0.0f) return;
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (!allow_sol && sol_ap[ic]) return;
    int m_c = (int)mat_ap[ic];
    float kc = cpde_lut_kappa(mat_lut, m_c);
    if (kc <= 1.0e-7f) return;
    float tc   = tmp_ap[ic];
    float dc   = sdf_ap ? sdf_ap[ic] : 1.0f;
    float cinv = (!allow_sol && sdf_ap) ? cpde_cut_cap_inv(0u, dc) : 1.0f;
    float sc   = adj * cinv * inv_h2;
    const int nb6[6] = {
        cpde_apron_idx_d(adim, sx + 1, sy, sz), cpde_apron_idx_d(adim, sx - 1, sy, sz),
        cpde_apron_idx_d(adim, sx, sy + 1, sz), cpde_apron_idx_d(adim, sx, sy - 1, sz),
        cpde_apron_idx_d(adim, sx, sy, sz + 1), cpde_apron_idx_d(adim, sx, sy, sz - 1)
    };
    float flux = 0.0f, d_kc = 0.0f;
    for (int d = 0; d < 6; d++) {
        int inb = nb6[d];
        if (!allow_sol && sol_ap[inb]) continue;
        int m_nb = (int)mat_ap[inb];
        float kn = cpde_lut_kappa(mat_lut, m_nb);
        if (kn <= 1.0e-7f) continue;
        float ap = (!allow_sol && sdf_ap) ? cpde_cut_aperture(0u, dc, 0u, sdf_ap[inb]) : 1.0f;
        float hm = (2.0f * kc * kn) / (kc + kn);
        float dt_v = tmp_ap[inb] - tc;
        flux += ap * hm * dt_v;
        if (inb == target_ic) *io_dtmp += sc * ap * hm;
        if (ic  == target_ic) *io_dtmp -= sc * ap * hm;
        if (!allow_sol && io_dsdf && sdf_ap) cpde_vjp_ap_target(sol_ap, sdf_ap, ic, inb, target_ic, sc * hm * dt_v, io_dsdf);
        float d_hm = sc * ap * dt_v;
        d_kc += d_hm * cpde_d_harm_da(kc, kn);
        if (io_grad_lut) {
            io_grad_lut[(m_nb & 255) * 4 + 1] += (double)(d_hm * cpde_d_harm_db(kc, kn));
        }
    }
    if (!allow_sol && io_dsdf && sdf_ap) cpde_vjp_cap_inv_target(sol_ap, sdf_ap, ic, target_ic, adj * flux * inv_h2, io_dsdf);
    if (io_grad_lut) {
        io_grad_lut[(m_c & 255) * 4 + 1] += (double)d_kc;
    }
}

static inline void cpde_vjp_joule_heat_d(
    const float* phi_ap, const float* tmp_ap, const uint8_t* sol_ap, const uint8_t* mat_ap,
    const float* mat_lut, int adim, int sx, int sy, int sz,
    float inv_h2, int allow_sol, int target_ic, float adj,
    float* io_dphi, float* io_dtmp, double* io_grad_lut
) {
    if (adj == 0.0f) return;
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    int m_c = (int)mat_ap[ic];
    if ((!allow_sol && sol_ap[ic]) || cpde_lut_is_dirichlet(mat_lut, m_c)) return;
    float sig_c = cpde_lut_sigma(mat_lut, m_c, tmp_ap[ic]);
    if (sig_c <= 1.0e-7f) return;
    float pc = phi_ap[ic];
    float sc = adj * inv_h2;
    const int nb6[6] = {
        cpde_apron_idx_d(adim, sx + 1, sy, sz), cpde_apron_idx_d(adim, sx - 1, sy, sz),
        cpde_apron_idx_d(adim, sx, sy + 1, sz), cpde_apron_idx_d(adim, sx, sy - 1, sz),
        cpde_apron_idx_d(adim, sx, sy, sz + 1), cpde_apron_idx_d(adim, sx, sy, sz - 1)
    };
    float d_sig_c = 0.0f;
    for (int d = 0; d < 6; d++) {
        int inb = nb6[d];
        if (!allow_sol && sol_ap[inb]) continue;
        int m_nb = (int)mat_ap[inb];
        bool is_dir = cpde_lut_is_dirichlet(mat_lut, m_nb);
        float raw_sn = cpde_lut_sigma(mat_lut, m_nb, tmp_ap[inb]);
        float sig_n  = is_dir ? fmaxf(1.0f, raw_sn) : raw_sn;
        if (sig_n <= 1.0e-7f) continue;
        float sig_f = (2.0f * sig_c * sig_n) / (sig_c + sig_n);
        float dp    = phi_ap[inb] - pc;
        float j_f   = sig_f * dp;
        float d_jf  = sc * (j_f / sig_c);
        if (inb == target_ic) *io_dphi += d_jf * sig_f;
        if (ic  == target_ic) *io_dphi -= d_jf * sig_f;
        float d_sf  = d_jf * dp;
        d_sig_c += d_sf * cpde_d_harm_da(sig_c, sig_n) - sc * 0.5f * (j_f * j_f) / (sig_c * sig_c);
        if (!is_dir || raw_sn > 1.0f) {
            float d_sn = d_sf * cpde_d_harm_db(sig_c, sig_n);
            float d_tn = 0.0f;
            cpde_vjp_lut_sigma(mat_lut, m_nb, tmp_ap[inb], d_sn, &d_tn, io_grad_lut);
            if (inb == target_ic) *io_dtmp += d_tn;
        }
    }
    {
        float d_tc = 0.0f;
        cpde_vjp_lut_sigma(mat_lut, m_c, tmp_ap[ic], d_sig_c, &d_tc, io_grad_lut);
        if (ic == target_ic) *io_dtmp += d_tc;
    }
}

static inline void cpde_vjp_eikonal_d(
    const float* u_ap, const uint8_t* sol_ap, int adim,
    int sx, int sy, int sz, float inv_h, int sign_dir, int allow_sol,
    int target_ic, float adj, float* io_du
) {
    if (adj == 0.0f) return;
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (!allow_sol && sol_ap[ic]) return;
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
    float sgn = (sign_dir >= 0) ? 1.0f : -1.0f;
    float amx = fmaxf(sgn * dmx, 0.0f), apx = fmaxf(-sgn * dpx, 0.0f);
    float amy = fmaxf(sgn * dmy, 0.0f), apy = fmaxf(-sgn * dpy, 0.0f);
    float amz = fmaxf(sgn * dmz, 0.0f), apz = fmaxf(-sgn * dpz, 0.0f);
    float gx = fmaxf(amx, apx), gy = fmaxf(amy, apy), gz = fmaxf(amz, apz);
    float g  = sqrtf(gx * gx + gy * gy + gz * gz);
    if (g <= 1.0e-12f) return;
    float sc = (adj * inv_h) / g;
    #define CPDE_VJP_EIK_AX(am, ap, ip, im, g_ax) \
        do { \
            if ((g_ax) > 0.0f) { \
                if ((am) >= (ap)) { \
                    if (allow_sol || !sol_ap[im]) { \
                        float w = sc * (g_ax) * sgn; \
                        if (ic == target_ic) *io_du += w; \
                        if ((im) == target_ic) *io_du -= w; \
                    } \
                } else { \
                    if (allow_sol || !sol_ap[ip]) { \
                        float w = -sc * (g_ax) * sgn; \
                        if ((ip) == target_ic) *io_du += w; \
                        if (ic == target_ic) *io_du -= w; \
                    } \
                } \
            } \
        } while (0)
    CPDE_VJP_EIK_AX(amx, apx, ixp, ixm, gx);
    CPDE_VJP_EIK_AX(amy, apy, iyp, iym, gy);
    CPDE_VJP_EIK_AX(amz, apz, izp, izm, gz);
    #undef CPDE_VJP_EIK_AX
}

static inline void cpde_vjp_redist_sdf_d(
    const float* d_ap, const float* d0_ap, const uint8_t* sol_ap, int adim,
    int sx, int sy, int sz, float cell_h, float inv_h, int allow_sol,
    int target_ic, float adj, float* io_dd, float* io_dd0
) {
    (void)io_dd0;
    if (adj == 0.0f) return;
    int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (!allow_sol && sol_ap[ic]) return;
    float d0c = d0_ap[ic];
    if (fabsf(d0c) <= 1.0e-12f) {
        if (ic == target_ic) *io_dd -= adj * inv_h;
        return;
    }
    int ixp = cpde_apron_idx_d(adim, sx + 1, sy, sz), ixm = cpde_apron_idx_d(adim, sx - 1, sy, sz);
    int iyp = cpde_apron_idx_d(adim, sx, sy + 1, sz), iym = cpde_apron_idx_d(adim, sx, sy - 1, sz);
    int izp = cpde_apron_idx_d(adim, sx, sy, sz + 1), izm = cpde_apron_idx_d(adim, sx, sy, sz - 1);
    float inv_th2 = 0.0f, ad0c = fabsf(d0c);
    #define CPDE_RS_CHK(ip, im) \
        do { \
            float bi = 0.0f; \
            if ((allow_sol || !sol_ap[ip]) && (d0c * d0_ap[ip] <= 0.0f)) { \
                float th = fmaxf(1e-4f, ad0c / fmaxf(1e-12f, ad0c + fabsf(d0_ap[ip]))); \
                bi = 1.0f / (th * th); \
            } \
            if ((allow_sol || !sol_ap[im]) && (d0c * d0_ap[im] <= 0.0f)) { \
                float th = fmaxf(1e-4f, ad0c / fmaxf(1e-12f, ad0c + fabsf(d0_ap[im]))); \
                float i2 = 1.0f / (th * th); \
                if (i2 > bi) bi = i2; \
            } \
            inv_th2 += bi; \
        } while (0)
    CPDE_RS_CHK(ixp, ixm); CPDE_RS_CHK(iyp, iym); CPDE_RS_CHK(izp, izm);
    #undef CPDE_RS_CHK
    if (inv_th2 > 0.0f) {
        (void)cell_h;
        if (ic == target_ic) *io_dd -= adj * inv_h;
        return;
    }
    int sdir = (d0c >= 0.0f) ? 1 : -1;
    float s  = (d0c >= 0.0f) ? 1.0f : -1.0f;
    cpde_vjp_eikonal_d(d_ap, sol_ap, adim, sx, sy, sz, inv_h, sdir, allow_sol, target_ic, -adj * s, io_dd);
}

static inline void cpde_vjp_eikonal_solve_d(
    const float* ap_u, const uint8_t* ap_sol, const uint8_t* ap_mat, const float* mat_lut,
    int adim, int sx, int sy, int sz, float cell_h, float cost_val, bool allow_sol,
    int target_ic, float adj, float* io_du, float* out_dcost
) {
    *out_dcost = 0.0f;
    if (adj == 0.0f) return;
    const int ic = cpde_apron_idx_d(adim, sx, sy, sz);
    if (!allow_sol && ap_sol[ic]) return;
    const float uc = ap_u[ic];
    if (cpde_lut_is_dirichlet(mat_lut, (int)ap_mat[ic])) {
        if (ic == target_ic) *io_du += adj;
        return;
    }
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
    int ix = (txp <= txm) ? ixp : ixm; float ax = fminf(txp, txm);
    int iy = (typ <= tym) ? iyp : iym; float ay = fminf(typ, tym);
    int iz = (tzp <= tzm) ? izp : izm; float az = fminf(tzp, tzm);
    int i1 = ix, i2 = iy, i3 = iz;
    float a1 = ax, a2 = ay, a3 = az;
    if (a1 > a2) { float t = a1; a1 = a2; a2 = t; int ti = i1; i1 = i2; i2 = ti; }
    if (a2 > a3) { float t = a2; a2 = a3; a3 = t; int ti = i2; i2 = i3; i3 = ti; }
    if (a1 > a2) { float t = a1; a1 = a2; a2 = t; int ti = i1; i1 = i2; i2 = ti; }
    if (a1 >= 0.5e10f) {
        if (ic == target_ic) *io_du += adj;
        return;
    }
    const float w = fmaxf(1.0e-6f, cost_val) * cell_h;
    float t = a1 + w;
    float da1 = 1.0f, da2 = 0.0f, da3 = 0.0f, dw = 1.0f;
    if (t > a2) {
        float d2 = 2.0f * w * w - (a2 - a1) * (a2 - a1);
        float sd2 = sqrtf(fmaxf(0.0f, d2));
        t = 0.5f * (a1 + a2 + sd2);
        if (sd2 > 1.0e-8f) {
            da1 = 0.5f * (1.0f + (a2 - a1) / sd2);
            da2 = 0.5f * (1.0f - (a2 - a1) / sd2);
            dw  = w / sd2;
        } else {
            da1 = 0.5f; da2 = 0.5f; dw = 0.0f;
        }
        if (t > a3) {
            float d12 = a1 - a2, d23 = a2 - a3, d31 = a3 - a1;
            float d3  = 3.0f * w * w - (d12 * d12 + d23 * d23 + d31 * d31);
            if (d3 >= 0.0f) {
                float sd3 = sqrtf(d3);
                t = (a1 + a2 + a3 + sd3) * (1.0f / 3.0f);
                if (sd3 > 1.0e-8f) {
                    da1 = (1.0f + (a2 + a3 - 2.0f * a1) / sd3) * (1.0f / 3.0f);
                    da2 = (1.0f + (a1 + a3 - 2.0f * a2) / sd3) * (1.0f / 3.0f);
                    da3 = (1.0f + (a1 + a2 - 2.0f * a3) / sd3) * (1.0f / 3.0f);
                    dw  = w / sd3;
                }
            }
        }
    }
    if (uc <= t) {
        if (ic == target_ic) *io_du += adj;
    } else {
        if (i1 == target_ic) *io_du += adj * da1;
        if (i2 == target_ic) *io_du += adj * da2;
        if (i3 == target_ic) *io_du += adj * da3;
        if (cost_val > 1.0e-6f) *out_dcost = adj * dw * cell_h;
    }
}

static inline void cpde_vjp_viscous_comp(
    float muc, float uc,
    float anp,  float munp,  float unp,
    float anm,  float munm,  float unm,
    float at1p, float mut1p, float ut1p, float gt1c, float gt1p,
    float at1m, float mut1m, float ut1m, float gt1m,
    float at2p, float mut2p, float ut2p, float gt2c, float gt2p,
    float at2m, float mut2m, float ut2m, float gt2m,
    float cap_inv, float inv_h, float inv_h2, float adj,
    float* d_muc, float* d_uc,
    float* d_anp, float* d_munp, float* d_unp,
    float* d_anm, float* d_munm, float* d_unm,
    float* d_at1p, float* d_mut1p, float* d_ut1p, float* d_gt1c, float* d_gt1p,
    float* d_at1m, float* d_mut1m, float* d_ut1m, float* d_gt1m,
    float* d_at2p, float* d_mut2p, float* d_ut2p, float* d_gt2c, float* d_gt2p,
    float* d_at2m, float* d_mut2m, float* d_ut2m, float* d_gt2m,
    float* d_cinv
) {
    float h_np  = cpde_harm_pos(muc, munp);
    float h_nm  = cpde_harm_pos(muc, munm);
    float h_t1p = cpde_harm_pos(muc, mut1p);
    float h_t1m = cpde_harm_pos(muc, mut1m);
    float h_t2p = cpde_harm_pos(muc, mut2p);
    float h_t2m = cpde_harm_pos(muc, mut2m);
    float mn_p  = anp  * h_np;
    float mn_m  = anm  * h_nm;
    float mt1_p = at1p * h_t1p;
    float mt1_m = at1m * h_t1m;
    float mt2_p = at2p * h_t2p;
    float mt2_m = at2m * h_t2m;

    float q_np  = 2.0f * (unp - uc) * inv_h2;
    float q_nm  = 2.0f * (unm - uc) * inv_h2;
    float q_t1p = (ut1p - uc) * inv_h2 + 0.5f * (gt1c + gt1p) * inv_h;
    float q_t1m = (ut1m - uc) * inv_h2 - 0.5f * (gt1m + gt1c) * inv_h;
    float q_t2p = (ut2p - uc) * inv_h2 + 0.5f * (gt2c + gt2p) * inv_h;
    float q_t2m = (ut2m - uc) * inv_h2 - 0.5f * (gt2m + gt2c) * inv_h;

    float raw = mn_p * q_np + mn_m * q_nm + mt1_p * q_t1p + mt1_m * q_t1m + mt2_p * q_t2p + mt2_m * q_t2m;
    *d_cinv = adj * raw;
    float sc = adj * cap_inv;

    float dm_np  = sc * q_np,  dm_nm  = sc * q_nm;
    float dm_t1p = sc * q_t1p, dm_t1m = sc * q_t1m;
    float dm_t2p = sc * q_t2p, dm_t2m = sc * q_t2m;

    *d_anp  = dm_np  * h_np;  *d_anm  = dm_nm  * h_nm;
    *d_at1p = dm_t1p * h_t1p; *d_at1m = dm_t1m * h_t1m;
    *d_at2p = dm_t2p * h_t2p; *d_at2m = dm_t2m * h_t2m;

    *d_muc = dm_np  * anp  * cpde_d_harm_da(muc, munp)
           + dm_nm  * anm  * cpde_d_harm_da(muc, munm)
           + dm_t1p * at1p * cpde_d_harm_da(muc, mut1p)
           + dm_t1m * at1m * cpde_d_harm_da(muc, mut1m)
           + dm_t2p * at2p * cpde_d_harm_da(muc, mut2p)
           + dm_t2m * at2m * cpde_d_harm_da(muc, mut2m);
    *d_munp  = dm_np  * anp  * cpde_d_harm_db(muc, munp);
    *d_munm  = dm_nm  * anm  * cpde_d_harm_db(muc, munm);
    *d_mut1p = dm_t1p * at1p * cpde_d_harm_db(muc, mut1p);
    *d_mut1m = dm_t1m * at1m * cpde_d_harm_db(muc, mut1m);
    *d_mut2p = dm_t2p * at2p * cpde_d_harm_db(muc, mut2p);
    *d_mut2m = dm_t2m * at2m * cpde_d_harm_db(muc, mut2m);

    *d_unp  = sc * 2.0f * mn_p  * inv_h2;
    *d_unm  = sc * 2.0f * mn_m  * inv_h2;
    *d_ut1p = sc * mt1_p * inv_h2;
    *d_ut1m = sc * mt1_m * inv_h2;
    *d_ut2p = sc * mt2_p * inv_h2;
    *d_ut2m = sc * mt2_m * inv_h2;
    *d_uc   = -(*d_unp + *d_unm + *d_ut1p + *d_ut1m + *d_ut2p + *d_ut2m);

    *d_gt1p =  sc * 0.5f * mt1_p * inv_h;
    *d_gt1m = -sc * 0.5f * mt1_m * inv_h;
    *d_gt1c =  *d_gt1p + *d_gt1m;

    *d_gt2p =  sc * 0.5f * mt2_p * inv_h;
    *d_gt2m = -sc * 0.5f * mt2_m * inv_h;
    *d_gt2c =  *d_gt2p + *d_gt2m;
}

/* ----------------------------------------------------------------------------
 * 3. Arbitrary-Radius (`adim <= 12`) Primal & Co-State Apron Loaders
 * ---------------------------------------------------------------------------- */

static inline void cpde_load_apron_gen_f32(
    const uint32_t* dir, const uint32_t* headers, const float* src_f,
    const uint8_t* mat_pool, const uint8_t* sdf_pool,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    int bdim, int n_ch, int wall_mode, int bx, int by, int bz,
    int adim, int halo,
    float (*apron_u)[CPDE_APRON12_VOX],
    uint8_t apron_solid[CPDE_APRON12_VOX],
    uint8_t apron_mat[CPDE_APRON12_VOX],
    float apron_sdf[CPDE_APRON12_VOX]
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

static inline void cpde_load_apron_gen_f16(
    const uint32_t* dir, const uint32_t* headers, const uint32_t* src_h,
    const uint8_t* mat_pool, const uint8_t* sdf_pool,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    int bdim, int n_ch, int wall_mode, int bx, int by, int bz,
    int adim, int halo,
    float (*apron_u)[CPDE_APRON12_VOX],
    uint8_t apron_solid[CPDE_APRON12_VOX],
    uint8_t apron_mat[CPDE_APRON12_VOX],
    float apron_sdf[CPDE_APRON12_VOX]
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

/* Loads `lam_scale * lam_out[y]` ONLY for cells `y` inside bricks that were actively stepped in the forward primal pass! */
static inline void cpde_load_apron_lam_f32(
    const uint32_t* primal_dir, const uint32_t* primal_headers,
    const uint32_t* adj_dir, const float* adj_src_f,
    int solid_mask, int bdim, int n_ch, int wall_mode,
    int bx, int by, int bz, int adim, int halo, float lam_scale,
    float (*apron_lam)[CPDE_APRON12_VOX]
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
                    for (int c = 0; c < n_ch; c++) apron_lam[c][aidx] = 0.0f;
                    continue;
                }
                int vx = (wall_mode == 0) ? cpde_wrap_coord(vx_raw, gvox) : vx_raw;
                int vy = (wall_mode == 0) ? cpde_wrap_coord(vy_raw, gvox) : vy_raw;
                int vz = (wall_mode == 0) ? cpde_wrap_coord(vz_raw, gvox) : vz_raw;
                int nbi = ((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2);
                uint32_t psl = primal_dir[nbi];
                uint32_t asl = adj_dir[nbi];
                if (psl == 0u || (psl & CPDE_FOLD_BIT) != 0u || asl == 0u || (asl & CPDE_FOLD_BIT) != 0u) {
                    for (int c = 0; c < n_ch; c++) apron_lam[c][aidx] = 0.0f;
                    continue;
                }
                uint32_t ppid = psl & CPDE_PAYLOAD30;
                const uint32_t* phdr = &primal_headers[(size_t)ppid * 8u];
                if (phdr[4] == 0u && phdr[5] == 0u) {
                    /* Brick was sleeping in primal step -> forward map was identity, NOT Phi(u)! */
                    for (int c = 0; c < n_ch; c++) apron_lam[c][aidx] = 0.0f;
                    continue;
                }
                int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                bool is_sol = cpde_hdr_bit(phdr, 2, bit);
                uint32_t apid = asl & CPDE_PAYLOAD30;
                size_t base = (size_t)apid * (size_t)n_ch * 64u + (size_t)bit;
                for (int c = 0; c < n_ch; c++) {
                    if (is_sol && !cpde_bits_has_ch(solid_mask, c)) apron_lam[c][aidx] = 0.0f;
                    else apron_lam[c][aidx] = lam_scale * adj_src_f[base + (size_t)c * 64u];
                }
            }
        }
    }
}

/* Collects all unfolded primal/adjoint bricks participating in the backward step (ensuring `adj_dir` is unfolded
 * on every awake primal brick and its unfolded neighbors so no halo gradient is ever dropped!). */
static inline int cpde_adj_collect_bricks_c(
    const uint32_t* primal_dir, const uint32_t* primal_headers,
    const uint32_t* adj_dir, int bdim, int wall_mode, int* out_bricks
) {
    const int nb = bdim * bdim * bdim;
    uint8_t* mark = (uint8_t*)calloc((size_t)nb, 1u);
    if (!mark) return 0;
    for (int bz = 0; bz < bdim; bz++) {
        for (int by = 0; by < bdim; by++) {
            for (int bx = 0; bx < bdim; bx++) {
                int bi = (bz * bdim + by) * bdim + bx;
                uint32_t psl = primal_dir[bi];
                if (psl != 0u && (psl & CPDE_FOLD_BIT) == 0u) {
                    uint32_t ppid = psl & CPDE_PAYLOAD30;
                    const uint32_t* phdr = &primal_headers[(size_t)ppid * 8u];
                    if (phdr[4] != 0u || phdr[5] != 0u) {
                        for (int dz = -1; dz <= 1; dz++) {
                            int nz = bz + dz;
                            if (wall_mode == 0) nz = cpde_wrap_coord(nz, bdim);
                            else if (nz < 0 || nz >= bdim) continue;
                            for (int dy = -1; dy <= 1; dy++) {
                                int ny = by + dy;
                                if (wall_mode == 0) ny = cpde_wrap_coord(ny, bdim);
                                else if (ny < 0 || ny >= bdim) continue;
                                for (int dx = -1; dx <= 1; dx++) {
                                    int nx = bx + dx;
                                    if (wall_mode == 0) nx = cpde_wrap_coord(nx, bdim);
                                    else if (nx < 0 || nx >= bdim) continue;
                                    int nbi = (nz * bdim + ny) * bdim + nx;
                                    uint32_t npsl = primal_dir[nbi];
                                    if (npsl != 0u && (npsl & CPDE_FOLD_BIT) == 0u) mark[nbi] = 1u;
                                }
                            }
                        }
                    }
                }
                uint32_t asl = adj_dir[bi];
                if (asl != 0u && (asl & CPDE_FOLD_BIT) == 0u) mark[bi] = 1u;
            }
        }
    }
    int n_out = 0;
    for (int bi = 0; bi < nb; bi++) {
        if (mark[bi]) out_bricks[n_out++] = bi;
    }
    free(mark);
    return n_out;
}

/* ----------------------------------------------------------------------------
 * 4. Co-State Buffer Linear Algebra & Sparse `PdeTape` Slot Pack / Unpack
 * ---------------------------------------------------------------------------- */

static inline void cpde_adj_zero_slots_c(
    const uint32_t* dir, float* buf_f, int nb, int n_ch
) {
    for (int bi = 0; bi < nb; bi++) {
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        memset(&buf_f[(size_t)pid * (size_t)n_ch * 64u], 0, (size_t)n_ch * 64u * sizeof(float));
    }
}

/* `dst_a[slot(bi)] = alpha * src_a[slot(bi)] + beta * src_b[slot(bi)]` across all unfolded bricks */
static inline void cpde_adj_axpby_bricks_c(
    const uint32_t* dir_dst, float* dst_f,
    const uint32_t* dir_a,   const float* a_f, double alpha,
    const uint32_t* dir_b,   const float* b_f, double beta,
    int nb, int n_ch
) {
    const float fa = (float)alpha, fb = (float)beta;
    const size_t stride = (size_t)n_ch * 64u;
    for (int bi = 0; bi < nb; bi++) {
        uint32_t dsl = dir_dst[bi];
        if (dsl == 0u || (dsl & CPDE_FOLD_BIT) != 0u) continue;
        float* out = &dst_f[(size_t)(dsl & CPDE_PAYLOAD30) * stride];
        uint32_t asl = dir_a ? dir_a[bi] : 0u;
        uint32_t bsl = dir_b ? dir_b[bi] : 0u;
        const float* pa = (a_f && asl != 0u && (asl & CPDE_FOLD_BIT) == 0u) ? &a_f[(size_t)(asl & CPDE_PAYLOAD30) * stride] : NULL;
        const float* pb = (b_f && bsl != 0u && (bsl & CPDE_FOLD_BIT) == 0u) ? &b_f[(size_t)(bsl & CPDE_PAYLOAD30) * stride] : NULL;
        for (size_t k = 0; k < stride; k++) {
            float va = pa ? (fa * pa[k]) : 0.0f;
            float vb = pb ? (fb * pb[k]) : 0.0f;
            out[k] = va + vb;
        }
    }
}

static inline double cpde_adj_inner_prod_c(
    const uint32_t* dir_a, const uint32_t* hdr_a, const float* a_f,
    const uint32_t* dir_b, const uint32_t* hdr_b, const float* b_f,
    int solid_mask, int nb, int n_ch
) {
    (void)hdr_b;
    double acc = 0.0;
    for (int bi = 0; bi < nb; bi++) {
        uint32_t asl = dir_a[bi], bsl = dir_b[bi];
        if (asl == 0u || (asl & CPDE_FOLD_BIT) != 0u || bsl == 0u || (bsl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t apid = asl & CPDE_PAYLOAD30, bpid = bsl & CPDE_PAYLOAD30;
        const uint32_t* ah8 = &hdr_a[(size_t)apid * 8u];
        for (int c = 0; c < n_ch; c++) {
            bool sch = cpde_bits_has_ch(solid_mask, c);
            const float* ca = &a_f[((size_t)apid * (size_t)n_ch + (size_t)c) * 64u];
            const float* cb = &b_f[((size_t)bpid * (size_t)n_ch + (size_t)c) * 64u];
            for (int bit = 0; bit < 64; bit++) {
                if (!sch && cpde_hdr_bit(ah8, 2, bit)) continue;
                acc += (double)ca[bit] * (double)cb[bit];
            }
        }
    }
    return acc;
}

static inline int cpde_tape_count_unfolded_c(const uint32_t* dir, int nb) {
    int n = 0;
    for (int bi = 0; bi < nb; bi++) {
        uint32_t sl = dir[bi];
        if (sl != 0u && (sl & CPDE_FOLD_BIT) == 0u) n++;
    }
    return n;
}

static inline void cpde_tape_pack_unfolded_c(
    const uint32_t* dir, const uint32_t* headers, const float* src_f,
    const uint8_t* mat_pool, const uint8_t* sdf_pool,
    int nb, int n_ch,
    int* out_bis, uint32_t* out_hdr8, uint8_t* out_mat64, uint8_t* out_sdf64, float* out_u
) {
    const size_t stride = (size_t)n_ch * 64u;
    int k = 0;
    for (int bi = 0; bi < nb; bi++) {
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        out_bis[k] = bi;
        memcpy(&out_hdr8[(size_t)k * 8u],   &headers[(size_t)pid * 8u],   8u * sizeof(uint32_t));
        memcpy(&out_mat64[(size_t)k * 64u], &mat_pool[(size_t)pid * 64u], 64u);
        memcpy(&out_sdf64[(size_t)k * 64u], &sdf_pool[(size_t)pid * 64u], 64u);
        memcpy(&out_u[(size_t)k * stride],  &src_f[(size_t)pid * stride], stride * sizeof(float));
        k++;
    }
}

/* ----------------------------------------------------------------------------
 * 5. Zero-Checkpoint IFT Elliptic, Implicit Diffusion, Chorin & SL Adjoints
 * ---------------------------------------------------------------------------- */

static inline double cpde_helmholtz_adjoint_c(
    const uint32_t* p_dir, const uint32_t* p_hdr, const float* p_src_f,
    const uint8_t* mat_pool, const uint8_t* sdf_pool, const float* mat_lut,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    const uint32_t* a_dir, const uint32_t* a_hdr, float* a_src_f, float* a_dst_f,
    int bdim, int n_ch, int wall_mode,
    const int* active_bricks, int n_active,
    int phi_ch, int rhs_ch, int temp_ch, int lut_mode,
    double helm_alpha, double coeff_scale, double cell_h,
    double* io_grad_coeff_scale,
    double* io_grad_sdf_pool,
    double* io_grad_mat_lut
) {
    (void)a_hdr;
    if (phi_ch < 0 || phi_ch >= n_ch || cell_h <= 1.0e-12 || n_active <= 0) return 0.0;
    const int nb   = bdim * bdim * bdim;
    const int bd2  = bdim * bdim;
    const int gvox = bdim * 4;
    const double inv_h2    = 1.0 / (cell_h * cell_h);
    const double alpha_pos = (helm_alpha > 0.0) ? helm_alpha : 0.0;
    const bool conj_phi = cpde_bits_has_ch(solid_mask, phi_ch);
    const bool conj_rhs = (rhs_ch >= 0) && cpde_bits_has_ch(solid_mask, rhs_ch);
    const bool conj_tmp = (temp_ch >= 0) && cpde_bits_has_ch(solid_mask, temp_ch);

    /* Allocate temporary 2-channel scratch buffer `[psi, adj_rhs]` over `pool_cap` slots?
     * Even cleaner: assemble & solve `A * psi = lam_phi` directly on a compact DOF vector using
     * the exact same symmetric CSR + 3-Level Galerkin MGCG infrastructure, or via scratch channels!
     * Building compact DOF `x_psi` and calling a clean PCG/MGCG solve avoids clobbering ANY channels in `a_src_f`! */
    int* brick_to_act = (int*)malloc((size_t)nb * sizeof(int));
    int* cell_dof     = (int*)malloc((size_t)n_active * 64u * sizeof(int));
    if (!brick_to_act || !cell_dof) { free(brick_to_act); free(cell_dof); return 0.0; }
    for (int i = 0; i < nb; i++) brick_to_act[i] = -1;
    for (int i = 0; i < n_active * 64; i++) cell_dof[i] = -1;

    int max_dofs = n_active * 64;
    int*      dof_act = (int*)malloc((size_t)max_dofs * sizeof(int));
    uint32_t* dof_ppid = (uint32_t*)malloc((size_t)max_dofs * sizeof(uint32_t));
    uint32_t* dof_apid = (uint32_t*)malloc((size_t)max_dofs * sizeof(uint32_t));
    uint8_t*  dof_bit  = (uint8_t*)malloc((size_t)max_dofs * sizeof(uint8_t));
    double*   dof_sig  = (double*)malloc((size_t)max_dofs * sizeof(double));
    float*    dof_sdf  = (float*)malloc((size_t)max_dofs * sizeof(float));
    if (!dof_act || !dof_ppid || !dof_apid || !dof_bit || !dof_sig || !dof_sdf) {
        free(brick_to_act); free(cell_dof);
        free(dof_act); free(dof_ppid); free(dof_apid); free(dof_bit); free(dof_sig); free(dof_sdf);
        return 0.0;
    }

    int n_dofs = 0;
    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        if (bi < 0 || bi >= nb) continue;
        uint32_t psl = p_dir[bi], asl = a_dir[bi];
        if (psl == 0u || (psl & CPDE_FOLD_BIT) != 0u) continue;
        brick_to_act[bi] = a;
        uint32_t ppid = psl & CPDE_PAYLOAD30;
        uint32_t apid = (asl != 0u && (asl & CPDE_FOLD_BIT) == 0u) ? (asl & CPDE_PAYLOAD30) : 0u;
        const uint32_t* ph8 = &p_hdr[(size_t)ppid * 8u];
        size_t psbase = (size_t)ppid * (size_t)n_ch * 64u;
        size_t asbase = (size_t)apid * (size_t)n_ch * 64u;

        for (int bit = 0; bit < 64; bit++) {
            uint8_t is_sol = cpde_hdr_bit(ph8, 2, bit) ? 1u : 0u;
            if (is_sol && !conj_phi) {
                if (apid != 0u) a_src_f[asbase + (size_t)phi_ch * 64u + (size_t)bit] = 0.0f;
                continue;
            }
            int m_me = (int)mat_pool[(size_t)ppid * 64u + (size_t)bit];
            if (lut_mode == 1 && cpde_lut_is_dirichlet(mat_lut, m_me)) continue;

            float t_me = (temp_ch >= 0)
                ? ((!is_sol || conj_tmp) ? p_src_f[psbase + (size_t)temp_ch * 64u + (size_t)bit] : 0.0f)
                : 295.0f;
            double sig_me = coeff_scale;
            if (lut_mode == 1) sig_me *= (double)cpde_lut_sigma(mat_lut, m_me, t_me);
            else if (lut_mode == 2) sig_me *= (double)cpde_lut_kappa(mat_lut, m_me);
            if (lut_mode != 0 && sig_me <= 1.0e-7 && alpha_pos <= 1.0e-10) continue;

            uint8_t sq = sdf_pool ? sdf_pool[(size_t)ppid * 64u + (size_t)bit] : 0u;
            int id = n_dofs++;
            cell_dof[a * 64 + bit] = id;
            dof_act[id]  = a;
            dof_ppid[id] = ppid;
            dof_apid[id] = apid;
            dof_bit[id]  = (uint8_t)bit;
            dof_sig[id]  = sig_me;
            dof_sdf[id]  = cpde_decode_sdf_vox(sq, is_sol);
        }
    }

    if (n_dofs == 0) {
        cpde_sync_active_channel_c(a_dir, a_src_f, a_dst_f, n_ch, active_bricks, n_active, phi_ch);
        free(brick_to_act); free(cell_dof);
        free(dof_act); free(dof_ppid); free(dof_apid); free(dof_bit); free(dof_sig); free(dof_sdf);
        return 0.0;
    }

    CpdeCsrGraph af;
    af.n       = n_dofs;
    af.row_ptr = (int*)malloc((size_t)(n_dofs + 1) * sizeof(int));
    af.col_idx = (int*)malloc((size_t)(n_dofs * 6) * sizeof(int));
    af.val     = (double*)malloc((size_t)(n_dofs * 6) * sizeof(double));
    af.diag    = (double*)malloc((size_t)n_dofs * sizeof(double));
    double* b_vec = (double*)calloc((size_t)n_dofs, sizeof(double));
    double* psi   = (double*)calloc((size_t)n_dofs, sizeof(double));
    double* pin_w = (double*)calloc((size_t)n_dofs, sizeof(double));
    if (!af.row_ptr || !af.col_idx || !af.val || !af.diag || !b_vec || !psi || !pin_w) {
        cpde_csr_free(&af); free(b_vec); free(psi); free(pin_w);
        free(brick_to_act); free(cell_dof);
        free(dof_act); free(dof_ppid); free(dof_apid); free(dof_bit); free(dof_sig); free(dof_sdf);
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
        uint32_t ppid = dof_ppid[id], apid = dof_apid[id];
        int bit = (int)dof_bit[id];
        int bz  = bi / bd2, rem = bi - bz * bd2;
        int by  = rem / bdim, bx = rem - by * bdim;
        int lx  = bit & 3, ly = (bit >> 2) & 3, lz = (bit >> 4) & 3;
        int vx0 = bx * 4 + lx, vy0 = by * 4 + ly, vz0 = bz * 4 + lz;

        uint8_t is_sol_me = cpde_hdr_bit(&p_hdr[(size_t)ppid * 8u], 2, bit) ? 1u : 0u;
        float d_me = dof_sdf[id];
        double beta_me = conj_phi ? 1.0 : (double)cpde_cut_vol(is_sol_me, d_me);
        double lam_phi = (apid != 0u)
            ? (double)a_src_f[((size_t)apid * (size_t)n_ch + (size_t)phi_ch) * 64u + (size_t)bit]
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
                    nb_id = cell_dof[na_idx * 64 + cpde_local_bit(nvx & 3, nvy & 3, nvz & 3)];
                }
            }
            if (nb_id >= 0) {
                if (nb_id == id) continue;
                double ap_f = conj_phi ? 1.0 : (double)cpde_cut_aperture(0u, d_me, 0u, dof_sdf[nb_id]);
                if (ap_f <= 1.0e-7) continue;
                double sig_nb = dof_sig[nb_id];
                double wf = coeff_scale;
                if (lut_mode != 0) {
                    if (sig_me <= 1.0e-7 || sig_nb <= 1.0e-7) continue;
                    wf = (2.0 * sig_me * sig_nb) / (sig_me + sig_nb);
                }
                double wt = (ap_f * wf) * inv_h2;
                if (wt <= 0.0) continue;
                int merged = -1;
                for (int e = af.row_ptr[id]; e < nnz_f; e++) {
                    if (af.col_idx[e] == nb_id) { merged = e; break; }
                }
                if (merged >= 0) af.val[merged] += wt;
                else { af.col_idx[nnz_f] = nb_id; af.val[nnz_f] = wt; nnz_f++; }
                d_acc += wt;
            } else {
                uint8_t n_sol = 0u, n_mat = 0u;
                float n_dv = 1.0f, n_phi = 0.0f, n_tmp = 295.0f;
                cpde_ellip_sample_voxel(p_dir, p_hdr, p_src_f, mat_pool, sdf_pool, fold_pal, solid_amb, solid_mask,
                                        bdim, n_ch, wall_mode, phi_ch, temp_ch,
                                        nvx_r, nvy_r, nvz_r, &n_sol, &n_mat, &n_dv, &n_phi, &n_tmp);
                if (n_sol && !conj_phi) continue;
                double ap_f = conj_phi ? 1.0 : (double)cpde_cut_aperture(0u, d_me, n_sol, n_dv);
                if (ap_f <= 1.0e-7) continue;
                double wf = coeff_scale;
                if (lut_mode != 0) {
                    double sig_nb = coeff_scale;
                    if (lut_mode == 1) sig_nb *= cpde_lut_is_dirichlet(mat_lut, (int)n_mat) ? 1.0 : (double)cpde_lut_sigma(mat_lut, (int)n_mat, n_tmp);
                    else sig_nb *= (double)cpde_lut_kappa(mat_lut, (int)n_mat);
                    if (sig_me <= 1.0e-7 || sig_nb <= 1.0e-7) continue;
                    wf = (2.0 * sig_me * sig_nb) / (sig_me + sig_nb);
                }
                double wt = (ap_f * wf) * inv_h2;
                if (wt <= 0.0) continue;
                d_acc += wt;
                p_acc += wt;
            }
        }

        if (d_acc <= 1.0e-14) {
            /* Degenerate isolated node: forward output was `b_vec[id] = x_old[id]` */
            af.diag[id] = 1.0;
            b_vec[id]   = 0.0;
            pin_w[id]   = 1.0;
        } else {
            af.diag[id] = d_acc;
            b_vec[id]   = lam_phi;
            pin_w[id]   = p_acc;
            /* Free DOF's old warm-start value does NOT affect converged elliptic solution -> zero `lam_phi` before pin accumulation! */
            if (apid != 0u) {
                a_src_f[((size_t)apid * (size_t)n_ch + (size_t)phi_ch) * 64u + (size_t)bit] = 0.0f;
            }
        }
    }
    af.row_ptr[n_dofs] = nnz_f;

    /* Pure-Neumann zero-mean projection matching forward `cpde_solve_helmholtz_pcg_ex` */
    int  n_neu_comps = 0;
    int* neu_offs    = NULL;
    int* neu_nodes   = NULL;
    if (alpha_pos <= 1.0e-10) {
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
                vis[s] = 1; queue[qt++] = s;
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
                if (qt >= 2 && p_sum <= 1.0e-9 * fmax(1.0, d_max)) {
                    double b_mean = 0.0;
                    for (int k = 0; k < qt; k++) b_mean += b_vec[queue[k]];
                    b_mean /= (double)qt;
                    for (int k = 0; k < qt; k++) {
                        int u = queue[k];
                        b_vec[u] -= b_mean;
                        neu_nodes[neu_used++] = u;
                    }
                    n_neu_comps++;
                    neu_offs[n_neu_comps] = neu_used;
                }
            }
        }
        free(vis); free(queue);
    }
    free(pin_w);

    /* Symmetric SGS-Preconditioned Conjugate Gradient on compact `af` to `1e-11` residual! */
    double* r_vec = (double*)malloc((size_t)n_dofs * sizeof(double));
    double* z_vec = (double*)malloc((size_t)n_dofs * sizeof(double));
    double* p_vec = (double*)malloc((size_t)n_dofs * sizeof(double));
    double* q_vec = (double*)malloc((size_t)n_dofs * sizeof(double));
    double max_res = 0.0;
    if (r_vec && z_vec && p_vec && q_vec) {
        for (int i = 0; i < n_dofs; i++) r_vec[i] = b_vec[i];
        double rz_old = 0.0;
        int max_cg = (n_dofs < 400) ? 400 : ((n_dofs < 4000) ? 800 : 1400);
        for (int it = 0; it < max_cg; it++) {
            max_res = 0.0;
            for (int i = 0; i < n_dofs; i++) {
                double a = fabs(r_vec[i]);
                if (a > max_res) max_res = a;
                z_vec[i] = 0.0;
            }
            if (max_res <= 1.0e-11) break;
            cpde_csr_gs_forward(&af, r_vec, z_vec, 2);
            cpde_csr_gs_backward(&af, r_vec, z_vec, 2);
            for (int c = 0; c < n_neu_comps; c++) {
                int beg = neu_offs[c], end = neu_offs[c + 1];
                double zm = 0.0;
                for (int k = beg; k < end; k++) zm += z_vec[neu_nodes[k]];
                zm /= (double)(end - beg);
                for (int k = beg; k < end; k++) z_vec[neu_nodes[k]] -= zm;
            }
            double rz = 0.0;
            for (int i = 0; i < n_dofs; i++) rz += r_vec[i] * z_vec[i];
            if (it == 0) {
                for (int i = 0; i < n_dofs; i++) p_vec[i] = z_vec[i];
            } else {
                double beta_cg = (fabs(rz_old) > 1.0e-30) ? (rz / rz_old) : 0.0;
                for (int i = 0; i < n_dofs; i++) p_vec[i] = z_vec[i] + beta_cg * p_vec[i];
            }
            rz_old = rz;
            double pq = 0.0;
            for (int i = 0; i < n_dofs; i++) {
                double ap = af.diag[i] * p_vec[i];
                for (int e = af.row_ptr[i]; e < af.row_ptr[i + 1]; e++) ap -= af.val[e] * p_vec[af.col_idx[e]];
                q_vec[i] = ap;
                pq += p_vec[i] * ap;
            }
            if (fabs(pq) <= 1.0e-30) break;
            double alpha_cg = rz / pq;
            for (int i = 0; i < n_dofs; i++) {
                psi[i]   += alpha_cg * p_vec[i];
                r_vec[i] -= alpha_cg * q_vec[i];
            }
            for (int c = 0; c < n_neu_comps; c++) {
                int beg = neu_offs[c], end = neu_offs[c + 1];
                double xm = 0.0, rm = 0.0;
                for (int k = beg; k < end; k++) { xm += psi[neu_nodes[k]]; rm += r_vec[neu_nodes[k]]; }
                xm /= (double)(end - beg); rm /= (double)(end - beg);
                for (int k = beg; k < end; k++) { psi[neu_nodes[k]] -= xm; r_vec[neu_nodes[k]] -= rm; }
            }
        }
    }
    free(r_vec); free(z_vec); free(p_vec); free(q_vec);
    free(neu_offs); free(neu_nodes);

    /* Accumulate exact sensitivities from `psi` and converged primal `phi` (`p_src_f`)! */
    for (int id = 0; id < n_dofs; id++) {
        int a   = dof_act[id];
        int bi  = active_bricks[a];
        uint32_t ppid = dof_ppid[id], apid = dof_apid[id];
        int bit = (int)dof_bit[id];
        int bz  = bi / bd2, rem = bi - bz * bd2;
        int by  = rem / bdim, bx = rem - by * bdim;
        int lx  = bit & 3, ly = (bit >> 2) & 3, lz = (bit >> 4) & 3;
        int vx0 = bx * 4 + lx, vy0 = by * 4 + ly, vz0 = bz * 4 + lz;

        uint8_t is_sol_me = cpde_hdr_bit(&p_hdr[(size_t)ppid * 8u], 2, bit) ? 1u : 0u;
        float d_me = dof_sdf[id];
        double beta_me = conj_phi ? 1.0 : (double)cpde_cut_vol(is_sol_me, d_me);
        double psi_i   = psi[id];
        size_t psbase  = (size_t)ppid * (size_t)n_ch * 64u + (size_t)bit;
        size_t asbase  = (size_t)apid * (size_t)n_ch * 64u + (size_t)bit;
        double phi_i   = (double)p_src_f[psbase + (size_t)phi_ch * 64u];
        double rhs_i   = (rhs_ch >= 0 && (!is_sol_me || conj_phi || conj_rhs))
            ? (double)p_src_f[psbase + (size_t)rhs_ch * 64u]
            : 0.0;

        /* 1. Adjoint wrt `rhs_ch`: `dJ / d(rhs_i) += beta_i * psi_i` */
        if (rhs_ch >= 0 && apid != 0u && (!is_sol_me || conj_phi || conj_rhs)) {
            a_src_f[asbase + (size_t)rhs_ch * 64u] += (float)(beta_me * psi_i);
        }

        /* 2. Cut-cell volume `beta_i` sensitivity: `-(alpha * phi_i - rhs_i) * psi_i * d(beta_i)/d(sdf_i)` */
        if (!conj_phi && io_grad_sdf_pool) {
            double db = (double)cpde_d_cut_vol(is_sol_me, d_me);
            if (db != 0.0) {
                io_grad_sdf_pool[(size_t)ppid * 64u + (size_t)bit] += -psi_i * (alpha_pos * phi_i - rhs_i) * db;
            }
        }

        int m_me = (int)mat_pool[(size_t)ppid * 64u + (size_t)bit];
        float t_me = (temp_ch >= 0) ? ((!is_sol_me || conj_tmp) ? p_src_f[psbase + (size_t)temp_ch * 64u] : 0.0f) : 295.0f;
        double raw_me = (lut_mode == 1) ? (double)cpde_lut_sigma(mat_lut, m_me, t_me)
                      : ((lut_mode == 2) ? (double)cpde_lut_kappa(mat_lut, m_me) : 1.0);
        double sig_me = coeff_scale * raw_me;

        for (int d = 0; d < 6; d++) {
            int nvx_r = vx0 + dx6[d], nvy_r = vy0 + dy6[d], nvz_r = vz0 + dz6[d];
            bool oob = (nvx_r < 0 || nvx_r >= gvox || nvy_r < 0 || nvy_r >= gvox || nvz_r < 0 || nvz_r >= gvox);
            int nb_id = -1;
            int nbi   = -1, nbit = 0;
            if (!oob || wall_mode == 0) {
                int nvx = (wall_mode == 0) ? cpde_wrap_coord(nvx_r, gvox) : nvx_r;
                int nvy = (wall_mode == 0) ? cpde_wrap_coord(nvy_r, gvox) : nvy_r;
                int nvz = (wall_mode == 0) ? cpde_wrap_coord(nvz_r, gvox) : nvz_r;
                nbi  = ((nvz >> 2) * bdim + (nvy >> 2)) * bdim + (nvx >> 2);
                nbit = cpde_local_bit(nvx & 3, nvy & 3, nvz & 3);
                int na_idx = brick_to_act[nbi];
                if (na_idx >= 0) nb_id = cell_dof[na_idx * 64 + nbit];
            }

            if (nb_id >= 0) {
                /* Process each interior undirected edge `{id, nb_id}` ONCE (`id < nb_id`)! */
                if (nb_id <= id) continue;
                float d_nb = dof_sdf[nb_id];
                double ap_f = conj_phi ? 1.0 : (double)cpde_cut_aperture(0u, d_me, 0u, d_nb);
                if (ap_f <= 1.0e-7) continue;
                uint32_t nb_ppid = dof_ppid[nb_id], nb_apid = dof_apid[nb_id];
                int nb_bit = (int)dof_bit[nb_id];
                int m_nb = (int)mat_pool[(size_t)nb_ppid * 64u + (size_t)nb_bit];
                uint8_t is_sol_nb = cpde_hdr_bit(&p_hdr[(size_t)nb_ppid * 8u], 2, nb_bit) ? 1u : 0u;
                float t_nb = (temp_ch >= 0)
                    ? ((!is_sol_nb || conj_tmp) ? p_src_f[((size_t)nb_ppid * (size_t)n_ch + (size_t)temp_ch) * 64u + (size_t)nb_bit] : 0.0f)
                    : 295.0f;
                double raw_nb = (lut_mode == 1) ? (double)cpde_lut_sigma(mat_lut, m_nb, t_nb)
                              : ((lut_mode == 2) ? (double)cpde_lut_kappa(mat_lut, m_nb) : 1.0);
                double sig_nb = coeff_scale * raw_nb;
                double wf = coeff_scale;
                if (lut_mode != 0) {
                    if (sig_me <= 1.0e-7 || sig_nb <= 1.0e-7) continue;
                    wf = (2.0 * sig_me * sig_nb) / (sig_me + sig_nb);
                }
                double phi_j = (double)p_src_f[((size_t)nb_ppid * (size_t)n_ch + (size_t)phi_ch) * 64u + (size_t)nb_bit];
                double psi_j = psi[nb_id];
                /* Edge contribution in `psi^T A phi` is `wt * (psi_i - psi_j) * (phi_i - phi_j)` -> IFT sensitivity is `-d(wt) * dpsi * dphi`! */
                double d_wt = -((psi_i - psi_j) * (phi_i - phi_j)) * inv_h2;

                if (!conj_phi && io_grad_sdf_pool) {
                    float da, db;
                    cpde_d_cut_ap_ab(0u, d_me, 0u, d_nb, &da, &db);
                    io_grad_sdf_pool[(size_t)ppid    * 64u + (size_t)bit]    += d_wt * wf * (double)da;
                    io_grad_sdf_pool[(size_t)nb_ppid * 64u + (size_t)nb_bit] += d_wt * wf * (double)db;
                }
                double d_wf = d_wt * ap_f;
                if (io_grad_coeff_scale && fabs(coeff_scale) > 1.0e-15) {
                    *io_grad_coeff_scale += d_wf * (wf / coeff_scale);
                }
                if (lut_mode == 1) {
                    double d_sme = d_wf * (double)cpde_d_harm_da((float)sig_me, (float)sig_nb) * coeff_scale;
                    double d_snb = d_wf * (double)cpde_d_harm_db((float)sig_me, (float)sig_nb) * coeff_scale;
                    float dt_me = 0.0f, dt_nb = 0.0f;
                    cpde_vjp_lut_sigma(mat_lut, m_me, t_me, (float)d_sme, &dt_me, io_grad_mat_lut);
                    cpde_vjp_lut_sigma(mat_lut, m_nb, t_nb, (float)d_snb, &dt_nb, io_grad_mat_lut);
                    if (temp_ch >= 0 && apid != 0u)    a_src_f[asbase + (size_t)temp_ch * 64u] += dt_me;
                    if (temp_ch >= 0 && nb_apid != 0u) a_src_f[((size_t)nb_apid * (size_t)n_ch + (size_t)temp_ch) * 64u + (size_t)nb_bit] += dt_nb;
                } else if (lut_mode == 2 && io_grad_mat_lut) {
                    io_grad_mat_lut[(m_me & 255) * 4 + 1] += d_wf * (double)cpde_d_harm_da((float)sig_me, (float)sig_nb) * coeff_scale;
                    io_grad_mat_lut[(m_nb & 255) * 4 + 1] += d_wf * (double)cpde_d_harm_db((float)sig_me, (float)sig_nb) * coeff_scale;
                }
            } else {
                /* Boundary / Dirichlet-pinned neighbor `n_phi`! */
                uint8_t n_sol = 0u, n_mat = 0u;
                float n_dv = 1.0f, n_phi = 0.0f, n_tmp = 295.0f;
                cpde_ellip_sample_voxel(p_dir, p_hdr, p_src_f, mat_pool, sdf_pool, fold_pal, solid_amb, solid_mask,
                                        bdim, n_ch, wall_mode, phi_ch, temp_ch,
                                        nvx_r, nvy_r, nvz_r, &n_sol, &n_mat, &n_dv, &n_phi, &n_tmp);
                if (n_sol && !conj_phi) continue;
                double ap_f = conj_phi ? 1.0 : (double)cpde_cut_aperture(0u, d_me, n_sol, n_dv);
                if (ap_f <= 1.0e-7) continue;
                bool nb_is_dir = (lut_mode == 1) && cpde_lut_is_dirichlet(mat_lut, (int)n_mat);
                double raw_nb = (lut_mode == 1) ? (nb_is_dir ? 1.0 : (double)cpde_lut_sigma(mat_lut, (int)n_mat, n_tmp))
                              : ((lut_mode == 2) ? (double)cpde_lut_kappa(mat_lut, (int)n_mat) : 1.0);
                double sig_nb = coeff_scale * raw_nb;
                double wf = coeff_scale;
                if (lut_mode != 0) {
                    if (sig_me <= 1.0e-7 || sig_nb <= 1.0e-7) continue;
                    wf = (2.0 * sig_me * sig_nb) / (sig_me + sig_nb);
                }
                double wt = (ap_f * wf) * inv_h2;
                if (wt <= 0.0) continue;

                /* Adjoint wrt Dirichlet pin potential `n_phi` inside an unfolded brick! */
                if (nbi >= 0) {
                    uint32_t nasl = a_dir[nbi];
                    if (nasl != 0u && (nasl & CPDE_FOLD_BIT) == 0u) {
                        uint32_t napid = nasl & CPDE_PAYLOAD30;
                        a_src_f[((size_t)napid * (size_t)n_ch + (size_t)phi_ch) * 64u + (size_t)nbit] += (float)(wt * psi_i);
                    }
                }

                double d_wt = -(psi_i * (phi_i - (double)n_phi)) * inv_h2;
                if (!conj_phi && io_grad_sdf_pool) {
                    float da, db;
                    cpde_d_cut_ap_ab(0u, d_me, n_sol, n_dv, &da, &db);
                    io_grad_sdf_pool[(size_t)ppid * 64u + (size_t)bit] += d_wt * wf * (double)da;
                    if (nbi >= 0) {
                        uint32_t npsl = p_dir[nbi];
                        if (npsl != 0u && (npsl & CPDE_FOLD_BIT) == 0u) {
                            io_grad_sdf_pool[(size_t)(npsl & CPDE_PAYLOAD30) * 64u + (size_t)nbit] += d_wt * wf * (double)db;
                        }
                    }
                }
                double d_wf = d_wt * ap_f;
                if (io_grad_coeff_scale && fabs(coeff_scale) > 1.0e-15) {
                    *io_grad_coeff_scale += d_wf * (wf / coeff_scale);
                }
                if (lut_mode == 1) {
                    double d_sme = d_wf * (double)cpde_d_harm_da((float)sig_me, (float)sig_nb) * coeff_scale;
                    float dt_me = 0.0f;
                    cpde_vjp_lut_sigma(mat_lut, m_me, t_me, (float)d_sme, &dt_me, io_grad_mat_lut);
                    if (temp_ch >= 0 && apid != 0u) a_src_f[asbase + (size_t)temp_ch * 64u] += dt_me;
                } else if (lut_mode == 2 && io_grad_mat_lut) {
                    io_grad_mat_lut[(m_me & 255) * 4 + 1] += d_wf * (double)cpde_d_harm_da((float)sig_me, (float)sig_nb) * coeff_scale;
                    io_grad_mat_lut[((int)n_mat & 255) * 4 + 1] += d_wf * (double)cpde_d_harm_db((float)sig_me, (float)sig_nb) * coeff_scale;
                }
            }
        }
    }

    cpde_sync_active_channel_c(a_dir, a_src_f, a_dst_f, n_ch, active_bricks, n_active, phi_ch);
    if (rhs_ch >= 0) cpde_sync_active_channel_c(a_dir, a_src_f, a_dst_f, n_ch, active_bricks, n_active, rhs_ch);
    if (temp_ch >= 0) cpde_sync_active_channel_c(a_dir, a_src_f, a_dst_f, n_ch, active_bricks, n_active, temp_ch);

    cpde_csr_free(&af);
    free(b_vec); free(psi);
    free(brick_to_act); free(cell_dof);
    free(dof_act); free(dof_ppid); free(dof_apid); free(dof_bit); free(dof_sig); free(dof_sdf);
    return max_res;
}

/* Exact IFT Adjoint of `diffuse-implicit-mg!`:
 * Forward:
 *   1. `rhs_ch <- alpha * u_old` (where `alpha = 1 / (kappa * dt)`)
 *   2. Solve `(alpha * beta_i - div(ap * k * grad)) u_new = beta_i * rhs_ch` (with `coeff_scale = 1.0`, `lut_mode`)!
 * Notice multiplying the Helmholtz equation by `kappa * dt` gives:
 *   `(beta_i - kappa * dt * div(ap * k * grad)) u_new = beta_i * u_old`!
 * Using `cpde_helmholtz_adjoint_c` with `helm_alpha = 1 / (kappa * dt)` and `coeff_scale = 1.0`:
 *   - Let `p_post_f` hold `(u_new, rhs = alpha * u_old)`.
 *   - `cpde_helmholtz_adjoint_c` zeroes `adj_u_new`, adds `beta_i * psi_i` into `adj_rhs`, and computes `dJ / d(coeff_scale)` at `coeff_scale = 1`!
 *   - Then `adj_u_old = alpha * adj_rhs_delta` (`+` any incoming `adj_rhs` stays zeroed if `rhs_ch` was scratch!),
 *     and by scale invariance `(alpha A_0 + L) u = alpha B u_old`, `dJ / d(kappa) = (1 / kappa) * dJ / d(coeff_scale)`! */
static inline double cpde_diffuse_implicit_adjoint_c(
    const uint32_t* p_dir, const uint32_t* p_hdr, const float* p_post_f,
    const uint8_t* mat_pool, const uint8_t* sdf_pool, const float* mat_lut,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    const uint32_t* a_dir, const uint32_t* a_hdr, float* a_src_f, float* a_dst_f,
    int bdim, int n_ch, int wall_mode,
    const int* active_bricks, int n_active,
    int u_ch, int rhs_ch, double kappa, double dt, int lut_mode, double cell_h,
    double* out_grad_kappa,
    double* io_grad_sdf_pool,
    double* io_grad_mat_lut
) {
    if (out_grad_kappa) *out_grad_kappa = 0.0;
    if (dt <= 1.0e-12 || kappa <= 1.0e-12 || u_ch < 0 || u_ch >= n_ch || rhs_ch < 0 || rhs_ch >= n_ch || u_ch == rhs_ch) return 0.0;
    const double alpha = 1.0 / dt;
    const bool conj_u = cpde_bits_has_ch(solid_mask, u_ch);

    /* Forward overwrote `rhs_ch = (1 / dt) * u_old`, so zero incoming `adj_rhs` first! */
    for (int a = 0; a < n_active; a++) {
        uint32_t asl = a_dir[active_bricks[a]];
        if (asl == 0u || (asl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t apid = asl & CPDE_PAYLOAD30;
        memset(&a_src_f[((size_t)apid * (size_t)n_ch + (size_t)rhs_ch) * 64u], 0, 64u * sizeof(float));
    }

    double g_cscale = 0.0;
    double res = cpde_helmholtz_adjoint_c(
        p_dir, p_hdr, p_post_f, mat_pool, sdf_pool, mat_lut, fold_pal, solid_amb, solid_mask,
        a_dir, a_hdr, a_src_f, a_dst_f, bdim, n_ch, wall_mode,
        active_bricks, n_active, u_ch, rhs_ch, -1, lut_mode,
        alpha, kappa, cell_h, &g_cscale, io_grad_sdf_pool, io_grad_mat_lut);

    /* Propagate `rhs_ch = (1 / dt) * u_old` backward into `adj[u_ch]` and zero scratch `adj[rhs_ch]`! */
    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t asl = a_dir[bi], psl = p_dir[bi];
        if (asl == 0u || (asl & CPDE_FOLD_BIT) != 0u || psl == 0u || (psl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t apid = asl & CPDE_PAYLOAD30, ppid = psl & CPDE_PAYLOAD30;
        const uint32_t* ph8 = &p_hdr[(size_t)ppid * 8u];
        float* au = &a_src_f[((size_t)apid * (size_t)n_ch + (size_t)u_ch) * 64u];
        float* ar = &a_src_f[((size_t)apid * (size_t)n_ch + (size_t)rhs_ch) * 64u];
        for (int bit = 0; bit < 64; bit++) {
            bool is_sol = cpde_hdr_bit(ph8, 2, bit);
            if (!is_sol || conj_u) au[bit] += (float)(alpha * (double)ar[bit]);
            ar[bit] = 0.0f;
        }
    }
    cpde_sync_active_channel_c(a_dir, a_src_f, a_dst_f, n_ch, active_bricks, n_active, u_ch);
    cpde_sync_active_channel_c(a_dir, a_src_f, a_dst_f, n_ch, active_bricks, n_active, rhs_ch);

    if (out_grad_kappa) {
        *out_grad_kappa = g_cscale;
    }
    return res;
}

/* Exact 3-Part Cut-Cell Discrete Transpose of Chorin-Temam `project-incompressible-mg!`:
 *   Forward (`u_pre -> (u_post, p_post)`):
 *     Step A: `div_ch[k] = -(cinv_k / (h * dt)) * sum_axis div_moving_axis(u_pre)` , `p_ch = 0`
 *     Step B: Solve `A * p_post = beta * div_ch` (`lut_mode = 0, helm_alpha = 0, coeff_scale = 1`)
 *     Step C: `u_post = (asum > 1e-6 ? u_pre : 0.5*(vp+vm)) - (dt / h) * (ap*(p_+ - p_c) + am*(p_c - p_-)) / (ap + am)`
 *   Note: `p_post_f` holds `p_post` in `p_ch` and `div_ch` in `div_ch`; `p_pre_f` (optional, needed ONLY for `io_grad_sdf_pool`)
 *   holds pre-projection velocity `u_pre`! */
static inline double cpde_project_incompressible_adjoint_c(
    const uint32_t* p_dir, const uint32_t* p_hdr,
    const float* p_pre_f, const float* p_post_f,
    const uint8_t* mat_pool, const uint8_t* sdf_pool, const float* mat_lut,
    const float* fold_pal, const float* solid_amb, const float* wall_kin, int n_wkin,
    const uint32_t* a_dir, const uint32_t* a_hdr, float* a_src_f, float* a_dst_f,
    int bdim, int n_ch, int wall_mode,
    const int* active_bricks, int n_active,
    int vx_ch, int vy_ch, int vz_ch, int p_ch, int div_ch,
    double cell_h, double dt,
    double* io_grad_sdf_pool
) {
    if (cell_h <= 1.0e-12 || dt <= 1.0e-12 || n_active <= 0) return 0.0;
    const int bd2 = bdim * bdim;
    const float fh = (float)cell_h;
    const float dt_inv_h = (float)(dt / cell_h);
    const float inv_h_dt = (float)(1.0 / (cell_h * dt));

    float apron_lam_stk[CPDE_STACK_CH][CPDE_APRON12_VOX];
    float (*apron_lam)[CPDE_APRON12_VOX] = (n_ch <= CPDE_STACK_CH)
        ? apron_lam_stk
        : (float (*)[CPDE_APRON12_VOX])malloc((size_t)n_ch * CPDE_APRON12_VOX * sizeof(float));
    float apron_u_stk[CPDE_STACK_CH][CPDE_APRON12_VOX];
    float (*apron_u)[CPDE_APRON12_VOX] = (n_ch <= CPDE_STACK_CH)
        ? apron_u_stk
        : (float (*)[CPDE_APRON12_VOX])malloc((size_t)n_ch * CPDE_APRON12_VOX * sizeof(float));
    if (!apron_lam || !apron_u) {
        if (apron_lam && apron_lam != apron_lam_stk) free(apron_lam);
        if (apron_u && apron_u != apron_u_stk) free(apron_u);
        return 0.0;
    }
    uint8_t ap_sol[CPDE_APRON12_VOX];
    uint8_t ap_mat[CPDE_APRON12_VOX];
    float   ap_sdf[CPDE_APRON12_VOX];

    /* 1. Reverse of Step C:
     *    - Mask `lam_u[c] = 0` on solid or pinched (`asum <= 1e-6`) cells
     *    - Gather `-dt * G_proj^T * lam_u` into `a_src_f[p_ch]` (adding onto any incoming `lam_p`),
     *      and accumulate Step-C `dJ / d(sdf)` if `io_grad_sdf_pool != NULL`!
     *    - Zero scratch `a_src_f[div_ch]`! */
    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t psl = p_dir[bi], asl = a_dir[bi];
        if (psl == 0u || (psl & CPDE_FOLD_BIT) != 0u || asl == 0u || (asl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t ppid = psl & CPDE_PAYLOAD30, apid = asl & CPDE_PAYLOAD30;
        int bz = bi / bd2, rem = bi - bz * bd2;
        int by = rem / bdim, bx = rem - by * bdim;

        cpde_load_apron_gen_f32(p_dir, p_hdr, p_post_f, mat_pool, sdf_pool, fold_pal, solid_amb, 0,
                                bdim, n_ch, wall_mode, bx, by, bz, 8, 2,
                                apron_u, ap_sol, ap_mat, ap_sdf);
        cpde_load_apron_lam_f32(p_dir, p_hdr, a_dir, a_src_f, 0, bdim, n_ch, wall_mode,
                                bx, by, bz, 8, 2, 1.0f, apron_lam);

        float* out_ap  = &a_src_f[((size_t)apid * (size_t)n_ch + (size_t)p_ch) * 64u];
        float* out_div = &a_src_f[((size_t)apid * (size_t)n_ch + (size_t)div_ch) * 64u];
        float* out_avx = &a_dst_f[((size_t)apid * (size_t)n_ch + (size_t)vx_ch) * 64u];
        float* out_avy = &a_dst_f[((size_t)apid * (size_t)n_ch + (size_t)vy_ch) * 64u];
        float* out_avz = &a_dst_f[((size_t)apid * (size_t)n_ch + (size_t)vz_ch) * 64u];

        const int vchs[3] = {vx_ch, vy_ch, vz_ch};
        const int adx[3]  = {1, 0, 0};
        const int ady[3]  = {0, 1, 0};
        const int adz[3]  = {0, 0, 1};

        for (int lz = 0; lz < 4; lz++) {
            int sz = lz + 2;
            for (int ly = 0; ly < 4; ly++) {
                int sy = ly + 2;
                for (int lx = 0; lx < 4; lx++) {
                    int sx  = lx + 2;
                    int bit = cpde_local_bit(lx, ly, lz);
                    int ic  = cpde_apron_idx_d(8, sx, sy, sz);
                    out_div[bit] = 0.0f;
                    if (ap_sol[ic]) {
                        out_ap[bit]  = 0.0f;
                        out_avx[bit] = 0.0f; out_avy[bit] = 0.0f; out_avz[bit] = 0.0f;
                        continue;
                    }

                    double gp_acc = (double)apron_lam[p_ch][ic];
                    float  dsdf_c = 0.0f;

                    for (int ax = 0; ax < 3; ax++) {
                        int vch = vchs[ax];
                        int dx = adx[ax], dy = ady[ax], dz = adz[ax];
                        int ip = cpde_apron_idx_d(8, sx + dx, sy + dy, sz + dz);
                        int im = cpde_apron_idx_d(8, sx - dx, sy - dy, sz - dz);

                        /* Check center cell `ic` pass-through for `u_pre -> u_post` */
                        float ap_c = cpde_cut_aperture(0u, ap_sdf[ic], ap_sol[ip], ap_sdf[ip]);
                        float am_c = cpde_cut_aperture(0u, ap_sdf[ic], ap_sol[im], ap_sdf[im]);
                        float asum_c = ap_c + am_c;
                        float lu_c = (asum_c > 1.0e-6f) ? apron_lam[vch][ic] : 0.0f;
                        if (ax == 0) out_avx[bit] = lu_c;
                        else if (ax == 1) out_avy[bit] = lu_c;
                        else out_avz[bit] = lu_c;

                        /* Center `y = ic` contribution of `-dt_inv_h * (ap*(p_+ - p_c) + am*(p_c - p_-)) / asum` to `p[ic]` */
                        if (asum_c > 1.0e-6f) {
                            gp_acc += (double)dt_inv_h * (double)((ap_c - am_c) / asum_c) * (double)lu_c;
                        }
                        /* Neighbor `y = im` (`sx - dx`): its `+` neighbor is `ic`! */
                        if (!ap_sol[im]) {
                            int imm = cpde_apron_idx_d(8, sx - 2 * dx, sy - 2 * dy, sz - 2 * dz);
                            float ap_m = cpde_cut_aperture(0u, ap_sdf[im], 0u, ap_sdf[ic]);
                            float am_m = cpde_cut_aperture(0u, ap_sdf[im], ap_sol[imm], ap_sdf[imm]);
                            float asum_m = ap_m + am_m;
                            if (asum_m > 1.0e-6f) {
                                gp_acc += -(double)dt_inv_h * (double)(ap_m / asum_m) * (double)apron_lam[vch][im];
                            }
                        }
                        /* Neighbor `y = ip` (`sx + dx`): its `-` neighbor is `ic`! */
                        if (!ap_sol[ip]) {
                            int ipp = cpde_apron_idx_d(8, sx + 2 * dx, sy + 2 * dy, sz + 2 * dz);
                            float ap_p = cpde_cut_aperture(0u, ap_sdf[ip], ap_sol[ipp], ap_sdf[ipp]);
                            float am_p = cpde_cut_aperture(0u, ap_sdf[ip], 0u, ap_sdf[ic]);
                            float asum_p = ap_p + am_p;
                            if (asum_p > 1.0e-6f) {
                                gp_acc += (double)dt_inv_h * (double)(am_p / asum_p) * (double)apron_lam[vch][ip];
                            }
                        }

                        /* Optional SDF sensitivity through Step C at `y in {ic, im, ip}` */
                        if (io_grad_sdf_pool) {
                            const int ys[3] = {ic, im, ip};
                            const int ysx[3] = {sx, sx - dx, sx + dx};
                            const int ysy[3] = {sy, sy - dy, sy + dy};
                            const int ysz[3] = {sz, sz - dz, sz + dz};
                            for (int q = 0; q < 3; q++) {
                                int yic = ys[q];
                                if (ap_sol[yic]) continue;
                                float ly = apron_lam[vch][yic];
                                if (ly == 0.0f) continue;
                                int yip = cpde_apron_idx_d(8, ysx[q] + dx, ysy[q] + dy, ysz[q] + dz);
                                int yim = cpde_apron_idx_d(8, ysx[q] - dx, ysy[q] - dy, ysz[q] - dz);
                                float yap = cpde_cut_aperture(0u, ap_sdf[yic], ap_sol[yip], ap_sdf[yip]);
                                float yam = cpde_cut_aperture(0u, ap_sdf[yic], ap_sol[yim], ap_sdf[yim]);
                                float yas = yap + yam;
                                if (yas > 1.0e-6f) {
                                    float dp_p = apron_u[p_ch][yip] - apron_u[p_ch][yic];
                                    float dp_m = apron_u[p_ch][yic] - apron_u[p_ch][yim];
                                    float num  = yap * dp_p + yam * dp_m;
                                    float g    = -ly * dt_inv_h / (yas * yas);
                                    float d_ap = g * (dp_p * yas - num);
                                    float d_am = g * (dp_m * yas - num);
                                    cpde_vjp_ap_target(ap_sol, ap_sdf, yic, yip, ic, d_ap, &dsdf_c);
                                    cpde_vjp_ap_target(ap_sol, ap_sdf, yic, yim, ic, d_am, &dsdf_c);
                                }
                            }
                        }
                    }
                    out_ap[bit] = (float)gp_acc;
                    if (io_grad_sdf_pool && dsdf_c != 0.0f) {
                        io_grad_sdf_pool[(size_t)ppid * 64u + (size_t)bit] += (double)dsdf_c;
                    }
                }
            }
        }
    }

    /* Copy masked `out_avx/y/z` from `a_dst_f` back to `a_src_f` */
    cpde_sync_active_channel_c(a_dir, a_dst_f, a_src_f, n_ch, active_bricks, n_active, vx_ch);
    cpde_sync_active_channel_c(a_dir, a_dst_f, a_src_f, n_ch, active_bricks, n_active, vy_ch);
    cpde_sync_active_channel_c(a_dir, a_dst_f, a_src_f, n_ch, active_bricks, n_active, vz_ch);

    /* 2. Reverse of Step B (`A * p_post = beta * div_ch`):
     *    Solves `A * psi = a_src_f[p_ch]`, writes `beta_k * psi_k` into `a_src_f[div_ch]`, zeroes `a_src_f[p_ch]`,
     *    and accumulates Step-B Poisson `dJ / d(sdf)`! */
    double res = cpde_helmholtz_adjoint_c(
        p_dir, p_hdr, p_post_f, mat_pool, sdf_pool, mat_lut, fold_pal, solid_amb, 0,
        a_dir, a_hdr, a_src_f, a_dst_f, bdim, n_ch, wall_mode,
        active_bricks, n_active, p_ch, div_ch, -1, 0,
        0.0, 1.0, cell_h, NULL, io_grad_sdf_pool, NULL);

    /* 3. Reverse of Step A (`div_ch[k] = -(cinv_k / (h * dt)) * sum_axis div_moving_axis(u_pre)`):
     *    Notice `a_src_f[div_ch]` currently holds `lam_div[k] = beta_k * psi_k`, so `lam_div[k] * cinv_k == psi_k`
     *    (`beta_k * (1 / beta_k) = 1.0`! Even `cinv_k`'s `sdf` derivative cancels `beta_k`'s `sdf` derivative in `beta_k * div_ch[k]`!).
     *    Wait: `cpde_helmholtz_adjoint_c` included `+psi_k * div_ch[k] * d(beta_k)/d(sdf_k)`, and Step A adds
     *    `lam_div[k] * d(div_ch[k])/d(sdf_k)` where `d(cinv_k)/d(sdf_k) * beta_k = -cinv_k * d(beta_k)/d(sdf_k)`,
     *    which cancels the `beta_k` derivative and leaves ONLY the exact face aperture derivatives! */
    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t psl = p_dir[bi], asl = a_dir[bi];
        if (psl == 0u || (psl & CPDE_FOLD_BIT) != 0u || asl == 0u || (asl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t ppid = psl & CPDE_PAYLOAD30, apid = asl & CPDE_PAYLOAD30;
        int bz = bi / bd2, rem = bi - bz * bd2;
        int by = rem / bdim, bx = rem - by * bdim;

        cpde_load_apron_gen_f32(p_dir, p_hdr, p_pre_f ? p_pre_f : p_post_f, mat_pool, sdf_pool, fold_pal, solid_amb, 0,
                                bdim, n_ch, wall_mode, bx, by, bz, 8, 2,
                                apron_u, ap_sol, ap_mat, ap_sdf);
        cpde_load_apron_lam_f32(p_dir, p_hdr, a_dir, a_src_f, 0, bdim, n_ch, wall_mode,
                                bx, by, bz, 8, 2, 1.0f, apron_lam);

        float* io_avx  = &a_dst_f[((size_t)apid * (size_t)n_ch + (size_t)vx_ch) * 64u];
        float* io_avy  = &a_dst_f[((size_t)apid * (size_t)n_ch + (size_t)vy_ch) * 64u];
        float* io_avz  = &a_dst_f[((size_t)apid * (size_t)n_ch + (size_t)vz_ch) * 64u];
        float* out_div = &a_dst_f[((size_t)apid * (size_t)n_ch + (size_t)div_ch) * 64u];

        for (int lz = 0; lz < 4; lz++) {
            int sz = lz + 2;
            int gz = bz * 4 + lz;
            for (int ly = 0; ly < 4; ly++) {
                int sy = ly + 2;
                int gy = by * 4 + ly;
                for (int lx = 0; lx < 4; lx++) {
                    int sx  = lx + 2;
                    int gx  = bx * 4 + lx;
                    int bit = cpde_local_bit(lx, ly, lz);
                    int ic  = cpde_apron_idx_d(8, sx, sy, sz);
                    out_div[bit] = 0.0f;
                    if (ap_sol[ic]) continue;

                    const int vchs[3] = {vx_ch, vy_ch, vz_ch};
                    const int adx[3]  = {1, 0, 0};
                    const int ady[3]  = {0, 1, 0};
                    const int adz[3]  = {0, 0, 1};
                    float du3[3] = {0.0f, 0.0f, 0.0f};
                    float dsdf_a = 0.0f;

                    for (int ax = 0; ax < 3; ax++) {
                        int dx = adx[ax], dy = ady[ax], dz = adz[ax];
                        int ip = cpde_apron_idx_d(8, sx + dx, sy + dy, sz + dz);
                        int im = cpde_apron_idx_d(8, sx - dx, sy - dy, sz - dz);

                        /* `psi_y = lam_div[y] * cinv_y` */
                        float psi_c = apron_lam[div_ch][ic] * cpde_cut_cap_inv(0u, ap_sdf[ic]);
                        float psi_p = ap_sol[ip] ? 0.0f : (apron_lam[div_ch][ip] * cpde_cut_cap_inv(0u, ap_sdf[ip]));
                        float psi_m = ap_sol[im] ? 0.0f : (apron_lam[div_ch][im] * cpde_cut_cap_inv(0u, ap_sdf[im]));

                        float app = cpde_cut_aperture(0u, ap_sdf[ic], ap_sol[ip], ap_sdf[ip]);
                        float apm = cpde_cut_aperture(0u, ap_sdf[ic], ap_sol[im], ap_sdf[im]);

                        /* Transpose of `-(1/(h*dt)) * (app * 0.5*(u_c + u_p) - apm * 0.5*(u_m + u_c))` at `ic`:
                         *   from `y = ic`: `-0.5 * inv_h_dt * (app - apm) * psi_c`
                         *   from `y = ip`: `+0.5 * inv_h_dt * app * psi_p`
                         *   from `y = im`: `-0.5 * inv_h_dt * apm * psi_m`
                         *   == `0.5 * inv_h_dt * (app * (psi_p - psi_c) + apm * (psi_c - psi_m))`! */
                        du3[ax] = 0.5f * inv_h_dt * (app * (psi_p - psi_c) + apm * (psi_c - psi_m));

                        if (io_grad_sdf_pool && p_pre_f) {
                            int vch = vchs[ax];
                            const int ys[3]  = {ic, im, ip};
                            const int ysx[3] = {sx, sx - dx, sx + dx};
                            const int ysy[3] = {sy, sy - dy, sy + dy};
                            const int ysz[3] = {sz, sz - dz, sz + dz};
                            const int ygx[3] = {gx, gx - dx, gx + dx};
                            const int ygy[3] = {gy, gy - dy, gy + dy};
                            const int ygz[3] = {gz, gz - dz, gz + dz};
                            for (int q = 0; q < 3; q++) {
                                int yic = ys[q];
                                if (ap_sol[yic]) continue;
                                float ldiv = apron_lam[div_ch][yic];
                                if (ldiv == 0.0f) continue;
                                int yip = cpde_apron_idx_d(8, ysx[q] + dx, ysy[q] + dy, ysz[q] + dz);
                                int yim = cpde_apron_idx_d(8, ysx[q] - dx, ysy[q] - dy, ysz[q] - dz);
                                float ycinv = cpde_cut_cap_inv(0u, ap_sdf[yic]);
                                float sc    = -ldiv * ycinv * inv_h_dt;
                                float vc = apron_u[vch][yic], vp = apron_u[vch][yip], vm = apron_u[vch][yim];
                                float yap = cpde_cut_aperture(0u, ap_sdf[yic], ap_sol[yip], ap_sdf[yip]);
                                float yam = cpde_cut_aperture(0u, ap_sdf[yic], ap_sol[yim], ap_sdf[yim]);
                                float wvp = (n_wkin > 0 && wall_kin && yap < 0.999999f)
                                    ? cpde_wall_vel_face_apron(wall_kin, n_wkin, ap_sol, ap_mat, 8, ysx[q], ysy[q], ysz[q], yip, ax,  0.5f, ygx[q], ygy[q], ygz[q], fh)
                                    : 0.0f;
                                float wvm = (n_wkin > 0 && wall_kin && yam < 0.999999f)
                                    ? cpde_wall_vel_face_apron(wall_kin, n_wkin, ap_sol, ap_mat, 8, ysx[q], ysy[q], ysz[q], yim, ax, -0.5f, ygx[q], ygy[q], ygz[q], fh)
                                    : 0.0f;
                                float fax = yap * 0.5f * (vc + vp) + (1.0f - yap) * wvp
                                          - (yam * 0.5f * (vm + vc) + (1.0f - yam) * wvm);
                                cpde_vjp_ap_target(ap_sol, ap_sdf, yic, yip, ic,  sc * (0.5f * (vc + vp) - wvp), &dsdf_a);
                                cpde_vjp_ap_target(ap_sol, ap_sdf, yic, yim, ic, -sc * (0.5f * (vm + vc) - wvm), &dsdf_a);
                                cpde_vjp_cap_inv_target(ap_sol, ap_sdf, yic, ic, -ldiv * inv_h_dt * fax, &dsdf_a);
                            }
                        }
                    }

                    io_avx[bit] += du3[0];
                    io_avy[bit] += du3[1];
                    io_avz[bit] += du3[2];
                    if (io_grad_sdf_pool && dsdf_a != 0.0f) {
                        io_grad_sdf_pool[(size_t)ppid * 64u + (size_t)bit] += (double)dsdf_a;
                    }
                }
            }
        }
    }

    cpde_sync_active_channel_c(a_dir, a_dst_f, a_src_f, n_ch, active_bricks, n_active, vx_ch);
    cpde_sync_active_channel_c(a_dir, a_dst_f, a_src_f, n_ch, active_bricks, n_active, vy_ch);
    cpde_sync_active_channel_c(a_dir, a_dst_f, a_src_f, n_ch, active_bricks, n_active, vz_ch);
    cpde_sync_active_channel_c(a_dir, a_dst_f, a_src_f, n_ch, active_bricks, n_active, div_ch);

    if (apron_lam != apron_lam_stk) free(apron_lam);
    if (apron_u != apron_u_stk) free(apron_u);
    return res;
}

/* ----------------------------------------------------------------------------
 * 6. First-Class Differentiable Objective Kernels (`J` + Adjoint Seeding!)
 * ---------------------------------------------------------------------------- */

/* Region L2 Tracking Objective:
 *   `J = 0.5 * weight * dV * sum_{v in box} (vol_weight ? beta_v : 1.0) * (u[ch, v] - target)^2`
 *   Accumulates `dJ / du[ch, v]` into `adj_src_f` AND (when `vol_weight != 0 && io_grad_sdf_pool != NULL`)
 *   accumulates direct geometry term `0.5 * weight * dV * (u - target)^2 * d(beta_v)/d(sdf_v)`! */
static inline double cpde_obj_l2_box_c(
    const uint32_t* p_dir, const uint32_t* p_hdr, const float* p_src_f, const uint8_t* sdf_pool,
    const uint32_t* a_dir, float* a_src_f,
    int solid_mask, int bdim, int n_ch, int ch,
    int x0, int x1, int y0, int y1, int z0, int z1,
    double target_val, double weight, double cell_h, int vol_weight,
    double* io_grad_sdf_pool
) {
    if (ch < 0 || ch >= n_ch) return 0.0;
    const int gvox = bdim * 4;
    const bool is_sch = cpde_bits_has_ch(solid_mask, ch);
    const double dv = (vol_weight >= 0) ? (cell_h * cell_h * cell_h) : 1.0;
    const bool use_beta = (vol_weight > 0) && !is_sch;
    int xa = (x0 < 0) ? 0 : x0, xb = (x1 >= gvox) ? (gvox - 1) : x1;
    int ya = (y0 < 0) ? 0 : y0, yb = (y1 >= gvox) ? (gvox - 1) : y1;
    int za = (z0 < 0) ? 0 : z0, zb = (z1 >= gvox) ? (gvox - 1) : z1;
    double j_sum = 0.0;

    for (int vz = za; vz <= zb; vz++) {
        for (int vy = ya; vy <= yb; vy++) {
            for (int vx = xa; vx <= xb; vx++) {
                int bi = ((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2);
                uint32_t psl = p_dir[bi];
                if (psl == 0u || (psl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t ppid = psl & CPDE_PAYLOAD30;
                int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                bool is_sol = cpde_hdr_bit(&p_hdr[(size_t)ppid * 8u], 2, bit);
                if (!is_sch && is_sol) continue;

                uint8_t sq = sdf_pool ? sdf_pool[(size_t)ppid * 64u + (size_t)bit] : 0u;
                float d_vox = cpde_decode_sdf_vox(sq, is_sol ? 1u : 0u);
                double beta = use_beta ? (double)cpde_cut_vol(0u, d_vox) : 1.0;
                double u = (double)p_src_f[((size_t)ppid * (size_t)n_ch + (size_t)ch) * 64u + (size_t)bit];
                double diff = u - target_val;
                double w_eff = weight * dv * beta;
                j_sum += 0.5 * w_eff * diff * diff;

                uint32_t asl = a_dir[bi];
                if (asl != 0u && (asl & CPDE_FOLD_BIT) == 0u) {
                    uint32_t apid = asl & CPDE_PAYLOAD30;
                    a_src_f[((size_t)apid * (size_t)n_ch + (size_t)ch) * 64u + (size_t)bit] += (float)(w_eff * diff);
                }
                if (use_beta && io_grad_sdf_pool) {
                    double db = (double)cpde_d_cut_vol(0u, d_vox);
                    if (db != 0.0) {
                        io_grad_sdf_pool[(size_t)ppid * 64u + (size_t)bit] += 0.5 * weight * dv * diff * diff * db;
                    }
                }
            }
        }
    }
    return j_sum;
}

/* Full-Grid Reference Field L2 Tracking Objective:
 *   `J = 0.5 * weight * dV * sum_v (vol_weight ? beta_v : 1.0) * (u[ch, v] - u_ref[ch, v])^2` */
static inline double cpde_obj_l2_grid_c(
    const uint32_t* p_dir, const uint32_t* p_hdr, const float* p_src_f, const uint8_t* sdf_pool,
    const uint32_t* r_dir, const float* r_src_f,
    const uint32_t* a_dir, float* a_src_f,
    int solid_mask, int nb, int n_ch, int ch,
    double weight, double cell_h, int vol_weight,
    double* io_grad_sdf_pool
) {
    if (ch < 0 || ch >= n_ch) return 0.0;
    const bool is_sch = cpde_bits_has_ch(solid_mask, ch);
    const double dv = (vol_weight >= 0) ? (cell_h * cell_h * cell_h) : 1.0;
    const bool use_beta = (vol_weight > 0) && !is_sch;
    double j_sum = 0.0;

    for (int bi = 0; bi < nb; bi++) {
        uint32_t psl = p_dir[bi], rsl = r_dir ? r_dir[bi] : 0u;
        bool p_unf = (psl != 0u && (psl & CPDE_FOLD_BIT) == 0u);
        bool r_unf = (rsl != 0u && (rsl & CPDE_FOLD_BIT) == 0u);
        if (!p_unf && !r_unf) continue;
        uint32_t ppid = p_unf ? (psl & CPDE_PAYLOAD30) : 0u;
        uint32_t rpid = r_unf ? (rsl & CPDE_PAYLOAD30) : 0u;
        uint32_t asl  = a_dir[bi];
        uint32_t apid = (asl != 0u && (asl & CPDE_FOLD_BIT) == 0u) ? (asl & CPDE_PAYLOAD30) : 0u;

        for (int bit = 0; bit < 64; bit++) {
            bool is_sol = p_unf ? cpde_hdr_bit(&p_hdr[(size_t)ppid * 8u], 2, bit) : false;
            if (!is_sch && is_sol) continue;
            uint8_t sq = (p_unf && sdf_pool) ? sdf_pool[(size_t)ppid * 64u + (size_t)bit] : 0u;
            float d_vox = cpde_decode_sdf_vox(sq, is_sol ? 1u : 0u);
            double beta = use_beta ? (double)cpde_cut_vol(0u, d_vox) : 1.0;
            double u  = p_unf ? (double)p_src_f[((size_t)ppid * (size_t)n_ch + (size_t)ch) * 64u + (size_t)bit] : 0.0;
            double ur = r_unf ? (double)r_src_f[((size_t)rpid * (size_t)n_ch + (size_t)ch) * 64u + (size_t)bit] : 0.0;
            double diff = u - ur;
            double w_eff = weight * dv * beta;
            j_sum += 0.5 * w_eff * diff * diff;
            if (apid != 0u) {
                a_src_f[((size_t)apid * (size_t)n_ch + (size_t)ch) * 64u + (size_t)bit] += (float)(w_eff * diff);
            }
            if (p_unf && use_beta && io_grad_sdf_pool) {
                double db = (double)cpde_d_cut_vol(0u, d_vox);
                if (db != 0.0) {
                    io_grad_sdf_pool[(size_t)ppid * 64u + (size_t)bit] += 0.5 * weight * dv * diff * diff * db;
                }
            }
        }
    }
    return j_sum;
}

/* Linear Integral / Flux Objective:
 *   `J = weight * dV * sum_{v in box} (vol_weight ? beta_v : 1.0) * u[ch, v]` */
static inline double cpde_obj_linear_box_c(
    const uint32_t* p_dir, const uint32_t* p_hdr, const float* p_src_f, const uint8_t* sdf_pool,
    const uint32_t* a_dir, float* a_src_f,
    int solid_mask, int bdim, int n_ch, int ch,
    int x0, int x1, int y0, int y1, int z0, int z1,
    double weight, double cell_h, int vol_weight,
    double* io_grad_sdf_pool
) {
    if (ch < 0 || ch >= n_ch) return 0.0;
    const int gvox = bdim * 4;
    const bool is_sch = cpde_bits_has_ch(solid_mask, ch);
    const double dv = (vol_weight >= 0) ? (cell_h * cell_h * cell_h) : 1.0;
    const bool use_beta = (vol_weight > 0) && !is_sch;
    int xa = (x0 < 0) ? 0 : x0, xb = (x1 >= gvox) ? (gvox - 1) : x1;
    int ya = (y0 < 0) ? 0 : y0, yb = (y1 >= gvox) ? (gvox - 1) : y1;
    int za = (z0 < 0) ? 0 : z0, zb = (z1 >= gvox) ? (gvox - 1) : z1;
    double j_sum = 0.0;

    for (int vz = za; vz <= zb; vz++) {
        for (int vy = ya; vy <= yb; vy++) {
            for (int vx = xa; vx <= xb; vx++) {
                int bi = ((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2);
                uint32_t psl = p_dir[bi];
                if (psl == 0u || (psl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t ppid = psl & CPDE_PAYLOAD30;
                int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                bool is_sol = cpde_hdr_bit(&p_hdr[(size_t)ppid * 8u], 2, bit);
                if (!is_sch && is_sol) continue;

                uint8_t sq = sdf_pool ? sdf_pool[(size_t)ppid * 64u + (size_t)bit] : 0u;
                float d_vox = cpde_decode_sdf_vox(sq, is_sol ? 1u : 0u);
                double beta = use_beta ? (double)cpde_cut_vol(0u, d_vox) : 1.0;
                double u = (double)p_src_f[((size_t)ppid * (size_t)n_ch + (size_t)ch) * 64u + (size_t)bit];
                double w_eff = weight * dv * beta;
                j_sum += w_eff * u;

                uint32_t asl = a_dir[bi];
                if (asl != 0u && (asl & CPDE_FOLD_BIT) == 0u) {
                    uint32_t apid = asl & CPDE_PAYLOAD30;
                    a_src_f[((size_t)apid * (size_t)n_ch + (size_t)ch) * 64u + (size_t)bit] += (float)w_eff;
                }
                if (use_beta && io_grad_sdf_pool) {
                    double db = (double)cpde_d_cut_vol(0u, d_vox);
                    if (db != 0.0) {
                        io_grad_sdf_pool[(size_t)ppid * 64u + (size_t)bit] += weight * dv * u * db;
                    }
                }
            }
        }
    }
    return j_sum;
}

/* Smooth Kreisselmeier-Steinhauser (`KS` / Log-Sum-Exp) Peak Objective:
 *   `J = weight * (u_max + (1 / sharpness) * log(sum_{v in box} exp(sharpness * (u[ch, v] - u_max))))`
 *   Differentiably approximates `weight * max_{v in box} u[ch, v]` (for `sharpness > 0`) or `min` (`sharpness < 0`)! */
static inline double cpde_obj_softmax_box_c(
    const uint32_t* p_dir, const uint32_t* p_hdr, const float* p_src_f,
    const uint32_t* a_dir, float* a_src_f,
    int solid_mask, int bdim, int n_ch, int ch,
    int x0, int x1, int y0, int y1, int z0, int z1,
    double sharpness, double weight
) {
    if (ch < 0 || ch >= n_ch || fabs(sharpness) <= 1.0e-12) return 0.0;
    const int gvox = bdim * 4;
    const bool is_sch = cpde_bits_has_ch(solid_mask, ch);
    int xa = (x0 < 0) ? 0 : x0, xb = (x1 >= gvox) ? (gvox - 1) : x1;
    int ya = (y0 < 0) ? 0 : y0, yb = (y1 >= gvox) ? (gvox - 1) : y1;
    int za = (z0 < 0) ? 0 : z0, zb = (z1 >= gvox) ? (gvox - 1) : z1;

    double max_su = -1.0e300;
    bool any = false;
    for (int vz = za; vz <= zb; vz++) {
        for (int vy = ya; vy <= yb; vy++) {
            for (int vx = xa; vx <= xb; vx++) {
                int bi = ((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2);
                uint32_t psl = p_dir[bi];
                if (psl == 0u || (psl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t ppid = psl & CPDE_PAYLOAD30;
                int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                if (!is_sch && cpde_hdr_bit(&p_hdr[(size_t)ppid * 8u], 2, bit)) continue;
                double su = sharpness * (double)p_src_f[((size_t)ppid * (size_t)n_ch + (size_t)ch) * 64u + (size_t)bit];
                if (!any || su > max_su) { max_su = su; any = true; }
            }
        }
    }
    if (!any) return 0.0;

    double sum_exp = 0.0;
    for (int vz = za; vz <= zb; vz++) {
        for (int vy = ya; vy <= yb; vy++) {
            for (int vx = xa; vx <= xb; vx++) {
                int bi = ((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2);
                uint32_t psl = p_dir[bi];
                if (psl == 0u || (psl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t ppid = psl & CPDE_PAYLOAD30;
                int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                if (!is_sch && cpde_hdr_bit(&p_hdr[(size_t)ppid * 8u], 2, bit)) continue;
                double su = sharpness * (double)p_src_f[((size_t)ppid * (size_t)n_ch + (size_t)ch) * 64u + (size_t)bit];
                sum_exp += exp(su - max_su);
            }
        }
    }
    if (sum_exp <= 0.0) return 0.0;

    for (int vz = za; vz <= zb; vz++) {
        for (int vy = ya; vy <= yb; vy++) {
            for (int vx = xa; vx <= xb; vx++) {
                int bi = ((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2);
                uint32_t psl = p_dir[bi], asl = a_dir[bi];
                if (psl == 0u || (psl & CPDE_FOLD_BIT) != 0u || asl == 0u || (asl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t ppid = psl & CPDE_PAYLOAD30, apid = asl & CPDE_PAYLOAD30;
                int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                if (!is_sch && cpde_hdr_bit(&p_hdr[(size_t)ppid * 8u], 2, bit)) continue;
                double su = sharpness * (double)p_src_f[((size_t)ppid * (size_t)n_ch + (size_t)ch) * 64u + (size_t)bit];
                double prob = exp(su - max_su) / sum_exp;
                a_src_f[((size_t)apid * (size_t)n_ch + (size_t)ch) * 64u + (size_t)bit] += (float)(weight * prob);
            }
        }
    }
    return weight * ((max_su + log(sum_exp)) / sharpness);
}

/* Differentiable 3D Cut-Cell Rigid-Body Wall Pressure Force Functional `J = weight * F_{axis}` (`axis in {0,1,2}`):
 *   Matches `cpde_integrate_wall_wrench_ex` identically AND seeds exact `dJ / dp` (or `dJ / drho`, `dJ / dT`
 *   when `temp_ch >= 0 && r_gas > 0`) PLUS direct nozzle/airfoil shape sensitivity `dJ / d(sdf)`! */
static inline double cpde_obj_wall_force_axis_c(
    const uint32_t* p_dir, const uint32_t* p_hdr, const float* p_src_f, const uint8_t* sdf_pool,
    const uint32_t* a_dir, float* a_src_f,
    int bdim, int n_ch, int wall_mode,
    int p_or_rho_ch, int temp_ch, double r_gas, double cell_h,
    int x0, int x1, int y0, int y1, int z0, int z1,
    int axis, double weight,
    double* io_grad_sdf_pool
) {
    if (p_or_rho_ch < 0 || p_or_rho_ch >= n_ch || axis < 0 || axis > 2) return 0.0;
    const int gvox = bdim * 4;
    const double area = cell_h * cell_h;
    const int dx6[6] = {1, -1, 0, 0, 0, 0};
    const int dy6[6] = {0, 0, 1, -1, 0, 0};
    const int dz6[6] = {0, 0, 0, 0, 1, -1};
    const int d_pos = axis * 2, d_neg = axis * 2 + 1;
    int xa = (x0 < 0) ? 0 : x0, xb = (x1 >= gvox) ? (gvox - 1) : x1;
    int ya = (y0 < 0) ? 0 : y0, yb = (y1 >= gvox) ? (gvox - 1) : y1;
    int za = (z0 < 0) ? 0 : z0, zb = (z1 >= gvox) ? (gvox - 1) : z1;
    double j_sum = 0.0;

    for (int vz = za; vz <= zb; vz++) {
        for (int vy = ya; vy <= yb; vy++) {
            for (int vx = xa; vx <= xb; vx++) {
                int bi = ((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2);
                uint32_t psl = p_dir[bi];
                if (psl == 0u || (psl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t ppid = psl & CPDE_PAYLOAD30;
                int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                if (cpde_hdr_bit(&p_hdr[(size_t)ppid * 8u], 2, bit)) continue;

                float v0 = p_src_f[((size_t)ppid * (size_t)n_ch + (size_t)p_or_rho_ch) * 64u + (size_t)bit];
                float tk = (temp_ch >= 0 && temp_ch < n_ch)
                    ? p_src_f[((size_t)ppid * (size_t)n_ch + (size_t)temp_ch) * 64u + (size_t)bit]
                    : 0.0f;
                double p_val = (temp_ch >= 0 && r_gas > 0.0) ? ((double)v0 * r_gas * (double)tk) : (double)v0;
                uint8_t sq = sdf_pool ? sdf_pool[(size_t)ppid * 64u + (size_t)bit] : 0u;
                float d_me = cpde_decode_sdf_vox(sq, 0u);

                double dp_acc = 0.0;
                for (int s = 0; s < 2; s++) {
                    int d   = (s == 0) ? d_pos : d_neg;
                    double sgn = (s == 0) ? 1.0 : -1.0;
                    int swx = vx + dx6[d], swy = vy + dy6[d], swz = vz + dz6[d];
                    if (swx < xa || swx > xb || swy < ya || swy > yb || swz < za || swz > zb) continue;
                    uint8_t n_sol = 0u;
                    float   n_dv  = 1.0f;
                    cpde_voxel_sol_sdf_global(p_dir, p_hdr, sdf_pool, bdim, wall_mode, swx, swy, swz, &n_sol, &n_dv);
                    double ap = (double)cpde_cut_aperture(0u, d_me, n_sol, n_dv);
                    double blocked = 1.0 - ap;
                    if (blocked > 1.0e-7) {
                        j_sum  += weight * p_val * area * blocked * sgn;
                        dp_acc += weight * area * blocked * sgn;
                    }
                    if (io_grad_sdf_pool && fabs(p_val) > 1.0e-12) {
                        float da, db;
                        cpde_d_cut_ap_ab(0u, d_me, n_sol, n_dv, &da, &db);
                        double d_ap = -weight * p_val * area * sgn;
                        if (da != 0.0f) io_grad_sdf_pool[(size_t)ppid * 64u + (size_t)bit] += d_ap * (double)da;
                        if (db != 0.0f && swx >= 0 && swx < gvox && swy >= 0 && swy < gvox && swz >= 0 && swz < gvox) {
                            int nbi = ((swz >> 2) * bdim + (swy >> 2)) * bdim + (swx >> 2);
                            uint32_t npsl = p_dir[nbi];
                            if (npsl != 0u && (npsl & CPDE_FOLD_BIT) == 0u) {
                                int nbit = cpde_local_bit(swx & 3, swy & 3, swz & 3);
                                io_grad_sdf_pool[(size_t)(npsl & CPDE_PAYLOAD30) * 64u + (size_t)nbit] += d_ap * (double)db;
                            }
                        }
                    }
                }

                if (fabs(dp_acc) > 0.0) {
                    uint32_t asl = a_dir[bi];
                    if (asl != 0u && (asl & CPDE_FOLD_BIT) == 0u) {
                        uint32_t apid = asl & CPDE_PAYLOAD30;
                        if (temp_ch >= 0 && r_gas > 0.0) {
                            a_src_f[((size_t)apid * (size_t)n_ch + (size_t)p_or_rho_ch) * 64u + (size_t)bit] += (float)(dp_acc * r_gas * (double)tk);
                            a_src_f[((size_t)apid * (size_t)n_ch + (size_t)temp_ch)     * 64u + (size_t)bit] += (float)(dp_acc * r_gas * (double)v0);
                        } else {
                            a_src_f[((size_t)apid * (size_t)n_ch + (size_t)p_or_rho_ch) * 64u + (size_t)bit] += (float)dp_acc;
                        }
                    }
                }
            }
        }
    }
    return j_sum;
}

#endif /* CARP_PDE_ADJOINT_RUNTIME_H */
