#ifndef CARP_PDE_WGPU_ASYNC_H
#define CARP_PDE_WGPU_ASYNC_H

/* ============================================================================
 * carp-pde / pde_wgpu_async.h
 * Single-Command-Encoder & Non-Blocking Async `MapRead` WebGPU Runtime:
 *   - Supports `:euler` (1-stage), `:rk2` (2-stage SSP-RK2), & `:rk3` (3-stage SSP-RK3)
 *   - Supports `:f32` & 50%-VRAM `:storage :f16` (`pack2x16float`)
 *   - Coalesces dirty `RingPool` slots into strictly contiguous `wgpuQueueWriteBuffer` spans
 *   - Encodes multi-substep bursts + channel-agnostic compact active-brick DMA gather
 *     into any external `WGPUCommandEncoder` (`1` `wgpuQueueSubmit` per frame!)
 *   - Non-blocking `wgpuBufferMapAsync` (`0` `emscripten_sleep` stalls on Dawn & Browser!)
 * ============================================================================ */

#ifndef WGPU_HELPERS_H
#include "wgpu_helpers.h"
#endif
#include "../carp-slab/carp_interop.h"
#include "../carp-blas/blas_bits.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct CpdeAsyncStage {
    WGPUBuffer   buf;
    uint64_t     cap_bytes;
    uint64_t     copy_bytes;
    uint64_t     off_aux;
    uint64_t     off_fields;
    uint32_t     max_active;
    int          pending_kick;
    volatile int in_flight;
    volatile int map_done;
    volatile int map_ok;
    int          epoch;
    int          na;
    float        aux_f0;
    float        aux_f1;
    int*         act_bi;
    int*         act_pid;
} CpdeAsyncStage;

typedef struct CpdeGatherPipeline {
    WGPUBindGroupLayout bgl;
    WGPUPipelineLayout  pl;
    WGPUComputePipeline pipe;
} CpdeGatherPipeline;

typedef struct CpdeAsyncSession {
    WGPUComputePipeline p_main;      /* Non-owning (shared across N sessions!) */
    WGPUComputePipeline p_copy;      /* Non-owning (required only when rk_stages == 3) */
    uint32_t            bdim;
    uint32_t            ndir;
    uint32_t            pcap;
    uint32_t            n_ch;
    uint32_t            max_params;
    uint32_t            cfg_floats;
    uint32_t            nav_words;
    uint32_t            rk_stages;
    uint32_t            is_f16;
    uint32_t            words_per_vox;
    uint32_t            stride_u32;
    uint32_t            field_words;
    uint32_t            max_active;
    uint32_t            bmap_words;
    int                 readback_fields;

    WGPUBuffer          b_cfg[3];
    WGPUBuffer          b_nav;
    WGPUBuffer          b_pa;
    WGPUBuffer          b_pb;
    WGPUBuffer          b_pc;
    WGPUBuffer          b_meta;
    WGPUBuffer          b_gather_uni;
    WGPUBuffer          b_compact;

    WGPUBindGroup       bg_ab;       /* Euler A->B or RK2 Stage 0 A->B */
    WGPUBindGroup       bg_ba;       /* Euler B->A or RK2 Stage 1 B->A */
    WGPUBindGroup       cbg_ac;      /* RK3 Copy A->C */
    WGPUBindGroup       bg_s0_ab;    /* RK3 Stage 0 A->B */
    WGPUBindGroup       bg_s1_bc;    /* RK3 Stage 1 B->C */
    WGPUBindGroup       bg_s2_ca;    /* RK3 Stage 2 C->A */
    WGPUBindGroup       bg_gather_a;
    WGPUBindGroup       bg_gather_b;

    CpdeAsyncStage      stg;
    int                 gpu_ping;
    int                 epoch;
    int                 ever_uploaded;
    int                 queued_steps;
    int                 queued_na;
    int*                queued_act;
    int*                queued_pid;
    uint32_t*           cpu_dirty_bmap;
    uint32_t*           nav_scratch;
    float*              cfg_scratch[3];
} CpdeAsyncSession;

static const char* k_cpde_compact_gather_wgsl =
CBLAS_WGSL_FOLD_CONSTS
"struct GatherCfg { n_active: u32, act_off: u32, words_per_vox: u32, pad0: u32 };\n"
"@group(0) @binding(0) var<uniform> gcfg: GatherCfg;\n"
"@group(0) @binding(1) var<storage, read> cpde_nav: array<u32>;\n"
"@group(0) @binding(2) var<storage, read> pde_words: array<u32>;\n"
"@group(0) @binding(3) var<storage, read_write> compact_words: array<u32>;\n"
"@compute @workgroup_size(4, 4, 4)\n"
"fn cs_cpde_gather(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {\n"
"    if (wid.x >= gcfg.n_active) { return; }\n"
"    let tid = (lid.z << 4u) | (lid.y << 2u) | lid.x;\n"
"    let sl  = cpde_nav[cpde_nav[gcfg.act_off + wid.x]];\n"
"    let wpt = gcfg.words_per_vox;\n"
"    let stride = wpt * 64u;\n"
"    let dst = wid.x * stride + tid;\n"
"    if (sl != 0u && (sl & CBLAS_FOLD_BIT) == 0u) {\n"
"        let src = (sl & CBLAS_PAYLOAD30) * stride + tid;\n"
"        for (var k: u32 = 0u; k < wpt; k = k + 1u) {\n"
"            compact_words[dst + k * 64u] = pde_words[src + k * 64u];\n"
"        }\n"
"    } else {\n"
"        for (var k: u32 = 0u; k < wpt; k = k + 1u) {\n"
"            compact_words[dst + k * 64u] = 0u;\n"
"        }\n"
"    }\n"
"}\n";

/* ============================================================================
 * Low-Level Buffer, Pipeline, Bitcast & Non-Blocking `MapRead` Stage Helpers
 * ============================================================================ */

static void cpde_on_map_cb(WGPUMapAsyncStatus status, WGPUStringView message, void* userdata1, void* userdata2) {
    (void)message;
    (void)userdata2;
    CpdeAsyncStage* stg = (CpdeAsyncStage*)userdata1;
    if (!stg) return;
    stg->map_ok   = (status == WGPUMapAsyncStatus_Success) ? 1 : 0;
    stg->map_done = 1;
}

static inline WGPUBuffer cpde_make_buf(WGPUDevice dev, uint64_t bytes, WGPUBufferUsage usage) {
    uint64_t sz = (bytes < 16ull) ? 16ull : ((bytes + 3ull) & ~3ull);
    WGPUBufferDescriptor bd = { .size = sz, .usage = usage, .mappedAtCreation = false };
    return wgpuDeviceCreateBuffer(dev, &bd);
}

static inline WGPUComputePipeline cpde_compile_pipe(
    WGPUDevice dev, WGPUPipelineLayout layout, const char* wgsl, const char* entry
) {
    WGPUShaderSourceWGSL src = {
        .chain = { .sType = WGPUSType_ShaderSourceWGSL },
        .code  = { .data = wgsl, .length = strlen(wgsl) },
    };
    WGPUShaderModuleDescriptor smd = { .nextInChain = (WGPUChainedStruct*)&src };
    WGPUShaderModule sm = wgpuDeviceCreateShaderModule(dev, &smd);
    if (!sm) return NULL;
    WGPUComputePipelineDescriptor cpd = {
        .layout  = layout,
        .compute = {
            .module     = sm,
            .entryPoint = { .data = entry, .length = strlen(entry) },
        },
    };
    WGPUComputePipeline p = wgpuDeviceCreateComputePipeline(dev, &cpd);
    wgpuShaderModuleRelease(sm);
    return p;
}

static inline WGPUBindGroup cpde_bg5(
    WGPUContext* ctx, WGPUComputePipeline pipe,
    WGPUBuffer b0, WGPUBuffer b1, WGPUBuffer b2, WGPUBuffer b3, WGPUBuffer b4
) {
    WGPUBuffer bufs[5] = { b0, b1, b2, b3, b4 };
    return wgpu_create_bind_group(ctx, pipe, bufs, 5);
}

static inline int cpde_bitcast_f2i(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(uint32_t));
    return (int)u;
}

static inline float cpde_bitcast_i2f(int32_t i) {
    float f = 0.0f;
    memcpy(&f, &i, sizeof(float));
    return f;
}

static inline void cpde_async_poll(WGPUContext* ctx) {
#ifndef __EMSCRIPTEN__
    if (ctx && ctx->instance) wgpuInstanceProcessEvents(ctx->instance);
#else
    (void)ctx;
#endif
}

static inline int cpde_async_ready(const CpdeAsyncStage* stg) {
    return (stg && stg->in_flight && stg->map_done) ? 1 : 0;
}

static int cpde_async_stage_init(CpdeAsyncStage* stg, WGPUDevice dev, uint64_t cap_bytes, uint32_t max_active) {
    if (!stg || !dev || max_active == 0u) return 0;
    memset(stg, 0, sizeof(*stg));
    stg->cap_bytes  = (cap_bytes < 16ull) ? 16ull : cap_bytes;
    stg->max_active = max_active;
    stg->buf        = cpde_make_buf(dev, stg->cap_bytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    stg->act_bi     = (int*)calloc((size_t)max_active, sizeof(int));
    stg->act_pid    = (int*)calloc((size_t)max_active, sizeof(int));
    if (!stg->buf || !stg->act_bi || !stg->act_pid) {
        if (stg->buf) wgpuBufferRelease(stg->buf);
        free(stg->act_bi);
        free(stg->act_pid);
        memset(stg, 0, sizeof(*stg));
        return 0;
    }
    return 1;
}

static void cpde_async_stage_destroy(WGPUContext* ctx, CpdeAsyncStage* stg) {
    if (!stg) return;
    if (stg->buf) {
#ifndef __EMSCRIPTEN__
        if (ctx && ctx->instance) {
            while (stg->in_flight && !stg->map_done) {
                wgpuInstanceProcessEvents(ctx->instance);
            }
        }
#else
        (void)ctx;
#endif
        if (stg->in_flight && stg->map_done && stg->map_ok) {
            wgpuBufferUnmap(stg->buf);
        }
        wgpuBufferRelease(stg->buf);
    }
    free(stg->act_bi);
    free(stg->act_pid);
    memset(stg, 0, sizeof(*stg));
}

static inline void cpde_async_kick(CpdeAsyncStage* stg) {
    if (!stg || !stg->pending_kick || stg->in_flight || !stg->buf || stg->copy_bytes == 0ull) return;
    stg->pending_kick = 0;
    stg->map_done     = 0;
    stg->map_ok       = 0;
    stg->in_flight    = 1;
    WGPUBufferMapCallbackInfo cb = {
        .mode      = WGPUCallbackMode_AllowSpontaneous,
        .callback  = cpde_on_map_cb,
        .userdata1 = stg,
    };
    wgpuBufferMapAsync(stg->buf, WGPUMapMode_Read, 0ull, stg->copy_bytes, cb);
}

static inline const uint8_t* cpde_async_begin_harvest(CpdeAsyncStage* stg, int expected_epoch) {
    if (!stg || !stg->in_flight || !stg->map_done) return NULL;
    if (!stg->map_ok || stg->epoch != expected_epoch || stg->na <= 0) {
        if (stg->map_ok) wgpuBufferUnmap(stg->buf);
        stg->in_flight = stg->map_done = stg->map_ok = 0;
        return NULL;
    }
    const uint8_t* raw = (const uint8_t*)wgpuBufferGetConstMappedRange(stg->buf, 0ull, stg->copy_bytes);
    if (!raw) {
        wgpuBufferUnmap(stg->buf);
        stg->in_flight = stg->map_done = stg->map_ok = 0;
        return NULL;
    }
    return raw;
}

static inline void cpde_async_end_harvest(CpdeAsyncStage* stg) {
    if (!stg || !stg->buf) return;
    wgpuBufferUnmap(stg->buf);
    stg->in_flight = stg->map_done = stg->map_ok = 0;
}

/* ============================================================================
 * Shared Compact Active-Brick DMA Gather Pipeline (`:f32` & `:f16`, `1..8` ch)
 * ============================================================================ */

static int cpde_gather_pipeline_init(CpdeGatherPipeline* gp, WGPUDevice dev) {
    if (!gp || !dev) return 0;
    memset(gp, 0, sizeof(*gp));
    WGPUBindGroupLayoutEntry e[4];
    memset(e, 0, sizeof(e));
    e[0] = (WGPUBindGroupLayoutEntry){ .binding = 0, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Uniform, .minBindingSize = 16 } };
    e[1] = (WGPUBindGroupLayoutEntry){ .binding = 1, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
    e[2] = (WGPUBindGroupLayoutEntry){ .binding = 2, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
    e[3] = (WGPUBindGroupLayoutEntry){ .binding = 3, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
    WGPUBindGroupLayoutDescriptor bgld = { .entryCount = 4, .entries = e };
    gp->bgl = wgpuDeviceCreateBindGroupLayout(dev, &bgld);
    if (!gp->bgl) return 0;
    WGPUPipelineLayoutDescriptor pld = { .bindGroupLayoutCount = 1, .bindGroupLayouts = &gp->bgl };
    gp->pl = wgpuDeviceCreatePipelineLayout(dev, &pld);
    if (!gp->pl) {
        wgpuBindGroupLayoutRelease(gp->bgl);
        memset(gp, 0, sizeof(*gp));
        return 0;
    }
    gp->pipe = cpde_compile_pipe(dev, gp->pl, k_cpde_compact_gather_wgsl, "cs_cpde_gather");
    if (!gp->pipe) {
        wgpuPipelineLayoutRelease(gp->pl);
        wgpuBindGroupLayoutRelease(gp->bgl);
        memset(gp, 0, sizeof(*gp));
        return 0;
    }
    return 1;
}

static void cpde_gather_pipeline_destroy(CpdeGatherPipeline* gp) {
    if (!gp) return;
    if (gp->pipe) wgpuComputePipelineRelease(gp->pipe);
    if (gp->pl)   wgpuPipelineLayoutRelease(gp->pl);
    if (gp->bgl)  wgpuBindGroupLayoutRelease(gp->bgl);
    memset(gp, 0, sizeof(*gp));
}

/* ============================================================================
 * Fast C99 `cpde_nav` / `cpde_cfg` Packing & Contiguous Dirty-Slot Coalescing
 * ============================================================================ */

static inline uint32_t cpde_pack_nav(
    uint32_t* out_nav,
    const uint32_t* dir, uint32_t ndir,
    const uint32_t* hdr, uint32_t pcap,
    const uint8_t* mat_pool,
    const int* act_bi, uint32_t na
) {
    uint32_t nhdr   = pcap * 8u;
    uint32_t nmat_w = pcap * 16u;
    memcpy(out_nav, dir, (size_t)ndir * sizeof(uint32_t));
    memcpy(out_nav + ndir, hdr, (size_t)nhdr * sizeof(uint32_t));
    memcpy(out_nav + ndir + nhdr, mat_pool, (size_t)nmat_w * sizeof(uint32_t));
    uint32_t aoff = ndir + nhdr + nmat_w;
    for (uint32_t k = 0u; k < na; k++) {
        out_nav[aoff + k] = (uint32_t)act_bi[k];
    }
    return aoff + na;
}

static inline uint32_t cpde_pack_cfg(
    float* cfg, int bdim, int wall_mode, double cell_h, double dt_sub,
    double wake_eps, int na, int pcap, float rk_blend,
    const double* params, int n_params,
    const float* mat_lut, const float* fold_pal, const float* solid_amb,
    double fold_eps, int solid_ch_mask
) {
    uint32_t loff = 8u + (uint32_t)(n_params > 0 ? n_params : 0);
    uint32_t ntot = loff + 1552u;
    memset(cfg, 0, (size_t)ntot * sizeof(float));
    cfg[0] = (float)bdim;
    cfg[1] = (float)wall_mode;
    cfg[2] = (float)cell_h;
    cfg[3] = (float)dt_sub;
    cfg[4] = (float)wake_eps;
    cfg[5] = (float)na;
    cfg[6] = (float)pcap;
    cfg[7] = rk_blend;
    for (int p = 0; p < n_params; p++) cfg[8 + p] = (float)params[p];
    if (mat_lut)   memcpy(cfg + loff,         mat_lut,   1024u * sizeof(float));
    if (fold_pal)  memcpy(cfg + loff + 1024u, fold_pal,  512u  * sizeof(float));
    if (solid_amb) memcpy(cfg + loff + 1536u, solid_amb, 8u    * sizeof(float));
    cfg[loff + 1544u] = (float)fold_eps;
    cfg[loff + 1545u] = (float)solid_ch_mask;
    if (mat_lut) {
        cfg[loff + 1546u] = mat_lut[1024];
        cfg[loff + 1547u] = mat_lut[1025];
        cfg[loff + 1548u] = mat_lut[1026];
    }
    return ntot;
}

static inline void cpde_mark_slot(uint32_t* bmap, uint32_t pcap, int pid) {
    if (bmap && pid > 0 && (uint32_t)pid < pcap) {
        bmap[(uint32_t)pid >> 5u] |= (1u << ((uint32_t)pid & 31u));
    }
}

static inline void cpde_mark_all_unfolded(const uint32_t* dir, uint32_t ndir, uint32_t pcap, uint32_t* bmap) {
    for (uint32_t bi = 0u; bi < ndir; bi++) {
        uint32_t sl = dir[bi];
        if (sl != 0u && (sl & CBLAS_FOLD_BIT) == 0u) {
            cpde_mark_slot(bmap, pcap, (int)(sl & CBLAS_PAYLOAD30));
        }
    }
}

static inline void cpde_upload_dirty_slots_u32(
    WGPUQueue queue, WGPUBuffer dst_a, WGPUBuffer dst_b, WGPUBuffer dst_c,
    const uint32_t* cpu_words, uint32_t stride_u32, uint32_t pcap, uint32_t* bmap
) {
    if (!queue || !cpu_words || !bmap || stride_u32 == 0u) return;
    uint32_t nw = (pcap + 31u) >> 5u;
    int run_s = -1, run_e = -1;
    for (uint32_t w = 0u; w < nw; w++) {
        uint32_t m = bmap[w];
        bmap[w] = 0u;
        while (m != 0u) {
            int bit = __builtin_ctz(m);
            m &= (m - 1u);
            int s = (int)(w << 5u) | bit;
            if (s <= 0 || (uint32_t)s >= pcap) continue;
            if (run_s < 0) { run_s = run_e = s; }
            else if (s == run_e + 1) { run_e = s; }
            else {
                uint64_t off = (uint64_t)run_s * (uint64_t)stride_u32 * 4ull;
                uint64_t cnt = (uint64_t)(run_e - run_s + 1) * (uint64_t)stride_u32 * 4ull;
                const void* src = cpu_words + (size_t)run_s * (size_t)stride_u32;
                if (dst_a) wgpuQueueWriteBuffer(queue, dst_a, off, src, cnt);
                if (dst_b) wgpuQueueWriteBuffer(queue, dst_b, off, src, cnt);
                if (dst_c) wgpuQueueWriteBuffer(queue, dst_c, off, src, cnt);
                run_s = run_e = s;
            }
        }
    }
    if (run_s >= 0) {
        uint64_t off = (uint64_t)run_s * (uint64_t)stride_u32 * 4ull;
        uint64_t cnt = (uint64_t)(run_e - run_s + 1) * (uint64_t)stride_u32 * 4ull;
        const void* src = cpu_words + (size_t)run_s * (size_t)stride_u32;
        if (dst_a) wgpuQueueWriteBuffer(queue, dst_a, off, src, cnt);
        if (dst_b) wgpuQueueWriteBuffer(queue, dst_b, off, src, cnt);
        if (dst_c) wgpuQueueWriteBuffer(queue, dst_c, off, src, cnt);
    }
}

static inline int cpde_collect_active_bricks(
    const uint32_t* dir, const uint32_t* hdr, uint32_t ndir, uint32_t pcap,
    int* out_bi, int* out_pid, int max_out
) {
    int na = 0;
    for (uint32_t bi = 0u; bi < ndir && na < max_out; bi++) {
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CBLAS_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CBLAS_PAYLOAD30;
        if (pid == 0u || pid >= pcap) continue;
        const uint32_t* h8 = &hdr[(size_t)pid * 8u];
        if ((h8[4] | h8[5]) != 0u) {
            out_bi[na]  = (int)bi;
            out_pid[na] = (int)pid;
            na++;
        }
    }
    return na;
}

/* ============================================================================
 * `CpdeAsyncSession`: Unified Euler / SSP-RK2 / SSP-RK3 Single-Encoder Session
 * ============================================================================ */

static void cpde_async_session_destroy(WGPUContext* ctx, CpdeAsyncSession* s) {
    if (!s) return;
    if (s->bg_gather_b) wgpuBindGroupRelease(s->bg_gather_b);
    if (s->bg_gather_a) wgpuBindGroupRelease(s->bg_gather_a);
    if (s->bg_s2_ca)    wgpuBindGroupRelease(s->bg_s2_ca);
    if (s->bg_s1_bc)    wgpuBindGroupRelease(s->bg_s1_bc);
    if (s->bg_s0_ab)    wgpuBindGroupRelease(s->bg_s0_ab);
    if (s->cbg_ac)      wgpuBindGroupRelease(s->cbg_ac);
    if (s->bg_ba)       wgpuBindGroupRelease(s->bg_ba);
    if (s->bg_ab)       wgpuBindGroupRelease(s->bg_ab);

    if (s->b_compact)    wgpuBufferRelease(s->b_compact);
    if (s->b_gather_uni) wgpuBufferRelease(s->b_gather_uni);
    if (s->b_meta)       wgpuBufferRelease(s->b_meta);
    if (s->b_pc)         wgpuBufferRelease(s->b_pc);
    if (s->b_pb)         wgpuBufferRelease(s->b_pb);
    if (s->b_pa)         wgpuBufferRelease(s->b_pa);
    if (s->b_nav)        wgpuBufferRelease(s->b_nav);
    for (int i = 0; i < 3; i++) {
        if (s->b_cfg[i]) wgpuBufferRelease(s->b_cfg[i]);
        free(s->cfg_scratch[i]);
    }
    cpde_async_stage_destroy(ctx, &s->stg);
    free(s->queued_act);
    free(s->queued_pid);
    free(s->cpu_dirty_bmap);
    free(s->nav_scratch);
    memset(s, 0, sizeof(*s));
}

static int cpde_async_session_init(
    CpdeAsyncSession* s,
    WGPUContext* ctx,
    WGPUComputePipeline p_main,
    WGPUComputePipeline p_copy,
    const CpdeGatherPipeline* gather,
    uint32_t bdim,
    uint32_t pcap,
    uint32_t n_ch,
    uint32_t max_params,
    int is_f16,
    int rk_stages,
    int readback_fields
) {
    if (!s || !ctx || !ctx->device || !p_main || bdim == 0u || pcap == 0u || n_ch == 0u) return 0;
    int rks = (rk_stages >= 3) ? 3 : ((rk_stages == 2) ? 2 : 1);
    if (rks == 3 && !p_copy) return 0;
    if (readback_fields && (!gather || !gather->pipe || !gather->bgl)) return 0;

    memset(s, 0, sizeof(*s));
    WGPUDevice dev = ctx->device;
    uint32_t ndir  = bdim * bdim * bdim;
    uint32_t mp    = (max_params < 12u) ? 12u : max_params;
    uint32_t wpt   = is_f16 ? ((n_ch + 1u) >> 1u) : n_ch;
    uint32_t mact  = (ndir < pcap) ? ndir : pcap;
    if (mact == 0u) mact = 1u;

    s->p_main          = p_main;
    s->p_copy          = p_copy;
    s->bdim            = bdim;
    s->ndir            = ndir;
    s->pcap            = pcap;
    s->n_ch            = n_ch;
    s->max_params      = mp;
    s->cfg_floats      = 8u + mp + 1552u;
    s->nav_words       = ndir + pcap * 24u + mact;
    s->rk_stages       = (uint32_t)rks;
    s->is_f16          = is_f16 ? 1u : 0u;
    s->words_per_vox   = wpt;
    s->stride_u32      = wpt * 64u;
    s->field_words     = pcap * s->stride_u32;
    s->max_active      = mact;
    s->bmap_words      = (pcap + 31u) >> 5u;
    s->readback_fields = readback_fields ? 1 : 0;

    s->queued_act     = (int*)calloc((size_t)mact, sizeof(int));
    s->queued_pid     = (int*)calloc((size_t)mact, sizeof(int));
    s->cpu_dirty_bmap = (uint32_t*)calloc((size_t)s->bmap_words, sizeof(uint32_t));
    s->nav_scratch    = (uint32_t*)calloc((size_t)s->nav_words, sizeof(uint32_t));
    if (!s->queued_act || !s->queued_pid || !s->cpu_dirty_bmap || !s->nav_scratch) {
        cpde_async_session_destroy(ctx, s);
        return 0;
    }

    WGPUBufferUsage su = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;
    WGPUBufferUsage uu = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;

    for (int i = 0; i < rks; i++) {
        s->b_cfg[i]       = cpde_make_buf(dev, (uint64_t)s->cfg_floats * 4ull, su);
        s->cfg_scratch[i] = (float*)calloc((size_t)s->cfg_floats, sizeof(float));
        if (!s->b_cfg[i] || !s->cfg_scratch[i]) {
            cpde_async_session_destroy(ctx, s);
            return 0;
        }
    }
    s->b_nav  = cpde_make_buf(dev, (uint64_t)s->nav_words * 4ull,   su);
    s->b_pa   = cpde_make_buf(dev, (uint64_t)s->field_words * 4ull, su);
    s->b_pb   = cpde_make_buf(dev, (uint64_t)s->field_words * 4ull, su);
    if (rks == 3) {
        s->b_pc = cpde_make_buf(dev, (uint64_t)s->field_words * 4ull, su);
    }
    s->b_meta = cpde_make_buf(dev, (uint64_t)pcap * 4ull * 4ull, su);
    if (!s->b_nav || !s->b_pa || !s->b_pb || (rks == 3 && !s->b_pc) || !s->b_meta) {
        cpde_async_session_destroy(ctx, s);
        return 0;
    }

    if (rks == 1) {
        s->bg_ab = cpde_bg5(ctx, p_main, s->b_cfg[0], s->b_nav, s->b_pa, s->b_pb, s->b_meta);
        s->bg_ba = cpde_bg5(ctx, p_main, s->b_cfg[0], s->b_nav, s->b_pb, s->b_pa, s->b_meta);
        if (!s->bg_ab || !s->bg_ba) {
            cpde_async_session_destroy(ctx, s);
            return 0;
        }
    } else if (rks == 2) {
        s->bg_ab = cpde_bg5(ctx, p_main, s->b_cfg[0], s->b_nav, s->b_pa, s->b_pb, s->b_meta);
        s->bg_ba = cpde_bg5(ctx, p_main, s->b_cfg[1], s->b_nav, s->b_pb, s->b_pa, s->b_meta);
        if (!s->bg_ab || !s->bg_ba) {
            cpde_async_session_destroy(ctx, s);
            return 0;
        }
    } else {
        s->cbg_ac   = cpde_bg5(ctx, p_copy, s->b_cfg[0], s->b_nav, s->b_pa, s->b_pc, s->b_meta);
        s->bg_s0_ab = cpde_bg5(ctx, p_main, s->b_cfg[0], s->b_nav, s->b_pa, s->b_pb, s->b_meta);
        s->bg_s1_bc = cpde_bg5(ctx, p_main, s->b_cfg[1], s->b_nav, s->b_pb, s->b_pc, s->b_meta);
        s->bg_s2_ca = cpde_bg5(ctx, p_main, s->b_cfg[2], s->b_nav, s->b_pc, s->b_pa, s->b_meta);
        if (!s->cbg_ac || !s->bg_s0_ab || !s->bg_s1_bc || !s->bg_s2_ca) {
            cpde_async_session_destroy(ctx, s);
            return 0;
        }
    }

    uint64_t stage_bytes = (uint64_t)mact * 8ull;
    if (s->readback_fields) {
        uint64_t cbytes = (uint64_t)mact * (uint64_t)s->stride_u32 * 4ull;
        s->b_gather_uni = cpde_make_buf(dev, 16ull,  uu);
        s->b_compact    = cpde_make_buf(dev, cbytes, su);
        if (!s->b_gather_uni || !s->b_compact) {
            cpde_async_session_destroy(ctx, s);
            return 0;
        }
        WGPUBindGroupEntry ge[4];
        memset(ge, 0, sizeof(ge));
        ge[0] = (WGPUBindGroupEntry){ .binding = 0, .buffer = s->b_gather_uni, .offset = 0, .size = 16ull };
        ge[1] = (WGPUBindGroupEntry){ .binding = 1, .buffer = s->b_nav,        .offset = 0, .size = WGPU_WHOLE_SIZE };
        ge[2] = (WGPUBindGroupEntry){ .binding = 2, .buffer = s->b_pa,         .offset = 0, .size = WGPU_WHOLE_SIZE };
        ge[3] = (WGPUBindGroupEntry){ .binding = 3, .buffer = s->b_compact,    .offset = 0, .size = WGPU_WHOLE_SIZE };
        WGPUBindGroupDescriptor gbgd = { .layout = gather->bgl, .entryCount = 4, .entries = ge };
        s->bg_gather_a = wgpuDeviceCreateBindGroup(dev, &gbgd);
        if (rks == 1) {
            ge[2].buffer   = s->b_pb;
            s->bg_gather_b = wgpuDeviceCreateBindGroup(dev, &gbgd);
        }
        if (!s->bg_gather_a || (rks == 1 && !s->bg_gather_b)) {
            cpde_async_session_destroy(ctx, s);
            return 0;
        }
        stage_bytes += cbytes;
    }

    if (!cpde_async_stage_init(&s->stg, dev, stage_bytes, mact)) {
        cpde_async_session_destroy(ctx, s);
        return 0;
    }
    return 1;
}

static inline void cpde_async_session_reset(CpdeAsyncSession* s, int new_epoch) {
    if (!s) return;
    s->epoch         = new_epoch;
    s->ever_uploaded = 0;
    s->gpu_ping      = 0;
    s->queued_steps  = 0;
    s->queued_na     = 0;
    if (s->cpu_dirty_bmap) {
        memset(s->cpu_dirty_bmap, 0, (size_t)s->bmap_words * sizeof(uint32_t));
    }
}

static inline WGPUBuffer cpde_async_session_active_buf(const CpdeAsyncSession* s) {
    return (s->gpu_ping == 0) ? s->b_pa : s->b_pb;
}

static inline WGPUBuffer cpde_async_session_peer_buf(const CpdeAsyncSession* s) {
    return (s->gpu_ping == 0) ? s->b_pb : s->b_pa;
}

/* Upload dirty CPU slots + pack/write `b_nav` (optionally collecting active bricks when `collect_active != 0`). */
static int cpde_async_session_sync_inputs(
    CpdeAsyncSession* s,
    WGPUQueue queue,
    const uint32_t* dir,
    const uint32_t* hdr,
    const uint8_t* mat_pool,
    const void* cpu_words,
    const int* unf_slots,
    int n_unf,
    int force_all,
    int collect_active
) {
    if (!s || !queue || !dir || !hdr || !mat_pool || !cpu_words) return 0;
    if (force_all || !s->ever_uploaded) {
        cpde_mark_all_unfolded(dir, s->ndir, s->pcap, s->cpu_dirty_bmap);
        s->ever_uploaded = 1;
    }
    for (int k = 0; k < n_unf; k++) {
        cpde_mark_slot(s->cpu_dirty_bmap, s->pcap, unf_slots[k]);
    }
    cpde_upload_dirty_slots_u32(queue, s->b_pa, s->b_pb, s->b_pc,
                                (const uint32_t*)cpu_words, s->stride_u32, s->pcap, s->cpu_dirty_bmap);

    int na = 0;
    if (collect_active) {
        na = cpde_collect_active_bricks(dir, hdr, s->ndir, s->pcap,
                                        s->queued_act, s->queued_pid, (int)s->max_active);
    }
    uint32_t n_nav = cpde_pack_nav(s->nav_scratch, dir, s->ndir, hdr, s->pcap, mat_pool,
                                   s->queued_act, (uint32_t)na);
    wgpuQueueWriteBuffer(queue, s->b_nav, 0ull, s->nav_scratch, (uint64_t)n_nav * 4ull);
    s->queued_na = na;
    return na;
}

/* Queue `n_sub` Euler / SSP-RK2 / SSP-RK3 substeps (`dt_sub` each) for single-encoder execution! */
static int cpde_async_session_queue_substeps(
    CpdeAsyncSession* s,
    WGPUQueue queue,
    const uint32_t* dir,
    const uint32_t* hdr,
    const uint8_t* mat_pool,
    const void* cpu_words,
    const float* mat_lut,
    const float* fold_pal,
    const float* solid_amb,
    int wall_mode,
    double cell_h,
    double wake_eps,
    double fold_eps,
    int solid_ch_mask,
    const double* params,
    int n_params,
    double dt_sub,
    int n_sub,
    const int* unf_slots,
    int n_unf,
    int force_all,
    int epoch
) {
    if (!s || !queue || n_sub <= 0 || dt_sub <= 0.0) return 0;
    s->epoch = epoch;

    int na = cpde_collect_active_bricks(dir, hdr, s->ndir, s->pcap,
                                        s->queued_act, s->queued_pid, (int)s->max_active);
    if (na <= 0) {
        s->queued_steps = 0;
        s->queued_na    = 0;
        return 0;
    }

    if (force_all || !s->ever_uploaded) {
        cpde_mark_all_unfolded(dir, s->ndir, s->pcap, s->cpu_dirty_bmap);
        s->ever_uploaded = 1;
    }
    for (int k = 0; k < n_unf; k++) {
        cpde_mark_slot(s->cpu_dirty_bmap, s->pcap, unf_slots[k]);
    }
    cpde_upload_dirty_slots_u32(queue, s->b_pa, s->b_pb, s->b_pc,
                                (const uint32_t*)cpu_words, s->stride_u32, s->pcap, s->cpu_dirty_bmap);

    int np_clamp = (n_params < 0) ? 0 : ((n_params > (int)s->max_params) ? (int)s->max_params : n_params);
    uint32_t n_cfg = cpde_pack_cfg(s->cfg_scratch[0], (int)s->bdim, wall_mode, cell_h, dt_sub, wake_eps, na,
                                   (int)s->pcap, 0.0f, params, np_clamp, mat_lut, fold_pal, solid_amb, fold_eps, solid_ch_mask);
    wgpuQueueWriteBuffer(queue, s->b_cfg[0], 0ull, s->cfg_scratch[0], (uint64_t)n_cfg * 4ull);
    if (s->rk_stages == 2u) {
        memcpy(s->cfg_scratch[1], s->cfg_scratch[0], (size_t)n_cfg * sizeof(float));
        s->cfg_scratch[1][7] = 0.5f;
        wgpuQueueWriteBuffer(queue, s->b_cfg[1], 0ull, s->cfg_scratch[1], (uint64_t)n_cfg * 4ull);
    } else if (s->rk_stages == 3u) {
        memcpy(s->cfg_scratch[1], s->cfg_scratch[0], (size_t)n_cfg * sizeof(float));
        memcpy(s->cfg_scratch[2], s->cfg_scratch[0], (size_t)n_cfg * sizeof(float));
        s->cfg_scratch[1][7] = 0.25f;
        s->cfg_scratch[2][7] = (float)(2.0 / 3.0);
        wgpuQueueWriteBuffer(queue, s->b_cfg[1], 0ull, s->cfg_scratch[1], (uint64_t)n_cfg * 4ull);
        wgpuQueueWriteBuffer(queue, s->b_cfg[2], 0ull, s->cfg_scratch[2], (uint64_t)n_cfg * 4ull);
    }

    uint32_t n_nav = cpde_pack_nav(s->nav_scratch, dir, s->ndir, hdr, s->pcap, mat_pool,
                                   s->queued_act, (uint32_t)na);
    wgpuQueueWriteBuffer(queue, s->b_nav, 0ull, s->nav_scratch, (uint64_t)n_nav * 4ull);

    if (s->readback_fields && s->b_gather_uni) {
        uint32_t gcfg[4] = { (uint32_t)na, s->ndir + s->pcap * 24u, s->words_per_vox, 0u };
        wgpuQueueWriteBuffer(queue, s->b_gather_uni, 0ull, gcfg, 16ull);
    }

    s->queued_steps = n_sub;
    s->queued_na    = na;
    return na;
}

/* Encode queued Euler / SSP-RK2 / SSP-RK3 compute dispatches (+ optional compact active-brick gather) onto `cpass`! */
static int cpde_async_session_encode_pass(
    CpdeAsyncSession* s,
    const CpdeGatherPipeline* gather,
    WGPUComputePassEncoder cpass
) {
    if (!s || !cpass || s->queued_steps <= 0 || s->queued_na <= 0) return 0;
    uint32_t na = (uint32_t)s->queued_na;
    int dispatches = 0;

    if (s->rk_stages == 1u) {
        wgpuComputePassEncoderSetPipeline(cpass, s->p_main);
        for (int step = 0; step < s->queued_steps; step++) {
            WGPUBindGroup bg = (s->gpu_ping == 0) ? s->bg_ab : s->bg_ba;
            wgpuComputePassEncoderSetBindGroup(cpass, 0, bg, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            s->gpu_ping ^= 1;
            dispatches++;
        }
    } else if (s->rk_stages == 2u) {
        wgpuComputePassEncoderSetPipeline(cpass, s->p_main);
        for (int step = 0; step < s->queued_steps; step++) {
            wgpuComputePassEncoderSetBindGroup(cpass, 0, s->bg_ab, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, s->bg_ba, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            dispatches++;
        }
    } else {
        for (int step = 0; step < s->queued_steps; step++) {
            wgpuComputePassEncoderSetPipeline(cpass, s->p_copy);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, s->cbg_ac, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);

            wgpuComputePassEncoderSetPipeline(cpass, s->p_main);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, s->bg_s0_ab, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, s->bg_s1_bc, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, s->bg_s2_ca, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            dispatches++;
        }
    }

    if (s->readback_fields && gather && gather->pipe) {
        WGPUBindGroup gbg = (s->rk_stages == 1u && s->gpu_ping != 0) ? s->bg_gather_b : s->bg_gather_a;
        wgpuComputePassEncoderSetPipeline(cpass, gather->pipe);
        wgpuComputePassEncoderSetBindGroup(cpass, 0, gbg, 0, NULL);
        wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
    }
    return dispatches;
}

/* Stage non-blocking DMA copies into `s->stg.buf` when `in_flight == 0` and clear `queued_steps`. */
static void cpde_async_session_encode_copies(CpdeAsyncSession* s, WGPUCommandEncoder enc) {
    if (!s || !enc) return;
    if (s->queued_steps > 0 && s->queued_na > 0 && !s->stg.in_flight) {
        CpdeAsyncStage* stg = &s->stg;
        uint32_t na     = (uint32_t)s->queued_na;
        uint64_t mbytes = (uint64_t)na * 8ull;
        wgpuCommandEncoderCopyBufferToBuffer(enc, s->b_meta, 0ull, stg->buf, 0ull, mbytes);
        if (s->readback_fields && s->b_compact) {
            uint64_t fbytes = (uint64_t)na * (uint64_t)s->stride_u32 * 4ull;
            stg->off_fields = mbytes;
            stg->copy_bytes = mbytes + fbytes;
            wgpuCommandEncoderCopyBufferToBuffer(enc, s->b_compact, 0ull, stg->buf, stg->off_fields, fbytes);
        } else {
            stg->off_fields = 0ull;
            stg->copy_bytes = mbytes;
        }
        stg->na    = (int)na;
        stg->epoch = s->epoch;
        memcpy(stg->act_bi,  s->queued_act, (size_t)na * sizeof(int));
        memcpy(stg->act_pid, s->queued_pid, (size_t)na * sizeof(int));
        stg->pending_kick = 1;
    }
    s->queued_steps = 0;
    s->queued_na    = 0;
}

/* Harvest completed async `MapRead` metadata (+ optional compact `:f32`/`:f16` active-brick fields)! */
static int cpde_async_session_harvest(
    CpdeAsyncSession* s,
    int expected_epoch,
    const uint32_t* dir,
    uint32_t* dst_f16,
    float* src_f32,
    float* dst_f32,
    int* out_act,
    int* out_dil,
    double* out_peaks,
    int max_n
) {
    if (!s) return 0;
    CpdeAsyncStage* stg = &s->stg;
    const uint8_t* raw  = cpde_async_begin_harvest(stg, expected_epoch);
    if (!raw) return 0;

    const float*    meta_f = (const float*)raw;
    const uint32_t* flds_w = s->readback_fields ? (const uint32_t*)(raw + stg->off_fields) : NULL;
    int n_out = (stg->na < max_n) ? stg->na : max_n;

    for (int k = 0; k < n_out; k++) {
        int bi  = stg->act_bi[k];
        int pid = stg->act_pid[k];
        out_act[k]   = bi;
        out_dil[k]   = cpde_bitcast_f2i(meta_f[k * 2 + 0]);
        out_peaks[k] = (double)meta_f[k * 2 + 1];

        if (s->readback_fields && flds_w && dir &&
            bi >= 0 && (uint32_t)bi < s->ndir && pid > 0 && (uint32_t)pid < s->pcap) {
            uint32_t cur_sl = dir[bi];
            if (cur_sl != 0u && (cur_sl & CBLAS_FOLD_BIT) == 0u && (int)(cur_sl & CBLAS_PAYLOAD30) == pid) {
                const uint32_t* bsrc = flds_w + (size_t)k * (size_t)s->stride_u32;
                if (s->is_f16) {
                    if (dst_f16) {
                        memcpy(dst_f16 + (size_t)pid * (size_t)s->stride_u32, bsrc, (size_t)s->stride_u32 * sizeof(uint32_t));
                    }
                    if (src_f32) {
                        size_t fbase = (size_t)pid * (size_t)s->n_ch * 64u;
                        for (uint32_t pr = 0u; pr < s->words_per_vox; pr++) {
                            uint32_t ch0 = pr * 2u;
                            uint32_t ch1 = ch0 + 1u;
                            size_t c0 = fbase + (size_t)ch0 * 64u;
                            size_t c1 = fbase + (size_t)ch1 * 64u;
                            for (uint32_t bit = 0u; bit < 64u; bit++) {
                                uint32_t w = bsrc[pr * 64u + bit];
                                float v0 = cinterop_f16_to_f32((uint16_t)(w & 0xFFFFu));
                                src_f32[c0 + bit] = v0;
                                if (dst_f32) dst_f32[c0 + bit] = v0;
                                if (ch1 < s->n_ch) {
                                    float v1 = cinterop_f16_to_f32((uint16_t)(w >> 16u));
                                    src_f32[c1 + bit] = v1;
                                    if (dst_f32) dst_f32[c1 + bit] = v1;
                                }
                            }
                        }
                    }
                } else {
                    if (src_f32) {
                        memcpy(src_f32 + (size_t)pid * (size_t)s->stride_u32, bsrc, (size_t)s->stride_u32 * sizeof(float));
                    }
                    if (dst_f32) {
                        memcpy(dst_f32 + (size_t)pid * (size_t)s->stride_u32, bsrc, (size_t)s->stride_u32 * sizeof(float));
                    }
                }
            }
        }
    }

    cpde_async_end_harvest(stg);
    return n_out;
}

/* ============================================================================
 * Self-Contained Heap Handle for Carp `PdeAsyncSession` Bindings
 * ============================================================================ */

typedef struct CpdeCarpAsyncSess {
    WGPUComputePipeline p_main;
    WGPUComputePipeline p_copy;
    CpdeGatherPipeline  gather;
    CpdeAsyncSession    sess;
} CpdeCarpAsyncSess;

static void cpde_carp_async_destroy(WGPUContext* ctx, CpdeCarpAsyncSess* cs) {
    if (!cs) return;
    cpde_async_session_destroy(ctx, &cs->sess);
    cpde_gather_pipeline_destroy(&cs->gather);
    if (cs->p_copy) wgpuComputePipelineRelease(cs->p_copy);
    if (cs->p_main) wgpuComputePipelineRelease(cs->p_main);
    free(cs);
}

static CpdeCarpAsyncSess* cpde_carp_async_create(
    WGPUContext* ctx,
    const char* main_wgsl,
    const char* copy_wgsl,
    int bdim,
    int pcap,
    int n_ch,
    int max_params,
    int is_f16,
    int rk_stages,
    int readback_fields
) {
    if (!ctx || !ctx->device || !main_wgsl || bdim <= 0 || pcap <= 0 || n_ch <= 0) return NULL;
    CpdeCarpAsyncSess* cs = (CpdeCarpAsyncSess*)calloc(1, sizeof(CpdeCarpAsyncSess));
    if (!cs) return NULL;

    cs->p_main = wgpu_create_compute_pipeline(ctx, main_wgsl, "cs_main");
    if (!cs->p_main) {
        cpde_carp_async_destroy(ctx, cs);
        return NULL;
    }
    if (rk_stages >= 3) {
        if (!copy_wgsl) {
            cpde_carp_async_destroy(ctx, cs);
            return NULL;
        }
        cs->p_copy = wgpu_create_compute_pipeline(ctx, copy_wgsl, "cs_main");
        if (!cs->p_copy) {
            cpde_carp_async_destroy(ctx, cs);
            return NULL;
        }
    }
    if (readback_fields) {
        if (!cpde_gather_pipeline_init(&cs->gather, ctx->device)) {
            cpde_carp_async_destroy(ctx, cs);
            return NULL;
        }
    }
    if (!cpde_async_session_init(&cs->sess, ctx, cs->p_main, cs->p_copy,
                                 readback_fields ? &cs->gather : NULL,
                                 (uint32_t)bdim, (uint32_t)pcap, (uint32_t)n_ch,
                                 (uint32_t)(max_params > 0 ? max_params : 12),
                                 is_f16, rk_stages, readback_fields)) {
        cpde_carp_async_destroy(ctx, cs);
        return NULL;
    }
    return cs;
}

static inline void cpde_carp_async_reset(CpdeCarpAsyncSess* cs, int new_epoch) {
    if (cs) cpde_async_session_reset(&cs->sess, new_epoch);
}

static inline int cpde_carp_async_in_flight(const CpdeCarpAsyncSess* cs) {
    return (cs && cs->sess.stg.in_flight) ? 1 : 0;
}

static inline int cpde_carp_async_ready(const CpdeCarpAsyncSess* cs) {
    return (cs && cpde_async_ready(&cs->sess.stg)) ? 1 : 0;
}

static inline int cpde_carp_async_max_active(const CpdeCarpAsyncSess* cs) {
    return cs ? (int)cs->sess.max_active : 0;
}

static inline int cpde_carp_async_is_f16(const CpdeCarpAsyncSess* cs) {
    return (cs && cs->sess.is_f16) ? 1 : 0;
}

/* Submit an entire multi-substep burst + compact gather + non-blocking `MapRead` in ONE `WGPUCommandEncoder`! */
static int cpde_carp_async_submit_burst(
    WGPUContext* ctx,
    CpdeCarpAsyncSess* cs,
    const uint32_t* dir,
    const uint32_t* hdr,
    const uint8_t* mat_pool,
    const void* cpu_words,
    const float* mat_lut,
    const float* fold_pal,
    const float* solid_amb,
    int wall_mode,
    double cell_h,
    double wake_eps,
    double fold_eps,
    int solid_ch_mask,
    const double* params,
    int n_params,
    double dt_sub,
    int n_sub,
    const int* unf_slots,
    int n_unf,
    int force_all,
    int epoch
) {
    if (!ctx || !ctx->device || !ctx->queue || !cs) return 0;
    int na = cpde_async_session_queue_substeps(
        &cs->sess, ctx->queue, dir, hdr, mat_pool, cpu_words,
        mat_lut, fold_pal, solid_amb, wall_mode, cell_h, wake_eps, fold_eps, solid_ch_mask,
        params, n_params, dt_sub, n_sub, unf_slots, n_unf, force_all, epoch);
    if (na <= 0) return 0;

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(ctx->device, NULL);
    if (!enc) return 0;
    WGPUComputePassEncoder cpass = wgpuCommandEncoderBeginComputePass(enc, NULL);
    cpde_async_session_encode_pass(&cs->sess, cs->sess.readback_fields ? &cs->gather : NULL, cpass);
    wgpuComputePassEncoderEnd(cpass);
    wgpuComputePassEncoderRelease(cpass);
    cpde_async_session_encode_copies(&cs->sess, enc);

    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    if (!cmd) return 0;
    wgpuQueueSubmit(ctx->queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    cpde_async_kick(&cs->sess.stg);
    return na;
}

static inline int cpde_carp_async_harvest(
    CpdeCarpAsyncSess* cs,
    int expected_epoch,
    const uint32_t* dir,
    uint32_t* dst_f16,
    float* src_f32,
    float* dst_f32,
    int* out_act,
    int* out_dil,
    double* out_peaks,
    int max_n
) {
    if (!cs) return 0;
    return cpde_async_session_harvest(&cs->sess, expected_epoch, dir, dst_f16, src_f32, dst_f32,
                                      out_act, out_dil, out_peaks, max_n);
}

#endif /* CARP_PDE_WGPU_ASYNC_H */
