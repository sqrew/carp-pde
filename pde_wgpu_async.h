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
    int          has_lifecycle;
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

    /* Ping-1 symmetric bind groups so multi-stage pipelines can enter RK2/RK3 from either `b_pa` or `b_pb` */
    WGPUBindGroup       bg_rk2_ba0;  /* RK2 Stage 0 B->A */
    WGPUBindGroup       bg_rk2_ab1;  /* RK2 Stage 1 A->B */
    WGPUBindGroup       cbg_bc;      /* RK3 Copy B->C    */
    WGPUBindGroup       bg_s0_ba;    /* RK3 Stage 0 B->A */
    WGPUBindGroup       bg_s1_ac;    /* RK3 Stage 1 A->C */
    WGPUBindGroup       bg_s2_cb;    /* RK3 Stage 2 C->B */
    int                 queued_has_lifecycle;
    float               orig_xyz[4];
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

#define CPDE_NAV_SLOT_WORDS 40u

static inline uint32_t cpde_pack_nav(
    uint32_t* out_nav,
    const uint32_t* dir, uint32_t ndir,
    const uint32_t* hdr, uint32_t pcap,
    const uint8_t* mat_pool,
    const uint8_t* sdf_pool,
    const int* act_bi, uint32_t na
) {
    uint32_t nhdr   = pcap * 8u;
    uint32_t nmat_w = pcap * 16u;
    uint32_t nsdf_w = pcap * 16u;
    memcpy(out_nav, dir, (size_t)ndir * sizeof(uint32_t));
    memcpy(out_nav + ndir, hdr, (size_t)nhdr * sizeof(uint32_t));
    memcpy(out_nav + ndir + nhdr, mat_pool, (size_t)nmat_w * sizeof(uint32_t));
    if (sdf_pool) {
        memcpy(out_nav + ndir + nhdr + nmat_w, sdf_pool, (size_t)nsdf_w * sizeof(uint32_t));
    } else {
        memset(out_nav + ndir + nhdr + nmat_w, 0, (size_t)nsdf_w * sizeof(uint32_t));
    }
    uint32_t aoff = ndir + pcap * CPDE_NAV_SLOT_WORDS;
    for (uint32_t k = 0u; k < na; k++) {
        out_nav[aoff + k] = (uint32_t)act_bi[k];
    }
    return aoff + na;
}

static inline uint32_t cpde_pack_cfg(
    float* cfg, uint32_t n_ch, int bdim, int wall_mode, double cell_h, double dt_sub,
    double wake_eps, int na, int pcap, float rk_blend,
    const double* params, int n_params,
    const float* mat_lut, const float* fold_pal, const float* solid_amb,
    const float* wall_kin, int n_wkin,
    double fold_eps, int solid_ch_mask
) {
    uint32_t loff = 8u + (uint32_t)(n_params > 0 ? n_params : 0);
    uint32_t eoff = loff + 1024u;
    uint32_t woff = eoff + 8u;
    uint32_t aoff = woff + 80u;
    uint32_t poff = aoff + n_ch;
    uint32_t ntot = poff + 64u * n_ch;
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
    if (mat_lut) memcpy(cfg + loff, mat_lut, 1024u * sizeof(float));
    cfg[eoff + 0u] = (float)fold_eps;
    cfg[eoff + 1u] = (solid_ch_mask < 0) ? -1.0f : (float)(solid_ch_mask & 0xFFFF);
    if (mat_lut) {
        cfg[eoff + 2u] = mat_lut[1024];
        cfg[eoff + 3u] = mat_lut[1025];
        cfg[eoff + 4u] = mat_lut[1026];
    }
    int nw = (n_wkin < 0) ? 0 : ((n_wkin > 8) ? 8 : n_wkin);
    cfg[eoff + 5u] = (float)nw;
    cfg[eoff + 6u] = (solid_ch_mask < 0) ? -1.0f : (float)((solid_ch_mask >> 16) & 0x7FFF);
    if (wall_kin && nw > 0) {
        memcpy(cfg + woff, wall_kin, (size_t)(nw * 10) * sizeof(float));
    }
    if (solid_amb && n_ch > 0u) memcpy(cfg + aoff, solid_amb, (size_t)n_ch * sizeof(float));
    if (fold_pal && n_ch > 0u)  memcpy(cfg + poff, fold_pal,  (size_t)(64u * n_ch) * sizeof(float));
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
    if (s->bg_s2_cb)    wgpuBindGroupRelease(s->bg_s2_cb);
    if (s->bg_s1_ac)    wgpuBindGroupRelease(s->bg_s1_ac);
    if (s->bg_s0_ba)    wgpuBindGroupRelease(s->bg_s0_ba);
    if (s->cbg_bc)      wgpuBindGroupRelease(s->cbg_bc);
    if (s->bg_s2_ca)    wgpuBindGroupRelease(s->bg_s2_ca);
    if (s->bg_s1_bc)    wgpuBindGroupRelease(s->bg_s1_bc);
    if (s->bg_s0_ab)    wgpuBindGroupRelease(s->bg_s0_ab);
    if (s->cbg_ac)      wgpuBindGroupRelease(s->cbg_ac);
    if (s->bg_rk2_ab1)  wgpuBindGroupRelease(s->bg_rk2_ab1);
    if (s->bg_rk2_ba0)  wgpuBindGroupRelease(s->bg_rk2_ba0);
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
    s->cfg_floats      = 8u + mp + 1116u + 65u * n_ch;
    s->nav_words       = ndir + pcap * CPDE_NAV_SLOT_WORDS + mact;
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
        s->bg_ab      = cpde_bg5(ctx, p_main, s->b_cfg[0], s->b_nav, s->b_pa, s->b_pb, s->b_meta);
        s->bg_ba      = cpde_bg5(ctx, p_main, s->b_cfg[1], s->b_nav, s->b_pb, s->b_pa, s->b_meta);
        s->bg_rk2_ba0 = cpde_bg5(ctx, p_main, s->b_cfg[0], s->b_nav, s->b_pb, s->b_pa, s->b_meta);
        s->bg_rk2_ab1 = cpde_bg5(ctx, p_main, s->b_cfg[1], s->b_nav, s->b_pa, s->b_pb, s->b_meta);
        if (!s->bg_ab || !s->bg_ba || !s->bg_rk2_ba0 || !s->bg_rk2_ab1) {
            cpde_async_session_destroy(ctx, s);
            return 0;
        }
    } else {
        s->cbg_ac   = cpde_bg5(ctx, p_copy, s->b_cfg[0], s->b_nav, s->b_pa, s->b_pc, s->b_meta);
        s->bg_s0_ab = cpde_bg5(ctx, p_main, s->b_cfg[0], s->b_nav, s->b_pa, s->b_pb, s->b_meta);
        s->bg_s1_bc = cpde_bg5(ctx, p_main, s->b_cfg[1], s->b_nav, s->b_pb, s->b_pc, s->b_meta);
        s->bg_s2_ca = cpde_bg5(ctx, p_main, s->b_cfg[2], s->b_nav, s->b_pc, s->b_pa, s->b_meta);
        s->cbg_bc   = cpde_bg5(ctx, p_copy, s->b_cfg[0], s->b_nav, s->b_pb, s->b_pc, s->b_meta);
        s->bg_s0_ba = cpde_bg5(ctx, p_main, s->b_cfg[0], s->b_nav, s->b_pb, s->b_pa, s->b_meta);
        s->bg_s1_ac = cpde_bg5(ctx, p_main, s->b_cfg[1], s->b_nav, s->b_pa, s->b_pc, s->b_meta);
        s->bg_s2_cb = cpde_bg5(ctx, p_main, s->b_cfg[2], s->b_nav, s->b_pc, s->b_pb, s->b_meta);
        if (!s->cbg_ac || !s->bg_s0_ab || !s->bg_s1_bc || !s->bg_s2_ca ||
            !s->cbg_bc || !s->bg_s0_ba || !s->bg_s1_ac || !s->bg_s2_cb) {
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
        ge[2].buffer   = s->b_pb;
        s->bg_gather_b = wgpuDeviceCreateBindGroup(dev, &gbgd);
        if (!s->bg_gather_a || !s->bg_gather_b) {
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
    const uint8_t* sdf_pool,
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
    uint32_t n_nav = cpde_pack_nav(s->nav_scratch, dir, s->ndir, hdr, s->pcap, mat_pool, sdf_pool,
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
    const uint8_t* sdf_pool,
    const void* cpu_words,
    const float* mat_lut,
    const float* fold_pal,
    const float* solid_amb,
    const float* wall_kin,
    int n_wkin,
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
    uint32_t n_cfg = cpde_pack_cfg(s->cfg_scratch[0], s->n_ch, (int)s->bdim, wall_mode, cell_h, dt_sub, wake_eps, na,
                                   (int)s->pcap, 0.0f, params, np_clamp, mat_lut, fold_pal, solid_amb,
                                   wall_kin, n_wkin, fold_eps, solid_ch_mask);
    if (n_cfg + 4u <= s->cfg_floats) {
        memcpy(s->cfg_scratch[0] + n_cfg, s->orig_xyz, 4u * sizeof(float));
        n_cfg += 4u;
    }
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

    uint32_t n_nav = cpde_pack_nav(s->nav_scratch, dir, s->ndir, hdr, s->pcap, mat_pool, sdf_pool,
                                   s->queued_act, (uint32_t)na);
    wgpuQueueWriteBuffer(queue, s->b_nav, 0ull, s->nav_scratch, (uint64_t)n_nav * 4ull);

    if (s->readback_fields && s->b_gather_uni) {
        uint32_t gcfg[4] = { (uint32_t)na, s->ndir + s->pcap * CPDE_NAV_SLOT_WORDS, s->words_per_vox, 0u };
        wgpuQueueWriteBuffer(queue, s->b_gather_uni, 0ull, gcfg, 16ull);
    }

    s->queued_steps         = n_sub;
    s->queued_na            = na;
    s->queued_has_lifecycle = 1;
    return na;
}

static inline int cpde_async_encode_pde_steps(
    CpdeAsyncSession* s,
    WGPUComputePassEncoder cpass,
    uint32_t na,
    int n_steps
) {
    int dispatches = 0;
    if (!s || !cpass || n_steps <= 0 || na == 0u) return 0;
    if (s->rk_stages == 1u) {
        wgpuComputePassEncoderSetPipeline(cpass, s->p_main);
        for (int step = 0; step < n_steps; step++) {
            WGPUBindGroup bg = (s->gpu_ping == 0) ? s->bg_ab : s->bg_ba;
            wgpuComputePassEncoderSetBindGroup(cpass, 0, bg, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            s->gpu_ping ^= 1;
            dispatches++;
        }
    } else if (s->rk_stages == 2u) {
        wgpuComputePassEncoderSetPipeline(cpass, s->p_main);
        for (int step = 0; step < n_steps; step++) {
            WGPUBindGroup bg0 = (s->gpu_ping == 0) ? s->bg_ab : s->bg_rk2_ba0;
            WGPUBindGroup bg1 = (s->gpu_ping == 0) ? s->bg_ba : s->bg_rk2_ab1;
            wgpuComputePassEncoderSetBindGroup(cpass, 0, bg0, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, bg1, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            dispatches++;
        }
    } else {
        for (int step = 0; step < n_steps; step++) {
            wgpuComputePassEncoderSetPipeline(cpass, s->p_copy);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? s->cbg_ac : s->cbg_bc, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);

            wgpuComputePassEncoderSetPipeline(cpass, s->p_main);
            if (s->gpu_ping == 0) {
                wgpuComputePassEncoderSetBindGroup(cpass, 0, s->bg_s0_ab, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, s->bg_s1_bc, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, s->bg_s2_ca, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            } else {
                wgpuComputePassEncoderSetBindGroup(cpass, 0, s->bg_s0_ba, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, s->bg_s1_ac, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, s->bg_s2_cb, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            }
            dispatches++;
        }
    }
    return dispatches;
}

/* Encode queued Euler / SSP-RK2 / SSP-RK3 compute dispatches (+ optional compact active-brick gather) onto `cpass`! */
static int cpde_async_session_encode_pass(
    CpdeAsyncSession* s,
    const CpdeGatherPipeline* gather,
    WGPUComputePassEncoder cpass
) {
    if (!s || !cpass || s->queued_steps <= 0 || s->queued_na <= 0) return 0;
    uint32_t na = (uint32_t)s->queued_na;
    int dispatches = cpde_async_encode_pde_steps(s, cpass, na, s->queued_steps);

    if (s->readback_fields && gather && gather->pipe) {
        WGPUBindGroup gbg = (s->gpu_ping != 0) ? s->bg_gather_b : s->bg_gather_a;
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
        stg->na            = (int)na;
        stg->epoch         = s->epoch;
        stg->has_lifecycle = s->queued_has_lifecycle;
        memcpy(stg->act_bi,  s->queued_act, (size_t)na * sizeof(int));
        memcpy(stg->act_pid, s->queued_pid, (size_t)na * sizeof(int));
        stg->pending_kick = 1;
    }
    s->queued_steps         = 0;
    s->queued_na            = 0;
    s->queued_has_lifecycle = 0;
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
 * Self-Contained Heap Handle & Single-Encoder Multi-Stage `defpipeline` Engine
 *   - Supports arbitrary sequences of:
 *       `CPDE_OP_STEP_PDE`        (`Euler`, `SSP-RK2`, `SSP-RK3`)
 *       `CPDE_OP_HELMHOLTZ_MG`    (2-Level GPU Galerkin Multigrid + 64-bit SWAR wire isolation)
 *       `CPDE_OP_DIFFUSE_IMEX_MG` (Unconditionally-stable Backward-Euler implicit diffusion)
 *       `CPDE_OP_CHORIN_MG`       (2-Pass Multigrid Chorin-Temam cut-cell projection)
 *   - Compiles all 6 utility WGSL shaders against ONE shared 5-binding layout so
 *     every stage runs inside ONE `WGPUComputePassEncoder` & ONE `WGPUCommandEncoder`
 *     with `0` mid-pass `wgpuQueueWriteBuffer` calls and `0` synchronous GPU fences!
 * ============================================================================ */

#define CPDE_MAX_UCFG        24
#define CPDE_MAX_ACFG        12
#define CPDE_MAX_PIPE_OPS    16
#define CPDE_MAX_SOLVERS     8

enum {
    CPDE_OP_STEP_PDE          = 1,
    CPDE_OP_HELMHOLTZ_MG      = 2,
    CPDE_OP_DIFFUSE_IMEX_MG   = 3,
    CPDE_OP_CHORIN_MG         = 4,
    CPDE_OP_ADVECT_SL         = 5,
    CPDE_OP_ADVECT_MACCORMACK = 6
};

typedef struct CpdePipeOp {
    int    kind;
    int    i0, i1, i2, i3, i4, i5, i6;
    double d0, d1, d2;
} CpdePipeOp;

typedef struct CpdeMetaScanUni {
    uint32_t n_active;
    uint32_t act_off;
    uint32_t n_ch;
    uint32_t flags;
    int32_t  skip0;
    int32_t  skip1;
    int32_t  skip2;
    float    wake_eps;
} CpdeMetaScanUni;

static const char* k_cpde_meta_scan_wgsl =
CBLAS_WGSL_FOLD_CONSTS
"struct MetaScanCfg {\n"
"    n_active: u32,\n"
"    act_off:  u32,\n"
"    n_ch:     u32,\n"
"    flags:    u32,\n"
"    skip0:    i32,\n"
"    skip1:    i32,\n"
"    skip2:    i32,\n"
"    wake_eps: f32,\n"
"};\n"
"@group(0) @binding(0) var<uniform> mcfg: MetaScanCfg;\n"
"@group(0) @binding(1) var<storage, read> cpde_nav: array<u32>;\n"
"@group(0) @binding(2) var<storage, read> pde_words: array<u32>;\n"
"@group(0) @binding(3) var<storage, read_write> cpde_meta: array<f32>;\n"
"var<workgroup> sm_dil:  array<u32, 64>;\n"
"var<workgroup> sm_peak: array<f32, 64>;\n"
"fn cpde_mscan_keep(c: u32) -> bool {\n"
"    let ic = i32(c);\n"
"    return ic != mcfg.skip0 && ic != mcfg.skip1 && ic != mcfg.skip2;\n"
"}\n"
"@compute @workgroup_size(4, 4, 4)\n"
"fn cs_cpde_meta_scan(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {\n"
"    let tid = (lid.z << 4u) | (lid.y << 2u) | lid.x;\n"
"    var my_dil:  u32 = 0u;\n"
"    var my_peak: f32 = 0.0;\n"
"    if (wid.x < mcfg.n_active) {\n"
"        let sl = cpde_nav[cpde_nav[mcfg.act_off + wid.x]];\n"
"        if (sl != 0u && (sl & CBLAS_FOLD_BIT) == 0u) {\n"
"            let pid = sl & CBLAS_PAYLOAD30;\n"
"            if ((mcfg.flags & 1u) != 0u) {\n"
"                let npairs = (mcfg.n_ch + 1u) >> 1u;\n"
"                let base = pid * npairs * 64u + tid;\n"
"                for (var pr: u32 = 0u; pr < npairs; pr = pr + 1u) {\n"
"                    let up = unpack2x16float(pde_words[base + pr * 64u]);\n"
"                    let c0 = pr * 2u;\n"
"                    let c1 = c0 + 1u;\n"
"                    if (cpde_mscan_keep(c0)) { my_peak = max(my_peak, abs(up.x)); }\n"
"                    if (c1 < mcfg.n_ch && cpde_mscan_keep(c1)) { my_peak = max(my_peak, abs(up.y)); }\n"
"                }\n"
"            } else {\n"
"                let base = pid * mcfg.n_ch * 64u + tid;\n"
"                for (var c: u32 = 0u; c < mcfg.n_ch; c = c + 1u) {\n"
"                    if (cpde_mscan_keep(c)) {\n"
"                        my_peak = max(my_peak, abs(bitcast<f32>(pde_words[base + c * 64u])));\n"
"                    }\n"
"                }\n"
"            }\n"
"            if (my_peak > mcfg.wake_eps) {\n"
"                let ox: i32 = select(select(0, 1, lid.x == 3u), -1, lid.x == 0u);\n"
"                let oy: i32 = select(select(0, 1, lid.y == 3u), -1, lid.y == 0u);\n"
"                let oz: i32 = select(select(0, 1, lid.z == 3u), -1, lid.z == 0u);\n"
"                if (ox != 0) { my_dil = my_dil | (1u << u32(13 + ox)); }\n"
"                if (oy != 0) { my_dil = my_dil | (1u << u32(13 + oy * 3)); }\n"
"                if (oz != 0) { my_dil = my_dil | (1u << u32(13 + oz * 9)); }\n"
"                if (ox != 0 && oy != 0) { my_dil = my_dil | (1u << u32(13 + ox + oy * 3)); }\n"
"                if (ox != 0 && oz != 0) { my_dil = my_dil | (1u << u32(13 + ox + oz * 9)); }\n"
"                if (oy != 0 && oz != 0) { my_dil = my_dil | (1u << u32(13 + oy * 3 + oz * 9)); }\n"
"            }\n"
"        }\n"
"    }\n"
"    sm_dil[tid]  = my_dil;\n"
"    sm_peak[tid] = my_peak;\n"
"    workgroupBarrier();\n"
"    if (tid < 32u) { sm_dil[tid] = sm_dil[tid] | sm_dil[tid + 32u]; sm_peak[tid] = max(sm_peak[tid], sm_peak[tid + 32u]); }\n"
"    workgroupBarrier();\n"
"    if (tid < 16u) { sm_dil[tid] = sm_dil[tid] | sm_dil[tid + 16u]; sm_peak[tid] = max(sm_peak[tid], sm_peak[tid + 16u]); }\n"
"    workgroupBarrier();\n"
"    if (tid < 8u)  { sm_dil[tid] = sm_dil[tid] | sm_dil[tid + 8u];  sm_peak[tid] = max(sm_peak[tid], sm_peak[tid + 8u]); }\n"
"    workgroupBarrier();\n"
"    if (tid < 4u)  { sm_dil[tid] = sm_dil[tid] | sm_dil[tid + 4u];  sm_peak[tid] = max(sm_peak[tid], sm_peak[tid + 4u]); }\n"
"    workgroupBarrier();\n"
"    if (tid < 2u)  { sm_dil[tid] = sm_dil[tid] | sm_dil[tid + 2u];  sm_peak[tid] = max(sm_peak[tid], sm_peak[tid + 2u]); }\n"
"    workgroupBarrier();\n"
"    if (tid == 0u && wid.x < mcfg.n_active) {\n"
"        var fdil: u32 = sm_dil[0] | sm_dil[1];\n"
"        let fpk:  f32 = max(sm_peak[0], sm_peak[1]);\n"
"        if ((mcfg.flags & 2u) != 0u) {\n"
"            fdil = fdil | bitcast<u32>(cpde_meta[wid.x * 2u + 0u]);\n"
"        }\n"
"        cpde_meta[wid.x * 2u + 0u] = bitcast<f32>(fdil);\n"
"        cpde_meta[wid.x * 2u + 1u] = fpk;\n"
"    }\n"
"}\n";

typedef struct CpdeAsyncUtil {
    int                 ready;
    uint32_t            ucfg_floats;
    WGPUBindGroupLayout bgl;
    WGPUPipelineLayout  pl;
    WGPUComputePipeline p_ellip;
    WGPUComputePipeline p_cdiv;
    WGPUComputePipeline p_cproj;
    WGPUComputePipeline p_mres;
    WGPUComputePipeline p_mcrs;
    WGPUComputePipeline p_mpro;
    WGPUBuffer          b_mg_meta;
    WGPUBuffer          b_ucfg[CPDE_MAX_UCFG];
    WGPUBindGroup       ubg_ab[CPDE_MAX_UCFG];
    WGPUBindGroup       ubg_ba[CPDE_MAX_UCFG];
    WGPUBindGroupLayout adv_bgl;
    WGPUPipelineLayout  adv_pl;
    WGPUComputePipeline p_adv;
    WGPUBuffer          b_mc_hat;
    WGPUBuffer          b_acfg[CPDE_MAX_ACFG];
    WGPUBindGroup       abg_sl_ab[CPDE_MAX_ACFG];
    WGPUBindGroup       abg_sl_ba[CPDE_MAX_ACFG];
    WGPUBindGroup       abg_mc1_ac[CPDE_MAX_ACFG];
    WGPUBindGroup       abg_mc1_bc[CPDE_MAX_ACFG];
    WGPUBindGroup       abg_mc2_acb[CPDE_MAX_ACFG];
    WGPUBindGroup       abg_mc2_bca[CPDE_MAX_ACFG];
    WGPUBindGroupLayout mscan_bgl;
    WGPUPipelineLayout  mscan_pl;
    WGPUComputePipeline p_mscan;
    WGPUBuffer          b_mscan_uni;
    WGPUBindGroup       mbg_a;
    WGPUBindGroup       mbg_b;
    float*              ucfg_scratch;
    CpdePipeOp          ops[CPDE_MAX_PIPE_OPS];
    int                 n_ops;
} CpdeAsyncUtil;

typedef struct CpdeAsyncAuxSolver {
    WGPUComputePipeline p_main;
    int                 owns_pipe;
    uint32_t            rk_stages;
    int                 solid_mask;
    int                 has_solid_mask;
    int                 n_params; /* -1 = use caller's n_params clamped to max_params; >= 0 = exact solver param_count */
} CpdeAsyncAuxSolver;

typedef struct CpdeAsyncPdeOpSlot {
    int           ready;
    int           bound_solver;
    uint32_t      rk_stages;
    uint32_t      cfg_floats;
    float*        cfg_scratch[3];
    WGPUBuffer    b_cfg[3];
    WGPUBindGroup bg_ab;
    WGPUBindGroup bg_ba;
    WGPUBindGroup bg_rk2_ba0;
    WGPUBindGroup bg_rk2_ab1;
    WGPUBindGroup cbg_ac;
    WGPUBindGroup bg_s0_ab;
    WGPUBindGroup bg_s1_bc;
    WGPUBindGroup bg_s2_ca;
    WGPUBindGroup cbg_bc;
    WGPUBindGroup bg_s0_ba;
    WGPUBindGroup bg_s1_ac;
    WGPUBindGroup bg_s2_cb;
} CpdeAsyncPdeOpSlot;

typedef struct CpdeCarpAsyncSess {
    WGPUComputePipeline p_main;
    WGPUComputePipeline p_copy;
    CpdeGatherPipeline  gather;
    CpdeAsyncSession    sess;
    CpdeAsyncUtil       util;
    int                 last_has_lifecycle;
    CpdeAsyncAuxSolver  solvers[CPDE_MAX_SOLVERS];
    int                 n_solvers;
    CpdeAsyncPdeOpSlot  pde_slots[CPDE_MAX_PIPE_OPS];
} CpdeCarpAsyncSess;

static void cpde_async_util_destroy(CpdeAsyncUtil* u) {
    if (!u) return;
    if (u->mbg_b)       wgpuBindGroupRelease(u->mbg_b);
    if (u->mbg_a)       wgpuBindGroupRelease(u->mbg_a);
    if (u->b_mscan_uni) wgpuBufferRelease(u->b_mscan_uni);
    if (u->p_mscan)     wgpuComputePipelineRelease(u->p_mscan);
    if (u->mscan_pl)    wgpuPipelineLayoutRelease(u->mscan_pl);
    if (u->mscan_bgl)   wgpuBindGroupLayoutRelease(u->mscan_bgl);
    for (int k = 0; k < CPDE_MAX_ACFG; k++) {
        if (u->abg_mc2_bca[k]) wgpuBindGroupRelease(u->abg_mc2_bca[k]);
        if (u->abg_mc2_acb[k]) wgpuBindGroupRelease(u->abg_mc2_acb[k]);
        if (u->abg_mc1_bc[k])  wgpuBindGroupRelease(u->abg_mc1_bc[k]);
        if (u->abg_mc1_ac[k])  wgpuBindGroupRelease(u->abg_mc1_ac[k]);
        if (u->abg_sl_ba[k])   wgpuBindGroupRelease(u->abg_sl_ba[k]);
        if (u->abg_sl_ab[k])   wgpuBindGroupRelease(u->abg_sl_ab[k]);
        if (u->b_acfg[k])      wgpuBufferRelease(u->b_acfg[k]);
    }
    if (u->b_mc_hat) wgpuBufferRelease(u->b_mc_hat);
    if (u->p_adv)    wgpuComputePipelineRelease(u->p_adv);
    if (u->adv_pl)   wgpuPipelineLayoutRelease(u->adv_pl);
    if (u->adv_bgl)  wgpuBindGroupLayoutRelease(u->adv_bgl);
    for (int k = 0; k < CPDE_MAX_UCFG; k++) {
        if (u->ubg_ba[k]) wgpuBindGroupRelease(u->ubg_ba[k]);
        if (u->ubg_ab[k]) wgpuBindGroupRelease(u->ubg_ab[k]);
        if (u->b_ucfg[k]) wgpuBufferRelease(u->b_ucfg[k]);
    }
    if (u->b_mg_meta) wgpuBufferRelease(u->b_mg_meta);
    if (u->p_mpro)    wgpuComputePipelineRelease(u->p_mpro);
    if (u->p_mcrs)    wgpuComputePipelineRelease(u->p_mcrs);
    if (u->p_mres)    wgpuComputePipelineRelease(u->p_mres);
    if (u->p_cproj)   wgpuComputePipelineRelease(u->p_cproj);
    if (u->p_cdiv)    wgpuComputePipelineRelease(u->p_cdiv);
    if (u->p_ellip)   wgpuComputePipelineRelease(u->p_ellip);
    if (u->pl)        wgpuPipelineLayoutRelease(u->pl);
    if (u->bgl)       wgpuBindGroupLayoutRelease(u->bgl);
    free(u->ucfg_scratch);
    memset(u, 0, sizeof(*u));
}

static int cpde_async_util_init(
    CpdeAsyncUtil* u,
    WGPUDevice dev,
    const CpdeAsyncSession* s,
    const char* ellip_wgsl,
    const char* cdiv_wgsl,
    const char* cproj_wgsl,
    const char* mres_wgsl,
    const char* mcrs_wgsl,
    const char* mpro_wgsl,
    const char* adv_wgsl
) {
    if (!u || !dev || !s || !ellip_wgsl || !cdiv_wgsl || !cproj_wgsl ||
        !mres_wgsl || !mcrs_wgsl || !mpro_wgsl) return 0;
    memset(u, 0, sizeof(*u));

    WGPUBindGroupLayoutEntry e[5];
    memset(e, 0, sizeof(e));
    e[0] = (WGPUBindGroupLayoutEntry){ .binding = 0, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
    e[1] = (WGPUBindGroupLayoutEntry){ .binding = 1, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
    e[2] = (WGPUBindGroupLayoutEntry){ .binding = 2, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
    e[3] = (WGPUBindGroupLayoutEntry){ .binding = 3, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
    e[4] = (WGPUBindGroupLayoutEntry){ .binding = 4, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
    WGPUBindGroupLayoutDescriptor bgld = { .entryCount = 5, .entries = e };
    u->bgl = wgpuDeviceCreateBindGroupLayout(dev, &bgld);
    if (!u->bgl) { cpde_async_util_destroy(u); return 0; }

    WGPUPipelineLayoutDescriptor pld = { .bindGroupLayoutCount = 1, .bindGroupLayouts = &u->bgl };
    u->pl = wgpuDeviceCreatePipelineLayout(dev, &pld);
    if (!u->pl) { cpde_async_util_destroy(u); return 0; }

    u->p_ellip = cpde_compile_pipe(dev, u->pl, ellip_wgsl, "cs_main");
    u->p_cdiv  = cpde_compile_pipe(dev, u->pl, cdiv_wgsl,  "cs_main");
    u->p_cproj = cpde_compile_pipe(dev, u->pl, cproj_wgsl, "cs_main");
    u->p_mres  = cpde_compile_pipe(dev, u->pl, mres_wgsl,  "cs_main");
    u->p_mcrs  = cpde_compile_pipe(dev, u->pl, mcrs_wgsl,  "cs_main");
    u->p_mpro  = cpde_compile_pipe(dev, u->pl, mpro_wgsl,  "cs_main");
    if (!u->p_ellip || !u->p_cdiv || !u->p_cproj || !u->p_mres || !u->p_mcrs || !u->p_mpro) {
        cpde_async_util_destroy(u);
        return 0;
    }

    uint32_t mwords = (s->pcap * 4u > s->ndir * 12u) ? (s->pcap * 4u) : (s->ndir * 12u);
    u->ucfg_floats  = 20u + 1112u + 65u * s->n_ch;
    u->b_mg_meta    = cpde_make_buf(dev, (uint64_t)mwords * 4ull, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    u->ucfg_scratch = (float*)calloc((size_t)u->ucfg_floats, sizeof(float));
    if (!u->b_mg_meta || !u->ucfg_scratch) {
        cpde_async_util_destroy(u);
        return 0;
    }

    for (int k = 0; k < CPDE_MAX_UCFG; k++) {
        u->b_ucfg[k] = cpde_make_buf(dev, (uint64_t)u->ucfg_floats * 4ull,
                                     WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
        if (!u->b_ucfg[k]) { cpde_async_util_destroy(u); return 0; }

        WGPUBindGroupEntry be[5];
        memset(be, 0, sizeof(be));
        be[0] = (WGPUBindGroupEntry){ .binding = 0, .buffer = u->b_ucfg[k], .offset = 0, .size = WGPU_WHOLE_SIZE };
        be[1] = (WGPUBindGroupEntry){ .binding = 1, .buffer = s->b_nav,     .offset = 0, .size = WGPU_WHOLE_SIZE };
        be[2] = (WGPUBindGroupEntry){ .binding = 2, .buffer = s->b_pa,      .offset = 0, .size = WGPU_WHOLE_SIZE };
        be[3] = (WGPUBindGroupEntry){ .binding = 3, .buffer = s->b_pb,      .offset = 0, .size = WGPU_WHOLE_SIZE };
        be[4] = (WGPUBindGroupEntry){ .binding = 4, .buffer = u->b_mg_meta, .offset = 0, .size = WGPU_WHOLE_SIZE };
        WGPUBindGroupDescriptor bgd = { .layout = u->bgl, .entryCount = 5, .entries = be };
        u->ubg_ab[k] = wgpuDeviceCreateBindGroup(dev, &bgd);

        be[2].buffer = s->b_pb;
        be[3].buffer = s->b_pa;
        u->ubg_ba[k] = wgpuDeviceCreateBindGroup(dev, &bgd);
        if (!u->ubg_ab[k] || !u->ubg_ba[k]) {
            cpde_async_util_destroy(u);
            return 0;
        }
    }

    WGPUBindGroupLayoutEntry me[4];
    memset(me, 0, sizeof(me));
    me[0] = (WGPUBindGroupLayoutEntry){ .binding = 0, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Uniform, .minBindingSize = 32 } };
    me[1] = (WGPUBindGroupLayoutEntry){ .binding = 1, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
    me[2] = (WGPUBindGroupLayoutEntry){ .binding = 2, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
    me[3] = (WGPUBindGroupLayoutEntry){ .binding = 3, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
    WGPUBindGroupLayoutDescriptor mbgld = { .entryCount = 4, .entries = me };
    u->mscan_bgl = wgpuDeviceCreateBindGroupLayout(dev, &mbgld);
    if (!u->mscan_bgl) { cpde_async_util_destroy(u); return 0; }

    WGPUPipelineLayoutDescriptor mpld = { .bindGroupLayoutCount = 1, .bindGroupLayouts = &u->mscan_bgl };
    u->mscan_pl = wgpuDeviceCreatePipelineLayout(dev, &mpld);
    u->p_mscan  = u->mscan_pl ? cpde_compile_pipe(dev, u->mscan_pl, k_cpde_meta_scan_wgsl, "cs_cpde_meta_scan") : NULL;
    u->b_mscan_uni = cpde_make_buf(dev, 32ull, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    if (!u->mscan_pl || !u->p_mscan || !u->b_mscan_uni) {
        cpde_async_util_destroy(u);
        return 0;
    }

    WGPUBindGroupEntry mbe[4];
    memset(mbe, 0, sizeof(mbe));
    mbe[0] = (WGPUBindGroupEntry){ .binding = 0, .buffer = u->b_mscan_uni, .offset = 0, .size = 32ull };
    mbe[1] = (WGPUBindGroupEntry){ .binding = 1, .buffer = s->b_nav,       .offset = 0, .size = WGPU_WHOLE_SIZE };
    mbe[2] = (WGPUBindGroupEntry){ .binding = 2, .buffer = s->b_pa,        .offset = 0, .size = WGPU_WHOLE_SIZE };
    mbe[3] = (WGPUBindGroupEntry){ .binding = 3, .buffer = s->b_meta,      .offset = 0, .size = WGPU_WHOLE_SIZE };
    WGPUBindGroupDescriptor mbgd = { .layout = u->mscan_bgl, .entryCount = 4, .entries = mbe };
    u->mbg_a = wgpuDeviceCreateBindGroup(dev, &mbgd);
    mbe[2].buffer = s->b_pb;
    u->mbg_b = wgpuDeviceCreateBindGroup(dev, &mbgd);
    if (!u->mbg_a || !u->mbg_b) {
        cpde_async_util_destroy(u);
        return 0;
    }

    if (adv_wgsl && adv_wgsl[0] != '\0') {
        WGPUBindGroupLayoutEntry ae[6];
        memset(ae, 0, sizeof(ae));
        ae[0] = (WGPUBindGroupLayoutEntry){ .binding = 0, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        ae[1] = (WGPUBindGroupLayoutEntry){ .binding = 1, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        ae[2] = (WGPUBindGroupLayoutEntry){ .binding = 2, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        ae[3] = (WGPUBindGroupLayoutEntry){ .binding = 3, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        ae[4] = (WGPUBindGroupLayoutEntry){ .binding = 4, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
        ae[5] = (WGPUBindGroupLayoutEntry){ .binding = 5, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
        WGPUBindGroupLayoutDescriptor abgld = { .entryCount = 6, .entries = ae };
        u->adv_bgl = wgpuDeviceCreateBindGroupLayout(dev, &abgld);
        if (!u->adv_bgl) { cpde_async_util_destroy(u); return 0; }

        WGPUPipelineLayoutDescriptor apld = { .bindGroupLayoutCount = 1, .bindGroupLayouts = &u->adv_bgl };
        u->adv_pl = wgpuDeviceCreatePipelineLayout(dev, &apld);
        u->p_adv  = u->adv_pl ? cpde_compile_pipe(dev, u->adv_pl, adv_wgsl, "cs_main") : NULL;
        if (!u->adv_pl || !u->p_adv) { cpde_async_util_destroy(u); return 0; }

        WGPUBuffer hat_buf = s->b_pc;
        if (!hat_buf) {
            u->b_mc_hat = cpde_make_buf(dev, (uint64_t)s->field_words * 4ull,
                                        WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc);
            if (!u->b_mc_hat) { cpde_async_util_destroy(u); return 0; }
            hat_buf = u->b_mc_hat;
        }

        for (int k = 0; k < CPDE_MAX_ACFG; k++) {
            u->b_acfg[k] = cpde_make_buf(dev, (uint64_t)u->ucfg_floats * 4ull,
                                         WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
            if (!u->b_acfg[k]) { cpde_async_util_destroy(u); return 0; }

            WGPUBindGroupEntry abe[6];
            memset(abe, 0, sizeof(abe));
            abe[0] = (WGPUBindGroupEntry){ .binding = 0, .buffer = u->b_acfg[k], .offset = 0, .size = WGPU_WHOLE_SIZE };
            abe[1] = (WGPUBindGroupEntry){ .binding = 1, .buffer = s->b_nav,     .offset = 0, .size = WGPU_WHOLE_SIZE };
            abe[5] = (WGPUBindGroupEntry){ .binding = 5, .buffer = s->b_meta,    .offset = 0, .size = WGPU_WHOLE_SIZE };
            WGPUBindGroupDescriptor abgd = { .layout = u->adv_bgl, .entryCount = 6, .entries = abe };

            /* 1-Pass Semi-Lagrangian: A -> B and B -> A */
            abe[2] = (WGPUBindGroupEntry){ .binding = 2, .buffer = s->b_pa, .offset = 0, .size = WGPU_WHOLE_SIZE };
            abe[3] = (WGPUBindGroupEntry){ .binding = 3, .buffer = s->b_pa, .offset = 0, .size = WGPU_WHOLE_SIZE };
            abe[4] = (WGPUBindGroupEntry){ .binding = 4, .buffer = s->b_pb, .offset = 0, .size = WGPU_WHOLE_SIZE };
            u->abg_sl_ab[k] = wgpuDeviceCreateBindGroup(dev, &abgd);

            abe[2].buffer = s->b_pb; abe[3].buffer = s->b_pb; abe[4].buffer = s->b_pa;
            u->abg_sl_ba[k] = wgpuDeviceCreateBindGroup(dev, &abgd);

            /* BFECC/MacCormack Pass 2: (A, B) -> hat and (B, A) -> hat */
            abe[2].buffer = s->b_pa; abe[3].buffer = s->b_pb; abe[4].buffer = hat_buf;
            u->abg_mc1_ac[k] = wgpuDeviceCreateBindGroup(dev, &abgd);

            abe[2].buffer = s->b_pb; abe[3].buffer = s->b_pa; abe[4].buffer = hat_buf;
            u->abg_mc1_bc[k] = wgpuDeviceCreateBindGroup(dev, &abgd);

            /* BFECC/MacCormack Pass 3: (A, hat) -> B and (B, hat) -> A */
            abe[2].buffer = s->b_pa; abe[3].buffer = hat_buf; abe[4].buffer = s->b_pb;
            u->abg_mc2_acb[k] = wgpuDeviceCreateBindGroup(dev, &abgd);

            abe[2].buffer = s->b_pb; abe[3].buffer = hat_buf; abe[4].buffer = s->b_pa;
            u->abg_mc2_bca[k] = wgpuDeviceCreateBindGroup(dev, &abgd);

            if (!u->abg_sl_ab[k] || !u->abg_sl_ba[k] ||
                !u->abg_mc1_ac[k] || !u->abg_mc1_bc[k] ||
                !u->abg_mc2_acb[k] || !u->abg_mc2_bca[k]) {
                cpde_async_util_destroy(u);
                return 0;
            }
        }
    }

    u->ready = 1;
    return 1;
}

static inline void cpde_pack_util_cfg_c(
    float* cfg, uint32_t n_ch, int bdim, int wall_mode, double cell_h, double dt, double wake_eps,
    int na, int pcap,
    double p8, double p9, double p10, double p11, double p12, double p13, double p14, double p15,
    float rb_or_sweeps,
    const float* mat_lut, const float* fold_pal, const float* solid_amb,
    const float* wall_kin, int n_wkin,
    double fold_eps, int solid_ch_mask
) {
    uint32_t ntot = 20u + 1112u + 65u * n_ch;
    memset(cfg, 0, (size_t)ntot * sizeof(float));
    cfg[0]  = (float)bdim;
    cfg[1]  = (float)wall_mode;
    cfg[2]  = (float)cell_h;
    cfg[3]  = (float)dt;
    cfg[4]  = (float)wake_eps;
    cfg[5]  = (float)na;
    cfg[6]  = (float)pcap;
    cfg[7]  = 0.0f;
    cfg[8]  = (float)p8;
    cfg[9]  = (float)p9;
    cfg[10] = (float)p10;
    cfg[11] = (float)p11;
    cfg[12] = (float)p12;
    cfg[13] = (float)p13;
    cfg[14] = (float)p14;
    cfg[15] = (float)p15;
    cfg[16] = rb_or_sweeps;
    if (mat_lut) memcpy(cfg + 20u, mat_lut, 1024u * sizeof(float));
    cfg[1044u] = (float)fold_eps;
    cfg[1045u] = (solid_ch_mask < 0) ? -1.0f : (float)(solid_ch_mask & 0xFFFF);
    if (mat_lut) {
        cfg[1046u] = mat_lut[1024];
        cfg[1047u] = mat_lut[1025];
        cfg[1048u] = mat_lut[1026];
    }
    int nw = (n_wkin < 0) ? 0 : ((n_wkin > 8) ? 8 : n_wkin);
    cfg[1049u] = (float)nw;
    cfg[1050u] = (solid_ch_mask < 0) ? -1.0f : (float)((solid_ch_mask >> 16) & 0x7FFF);
    if (wall_kin && nw > 0) {
        memcpy(cfg + 1052u, wall_kin, (size_t)(nw * 10) * sizeof(float));
    }
    if (solid_amb && n_ch > 0u) memcpy(cfg + 1132u,        solid_amb, (size_t)n_ch * sizeof(float));
    if (fold_pal && n_ch > 0u)  memcpy(cfg + 1132u + n_ch, fold_pal,  (size_t)(64u * n_ch) * sizeof(float));
}

static void cpde_async_encode_mg_vcycles(
    CpdeAsyncSession* s,
    const CpdeAsyncUtil* u,
    WGPUComputePassEncoder cpass,
    uint32_t na,
    int slot_red,
    int slot_blk,
    int slot_crs,
    int vcycles,
    int smooth_sweeps
) {
    int nv    = (vcycles > 1) ? vcycles : 1;
    int npost = (smooth_sweeps > 1) ? smooth_sweeps : 3;
    for (int vc = 0; vc < nv; vc++) {
        wgpuComputePassEncoderSetPipeline(cpass, u->p_ellip);
        for (int pre = 0; pre < 2; pre++) {
            wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? u->ubg_ab[slot_red] : u->ubg_ba[slot_red], 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            s->gpu_ping ^= 1;
            wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? u->ubg_ab[slot_blk] : u->ubg_ba[slot_blk], 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            s->gpu_ping ^= 1;
        }
        wgpuComputePassEncoderSetPipeline(cpass, u->p_mres);
        wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? u->ubg_ab[slot_red] : u->ubg_ba[slot_red], 0, NULL);
        wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);

        wgpuComputePassEncoderSetPipeline(cpass, u->p_mcrs);
        wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? u->ubg_ab[slot_crs] : u->ubg_ba[slot_crs], 0, NULL);
        wgpuComputePassEncoderDispatchWorkgroups(cpass, 1u, 1u, 1u);

        wgpuComputePassEncoderSetPipeline(cpass, u->p_mpro);
        wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? u->ubg_ab[slot_red] : u->ubg_ba[slot_red], 0, NULL);
        wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
        s->gpu_ping ^= 1;

        wgpuComputePassEncoderSetPipeline(cpass, u->p_ellip);
        for (int pst = 0; pst < npost; pst++) {
            wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? u->ubg_ab[slot_red] : u->ubg_ba[slot_red], 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            s->gpu_ping ^= 1;
            wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? u->ubg_ab[slot_blk] : u->ubg_ba[slot_blk], 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            s->gpu_ping ^= 1;
        }
    }
}

static void cpde_async_pde_slot_destroy(CpdeAsyncPdeOpSlot* sl) {
    if (!sl) return;
    if (sl->bg_s2_cb)   wgpuBindGroupRelease(sl->bg_s2_cb);
    if (sl->bg_s1_ac)   wgpuBindGroupRelease(sl->bg_s1_ac);
    if (sl->bg_s0_ba)   wgpuBindGroupRelease(sl->bg_s0_ba);
    if (sl->cbg_bc)     wgpuBindGroupRelease(sl->cbg_bc);
    if (sl->bg_s2_ca)   wgpuBindGroupRelease(sl->bg_s2_ca);
    if (sl->bg_s1_bc)   wgpuBindGroupRelease(sl->bg_s1_bc);
    if (sl->bg_s0_ab)   wgpuBindGroupRelease(sl->bg_s0_ab);
    if (sl->cbg_ac)     wgpuBindGroupRelease(sl->cbg_ac);
    if (sl->bg_rk2_ab1) wgpuBindGroupRelease(sl->bg_rk2_ab1);
    if (sl->bg_rk2_ba0) wgpuBindGroupRelease(sl->bg_rk2_ba0);
    if (sl->bg_ba)      wgpuBindGroupRelease(sl->bg_ba);
    if (sl->bg_ab)      wgpuBindGroupRelease(sl->bg_ab);
    for (int k = 0; k < 3; k++) {
        if (sl->b_cfg[k]) wgpuBufferRelease(sl->b_cfg[k]);
        free(sl->cfg_scratch[k]);
    }
    memset(sl, 0, sizeof(*sl));
}

static int cpde_async_pde_slot_ensure(
    WGPUContext* ctx,
    CpdeCarpAsyncSess* cs,
    CpdeAsyncPdeOpSlot* sl,
    int sidx
) {
    if (!ctx || !ctx->device || !cs || !sl || sidx < 0 || sidx >= cs->n_solvers) return 0;
    const CpdeAsyncAuxSolver* sv = &cs->solvers[sidx];
    CpdeAsyncSession* s = &cs->sess;
    uint32_t rks = sv->rk_stages;
    uint32_t mp  = (sv->n_params >= 0) ? (uint32_t)sv->n_params : s->max_params;
    uint32_t cfl = 8u + mp + 1116u + 65u * s->n_ch;
    if (sl->ready && sl->bound_solver == sidx && sl->rk_stages == rks && sl->cfg_floats >= cfl) {
        return 1;
    }
    cpde_async_pde_slot_destroy(sl);
    if (rks == 3u && (!cs->p_copy || !s->b_pc)) return 0;

    WGPUBufferUsage su = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;
    sl->bound_solver = sidx;
    sl->rk_stages    = rks;
    sl->cfg_floats   = cfl;
    for (uint32_t k = 0u; k < rks; k++) {
        sl->b_cfg[k]       = cpde_make_buf(ctx->device, (uint64_t)cfl * 4ull, su);
        sl->cfg_scratch[k] = (float*)calloc((size_t)cfl, sizeof(float));
        if (!sl->b_cfg[k] || !sl->cfg_scratch[k]) {
            cpde_async_pde_slot_destroy(sl);
            return 0;
        }
    }
    if (rks == 1u) {
        sl->bg_ab = cpde_bg5(ctx, sv->p_main, sl->b_cfg[0], s->b_nav, s->b_pa, s->b_pb, s->b_meta);
        sl->bg_ba = cpde_bg5(ctx, sv->p_main, sl->b_cfg[0], s->b_nav, s->b_pb, s->b_pa, s->b_meta);
        if (!sl->bg_ab || !sl->bg_ba) { cpde_async_pde_slot_destroy(sl); return 0; }
    } else if (rks == 2u) {
        sl->bg_ab      = cpde_bg5(ctx, sv->p_main, sl->b_cfg[0], s->b_nav, s->b_pa, s->b_pb, s->b_meta);
        sl->bg_ba      = cpde_bg5(ctx, sv->p_main, sl->b_cfg[1], s->b_nav, s->b_pb, s->b_pa, s->b_meta);
        sl->bg_rk2_ba0 = cpde_bg5(ctx, sv->p_main, sl->b_cfg[0], s->b_nav, s->b_pb, s->b_pa, s->b_meta);
        sl->bg_rk2_ab1 = cpde_bg5(ctx, sv->p_main, sl->b_cfg[1], s->b_nav, s->b_pa, s->b_pb, s->b_meta);
        if (!sl->bg_ab || !sl->bg_ba || !sl->bg_rk2_ba0 || !sl->bg_rk2_ab1) {
            cpde_async_pde_slot_destroy(sl);
            return 0;
        }
    } else {
        sl->cbg_ac   = cpde_bg5(ctx, cs->p_copy, sl->b_cfg[0], s->b_nav, s->b_pa, s->b_pc, s->b_meta);
        sl->bg_s0_ab = cpde_bg5(ctx, sv->p_main, sl->b_cfg[0], s->b_nav, s->b_pa, s->b_pb, s->b_meta);
        sl->bg_s1_bc = cpde_bg5(ctx, sv->p_main, sl->b_cfg[1], s->b_nav, s->b_pb, s->b_pc, s->b_meta);
        sl->bg_s2_ca = cpde_bg5(ctx, sv->p_main, sl->b_cfg[2], s->b_nav, s->b_pc, s->b_pa, s->b_meta);
        sl->cbg_bc   = cpde_bg5(ctx, cs->p_copy, sl->b_cfg[0], s->b_nav, s->b_pb, s->b_pc, s->b_meta);
        sl->bg_s0_ba = cpde_bg5(ctx, sv->p_main, sl->b_cfg[0], s->b_nav, s->b_pb, s->b_pa, s->b_meta);
        sl->bg_s1_ac = cpde_bg5(ctx, sv->p_main, sl->b_cfg[1], s->b_nav, s->b_pa, s->b_pc, s->b_meta);
        sl->bg_s2_cb = cpde_bg5(ctx, sv->p_main, sl->b_cfg[2], s->b_nav, s->b_pc, s->b_pb, s->b_meta);
        if (!sl->cbg_ac || !sl->bg_s0_ab || !sl->bg_s1_bc || !sl->bg_s2_ca ||
            !sl->cbg_bc || !sl->bg_s0_ba || !sl->bg_s1_ac || !sl->bg_s2_cb) {
            cpde_async_pde_slot_destroy(sl);
            return 0;
        }
    }
    sl->ready = 1;
    return 1;
}

static inline void cpde_async_encode_pde_slot(
    CpdeAsyncSession* s,
    WGPUComputePipeline p_main,
    WGPUComputePipeline p_copy,
    const CpdeAsyncPdeOpSlot* sl,
    WGPUComputePassEncoder cpass,
    uint32_t na,
    int n_steps
) {
    if (!s || !sl || !sl->ready || !p_main || !cpass || n_steps <= 0 || na == 0u) return;
    if (sl->rk_stages == 1u) {
        wgpuComputePassEncoderSetPipeline(cpass, p_main);
        for (int step = 0; step < n_steps; step++) {
            wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? sl->bg_ab : sl->bg_ba, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            s->gpu_ping ^= 1;
        }
    } else if (sl->rk_stages == 2u) {
        wgpuComputePassEncoderSetPipeline(cpass, p_main);
        for (int step = 0; step < n_steps; step++) {
            WGPUBindGroup bg0 = (s->gpu_ping == 0) ? sl->bg_ab : sl->bg_rk2_ba0;
            WGPUBindGroup bg1 = (s->gpu_ping == 0) ? sl->bg_ba : sl->bg_rk2_ab1;
            wgpuComputePassEncoderSetBindGroup(cpass, 0, bg0, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, bg1, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
        }
    } else {
        for (int step = 0; step < n_steps; step++) {
            wgpuComputePassEncoderSetPipeline(cpass, p_copy);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? sl->cbg_ac : sl->cbg_bc, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);

            wgpuComputePassEncoderSetPipeline(cpass, p_main);
            if (s->gpu_ping == 0) {
                wgpuComputePassEncoderSetBindGroup(cpass, 0, sl->bg_s0_ab, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, sl->bg_s1_bc, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, sl->bg_s2_ca, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            } else {
                wgpuComputePassEncoderSetBindGroup(cpass, 0, sl->bg_s0_ba, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, sl->bg_s1_ac, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, sl->bg_s2_cb, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            }
        }
    }
}

static void cpde_carp_async_destroy(WGPUContext* ctx, CpdeCarpAsyncSess* cs) {
    if (!cs) return;
    for (int i = 0; i < CPDE_MAX_PIPE_OPS; i++) {
        cpde_async_pde_slot_destroy(&cs->pde_slots[i]);
    }
    for (int i = 1; i < cs->n_solvers; i++) {
        if (cs->solvers[i].owns_pipe && cs->solvers[i].p_main) {
            wgpuComputePipelineRelease(cs->solvers[i].p_main);
        }
    }
    cpde_async_util_destroy(&cs->util);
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
    cs->last_has_lifecycle = 1;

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
    cs->solvers[0].p_main         = cs->p_main;
    cs->solvers[0].owns_pipe      = 0;
    cs->solvers[0].rk_stages      = cs->sess.rk_stages;
    cs->solvers[0].solid_mask     = 0;
    cs->solvers[0].has_solid_mask = 0;
    cs->solvers[0].n_params       = -1;
    cs->n_solvers                 = 1;
    return cs;
}

static CpdeCarpAsyncSess* cpde_carp_async_create_pipeline(
    WGPUContext* ctx,
    const char* main_wgsl,
    const char* copy_wgsl,
    const char* ellip_wgsl,
    const char* cdiv_wgsl,
    const char* cproj_wgsl,
    const char* mres_wgsl,
    const char* mcrs_wgsl,
    const char* mpro_wgsl,
    const char* adv_wgsl,
    int has_util,
    int bdim,
    int pcap,
    int n_ch,
    int max_params,
    int is_f16,
    int rk_stages,
    int readback_fields
) {
    CpdeCarpAsyncSess* cs = cpde_carp_async_create(
        ctx, main_wgsl, copy_wgsl, bdim, pcap, n_ch, max_params, is_f16, rk_stages, readback_fields);
    if (!cs) return NULL;
    if (has_util) {
        if (!cpde_async_util_init(&cs->util, ctx->device, &cs->sess,
                                  ellip_wgsl, cdiv_wgsl, cproj_wgsl,
                                  mres_wgsl, mcrs_wgsl, mpro_wgsl, adv_wgsl)) {
            cpde_carp_async_destroy(ctx, cs);
            return NULL;
        }
    }
    return cs;
}

static inline void cpde_carp_async_clear_ops(CpdeCarpAsyncSess* cs) {
    if (cs) cs->util.n_ops = 0;
}

static inline void cpde_carp_async_add_op(
    CpdeCarpAsyncSess* cs,
    int kind,
    int i0, int i1, int i2, int i3, int i4, int i5, int i6,
    double d0, double d1, double d2
) {
    if (!cs || cs->util.n_ops >= CPDE_MAX_PIPE_OPS) return;
    CpdePipeOp* op = &cs->util.ops[cs->util.n_ops++];
    op->kind = kind;
    op->i0 = i0; op->i1 = i1; op->i2 = i2; op->i3 = i3;
    op->i4 = i4; op->i5 = i5; op->i6 = i6;
    op->d0 = d0; op->d1 = d1; op->d2 = d2;
}

static inline void cpde_carp_async_reset(CpdeCarpAsyncSess* cs, int new_epoch) {
    if (cs) cpde_async_session_reset(&cs->sess, new_epoch);
}

static inline void cpde_carp_async_set_origin(CpdeCarpAsyncSess* cs, double ox, double oy, double oz) {
    if (!cs) return;
    cs->sess.orig_xyz[0] = (float)ox;
    cs->sess.orig_xyz[1] = (float)oy;
    cs->sess.orig_xyz[2] = (float)oz;
    cs->sess.orig_xyz[3] = 0.0f;
}

static inline void cpde_carp_async_set_primary_meta(CpdeCarpAsyncSess* cs, int solid_mask, int n_params) {
    if (!cs || cs->n_solvers < 1) return;
    cs->solvers[0].solid_mask     = solid_mask;
    cs->solvers[0].has_solid_mask = 1;
    cs->solvers[0].n_params       = n_params;
}

static int cpde_carp_async_add_solver(
    WGPUContext* ctx,
    CpdeCarpAsyncSess* cs,
    const char* wgsl_src,
    const char* copy_wgsl,
    int rk_stages,
    int solid_mask,
    int n_params
) {
    if (!ctx || !ctx->device || !cs || !wgsl_src || cs->n_solvers >= CPDE_MAX_SOLVERS) return -1;
    int rks = (rk_stages >= 3) ? 3 : ((rk_stages == 2) ? 2 : 1);
    if (rks == 3) {
        if (!cs->p_copy) {
            if (!copy_wgsl || copy_wgsl[0] == '\0') return -1;
            cs->p_copy = wgpu_create_compute_pipeline(ctx, copy_wgsl, "cs_main");
            if (!cs->p_copy) return -1;
            cs->sess.p_copy = cs->p_copy;
        }
        if (!cs->sess.b_pc) {
            WGPUBufferUsage su = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;
            cs->sess.b_pc = cpde_make_buf(ctx->device, (uint64_t)cs->sess.field_words * 4ull, su);
            if (!cs->sess.b_pc) return -1;
        }
    }
    WGPUComputePipeline pipe = wgpu_create_compute_pipeline(ctx, wgsl_src, "cs_main");
    if (!pipe) return -1;
    int idx = cs->n_solvers++;
    cs->solvers[idx].p_main         = pipe;
    cs->solvers[idx].owns_pipe      = 1;
    cs->solvers[idx].rk_stages      = (uint32_t)rks;
    cs->solvers[idx].solid_mask     = solid_mask;
    cs->solvers[idx].has_solid_mask = 1;
    cs->solvers[idx].n_params       = n_params;
    return idx;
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

static inline int cpde_carp_async_last_has_lifecycle(const CpdeCarpAsyncSess* cs) {
    return cs ? cs->last_has_lifecycle : 1;
}

/* Submit an entire multi-substep burst + compact gather + non-blocking `MapRead` in ONE `WGPUCommandEncoder`! */
static int cpde_carp_async_submit_burst(
    WGPUContext* ctx,
    CpdeCarpAsyncSess* cs,
    const uint32_t* dir,
    const uint32_t* hdr,
    const uint8_t* mat_pool,
    const uint8_t* sdf_pool,
    const void* cpu_words,
    const float* mat_lut,
    const float* fold_pal,
    const float* solid_amb,
    const float* wall_kin,
    int n_wkin,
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
        &cs->sess, ctx->queue, dir, hdr, mat_pool, sdf_pool, cpu_words,
        mat_lut, fold_pal, solid_amb, wall_kin, n_wkin,
        wall_mode, cell_h, wake_eps, fold_eps, solid_ch_mask,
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

/* Submit an entire multi-stage `defpipeline` (explicit RK1/2/3 + GPU Galerkin Multigrid + Chorin + IMEX +
 * compact active-brick gather + non-blocking `MapRead`) inside ONE single `WGPUCommandEncoder`! */
static int cpde_carp_async_submit_pipeline(
    WGPUContext* ctx,
    CpdeCarpAsyncSess* cs,
    const uint32_t* dir,
    const uint32_t* hdr,
    const uint8_t* mat_pool,
    const uint8_t* sdf_pool,
    const void* cpu_words,
    const float* mat_lut,
    const float* fold_pal,
    const float* solid_amb,
    const float* wall_kin,
    int n_wkin,
    int wall_mode,
    double cell_h,
    double wake_eps,
    double fold_eps,
    int solid_ch_mask,
    const double* params,
    int n_params,
    double dt,
    const int* unf_slots,
    int n_unf,
    int force_all,
    int epoch
) {
    if (!ctx || !ctx->device || !ctx->queue || !cs || cs->util.n_ops <= 0 || dt <= 0.0) return 0;
    CpdeAsyncSession* s = &cs->sess;
    CpdeAsyncUtil*    u = &cs->util;
    WGPUQueue     queue = ctx->queue;
    s->epoch = epoch;

    int na = cpde_async_session_sync_inputs(s, queue, dir, hdr, mat_pool, sdf_pool, cpu_words,
                                            unf_slots, n_unf, force_all, 1);
    if (na <= 0) {
        s->queued_steps = 0;
        s->queued_na    = 0;
        return 0;
    }

    int has_pde          = 0;
    int has_adv          = 0;
    int util_after_pde   = 0;
    int32_t skip_chs[3]  = { -1, -1, -1 };
    int n_skip           = 0;
    uint64_t ucfg_bytes  = (uint64_t)u->ucfg_floats * 4ull;
    int ucfg_used        = 0;
    int acfg_used        = 0;
    int op_slot[CPDE_MAX_PIPE_OPS];
    int adv_slot[CPDE_MAX_PIPE_OPS];
    memset(op_slot, 0, sizeof(op_slot));
    memset(adv_slot, 0, sizeof(adv_slot));

    for (int i = 0; i < u->n_ops; i++) {
        const CpdePipeOp* op = &u->ops[i];
        if (op->kind == CPDE_OP_STEP_PDE) {
            if (op->i0 > 0) {
                int sidx = (op->i1 >= 0 && op->i1 < cs->n_solvers) ? op->i1 : 0;
                CpdeAsyncPdeOpSlot* psl = &cs->pde_slots[i];
                if (!cpde_async_pde_slot_ensure(ctx, cs, psl, sidx)) return 0;
                const CpdeAsyncAuxSolver* sv = &cs->solvers[sidx];
                double dt_scale = (op->d0 > 0.0) ? op->d0 : 1.0;
                double dt_op    = dt * dt_scale;
                int smask       = sv->has_solid_mask ? sv->solid_mask : solid_ch_mask;
                int poff_p      = (op->i2 > 0) ? op->i2 : 0;
                int req_np      = (sv->n_params >= 0)
                                ? sv->n_params
                                : ((n_params < 0) ? 0 : ((n_params > (int)s->max_params) ? (int)s->max_params : n_params));
                double p_buf[64];
                const double* p_ptr = NULL;
                if (req_np > 0) {
                    int nlim = (req_np > 64) ? 64 : req_np;
                    for (int pk = 0; pk < nlim; pk++) {
                        int src_i = poff_p + pk;
                        p_buf[pk] = (params && src_i >= 0 && src_i < n_params) ? params[src_i] : 0.0;
                    }
                    p_ptr  = p_buf;
                    req_np = nlim;
                }
                uint32_t n_cfg = cpde_pack_cfg(psl->cfg_scratch[0], s->n_ch, (int)s->bdim, wall_mode, cell_h, dt_op, wake_eps, na,
                                               (int)s->pcap, 0.0f, p_ptr, req_np, mat_lut, fold_pal, solid_amb,
                                               wall_kin, n_wkin, fold_eps, smask);
                if (n_cfg + 4u <= psl->cfg_floats) {
                    memcpy(psl->cfg_scratch[0] + n_cfg, s->orig_xyz, 4u * sizeof(float));
                    n_cfg += 4u;
                }
                wgpuQueueWriteBuffer(queue, psl->b_cfg[0], 0ull, psl->cfg_scratch[0], (uint64_t)n_cfg * 4ull);
                if (psl->rk_stages == 2u) {
                    memcpy(psl->cfg_scratch[1], psl->cfg_scratch[0], (size_t)n_cfg * sizeof(float));
                    psl->cfg_scratch[1][7] = 0.5f;
                    wgpuQueueWriteBuffer(queue, psl->b_cfg[1], 0ull, psl->cfg_scratch[1], (uint64_t)n_cfg * 4ull);
                } else if (psl->rk_stages == 3u) {
                    memcpy(psl->cfg_scratch[1], psl->cfg_scratch[0], (size_t)n_cfg * sizeof(float));
                    memcpy(psl->cfg_scratch[2], psl->cfg_scratch[0], (size_t)n_cfg * sizeof(float));
                    psl->cfg_scratch[1][7] = 0.25f;
                    psl->cfg_scratch[2][7] = (float)(2.0 / 3.0);
                    wgpuQueueWriteBuffer(queue, psl->b_cfg[1], 0ull, psl->cfg_scratch[1], (uint64_t)n_cfg * 4ull);
                    wgpuQueueWriteBuffer(queue, psl->b_cfg[2], 0ull, psl->cfg_scratch[2], (uint64_t)n_cfg * 4ull);
                }
                has_pde        = 1;
                util_after_pde = 0;
            }
        } else if (op->kind == CPDE_OP_ADVECT_SL) {
            if (!u->ready || !u->p_adv || acfg_used + 1 > CPDE_MAX_ACFG) return 0;
            double merge_m = (has_pde || has_adv) ? 1.0 : 0.0;
            double m_lo    = (op->i3 < 0) ? -1.0 : (double)(op->i3 & 0xFFFF);
            double m_hi    = (op->i3 < 0) ? -1.0 : (double)((op->i3 >> 16) & 0x7FFF);
            has_adv        = 1;
            util_after_pde = 0;
            adv_slot[i]    = acfg_used;
            cpde_pack_util_cfg_c(u->ucfg_scratch, s->n_ch, (int)s->bdim, wall_mode, cell_h, dt, wake_eps, na, (int)s->pcap,
                                 (double)s->n_ch, (double)op->i0, (double)op->i1, (double)op->i2,
                                 m_lo, 0.0, merge_m, m_hi, -1.0f,
                                 mat_lut, fold_pal, solid_amb, wall_kin, n_wkin, fold_eps, solid_ch_mask);
            wgpuQueueWriteBuffer(queue, u->b_acfg[acfg_used], 0ull, u->ucfg_scratch, ucfg_bytes);
            acfg_used += 1;
        } else if (op->kind == CPDE_OP_ADVECT_MACCORMACK) {
            if (!u->ready || !u->p_adv || acfg_used + 3 > CPDE_MAX_ACFG) return 0;
            double merge_m = (has_pde || has_adv) ? 1.0 : 0.0;
            double m_lo    = (op->i3 < 0) ? -1.0 : (double)(op->i3 & 0xFFFF);
            double m_hi    = (op->i3 < 0) ? -1.0 : (double)((op->i3 >> 16) & 0x7FFF);
            has_adv        = 1;
            util_after_pde = 0;
            adv_slot[i]    = acfg_used;
            for (int pm = 1; pm <= 3; pm++) {
                cpde_pack_util_cfg_c(u->ucfg_scratch, s->n_ch, (int)s->bdim, wall_mode, cell_h, dt, wake_eps, na, (int)s->pcap,
                                     (double)s->n_ch, (double)op->i0, (double)op->i1, (double)op->i2,
                                     m_lo, (double)pm, (pm == 3) ? merge_m : 0.0, m_hi, -1.0f,
                                     mat_lut, fold_pal, solid_amb, wall_kin, n_wkin, fold_eps, solid_ch_mask);
                wgpuQueueWriteBuffer(queue, u->b_acfg[acfg_used + (pm - 1)], 0ull, u->ucfg_scratch, ucfg_bytes);
            }
            acfg_used += 3;
        } else if (op->kind == CPDE_OP_HELMHOLTZ_MG) {
            if (!u->ready || ucfg_used + 3 > CPDE_MAX_UCFG) return 0;
            util_after_pde = 1;
            op_slot[i] = ucfg_used;
            const float rbs[3] = { 0.0f, 1.0f, 160.0f };
            for (int m = 0; m < 3; m++) {
                cpde_pack_util_cfg_c(u->ucfg_scratch, s->n_ch, (int)s->bdim, wall_mode, cell_h, 0.0, wake_eps, na, (int)s->pcap,
                                     (double)s->n_ch, (double)op->i0, (double)op->i1, (double)op->i2,
                                     (double)op->i3, op->d0, op->d1, op->d2, rbs[m],
                                     mat_lut, fold_pal, solid_amb, wall_kin, n_wkin, fold_eps, solid_ch_mask);
                wgpuQueueWriteBuffer(queue, u->b_ucfg[ucfg_used + m], 0ull, u->ucfg_scratch, ucfg_bytes);
            }
            ucfg_used += 3;
        } else if (op->kind == CPDE_OP_DIFFUSE_IMEX_MG) {
            if (!u->ready || ucfg_used + 4 > CPDE_MAX_UCFG) return 0;
            util_after_pde = 1;
            if (op->i1 >= 0 && n_skip < 3) skip_chs[n_skip++] = (int32_t)op->i1;
            op_slot[i] = ucfg_used;
            double cscale_dt = op->d0 * (dt > 0.0 ? dt : 0.0);
            const float rbs[4] = { 2.0f, 0.0f, 1.0f, 160.0f };
            for (int m = 0; m < 4; m++) {
                cpde_pack_util_cfg_c(u->ucfg_scratch, s->n_ch, (int)s->bdim, wall_mode, cell_h, 0.0, wake_eps, na, (int)s->pcap,
                                     (double)s->n_ch, (double)op->i0, (double)op->i1, -1.0,
                                     (double)op->i2, 1.0, cscale_dt, op->d1, rbs[m],
                                     mat_lut, fold_pal, solid_amb, wall_kin, n_wkin, fold_eps, solid_ch_mask);
                wgpuQueueWriteBuffer(queue, u->b_ucfg[ucfg_used + m], 0ull, u->ucfg_scratch, ucfg_bytes);
            }
            ucfg_used += 4;
        } else if (op->kind == CPDE_OP_CHORIN_MG) {
            if (!u->ready || ucfg_used + 4 > CPDE_MAX_UCFG) return 0;
            util_after_pde = 1;
            if (op->i4 >= 0 && n_skip < 3) skip_chs[n_skip++] = (int32_t)op->i4;
            op_slot[i] = ucfg_used;
            cpde_pack_util_cfg_c(u->ucfg_scratch, s->n_ch, (int)s->bdim, wall_mode, cell_h, dt, wake_eps, na, (int)s->pcap,
                                 (double)s->n_ch, (double)op->i0, (double)op->i1, (double)op->i2,
                                 (double)op->i3, (double)op->i4, 0.0, 0.0, -1.0f,
                                 mat_lut, fold_pal, solid_amb, wall_kin, n_wkin, fold_eps, solid_ch_mask);
            wgpuQueueWriteBuffer(queue, u->b_ucfg[ucfg_used], 0ull, u->ucfg_scratch, ucfg_bytes);
            const float rbs[3] = { 0.0f, 1.0f, 160.0f };
            for (int m = 0; m < 3; m++) {
                cpde_pack_util_cfg_c(u->ucfg_scratch, s->n_ch, (int)s->bdim, wall_mode, cell_h, 0.0, wake_eps, na, (int)s->pcap,
                                     (double)s->n_ch, (double)op->i3, (double)op->i4, -1.0,
                                     0.0, 0.0, 1.0, 1.48, rbs[m],
                                     mat_lut, fold_pal, solid_amb, wall_kin, n_wkin, fold_eps, solid_ch_mask);
                wgpuQueueWriteBuffer(queue, u->b_ucfg[ucfg_used + 1 + m], 0ull, u->ucfg_scratch, ucfg_bytes);
            }
            ucfg_used += 4;
        }
    }

    int has_life = (has_pde || has_adv);
    if (has_life && util_after_pde && u->p_mscan && u->b_mscan_uni) {
        CpdeMetaScanUni ms = {
            .n_active = (uint32_t)na,
            .act_off  = s->ndir + s->pcap * CPDE_NAV_SLOT_WORDS,
            .n_ch     = s->n_ch,
            .flags    = (s->is_f16 ? 1u : 0u) | 2u,
            .skip0    = skip_chs[0],
            .skip1    = skip_chs[1],
            .skip2    = skip_chs[2],
            .wake_eps = (float)wake_eps,
        };
        wgpuQueueWriteBuffer(queue, u->b_mscan_uni, 0ull, &ms, sizeof(ms));
    }

    if (s->readback_fields && s->b_gather_uni) {
        uint32_t gcfg[4] = { (uint32_t)na, s->ndir + s->pcap * CPDE_NAV_SLOT_WORDS, s->words_per_vox, 0u };
        wgpuQueueWriteBuffer(queue, s->b_gather_uni, 0ull, gcfg, 16ull);
    }

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(ctx->device, NULL);
    if (!enc) return 0;
    WGPUComputePassEncoder cpass = wgpuCommandEncoderBeginComputePass(enc, NULL);

    uint32_t una = (uint32_t)na;
    for (int i = 0; i < u->n_ops; i++) {
        const CpdePipeOp* op = &u->ops[i];
        int sl  = op_slot[i];
        int asl = adv_slot[i];
        if (op->kind == CPDE_OP_STEP_PDE) {
            if (op->i0 > 0) {
                int sidx = (op->i1 >= 0 && op->i1 < cs->n_solvers) ? op->i1 : 0;
                cpde_async_encode_pde_slot(s, cs->solvers[sidx].p_main, cs->p_copy,
                                           &cs->pde_slots[i], cpass, una, op->i0);
            }
        } else if (op->kind == CPDE_OP_ADVECT_SL) {
            wgpuComputePassEncoderSetPipeline(cpass, u->p_adv);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? u->abg_sl_ab[asl] : u->abg_sl_ba[asl], 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, una, 1u, 1u);
            s->gpu_ping ^= 1;
        } else if (op->kind == CPDE_OP_ADVECT_MACCORMACK) {
            wgpuComputePassEncoderSetPipeline(cpass, u->p_adv);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? u->abg_sl_ab[asl] : u->abg_sl_ba[asl], 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, una, 1u, 1u);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? u->abg_mc1_ac[asl + 1] : u->abg_mc1_bc[asl + 1], 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, una, 1u, 1u);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? u->abg_mc2_acb[asl + 2] : u->abg_mc2_bca[asl + 2], 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, una, 1u, 1u);
            s->gpu_ping ^= 1;
        } else if (op->kind == CPDE_OP_HELMHOLTZ_MG) {
            cpde_async_encode_mg_vcycles(s, u, cpass, una, sl + 0, sl + 1, sl + 2, op->i4, op->i5);
        } else if (op->kind == CPDE_OP_DIFFUSE_IMEX_MG) {
            wgpuComputePassEncoderSetPipeline(cpass, u->p_ellip);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? u->ubg_ab[sl] : u->ubg_ba[sl], 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, una, 1u, 1u);
            s->gpu_ping ^= 1;
            cpde_async_encode_mg_vcycles(s, u, cpass, una, sl + 1, sl + 2, sl + 3, op->i3, op->i4);
        } else if (op->kind == CPDE_OP_CHORIN_MG) {
            int nv_ch  = (op->i5 > 1) ? op->i5 : 2;
            int nsw_ch = (op->i6 > 1) ? op->i6 : 3;
            for (int ps = 0; ps < 2; ps++) {
                wgpuComputePassEncoderSetPipeline(cpass, u->p_cdiv);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? u->ubg_ab[sl] : u->ubg_ba[sl], 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, una, 1u, 1u);
                s->gpu_ping ^= 1;

                cpde_async_encode_mg_vcycles(s, u, cpass, una, sl + 1, sl + 2, sl + 3, nv_ch, nsw_ch);

                wgpuComputePassEncoderSetPipeline(cpass, u->p_cproj);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, (s->gpu_ping == 0) ? u->ubg_ab[sl] : u->ubg_ba[sl], 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, una, 1u, 1u);
                s->gpu_ping ^= 1;
            }
        }
    }

    if (has_life && util_after_pde && u->p_mscan) {
        WGPUBindGroup mbg = (s->gpu_ping != 0) ? u->mbg_b : u->mbg_a;
        wgpuComputePassEncoderSetPipeline(cpass, u->p_mscan);
        wgpuComputePassEncoderSetBindGroup(cpass, 0, mbg, 0, NULL);
        wgpuComputePassEncoderDispatchWorkgroups(cpass, una, 1u, 1u);
    }

    if (s->readback_fields && cs->gather.pipe) {
        WGPUBindGroup gbg = (s->gpu_ping != 0) ? s->bg_gather_b : s->bg_gather_a;
        wgpuComputePassEncoderSetPipeline(cpass, cs->gather.pipe);
        wgpuComputePassEncoderSetBindGroup(cpass, 0, gbg, 0, NULL);
        wgpuComputePassEncoderDispatchWorkgroups(cpass, una, 1u, 1u);
    }

    wgpuComputePassEncoderEnd(cpass);
    wgpuComputePassEncoderRelease(cpass);

    s->queued_steps         = 1;
    s->queued_na            = na;
    s->queued_has_lifecycle = has_life;
    cpde_async_session_encode_copies(s, enc);

    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    if (!cmd) return 0;
    wgpuQueueSubmit(queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    cpde_async_kick(&s->stg);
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
    cs->last_has_lifecycle = cs->sess.stg.has_lifecycle;
    return cpde_async_session_harvest(&cs->sess, expected_epoch, dir, dst_f16, src_f32, dst_f32,
                                      out_act, out_dil, out_peaks, max_n);
}

#endif /* CARP_PDE_WGPU_ASYNC_H */
