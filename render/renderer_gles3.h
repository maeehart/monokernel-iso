#ifndef RENDERER_GLES3_H
#define RENDERER_GLES3_H

/*
 * Monokernel Iso Engine — Portable GLES 3.0+ Renderer (Stage 3: Multi-Light + Mali PLS Deferred)
 *
 * Render paths:
 *   MK_PATH_FORWARD       Single-pass forward multi-light (universal fallback: AMD/Intel/Mesa/mobile).
 *   MK_PATH_PLS_DEFERRED  True on-chip tile-SRAM single-pass deferred monokernel via
 *                         GL_EXT_shader_pixel_local_storage (zero G-buffer DRAM bytes allocated!).
 *                         Evaluates all dynamic point lights ONCE per visible pixel (no overdraw waste).
 */

#include "monokernel.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum MK_RenderPath {
    MK_PATH_FORWARD       = 0,
    MK_PATH_PLS_DEFERRED  = 1,
    MK_PATH_PLS_CLUSTERED = 2,
    MK_PATH_FWD_CLUSTERED = 3, /* AMD iGPU / desktop Forward+ world-space clustered */
    MK_PATH_MALI_FPK      = 4, /* ARM Mali Valhall FPK Forward+ clustered FP16 */
    MK_PATH_INTEL_UHD     = 5  /* Intel Gen12 / Xe-LP Forward+ clustered FP16 */
} MK_RenderPath;

typedef enum MK_GpuProfile {
    MK_PROFILE_AUTO        = 0,
    MK_PROFILE_GENERIC_FWD = 1,
    MK_PROFILE_MALI_G57    = 2,
    MK_PROFILE_AMD_IGPU    = 3,
    MK_PROFILE_INTEL_UHD   = 4
} MK_GpuProfile;

typedef struct MK_RenderCaps {
    char          renderer_str[128];
    char          version_str[128];
    int           has_fb_fetch;
    int           has_pls;
    int           pls_ready;
    int           has_anisotropy;
    MK_GpuProfile profile;
} MK_RenderCaps;

typedef struct MK_RenderStats {
    uint32_t draw_calls;
    uint32_t terrain_rebuilds;
    uint32_t terrain_tris;
    uint32_t instances_drawn;
    uint32_t marker_instances;
    uint32_t lights_used;
    uint32_t tex_uploads;
    int      active_path;
} MK_RenderStats;

#define MK_MAX_OVERLAY 512u

typedef enum MK_RenderFlags {
    MK_RF_NONE             = 0u,
    MK_RF_DEPTH_PREPASS    = 1u << 0,
    MK_RF_TOP4_LIGHTS      = 1u << 1,
    MK_RF_SHADOWS          = 1u << 2,
    MK_RF_SHADOWS_HIGH     = 1u << 3,
    MK_RF_SHADOWS_INST     = 1u << 4,
    MK_RF_NO_COVER_MARKERS = 1u << 5,
    /* Opt-in fused single-call instanced dispatch (GL_EXT_multi_draw_indirect +
     * GL_EXT_base_instance). Collapses N mesh-bucket draws into 1 indirect call.
     * Measured neutral/slightly slower on N100 Mesa (fragment-bound, indirect
     * submit +0.02-0.03 ms), so it is opt-in for high-draw-overhead mobile
     * drivers / A-B testing (iso_app --mdi). */
    MK_RF_MULTI_DRAW       = 1u << 6,
    /* Reuse the last valid dynamic shadow map on alternate render calls.
     * Static cache misses still render immediately. */
    MK_RF_SHADOW_HALF_RATE = 1u << 7,
    /* Reuse the last valid dynamic shadow map for two of every three frames. */
    MK_RF_SHADOW_THIRD_RATE = 1u << 8
} MK_RenderFlags;

typedef struct MK_Renderer MK_Renderer;

MK_Renderer  *mk_renderer_create(uint32_t max_instances, uint32_t map_w, uint32_t map_h, MK_RenderCaps *out_caps);
void          mk_renderer_destroy(MK_Renderer *r);
int           mk_renderer_set_path(MK_Renderer *r, MK_RenderPath path);
MK_RenderPath mk_renderer_get_path(const MK_Renderer *r);
int           mk_renderer_set_profile(MK_Renderer *r, MK_GpuProfile profile);
MK_GpuProfile mk_renderer_get_profile(const MK_Renderer *r);
void          mk_renderer_set_flags(MK_Renderer *r, uint32_t flags);
uint32_t      mk_renderer_get_flags(const MK_Renderer *r);
void          mk_renderer_set_overlay(MK_Renderer *r, const MK_Instance *inst, uint32_t count);
void          mk_renderer_set_tile_colors(MK_Renderer *r, const uint32_t *rgba_abgr, uint32_t count);
void          mk_renderer_set_entity_tints(MK_Renderer *r, const uint32_t *rgba_abgr, uint32_t count);
void          mk_renderer_render(MK_Renderer *r, MK_World *w, int viewport_w, int viewport_h, MK_RenderStats *out_stats);
int           mk_renderer_read_ppm(int viewport_w, int viewport_h, const char *path);

#ifdef __cplusplus
}
#endif

#endif /* RENDERER_GLES3_H */
