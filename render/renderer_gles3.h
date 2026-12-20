#ifndef RENDERER_GLES3_H
#define RENDERER_GLES3_H

/*
 * Monokernel Iso Engine — Stage 1 Live 3D OpenGL ES 3.0+ Renderer
 *
 * Portable across:
 *   - Linux headless (Mesa llvmpipe via EGL pbuffer/surfaceless FBO)
 *   - Linux X11 desktop / low-end mini-PC (e.g., Intel N100 via EGL + X11 window)
 *   - Android ARM64 phones (swap X11 window for ANativeWindow in Stage 2)
 *
 * Monokernel-inspired GPU properties:
 *   - Single static mega VBO/IBO for all procedural 3D entity meshes.
 *   - Static 3D terrain mesh cached on GPU; rebuilt ONLY when dirty_tiles > 0.
 *   - Single 32-byte MK_Instance buffer upload per frame (no mat4 upload waste).
 *   - Single-pass GLES 3.0 lighting + rim + grid + soft FoW + aerial haze + ACES tonemap
 *     (zero G-buffer DRAM traffic on mobile TBDR GPUs!).
 */

#include "monokernel.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MK_RenderCaps {
    char renderer_str[128];
    char version_str[128];
    int  has_fb_fetch;
    int  has_pls;
    int  has_anisotropy;
} MK_RenderCaps;

typedef struct MK_RenderStats {
    uint32_t draw_calls;
    uint32_t terrain_rebuilds;
    uint32_t terrain_tris;
    uint32_t instances_drawn;
    uint32_t marker_instances;
} MK_RenderStats;

typedef struct MK_Renderer MK_Renderer;

MK_Renderer *mk_renderer_create(uint32_t max_instances, uint32_t map_w, uint32_t map_h, MK_RenderCaps *out_caps);
void         mk_renderer_destroy(MK_Renderer *r);
void         mk_renderer_render(MK_Renderer *r, MK_World *w, int viewport_w, int viewport_h, MK_RenderStats *out_stats);
int          mk_renderer_read_ppm(int viewport_w, int viewport_h, const char *path);

#ifdef __cplusplus
}
#endif

#endif /* RENDERER_GLES3_H */
