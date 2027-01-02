#include "renderer_gles3.h"
#include "kernels/amd_igpu/shaders.h"
#include "kernels/mali_g57/shaders.h"
#include "kernels/intel_uhd/shaders.h"

#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef GL_DRAW_INDIRECT_BUFFER
#define GL_DRAW_INDIRECT_BUFFER 0x8F3F
#endif

/* GL_EXT_multi_draw_indirect command (identical to GLES 3.1 DrawElementsIndirectCommand) */
typedef struct MK_MdiCmd {
    uint32_t count;
    uint32_t instanceCount;
    uint32_t firstIndex;
    int32_t  baseVertex;
    uint32_t baseInstance;
} MK_MdiCmd;
typedef void (*MK_MdiFn)(GLenum, GLenum, const void *, GLsizei, GLsizei);

/* ---- Shared vertex layout (36 bytes): pos(3), normal(3), color(3) ---- */
typedef struct MeshVert {
    float px, py, pz;
    float nx, ny, nz;
    float r, g, b;
} MeshVert;

typedef struct MeshSlice {
    uint32_t index_offset;
    uint32_t index_count;
} MeshSlice;

typedef struct TerrainChunk {
    uint32_t first_idx;
    uint32_t index_count;
    float    min_x, min_y, min_z;
    float    max_x, max_y, max_z;
} TerrainChunk;

enum {
    MK_BONE_STATIC      = 0,
    MK_BONE_PELVIS      = 1,
    MK_BONE_TORSO       = 2,
    MK_BONE_HEAD        = 3,
    MK_BONE_L_THIGH     = 4,
    MK_BONE_L_SHIN      = 5,
    MK_BONE_L_FOOT      = 6,
    MK_BONE_R_THIGH     = 7,
    MK_BONE_R_SHIN      = 8,
    MK_BONE_R_FOOT      = 9,
    MK_BONE_L_UPPER_ARM = 10,
    MK_BONE_L_FOREARM   = 11,
    MK_BONE_R_UPPER_ARM = 12,
    MK_BONE_R_FOREARM   = 13,
    MK_BONE_WEAPON      = 14,
    MK_BONE_COAT_HEM    = 15
};

typedef struct DynVec {
    MeshVert *verts;
    uint8_t  *joints; /* 4 bytes per vertex: [bone, seg_t, weight, flags] */
    uint32_t  vcount, vcap;
    uint32_t *inds;
    uint32_t  icount, icap;
} DynVec;

typedef struct ProgUniforms {
    GLint uViewProj;
    GLint uMapSize;
    GLint uMapSizeI;
    GLint uEye;
    GLint uSunDir;
    GLint uFoWTex;
    GLint uLightGridTex;
    GLint uDetailTex;
    GLint uTime;
    GLint uLightCount;
    GLint uLightPosRad;
    GLint uLightColInt;
    GLint uLights;
    GLint uShadowBiasVP;
    GLint uShadowMap;
    GLint uMeshId;
} ProgUniforms;

struct MK_Renderer {
    uint32_t max_instances;
    uint32_t map_w, map_h;

    int           pls_ready;
    uint32_t      flags;
    MK_GpuProfile profile;
    MK_RenderPath active_path;

    /* Minimal Z-only prepass & shadow caster programs */
    GLuint       zonly_terrain_prog;
    GLuint       zonly_inst_prog;
    GLint        zt_uViewProj;
    GLint        zi_uViewProj;
    GLint        zi_uMeshId;

    /* Dirty-checked 512x512 (or opt-in 1024x1024) DEPTH_COMPONENT16 directional sun shadow map */
    GLuint       shadow_fbo;
    GLuint       shadow_tex;
    int          shadow_res;
    int          shadow_ready;
    int          shadow_key_valid;
    uint32_t     shadow_frame_counter;
    uint32_t     shadow_terrain_rebuilds;
    uint64_t     shadow_key_hash;
    float        shadow_vp[16];
    float        shadow_bias_vp[16];

    /* Forward multi-light programs (generic reference & fallback) */
    GLuint       fwd_terrain_prog;
    GLuint       fwd_inst_prog;
    ProgUniforms ft_u;
    ProgUniforms fi_u;

    /* AMD RDNA 2/3 iGPU specialized Forward+ clustered programs (G8, G4, & G8+Shadow) */
    GLuint       amd_terrain_prog;
    GLuint       amd_inst_prog;
    GLuint       amd_terrain_g4_prog;
    GLuint       amd_inst_g4_prog;
    GLuint       amd_terrain_sh_prog;
    GLuint       amd_inst_sh_prog;
    ProgUniforms at_u, ai_u, at4_u, ai4_u, at_sh_u, ai_sh_u;

    /* ARM Mali-G57 MC2 FPK Forward+ clustered FP16 programs (G8, G4, G8+Shadow, & G4+Shadow) */
    GLuint       mali_terrain_prog;
    GLuint       mali_inst_prog;
    GLuint       mali_terrain_g4_prog;
    GLuint       mali_inst_g4_prog;
    GLuint       mali_terrain_sh_prog;
    GLuint       mali_inst_sh_prog;
    GLuint       mali_terrain_g4_sh_prog;
    GLuint       mali_inst_g4_sh_prog;
    ProgUniforms mt_u, mi_u, mt4_u, mi4_u, mt_sh_u, mi_sh_u, mt4_sh_u, mi4_sh_u;

    /* Intel Gen12 / Xe-LP iGPU Forward+ clustered FP16 programs (G8, G4, & G8+Shadow) */
    GLuint       intel_terrain_prog;
    GLuint       intel_inst_prog;
    GLuint       intel_terrain_g4_prog;
    GLuint       intel_inst_g4_prog;
    GLuint       intel_terrain_sh_prog;
    GLuint       intel_inst_sh_prog;
    GLuint       intel_terrain_g4_sh_prog;
    GLuint       intel_inst_g4_sh_prog;
    ProgUniforms it_u, ii_u, it4_u, ii4_u, it_sh_u, ii_sh_u, it4_sh_u, ii4_sh_u;

    /* On-chip tile-SRAM PLS deferred programs (zero G-buffer DRAM bytes!) */
    GLuint       pls_clear_prog;
    GLuint       pls_terrain_prog;
    GLuint       pls_inst_prog;
    GLuint       pls_resolve_prog;
    ProgUniforms pt_u;
    ProgUniforms pi_u;
    GLint        pr_uInvVP;
    GLint        pr_uInvRes;
    GLint        pr_uEye;
    GLint        pr_uSunDir;
    GLint        pr_uTime;
    GLint        pr_uLightCount;
    GLint        pr_uLightPosRad;
    GLint        pr_uLightColInt;

    /* Clustered PLS Resolve (top-8 world-space light grid + FP16 ALU) */
    GLuint       pls_cluster_prog;
    GLint        pc_uInvVP;
    GLint        pc_uInvRes;
    GLint        pc_uEye;
    GLint        pc_uSunDir;
    GLint        pc_uTime;
    GLint        pc_uMapSize;
    GLint        pc_uLightGridTex;
    GLint        pc_uLightPosRad;
    GLint        pc_uLightColInt;

    /* Static mega mesh VAO/VBO/IBO + joint VBO + empty VAO for fullscreen triangles */
    GLuint    empty_vao;
    GLuint    mega_vao;
    GLuint    mega_vbo;
    GLuint    mega_joint_vbo;
    GLuint    mega_ibo;
    GLuint    inst_vbo;
    MeshSlice slices[MK_MESH_COUNT];

    /* Soft analytical ground contact shadow under grounded humanoids & creatures */
    GLuint    cshadow_prog;
    GLint     cs_uViewProj;
    GLint     cs_uMapSize;
    GLint     cs_uFoWTex;
    GLuint    cshadow_vao;
    GLuint    cshadow_vbo;

    /* Fused single-call instanced dispatch: GL_EXT_multi_draw_indirect + GL_EXT_base_instance.
     * One multi-draw replaces one instanced draw call per non-empty mesh bucket. */
    int       use_mdi;
    MK_MdiFn  mdi_fn;
    GLuint    mdi_buf;

    /* Cached static 3D terrain mesh + 16x16 frustum/shadow-culled chunks */
    GLuint        terrain_vao;
    GLuint        terrain_vbo;
    GLuint        terrain_ibo;
    uint32_t      terrain_index_count;
    uint32_t      terrain_rebuilds;
    TerrainChunk *terrain_chunks;
    uint32_t      terrain_chunk_count;
    uint32_t      terrain_chunk_cap;

    /* Fog-of-war R8 texture (16 KB) & top-8 light grid RGBA8 texture (map_w x map_h*2) */
    GLuint    fow_tex;
    uint8_t  *fow_pixels;
    uint8_t  *fow_prev;
    uint64_t *fow_vis_prev;
    uint64_t *fow_exp_prev;
    uint32_t  fow_words;
    int       fow_valid;
    GLuint   light_grid_tex;
    uint8_t *light_grid_px;
    uint8_t *light_grid_prev;
    int      grid_valid;
    int      grid_prev_top4;
    uint32_t grid_key_n;
    uint32_t grid_key_rebuilds;
    float    grid_key_lights[MK_MAX_LIGHTS * 5u];
    float   *light_grid_sc;

    /* Cached static-light cluster base + incremental dynamic-light merge.
     * Mirrors the monokernel "read weights far fewer times" idea: the 48 static
     * lights are only evaluated when they or the terrain change; each frame
     * only the few moving dynamic lights are merged into the cached base. */
    uint8_t *light_grid_base_px;
    float   *light_grid_base_sc;
    float   *light_grid_res;
    float   *light_grid_base_res;
    uint32_t *grid_tile_stamp;
    uint32_t *grid_touched;
    uint32_t  grid_stamp;
    int32_t   grid_prev_y0;
    int32_t   grid_prev_y1;
    GLuint    detail_tex;
    int       grid_base_valid;
    int       grid_base_top4;
    uint32_t  grid_base_static_n;
    uint32_t  grid_base_rebuilds;
    int       grid_last_dynamic;
    float     grid_base_key_lights[MK_MAX_LIGHTS * 5u];

    /* Pre-allocated CPU staging arrays (zero mallocs per frame!) */
    MK_Instance *sorted_inst;
    MK_Instance *marker_inst;
    MK_Instance  overlay_inst[MK_MAX_OVERLAY];
    uint32_t     overlay_count;
    uint32_t    *tile_colors;
    uint32_t     tile_color_count;
    uint32_t     tile_color_cap;
    int          terrain_dirty;
    uint32_t    *entity_tints;
    uint32_t     entity_tint_count;
    uint32_t     entity_tint_cap;
    uint32_t     mesh_counts[MK_MESH_COUNT];
    uint32_t     mesh_offsets[MK_MESH_COUNT];
    uint32_t     mesh_cursors[MK_MESH_COUNT];
    float        light_pos_rad[MK_MAX_LIGHTS * 4u];
    float        light_col_int[MK_MAX_LIGHTS * 4u];
    float        mali_lpos[(MK_MAX_LIGHTS + 1u) * 4u];
    float        mali_lcol[(MK_MAX_LIGHTS + 1u) * 4u];
    uint32_t     mali_lpack[(MK_MAX_LIGHTS + 1u) * 4u];
};

/* ---- Tiny builder helpers (only used at init or dirty terrain rebuild) ---- */
static int dv_reserve_v(DynVec *dv, uint32_t add) {
    uint32_t old_cap = dv->vcap;
    if (dv->vcount + add <= dv->vcap) return 1;
    uint32_t nc = dv->vcap ? dv->vcap * 2u : 1024u;
    while (nc < dv->vcount + add) nc *= 2u;
    MeshVert *p = (MeshVert *)realloc(dv->verts, (size_t)nc * sizeof(MeshVert));
    if (!p) return 0;
    dv->verts = p;
    uint8_t *j = (uint8_t *)realloc(dv->joints, (size_t)nc * 4u);
    if (!j) return 0;
    memset(j + (size_t)old_cap * 4u, 0, (size_t)(nc - old_cap) * 4u);
    dv->joints = j;
    dv->vcap = nc;
    return 1;
}

static int dv_reserve_i(DynVec *dv, uint32_t add) {
    if (dv->icount + add <= dv->icap) return 1;
    uint32_t nc = dv->icap ? dv->icap * 2u : 2048u;
    while (nc < dv->icount + add) nc *= 2u;
    uint32_t *p = (uint32_t *)realloc(dv->inds, (size_t)nc * sizeof(uint32_t));
    if (!p) return 0;
    dv->inds = p; dv->icap = nc;
    return 1;
}

static void dv_free(DynVec *dv) {
    free(dv->verts); free(dv->joints); free(dv->inds);
    memset(dv, 0, sizeof(*dv));
}

static void dv_tag_bone_range(DynVec *dv, uint32_t v0, uint8_t bone,
                              const float p0[3], const float p1[3], uint8_t flags) {
    float dx = p1[0] - p0[0], dy = p1[1] - p0[1], dz = p1[2] - p0[2];
    float inv_l2 = dx * dx + dy * dy + dz * dz;
    inv_l2 = (inv_l2 > 1e-6f) ? (1.0f / inv_l2) : 0.0f;
    for (uint32_t i = v0; i < dv->vcount; ++i) {
        float rx = dv->verts[i].px - p0[0];
        float ry = dv->verts[i].py - p0[1];
        float rz = dv->verts[i].pz - p0[2];
        float t = (rx * dx + ry * dy + rz * dz) * inv_l2;
        if (t < 0.0f) t = 0.0f; else if (t > 1.0f) t = 1.0f;
        dv->joints[i * 4u + 0u] = bone;
        dv->joints[i * 4u + 1u] = (uint8_t)(t * 255.0f + 0.5f);
        dv->joints[i * 4u + 2u] = 255u;
        dv->joints[i * 4u + 3u] = flags;
    }
}

static void dv_tag_bone_z(DynVec *dv, uint32_t v0, uint8_t bone,
                          float z0, float z1, uint8_t flags) {
    float inv_dz = (fabsf(z1 - z0) > 1e-5f) ? (1.0f / (z1 - z0)) : 0.0f;
    for (uint32_t i = v0; i < dv->vcount; ++i) {
        float t = (dv->verts[i].pz - z0) * inv_dz;
        if (t < 0.0f) t = 0.0f; else if (t > 1.0f) t = 1.0f;
        dv->joints[i * 4u + 0u] = bone;
        dv->joints[i * 4u + 1u] = (uint8_t)(t * 255.0f + 0.5f);
        dv->joints[i * 4u + 2u] = 255u;
        dv->joints[i * 4u + 3u] = flags;
    }
}

static void dv_tag_bone_split_z(DynVec *dv, uint32_t v0, float z_split,
                                uint8_t bone_lo, float z_lo_end,
                                uint8_t bone_hi, float z_hi_end, uint8_t flags) {
    float inv_lo = (fabsf(z_lo_end - z_split) > 1e-5f) ? (1.0f / (z_lo_end - z_split)) : 0.0f;
    float inv_hi = (fabsf(z_hi_end - z_split) > 1e-5f) ? (1.0f / (z_hi_end - z_split)) : 0.0f;
    for (uint32_t i = v0; i < dv->vcount; ++i) {
        float z = dv->verts[i].pz;
        float t;
        uint8_t b;
        if (z < z_split) {
            b = bone_lo;
            t = (z - z_split) * inv_lo;
        } else {
            b = bone_hi;
            t = (z - z_split) * inv_hi;
        }
        if (t < 0.0f) t = 0.0f; else if (t > 1.0f) t = 1.0f;
        dv->joints[i * 4u + 0u] = b;
        dv->joints[i * 4u + 1u] = (uint8_t)(t * 255.0f + 0.5f);
        dv->joints[i * 4u + 2u] = 255u;
        dv->joints[i * 4u + 3u] = flags;
    }
}

static void add_quad_ao(
    DynVec *dv,
    const float p0[3], const float p1[3], const float p2[3], const float p3[3],
    float nx, float ny, float nz,
    float r, float g, float b,
    float ao0, float ao1, float ao2, float ao3
) {
    uint32_t base;
    float s0 = sqrtf(ao0), s1 = sqrtf(ao1), s2 = sqrtf(ao2), s3 = sqrtf(ao3);
    if (!dv_reserve_v(dv, 4u) || !dv_reserve_i(dv, 6u)) return;
    base = dv->vcount;
    dv->verts[base + 0u] = (MeshVert){ p0[0], p0[1], p0[2], nx, ny, nz, r * s0, g * s0, b * s0 };
    dv->verts[base + 1u] = (MeshVert){ p1[0], p1[1], p1[2], nx, ny, nz, r * s1, g * s1, b * s1 };
    dv->verts[base + 2u] = (MeshVert){ p2[0], p2[1], p2[2], nx, ny, nz, r * s2, g * s2, b * s2 };
    dv->verts[base + 3u] = (MeshVert){ p3[0], p3[1], p3[2], nx, ny, nz, r * s3, g * s3, b * s3 };
    dv->vcount += 4u;
    if (ao0 + ao2 < ao1 + ao3) {
        dv->inds[dv->icount++] = base + 1u;
        dv->inds[dv->icount++] = base + 2u;
        dv->inds[dv->icount++] = base + 3u;
        dv->inds[dv->icount++] = base + 1u;
        dv->inds[dv->icount++] = base + 3u;
        dv->inds[dv->icount++] = base + 0u;
    } else {
        dv->inds[dv->icount++] = base + 0u;
        dv->inds[dv->icount++] = base + 1u;
        dv->inds[dv->icount++] = base + 2u;
        dv->inds[dv->icount++] = base + 0u;
        dv->inds[dv->icount++] = base + 2u;
        dv->inds[dv->icount++] = base + 3u;
    }
}

static void add_quad(
    DynVec *dv,
    const float p0[3], const float p1[3], const float p2[3], const float p3[3],
    float nx, float ny, float nz,
    float r, float g, float b
) {
    add_quad_ao(dv, p0, p1, p2, p3, nx, ny, nz, r, g, b, 1.0f, 1.0f, 1.0f, 1.0f);
}

static void add_box(
    DynVec *dv,
    float cx, float cy, float z0,
    float sx, float sy, float sz,
    float r, float g, float b,
    float top_boost, float bot_darken
) {
    float x0 = cx - sx * 0.5f, x1 = cx + sx * 0.5f;
    float y0 = cy - sy * 0.5f, y1 = cy + sy * 0.5f;
    float z1 = z0 + sz;
    float p000[3] = { x0, y0, z0 }, p100[3] = { x1, y0, z0 };
    float p110[3] = { x1, y1, z0 }, p010[3] = { x0, y1, z0 };
    float p001[3] = { x0, y0, z1 }, p101[3] = { x1, y0, z1 };
    float p111[3] = { x1, y1, z1 }, p011[3] = { x0, y1, z1 };
    float tr = fminf(1.0f, r * top_boost), tg = fminf(1.0f, g * top_boost), tb = fminf(1.0f, b * top_boost);
    float sr = r * 0.90f, sg = g * 0.90f, sb = b * 0.90f;
    float dr = r * bot_darken, dg = g * bot_darken, db = b * bot_darken;

    add_quad(dv, p001, p101, p111, p011,  0.0f,  0.0f,  1.0f, tr, tg, tb);
    add_quad(dv, p010, p110, p100, p000,  0.0f,  0.0f, -1.0f, dr, dg, db);
    add_quad(dv, p110, p010, p011, p111,  0.0f,  1.0f,  0.0f, sr, sg, sb);
    add_quad(dv, p000, p100, p101, p001,  0.0f, -1.0f,  0.0f, r, g, b);
    add_quad(dv, p100, p110, p111, p101,  1.0f,  0.0f,  0.0f, r * 0.95f, g * 0.95f, b * 0.95f);
    add_quad(dv, p010, p000, p001, p011, -1.0f,  0.0f,  0.0f, dr, dg, db);
}

static void add_box_ao(
    DynVec *dv,
    float cx, float cy, float z0,
    float sx, float sy, float sz,
    float r, float g, float b,
    float top_boost, float bot_darken,
    float ao_base
) {
    float x0 = cx - sx * 0.5f, x1 = cx + sx * 0.5f;
    float y0 = cy - sy * 0.5f, y1 = cy + sy * 0.5f;
    float z1 = z0 + sz;
    float p000[3] = { x0, y0, z0 }, p100[3] = { x1, y0, z0 };
    float p110[3] = { x1, y1, z0 }, p010[3] = { x0, y1, z0 };
    float p001[3] = { x0, y0, z1 }, p101[3] = { x1, y0, z1 };
    float p111[3] = { x1, y1, z1 }, p011[3] = { x0, y1, z1 };
    float tr = fminf(1.0f, r * top_boost), tg = fminf(1.0f, g * top_boost), tb = fminf(1.0f, b * top_boost);
    float sr = r * 0.90f, sg = g * 0.90f, sb = b * 0.90f;
    float dr = r * bot_darken, dg = g * bot_darken, db = b * bot_darken;

    add_quad(dv, p001, p101, p111, p011,  0.0f,  0.0f,  1.0f, tr, tg, tb);
    add_quad(dv, p010, p110, p100, p000,  0.0f,  0.0f, -1.0f, dr, dg, db);
    add_quad_ao(dv, p110, p010, p011, p111,  0.0f,  1.0f,  0.0f, sr, sg, sb, ao_base, ao_base, 1.0f, 1.0f);
    add_quad_ao(dv, p000, p100, p101, p001,  0.0f, -1.0f,  0.0f, r, g, b, ao_base, ao_base, 1.0f, 1.0f);
    add_quad_ao(dv, p100, p110, p111, p101,  1.0f,  0.0f,  0.0f, r * 0.95f, g * 0.95f, b * 0.95f, ao_base, ao_base, 1.0f, 1.0f);
    add_quad_ao(dv, p010, p000, p001, p011, -1.0f,  0.0f,  0.0f, dr, dg, db, ao_base, ao_base, 1.0f, 1.0f);
}

static void add_octahedron(DynVec *dv, float cz, float rad, float h, float r, float g, float b) {
    float top[3] = { 0.0f, 0.0f, cz + h };
    float bot[3] = { 0.0f, 0.0f, cz - h };
    float ring[4][3] = {
        {  rad, 0.0f, cz }, { 0.0f,  rad, cz },
        { -rad, 0.0f, cz }, { 0.0f, -rad, cz }
    };
    for (int i = 0; i < 4; ++i) {
        int ni = (i + 1) & 3;
        float ux = ring[ni][0] - ring[i][0], uy = ring[ni][1] - ring[i][1], uz = ring[ni][2] - ring[i][2];
        float vx = top[0] - ring[i][0], vy = top[1] - ring[i][1], vz = top[2] - ring[i][2];
        float nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        float nl = sqrtf(nx * nx + ny * ny + nz * nz);
        if (nl > 1e-6f) { nx /= nl; ny /= nl; nz /= nl; }
        if (dv_reserve_v(dv, 6u) && dv_reserve_i(dv, 6u)) {
            uint32_t b0 = dv->vcount;
            dv->verts[b0 + 0u] = (MeshVert){ ring[i][0], ring[i][1], ring[i][2], nx, ny, nz, r, g, b };
            dv->verts[b0 + 1u] = (MeshVert){ ring[ni][0], ring[ni][1], ring[ni][2], nx, ny, nz, r, g, b };
            dv->verts[b0 + 2u] = (MeshVert){ top[0], top[1], top[2], nx, ny, nz, fminf(1.0f, r * 1.15f), fminf(1.0f, g * 1.15f), fminf(1.0f, b * 1.15f) };
            dv->verts[b0 + 3u] = (MeshVert){ ring[ni][0], ring[ni][1], ring[ni][2], nx, ny, -nz, r * 0.7f, g * 0.7f, b * 0.7f };
            dv->verts[b0 + 4u] = (MeshVert){ ring[i][0], ring[i][1], ring[i][2], nx, ny, -nz, r * 0.7f, g * 0.7f, b * 0.7f };
            dv->verts[b0 + 5u] = (MeshVert){ bot[0], bot[1], bot[2], nx, ny, -nz, r * 0.5f, g * 0.5f, b * 0.5f };
            dv->vcount += 6u;
            dv->inds[dv->icount++] = b0 + 0u; dv->inds[dv->icount++] = b0 + 1u; dv->inds[dv->icount++] = b0 + 2u;
            dv->inds[dv->icount++] = b0 + 3u; dv->inds[dv->icount++] = b0 + 4u; dv->inds[dv->icount++] = b0 + 5u;
        }
    }
}

/* ---- Smooth procedural miniature helpers (used only once at init) ---- */
static void vec3_norm(float v[3]) {
    float l = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (l > 1e-6f) { v[0] /= l; v[1] /= l; v[2] /= l; }
    else { v[0] = 0.0f; v[1] = 0.0f; v[2] = 1.0f; }
}

static void vec3_lerp(const float a[3], const float b[3], float t, float out[3]) {
    out[0] = a[0] + (b[0] - a[0]) * t;
    out[1] = a[1] + (b[1] - a[1]) * t;
    out[2] = a[2] + (b[2] - a[2]) * t;
}

static void add_tri(
    DynVec *dv,
    const float p0[3], const float p1[3], const float p2[3],
    const float n0[3], const float n1[3], const float n2[3],
    const float c0[3], const float c1[3], const float c2[3]
) {
    uint32_t b;
    if (!dv_reserve_v(dv, 3u) || !dv_reserve_i(dv, 3u)) return;
    b = dv->vcount;
    dv->verts[b + 0u] = (MeshVert){ p0[0], p0[1], p0[2], n0[0], n0[1], n0[2], c0[0], c0[1], c0[2] };
    dv->verts[b + 1u] = (MeshVert){ p1[0], p1[1], p1[2], n1[0], n1[1], n1[2], c1[0], c1[1], c1[2] };
    dv->verts[b + 2u] = (MeshVert){ p2[0], p2[1], p2[2], n2[0], n2[1], n2[2], c2[0], c2[1], c2[2] };
    dv->vcount += 3u;
    dv->inds[dv->icount++] = b + 0u;
    dv->inds[dv->icount++] = b + 1u;
    dv->inds[dv->icount++] = b + 2u;
}

static void add_bevel_plinth(
    DynVec *dv, float cx, float cy, float z0, float z1,
    float r_bot, float r_top, int segs,
    const float c_bot[3], const float c_top[3]
) {
    uint32_t base_bot, base_top, c_b_idx, c_t_idx;
    float sl_r = z1 - z0, sl_z = r_bot - r_top;
    float sll = sqrtf(sl_r * sl_r + sl_z * sl_z);
    if (sll > 1e-6f) { sl_r /= sll; sl_z /= sll; }
    if (!dv_reserve_v(dv, (uint32_t)(segs * 4 + 2)) || !dv_reserve_i(dv, (uint32_t)(segs * 12))) return;

    /* Side skirt */
    base_bot = dv->vcount;
    for (int i = 0; i < segs; ++i) {
        float a = (2.0f * MK_PI_F * (float)i) / (float)segs;
        float ca = cosf(a), sa = sinf(a);
        dv->verts[dv->vcount++] = (MeshVert){ cx + ca * r_bot, cy + sa * r_bot, z0, ca * sl_r, sa * sl_r, sl_z, c_bot[0], c_bot[1], c_bot[2] };
    }
    base_top = dv->vcount;
    for (int i = 0; i < segs; ++i) {
        float a = (2.0f * MK_PI_F * (float)i) / (float)segs;
        float ca = cosf(a), sa = sinf(a);
        dv->verts[dv->vcount++] = (MeshVert){ cx + ca * r_top, cy + sa * r_top, z1, ca * sl_r, sa * sl_r, sl_z, c_top[0], c_top[1], c_top[2] };
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t ni = (uint32_t)((i + 1) % segs);
        uint32_t a0 = base_bot + (uint32_t)i, a1 = base_bot + ni;
        uint32_t b0 = base_top + (uint32_t)i, b1 = base_top + ni;
        dv->inds[dv->icount++] = a0; dv->inds[dv->icount++] = a1; dv->inds[dv->icount++] = b1;
        dv->inds[dv->icount++] = a0; dv->inds[dv->icount++] = b1; dv->inds[dv->icount++] = b0;
    }

    /* Top cap */
    c_t_idx = dv->vcount++;
    dv->verts[c_t_idx] = (MeshVert){ cx, cy, z1, 0.0f, 0.0f, 1.0f, c_top[0] * 0.72f, c_top[1] * 0.72f, c_top[2] * 0.72f };
    base_top = dv->vcount;
    for (int i = 0; i < segs; ++i) {
        float a = (2.0f * MK_PI_F * (float)i) / (float)segs;
        dv->verts[dv->vcount++] = (MeshVert){ cx + cosf(a) * r_top, cy + sinf(a) * r_top, z1, 0.0f, 0.0f, 1.0f, c_top[0], c_top[1], c_top[2] };
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t ni = (uint32_t)((i + 1) % segs);
        dv->inds[dv->icount++] = c_t_idx;
        dv->inds[dv->icount++] = base_top + (uint32_t)i;
        dv->inds[dv->icount++] = base_top + ni;
    }

    /* Bottom cap */
    c_b_idx = dv->vcount++;
    dv->verts[c_b_idx] = (MeshVert){ cx, cy, z0, 0.0f, 0.0f, -1.0f, c_bot[0] * 0.65f, c_bot[1] * 0.65f, c_bot[2] * 0.65f };
    base_bot = dv->vcount;
    for (int i = 0; i < segs; ++i) {
        float a = (2.0f * MK_PI_F * (float)i) / (float)segs;
        dv->verts[dv->vcount++] = (MeshVert){ cx + cosf(a) * r_bot, cy + sinf(a) * r_bot, z0, 0.0f, 0.0f, -1.0f, c_bot[0] * 0.65f, c_bot[1] * 0.65f, c_bot[2] * 0.65f };
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t ni = (uint32_t)((i + 1) % segs);
        dv->inds[dv->icount++] = c_b_idx;
        dv->inds[dv->icount++] = base_bot + ni;
        dv->inds[dv->icount++] = base_bot + (uint32_t)i;
    }
}

static void add_smooth_tube(
    DynVec *dv,
    const float p0[3], const float p1[3],
    float r0, float r1, int segs, int rings,
    const float c0[3], const float c1[3],
    int cap0, int cap1
) {
    float d[3] = { p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2] };
    float len = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    float up[3], u[3], v[3];
    float sl_r, sl_d, sll;
    uint32_t base;

    if (len < 1e-5f || segs < 3 || rings < 1) return;
    d[0] /= len; d[1] /= len; d[2] /= len;
    if (fabsf(d[2]) < 0.90f) { up[0] = 0.0f; up[1] = 0.0f; up[2] = 1.0f; }
    else { up[0] = 1.0f; up[1] = 0.0f; up[2] = 0.0f; }
    /* u = normalize(up x d), v = d x u => (u, v, d) right-handed */
    u[0] = up[1] * d[2] - up[2] * d[1];
    u[1] = up[2] * d[0] - up[0] * d[2];
    u[2] = up[0] * d[1] - up[1] * d[0];
    vec3_norm(u);
    v[0] = d[1] * u[2] - d[2] * u[1];
    v[1] = d[2] * u[0] - d[0] * u[2];
    v[2] = d[0] * u[1] - d[1] * u[0];

    sl_r = len; sl_d = r0 - r1;
    sll = sqrtf(sl_r * sl_r + sl_d * sl_d);
    sl_r /= sll; sl_d /= sll;

    if (!dv_reserve_v(dv, (uint32_t)((rings + 1) * segs + (cap0 ? segs + 1 : 0) + (cap1 ? segs + 1 : 0))) ||
        !dv_reserve_i(dv, (uint32_t)(rings * segs * 6 + (cap0 ? segs * 3 : 0) + (cap1 ? segs * 3 : 0)))) {
        return;
    }

    base = dv->vcount;
    for (int j = 0; j <= rings; ++j) {
        float t = (float)j / (float)rings;
        float rad = r0 + (r1 - r0) * t;
        float cp[3], col[3];
        vec3_lerp(p0, p1, t, cp);
        vec3_lerp(c0, c1, t, col);
        for (int i = 0; i < segs; ++i) {
            float a = (2.0f * MK_PI_F * (float)i) / (float)segs;
            float ca = cosf(a), sa = sinf(a);
            float rx = u[0] * ca + v[0] * sa;
            float ry = u[1] * ca + v[1] * sa;
            float rz = u[2] * ca + v[2] * sa;
            float nx = rx * sl_r + d[0] * sl_d;
            float ny = ry * sl_r + d[1] * sl_d;
            float nz = rz * sl_r + d[2] * sl_d;
            dv->verts[dv->vcount++] = (MeshVert){
                cp[0] + rx * rad, cp[1] + ry * rad, cp[2] + rz * rad,
                nx, ny, nz, col[0], col[1], col[2]
            };
        }
    }
    for (int j = 0; j < rings; ++j) {
        uint32_t row0 = base + (uint32_t)(j * segs);
        uint32_t row1 = row0 + (uint32_t)segs;
        for (int i = 0; i < segs; ++i) {
            uint32_t ni = (uint32_t)((i + 1) % segs);
            dv->inds[dv->icount++] = row0 + (uint32_t)i;
            dv->inds[dv->icount++] = row0 + ni;
            dv->inds[dv->icount++] = row1 + ni;
            dv->inds[dv->icount++] = row0 + (uint32_t)i;
            dv->inds[dv->icount++] = row1 + ni;
            dv->inds[dv->icount++] = row1 + (uint32_t)i;
        }
    }

    if (cap0) {
        uint32_t ctr = dv->vcount++, ring;
        dv->verts[ctr] = (MeshVert){ p0[0], p0[1], p0[2], -d[0], -d[1], -d[2], c0[0] * 0.80f, c0[1] * 0.80f, c0[2] * 0.80f };
        ring = dv->vcount;
        for (int i = 0; i < segs; ++i) {
            float a = (2.0f * MK_PI_F * (float)i) / (float)segs;
            float ca = cosf(a), sa = sinf(a);
            dv->verts[dv->vcount++] = (MeshVert){
                p0[0] + (u[0] * ca + v[0] * sa) * r0,
                p0[1] + (u[1] * ca + v[1] * sa) * r0,
                p0[2] + (u[2] * ca + v[2] * sa) * r0,
                -d[0], -d[1], -d[2], c0[0] * 0.82f, c0[1] * 0.82f, c0[2] * 0.82f
            };
        }
        for (int i = 0; i < segs; ++i) {
            uint32_t ni = (uint32_t)((i + 1) % segs);
            dv->inds[dv->icount++] = ctr;
            dv->inds[dv->icount++] = ring + ni;
            dv->inds[dv->icount++] = ring + (uint32_t)i;
        }
    }
    if (cap1) {
        uint32_t ctr = dv->vcount++, ring;
        dv->verts[ctr] = (MeshVert){ p1[0], p1[1], p1[2], d[0], d[1], d[2], c1[0] * 0.90f, c1[1] * 0.90f, c1[2] * 0.90f };
        ring = dv->vcount;
        for (int i = 0; i < segs; ++i) {
            float a = (2.0f * MK_PI_F * (float)i) / (float)segs;
            float ca = cosf(a), sa = sinf(a);
            dv->verts[dv->vcount++] = (MeshVert){
                p1[0] + (u[0] * ca + v[0] * sa) * r1,
                p1[1] + (u[1] * ca + v[1] * sa) * r1,
                p1[2] + (u[2] * ca + v[2] * sa) * r1,
                d[0], d[1], d[2], c1[0] * 0.90f, c1[1] * 0.90f, c1[2] * 0.90f
            };
        }
        for (int i = 0; i < segs; ++i) {
            uint32_t ni = (uint32_t)((i + 1) % segs);
            dv->inds[dv->icount++] = ctr;
            dv->inds[dv->icount++] = ring + (uint32_t)i;
            dv->inds[dv->icount++] = ring + ni;
        }
    }
}

static void add_ellipsoid(
    DynVec *dv,
    float cx, float cy, float cz,
    float rx, float ry, float rz,
    float pitch_y, float roll_x,
    int segs, int rings,
    const float c_bot[3], const float c_top[3]
) {
    float cp = cosf(pitch_y), sp = sinf(pitch_y);
    float cr = cosf(roll_x),  sr = sinf(roll_x);
    uint32_t south, north, base;

    if (segs < 4 || rings < 2) return;
    if (!dv_reserve_v(dv, (uint32_t)(2 + (rings - 1) * segs)) ||
        !dv_reserve_i(dv, (uint32_t)(segs * 6 + (rings - 2) * segs * 6))) {
        return;
    }

    south = dv->vcount++;
    {
        float ny0 = -sr * (-1.0f), nz0 = cr * (-1.0f);
        float px = sp * nz0, py = ny0, pz = cp * nz0;
        dv->verts[south] = (MeshVert){ cx + px * rz, cy + py * rz, cz + pz * rz, px, py, pz, c_bot[0], c_bot[1], c_bot[2] };
    }
    north = dv->vcount++;
    {
        float ny0 = -sr * 1.0f, nz0 = cr * 1.0f;
        float px = sp * nz0, py = ny0, pz = cp * nz0;
        dv->verts[north] = (MeshVert){ cx + px * rz, cy + py * rz, cz + pz * rz, px, py, pz, c_top[0], c_top[1], c_top[2] };
    }

    base = dv->vcount;
    for (int j = 1; j < rings; ++j) {
        float t = (float)j / (float)rings;
        float phi = -0.5f * MK_PI_F + MK_PI_F * t;
        float cphi = cosf(phi), sphi = sinf(phi);
        float col[3];
        vec3_lerp(c_bot, c_top, t, col);
        for (int i = 0; i < segs; ++i) {
            float th = (2.0f * MK_PI_F * (float)i) / (float)segs;
            float cth = cosf(th), sth = sinf(th);
            float lx = cphi * cth * rx;
            float ly = cphi * sth * ry;
            float lz = sphi * rz;
            float nx = (cphi * cth) / rx;
            float ny = (cphi * sth) / ry;
            float nz = sphi / rz;
            /* Roll X then Pitch Y */
            float ry1 = cr * ly - sr * lz, rz1 = sr * ly + cr * lz;
            float px  = cp * lx + sp * rz1, py = ry1, pz = -sp * lx + cp * rz1;
            float ny1 = cr * ny - sr * nz, nz1 = sr * ny + cr * nz;
            float n[3] = { cp * nx + sp * nz1, ny1, -sp * nx + cp * nz1 };
            vec3_norm(n);
            dv->verts[dv->vcount++] = (MeshVert){ cx + px, cy + py, cz + pz, n[0], n[1], n[2], col[0], col[1], col[2] };
        }
    }

    for (int i = 0; i < segs; ++i) {
        uint32_t ni = (uint32_t)((i + 1) % segs);
        dv->inds[dv->icount++] = south;
        dv->inds[dv->icount++] = base + ni;
        dv->inds[dv->icount++] = base + (uint32_t)i;
    }
    for (int j = 0; j < rings - 2; ++j) {
        uint32_t r0 = base + (uint32_t)(j * segs);
        uint32_t r1 = r0 + (uint32_t)segs;
        for (int i = 0; i < segs; ++i) {
            uint32_t ni = (uint32_t)((i + 1) % segs);
            dv->inds[dv->icount++] = r0 + (uint32_t)i;
            dv->inds[dv->icount++] = r0 + ni;
            dv->inds[dv->icount++] = r1 + ni;
            dv->inds[dv->icount++] = r0 + (uint32_t)i;
            dv->inds[dv->icount++] = r1 + ni;
            dv->inds[dv->icount++] = r1 + (uint32_t)i;
        }
    }
    {
        uint32_t top_r = base + (uint32_t)((rings - 2) * segs);
        for (int i = 0; i < segs; ++i) {
            uint32_t ni = (uint32_t)((i + 1) % segs);
            dv->inds[dv->icount++] = north;
            dv->inds[dv->icount++] = top_r + (uint32_t)i;
            dv->inds[dv->icount++] = top_r + ni;
        }
    }
}

static void add_capsule_seg(
    DynVec *dv, const float p0[3], const float p1[3],
    float r0, float r1, int segs,
    const float c0[3], const float c1[3]
) {
    add_smooth_tube(dv, p0, p1, r0, r1, segs, 2, c0, c1, 0, 0);
    add_ellipsoid(dv, p0[0], p0[1], p0[2], r0, r0, r0, 0.0f, 0.0f, segs, 4, c0, c0);
    add_ellipsoid(dv, p1[0], p1[1], p1[2], r1, r1, r1, 0.0f, 0.0f, segs, 4, c1, c1);
}

static void add_visor_arc(
    DynVec *dv,
    float cx, float cy, float cz,
    float rx, float ry, float rz,
    float pitch_y, float yaw_half,
    float phi0, float phi1,
    int segs, int rings,
    const float col[3]
) {
    float cp = cosf(pitch_y), sp = sinf(pitch_y);
    uint32_t base = dv->vcount;
    if (!dv_reserve_v(dv, (uint32_t)((rings + 1) * (segs + 1))) ||
        !dv_reserve_i(dv, (uint32_t)(rings * segs * 6))) {
        return;
    }
    for (int j = 0; j <= rings; ++j) {
        float tv = (float)j / (float)rings;
        float phi = phi0 + (phi1 - phi0) * tv;
        float cphi = cosf(phi), sphi = sinf(phi);
        for (int i = 0; i <= segs; ++i) {
            float tu = (float)i / (float)segs;
            float th = -yaw_half + 2.0f * yaw_half * tu;
            float cth = cosf(th), sth = sinf(th);
            float lx = cphi * cth * rx, ly = cphi * sth * ry, lz = sphi * rz;
            float px = cp * lx + sp * lz, py = ly, pz = -sp * lx + cp * lz;
            float nx = (cphi * cth) / rx, ny = (cphi * sth) / ry, nz = sphi / rz;
            float n[3] = { cp * nx + sp * nz, ny, -sp * nx + cp * nz };
            vec3_norm(n);
            dv->verts[dv->vcount++] = (MeshVert){ cx + px, cy + py, cz + pz, n[0], n[1], n[2], col[0], col[1], col[2] };
        }
    }
    for (int j = 0; j < rings; ++j) {
        uint32_t r0 = base + (uint32_t)(j * (segs + 1));
        uint32_t r1 = r0 + (uint32_t)(segs + 1);
        for (int i = 0; i < segs; ++i) {
            dv->inds[dv->icount++] = r0 + (uint32_t)i;
            dv->inds[dv->icount++] = r0 + (uint32_t)i + 1u;
            dv->inds[dv->icount++] = r1 + (uint32_t)i + 1u;
            dv->inds[dv->icount++] = r0 + (uint32_t)i;
            dv->inds[dv->icount++] = r1 + (uint32_t)i + 1u;
            dv->inds[dv->icount++] = r1 + (uint32_t)i;
        }
    }
}

typedef struct LoftRing {
    float z, x_off, rx, ry, sq;
    float r, g, b;
} LoftRing;

static void add_loft(DynVec *dv, const LoftRing *rings, int nrings, int segs, int cap_bot, int cap_top) {
    uint32_t base = dv->vcount;
    float pos[16][32][3];
    if (nrings < 2 || nrings > 16 || segs < 4 || segs > 32) return;
    if (!dv_reserve_v(dv, (uint32_t)(nrings * segs + (cap_bot ? segs + 1 : 0) + (cap_top ? segs + 1 : 0))) ||
        !dv_reserve_i(dv, (uint32_t)((nrings - 1) * segs * 6 + (cap_bot ? segs * 3 : 0) + (cap_top ? segs * 3 : 0)))) {
        return;
    }

    for (int j = 0; j < nrings; ++j) {
        const LoftRing *rg = &rings[j];
        for (int i = 0; i < segs; ++i) {
            float a = (2.0f * MK_PI_F * (float)i) / (float)segs;
            float ca = cosf(a), sa = sinf(a);
            float ac = fabsf(ca), as = fabsf(sa);
            float px = rg->x_off + (ac > 1e-6f ? copysignf(powf(ac, rg->sq), ca) : 0.0f) * rg->rx;
            float py = (as > 1e-6f ? copysignf(powf(as, rg->sq), sa) : 0.0f) * rg->ry;
            pos[j][i][0] = px; pos[j][i][1] = py; pos[j][i][2] = rg->z;
        }
    }
    for (int j = 0; j < nrings; ++j) {
        int jp = (j < nrings - 1) ? j + 1 : j;
        int jm = (j > 0) ? j - 1 : j;
        const LoftRing *rg = &rings[j];
        for (int i = 0; i < segs; ++i) {
            int ip = (i + 1) % segs;
            int im = (i + segs - 1) % segs;
            float tx = pos[j][ip][0] - pos[j][im][0];
            float ty = pos[j][ip][1] - pos[j][im][1];
            float tz = pos[j][ip][2] - pos[j][im][2];
            float bx = pos[jp][i][0] - pos[jm][i][0];
            float by = pos[jp][i][1] - pos[jm][i][1];
            float bz = pos[jp][i][2] - pos[jm][i][2];
            float n[3] = { ty * bz - tz * by, tz * bx - tx * bz, tx * by - ty * bx };
            vec3_norm(n);
            dv->verts[dv->vcount++] = (MeshVert){
                pos[j][i][0], pos[j][i][1], pos[j][i][2],
                n[0], n[1], n[2], rg->r, rg->g, rg->b
            };
        }
    }
    for (int j = 0; j < nrings - 1; ++j) {
        uint32_t r0 = base + (uint32_t)(j * segs);
        uint32_t r1 = r0 + (uint32_t)segs;
        for (int i = 0; i < segs; ++i) {
            uint32_t ni = (uint32_t)((i + 1) % segs);
            dv->inds[dv->icount++] = r0 + (uint32_t)i;
            dv->inds[dv->icount++] = r0 + ni;
            dv->inds[dv->icount++] = r1 + ni;
            dv->inds[dv->icount++] = r0 + (uint32_t)i;
            dv->inds[dv->icount++] = r1 + ni;
            dv->inds[dv->icount++] = r1 + (uint32_t)i;
        }
    }
    if (cap_bot) {
        const LoftRing *rg = &rings[0];
        uint32_t ctr = dv->vcount++, ring;
        dv->verts[ctr] = (MeshVert){ rg->x_off, 0.0f, rg->z, 0.0f, 0.0f, -1.0f, rg->r * 0.72f, rg->g * 0.72f, rg->b * 0.72f };
        ring = dv->vcount;
        for (int i = 0; i < segs; ++i) {
            dv->verts[dv->vcount++] = (MeshVert){ pos[0][i][0], pos[0][i][1], pos[0][i][2], 0.0f, 0.0f, -1.0f, rg->r * 0.75f, rg->g * 0.75f, rg->b * 0.75f };
        }
        for (int i = 0; i < segs; ++i) {
            uint32_t ni = (uint32_t)((i + 1) % segs);
            dv->inds[dv->icount++] = ctr;
            dv->inds[dv->icount++] = ring + ni;
            dv->inds[dv->icount++] = ring + (uint32_t)i;
        }
    }
    if (cap_top) {
        int top = nrings - 1;
        const LoftRing *rg = &rings[top];
        uint32_t ctr = dv->vcount++, ring;
        dv->verts[ctr] = (MeshVert){ rg->x_off, 0.0f, rg->z, 0.0f, 0.0f, 1.0f, rg->r * 0.92f, rg->g * 0.92f, rg->b * 0.92f };
        ring = dv->vcount;
        for (int i = 0; i < segs; ++i) {
            dv->verts[dv->vcount++] = (MeshVert){ pos[top][i][0], pos[top][i][1], pos[top][i][2], 0.0f, 0.0f, 1.0f, rg->r * 0.92f, rg->g * 0.92f, rg->b * 0.92f };
        }
        for (int i = 0; i < segs; ++i) {
            uint32_t ni = (uint32_t)((i + 1) % segs);
            dv->inds[dv->icount++] = ctr;
            dv->inds[dv->icount++] = ring + (uint32_t)i;
            dv->inds[dv->icount++] = ring + ni;
        }
    }
}

static void add_oriented_box(
    DynVec *dv,
    const float c[3], const float s[3],
    float yaw_z, float pitch_y,
    const float col[3], float top_boost, float bot_darken
) {
    float cy = cosf(yaw_z), sy = sinf(yaw_z);
    float cp = cosf(pitch_y), sp = sinf(pitch_y);
    float hx = s[0] * 0.5f, hy = s[1] * 0.5f, hz = s[2] * 0.5f;
    float p[8][3];
    static const float corners[8][3] = {
        {-1,-1,-1}, { 1,-1,-1}, { 1, 1,-1}, {-1, 1,-1},
        {-1,-1, 1}, { 1,-1, 1}, { 1, 1, 1}, {-1, 1, 1}
    };
    static const int faces[6][4] = {
        {4,5,6,7}, {3,2,1,0}, {2,3,7,6}, {0,1,5,4}, {1,2,6,5}, {3,0,4,7}
    };
    static const float fn[6][3] = {
        {0,0,1}, {0,0,-1}, {0,1,0}, {0,-1,0}, {1,0,0}, {-1,0,0}
    };
    static const float shade[6] = { 1.0f, 0.0f, 0.90f, 0.98f, 0.95f, 0.80f };

    for (int i = 0; i < 8; ++i) {
        float lx = corners[i][0] * hx, ly = corners[i][1] * hy, lz = corners[i][2] * hz;
        float px = cp * lx + sp * lz, py = ly, pz = -sp * lx + cp * lz;
        p[i][0] = c[0] + cy * px - sy * py;
        p[i][1] = c[1] + sy * px + cy * py;
        p[i][2] = c[2] + pz;
    }
    for (int f = 0; f < 6; ++f) {
        float lx = fn[f][0], ly = fn[f][1], lz = fn[f][2];
        float nx1 = cp * lx + sp * lz, ny1 = ly, nz1 = -sp * lx + cp * lz;
        float n[3] = { cy * nx1 - sy * ny1, sy * nx1 + cy * ny1, nz1 };
        float mul = (f == 0) ? top_boost : (f == 1 ? bot_darken : shade[f]);
        float fc[3] = {
            fminf(1.0f, col[0] * mul),
            fminf(1.0f, col[1] * mul),
            fminf(1.0f, col[2] * mul)
        };
        add_tri(dv, p[faces[f][0]], p[faces[f][1]], p[faces[f][2]], n, n, n, fc, fc, fc);
        add_tri(dv, p[faces[f][0]], p[faces[f][2]], p[faces[f][3]], n, n, n, fc, fc, fc);
    }
}

static void add_weapon_box(
    DynVec *dv, const float origin[3], float yaw_z, float pitch_y,
    float lx, float ly, float lz, float sx, float sy, float sz,
    const float col[3], float top_boost
) {
    float cy = cosf(yaw_z), syz = sinf(yaw_z);
    float cp = cosf(pitch_y), sp = sinf(pitch_y);
    float px = cp * lx + sp * lz, py = ly, pz = -sp * lx + cp * lz;
    float wc[3] = {
        origin[0] + cy * px - syz * py,
        origin[1] + syz * px + cy * py,
        origin[2] + pz
    };
    float szv[3] = { sx, sy, sz };
    add_oriented_box(dv, wc, szv, yaw_z, pitch_y, col, top_boost, 0.65f);
}

static void add_weapon_tube(
    DynVec *dv, const float origin[3], float yaw_z, float pitch_y,
    float x0, float x1, float ly, float lz, float r0, float r1, int segs,
    const float col[3]
) {
    float cy = cosf(yaw_z), syz = sinf(yaw_z);
    float cp = cosf(pitch_y), sp = sinf(pitch_y);
    float p0x = cp * x0 + sp * lz, p0z = -sp * x0 + cp * lz;
    float p1x = cp * x1 + sp * lz, p1z = -sp * x1 + cp * lz;
    float a[3] = { origin[0] + cy * p0x - syz * ly, origin[1] + syz * p0x + cy * ly, origin[2] + p0z };
    float b[3] = { origin[0] + cy * p1x - syz * ly, origin[1] + syz * p1x + cy * ly, origin[2] + p1z };
    add_smooth_tube(dv, a, b, r0, r1, segs, 1, col, col, 1, 1);
}

static void add_loft_y(DynVec *dv, float cy_off, const LoftRing *rings, int nrings, int segs, int cap_bot, int cap_top) {
    uint32_t base = dv->vcount;
    float pos[16][32][3];
    if (nrings < 2 || nrings > 16 || segs < 4 || segs > 32) return;
    if (!dv_reserve_v(dv, (uint32_t)(nrings * segs + (cap_bot ? segs + 1 : 0) + (cap_top ? segs + 1 : 0))) ||
        !dv_reserve_i(dv, (uint32_t)((nrings - 1) * segs * 6 + (cap_bot ? segs * 3 : 0) + (cap_top ? segs * 3 : 0)))) {
        return;
    }
    for (int j = 0; j < nrings; ++j) {
        const LoftRing *rg = &rings[j];
        for (int i = 0; i < segs; ++i) {
            float a = (2.0f * MK_PI_F * (float)i) / (float)segs;
            float ca = cosf(a), sa = sinf(a);
            float ac = fabsf(ca), as = fabsf(sa);
            float px = rg->x_off + (ac > 1e-6f ? copysignf(powf(ac, rg->sq), ca) : 0.0f) * rg->rx;
            float py = cy_off + (as > 1e-6f ? copysignf(powf(as, rg->sq), sa) : 0.0f) * rg->ry;
            pos[j][i][0] = px; pos[j][i][1] = py; pos[j][i][2] = rg->z;
        }
    }
    for (int j = 0; j < nrings; ++j) {
        int jp = (j < nrings - 1) ? j + 1 : j;
        int jm = (j > 0) ? j - 1 : j;
        const LoftRing *rg = &rings[j];
        for (int i = 0; i < segs; ++i) {
            int ip = (i + 1) % segs;
            int im = (i + segs - 1) % segs;
            float tx = pos[j][ip][0] - pos[j][im][0];
            float ty = pos[j][ip][1] - pos[j][im][1];
            float tz = pos[j][ip][2] - pos[j][im][2];
            float bx = pos[jp][i][0] - pos[jm][i][0];
            float by = pos[jp][i][1] - pos[jm][i][1];
            float bz = pos[jp][i][2] - pos[jm][i][2];
            float n[3] = { ty * bz - tz * by, tz * bx - tx * bz, tx * by - ty * bx };
            vec3_norm(n);
            dv->verts[dv->vcount++] = (MeshVert){
                pos[j][i][0], pos[j][i][1], pos[j][i][2],
                n[0], n[1], n[2], rg->r, rg->g, rg->b
            };
        }
    }
    for (int j = 0; j < nrings - 1; ++j) {
        uint32_t r0 = base + (uint32_t)(j * segs);
        uint32_t r1 = r0 + (uint32_t)segs;
        for (int i = 0; i < segs; ++i) {
            uint32_t ni = (uint32_t)((i + 1) % segs);
            dv->inds[dv->icount++] = r0 + (uint32_t)i;
            dv->inds[dv->icount++] = r0 + ni;
            dv->inds[dv->icount++] = r1 + ni;
            dv->inds[dv->icount++] = r0 + (uint32_t)i;
            dv->inds[dv->icount++] = r1 + ni;
            dv->inds[dv->icount++] = r1 + (uint32_t)i;
        }
    }
    if (cap_bot) {
        const LoftRing *rg = &rings[0];
        uint32_t ctr = dv->vcount++, ring = dv->vcount;
        dv->verts[ctr] = (MeshVert){ rg->x_off, cy_off, rg->z, 0.0f, 0.0f, -1.0f, rg->r * 0.72f, rg->g * 0.72f, rg->b * 0.72f };
        for (int i = 0; i < segs; ++i) {
            dv->verts[dv->vcount++] = (MeshVert){ pos[0][i][0], pos[0][i][1], pos[0][i][2], 0.0f, 0.0f, -1.0f, rg->r * 0.75f, rg->g * 0.75f, rg->b * 0.75f };
        }
        for (int i = 0; i < segs; ++i) {
            uint32_t ni = (uint32_t)((i + 1) % segs);
            dv->inds[dv->icount++] = ctr; dv->inds[dv->icount++] = ring + ni; dv->inds[dv->icount++] = ring + (uint32_t)i;
        }
    }
    if (cap_top) {
        int top = nrings - 1;
        const LoftRing *rg = &rings[top];
        uint32_t ctr = dv->vcount++, ring = dv->vcount;
        dv->verts[ctr] = (MeshVert){ rg->x_off, cy_off, rg->z, 0.0f, 0.0f, 1.0f, rg->r * 0.92f, rg->g * 0.92f, rg->b * 0.92f };
        for (int i = 0; i < segs; ++i) {
            dv->verts[dv->vcount++] = (MeshVert){ pos[top][i][0], pos[top][i][1], pos[top][i][2], 0.0f, 0.0f, 1.0f, rg->r * 0.92f, rg->g * 0.92f, rg->b * 0.92f };
        }
        for (int i = 0; i < segs; ++i) {
            uint32_t ni = (uint32_t)((i + 1) % segs);
            dv->inds[dv->icount++] = ctr; dv->inds[dv->icount++] = ring + (uint32_t)i; dv->inds[dv->icount++] = ring + ni;
        }
    }
}

/* Open-front split coat shell (C-arc spanning [gap .. 2*pi - gap]) with inner lining & front lapel edges. */
static void add_open_coat_loft(DynVec *dv, const LoftRing *rings, int nrings, int segs,
                               float gap_half_rad, float thick) {
    float po[10][20][3], pi[10][20][3];
    if (nrings < 2 || nrings > 10 || segs < 4 || segs > 18) return;
    for (int j = 0; j < nrings; ++j) {
        const LoftRing *rg = &rings[j];
        for (int i = 0; i <= segs; ++i) {
            float u = (float)i / (float)segs;
            float a = gap_half_rad + (2.0f * MK_PI_F - 2.0f * gap_half_rad) * u;
            float ca = cosf(a), sa = sinf(a);
            float ac = fabsf(ca), as = fabsf(sa);
            float ox = (ac > 1e-6f ? copysignf(powf(ac, rg->sq), ca) : 0.0f);
            float oy = (as > 1e-6f ? copysignf(powf(as, rg->sq), sa) : 0.0f);
            po[j][i][0] = rg->x_off + ox * rg->rx;
            po[j][i][1] = oy * rg->ry;
            po[j][i][2] = rg->z;
            pi[j][i][0] = rg->x_off + ox * fmaxf(0.02f, rg->rx - thick);
            pi[j][i][1] = oy * fmaxf(0.02f, rg->ry - thick);
            pi[j][i][2] = rg->z;
        }
    }
    for (int j = 0; j < nrings - 1; ++j) {
        float c0[3] = { rings[j].r, rings[j].g, rings[j].b };
        float c1[3] = { rings[j + 1].r, rings[j + 1].g, rings[j + 1].b };
        float ci[3] = { rings[j].r * 0.56f, rings[j].g * 0.56f, rings[j].b * 0.58f };
        for (int i = 0; i < segs; ++i) {
            float e1[3] = { po[j][i + 1][0] - po[j][i][0], po[j][i + 1][1] - po[j][i][1], po[j][i + 1][2] - po[j][i][2] };
            float e2[3] = { po[j + 1][i][0] - po[j][i][0], po[j + 1][i][1] - po[j][i][1], po[j + 1][i][2] - po[j][i][2] };
            float n[3]  = { e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0] };
            float ni[3];
            vec3_norm(n);
            ni[0] = -n[0]; ni[1] = -n[1]; ni[2] = -n[2];
            add_tri(dv, po[j][i], po[j][i + 1], po[j + 1][i + 1], n, n, n, c0, c0, c1);
            add_tri(dv, po[j][i], po[j + 1][i + 1], po[j + 1][i], n, n, n, c0, c1, c1);
            add_tri(dv, pi[j][i + 1], pi[j][i], pi[j + 1][i], ni, ni, ni, ci, ci, ci);
            add_tri(dv, pi[j][i + 1], pi[j + 1][i], pi[j + 1][i + 1], ni, ni, ni, ci, ci, ci);
        }
        /* Sealed vertical front lapel edges */
        {
            float nf[3] = { 0.85f, -0.52f, 0.0f }, nf2[3] = { 0.85f, 0.52f, 0.0f };
            add_tri(dv, pi[j][0], po[j][0], po[j + 1][0], nf, nf, nf, c0, c0, c1);
            add_tri(dv, pi[j][0], po[j + 1][0], pi[j + 1][0], nf, nf, nf, c0, c1, c1);
            add_tri(dv, po[j][segs], pi[j][segs], pi[j + 1][segs], nf2, nf2, nf2, c0, c0, c1);
            add_tri(dv, po[j][segs], pi[j + 1][segs], po[j + 1][segs], nf2, nf2, nf2, c0, c1, c1);
        }
    }
    /* Bottom hem thickness rim */
    {
        float nb[3] = { 0.0f, 0.0f, -1.0f };
        float cb[3] = { rings[0].r * 0.65f, rings[0].g * 0.65f, rings[0].b * 0.65f };
        for (int i = 0; i < segs; ++i) {
            add_tri(dv, po[0][i + 1], po[0][i], pi[0][i], nb, nb, nb, cb, cb, cb);
            add_tri(dv, po[0][i + 1], pi[0][i], pi[0][i + 1], nb, nb, nb, cb, cb, cb);
        }
    }
}

/* Sculpted tactical boot with lugged sole, heel block, toe cap, laced vamp & ankle cuff (flat on z=0). */
static void add_combat_boot(DynVec *dv, float yh, float ws,
                            const float c_sole[3], const float c_boot[3], const float c_lace[3]) {
    float sole_c[3]  = { 0.044f, yh, 0.013f }, sole_s[3]  = { 0.236f, 0.096f * ws, 0.026f };
    float heel_c[3]  = { -0.040f, yh, 0.056f }, heel_s[3] = { 0.088f, 0.088f * ws, 0.070f };
    float vamp_c[3]  = { 0.048f, yh, 0.052f }, vamp_s[3]  = { 0.132f, 0.086f * ws, 0.052f };
    float ank0[3]    = { -0.004f, yh, 0.055f }, ank1[3]   = { 0.002f, yh, 0.145f };
    add_oriented_box(dv, sole_c, sole_s, 0.0f, 0.0f, c_sole, 1.04f, 0.72f);
    add_oriented_box(dv, heel_c, heel_s, 0.0f, 0.0f, c_boot, 1.06f, 0.70f);
    add_ellipsoid(dv, 0.108f, yh, 0.044f, 0.072f, 0.048f * ws, 0.036f, 0.08f, 0.0f, 8, 4, c_boot, c_lace);
    add_oriented_box(dv, vamp_c, vamp_s, 0.0f, 0.24f, c_lace, 1.08f, 0.74f);
    add_smooth_tube(dv, ank0, ank1, 0.048f * ws, 0.050f * ws, 8, 1, c_boot, c_lace, 0, 1);
}

/* Realistic 7.3-head leg (ankle=0.08, knee=0.46, hip=0.84, L1=L2=0.38m) with tapered trousers & armor. */
static void add_realistic_leg(DynVec *dv, int side, float yh, int heavy, int has_kneepad, int has_holster,
                              const float c_pant[3], const float c_pant_hi[3],
                              const float c_pad[3], const float c_strap[3],
                              const float c_sole[3], const float c_boot[3]) {
    float sy = (float)side;
    float sc = heavy ? 1.16f : 1.00f;
    float ank[3] = { 0.000f, yh, 0.080f };
    float kne[3] = { 0.008f, yh, 0.460f };
    float hip[3] = { 0.000f, yh, 0.840f };
    float f0[3]  = { -0.080f, yh, 0.045f }, f1[3] = { 0.180f, yh, 0.045f };
    uint8_t b_foot  = (side > 0) ? MK_BONE_L_FOOT  : MK_BONE_R_FOOT;
    uint8_t b_shin  = (side > 0) ? MK_BONE_L_SHIN  : MK_BONE_R_SHIN;
    uint8_t b_thigh = (side > 0) ? MK_BONE_L_THIGH : MK_BONE_R_THIGH;
    uint32_t vs;

    /* Grounded boot (flags=4u -> preserves dark natural leather/rubber) */
    vs = dv->vcount;
    add_combat_boot(dv, yh, sc, c_sole, c_boot, c_strap);
    dv_tag_bone_range(dv, vs, b_foot, f0, f1, 4u);

    /* Anatomical tapered shin/calf trouser loft with folded boot cuff */
    vs = dv->vcount;
    {
        LoftRing shin[6] = {
            { 0.120f, -0.004f, 0.054f * sc, 0.052f * sc, 0.88f, c_pant[0] * 0.86f, c_pant[1] * 0.86f, c_pant[2] * 0.86f },
            { 0.175f, -0.006f, 0.055f * sc, 0.053f * sc, 0.88f, c_pant[0],    c_pant[1],    c_pant[2]    },
            { 0.290f, -0.012f, 0.066f * sc, 0.061f * sc, 0.86f, c_pant_hi[0], c_pant_hi[1], c_pant_hi[2] },
            { 0.375f, -0.006f, 0.064f * sc, 0.060f * sc, 0.86f, c_pant_hi[0], c_pant_hi[1], c_pant_hi[2] },
            { 0.440f,  0.006f, 0.058f * sc, 0.057f * sc, 0.85f, c_pant[0],    c_pant[1],    c_pant[2]    },
            { 0.485f,  0.006f, 0.060f * sc, 0.058f * sc, 0.85f, c_pant[0],    c_pant[1],    c_pant[2]    }
        };
        add_loft_y(dv, yh, shin, 6, 8, 1, 0);
        /* Rounded knee-cap overlap sphere centered at kne (zero shin/thigh split during deep crouch/ukemi) */
        add_ellipsoid(dv, kne[0], yh, kne[2], 0.062f * sc, 0.059f * sc, 0.064f * sc, 0.0f, 0.0f, 6, 4, c_pant, c_pant_hi);
    }
    dv_tag_bone_range(dv, vs, b_shin, kne, ank, 0u);

    if (has_kneepad) {
        /* Curved hard-shell tactical kneepad + rear elastic straps (natural dark pad or armor greave) */
        vs = dv->vcount;
        {
            float kp_c[3] = { 0.052f * sc, yh, 0.458f }, kp_s[3] = { 0.036f * sc, 0.084f * sc, 0.098f };
            float st_c[3] = { -0.012f, yh, 0.458f }, st_s[3] = { 0.116f * sc, 0.118f * sc, 0.030f };
            add_oriented_box(dv, kp_c, kp_s, 0.0f, 0.06f, c_pad, 1.12f, 0.70f);
            add_oriented_box(dv, st_c, st_s, 0.0f, 0.0f, c_strap, 1.04f, 0.72f);
            if (heavy) {
                float gr_c[3] = { 0.052f * sc, yh, 0.285f }, gr_s[3] = { 0.036f * sc, 0.092f * sc, 0.215f };
                add_oriented_box(dv, gr_c, gr_s, 0.0f, -0.05f, c_pad, 1.14f, 0.68f);
            }
        }
        dv_tag_bone_range(dv, vs, b_shin, kne, ank, heavy ? 0u : 4u);
    }

    /* Sculpted anatomical thigh loft + rounded hip-socket sphere tucked seamlessly into pelvis */
    vs = dv->vcount;
    {
        LoftRing thigh[6] = {
            { 0.455f,  0.006f, 0.062f * sc, 0.060f * sc, 0.86f, c_pant[0],    c_pant[1],    c_pant[2]    },
            { 0.560f,  0.008f, 0.075f * sc, 0.072f * sc, 0.84f, c_pant_hi[0], c_pant_hi[1], c_pant_hi[2] },
            { 0.675f,  0.006f, 0.085f * sc, 0.080f * sc, 0.82f, c_pant_hi[0], c_pant_hi[1], c_pant_hi[2] },
            { 0.775f,  0.002f, 0.090f * sc, 0.085f * sc, 0.82f, c_pant[0],    c_pant[1],    c_pant[2]    },
            { 0.840f,  0.000f, 0.090f * sc, 0.086f * sc, 0.84f, c_pant[0],    c_pant[1],    c_pant[2]    },
            { 0.885f,  0.000f, 0.072f * sc, 0.070f * sc, 0.88f, c_pant[0],    c_pant[1],    c_pant[2]    }
        };
        add_loft_y(dv, yh, thigh, 6, 8, 0, 1);
        add_ellipsoid(dv, hip[0], yh, hip[2], 0.088f * sc, 0.084f * sc, 0.088f * sc, 0.0f, 0.0f, 6, 4, c_pant, c_pant_hi);
        /* Side cargo pocket with flap trim */
        {
            float pk_c[3] = { 0.006f, yh + sy * 0.078f * sc, 0.635f };
            float pk_s[3] = { 0.095f, 0.028f, 0.115f };
            add_oriented_box(dv, pk_c, pk_s, 0.0f, 0.04f, c_pant, 1.08f, 0.72f);
        }
    }
    dv_tag_bone_range(dv, vs, b_thigh, hip, kne, 0u);

    if (has_holster && side < 0) {
        /* Drop-leg tactical holster & twin thigh webbing straps (natural dark leather/nylon) */
        vs = dv->vcount;
        {
            float hc[3] = { 0.008f, yh - 0.086f * sc, 0.680f }, hs[3] = { 0.084f, 0.042f, 0.135f };
            float s1c[3] = { 0.004f, yh, 0.715f }, s1s[3] = { 0.168f * sc, 0.166f * sc, 0.022f };
            float s2c[3] = { 0.004f, yh, 0.635f }, s2s[3] = { 0.160f * sc, 0.158f * sc, 0.022f };
            add_oriented_box(dv, hc, hs, 0.0f, 0.08f, c_boot, 1.08f, 0.68f);
            add_oriented_box(dv, s1c, s1s, 0.0f, 0.0f, c_strap, 1.02f, 0.74f);
            add_oriented_box(dv, s2c, s2s, 0.0f, 0.0f, c_strap, 1.02f, 0.74f);
        }
        dv_tag_bone_range(dv, vs, b_thigh, hip, kne, 4u);
    } else if (heavy) {
        /* Heavy chamfered thigh armor plate */
        vs = dv->vcount;
        {
            float tc[3] = { 0.026f, yh + sy * 0.072f * sc, 0.695f }, ts[3] = { 0.138f, 0.046f, 0.168f };
            add_oriented_box(dv, tc, ts, 0.0f, 0.06f, c_pad, 1.12f, 0.68f);
        }
        dv_tag_bone_range(dv, vs, b_thigh, hip, kne, 0u);
    }
}

/* Lean straight limb segment (1 ring, optional rounded caps only where uncovered by a joint sphere). */
static void add_limb_seg(
    DynVec *dv, const float p0[3], const float p1[3],
    float r0, float r1, int segs,
    const float c0[3], const float c1[3],
    int cap0, int cap1
) {
    add_smooth_tube(dv, p0, p1, r0, r1, segs, 1, c0, c1, 0, 0);
    if (cap0) add_ellipsoid(dv, p0[0], p0[1], p0[2], r0, r0, r0, 0.0f, 0.0f, segs, 3, c0, c0);
    if (cap1) add_ellipsoid(dv, p1[0], p1[1], p1[2], r1, r1, r1, 0.0f, 0.0f, segs, 3, c1, c1);
}

/* Smooth elliptical waist belt hugging hip curvature + chamfered buckle & belt loops (zero blocky plank!). */
static void add_contoured_belt(
    DynVec *dv, float z_c, float h, float x_off, float rx, float ry, float sq,
    const float c_belt[3], const float c_buckle[3], int has_buckle
) {
    float c_hi[3] = { fminf(1.0f, c_belt[0] * 1.10f), fminf(1.0f, c_belt[1] * 1.10f), fminf(1.0f, c_belt[2] * 1.10f) };
    float c_lo[3] = { c_belt[0] * 0.78f, c_belt[1] * 0.78f, c_belt[2] * 0.78f };
    LoftRing br[4] = {
        { z_c - h * 0.50f, x_off, rx * 0.96f, ry * 0.96f, sq, c_lo[0],   c_lo[1],   c_lo[2]   },
        { z_c - h * 0.34f, x_off, rx,         ry,         sq, c_belt[0], c_belt[1], c_belt[2] },
        { z_c + h * 0.34f, x_off, rx,         ry,         sq, c_hi[0],   c_hi[1],   c_hi[2]   },
        { z_c + h * 0.50f, x_off, rx * 0.96f, ry * 0.96f, sq, c_lo[0],   c_lo[1],   c_lo[2]   }
    };
    add_loft(dv, br, 4, 12, 0, 0);
    if (has_buckle) {
        float bc[3] = { x_off + rx + 0.005f, 0.0f, z_c };
        float bs[3] = { 0.014f, 0.046f, h * 0.92f };
        float kc[3] = { x_off + rx + 0.006f, 0.032f, z_c };
        float ks[3] = { 0.014f, 0.014f, h * 1.06f };
        add_oriented_box(dv, bc, bs, 0.0f, 0.0f, c_buckle, 1.14f, 0.76f);
        add_oriented_box(dv, kc, ks, -0.15f, 0.0f, c_belt, 1.08f, 0.74f);
    }
}

/* Outward-normal CCW quad helper (4 shared vertices + 6 indices -> 33% fewer VS invocations than 2x add_tri!). */
static void add_frame_quad(
    DynVec *dv,
    const float a[3], const float b[3], const float c[3], const float d[3],
    const float col[3]
) {
    float e1[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
    float e2[3] = { c[0] - a[0], c[1] - a[1], c[2] - a[2] };
    float n[3]  = {
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0]
    };
    uint32_t base;
    vec3_norm(n);
    if (!dv_reserve_v(dv, 4u) || !dv_reserve_i(dv, 6u)) return;
    base = dv->vcount;
    dv->verts[base + 0u] = (MeshVert){ a[0], a[1], a[2], n[0], n[1], n[2], col[0], col[1], col[2] };
    dv->verts[base + 1u] = (MeshVert){ b[0], b[1], b[2], n[0], n[1], n[2], col[0], col[1], col[2] };
    dv->verts[base + 2u] = (MeshVert){ c[0], c[1], c[2], n[0], n[1], n[2], col[0], col[1], col[2] };
    dv->verts[base + 3u] = (MeshVert){ d[0], d[1], d[2], n[0], n[1], n[2], col[0], col[1], col[2] };
    dv->vcount += 4u;
    dv->inds[dv->icount++] = base + 0u;
    dv->inds[dv->icount++] = base + 1u;
    dv->inds[dv->icount++] = base + 2u;
    dv->inds[dv->icount++] = base + 0u;
    dv->inds[dv->icount++] = base + 2u;
    dv->inds[dv->icount++] = base + 3u;
}

static void make_ring4(
    float out[4][3], const float ctr[3],
    const float u[3], const float v[3], float hu, float hv
) {
    static const float SU[4] = {  1.0f, -1.0f, -1.0f,  1.0f };
    static const float SV[4] = {  1.0f,  1.0f, -1.0f, -1.0f };
    for (int k = 0; k < 4; ++k) {
        out[k][0] = ctr[0] + u[0] * (SU[k] * hu) + v[0] * (SV[k] * hv);
        out[k][1] = ctr[1] + u[1] * (SU[k] * hu) + v[1] * (SV[k] * hv);
        out[k][2] = ctr[2] + u[2] * (SU[k] * hu) + v[2] * (SV[k] * hv);
    }
}

/* Watertight 2-segment articulated finger or thumb (18 tris total!) with clear dorsal/palmar shading & tip nail/pad. */
static void add_bent_finger(
    DynVec *dv,
    const float base[3],
    const float u[3], const float v_dors[3], const float w_dir[3],
    float len1, float len2,
    float hu0, float hv0, float hu1, float hv1, float hu2, float hv2,
    float curl1, float curl2,
    const float c_dors[3], const float c_palm[3], const float c_tip[3]
) {
    float c1 = cosf(curl1), s1 = sinf(curl1);
    float c2 = cosf(curl2), s2 = sinf(curl2);
    /* Rotate (w_dir, v_dors) toward -v_dors (palm inward) */
    float w1[3] = { w_dir[0] * c1 - v_dors[0] * s1, w_dir[1] * c1 - v_dors[1] * s1, w_dir[2] * c1 - v_dors[2] * s1 };
    float v1[3] = { v_dors[0] * c1 + w_dir[0] * s1, v_dors[1] * c1 + w_dir[1] * s1, v_dors[2] * c1 + w_dir[2] * s1 };
    float w2[3] = { w_dir[0] * c2 - v_dors[0] * s2, w_dir[1] * c2 - v_dors[1] * s2, w_dir[2] * c2 - v_dors[2] * s2 };
    float v2[3] = { v_dors[0] * c2 + w_dir[0] * s2, v_dors[1] * c2 + w_dir[1] * s2, v_dors[2] * c2 + w_dir[2] * s2 };
    float vm[3] = { v1[0] + v2[0], v1[1] + v2[1], v1[2] + v2[2] };
    float p1[3] = { base[0] + w1[0] * len1, base[1] + w1[1] * len1, base[2] + w1[2] * len1 };
    float p2[3] = { p1[0] + w2[0] * len2,   p1[1] + w2[1] * len2,   p1[2] + w2[2] * len2 };
    float r0[4][3], r1[4][3], r2[4][3];
    float c_side[3] = { (c_dors[0] + c_palm[0]) * 0.5f, (c_dors[1] + c_palm[1]) * 0.5f, (c_dors[2] + c_palm[2]) * 0.5f };

    vec3_norm(vm);
    make_ring4(r0, base, u, v1, hu0, hv0);
    make_ring4(r1, p1,   u, vm, hu1, hv1);
    make_ring4(r2, p2,   u, v2, hu2, hv2);

    /* Proximal phalanx: dorsal(0), pinky(1), palm(2), thumb(3) */
    add_frame_quad(dv, r0[0], r0[1], r1[1], r1[0], c_dors);
    add_frame_quad(dv, r0[1], r0[2], r1[2], r1[1], c_side);
    add_frame_quad(dv, r0[2], r0[3], r1[3], r1[2], c_palm);
    add_frame_quad(dv, r0[3], r0[0], r1[0], r1[3], c_side);

    /* Distal phalanx: subtle dorsal fingernail / glove-tip accent */
    add_frame_quad(dv, r1[0], r1[1], r2[1], r2[0], c_tip);
    add_frame_quad(dv, r1[1], r1[2], r2[2], r2[1], c_side);
    add_frame_quad(dv, r1[2], r1[3], r2[3], r2[2], c_palm);
    add_frame_quad(dv, r1[3], r1[0], r2[0], r2[3], c_side);

    /* Closed rounded fingertip cap */
    add_frame_quad(dv, r2[0], r2[1], r2[2], r2[3], c_tip);
}

/* Sculpted 5-fingered anatomical human/gloved hand (~114 tris, crystal-clear separated fingers & opposable thumb!).
 * grip: 0 = natural relaxed open curl, 1 = gripping rifle/tablet. bare_skin: 1 = skin + subtle fingernails, 0 = glove + knuckle bar. */
static void add_sculpted_hand(
    DynVec *dv,
    const float wr[3], const float dir_in[3], const float palm_in[3], const float thumb_in[3],
    float scale, int grip, int bare_skin,
    const float c_main[3], const float c_shade[3], const float c_accent[3]
) {
    float fw[3] = { dir_in[0], dir_in[1], dir_in[2] };
    float fu[3], fv[3], dot_ut, dot_vp;
    float s = scale;
    float palm_len = 0.062f * s;
    float wr_in[3], kn_ctr[3], r_wr[4][3], r_kn[4][3];
    float c_tip[3], c_kn[3];

    vec3_norm(fw);
    dot_ut = thumb_in[0] * fw[0] + thumb_in[1] * fw[1] + thumb_in[2] * fw[2];
    fu[0] = thumb_in[0] - fw[0] * dot_ut;
    fu[1] = thumb_in[1] - fw[1] * dot_ut;
    fu[2] = thumb_in[2] - fw[2] * dot_ut;
    vec3_norm(fu);
    fv[0] = fw[1] * fu[2] - fw[2] * fu[1];
    fv[1] = fw[2] * fu[0] - fw[0] * fu[2];
    fv[2] = fw[0] * fu[1] - fw[1] * fu[0];
    vec3_norm(fv);
    dot_vp = fv[0] * palm_in[0] + fv[1] * palm_in[1] + fv[2] * palm_in[2];
    if (dot_vp > 0.0f) {
        fv[0] = -fv[0]; fv[1] = -fv[1]; fv[2] = -fv[2];
        fu[0] = -fu[0]; fu[1] = -fu[1]; fu[2] = -fu[2];
    }
    {
        float t_sign = ((fu[0] * thumb_in[0] + fu[1] * thumb_in[1] + fu[2] * thumb_in[2]) >= 0.0f) ? 1.0f : -1.0f;

        if (bare_skin) {
            c_tip[0] = fminf(1.0f, c_main[0] * 1.04f + 0.03f);
            c_tip[1] = fminf(1.0f, c_main[1] * 1.01f + 0.01f);
            c_tip[2] = fminf(1.0f, c_main[2] * 1.01f + 0.01f);
            c_kn[0] = c_main[0] * 0.96f; c_kn[1] = c_main[1] * 0.93f; c_kn[2] = c_main[2] * 0.92f;
        } else {
            c_tip[0] = c_shade[0]; c_tip[1] = c_shade[1]; c_tip[2] = c_shade[2];
            c_kn[0]  = c_accent[0]; c_kn[1]  = c_accent[1]; c_kn[2]  = c_accent[2];
        }

        /* 1. Sculpted tapered palm seated smoothly into wrist cap (zero wrist notch!) */
        wr_in[0]  = wr[0] - fw[0] * (0.008f * s);
        wr_in[1]  = wr[1] - fw[1] * (0.008f * s);
        wr_in[2]  = wr[2] - fw[2] * (0.008f * s);
        kn_ctr[0] = wr[0] + fw[0] * palm_len;
        kn_ctr[1] = wr[1] + fw[1] * palm_len;
        kn_ctr[2] = wr[2] + fw[2] * palm_len;
        make_ring4(r_wr, wr_in,  fu, fv, 0.024f * s, 0.014f * s);
        make_ring4(r_kn, kn_ctr, fu, fv, 0.036f * s, 0.011f * s);
        add_frame_quad(dv, r_wr[0], r_wr[1], r_kn[1], r_kn[0], c_main);
        add_frame_quad(dv, r_wr[1], r_wr[2], r_kn[2], r_kn[1], c_shade);
        add_frame_quad(dv, r_wr[2], r_wr[3], r_kn[3], r_kn[2], c_shade);
        add_frame_quad(dv, r_wr[3], r_wr[0], r_kn[0], r_kn[3], c_main);
        add_frame_quad(dv, r_wr[0], r_wr[3], r_wr[2], r_wr[1], c_shade);
        add_frame_quad(dv, r_kn[0], r_kn[1], r_kn[2], r_kn[3], c_kn);

        /* Armored knuckle guard bar on tactical gloves */
        if (!bare_skin) {
            float k0[3], k1[3], kr0[4][3], kr1[4][3];
            k0[0] = wr[0] + fw[0] * (palm_len * 0.72f) + fv[0] * (0.011f * s);
            k0[1] = wr[1] + fw[1] * (palm_len * 0.72f) + fv[1] * (0.011f * s);
            k0[2] = wr[2] + fw[2] * (palm_len * 0.72f) + fv[2] * (0.011f * s);
            k1[0] = kn_ctr[0] + fv[0] * (0.011f * s);
            k1[1] = kn_ctr[1] + fv[1] * (0.011f * s);
            k1[2] = kn_ctr[2] + fv[2] * (0.011f * s);
            make_ring4(kr0, k0, fu, fv, 0.034f * s, 0.005f * s);
            make_ring4(kr1, k1, fu, fv, 0.036f * s, 0.005f * s);
            add_frame_quad(dv, kr0[0], kr0[1], kr1[1], kr1[0], c_accent);
            add_frame_quad(dv, kr0[1], kr0[2], kr1[2], kr1[1], c_shade);
            add_frame_quad(dv, kr0[3], kr0[0], kr1[0], kr1[3], c_shade);
            add_frame_quad(dv, kr1[0], kr1[1], kr1[2], kr1[3], c_accent);
        }

        /* 2. Four clearly separated individual fingers (Index, Middle, Ring, Pinky) */
        {
            static const float F_OFF[4]   = {  0.0265f,  0.0088f, -0.0092f, -0.0265f };
            static const float F_LEN1[4]  = {  0.034f,   0.038f,   0.035f,   0.027f  };
            static const float F_LEN2[4]  = {  0.029f,   0.033f,   0.030f,   0.023f  };
            static const float F_RAD[4]   = {  0.0062f,  0.0065f,  0.0060f,  0.0052f };
            static const float F_SPLAY[4] = {  0.08f,    0.01f,   -0.05f,   -0.12f   };
            static const float F_PUSH[4]  = {  0.000f,   0.003f,   0.000f,  -0.005f  };

            for (int f = 0; f < 4; ++f) {
                float off = t_sign * F_OFF[f] * s;
                float sp  = t_sign * (grip ? F_SPLAY[f] * 0.45f : F_SPLAY[f]);
                float cs = cosf(sp), sn = sinf(sp);
                float fu_f[3] = { fu[0] * cs - fw[0] * sn, fu[1] * cs - fw[1] * sn, fu[2] * cs - fw[2] * sn };
                float fw_f[3] = { fw[0] * cs + fu[0] * sn, fw[1] * cs + fu[1] * sn, fw[2] * cs + fu[2] * sn };
                float f_base[3] = {
                    kn_ctr[0] + fu[0] * off + fw[0] * (F_PUSH[f] * s - 0.002f * s),
                    kn_ctr[1] + fu[1] * off + fw[1] * (F_PUSH[f] * s - 0.002f * s),
                    kn_ctr[2] + fu[2] * off + fw[2] * (F_PUSH[f] * s - 0.002f * s)
                };
                float r = F_RAD[f] * s;
                float c1 = grip ? (0.62f + (float)f * 0.05f) : (0.16f + (float)f * 0.06f);
                float c2 = grip ? (1.38f + (float)f * 0.06f) : (0.42f + (float)f * 0.09f);
                add_bent_finger(dv, f_base, fu_f, fv, fw_f,
                                F_LEN1[f] * s, F_LEN2[f] * s,
                                r, r * 0.96f, r * 0.88f, r * 0.84f, r * 0.68f, r * 0.64f,
                                c1, c2, c_main, c_shade, c_tip);
            }
        }

        /* 3. Opposable 2-segment Thumb rooted naturally inside the thenar pad */
        {
            float th_base[3] = {
                wr[0] + fw[0] * (0.020f * s) + fu[0] * (t_sign * 0.019f * s) - fv[0] * (0.005f * s),
                wr[1] + fw[1] * (0.020f * s) + fu[1] * (t_sign * 0.019f * s) - fv[1] * (0.005f * s),
                wr[2] + fw[2] * (0.020f * s) + fu[2] * (t_sign * 0.019f * s) - fv[2] * (0.005f * s)
            };
            float tw[3] = {
                fw[0] * 0.78f + fu[0] * (t_sign * 0.48f) - fv[0] * (grip ? 0.36f : 0.24f),
                fw[1] * 0.78f + fu[1] * (t_sign * 0.48f) - fv[1] * (grip ? 0.36f : 0.24f),
                fw[2] * 0.78f + fu[2] * (t_sign * 0.48f) - fv[2] * (grip ? 0.36f : 0.24f)
            };
            float tu[3], tv[3];
            vec3_norm(tw);
            tv[0] = fv[0] * 0.56f + fu[0] * (t_sign * 0.82f);
            tv[1] = fv[1] * 0.56f + fu[1] * (t_sign * 0.82f);
            tv[2] = fv[2] * 0.56f + fu[2] * (t_sign * 0.82f);
            {
                float d = tv[0] * tw[0] + tv[1] * tw[1] + tv[2] * tw[2];
                tv[0] -= tw[0] * d; tv[1] -= tw[1] * d; tv[2] -= tw[2] * d;
            }
            vec3_norm(tv);
            tu[0] = tv[1] * tw[2] - tv[2] * tw[1];
            tu[1] = tv[2] * tw[0] - tv[0] * tw[2];
            tu[2] = tv[0] * tw[1] - tv[1] * tw[0];
            vec3_norm(tu);
            add_bent_finger(dv, th_base, tu, tv, tw,
                            0.029f * s, 0.025f * s,
                            0.0088f * s, 0.0084f * s, 0.0074f * s, 0.0070f * s, 0.0058f * s, 0.0054f * s,
                            grip ? 0.28f : 0.16f, grip ? 0.88f : 0.46f,
                            c_main, c_shade, c_tip);
        }
    }
}

/* Sculpted 4-part anatomical human ear: curved outer helix rim, recessed dark concha bowl, earlobe & tragus (~36 tris). */
static void add_sculpted_ear(
    DynVec *dv, int side, float ex, float ey, float ez,
    const float c_skin[3], const float c_skin_sh[3]
) {
    float sy = (float)side;
    float yaw = -sy * 0.28f;
    float c_concha[3] = { c_skin_sh[0] * 0.64f, c_skin_sh[1] * 0.60f, c_skin_sh[2] * 0.60f };
    float c_rim[3]    = { fminf(1.0f, c_skin[0] * 1.03f), fminf(1.0f, c_skin[1] * 1.01f), fminf(1.0f, c_skin[2] * 1.00f) };
    add_oriented_box(dv, (float[3]){ ex - 0.003f, ey + sy * 0.007f, ez },
                     (float[3]){ 0.028f, 0.011f, 0.052f }, yaw, 0.12f, c_skin, 1.05f, 0.82f);
    add_oriented_box(dv, (float[3]){ ex - 0.001f, ey + sy * 0.012f, ez + 0.024f },
                     (float[3]){ 0.026f, 0.011f, 0.010f }, yaw, -0.18f, c_rim, 1.08f, 0.86f);
    add_oriented_box(dv, (float[3]){ ex - 0.014f, ey + sy * 0.015f, ez + 0.004f },
                     (float[3]){ 0.010f, 0.011f, 0.036f }, yaw, 0.10f, c_rim, 1.06f, 0.84f);
    add_oriented_box(dv, (float[3]){ ex - 0.001f, ey + sy * 0.013f, ez + 0.001f },
                     (float[3]){ 0.016f, 0.005f, 0.026f }, yaw, 0.10f, c_concha, 0.92f, 0.78f);
    add_oriented_box(dv, (float[3]){ ex - 0.002f, ey + sy * 0.010f, ez - 0.025f },
                     (float[3]){ 0.018f, 0.012f, 0.015f }, yaw, -0.08f, c_skin, 1.06f, 0.80f);
    add_oriented_box(dv, (float[3]){ ex + 0.009f, ey + sy * 0.011f, ez - 0.004f },
                     (float[3]){ 0.008f, 0.009f, 0.014f }, yaw, 0.0f, c_skin, 1.06f, 0.84f);
}

/* Sculpted realistic adult human head (neck + tapered jaw + cheekbones + detailed eyes/brows/nose/lips/ears + seamless hair).
 * hair_style: 0=neck gaiter/helmet-ready, 1=cropped layered hair + sideburns, 2=swept hair + temple locks + bun, 3=bearded/hat-ready. */
static void add_sculpted_head(DynVec *dv, float base_z,
                              const float c_skin[3], const float c_skin_sh[3],
                              const float c_hair[3], int hair_style) {
    float c_jaw_sh[3] = { c_skin_sh[0] * 0.86f, c_skin_sh[1] * 0.83f, c_skin_sh[2] * 0.82f };
    float c_hair_hi[3] = { fminf(1.0f, c_hair[0] * 1.24f), fminf(1.0f, c_hair[1] * 1.22f), fminf(1.0f, c_hair[2] * 1.20f) };
    float c_hair_dk[3] = { c_hair[0] * 0.76f, c_hair[1] * 0.76f, c_hair[2] * 0.76f };

    /* 1. Natural anatomical neck rooted smoothly into collar */
    {
        LoftRing neck[3] = {
            { base_z - 0.038f, 0.004f, 0.072f, 0.076f, 0.90f, c_skin_sh[0], c_skin_sh[1], c_skin_sh[2] },
            { base_z + 0.028f, 0.010f, 0.056f, 0.056f, 0.94f, c_jaw_sh[0],  c_jaw_sh[1],  c_jaw_sh[2]  },
            { base_z + 0.082f, 0.014f, 0.055f, 0.054f, 0.94f, c_skin_sh[0], c_skin_sh[1], c_skin_sh[2] }
        };
        add_loft(dv, neck, 3, 10, 0, 0);
    }

    /* 2. Sculpted 9-ring x 14-seg anatomical cranium (chin, jaw, cheeks, recessed orbits, brow, forehead, dome) */
    {
        LoftRing head[9] = {
            { base_z + 0.042f,  0.038f, 0.050f, 0.038f, 0.82f, c_jaw_sh[0],  c_jaw_sh[1],  c_jaw_sh[2]  },
            { base_z + 0.076f,  0.030f, 0.078f, 0.064f, 0.80f, c_skin_sh[0], c_skin_sh[1], c_skin_sh[2] },
            { base_z + 0.112f,  0.024f, 0.092f, 0.078f, 0.82f, c_skin[0],    c_skin[1],    c_skin[2]    },
            { base_z + 0.136f,  0.022f, 0.096f, 0.083f, 0.82f, c_skin[0],    c_skin[1],    c_skin[2]    },
            { base_z + 0.158f,  0.016f, 0.091f, 0.079f, 0.88f, c_skin_sh[0], c_skin_sh[1], c_skin_sh[2] },
            { base_z + 0.182f,  0.021f, 0.098f, 0.083f, 0.83f, c_skin[0],    c_skin[1],    c_skin[2]    },
            { base_z + 0.216f,  0.012f, 0.100f, 0.084f, 0.90f, c_skin[0],    c_skin[1],    c_skin[2]    },
            { base_z + 0.249f,  0.004f, 0.086f, 0.074f, 0.94f, c_skin[0],    c_skin[1],    c_skin[2]    },
            { base_z + 0.268f, -0.002f, 0.052f, 0.046f, 0.96f, c_skin[0],    c_skin[1],    c_skin[2]    }
        };
        add_loft(dv, head, 9, 14, 1, 1);
    }

    /* 3. Expressive facial features: sculpted eyes (lid + sclera + iris + pupil), continuous arched brows, 3-part nose, natural lips & ears */
    {
        float c_sclera[3] = { 0.91f, 0.89f, 0.86f };
        float c_iris[3]   = { 0.22f, 0.30f, 0.36f };
        float c_pupil[3]  = { 0.07f, 0.07f, 0.08f };
        float c_lash[3]   = { c_hair_dk[0] * 0.72f, c_hair_dk[1] * 0.70f, c_hair_dk[2] * 0.70f };
        float rose        = (hair_style == 2) ? 0.055f : 0.028f;
        float c_lip_u[3]  = { c_skin_sh[0] * 0.82f + rose, c_skin_sh[1] * 0.68f, c_skin_sh[2] * 0.66f };
        float c_lip_l[3]  = { c_skin[0]    * 0.86f + rose, c_skin[1]    * 0.74f, c_skin[2]    * 0.72f };
        float c_lip_in[3] = { c_skin_sh[0] * 0.46f,        c_skin_sh[1] * 0.38f, c_skin_sh[2] * 0.38f };
        float c_nost[3]   = { c_skin_sh[0] * 0.62f,        c_skin_sh[1] * 0.56f, c_skin_sh[2] * 0.56f };

        /* 3a. Detailed Eyes + Eyelids + Seamless Arched Eyebrows */
        for (int side = -1; side <= 1; side += 2) {
            float sy = (float)side;
            float eyaw = -sy * 0.22f;
            float ex = 0.100f, ey = sy * 0.032f, ez = base_z + 0.157f;
            add_oriented_box(dv, (float[3]){ ex, ey, ez },
                             (float[3]){ 0.011f, 0.025f, 0.010f }, eyaw, 0.02f, c_sclera, 1.02f, 0.90f);
            add_oriented_box(dv, (float[3]){ ex + 0.0045f, ey - sy * 0.001f, ez },
                             (float[3]){ 0.006f, 0.012f, 0.010f }, eyaw, 0.0f, c_iris, 1.04f, 0.86f);
            add_oriented_box(dv, (float[3]){ ex + 0.0065f, ey - sy * 0.001f, ez },
                             (float[3]){ 0.004f, 0.006f, 0.006f }, eyaw, 0.0f, c_pupil, 1.0f, 0.92f);
            add_oriented_box(dv, (float[3]){ ex + 0.004f, ey, ez + 0.0065f },
                             (float[3]){ 0.011f, 0.027f, 0.0042f }, eyaw, 0.14f, c_lash, 1.0f, 0.84f);
            add_oriented_box(dv, (float[3]){ ex + 0.002f, ey, ez - 0.0062f },
                             (float[3]){ 0.010f, 0.023f, 0.0038f }, eyaw, -0.10f, c_skin_sh, 1.05f, 0.82f);
            /* Connected 2-segment arched eyebrow (clean overlap at arch peak, zero gap!) */
            add_oriented_box(dv, (float[3]){ ex + 0.006f, sy * 0.025f, base_z + 0.174f },
                             (float[3]){ 0.011f, 0.022f, 0.0062f }, -sy * 0.14f, -0.05f, c_hair, 1.06f, 0.84f);
            add_oriented_box(dv, (float[3]){ ex + 0.002f, sy * 0.041f, base_z + 0.1725f },
                             (float[3]){ 0.010f, 0.019f, 0.0052f }, -sy * 0.34f,  0.08f, c_hair, 1.04f, 0.82f);
        }

        /* 3b. Sculpted 3-Part Anatomical Nose */
        add_oriented_box(dv, (float[3]){ 0.111f, 0.0f, base_z + 0.143f },
                         (float[3]){ 0.024f, 0.014f, 0.032f }, 0.0f, -0.28f, c_skin, 1.07f, 0.82f);
        add_oriented_box(dv, (float[3]){ 0.121f, 0.0f, base_z + 0.122f },
                         (float[3]){ 0.020f, 0.018f, 0.016f }, 0.0f, -0.10f, c_skin, 1.08f, 0.78f);
        add_oriented_box(dv, (float[3]){ 0.113f,  0.0115f, base_z + 0.120f },
                         (float[3]){ 0.014f, 0.011f, 0.011f }, -0.22f, 0.0f, c_skin_sh, 1.06f, 0.76f);
        add_oriented_box(dv, (float[3]){ 0.113f, -0.0115f, base_z + 0.120f },
                         (float[3]){ 0.014f, 0.011f, 0.011f },  0.22f, 0.0f, c_skin_sh, 1.06f, 0.76f);
        add_oriented_box(dv, (float[3]){ 0.114f, 0.0f, base_z + 0.114f },
                         (float[3]){ 0.014f, 0.020f, 0.0045f }, 0.0f, 0.0f, c_nost, 0.96f, 0.78f);

        /* 3c. Seamless Sculpted Lips & Mouth (continuous Cupid's bow + parting crease + lower lip + chin cleft) */
        add_oriented_box(dv, (float[3]){ 0.106f,  0.007f, base_z + 0.0945f },
                         (float[3]){ 0.012f, 0.022f, 0.0058f }, -0.12f,  0.08f, c_lip_u, 1.04f, 0.84f);
        add_oriented_box(dv, (float[3]){ 0.106f, -0.007f, base_z + 0.0945f },
                         (float[3]){ 0.012f, 0.022f, 0.0058f },  0.12f,  0.08f, c_lip_u, 1.04f, 0.84f);
        add_oriented_box(dv, (float[3]){ 0.107f,  0.000f, base_z + 0.0905f },
                         (float[3]){ 0.010f, 0.036f, 0.0030f },  0.00f,  0.00f, c_lip_in, 0.94f, 0.86f);
        add_oriented_box(dv, (float[3]){ 0.105f,  0.000f, base_z + 0.0860f },
                         (float[3]){ 0.012f, 0.030f, 0.0068f },  0.00f, -0.10f, c_lip_l, 1.08f, 0.80f);
        add_oriented_box(dv, (float[3]){ 0.097f,  0.000f, base_z + 0.074f },
                         (float[3]){ 0.010f, 0.022f, 0.0048f },  0.00f,  0.00f, c_jaw_sh, 0.95f, 0.85f);

        /* 3d. Sculpted 4-Part Anatomical Ears */
        add_sculpted_ear(dv,  1, 0.010f,  0.081f, base_z + 0.143f, c_skin, c_skin_sh);
        add_sculpted_ear(dv, -1, 0.010f, -0.081f, base_z + 0.143f, c_skin, c_skin_sh);
    }

    /* 4. Continuous sculpted hair dome hugging forehead, temples & occiput (ZERO detached tiles or temple gaps!) */
    if (hair_style == 1 || hair_style == 2) {
        LoftRing hcap[4] = {
            { base_z + 0.205f, -0.002f, 0.104f, 0.089f, 0.88f, c_hair[0],    c_hair[1],    c_hair[2]    }, /* crisp hairline */
            { base_z + 0.232f,  0.002f, 0.108f, 0.092f, 0.88f, c_hair_hi[0], c_hair_hi[1], c_hair_hi[2] }, /* fuller front crown */
            { base_z + 0.262f, -0.004f, 0.092f, 0.080f, 0.92f, c_hair_hi[0], c_hair_hi[1], c_hair_hi[2] }, /* top dome */
            { base_z + 0.278f, -0.008f, 0.056f, 0.048f, 0.95f, c_hair[0],    c_hair[1],    c_hair[2]    }  /* crown apex */
        };
        add_loft(dv, hcap, 4, 14, 0, 1);
        /* Occipital & temporal wrap hugging seamlessly down behind both ears */
        add_ellipsoid(dv, -0.022f, 0.0f, base_z + 0.180f, 0.098f, 0.095f, 0.090f, 0.04f, 0.0f, 10, 5, c_hair_dk, c_hair);
        /* Connected sideburn / temple locks rooted directly into hairline & sweeping down in front of ears */
        for (int side = -1; side <= 1; side += 2) {
            float sy = (float)side;
            float slen = (hair_style == 2) ? 0.082f : 0.066f;
            float sz   = (hair_style == 2) ? (base_z + 0.176f) : (base_z + 0.184f);
            add_oriented_box(dv, (float[3]){ 0.022f, sy * 0.081f, sz },
                             (float[3]){ 0.036f, 0.015f, slen }, -sy * 0.08f, 0.05f, c_hair, 1.04f, 0.82f);
        }
        if (hair_style == 2) {
            float c_band[3] = { 0.48f, 0.44f, 0.36f };
            add_ellipsoid(dv, -0.120f, 0.0f, base_z + 0.150f, 0.052f, 0.054f, 0.048f, 0.0f, 0.0f, 8, 4, c_hair_dk, c_hair_hi);
            add_smooth_tube(dv, (float[3]){ -0.084f, 0.0f, base_z + 0.150f }, (float[3]){ -0.096f, 0.0f, base_z + 0.150f },
                            0.036f, 0.036f, 8, 1, c_band, c_band, 0, 0);
        }
    } else if (hair_style == 3) {
        /* Weathered sculpted mustache, contoured jaw beard, connected sideburns & nape hair under harbor hat */
        add_oriented_box(dv, (float[3]){ 0.108f,  0.012f, base_z + 0.102f }, (float[3]){ 0.014f, 0.028f, 0.011f }, -0.18f, 0.10f, c_hair, 1.06f, 0.82f);
        add_oriented_box(dv, (float[3]){ 0.108f, -0.012f, base_z + 0.102f }, (float[3]){ 0.014f, 0.028f, 0.011f },  0.18f, 0.10f, c_hair, 1.06f, 0.82f);
        add_ellipsoid(dv, 0.046f, 0.0f, base_z + 0.064f, 0.069f, 0.070f, 0.044f, 0.14f, 0.0f, 10, 4, c_hair_dk, c_hair);
        for (int side = -1; side <= 1; side += 2) {
            float sy = (float)side;
            add_oriented_box(dv, (float[3]){ 0.032f, sy * 0.076f, base_z + 0.132f },
                             (float[3]){ 0.034f, 0.016f, 0.098f }, -sy * 0.10f, 0.10f, c_hair, 1.04f, 0.80f);
        }
        add_ellipsoid(dv, -0.044f, 0.0f, base_z + 0.158f, 0.082f, 0.089f, 0.070f, 0.0f, 0.0f, 8, 4, c_hair_dk, c_hair);
    }
}

/* Realistic modern tactical carbine (heavy=0) or breaching pulse rifle (heavy=1), aimed squarely along +X. */
static void add_realistic_rifle(DynVec *dv, const float w_org[3], float wy, float wp, int heavy,
                                const float c_gun[3], const float c_gun2[3], const float c_rail[3], const float c_lens[3]) {
    float s = heavy ? 1.12f : 1.00f;
    /* Collapsible buttstock + rubber pad + buffer tube */
    add_weapon_box(dv, w_org, wy, wp, -0.175f * s, 0.0f, -0.008f, 0.115f * s, 0.034f * s, 0.088f * s, c_gun, 1.08f);
    add_weapon_box(dv, w_org, wy, wp, -0.232f * s, 0.0f, -0.008f, 0.018f,     0.036f * s, 0.092f * s, c_rail, 1.04f);
    add_weapon_tube(dv, w_org, wy, wp, -0.145f * s, -0.015f, 0.0f, 0.014f, 0.018f * s, 0.018f * s, 8, c_gun2);
    /* Upper & lower receivers + ergonomic pistol grip */
    add_weapon_box(dv, w_org, wy, wp,  0.070f * s, 0.0f,  0.016f, 0.230f * s, 0.044f * s, 0.056f * s, c_gun2, 1.12f);
    add_weapon_box(dv, w_org, wy, wp,  0.060f * s, 0.0f, -0.020f, 0.185f * s, 0.040f * s, 0.044f * s, c_gun,  1.08f);
    add_weapon_box(dv, w_org, wy, wp, -0.005f,     0.0f, -0.068f, 0.042f,     0.030f,     0.088f,     c_gun,  1.04f);
    /* Curved tactical magazine or heavy drum */
    if (heavy) {
        add_weapon_tube(dv, w_org, wy, wp, 0.125f, 0.185f, 0.0f, -0.084f, 0.052f, 0.052f, 10, c_gun2);
    } else {
        add_weapon_box(dv, w_org, wy, wp, 0.132f, 0.0f, -0.072f, 0.054f, 0.028f, 0.112f, c_rail, 1.06f);
    }
    /* Vented M-LOK / Picatinny handguard + top rail + angled foregrip */
    add_weapon_box(dv, w_org, wy, wp, 0.275f * s, 0.0f,  0.016f, 0.215f * s, 0.042f * s, 0.056f * s, c_gun,  1.10f);
    add_weapon_box(dv, w_org, wy, wp, 0.175f * s, 0.0f,  0.048f, 0.370f * s, 0.026f,     0.014f,     c_rail, 1.14f);
    add_weapon_box(dv, w_org, wy, wp, 0.265f * s, 0.0f, -0.028f, 0.068f,     0.030f,     0.034f,     c_gun2, 1.06f);
    /* Holographic reflex optic + tiny tinted lens */
    add_weapon_box(dv, w_org, wy, wp, 0.088f * s, 0.0f,  0.074f, 0.086f,     0.036f,     0.044f,     c_gun2, 1.12f);
    add_weapon_box(dv, w_org, wy, wp, 0.132f * s, 0.0f,  0.075f, 0.012f,     0.024f,     0.024f,     c_lens, 1.05f);
    /* Fluted steel barrel + flash hider / muzzle brake */
    add_weapon_tube(dv, w_org, wy, wp, 0.370f * s, 0.565f * s, 0.0f, 0.018f, 0.015f * s, 0.013f * s, 8, c_gun2);
    if (heavy) {
        add_weapon_box(dv, w_org, wy, wp, 0.575f * s, 0.0f, 0.018f, 0.068f, 0.040f, 0.046f, c_rail, 1.12f);
    } else {
        add_weapon_tube(dv, w_org, wy, wp, 0.545f * s, 0.605f * s, 0.0f, 0.018f, 0.020f, 0.018f, 8, c_rail);
    }
}

/* Realistic 7.3-head tactical field operative (facing +X, grounded neutral skeleton).
 * FAST ballistic helmet, plate carrier with mag pouches, drop-leg holster, modern carbine. */
static void build_ranger_mesh(DynVec *dv) {
    const float c_suit[3]    = { 0.21f, 0.23f, 0.25f };
    const float c_suit_hi[3] = { 0.29f, 0.32f, 0.35f };
    const float c_sole[3]    = { 0.12f, 0.12f, 0.13f };
    const float c_boot[3]    = { 0.22f, 0.19f, 0.17f };
    const float c_strap[3]   = { 0.26f, 0.24f, 0.22f };
    const float c_armor[3]   = { 0.54f, 0.57f, 0.60f };
    const float c_armor2[3]  = { 0.42f, 0.45f, 0.49f };
    const float c_trim[3]    = { 0.62f, 0.64f, 0.66f };
    const float c_skin[3]    = { 0.72f, 0.60f, 0.52f };
    const float c_skin_sh[3] = { 0.58f, 0.47f, 0.40f };
    const float c_gaiter[3]  = { 0.18f, 0.20f, 0.23f };
    const float c_gun[3]     = { 0.16f, 0.17f, 0.19f };
    const float c_gun2[3]    = { 0.30f, 0.32f, 0.35f };
    const float c_rail[3]    = { 0.23f, 0.24f, 0.27f };
    const float c_lens[3]    = { 0.34f, 0.76f, 0.88f };
    const float c_glow[3]    = { 0.82f, 0.96f, 1.00f };
    uint32_t vs;

    /* 1. Grounded realistic 7.3-head legs (yHip=0.116, L1=L2=0.38m) */
    for (int side = -1; side <= 1; side += 2) {
        add_realistic_leg(dv, side, (float)side * 0.116f, 0, 1, 1,
                          c_suit, c_suit_hi, c_strap, c_strap, c_sole, c_boot);
    }

    /* 2. Dense anatomical torso loft (smooth trapezius-clavicle shoulder dome, zero shelf!) */
    vs = dv->vcount;
    {
        LoftRing torso[10] = {
            { 0.725f,  0.000f, 0.106f, 0.168f, 0.84f, c_suit[0],    c_suit[1],    c_suit[2]    },
            { 0.790f,  0.002f, 0.118f, 0.184f, 0.80f, c_suit[0],    c_suit[1],    c_suit[2]    },
            { 0.845f,  0.004f, 0.120f, 0.186f, 0.78f, c_suit_hi[0], c_suit_hi[1], c_suit_hi[2] },
            { 0.895f,  0.006f, 0.112f, 0.170f, 0.78f, c_suit[0],    c_suit[1],    c_suit[2]    },
            { 0.960f,  0.010f, 0.118f, 0.178f, 0.76f, c_suit_hi[0], c_suit_hi[1], c_suit_hi[2] },
            { 1.045f,  0.016f, 0.130f, 0.194f, 0.72f, c_armor2[0],  c_armor2[1],  c_armor2[2]  },
            { 1.165f,  0.022f, 0.142f, 0.212f, 0.68f, c_armor[0],   c_armor[1],   c_armor[2]   },
            { 1.265f,  0.016f, 0.132f, 0.206f, 0.72f, c_armor2[0],  c_armor2[1],  c_armor2[2]  },
            { 1.325f,  0.010f, 0.106f, 0.158f, 0.80f, c_suit_hi[0], c_suit_hi[1], c_suit_hi[2] },
            { 1.378f,  0.006f, 0.074f, 0.088f, 0.90f, c_gaiter[0],  c_gaiter[1],  c_gaiter[2]  }
        };
        add_loft(dv, torso, 10, 12, 1, 1);
    }
    dv_tag_bone_split_z(dv, vs, 0.890f, MK_BONE_PELVIS, 0.725f, MK_BONE_TORSO, 1.350f, 0u);

    /* Tactical contoured duty belt + dump pouches -> Pelvis (natural leather/nylon) */
    vs = dv->vcount;
    {
        float p1[3] = { 0.122f,  0.118f, 0.860f }, ps1[3] = { 0.058f, 0.082f, 0.088f };
        float p2[3] = { 0.122f, -0.105f, 0.860f }, ps2[3] = { 0.058f, 0.078f, 0.088f };
        float p3[3] = { -0.128f, 0.000f, 0.862f }, ps3[3] = { 0.068f, 0.165f, 0.096f };
        add_contoured_belt(dv, 0.865f, 0.056f, 0.004f, 0.128f, 0.192f, 0.78f, c_boot, c_gun2, 1);
        add_oriented_box(dv, p1, ps1, -0.32f, 0.0f, c_strap, 1.08f, 0.70f);
        add_oriented_box(dv, p2, ps2,  0.32f, 0.0f, c_strap, 1.08f, 0.70f);
        add_oriented_box(dv, p3, ps3,  0.00f, 0.0f, c_strap, 1.08f, 0.70f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_PELVIS, 0.76f, 0.90f, 4u);

    /* Layered SAPI ballistic plate carrier + cummerbund + shoulder straps -> Rigid Upper Thorax */
    vs = dv->vcount;
    {
        float fp[3] = { 0.146f, 0.0f, 1.155f }, fps[3] = { 0.044f, 0.232f, 0.236f };
        float bp[3] = { -0.130f, 0.0f, 1.160f }, bps[3] = { 0.044f, 0.232f, 0.246f };
        float s1[3] = { 0.012f,  0.112f, 1.304f }, ss[3] = { 0.184f, 0.050f, 0.034f };
        float s2[3] = { 0.012f, -0.112f, 1.304f };
        add_oriented_box(dv, fp, fps, 0.0f,  0.08f, c_armor,  1.12f, 0.68f);
        add_oriented_box(dv, bp, bps, 0.0f, -0.06f, c_armor2, 1.10f, 0.68f);
        add_oriented_box(dv, s1, ss,  0.0f,  0.08f, c_trim,   1.08f, 0.72f);
        add_oriented_box(dv, s2, ss,  0.0f,  0.08f, c_trim,   1.08f, 0.72f);
        /* Side MOLLE cummerbund ribs wrapping waist */
        add_oriented_box(dv, (float[3]){ 0.008f,  0.178f, 1.045f }, (float[3]){ 0.188f, 0.036f, 0.102f }, 0.0f, 0.0f, c_armor2, 1.08f, 0.70f);
        add_oriented_box(dv, (float[3]){ 0.008f, -0.178f, 1.045f }, (float[3]){ 0.188f, 0.036f, 0.102f }, 0.0f, 0.0f, c_armor2, 1.08f, 0.70f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_TORSO, 0.89f, 0.96f, 0u);

    /* Admin chest pouch, 3 rifle mag pouches, slim assault pack, bedroll, radio + whip antenna -> Rigid Upper Thorax */
    vs = dv->vcount;
    {
        add_oriented_box(dv, (float[3]){ 0.172f, 0.0f, 1.222f }, (float[3]){ 0.026f, 0.148f, 0.072f }, 0.0f, 0.08f, c_strap, 1.08f, 0.70f);
        for (int m = -1; m <= 1; ++m) {
            float mc[3] = { 0.170f, (float)m * 0.072f, 1.045f }, ms[3] = { 0.042f, 0.054f, 0.114f };
            add_oriented_box(dv, mc, ms, 0.0f, 0.06f, c_strap, 1.08f, 0.70f);
        }
        float pk[3] = { -0.172f, 0.0f, 1.140f }, pks[3] = { 0.086f, 0.200f, 0.255f };
        float br0[3] = { -0.178f, -0.105f, 1.290f }, br1[3] = { -0.178f, 0.105f, 1.290f };
        float rd[3] = { -0.155f, 0.125f, 1.150f }, rds[3] = { 0.052f, 0.046f, 0.118f };
        float an0[3] = { -0.162f, 0.132f, 1.215f }, an1[3] = { -0.204f, 0.142f, 1.640f };
        add_oriented_box(dv, pk, pks, 0.0f, -0.06f, c_suit_hi, 1.10f, 0.66f);
        add_smooth_tube(dv, br0, br1, 0.042f, 0.042f, 8, 1, c_strap, c_boot, 1, 1);
        add_oriented_box(dv, rd, rds, 0.0f, 0.0f, c_gun2, 1.08f, 0.72f);
        add_smooth_tube(dv, an0, an1, 0.008f, 0.004f, 5, 1, c_gun2, c_gun2, 1, 1);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_TORSO, 0.89f, 0.96f, 4u);

    /* 3. Sculpted realistic head + low neck gaiter (leaves detailed face, nose, lips & brow clear!) + headset & goggles */
    vs = dv->vcount;
    add_sculpted_head(dv, 1.380f, c_skin, c_skin_sh, c_gaiter, 0);
    /* Contoured tactical neck gaiter tucked cleanly around throat/under-chin (zero mouth clipping!) */
    {
        LoftRing gait[3] = {
            { 1.372f, 0.006f, 0.078f, 0.080f, 0.90f, c_gaiter[0], c_gaiter[1], c_gaiter[2] },
            { 1.404f, 0.012f, 0.068f, 0.068f, 0.90f, c_gaiter[0], c_gaiter[1], c_gaiter[2] },
            { 1.430f, 0.020f, 0.070f, 0.066f, 0.88f, c_gaiter[0], c_gaiter[1], c_gaiter[2] }
        };
        add_loft(dv, gait, 3, 10, 0, 1);
    }
    /* Tactical headset ear-pro cups, helmet chinstraps + slim translucent-look ballistic goggles */
    {
        float el0[3] = { 0.006f,  0.092f, 1.524f }, el1[3] = { 0.006f,  0.116f, 1.524f };
        float er0[3] = { 0.006f, -0.092f, 1.524f }, er1[3] = { 0.006f, -0.116f, 1.524f };
        add_smooth_tube(dv, el0, el1, 0.033f, 0.027f, 7, 1, c_gun, c_gun2, 1, 1);
        add_smooth_tube(dv, er0, er1, 0.033f, 0.027f, 7, 1, c_gun, c_gun2, 1, 1);
        /* Slim helmet chinstraps running down jaw into chin cup */
        add_oriented_box(dv, (float[3]){ 0.046f,  0.074f, 1.484f }, (float[3]){ 0.014f, 0.007f, 0.096f }, -0.14f,  0.34f, c_strap, 1.04f, 0.80f);
        add_oriented_box(dv, (float[3]){ 0.046f, -0.074f, 1.484f }, (float[3]){ 0.014f, 0.007f, 0.096f },  0.14f,  0.34f, c_strap, 1.04f, 0.80f);
        /* Compact tactical eye-pro goggles perched cleanly across brow/eyes */
        add_visor_arc(dv, 0.026f, 0.0f, 1.539f, 0.105f, 0.091f, 0.076f, 0.0f, 0.78f, -0.15f, 0.15f, 10, 2, c_gun);
        add_visor_arc(dv, 0.028f, 0.0f, 1.540f, 0.107f, 0.093f, 0.074f, 0.0f, 0.68f, -0.06f, 0.06f, 10, 2, c_lens);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_HEAD, 1.38f, 1.52f, 4u);

    /* FAST ballistic helmet shell (takes team armor hue cleanly!) */
    vs = dv->vcount;
    {
        LoftRing helm[5] = {
            { 1.535f, -0.008f, 0.114f, 0.098f, 0.82f, c_armor2[0], c_armor2[1], c_armor2[2] },
            { 1.585f,  0.004f, 0.120f, 0.104f, 0.80f, c_armor[0],  c_armor[1],  c_armor[2]  },
            { 1.630f,  0.000f, 0.110f, 0.096f, 0.86f, c_armor[0],  c_armor[1],  c_armor[2]  },
            { 1.662f, -0.004f, 0.084f, 0.074f, 0.92f, c_trim[0],   c_trim[1],   c_trim[2]   },
            { 1.678f, -0.006f, 0.044f, 0.040f, 0.96f, c_trim[0],   c_trim[1],   c_trim[2]   }
        };
        add_loft(dv, helm, 5, 12, 0, 1);
        /* Low-profile NVG brow shroud & side rails */
        add_oriented_box(dv, (float[3]){ 0.116f, 0.0f, 1.592f }, (float[3]){ 0.024f, 0.046f, 0.042f }, 0.0f, -0.18f, c_gun2, 1.10f, 0.72f);
        add_oriented_box(dv, (float[3]){ 0.018f,  0.102f, 1.576f }, (float[3]){ 0.098f, 0.016f, 0.022f }, 0.0f, 0.0f, c_gun2, 1.08f, 0.75f);
        add_oriented_box(dv, (float[3]){ 0.018f, -0.102f, 1.576f }, (float[3]){ 0.098f, 0.016f, 0.022f }, 0.0f, 0.0f, c_gun2, 1.08f, 0.75f);
        add_oriented_box(dv, (float[3]){ -0.096f, 0.0f, 1.592f }, (float[3]){ 0.022f, 0.042f, 0.024f }, 0.0f, 0.0f, c_glow, 1.04f, 0.90f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_HEAD, 1.38f, 1.52f, 0u);

    /* 4. 2-bone IK arms locked onto shoulder sockets & carbine grips (deltoid pads, bicep pockets, wrist-GPS, 5-finger tactical gloves!) */
    {
        float r_sh[3] = { 0.016f, -0.200f, 1.265f }, r_el[3] = { 0.075f, -0.230f, 1.035f }, r_hd[3] = { 0.245f, -0.115f, 1.115f };
        float l_sh[3] = { 0.022f,  0.200f, 1.265f }, l_el[3] = { 0.185f,  0.165f, 1.035f }, l_hd[3] = { 0.435f, -0.085f, 1.125f };
        float r_mid[3], l_mid[3], r_wr[3], l_wr[3];
        vec3_lerp(r_sh, r_el, 0.45f, r_mid);
        vec3_lerp(l_sh, l_el, 0.45f, l_mid);
        vec3_lerp(r_el, r_hd, 0.80f, r_wr);
        vec3_lerp(l_el, l_hd, 0.82f, l_wr);

        vs = dv->vcount;
        add_ellipsoid(dv, r_sh[0], r_sh[1], r_sh[2], 0.070f, 0.064f, 0.064f, 0.0f, 0.0f, 7, 4, c_suit_hi, c_armor2);
        add_oriented_box(dv, (float[3]){ 0.016f, -0.214f, 1.252f }, (float[3]){ 0.100f, 0.048f, 0.084f }, 0.0f, 0.0f, c_armor2, 1.12f, 0.70f);
        add_limb_seg(dv, r_sh, r_el, 0.056f, 0.047f, 7, c_suit_hi, c_suit, 0, 0);
        add_oriented_box(dv, (float[3]){ r_mid[0], r_mid[1] - 0.048f, r_mid[2] }, (float[3]){ 0.066f, 0.022f, 0.082f }, 0.0f, 0.0f, c_armor, 1.08f, 0.72f);
        dv_tag_bone_range(dv, vs, MK_BONE_R_UPPER_ARM, r_sh, r_el, 1u);

        vs = dv->vcount;
        add_ellipsoid(dv, r_el[0], r_el[1], r_el[2], 0.050f, 0.048f, 0.050f, 0.0f, 0.0f, 7, 4, c_suit, c_strap);
        add_limb_seg(dv, r_el, r_wr, 0.045f, 0.036f, 7, c_suit_hi, c_boot, 0, 1);
        add_oriented_box(dv, (float[3]){ 0.078f, -0.242f, 1.032f }, (float[3]){ 0.056f, 0.044f, 0.058f }, 0.0f, 0.0f, c_strap, 1.06f, 0.72f);
        dv_tag_bone_range(dv, vs, MK_BONE_R_FOREARM, r_el, r_hd, 1u);

        /* Right sculpted 5-fingered tactical glove gripping carbine pistol grip (flags=5u -> 2-bone IK + natural leather/knuckles) */
        vs = dv->vcount;
        add_sculpted_hand(dv, r_wr,
                          (float[3]){ 0.76f, 0.56f, 0.30f },
                          (float[3]){ -0.58f, 0.80f, -0.08f },
                          (float[3]){ -0.22f, 0.06f, 0.97f },
                          1.00f, 1, 0, c_boot, c_sole, c_gun2);
        dv_tag_bone_range(dv, vs, MK_BONE_R_FOREARM, r_el, r_hd, 5u);

        vs = dv->vcount;
        add_ellipsoid(dv, l_sh[0], l_sh[1], l_sh[2], 0.070f, 0.064f, 0.064f, 0.0f, 0.0f, 7, 4, c_suit_hi, c_armor2);
        add_oriented_box(dv, (float[3]){ 0.020f,  0.214f, 1.252f }, (float[3]){ 0.100f, 0.048f, 0.084f }, 0.0f, 0.0f, c_armor2, 1.12f, 0.70f);
        add_limb_seg(dv, l_sh, l_el, 0.056f, 0.047f, 7, c_suit_hi, c_suit, 0, 0);
        add_oriented_box(dv, (float[3]){ l_mid[0], l_mid[1] + 0.048f, l_mid[2] }, (float[3]){ 0.066f, 0.022f, 0.082f }, 0.0f, 0.0f, c_armor, 1.08f, 0.72f);
        dv_tag_bone_range(dv, vs, MK_BONE_L_UPPER_ARM, l_sh, l_el, 1u);

        vs = dv->vcount;
        add_ellipsoid(dv, l_el[0], l_el[1], l_el[2], 0.050f, 0.048f, 0.050f, 0.0f, 0.0f, 7, 4, c_suit, c_strap);
        add_limb_seg(dv, l_el, l_wr, 0.045f, 0.036f, 7, c_suit_hi, c_boot, 0, 1);
        add_oriented_box(dv, (float[3]){ 0.188f,  0.175f, 1.032f }, (float[3]){ 0.056f, 0.044f, 0.058f }, 0.0f, 0.0f, c_strap, 1.06f, 0.72f);
        dv_tag_bone_range(dv, vs, MK_BONE_L_FOREARM, l_el, l_hd, 1u);

        /* Left sculpted 5-fingered tactical glove + wrist-GPS unit (flags=5u -> 2-bone IK + natural color) */
        vs = dv->vcount;
        add_sculpted_hand(dv, l_wr,
                          (float[3]){ 0.68f, -0.68f, 0.24f },
                          (float[3]){ -0.18f, 0.16f, 0.97f },
                          (float[3]){ 0.70f, 0.70f, 0.06f },
                          1.00f, 1, 0, c_boot, c_sole, c_gun2);
        add_oriented_box(dv, (float[3]){ l_wr[0] - 0.014f, l_wr[1] + 0.022f, l_wr[2] + 0.022f }, (float[3]){ 0.052f, 0.038f, 0.022f }, -0.60f, 0.0f, c_gun, 1.06f, 0.74f);
        add_oriented_box(dv, (float[3]){ l_wr[0] - 0.014f, l_wr[1] + 0.024f, l_wr[2] + 0.034f }, (float[3]){ 0.034f, 0.024f, 0.008f }, -0.60f, 0.0f, c_lens, 1.05f, 0.90f);
        dv_tag_bone_range(dv, vs, MK_BONE_L_FOREARM, l_el, l_hd, 5u);
    }

    /* 5. Modern tactical carbine aimed squarely forward (+X) -> Weapon bone */
    vs = dv->vcount;
    add_realistic_rifle(dv, (float[3]){ 0.235f, -0.115f, 1.148f }, 0.04f, -0.02f, 0, c_gun, c_gun2, c_rail, c_lens);
    dv_tag_bone_z(dv, vs, MK_BONE_WEAPON, 1.02f, 1.28f, 1u);
}

/* Realistic 7.3-head heavy armored breacher / harbor warden (facing +X, grounded neutral skeleton).
 * Angular faceted ballistic helmet + respirator jaw, modular chest cuirass, chamfered pauldrons, heavy carbine. */
static void build_enemy_mesh(DynVec *dv) {
    const float c_suit[3]    = { 0.16f, 0.17f, 0.19f };
    const float c_suit_hi[3] = { 0.25f, 0.26f, 0.29f };
    const float c_sole[3]    = { 0.11f, 0.11f, 0.12f };
    const float c_boot[3]    = { 0.19f, 0.18f, 0.19f };
    const float c_strap[3]   = { 0.24f, 0.24f, 0.26f };
    const float c_armor[3]   = { 0.52f, 0.53f, 0.56f };
    const float c_armor2[3]  = { 0.39f, 0.40f, 0.44f };
    const float c_trim[3]    = { 0.60f, 0.60f, 0.62f };
    const float c_gun[3]     = { 0.15f, 0.15f, 0.17f };
    const float c_gun2[3]    = { 0.28f, 0.29f, 0.32f };
    const float c_rail[3]    = { 0.22f, 0.22f, 0.25f };
    const float c_visor[3]   = { 0.96f, 0.80f, 0.52f };
    uint32_t vs;

    /* 1. Broad realistic armored legs (yHip=0.130, L1=L2=0.38m) */
    for (int side = -1; side <= 1; side += 2) {
        add_realistic_leg(dv, side, (float)side * 0.130f, 1, 1, 0,
                          c_suit, c_suit_hi, c_armor2, c_strap, c_sole, c_boot);
    }

    /* 2. Heavy athletic torso under-suit with smooth armored trapezius & broad shoulder saddle */
    vs = dv->vcount;
    {
        LoftRing torso[10] = {
            { 0.720f,  0.000f, 0.126f, 0.204f, 0.78f, c_suit[0],    c_suit[1],    c_suit[2]    },
            { 0.785f,  0.002f, 0.136f, 0.214f, 0.76f, c_suit[0],    c_suit[1],    c_suit[2]    },
            { 0.845f,  0.004f, 0.140f, 0.216f, 0.74f, c_suit_hi[0], c_suit_hi[1], c_suit_hi[2] },
            { 0.895f,  0.006f, 0.132f, 0.202f, 0.74f, c_suit[0],    c_suit[1],    c_suit[2]    },
            { 0.960f,  0.012f, 0.138f, 0.210f, 0.72f, c_suit_hi[0], c_suit_hi[1], c_suit_hi[2] },
            { 1.045f,  0.016f, 0.150f, 0.224f, 0.68f, c_armor2[0],  c_armor2[1],  c_armor2[2]  },
            { 1.175f,  0.022f, 0.166f, 0.244f, 0.62f, c_armor[0],   c_armor[1],   c_armor[2]   },
            { 1.280f,  0.018f, 0.154f, 0.238f, 0.66f, c_armor[0],   c_armor[1],   c_armor[2]   },
            { 1.345f,  0.010f, 0.124f, 0.180f, 0.76f, c_armor2[0],  c_armor2[1],  c_armor2[2]  },
            { 1.402f,  0.006f, 0.088f, 0.114f, 0.86f, c_suit_hi[0], c_suit_hi[1], c_suit_hi[2] }
        };
        add_loft(dv, torso, 10, 12, 1, 1);
    }
    dv_tag_bone_split_z(dv, vs, 0.890f, MK_BONE_PELVIS, 0.720f, MK_BONE_TORSO, 1.365f, 0u);

    /* Heavy contoured utility belt + broad groin armor tasset -> Pelvis */
    vs = dv->vcount;
    {
        float gr[3]   = { 0.130f, 0.0f, 0.778f }, gs[3] = { 0.048f, 0.188f, 0.138f };
        float p1[3]   = { 0.148f,  0.134f, 0.865f }, ps[3] = { 0.068f, 0.088f, 0.098f };
        float p2[3]   = { 0.148f, -0.134f, 0.865f };
        add_contoured_belt(dv, 0.868f, 0.064f, 0.006f, 0.146f, 0.218f, 0.74f, c_boot, c_gun2, 1);
        add_oriented_box(dv, gr, gs, 0.0f, -0.12f, c_armor2, 1.12f, 0.68f);
        add_oriented_box(dv, p1, ps, -0.32f, 0.0f, c_strap, 1.08f, 0.70f);
        add_oriented_box(dv, p2, ps,  0.32f, 0.0f, c_strap, 1.08f, 0.70f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_PELVIS, 0.74f, 0.90f, 4u);

    /* Modular angled ceramic cuirass + center sternum ridge + side flank plates + gorget collar -> Rigid Upper Thorax */
    vs = dv->vcount;
    {
        float cp[3] = { 0.162f, 0.0f, 1.185f }, cps[3] = { 0.060f, 0.292f, 0.235f };
        float st[3] = { 0.194f, 0.0f, 1.205f }, sts[3] = { 0.022f, 0.105f, 0.135f };
        float ab[3] = { 0.152f, 0.0f, 1.025f }, abs_[3] = { 0.052f, 0.248f, 0.120f };
        float yk[3] = { 0.015f, 0.0f, 1.330f }, yks[3] = { 0.220f, 0.348f, 0.064f };
        add_oriented_box(dv, cp, cps, 0.0f, 0.12f, c_trim, 1.14f, 0.68f);
        add_oriented_box(dv, st, sts, 0.0f, 0.12f, c_armor, 1.12f, 0.72f);
        add_oriented_box(dv, ab, abs_, 0.0f, 0.04f, c_armor2, 1.10f, 0.70f);
        add_oriented_box(dv, yk, yks, 0.0f, 0.04f, c_armor, 1.12f, 0.70f);
        add_oriented_box(dv, (float[3]){ 0.008f,  0.214f, 1.045f }, (float[3]){ 0.210f, 0.042f, 0.116f }, 0.0f, 0.0f, c_armor2, 1.08f, 0.70f);
        add_oriented_box(dv, (float[3]){ 0.008f, -0.214f, 1.045f }, (float[3]){ 0.210f, 0.042f, 0.116f }, 0.0f, 0.0f, c_armor2, 1.08f, 0.70f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_TORSO, 0.89f, 0.96f, 0u);

    /* Chest breach pouches + back industrial breather / power pack + cooling vents -> Rigid Upper Thorax */
    vs = dv->vcount;
    {
        add_oriented_box(dv, (float[3]){ 0.186f,  0.078f, 1.038f }, (float[3]){ 0.036f, 0.072f, 0.104f }, 0.0f, 0.05f, c_strap, 1.08f, 0.70f);
        add_oriented_box(dv, (float[3]){ 0.186f, -0.078f, 1.038f }, (float[3]){ 0.036f, 0.072f, 0.104f }, 0.0f, 0.05f, c_strap, 1.08f, 0.70f);
        float pk[3] = { -0.185f, 0.0f, 1.155f }, pks[3] = { 0.115f, 0.248f, 0.295f };
        float v0a[3] = { -0.205f, -0.088f, 1.290f }, v0b[3] = { -0.215f, -0.088f, 1.385f };
        float v1a[3] = { -0.205f,  0.088f, 1.290f }, v1b[3] = { -0.215f,  0.088f, 1.385f };
        add_oriented_box(dv, pk, pks, 0.0f, -0.06f, c_suit_hi, 1.10f, 0.66f);
        add_smooth_tube(dv, v0a, v0b, 0.034f, 0.028f, 7, 1, c_gun2, c_gun, 1, 1);
        add_smooth_tube(dv, v1a, v1b, 0.034f, 0.028f, 7, 1, c_gun2, c_gun, 1, 1);
        add_oriented_box(dv, (float[3]){ -0.246f, 0.0f, 1.180f }, (float[3]){ 0.016f, 0.084f, 0.024f }, 0.0f, 0.0f, c_visor, 1.05f, 0.90f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_TORSO, 0.89f, 0.96f, 4u);

    /* 3. Angular faceted riot/breacher helmet + dorsal crest + cheek plates + armored collar -> Head */
    vs = dv->vcount;
    {
        float col_c[3] = { 0.010f, 0.0f, 1.395f }, col_s[3] = { 0.210f, 0.235f, 0.085f };
        LoftRing helm[6] = {
            { 1.445f,  0.024f, 0.104f, 0.092f, 0.68f, c_suit_hi[0], c_suit_hi[1], c_suit_hi[2] }, /* respirator chin */
            { 1.500f,  0.018f, 0.118f, 0.104f, 0.64f, c_armor2[0],  c_armor2[1],  c_armor2[2]  }, /* cheek guard */
            { 1.555f,  0.014f, 0.124f, 0.110f, 0.66f, c_armor[0],   c_armor[1],   c_armor[2]   }, /* brow shield */
            { 1.615f,  0.004f, 0.118f, 0.106f, 0.72f, c_armor[0],   c_armor[1],   c_armor[2]   }, /* helmet crown */
            { 1.662f, -0.004f, 0.092f, 0.084f, 0.78f, c_trim[0],    c_trim[1],    c_trim[2]    },
            { 1.688f, -0.008f, 0.052f, 0.048f, 0.84f, c_trim[0],    c_trim[1],    c_trim[2]    }
        };
        add_oriented_box(dv, col_c, col_s, 0.0f, 0.04f, c_armor2, 1.08f, 0.70f);
        add_loft(dv, helm, 6, 12, 1, 1);
        /* Brow armor visor ridge + armored central crown crest */
        add_oriented_box(dv, (float[3]){ 0.098f, 0.0f, 1.584f }, (float[3]){ 0.072f, 0.184f, 0.032f }, 0.0f, 0.12f, c_trim, 1.12f, 0.72f);
        add_oriented_box(dv, (float[3]){ 0.004f, 0.0f, 1.684f }, (float[3]){ 0.165f, 0.036f, 0.026f }, 0.0f, -0.06f, c_armor2, 1.12f, 0.70f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_HEAD, 1.38f, 1.54f, 0u);

    /* Respirator filter canisters + central vocalizer grille + ear sensor pods + glowing visor slit (natural gunmetal/amber) */
    vs = dv->vcount;
    {
        float rl0[3] = { 0.085f,  0.078f, 1.472f }, rl1[3] = { 0.132f,  0.108f, 1.454f };
        float rr0[3] = { 0.085f, -0.078f, 1.472f }, rr1[3] = { 0.132f, -0.108f, 1.454f };
        add_smooth_tube(dv, rl0, rl1, 0.028f, 0.026f, 7, 1, c_gun, c_gun2, 1, 1);
        add_smooth_tube(dv, rr0, rr1, 0.028f, 0.026f, 7, 1, c_gun, c_gun2, 1, 1);
        /* Ribbed intake hoses looping from filter canisters back into neck collar */
        add_smooth_tube(dv, (float[3]){ 0.102f,  0.095f, 1.455f }, (float[3]){ 0.038f,  0.096f, 1.412f }, 0.015f, 0.014f, 6, 1, c_gun, c_gun2, 0, 0);
        add_smooth_tube(dv, (float[3]){ 0.102f, -0.095f, 1.455f }, (float[3]){ 0.038f, -0.096f, 1.412f }, 0.015f, 0.014f, 6, 1, c_gun, c_gun2, 0, 0);
        /* Armored ear comm pods + front respirator vocalizer grille */
        add_smooth_tube(dv, (float[3]){ 0.004f,  0.104f, 1.540f }, (float[3]){ 0.004f,  0.126f, 1.540f }, 0.036f, 0.028f, 7, 1, c_gun, c_gun2, 1, 1);
        add_smooth_tube(dv, (float[3]){ 0.004f, -0.104f, 1.540f }, (float[3]){ 0.004f, -0.126f, 1.540f }, 0.036f, 0.028f, 7, 1, c_gun, c_gun2, 1, 1);
        add_oriented_box(dv, (float[3]){ 0.132f, 0.0f, 1.474f }, (float[3]){ 0.024f, 0.064f, 0.044f }, 0.0f, 0.14f, c_gun, 1.06f, 0.72f);
        add_oriented_box(dv, (float[3]){ 0.144f, 0.0f, 1.474f }, (float[3]){ 0.008f, 0.046f, 0.008f }, 0.0f, 0.14f, c_gun2, 1.08f, 0.80f);
        add_visor_arc(dv, 0.022f, 0.0f, 1.546f, 0.126f, 0.112f, 0.095f, 0.0f, 0.80f, -0.14f, 0.14f, 10, 2, c_gun);
        add_visor_arc(dv, 0.024f, 0.0f, 1.546f, 0.128f, 0.114f, 0.090f, 0.0f, 0.70f, -0.05f, 0.05f, 10, 2, c_visor);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_HEAD, 1.38f, 1.54f, 4u);

    /* 4. 2-bone IK armored arms + pauldrons + bicep plates + forearm vambraces + 5-fingered heavy gauntlets */
    {
        float r_sh[3] = { 0.018f, -0.228f, 1.280f }, r_el[3] = { 0.085f, -0.256f, 1.045f }, r_hd[3] = { 0.258f, -0.128f, 1.120f };
        float l_sh[3] = { 0.022f,  0.228f, 1.280f }, l_el[3] = { 0.195f,  0.190f, 1.040f }, l_hd[3] = { 0.450f, -0.098f, 1.132f };
        float r_bm[3], l_bm[3], r_fm[3], l_fm[3], r_wr[3], l_wr[3];
        vec3_lerp(r_sh, r_el, 0.52f, r_bm); vec3_lerp(l_sh, l_el, 0.52f, l_bm);
        vec3_lerp(r_el, r_hd, 0.50f, r_fm); vec3_lerp(l_el, l_hd, 0.50f, l_fm);
        vec3_lerp(r_el, r_hd, 0.80f, r_wr); vec3_lerp(l_el, l_hd, 0.82f, l_wr);

        vs = dv->vcount;
        add_ellipsoid(dv, r_sh[0], r_sh[1], r_sh[2], 0.080f, 0.074f, 0.074f, 0.0f, 0.0f, 7, 4, c_suit_hi, c_armor2);
        add_oriented_box(dv, (float[3]){ 0.018f, -0.232f, 1.272f }, (float[3]){ 0.136f, 0.072f, 0.106f }, 0.0f, 0.0f, c_armor, 1.14f, 0.68f);
        add_limb_seg(dv, r_sh, r_el, 0.066f, 0.055f, 7, c_armor2, c_suit_hi, 0, 0);
        add_oriented_box(dv, (float[3]){ r_bm[0], r_bm[1] - 0.052f, r_bm[2] }, (float[3]){ 0.086f, 0.032f, 0.096f }, 0.0f, 0.0f, c_trim, 1.10f, 0.70f);
        dv_tag_bone_range(dv, vs, MK_BONE_R_UPPER_ARM, r_sh, r_el, 1u);

        vs = dv->vcount;
        add_ellipsoid(dv, r_el[0], r_el[1], r_el[2], 0.058f, 0.056f, 0.058f, 0.0f, 0.0f, 7, 4, c_suit_hi, c_armor2);
        add_limb_seg(dv, r_el, r_wr, 0.053f, 0.042f, 7, c_armor2, c_boot, 0, 1);
        add_oriented_box(dv, (float[3]){ r_fm[0], r_fm[1] - 0.038f, r_fm[2] }, (float[3]){ 0.115f, 0.032f, 0.064f }, 0.56f, 0.0f, c_armor, 1.12f, 0.68f);
        dv_tag_bone_range(dv, vs, MK_BONE_R_FOREARM, r_el, r_hd, 1u);

        /* Right sculpted 5-fingered heavy armored gauntlet gripping pulse rifle */
        vs = dv->vcount;
        add_sculpted_hand(dv, r_wr,
                          (float[3]){ 0.76f, 0.56f, 0.30f },
                          (float[3]){ -0.58f, 0.80f, -0.08f },
                          (float[3]){ -0.22f, 0.06f, 0.97f },
                          1.10f, 1, 0, c_boot, c_sole, c_gun2);
        dv_tag_bone_range(dv, vs, MK_BONE_R_FOREARM, r_el, r_hd, 5u);

        vs = dv->vcount;
        add_ellipsoid(dv, l_sh[0], l_sh[1], l_sh[2], 0.080f, 0.074f, 0.074f, 0.0f, 0.0f, 7, 4, c_suit_hi, c_armor2);
        add_oriented_box(dv, (float[3]){ 0.022f,  0.232f, 1.272f }, (float[3]){ 0.136f, 0.072f, 0.106f }, 0.0f, 0.0f, c_armor, 1.14f, 0.68f);
        add_limb_seg(dv, l_sh, l_el, 0.066f, 0.055f, 7, c_armor2, c_suit_hi, 0, 0);
        add_oriented_box(dv, (float[3]){ l_bm[0], l_bm[1] + 0.052f, l_bm[2] }, (float[3]){ 0.086f, 0.032f, 0.096f }, 0.0f, 0.0f, c_trim, 1.10f, 0.70f);
        dv_tag_bone_range(dv, vs, MK_BONE_L_UPPER_ARM, l_sh, l_el, 1u);

        vs = dv->vcount;
        add_ellipsoid(dv, l_el[0], l_el[1], l_el[2], 0.058f, 0.056f, 0.058f, 0.0f, 0.0f, 7, 4, c_suit_hi, c_armor2);
        add_limb_seg(dv, l_el, l_wr, 0.053f, 0.042f, 7, c_armor2, c_boot, 0, 1);
        add_oriented_box(dv, (float[3]){ l_fm[0], l_fm[1] + 0.036f, l_fm[2] }, (float[3]){ 0.125f, 0.034f, 0.064f }, -0.78f, 0.0f, c_armor, 1.12f, 0.68f);
        dv_tag_bone_range(dv, vs, MK_BONE_L_FOREARM, l_el, l_hd, 1u);

        /* Left sculpted 5-fingered heavy armored gauntlet supporting pulse rifle handguard */
        vs = dv->vcount;
        add_sculpted_hand(dv, l_wr,
                          (float[3]){ 0.68f, -0.68f, 0.24f },
                          (float[3]){ -0.18f, 0.16f, 0.97f },
                          (float[3]){ 0.70f, 0.70f, 0.06f },
                          1.10f, 1, 0, c_boot, c_sole, c_gun2);
        dv_tag_bone_range(dv, vs, MK_BONE_L_FOREARM, l_el, l_hd, 5u);
    }

    /* 5. Heavy breaching pulse rifle aimed squarely forward (+X) -> Weapon bone */
    vs = dv->vcount;
    add_realistic_rifle(dv, (float[3]){ 0.248f, -0.128f, 1.152f }, 0.03f, -0.02f, 1, c_gun, c_gun2, c_rail, c_visor);
    dv_tag_bone_z(dv, vs, MK_BONE_WEAPON, 1.02f, 1.28f, 1u);
}

/* Sculpted arachnid xenomorph alien (facing +X, low menacing silhouette).
 * Neutral carapace <= 0.65 lum so rgba_tint drives species palette; eyes/sacs glow. */
static void build_alien_bug_mesh(DynVec *dv) {
    const float c_dark[3]  = { 0.24f, 0.24f, 0.26f };
    const float c_mid[3]   = { 0.42f, 0.42f, 0.45f };
    const float c_shell[3] = { 0.56f, 0.56f, 0.59f };
    const float c_ridge[3] = { 0.65f, 0.65f, 0.66f };
    const float c_claw[3]  = { 0.34f, 0.33f, 0.35f };
    const float c_glow[3]  = { 0.96f, 1.00f, 0.94f };

    /* Bulbous segmented abdomen + glowing bio-sacs + tail stinger */
    add_ellipsoid(dv, -0.34f, 0.0f, 0.34f, 0.30f, 0.25f, 0.21f, -0.18f, 0.0f, 14, 8, c_dark, c_shell);
    add_ellipsoid(dv, -0.22f, 0.0f, 0.44f, 0.14f, 0.20f, 0.12f, -0.10f, 0.0f, 10, 6, c_mid, c_ridge);
    add_ellipsoid(dv, -0.44f, 0.0f, 0.43f, 0.10f, 0.14f, 0.08f, -0.25f, 0.0f, 10, 5, c_glow, c_glow);
    add_ellipsoid(dv, -0.31f,  0.17f, 0.41f, 0.055f, 0.050f, 0.045f, 0.0f, 0.0f, 8, 4, c_glow, c_glow);
    add_ellipsoid(dv, -0.31f, -0.17f, 0.41f, 0.055f, 0.050f, 0.045f, 0.0f, 0.0f, 8, 4, c_glow, c_glow);
    {
        float st0[3] = { -0.58f, 0.0f, 0.38f }, st1[3] = { -0.70f, 0.0f, 0.56f };
        add_smooth_tube(dv, st0, st1, 0.065f, 0.015f, 8, 2, c_mid, c_ridge, 1, 1);
    }

    /* Thorax carapace & dorsal ridges */
    add_ellipsoid(dv, 0.05f, 0.0f, 0.32f, 0.23f, 0.20f, 0.15f, 0.06f, 0.0f, 12, 7, c_dark, c_shell);
    add_ellipsoid(dv, 0.02f, 0.0f, 0.46f, 0.16f, 0.10f, 0.065f, 0.10f, 0.0f, 10, 5, c_mid, c_ridge);

    /* Wedge head, twin mandibles, glowing clustered eyes */
    add_ellipsoid(dv, 0.30f, 0.0f, 0.30f, 0.15f, 0.14f, 0.11f, 0.14f, 0.0f, 12, 7, c_dark, c_shell);
    add_ellipsoid(dv, 0.39f,  0.075f, 0.35f, 0.036f, 0.028f, 0.028f, 0.0f, 0.0f, 8, 4, c_glow, c_glow);
    add_ellipsoid(dv, 0.39f, -0.075f, 0.35f, 0.036f, 0.028f, 0.028f, 0.0f, 0.0f, 8, 4, c_glow, c_glow);
    add_ellipsoid(dv, 0.42f,  0.032f, 0.33f, 0.024f, 0.020f, 0.020f, 0.0f, 0.0f, 6, 4, c_glow, c_glow);
    add_ellipsoid(dv, 0.42f, -0.032f, 0.33f, 0.024f, 0.020f, 0.020f, 0.0f, 0.0f, 6, 4, c_glow, c_glow);
    {
        float ml0[3] = { 0.38f,  0.10f, 0.25f }, ml1[3] = { 0.56f,  0.12f, 0.22f }, ml2[3] = { 0.65f,  0.04f, 0.21f };
        float mr0[3] = { 0.38f, -0.10f, 0.25f }, mr1[3] = { 0.56f, -0.12f, 0.22f }, mr2[3] = { 0.65f, -0.04f, 0.21f };
        add_capsule_seg(dv, ml0, ml1, 0.036f, 0.026f, 6, c_claw, c_ridge);
        add_smooth_tube(dv, ml1, ml2, 0.026f, 0.008f, 6, 1, c_ridge, c_glow, 0, 1);
        add_capsule_seg(dv, mr0, mr1, 0.036f, 0.026f, 6, c_claw, c_ridge);
        add_smooth_tube(dv, mr1, mr2, 0.026f, 0.008f, 6, 1, c_ridge, c_glow, 0, 1);
    }

    /* 6 jointed arachnid legs (3 pairs) */
    for (int side = -1; side <= 1; side += 2) {
        float sy = (float)side;
        const float legs[3][9] = {
            {  0.18f, 0.16f, 0.30f,   0.36f, 0.38f, 0.44f,   0.50f, 0.46f, 0.03f },
            {  0.02f, 0.18f, 0.31f,   0.04f, 0.45f, 0.48f,   0.06f, 0.56f, 0.03f },
            { -0.16f, 0.17f, 0.30f,  -0.34f, 0.42f, 0.46f,  -0.48f, 0.50f, 0.03f }
        };
        for (int k = 0; k < 3; ++k) {
            float hip[3]  = { legs[k][0], sy * legs[k][1], legs[k][2] };
            float knee[3] = { legs[k][3], sy * legs[k][4], legs[k][5] };
            float foot[3] = { legs[k][6], sy * legs[k][7], legs[k][8] };
            add_capsule_seg(dv, hip, knee, 0.042f, 0.034f, 6, c_mid, c_shell);
            add_smooth_tube(dv, knee, foot, 0.034f, 0.014f, 6, 2, c_shell, c_claw, 0, 1);
        }
    }
}

/* Sculpted hulking alien brute / hive matriarch (facing +X, broader imposing silhouette). */
static void build_alien_brute_mesh(DynVec *dv) {
    const float c_dark[3]  = { 0.22f, 0.22f, 0.25f };
    const float c_mid[3]   = { 0.38f, 0.38f, 0.42f };
    const float c_shell[3] = { 0.54f, 0.54f, 0.58f };
    const float c_ridge[3] = { 0.64f, 0.64f, 0.67f };
    const float c_claw[3]  = { 0.28f, 0.28f, 0.31f };
    const float c_glow[3]  = { 0.98f, 0.96f, 0.92f };

    /* Subtle dark stance ring */
    add_bevel_plinth(dv, 0.0f, 0.0f, 0.00f, 0.032f, 0.48f, 0.42f, 16, c_dark, c_mid);

    /* Heavy digitigrade legs */
    for (int side = -1; side <= 1; side += 2) {
        float sy = (float)side;
        float foot[3] = {  0.08f, sy * 0.24f, 0.08f };
        float knee[3] = {  0.00f, sy * 0.26f, 0.42f };
        float hip[3]  = { -0.05f, sy * 0.22f, 0.78f };
        add_ellipsoid(dv, 0.14f, sy * 0.24f, 0.065f, 0.16f, 0.10f, 0.065f, 0.0f, 0.0f, 10, 5, c_claw, c_mid);
        add_capsule_seg(dv, foot, knee, 0.095f, 0.105f, 8, c_mid, c_shell);
        add_capsule_seg(dv, knee, hip,  0.110f, 0.135f, 8, c_dark, c_mid);
    }

    /* Hunched armored lofted torso + dorsal ridge spines + glowing bio-core */
    {
        LoftRing torso[7] = {
            { 0.66f, -0.08f, 0.20f, 0.27f, 0.70f, c_dark[0],  c_dark[1],  c_dark[2]  },
            { 0.80f, -0.02f, 0.24f, 0.31f, 0.62f, c_mid[0],   c_mid[1],   c_mid[2]   },
            { 0.96f,  0.05f, 0.28f, 0.36f, 0.56f, c_shell[0], c_shell[1], c_shell[2] },
            { 1.14f,  0.09f, 0.30f, 0.38f, 0.54f, c_shell[0], c_shell[1], c_shell[2] },
            { 1.30f,  0.08f, 0.26f, 0.34f, 0.58f, c_ridge[0], c_ridge[1], c_ridge[2] },
            { 1.42f,  0.02f, 0.19f, 0.24f, 0.68f, c_mid[0],   c_mid[1],   c_mid[2]   },
            { 1.50f, -0.04f, 0.13f, 0.16f, 0.80f, c_dark[0],  c_dark[1],  c_dark[2]  }
        };
        add_loft(dv, torso, 7, 14, 1, 1);
    }
    add_ellipsoid(dv, 0.31f, 0.0f, 1.09f, 0.065f, 0.13f, 0.095f, 0.18f, 0.0f, 10, 6, c_glow, c_glow);
    add_ellipsoid(dv, -0.22f, 0.0f, 1.24f, 0.085f, 0.12f, 0.14f, -0.35f, 0.0f, 10, 5, c_glow, c_glow);
    for (int k = 0; k < 4; ++k) {
        float sa[3] = { -0.14f - (float)k * 0.06f, 0.0f, 1.38f - (float)k * 0.18f };
        float sb[3] = { -0.34f - (float)k * 0.08f, 0.0f, 1.56f - (float)k * 0.16f };
        add_smooth_tube(dv, sa, sb, 0.075f, 0.018f, 6, 1, c_shell, c_ridge, 1, 1);
    }

    /* Crested horned head with glowing visor eyes */
    add_ellipsoid(dv, 0.24f, 0.0f, 1.44f, 0.22f, 0.19f, 0.16f, 0.14f, 0.0f, 12, 8, c_mid, c_shell);
    add_ellipsoid(dv, 0.38f,  0.095f, 1.45f, 0.045f, 0.040f, 0.030f, 0.0f, 0.0f, 8, 4, c_glow, c_glow);
    add_ellipsoid(dv, 0.38f, -0.095f, 1.45f, 0.045f, 0.040f, 0.030f, 0.0f, 0.0f, 8, 4, c_glow, c_glow);
    for (int side = -1; side <= 1; side += 2) {
        float sy = (float)side;
        float h0[3] = { 0.18f, sy * 0.14f, 1.52f };
        float h1[3] = { 0.00f, sy * 0.25f, 1.72f };
        float h2[3] = { -0.22f, sy * 0.20f, 1.84f };
        add_capsule_seg(dv, h0, h1, 0.058f, 0.042f, 6, c_ridge, c_shell);
        add_smooth_tube(dv, h1, h2, 0.042f, 0.012f, 6, 1, c_shell, c_claw, 0, 1);
    }

    /* Spiked pauldrons + massive scythe-claw arms */
    for (int side = -1; side <= 1; side += 2) {
        float sy = (float)side;
        float sh[3] = { 0.08f, sy * 0.40f, 1.24f };
        float el[3] = { 0.24f, sy * 0.48f, 0.90f };
        float wr[3] = { 0.50f, sy * 0.36f, 0.72f };
        float cl[3] = { 0.78f, sy * 0.24f, 0.62f };
        add_ellipsoid(dv, 0.06f, sy * 0.42f, 1.30f, 0.19f, 0.17f, 0.16f, 0.0f, -sy * 0.30f, 10, 6, c_mid, c_ridge);
        add_capsule_seg(dv, sh, el, 0.115f, 0.100f, 8, c_mid, c_shell);
        add_capsule_seg(dv, el, wr, 0.100f, 0.082f, 8, c_shell, c_mid);
        add_smooth_tube(dv, wr, cl, 0.072f, 0.016f, 6, 2, c_claw, c_glow, 1, 1);
    }
}

/* Flat hollow beveled ring (outer=0.50, inner=0.435, z=0..0.045) for sleek player indicators & AoE telegraphs. */
static void build_ring_mesh(DynVec *dv) {
    const int segs = 32;
    const float r_in = 0.435f, r_out = 0.50f, z0 = 0.0f, z1 = 0.045f;
    const float c_lo = 0.80f, c_hi = 1.00f;
    uint32_t b_ti, b_to, b_bo, b_bi;
    if (!dv_reserve_v(dv, (uint32_t)(segs * 8)) || !dv_reserve_i(dv, (uint32_t)(segs * 18))) return;

    /* Top annulus */
    b_ti = dv->vcount;
    for (int i = 0; i < segs; ++i) {
        float a = (2.0f * MK_PI_F * (float)i) / (float)segs;
        dv->verts[dv->vcount++] = (MeshVert){ cosf(a) * r_in, sinf(a) * r_in, z1, 0.0f, 0.0f, 1.0f, c_hi, c_hi, c_hi };
    }
    b_to = dv->vcount;
    for (int i = 0; i < segs; ++i) {
        float a = (2.0f * MK_PI_F * (float)i) / (float)segs;
        dv->verts[dv->vcount++] = (MeshVert){ cosf(a) * r_out, sinf(a) * r_out, z1, 0.0f, 0.0f, 1.0f, c_lo, c_lo, c_lo };
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t ni = (uint32_t)((i + 1) % segs);
        dv->inds[dv->icount++] = b_ti + (uint32_t)i;
        dv->inds[dv->icount++] = b_to + (uint32_t)i;
        dv->inds[dv->icount++] = b_to + ni;
        dv->inds[dv->icount++] = b_ti + (uint32_t)i;
        dv->inds[dv->icount++] = b_to + ni;
        dv->inds[dv->icount++] = b_ti + ni;
    }

    /* Outer skirt */
    b_bo = dv->vcount;
    for (int i = 0; i < segs; ++i) {
        float a = (2.0f * MK_PI_F * (float)i) / (float)segs;
        float ca = cosf(a), sa = sinf(a);
        dv->verts[dv->vcount++] = (MeshVert){ ca * r_out, sa * r_out, z0, ca, sa, 0.0f, c_lo * 0.8f, c_lo * 0.8f, c_lo * 0.8f };
    }
    b_bi = dv->vcount;
    for (int i = 0; i < segs; ++i) {
        float a = (2.0f * MK_PI_F * (float)i) / (float)segs;
        float ca = cosf(a), sa = sinf(a);
        dv->verts[dv->vcount++] = (MeshVert){ ca * r_out, sa * r_out, z1, ca, sa, 0.0f, c_hi, c_hi, c_hi };
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t ni = (uint32_t)((i + 1) % segs);
        dv->inds[dv->icount++] = b_bo + (uint32_t)i;
        dv->inds[dv->icount++] = b_bo + ni;
        dv->inds[dv->icount++] = b_bi + ni;
        dv->inds[dv->icount++] = b_bo + (uint32_t)i;
        dv->inds[dv->icount++] = b_bi + ni;
        dv->inds[dv->icount++] = b_bi + (uint32_t)i;
    }

    /* Inner skirt */
    b_bo = dv->vcount;
    for (int i = 0; i < segs; ++i) {
        float a = (2.0f * MK_PI_F * (float)i) / (float)segs;
        float ca = cosf(a), sa = sinf(a);
        dv->verts[dv->vcount++] = (MeshVert){ ca * r_in, sa * r_in, z0, -ca, -sa, 0.0f, c_lo * 0.8f, c_lo * 0.8f, c_lo * 0.8f };
    }
    b_bi = dv->vcount;
    for (int i = 0; i < segs; ++i) {
        float a = (2.0f * MK_PI_F * (float)i) / (float)segs;
        float ca = cosf(a), sa = sinf(a);
        dv->verts[dv->vcount++] = (MeshVert){ ca * r_in, sa * r_in, z1, -ca, -sa, 0.0f, c_hi, c_hi, c_hi };
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t ni = (uint32_t)((i + 1) % segs);
        dv->inds[dv->icount++] = b_bo + ni;
        dv->inds[dv->icount++] = b_bo + (uint32_t)i;
        dv->inds[dv->icount++] = b_bi + (uint32_t)i;
        dv->inds[dv->icount++] = b_bo + ni;
        dv->inds[dv->icount++] = b_bi + (uint32_t)i;
        dv->inds[dv->icount++] = b_bi + ni;
    }
}

/* Sculpted organic alien hive nest crater with fluted chitin petals & glowing egg pods. */
static void build_alien_nest_mesh(DynVec *dv) {
    const float c_dark[3]  = { 0.16f, 0.13f, 0.19f };
    const float c_mid[3]   = { 0.32f, 0.24f, 0.36f };
    const float c_shell[3] = { 0.50f, 0.38f, 0.54f };
    const float c_ridge[3] = { 0.62f, 0.48f, 0.64f };
    const float c_glow[3]  = { 1.00f, 0.94f, 0.88f };

    /* Broad organic plinth mound */
    add_bevel_plinth(dv, 0.0f, 0.0f, 0.00f, 0.18f, 0.66f, 0.54f, 18, c_dark, c_mid);
    add_bevel_plinth(dv, 0.0f, 0.0f, 0.16f, 0.34f, 0.52f, 0.40f, 18, c_mid, c_shell);

    /* 6 curving chitin buttress petals forming a menacing hive crater */
    for (int k = 0; k < 6; ++k) {
        float a = (2.0f * MK_PI_F * (float)k) / 6.0f;
        float ca = cosf(a), sa = sinf(a);
        float p0[3] = { ca * 0.56f, sa * 0.56f, 0.06f };
        float p1[3] = { ca * 0.48f, sa * 0.48f, 0.42f };
        float p2[3] = { ca * 0.34f, sa * 0.34f, 0.72f };
        float p3[3] = { ca * 0.46f, sa * 0.46f, 0.88f };
        add_capsule_seg(dv, p0, p1, 0.15f, 0.12f, 8, c_dark, c_mid);
        add_capsule_seg(dv, p1, p2, 0.12f, 0.085f, 8, c_mid, c_shell);
        add_smooth_tube(dv, p2, p3, 0.080f, 0.018f, 7, 1, c_ridge, c_glow, 0, 1);
    }

    /* Central brood sac + 4 nestled glowing egg pods */
    add_ellipsoid(dv, 0.0f, 0.0f, 0.44f, 0.22f, 0.22f, 0.28f, 0.0f, 0.0f, 12, 8, c_shell, c_glow);
    for (int k = 0; k < 4; ++k) {
        float a = (2.0f * MK_PI_F * (float)k) / 4.0f + 0.42f;
        float cx = cosf(a) * 0.22f, cy = sinf(a) * 0.22f;
        add_ellipsoid(dv, cx, cy, 0.36f, 0.13f, 0.13f, 0.17f, sinf(a) * 0.25f, -cosf(a) * 0.25f, 10, 6, c_mid, c_glow);
    }
}

/* Steel fuel barrel (base z=0, radius ~0.30, height ~0.90) with hazard band & valve. */
static void build_fuel_barrel_mesh(DynVec *dv) {
    const float c_red[3]   = { 0.78f, 0.17f, 0.09f };
    const float c_red2[3]  = { 0.92f, 0.28f, 0.11f };
    const float c_band[3]  = { 0.90f, 0.72f, 0.14f };
    const float c_steel[3] = { 0.34f, 0.36f, 0.40f };
    const float c_dark[3]  = { 0.17f, 0.18f, 0.21f };
    const float c_glow[3]  = { 0.96f, 0.58f, 0.22f };
    float a0[3] = { 0.0f, 0.0f, 0.02f };
    float a1[3] = { 0.0f, 0.0f, 0.76f };
    float b0[3] = { 0.0f, 0.0f, 0.34f };
    float b1[3] = { 0.0f, 0.0f, 0.52f };
    float r0[3] = { 0.0f, 0.0f, 0.14f };
    float r1[3] = { 0.0f, 0.0f, 0.20f };
    float r2[3] = { 0.0f, 0.0f, 0.66f };
    float r3[3] = { 0.0f, 0.0f, 0.72f };
    float v0[3] = { 0.09f, 0.0f, 0.83f };
    float v1[3] = { 0.09f, 0.0f, 0.95f };

    /* Main drum */
    add_smooth_tube(dv, a0, a1, 0.30f, 0.30f, 14, 4, c_red, c_red2, 1, 1);
    /* Hazard caution band */
    add_smooth_tube(dv, b0, b1, 0.315f, 0.315f, 14, 2, c_band, c_band, 0, 0);
    /* Reinforcing steel ribs */
    add_smooth_tube(dv, r0, r1, 0.325f, 0.325f, 14, 1, c_steel, c_steel, 1, 1);
    add_smooth_tube(dv, r2, r3, 0.325f, 0.325f, 14, 1, c_steel, c_steel, 1, 1);
    /* Top lid */
    add_bevel_plinth(dv, 0.0f, 0.0f, 0.76f, 0.84f, 0.30f, 0.27f, 14, c_steel, c_dark);
    /* Valve stack + hatch */
    add_smooth_tube(dv, v0, v1, 0.045f, 0.032f, 8, 1, c_steel, c_glow, 1, 1);
    add_ellipsoid(dv, -0.09f, 0.06f, 0.865f, 0.062f, 0.062f, 0.035f, 0.0f, 0.0f, 10, 5, c_dark, c_steel);
}

/* Deployable sentry turret (facing +X): tripod base, housing, ammo drum, twin barrels. */
static void build_turret_mesh(DynVec *dv) {
    const float c_steel[3] = { 0.27f, 0.30f, 0.35f };
    const float c_dark[3]  = { 0.13f, 0.15f, 0.18f };
    const float c_mid[3]   = { 0.40f, 0.44f, 0.50f };
    const float c_glow[3]  = { 0.78f, 1.00f, 0.98f };
    const float c_warn[3]  = { 0.82f, 0.56f, 0.11f };
    float hub[3] = { 0.02f, 0.0f, 0.56f };
    float hub_s[3] = { 0.34f, 0.30f, 0.22f };
    float p0[3] = { 0.0f, 0.0f, 0.30f };
    float p1[3] = { 0.0f, 0.0f, 0.47f };

    /* Three tripod legs */
    for (int k = 0; k < 3; ++k) {
        float a = (2.0f * MK_PI_F * (float)k) / 3.0f + 0.5235988f;
        float foot[3] = { cosf(a) * 0.44f, sinf(a) * 0.44f, 0.05f };
        float hip[3]  = { cosf(a) * 0.11f, sinf(a) * 0.11f, 0.26f };
        add_capsule_seg(dv, foot, hip, 0.045f, 0.040f, 6, c_dark, c_steel);
        add_ellipsoid(dv, foot[0], foot[1], 0.045f, 0.075f, 0.075f, 0.04f, 0.0f, 0.0f, 8, 4, c_dark, c_steel);
    }
    /* Base hub, hazard ring, pedestal */
    add_bevel_plinth(dv, 0.0f, 0.0f, 0.16f, 0.30f, 0.21f, 0.18f, 12, c_dark, c_steel);
    add_bevel_plinth(dv, 0.0f, 0.0f, 0.30f, 0.335f, 0.185f, 0.16f, 12, c_warn, c_warn);
    add_smooth_tube(dv, p0, p1, 0.115f, 0.095f, 10, 2, c_dark, c_steel, 1, 1);
    /* Armored head housing */
    add_oriented_box(dv, hub, hub_s, 0.0f, 0.0f, c_steel, 1.16f, 0.62f);
    add_oriented_box(dv, hub, (float[3]){ 0.20f, 0.18f, 0.08f }, 0.0f, 0.0f, c_mid, 1.10f, 0.70f);
    /* Side ammo drum */
    add_ellipsoid(dv, -0.04f, 0.20f, 0.52f, 0.10f, 0.075f, 0.125f, 0.0f, 0.0f, 10, 6, c_dark, c_steel);
    /* Twin barrels + muzzle shroud */
    for (int s = -1; s <= 1; s += 2) {
        float m0[3] = { 0.17f, (float)s * 0.075f, 0.60f };
        float m1[3] = { 0.80f, (float)s * 0.075f, 0.60f };
        float t0[3] = { 0.72f, (float)s * 0.075f, 0.60f };
        float t1[3] = { 0.84f, (float)s * 0.075f, 0.60f };
        add_smooth_tube(dv, m0, m1, 0.034f, 0.029f, 8, 2, c_mid, c_dark, 1, 1);
        add_smooth_tube(dv, t0, t1, 0.045f, 0.042f, 8, 1, c_dark, c_dark, 1, 1);
    }
    /* Glowing sensor eye */
    add_ellipsoid(dv, 0.17f, 0.0f, 0.675f, 0.048f, 0.055f, 0.042f, 0.0f, 0.0f, 10, 5, c_glow, c_glow);
}

/* Realistic 7.3-head unarmed civilian / inmate (facing +X, grounded neutral skeleton).
 * Smooth trapezius shoulder slope, tailored open-collar canvas jacket over dark henley,
 * stitched flap pockets, rolled-up cuffs with natural-skin forearms, wristwatch & sculpted hands. */
static void build_civilian_mesh(DynVec *dv) {
    const float c_pant[3]    = { 0.22f, 0.24f, 0.27f };
    const float c_pant_hi[3] = { 0.29f, 0.31f, 0.35f };
    const float c_sole[3]    = { 0.12f, 0.12f, 0.13f };
    const float c_boot[3]    = { 0.25f, 0.20f, 0.16f };
    const float c_strap[3]   = { 0.22f, 0.18f, 0.15f };
    const float c_jacket[3]  = { 0.54f, 0.56f, 0.58f };
    const float c_jkt_hi[3]  = { 0.62f, 0.64f, 0.66f };
    const float c_trim[3]    = { 0.38f, 0.40f, 0.44f };
    const float c_shirt[3]   = { 0.21f, 0.22f, 0.25f };
    const float c_skin[3]    = { 0.76f, 0.63f, 0.54f };
    const float c_skin_sh[3] = { 0.61f, 0.49f, 0.41f };
    const float c_hair[3]    = { 0.20f, 0.17f, 0.15f };
    const float c_brass[3]   = { 0.68f, 0.56f, 0.30f };
    const float c_watch[3]   = { 0.16f, 0.17f, 0.20f };
    uint32_t vs;

    /* 1. Grounded 7.3-head realistic trousers & laced work boots */
    for (int side = -1; side <= 1; side += 2) {
        add_realistic_leg(dv, side, (float)side * 0.116f, 0, 0, 0,
                          c_pant, c_pant_hi, c_trim, c_strap, c_sole, c_boot);
    }

    /* 2. Sculpted anatomical torso loft (natural pec curve + smooth clavicle-to-trapezius slope, zero shelf!) */
    vs = dv->vcount;
    {
        LoftRing torso[11] = {
            { 0.725f, 0.000f, 0.102f, 0.162f, 0.84f, c_pant[0],   c_pant[1],   c_pant[2]   },
            { 0.785f, 0.002f, 0.108f, 0.170f, 0.82f, c_pant[0],   c_pant[1],   c_pant[2]   },
            { 0.845f, 0.004f, 0.110f, 0.172f, 0.82f, c_pant[0],   c_pant[1],   c_pant[2]   },
            { 0.892f, 0.006f, 0.114f, 0.174f, 0.80f, c_trim[0],   c_trim[1],   c_trim[2]   }, /* jacket hem over belt */
            { 0.945f, 0.009f, 0.112f, 0.168f, 0.80f, c_jacket[0], c_jacket[1], c_jacket[2] }, /* tucked waist */
            { 1.035f, 0.014f, 0.120f, 0.178f, 0.78f, c_jacket[0], c_jacket[1], c_jacket[2] }, /* lower ribcage */
            { 1.155f, 0.018f, 0.128f, 0.190f, 0.74f, c_jkt_hi[0], c_jkt_hi[1], c_jkt_hi[2] }, /* pectoral fullness */
            { 1.248f, 0.014f, 0.120f, 0.194f, 0.76f, c_jkt_hi[0], c_jkt_hi[1], c_jkt_hi[2] }, /* shoulder/clavicle */
            { 1.308f, 0.009f, 0.100f, 0.164f, 0.82f, c_jacket[0], c_jacket[1], c_jacket[2] }, /* smooth trapezius */
            { 1.352f, 0.006f, 0.078f, 0.114f, 0.88f, c_trim[0],   c_trim[1],   c_trim[2]   }, /* collar base */
            { 1.388f, 0.004f, 0.066f, 0.076f, 0.92f, c_trim[0],   c_trim[1],   c_trim[2]   }  /* neck seat */
        };
        add_loft(dv, torso, 11, 12, 1, 1);
    }
    dv_tag_bone_split_z(dv, vs, 0.890f, MK_BONE_PELVIS, 0.725f, MK_BONE_TORSO, 1.345f, 0u);

    /* Tailored open-collar canvas work jacket: clean turned collar, lapels, stitched flap pockets & epaulettes */
    vs = dv->vcount;
    {
        /* Sleek turned-down collar hugging neck smoothly (tinted identically with jacket!) */
        LoftRing col[3] = {
            { 1.338f, -0.004f, 0.086f, 0.104f, 0.86f, c_trim[0],   c_trim[1],   c_trim[2]   },
            { 1.364f, -0.008f, 0.082f, 0.098f, 0.86f, c_jacket[0], c_jacket[1], c_jacket[2] },
            { 1.384f, -0.010f, 0.070f, 0.082f, 0.88f, c_trim[0],   c_trim[1],   c_trim[2]   }
        };
        add_loft(dv, col, 3, 10, 0, 1);
        /* Center front zip placket cleanly proud of jacket front */
        add_oriented_box(dv, (float[3]){ 0.138f,  0.000f, 1.072f }, (float[3]){ 0.022f, 0.024f, 0.292f }, 0.0f, -0.06f, c_trim, 1.08f, 0.74f);
        /* Twin crisp angled jacket lapels framing V-neckline */
        add_oriented_box(dv, (float[3]){ 0.128f,  0.052f, 1.270f }, (float[3]){ 0.020f, 0.044f, 0.120f }, -0.26f, -0.28f, c_jkt_hi, 1.10f, 0.76f);
        add_oriented_box(dv, (float[3]){ 0.128f, -0.052f, 1.270f }, (float[3]){ 0.020f, 0.044f, 0.120f },  0.26f, -0.28f, c_jkt_hi, 1.10f, 0.76f);
        /* Contoured chest flap pockets (body + darker flap) cleanly outside chest loft */
        add_oriented_box(dv, (float[3]){ 0.134f,  0.092f, 1.148f }, (float[3]){ 0.024f, 0.066f, 0.076f }, -0.30f, -0.04f, c_jacket, 1.08f, 0.72f);
        add_oriented_box(dv, (float[3]){ 0.138f,  0.094f, 1.182f }, (float[3]){ 0.026f, 0.068f, 0.024f }, -0.30f, -0.04f, c_trim,   1.08f, 0.74f);
        add_oriented_box(dv, (float[3]){ 0.134f, -0.092f, 1.148f }, (float[3]){ 0.024f, 0.066f, 0.076f },  0.30f, -0.04f, c_jacket, 1.08f, 0.72f);
        add_oriented_box(dv, (float[3]){ 0.138f, -0.094f, 1.182f }, (float[3]){ 0.026f, 0.068f, 0.024f },  0.30f, -0.04f, c_trim,   1.08f, 0.74f);
        /* Tailored shoulder epaulette straps hugging trapezius */
        add_oriented_box(dv, (float[3]){ 0.008f,  0.142f, 1.304f }, (float[3]){ 0.042f, 0.086f, 0.014f }, 0.0f, 0.0f, c_trim, 1.08f, 0.74f);
        add_oriented_box(dv, (float[3]){ 0.008f, -0.142f, 1.304f }, (float[3]){ 0.042f, 0.086f, 0.014f }, 0.0f, 0.0f, c_trim, 1.08f, 0.74f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_TORSO, 0.89f, 0.96f, 0u);

    /* Subtle recessed dark crew-neck undershirt at clavicle + brass pocket snaps -> Rigid Upper Thorax (natural!) */
    vs = dv->vcount;
    {
        add_oriented_box(dv, (float[3]){ 0.104f,  0.000f, 1.300f }, (float[3]){ 0.016f, 0.074f, 0.082f }, 0.0f, -0.46f, c_shirt, 1.06f, 0.78f);
        add_oriented_box(dv, (float[3]){ 0.150f,  0.094f, 1.178f }, (float[3]){ 0.010f, 0.014f, 0.014f }, -0.30f, 0.0f, c_brass, 1.12f, 0.80f);
        add_oriented_box(dv, (float[3]){ 0.150f, -0.094f, 1.178f }, (float[3]){ 0.010f, 0.014f, 0.014f },  0.30f, 0.0f, c_brass, 1.12f, 0.80f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_TORSO, 0.89f, 0.96f, 4u);

    /* Contoured leather belt + brass buckle + compact right-hip utility pouch -> Pelvis (natural!) */
    vs = dv->vcount;
    {
        add_contoured_belt(dv, 0.868f, 0.046f, 0.004f, 0.116f, 0.178f, 0.82f, c_boot, c_brass, 1);
        add_oriented_box(dv, (float[3]){ -0.010f, -0.180f, 0.855f }, (float[3]){ 0.088f, 0.044f, 0.092f }, 0.0f, 0.0f, c_strap, 1.08f, 0.70f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_PELVIS, 0.78f, 0.90f, 4u);

    /* 3. Realistic sculpted human head + cropped layered hair & sideburns (natural skin & hair preserved!) */
    vs = dv->vcount;
    add_sculpted_head(dv, 1.375f, c_skin, c_skin_sh, c_hair, 1);
    dv_tag_bone_z(dv, vs, MK_BONE_HEAD, 1.37f, 1.52f, 4u);

    /* 4. Detailed anatomical arms: tucked deltoid sleeve, clean rolled cuff, natural-skin forearm, fitted wristwatch & 5-finger hands */
    for (int side = -1; side <= 1; side += 2) {
        float sy = (float)side;
        float sh[3] = { 0.008f, sy * 0.180f, 1.246f };
        float el[3] = { 0.004f, sy * 0.206f, 1.010f };
        float wr[3] = { 0.036f, sy * 0.194f, 0.788f };
        float cf[3], cf_lip[3], w0[3], w1[3], wband[3];
        uint8_t b_ua = (side > 0) ? MK_BONE_L_UPPER_ARM : MK_BONE_R_UPPER_ARM;
        uint8_t b_fa = (side > 0) ? MK_BONE_L_FOREARM   : MK_BONE_R_FOREARM;
        vec3_lerp(el, wr, 0.28f, cf);
        vec3_lerp(el, wr, 0.34f, cf_lip);
        vec3_lerp(el, wr, 0.80f, w0);
        vec3_lerp(el, wr, 0.91f, w1);
        vec3_lerp(el, wr, 0.855f, wband);

        /* Tucked deltoid cap + tapered upper sleeve */
        vs = dv->vcount;
        add_ellipsoid(dv, sh[0], sh[1], sh[2], 0.066f, 0.060f, 0.060f, 0.0f, 0.0f, 7, 4, c_jacket, c_jkt_hi);
        add_limb_seg(dv, sh, el, 0.057f, 0.047f, 7, c_jkt_hi, c_jacket, 0, 0);
        dv_tag_bone_range(dv, vs, b_ua, sh, el, 0u);

        /* Elbow sleeve + crisp closed-lip rolled canvas cuff (zero jagged forearm clipping!) */
        vs = dv->vcount;
        add_ellipsoid(dv, el[0], el[1], el[2], 0.049f, 0.047f, 0.049f, 0.0f, 0.0f, 6, 4, c_jacket, c_trim);
        add_limb_seg(dv, el, cf, 0.048f, 0.047f, 7, c_jacket, c_jacket, 0, 0);
        add_smooth_tube(dv, cf, cf_lip, 0.050f, 0.051f, 8, 1, c_trim, c_jkt_hi, 1, 1);
        dv_tag_bone_range(dv, vs, b_fa, el, wr, 0u);

        /* Muscular natural-skin forearm + fitted wristwatch (left) + articulated 5-fingered hand (flags=4u natural!) */
        vs = dv->vcount;
        add_limb_seg(dv, cf, wr, 0.041f, 0.030f, 7, c_skin, c_skin_sh, 0, 1);
        if (side > 0) {
            float c_dial[3] = { 0.88f, 0.86f, 0.80f };
            add_smooth_tube(dv, w0, w1, 0.0345f, 0.0335f, 8, 1, c_watch, c_watch, 1, 1);
            add_oriented_box(dv, (float[3]){ wband[0] + 0.032f, wband[1] + 0.012f, wband[2] },
                             (float[3]){ 0.010f, 0.024f, 0.024f }, -0.35f, 0.0f, c_brass, 1.12f, 0.78f);
            add_oriented_box(dv, (float[3]){ wband[0] + 0.036f, wband[1] + 0.013f, wband[2] },
                             (float[3]){ 0.005f, 0.017f, 0.017f }, -0.35f, 0.0f, c_dial, 1.04f, 0.90f);
        }
        add_sculpted_hand(dv, wr,
                          (float[3]){ 0.14f, -sy * 0.05f, -0.99f },
                          (float[3]){ 0.15f, -sy * 0.98f,  0.00f },
                          (float[3]){ 0.98f,  sy * 0.15f,  0.10f },
                          1.00f, 0, 1, c_skin, c_skin_sh, c_skin);
        dv_tag_bone_range(dv, vs, b_fa, el, wr, 4u);
    }
}

/* Realistic 7.3-head clinic doctor / archivist (facing +X, grounded neutral skeleton).
 * Smooth shoulder slope, tailored open-collar trenchcoat with lapels over clinical tunic,
 * medical armband, cuffed sleeves, leather trauma satchel, sculpted face & bun. */
static void build_medic_mesh(DynVec *dv) {
    const float c_pant[3]    = { 0.19f, 0.21f, 0.24f };
    const float c_pant_hi[3] = { 0.26f, 0.28f, 0.32f };
    const float c_sole[3]    = { 0.11f, 0.11f, 0.12f };
    const float c_boot[3]    = { 0.21f, 0.18f, 0.16f };
    const float c_coat[3]    = { 0.60f, 0.62f, 0.64f };
    const float c_coat2[3]   = { 0.45f, 0.48f, 0.51f };
    const float c_tunic[3]   = { 0.22f, 0.25f, 0.29f };
    const float c_bag[3]     = { 0.28f, 0.21f, 0.16f };
    const float c_strap[3]   = { 0.20f, 0.16f, 0.13f };
    const float c_skin[3]    = { 0.77f, 0.64f, 0.55f };
    const float c_skin_sh[3] = { 0.62f, 0.50f, 0.42f };
    const float c_hair[3]    = { 0.19f, 0.16f, 0.16f };
    const float c_cross[3]   = { 0.94f, 0.95f, 0.96f };
    const float c_medred[3]  = { 0.78f, 0.22f, 0.22f };
    const float c_lens[3]    = { 0.36f, 0.88f, 0.96f };
    const float c_metal[3]   = { 0.32f, 0.35f, 0.39f };
    uint32_t vs;

    /* 1. Grounded 7.3-head trousers & laced field boots (visible through open coat front!) */
    for (int side = -1; side <= 1; side += 2) {
        add_realistic_leg(dv, side, (float)side * 0.116f, 0, 0, 0,
                          c_pant, c_pant_hi, c_coat2, c_strap, c_sole, c_boot);
    }

    /* 2. Dense anatomical fitted coat torso with smooth trapezius shoulder slope */
    vs = dv->vcount;
    {
        LoftRing body[10] = {
            { 0.725f, 0.000f, 0.098f, 0.158f, 0.84f, c_pant[0],  c_pant[1],  c_pant[2]  },
            { 0.790f, 0.002f, 0.104f, 0.164f, 0.82f, c_pant[0],  c_pant[1],  c_pant[2]  },
            { 0.855f, 0.004f, 0.104f, 0.162f, 0.82f, c_tunic[0], c_tunic[1], c_tunic[2] },
            { 0.905f, 0.006f, 0.102f, 0.154f, 0.82f, c_coat[0],  c_coat[1],  c_coat[2]  },
            { 0.980f, 0.009f, 0.108f, 0.164f, 0.80f, c_coat[0],  c_coat[1],  c_coat[2]  },
            { 1.075f, 0.013f, 0.118f, 0.176f, 0.78f, c_coat[0],  c_coat[1],  c_coat[2]  },
            { 1.185f, 0.016f, 0.124f, 0.186f, 0.76f, c_coat[0],  c_coat[1],  c_coat[2]  },
            { 1.258f, 0.012f, 0.116f, 0.184f, 0.78f, c_coat[0],  c_coat[1],  c_coat[2]  },
            { 1.318f, 0.008f, 0.096f, 0.148f, 0.84f, c_coat[0],  c_coat[1],  c_coat[2]  },
            { 1.380f, 0.005f, 0.070f, 0.084f, 0.90f, c_coat2[0], c_coat2[1], c_coat2[2] }
        };
        add_loft(dv, body, 10, 12, 1, 1);
    }
    dv_tag_bone_split_z(dv, vs, 0.890f, MK_BONE_PELVIS, 0.725f, MK_BONE_TORSO, 1.345f, 0u);

    /* Tailored turned coat collar + twin crisp lapels + front seam -> Rigid Upper Thorax */
    vs = dv->vcount;
    {
        LoftRing col[3] = {
            { 1.338f, -0.004f, 0.084f, 0.100f, 0.86f, c_coat2[0], c_coat2[1], c_coat2[2] },
            { 1.364f, -0.008f, 0.080f, 0.094f, 0.86f, c_coat[0],  c_coat[1],  c_coat[2]  },
            { 1.384f, -0.010f, 0.068f, 0.078f, 0.88f, c_coat2[0], c_coat2[1], c_coat2[2] }
        };
        add_loft(dv, col, 3, 10, 0, 1);
        add_oriented_box(dv, (float[3]){ 0.130f,  0.014f, 1.072f }, (float[3]){ 0.020f, 0.022f, 0.282f }, 0.0f, -0.06f, c_coat2, 1.06f, 0.76f);
        add_oriented_box(dv, (float[3]){ 0.122f,  0.050f, 1.270f }, (float[3]){ 0.018f, 0.042f, 0.118f }, -0.26f, -0.28f, c_coat, 1.10f, 0.76f);
        add_oriented_box(dv, (float[3]){ 0.122f, -0.050f, 1.270f }, (float[3]){ 0.018f, 0.042f, 0.118f },  0.26f, -0.28f, c_coat, 1.10f, 0.76f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_TORSO, 0.89f, 0.96f, 0u);

    /* Recessed clinical tunic neckline + crisp clinic ID badge -> Rigid Upper Thorax (natural!) */
    vs = dv->vcount;
    {
        add_oriented_box(dv, (float[3]){ 0.098f, 0.000f, 1.300f }, (float[3]){ 0.016f, 0.068f, 0.078f }, 0.0f, -0.46f, c_tunic, 1.04f, 0.80f);
        add_oriented_box(dv, (float[3]){ 0.134f, 0.072f, 1.195f }, (float[3]){ 0.014f, 0.044f, 0.028f }, -0.22f, -0.04f, c_cross, 1.04f, 0.90f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_TORSO, 0.89f, 0.96f, 4u);

    /* Open-front split field trenchcoat skirt (<0.89 -> Coat Hem cloth bone, open in front!) */
    vs = dv->vcount;
    {
        LoftRing skirt[4] = {
            { 0.360f, -0.014f, 0.185f, 0.220f, 0.78f, c_coat2[0], c_coat2[1], c_coat2[2] },
            { 0.540f, -0.008f, 0.160f, 0.198f, 0.80f, c_coat[0],  c_coat[1],  c_coat[2]  },
            { 0.720f, -0.002f, 0.135f, 0.178f, 0.80f, c_coat[0],  c_coat[1],  c_coat[2]  },
            { 0.900f,  0.004f, 0.110f, 0.160f, 0.82f, c_coat[0],  c_coat[1],  c_coat[2]  }
        };
        add_open_coat_loft(dv, skirt, 4, 10, 0.56f, 0.022f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_COAT_HEM, 0.900f, 0.360f, 2u);

    /* Contoured cinched leather waist belt + leather medical trauma satchel with white cross (flags=4u natural!) */
    vs = dv->vcount;
    {
        add_contoured_belt(dv, 0.895f, 0.042f, 0.004f, 0.110f, 0.164f, 0.82f, c_strap, c_metal, 1);
        add_oriented_box(dv, (float[3]){ -0.025f, -0.196f, 0.790f }, (float[3]){ 0.175f, 0.095f, 0.195f }, 0.10f, -0.04f, c_bag, 1.08f, 0.68f);
        add_oriented_box(dv, (float[3]){ -0.025f, -0.248f, 0.800f }, (float[3]){ 0.078f, 0.014f, 0.024f }, 0.10f, 0.0f, c_cross, 1.04f, 0.92f);
        add_oriented_box(dv, (float[3]){ -0.025f, -0.248f, 0.800f }, (float[3]){ 0.024f, 0.014f, 0.078f }, 0.10f, 0.0f, c_cross, 1.04f, 0.92f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_PELVIS, 0.70f, 0.92f, 4u);

    /* 3. Sculpted realistic head + swept hair & banded bun + sleek thin-frame single-eye diagnostic monocle */
    vs = dv->vcount;
    add_sculpted_head(dv, 1.375f, c_skin, c_skin_sh, c_hair, 2);
    /* Thin temple arm curving cleanly behind right ear + compact framed cyan lens right in front of right eye */
    add_oriented_box(dv, (float[3]){ 0.058f, -0.085f, 1.534f }, (float[3]){ 0.084f, 0.006f, 0.007f }, 0.06f, 0.0f, c_metal, 1.08f, 0.78f);
    add_oriented_box(dv, (float[3]){ 0.108f, -0.036f, 1.532f }, (float[3]){ 0.006f, 0.034f, 0.021f }, 0.22f, 0.0f, c_metal, 1.08f, 0.76f);
    add_oriented_box(dv, (float[3]){ 0.111f, -0.036f, 1.532f }, (float[3]){ 0.004f, 0.028f, 0.015f }, 0.22f, 0.0f, c_lens,  1.05f, 0.90f);
    dv_tag_bone_z(dv, vs, MK_BONE_HEAD, 1.37f, 1.52f, 4u);

    /* 4. Left arm (2-bone IK holding tablet with sculpted 5-finger hand + crimson armband) & right arm (cuffed sleeve + 5-finger hand) */
    {
        float l_sh[3] = { 0.012f,  0.172f, 1.258f }, l_el[3] = { 0.095f,  0.196f, 1.040f }, l_hd[3] = { 0.230f,  0.105f, 1.125f };
        float r_sh[3] = { 0.008f, -0.172f, 1.258f }, r_el[3] = { 0.002f, -0.198f, 1.015f }, r_hd[3] = { 0.042f, -0.186f, 0.795f };
        float l_bm[3], l_cf[3], r_cf[3], r_lip[3];
        vec3_lerp(l_sh, l_el, 0.45f, l_bm);
        vec3_lerp(l_el, l_hd, 0.84f, l_cf);
        vec3_lerp(r_el, r_hd, 0.68f, r_cf);
        vec3_lerp(r_el, r_hd, 0.74f, r_lip);

        vs = dv->vcount;
        add_ellipsoid(dv, l_sh[0], l_sh[1], l_sh[2], 0.058f, 0.054f, 0.054f, 0.0f, 0.0f, 7, 4, c_coat, c_coat);
        add_limb_seg(dv, l_sh, l_el, 0.049f, 0.042f, 7, c_coat, c_coat, 0, 0);
        dv_tag_bone_range(dv, vs, MK_BONE_L_UPPER_ARM, l_sh, l_el, 1u);

        /* Natural red/white medical armband on left bicep (flags=5u -> 2-bone IK + natural color) */
        vs = dv->vcount;
        add_oriented_box(dv, l_bm, (float[3]){ 0.098f, 0.098f, 0.056f }, 0.0f, 0.0f, c_medred, 1.08f, 0.76f);
        add_oriented_box(dv, (float[3]){ l_bm[0], l_bm[1] + 0.050f, l_bm[2] }, (float[3]){ 0.036f, 0.010f, 0.012f }, 0.0f, 0.0f, c_cross, 1.05f, 0.90f);
        add_oriented_box(dv, (float[3]){ l_bm[0], l_bm[1] + 0.050f, l_bm[2] }, (float[3]){ 0.012f, 0.010f, 0.036f }, 0.0f, 0.0f, c_cross, 1.05f, 0.90f);
        dv_tag_bone_range(dv, vs, MK_BONE_L_UPPER_ARM, l_sh, l_el, 5u);

        vs = dv->vcount;
        add_ellipsoid(dv, l_el[0], l_el[1], l_el[2], 0.043f, 0.041f, 0.043f, 0.0f, 0.0f, 6, 4, c_coat, c_coat);
        add_limb_seg(dv, l_el, l_cf, 0.040f, 0.034f, 7, c_coat, c_coat2, 0, 1);
        dv_tag_bone_range(dv, vs, MK_BONE_L_FOREARM, l_el, l_hd, 1u);

        /* Left sculpted 5-fingered bare hand cradling diagnostic tablet (flags=5u -> 2-bone IK + natural skin!) */
        vs = dv->vcount;
        add_limb_seg(dv, l_cf, l_hd, 0.028f, 0.025f, 6, c_skin, c_skin_sh, 0, 1);
        add_sculpted_hand(dv, l_hd,
                          (float[3]){ 0.86f, -0.18f, 0.48f },
                          (float[3]){ -0.45f, -0.12f, 0.88f },
                          (float[3]){ 0.14f,  0.98f, 0.10f },
                          0.92f, 1, 1, c_skin, c_skin_sh, c_skin);
        dv_tag_bone_range(dv, vs, MK_BONE_L_FOREARM, l_el, l_hd, 5u);

        vs = dv->vcount;
        add_oriented_box(dv, (float[3]){ 0.280f, 0.095f, 1.158f }, (float[3]){ 0.110f, 0.140f, 0.018f }, -0.22f, -0.52f, c_metal, 1.08f, 0.74f);
        add_oriented_box(dv, (float[3]){ 0.286f, 0.097f, 1.170f }, (float[3]){ 0.086f, 0.110f, 0.010f }, -0.22f, -0.52f, c_lens, 1.05f, 0.92f);
        dv_tag_bone_z(dv, vs, MK_BONE_WEAPON, 1.08f, 1.24f, 1u);

        vs = dv->vcount;
        add_ellipsoid(dv, r_sh[0], r_sh[1], r_sh[2], 0.058f, 0.054f, 0.054f, 0.0f, 0.0f, 7, 4, c_coat, c_coat);
        add_limb_seg(dv, r_sh, r_el, 0.049f, 0.042f, 7, c_coat, c_coat, 0, 0);
        dv_tag_bone_range(dv, vs, MK_BONE_R_UPPER_ARM, r_sh, r_el, 0u);

        vs = dv->vcount;
        add_ellipsoid(dv, r_el[0], r_el[1], r_el[2], 0.043f, 0.041f, 0.043f, 0.0f, 0.0f, 6, 4, c_coat, c_coat);
        add_limb_seg(dv, r_el, r_cf, 0.040f, 0.039f, 7, c_coat, c_coat, 0, 0);
        add_smooth_tube(dv, r_cf, r_lip, 0.042f, 0.043f, 8, 1, c_coat2, c_coat, 1, 1);
        dv_tag_bone_range(dv, vs, MK_BONE_R_FOREARM, r_el, r_hd, 0u);

        /* Right wrist + articulated 5-fingered bare hand */
        vs = dv->vcount;
        add_limb_seg(dv, r_cf, r_hd, 0.032f, 0.026f, 6, c_skin, c_skin_sh, 0, 1);
        add_sculpted_hand(dv, r_hd,
                          (float[3]){ 0.16f, 0.05f, -0.98f },
                          (float[3]){ 0.15f, 0.98f,  0.00f },
                          (float[3]){ 0.98f, -0.15f, 0.10f },
                          0.94f, 0, 1, c_skin, c_skin_sh, c_skin);
        dv_tag_bone_range(dv, vs, MK_BONE_R_FOREARM, r_el, r_hd, 4u);
    }
}

/* Realistic 7.3-head harbor smuggler / trader (facing +X, grounded neutral skeleton).
 * Waxed-canvas open-front duster + rain capelet, diagonal chest bandolier, pinched harbor hat,
 * strapped rucksack, cuffed leather wrist wraps, brass hip lantern & 5-fingered leather harbor gloves. */
static void build_trader_mesh(DynVec *dv) {
    const float c_pant[3]    = { 0.20f, 0.19f, 0.20f };
    const float c_pant_hi[3] = { 0.28f, 0.27f, 0.28f };
    const float c_sole[3]    = { 0.11f, 0.11f, 0.12f };
    const float c_boot[3]    = { 0.20f, 0.17f, 0.15f };
    const float c_coat[3]    = { 0.44f, 0.41f, 0.43f };
    const float c_coat2[3]   = { 0.30f, 0.28f, 0.30f };
    const float c_pack[3]    = { 0.48f, 0.42f, 0.34f };
    const float c_strap[3]   = { 0.24f, 0.19f, 0.15f };
    const float c_brass[3]   = { 0.72f, 0.58f, 0.30f };
    const float c_skin[3]    = { 0.72f, 0.59f, 0.50f };
    const float c_skin_sh[3] = { 0.57f, 0.46f, 0.38f };
    const float c_hair[3]    = { 0.24f, 0.20f, 0.18f };
    const float c_hat[3]     = { 0.24f, 0.21f, 0.20f };
    const float c_band[3]    = { 0.38f, 0.26f, 0.16f };
    const float c_glow[3]    = { 1.00f, 0.88f, 0.52f };
    uint32_t vs;

    /* 1. Sturdy grounded harbor boots & heavy trousers */
    for (int side = -1; side <= 1; side += 2) {
        add_realistic_leg(dv, side, (float)side * 0.116f, 0, 0, 0,
                          c_pant, c_pant_hi, c_coat2, c_strap, c_sole, c_boot);
    }

    /* 2. Heavy waxed duster torso with smooth storm-capelet shoulder slope */
    vs = dv->vcount;
    {
        LoftRing torso[9] = {
            { 0.725f, 0.000f, 0.112f, 0.174f, 0.82f, c_pant[0],  c_pant[1],  c_pant[2]  },
            { 0.790f, 0.002f, 0.122f, 0.186f, 0.80f, c_coat2[0], c_coat2[1], c_coat2[2] },
            { 0.860f, 0.004f, 0.128f, 0.194f, 0.78f, c_coat2[0], c_coat2[1], c_coat2[2] },
            { 0.920f, 0.007f, 0.134f, 0.198f, 0.76f, c_coat[0],  c_coat[1],  c_coat[2]  },
            { 1.005f, 0.010f, 0.144f, 0.208f, 0.74f, c_coat[0],  c_coat[1],  c_coat[2]  },
            { 1.135f, 0.014f, 0.156f, 0.224f, 0.72f, c_coat[0],  c_coat[1],  c_coat[2]  },
            { 1.255f, 0.012f, 0.162f, 0.232f, 0.74f, c_coat2[0], c_coat2[1], c_coat2[2] }, /* rain capelet edge */
            { 1.330f, 0.008f, 0.122f, 0.174f, 0.80f, c_coat[0],  c_coat[1],  c_coat[2]  },
            { 1.395f, 0.005f, 0.092f, 0.110f, 0.86f, c_coat2[0], c_coat2[1], c_coat2[2] }  /* turned storm collar */
        };
        add_loft(dv, torso, 9, 12, 1, 1);
    }
    dv_tag_bone_split_z(dv, vs, 0.890f, MK_BONE_PELVIS, 0.725f, MK_BONE_TORSO, 1.360f, 0u);

    /* Open-front split heavy harbor duster coat tails -> Coat Hem cloth bone */
    vs = dv->vcount;
    {
        LoftRing skirt[4] = {
            { 0.300f, -0.012f, 0.215f, 0.245f, 0.74f, c_coat2[0], c_coat2[1], c_coat2[2] },
            { 0.500f, -0.006f, 0.185f, 0.222f, 0.76f, c_coat[0],  c_coat[1],  c_coat[2]  },
            { 0.700f,  0.000f, 0.158f, 0.205f, 0.78f, c_coat[0],  c_coat[1],  c_coat[2]  },
            { 0.900f,  0.005f, 0.136f, 0.194f, 0.78f, c_coat2[0], c_coat2[1], c_coat2[2] }
        };
        add_open_coat_loft(dv, skirt, 4, 10, 0.50f, 0.025f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_COAT_HEM, 0.900f, 0.300f, 2u);

    /* Strapped canvas smuggler rucksack + smooth contoured diagonal chest bandolier + brass loops -> Rigid Upper Thorax */
    vs = dv->vcount;
    {
        float pk[3] = { -0.215f, 0.0f, 1.135f }, ps[3] = { 0.165f, 0.275f, 0.365f };
        float b0[3] = { 0.138f,  0.125f, 1.290f }, bm[3] = { 0.172f, 0.000f, 1.115f }, b1[3] = { 0.145f, -0.145f, 0.920f };
        add_oriented_box(dv, pk, ps, 0.0f, -0.05f, c_pack, 1.08f, 0.68f);
        add_smooth_tube(dv, (float[3]){ -0.225f, -0.165f, 1.350f }, (float[3]){ -0.225f, 0.165f, 1.350f },
                        0.062f, 0.062f, 8, 1, c_strap, c_pack, 1, 1);
        add_limb_seg(dv, b0, bm, 0.022f, 0.022f, 6, c_strap, c_strap, 1, 0);
        add_limb_seg(dv, bm, b1, 0.022f, 0.022f, 6, c_strap, c_strap, 0, 1);
        add_oriented_box(dv, (float[3]){ 0.184f, 0.000f, 1.115f }, (float[3]){ 0.016f, 0.044f, 0.044f }, 0.0f, 0.0f, c_brass, 1.14f, 0.78f);
        /* Brass cartridge / spice vial loops along upper bandolier */
        add_oriented_box(dv, (float[3]){ 0.170f, 0.058f, 1.198f }, (float[3]){ 0.016f, 0.014f, 0.036f }, -0.22f, 0.0f, c_brass, 1.12f, 0.76f);
        add_oriented_box(dv, (float[3]){ 0.162f, 0.088f, 1.242f }, (float[3]){ 0.016f, 0.014f, 0.036f }, -0.28f, 0.0f, c_brass, 1.12f, 0.76f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_TORSO, 0.89f, 0.96f, 4u);

    /* Contoured leather waist belt + warm brass cage lantern at left hip -> Pelvis (natural) */
    vs = dv->vcount;
    {
        add_contoured_belt(dv, 0.885f, 0.048f, 0.005f, 0.136f, 0.200f, 0.78f, c_strap, c_brass, 1);
        add_smooth_tube(dv, (float[3]){ 0.120f, 0.210f, 0.765f }, (float[3]){ 0.120f, 0.210f, 0.885f }, 0.044f, 0.040f, 7, 1, c_glow, c_glow, 1, 1);
        add_oriented_box(dv, (float[3]){ 0.120f, 0.210f, 0.892f }, (float[3]){ 0.092f, 0.092f, 0.020f }, 0.0f, 0.0f, c_strap, 1.08f, 0.70f);
        add_oriented_box(dv, (float[3]){ 0.120f, 0.210f, 0.758f }, (float[3]){ 0.092f, 0.092f, 0.020f }, 0.0f, 0.0f, c_strap, 1.08f, 0.70f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_PELVIS, 0.74f, 0.92f, 4u);

    /* 3. Weathered bearded head + pinched-crown waxed harbor hat with leather hatband & brass buckle (natural!) */
    vs = dv->vcount;
    add_sculpted_head(dv, 1.380f, c_skin, c_skin_sh, c_hair, 3);
    {
        LoftRing brim[2] = {
            { 1.592f, 0.012f, 0.235f, 0.218f, 0.88f, c_hat[0], c_hat[1], c_hat[2] },
            { 1.612f, 0.010f, 0.215f, 0.200f, 0.88f, c_hat[0], c_hat[1], c_hat[2] }
        };
        LoftRing crown[3] = {
            { 1.610f, 0.008f, 0.122f, 0.108f, 0.84f, c_band[0], c_band[1], c_band[2] },
            { 1.640f, 0.006f, 0.118f, 0.104f, 0.82f, c_hat[0],  c_hat[1],  c_hat[2]  },
            { 1.702f, 0.004f, 0.094f, 0.072f, 0.76f, c_coat[0], c_coat[1], c_coat[2] }
        };
        add_loft(dv, brim, 2, 12, 1, 1);
        add_loft(dv, crown, 3, 12, 0, 1);
        add_oriented_box(dv, (float[3]){ 0.045f, 0.106f, 1.622f }, (float[3]){ 0.022f, 0.012f, 0.022f }, -0.35f, 0.0f, c_brass, 1.12f, 0.78f);
    }
    dv_tag_bone_z(dv, vs, MK_BONE_HEAD, 1.38f, 1.56f, 4u);

    /* 4. Heavy waxed-canvas coat sleeves with cuffed leather wrist wraps + 5-fingered gloved harbor hands */
    for (int side = -1; side <= 1; side += 2) {
        float sy = (float)side;
        float sh[3] = { 0.016f, sy * 0.206f, 1.258f };
        float el[3] = { 0.018f, sy * 0.232f, 1.015f };
        float wr[3] = { 0.064f, sy * 0.206f, 0.805f };
        float cf[3];
        uint8_t b_ua = (side > 0) ? MK_BONE_L_UPPER_ARM : MK_BONE_R_UPPER_ARM;
        uint8_t b_fa = (side > 0) ? MK_BONE_L_FOREARM   : MK_BONE_R_FOREARM;
        vec3_lerp(el, wr, 0.76f, cf);

        vs = dv->vcount;
        add_ellipsoid(dv, sh[0], sh[1], sh[2], 0.072f, 0.066f, 0.066f, 0.0f, 0.0f, 7, 4, c_coat, c_coat2);
        add_limb_seg(dv, sh, el, 0.061f, 0.053f, 7, c_coat, c_coat, 0, 0);
        dv_tag_bone_range(dv, vs, b_ua, sh, el, 0u);

        vs = dv->vcount;
        add_ellipsoid(dv, el[0], el[1], el[2], 0.054f, 0.052f, 0.054f, 0.0f, 0.0f, 6, 4, c_coat, c_coat);
        add_limb_seg(dv, el, cf, 0.051f, 0.044f, 7, c_coat, c_coat2, 0, 0);
        dv_tag_bone_range(dv, vs, b_fa, el, wr, 0u);

        vs = dv->vcount;
        add_smooth_tube(dv, cf, wr, 0.047f, 0.040f, 8, 1, c_strap, c_boot, 1, 1);
        add_sculpted_hand(dv, wr,
                          (float[3]){ 0.20f, -sy * 0.07f, -0.97f },
                          (float[3]){ 0.15f, -sy * 0.98f,  0.00f },
                          (float[3]){ 0.97f,  sy * 0.15f,  0.16f },
                          1.05f, 0, 0, c_boot, c_sole, c_strap);
        dv_tag_bone_range(dv, vs, b_fa, el, wr, 4u);
    }
}

/* 16: Industrial harbor streetlamp / cage worklight (height 2.55, overhanging hood facing +X). */
static void build_lamp_post_mesh(DynVec *dv) {
    const float c_iron[3]  = { 0.22f, 0.24f, 0.27f };
    const float c_steel[3] = { 0.38f, 0.41f, 0.46f };
    const float c_dark[3]  = { 0.14f, 0.15f, 0.18f };
    const float c_glow[3]  = { 1.00f, 0.96f, 0.84f };
    add_bevel_plinth(dv, 0.0f, 0.0f, 0.0f, 0.22f, 0.24f, 0.16f, 10, c_dark, c_iron);
    add_smooth_tube(dv, (float[3]){ 0.0f, 0.0f, 0.20f }, (float[3]){ 0.0f, 0.0f, 2.38f },
                    0.065f, 0.048f, 8, 2, c_iron, c_steel, 1, 1);
    /* Angled gooseneck arm + support strut */
    add_smooth_tube(dv, (float[3]){ 0.0f, 0.0f, 2.34f }, (float[3]){ 0.46f, 0.0f, 2.50f },
                    0.044f, 0.034f, 8, 1, c_steel, c_steel, 1, 1);
    add_smooth_tube(dv, (float[3]){ 0.0f, 0.0f, 2.02f }, (float[3]){ 0.30f, 0.0f, 2.42f },
                    0.022f, 0.020f, 6, 1, c_dark, c_iron, 1, 1);
    /* Hood shade + glowing lantern bulb */
    add_bevel_plinth(dv, 0.46f, 0.0f, 2.38f, 2.52f, 0.24f, 0.14f, 12, c_iron, c_steel);
    add_ellipsoid(dv, 0.46f, 0.0f, 2.31f, 0.115f, 0.115f, 0.115f, 0.0f, 0.0f, 10, 6, c_glow, c_glow);
}

/* 17: Weathered cargo crate stack + canvas tarp bundle (footprint ~0.85). */
static void build_crate_stack_mesh(DynVec *dv) {
    const float c_wood[3]  = { 0.56f, 0.50f, 0.42f };
    const float c_wood2[3] = { 0.38f, 0.33f, 0.27f };
    const float c_strap[3] = { 0.20f, 0.22f, 0.25f };
    const float c_tarp[3]  = { 0.46f, 0.50f, 0.44f };
    /* Bottom heavy pallet crate */
    add_box_ao(dv, -0.06f, 0.04f, 0.0f, 0.68f, 0.56f, 0.48f, c_wood[0], c_wood[1], c_wood[2], 1.12f, 0.64f, 0.60f);
    add_box(dv, -0.06f, 0.04f, 0.20f, 0.72f, 0.59f, 0.07f, c_strap[0], c_strap[1], c_strap[2], 1.0f, 0.8f);
    /* Secondary offset crate */
    add_oriented_box(dv, (float[3]){ 0.24f, -0.22f, 0.19f }, (float[3]){ 0.38f, 0.34f, 0.38f },
                     0.38f, 0.0f, c_wood2, 1.10f, 0.65f);
    /* Top canvas supply bundle */
    add_oriented_box(dv, (float[3]){ -0.10f, 0.05f, 0.62f }, (float[3]){ 0.46f, 0.38f, 0.28f },
                     -0.22f, 0.0f, c_tarp, 1.12f, 0.68f);
    add_ellipsoid(dv, 0.12f, 0.14f, 0.56f, 0.18f, 0.11f, 0.11f, 0.0f, 0.15f, 8, 5, c_tarp, c_wood);
}

/* 18: Industrial riveted steam boiler / vertical pipe manifold with valve wheel. */
static void build_pipe_arch_mesh(DynVec *dv) {
    const float c_rust[3]  = { 0.50f, 0.40f, 0.35f };
    const float c_iron[3]  = { 0.30f, 0.32f, 0.36f };
    const float c_dark[3]  = { 0.16f, 0.17f, 0.20f };
    const float c_brass[3] = { 0.72f, 0.62f, 0.34f };
    const float c_glow[3]  = { 0.94f, 0.98f, 0.96f };
    /* Base manifold slab */
    add_bevel_plinth(dv, 0.0f, 0.0f, 0.0f, 0.14f, 0.44f, 0.40f, 12, c_dark, c_iron);
    /* Twin vertical risers + flanged rings */
    add_smooth_tube(dv, (float[3]){ -0.16f, 0.0f, 0.12f }, (float[3]){ -0.16f, 0.0f, 1.65f },
                    0.135f, 0.130f, 10, 3, c_rust, c_iron, 1, 1);
    add_smooth_tube(dv, (float[3]){  0.18f, 0.0f, 0.12f }, (float[3]){  0.18f, 0.0f, 1.38f },
                    0.095f, 0.092f, 10, 2, c_iron, c_rust, 1, 1);
    /* Cross-header pipe */
    add_smooth_tube(dv, (float[3]){ -0.18f, 0.0f, 1.34f }, (float[3]){  0.22f, 0.0f, 1.34f },
                    0.088f, 0.088f, 8, 1, c_iron, c_iron, 1, 1);
    /* Flanges + brass valve wheel + pressure gauge */
    add_bevel_plinth(dv, -0.16f, 0.0f, 0.76f, 0.85f, 0.175f, 0.175f, 10, c_dark, c_iron);
    add_smooth_tube(dv, (float[3]){ 0.18f, 0.08f, 0.88f }, (float[3]){ 0.18f, 0.24f, 0.88f },
                    0.028f, 0.026f, 6, 1, c_iron, c_brass, 1, 1);
    add_ellipsoid(dv, 0.18f, 0.25f, 0.88f, 0.11f, 0.03f, 0.11f, 0.0f, 0.0f, 10, 5, c_brass, c_brass);
    add_ellipsoid(dv, -0.16f, 0.145f, 1.12f, 0.065f, 0.025f, 0.065f, 0.0f, 0.0f, 8, 4, c_glow, c_glow);
}

/* 19: Stacked curved tactical sandbag / rubble barricade (aligned along Y, facing +X). */
static void build_sandbags_mesh(DynVec *dv) {
    const float c_bag0[3] = { 0.56f, 0.52f, 0.44f };
    const float c_bag1[3] = { 0.44f, 0.41f, 0.35f };
    const float c_bag2[3] = { 0.62f, 0.58f, 0.50f };
    for (int row = 0; row < 3; ++row) {
        int cnt = (row == 2) ? 3 : 4;
        float rz = 0.12f + (float)row * 0.20f;
        for (int k = 0; k < cnt; ++k) {
            float t = ((float)k + 0.5f) / (float)cnt - 0.5f;
            float by = t * 0.92f;
            float bx = -fabsf(t) * 0.24f + ((row == 1) ? 0.04f : 0.0f);
            const float *c0 = ((k + row) & 1) ? c_bag0 : c_bag1;
            const float *c1 = ((k + row) & 1) ? c_bag2 : c_bag0;
            add_ellipsoid(dv, bx, by, rz, 0.17f, 0.165f, 0.115f, 0.0f, 0.0f, 7, 4, c0, c1);
        }
    }
}

/* 20: Angled CRT / hologram data terminal console (screen faces +X). */
static void build_console_mesh(DynVec *dv) {
    const float c_body[3]  = { 0.28f, 0.32f, 0.38f };
    const float c_dark[3]  = { 0.14f, 0.16f, 0.20f };
    const float c_trim[3]  = { 0.48f, 0.52f, 0.58f };
    const float c_glow[3]  = { 0.86f, 0.98f, 1.00f };
    add_box_ao(dv, 0.0f, 0.0f, 0.0f, 0.54f, 0.68f, 0.72f, c_body[0], c_body[1], c_body[2], 1.12f, 0.62f, 0.58f);
    /* Sloped keyboard shelf */
    add_oriented_box(dv, (float[3]){ 0.20f, 0.0f, 0.74f }, (float[3]){ 0.32f, 0.62f, 0.10f },
                     0.0f, 0.38f, c_trim, 1.08f, 0.72f);
    /* Upper CRT monitor hood + bright recessed screen */
    add_oriented_box(dv, (float[3]){ -0.05f, 0.0f, 1.08f }, (float[3]){ 0.38f, 0.62f, 0.46f },
                     0.0f, -0.22f, c_dark, 1.10f, 0.68f);
    add_oriented_box(dv, (float[3]){  0.14f, 0.0f, 1.08f }, (float[3]){ 0.04f, 0.50f, 0.32f },
                     0.0f, -0.22f, c_glow, 1.05f, 0.96f);
}

/* 21: Sculpted harbor extraction hover-skiff hull (Kestrel-9, facing +X, ~3.4m x 2.0m). */
static void build_skiff_mesh(DynVec *dv) {
    const float c_hull[3]  = { 0.52f, 0.56f, 0.60f };
    const float c_hull2[3] = { 0.34f, 0.38f, 0.42f };
    const float c_dark[3]  = { 0.16f, 0.18f, 0.22f };
    const float c_trim[3]  = { 0.70f, 0.68f, 0.56f };
    const float c_glass[3] = { 0.80f, 0.96f, 1.00f };
    const float c_glow[3]  = { 0.86f, 1.00f, 0.88f };
    /* Landing skids */
    for (int s = -1; s <= 1; s += 2) {
        float sy = (float)s * 0.78f;
        add_oriented_box(dv, (float[3]){ 0.0f, sy, 0.08f }, (float[3]){ 2.35f, 0.14f, 0.12f }, 0.0f, 0.0f, c_dark, 1.08f, 0.70f);
        add_capsule_seg(dv, (float[3]){ -0.75f, sy, 0.12f }, (float[3]){ -0.60f, (float)s * 0.58f, 0.52f }, 0.055f, 0.055f, 6, c_hull2, c_dark);
        add_capsule_seg(dv, (float[3]){  0.75f, sy, 0.12f }, (float[3]){  0.60f, (float)s * 0.58f, 0.52f }, 0.055f, 0.055f, 6, c_hull2, c_dark);
    }
    /* Main armored fuselage + tapered nose + boarding ramp */
    add_oriented_box(dv, (float[3]){ 0.0f, 0.0f, 0.78f }, (float[3]){ 2.55f, 1.38f, 0.74f }, 0.0f, 0.0f, c_hull, 1.15f, 0.62f);
    add_oriented_box(dv, (float[3]){ 1.55f, 0.0f, 0.70f }, (float[3]){ 0.90f, 1.06f, 0.54f }, 0.0f, 0.14f, c_hull2, 1.12f, 0.64f);
    add_oriented_box(dv, (float[3]){ 0.0f, 0.0f, 1.24f }, (float[3]){ 1.75f, 1.08f, 0.26f }, 0.0f, 0.0f, c_trim, 1.10f, 0.72f);
    /* Rear lowered boarding ramp */
    add_oriented_box(dv, (float[3]){ -1.62f, 0.0f, 0.34f }, (float[3]){ 0.95f, 0.96f, 0.12f }, 0.0f, 0.42f, c_hull2, 1.08f, 0.70f);
    /* Glowing forward canopy */
    add_oriented_box(dv, (float[3]){ 1.26f, 0.0f, 1.08f }, (float[3]){ 0.78f, 0.88f, 0.36f }, 0.0f, 0.36f, c_glass, 1.05f, 0.92f);
    /* Twin wing-mounted VTOL turbine nacelles + glowing exhaust rings */
    for (int s = -1; s <= 1; s += 2) {
        float sy = (float)s * 1.10f;
        add_oriented_box(dv, (float[3]){ -0.18f, (float)s * 0.82f, 0.88f }, (float[3]){ 0.72f, 0.56f, 0.16f }, 0.0f, 0.0f, c_hull2, 1.10f, 0.68f);
        add_smooth_tube(dv, (float[3]){ -0.82f, sy, 0.92f }, (float[3]){ 0.52f, sy, 0.92f },
                        0.28f, 0.24f, 10, 1, c_dark, c_hull, 1, 1);
        add_ellipsoid(dv, -0.84f, sy, 0.92f, 0.12f, 0.22f, 0.22f, 0.0f, 0.0f, 8, 4, c_glow, c_glow);
        add_ellipsoid(dv,  0.54f, sy, 0.92f, 0.08f, 0.16f, 0.16f, 0.0f, 0.0f, 7, 4, c_glow, c_glow);
    }
}

/* Bake subtle per-vertex anatomical crevice AO into unused aJoint.z [0..255] at init
 * (zero runtime CPU or VBO cost!) and tag true glowing optics/visors/screens with bit 3 (8u). */
static void bake_humanoid_crevice_ao(DynVec *dv, uint32_t v0, uint32_t v1) {
    for (uint32_t i = v0; i < v1; ++i) {
        const MeshVert *v = &dv->verts[i];
        uint8_t bone = dv->joints[i * 4u + 0u];
        uint8_t flg  = dv->joints[i * 4u + 3u];
        float ay = fabsf(v->py);
        float ao = 1.0f;

        /* 1. Under chin / jaw / neck crease */
        if (bone == 3u && v->pz < 1.485f) {
            float t = (1.485f - v->pz) / 0.125f;
            if (t > 1.0f) t = 1.0f;
            if (v->nz < 0.25f) ao *= (1.0f - 0.30f * t);
            else ao *= (1.0f - 0.14f * t);
        }
        /* 2. Armpit / inner upper-arm & ribcage recess */
        if ((bone == 2u || bone == 10u || bone == 12u) &&
            v->pz > 1.04f && v->pz < 1.29f && ay > 0.12f && ay < 0.25f) {
            float d_z = 1.0f - fabsf(v->pz - 1.18f) * (1.0f / 0.14f);
            if (d_z > 0.0f && v->nz < 0.30f) ao *= (1.0f - 0.24f * d_z);
        }
        /* 3. Waist / belt tuck crease */
        if ((bone == 1u || bone == 2u || bone == 15u) && v->pz > 0.81f && v->pz < 0.94f) {
            float d_w = 1.0f - fabsf(v->pz - 0.875f) * (1.0f / 0.068f);
            if (d_w > 0.0f) ao *= (1.0f - 0.18f * d_w);
        }
        /* 4. Inner thighs / pelvic underside */
        if ((bone == 1u || bone == 4u || bone == 7u) && ay < 0.115f && v->pz > 0.54f && v->pz < 0.85f) {
            float t = (1.0f - ay / 0.115f);
            ao *= (1.0f - 0.28f * t);
        }
        /* 5. Downward-facing undersides & ground boot arch */
        if (v->nz < -0.20f) {
            float d = (-v->nz - 0.20f) * (1.0f / 0.80f);
            ao *= (1.0f - 0.20f * d);
        }
        if (v->pz < 0.11f) {
            float t = (0.11f - v->pz) / 0.11f;
            ao *= (1.0f - 0.22f * t);
        }
        if (ao < 0.20f) ao = 0.20f;
        if (ao > 1.00f) ao = 1.00f;
        dv->joints[i * 4u + 2u] = (uint8_t)(ao * 255.0f + 0.5f);

        /* Tag bright emissive tech lenses/visors/wrist-GPS/med-tablets (bit 3 = 8u) */
        if ((flg & 4u) && v->b > 0.72f && (v->b - v->r > 0.16f || (v->r > 0.78f && v->g > 0.90f))) {
            dv->joints[i * 4u + 3u] = (uint8_t)(flg | 8u);
        }
    }
}

static void bake_creature_crevice_ao(DynVec *dv, uint32_t v0, uint32_t v1) {
    for (uint32_t i = v0; i < v1; ++i) {
        const MeshVert *v = &dv->verts[i];
        float ao = 1.0f;
        if (v->nz < -0.15f) ao *= (1.0f - 0.30f * ((-v->nz - 0.15f) / 0.85f));
        if (v->pz < 0.18f) ao *= (1.0f - 0.26f * ((0.18f - v->pz) / 0.18f));
        if (ao < 0.25f) ao = 0.25f;
        dv->joints[i * 4u + 2u] = (uint8_t)(ao * 255.0f + 0.5f);
        /* Tag glowing alien eyes/sacs (saturated neon bright vertices) */
        {
            float mx = fmaxf(v->r, fmaxf(v->g, v->b));
            float mn = fminf(v->r, fminf(v->g, v->b));
            if (mx > 0.82f && (mx - mn) > 0.28f) {
                dv->joints[i * 4u + 3u] |= 8u;
            }
        }
    }
}

/* Complete Beacon Buddy species meshes. All face +X and use baked vertex colors. */
static const float BUDDY_WHITE[3] = { 0.96f, 0.98f, 1.00f };
static const float BUDDY_DARK[3] = { 0.055f, 0.070f, 0.105f };
static const float BUDDY_CREAM[3] = { 1.00f, 0.88f, 0.66f };

static void buddy_ell(DynVec *dv, const float c[3], const float r[3],
                      float pitch, float roll, const float c0[3], const float c1[3]) {
    add_ellipsoid(dv, c[0], c[1], c[2], r[0], r[1], r[2], pitch, roll, 10, 6, c0, c1);
}

static void buddy_tube(DynVec *dv, const float a[3], const float b[3],
                       float r0, float r1, const float c0[3], const float c1[3]) {
    add_smooth_tube(dv, a, b, r0, r1, 8, 2, c0, c1, 0, 0);
}

static void buddy_limb(DynVec *dv, const float a[3], const float b[3],
                       float r0, float r1, const float c0[3], const float c1[3]) {
    add_limb_seg(dv, a, b, r0, r1, 8, c0, c1, 1, 1);
}

static void buddy_cone(DynVec *dv, const float a[3], const float b[3],
                       float radius, const float c0[3], const float c1[3]) {
    add_smooth_tube(dv, a, b, radius, 0.003f, 8, 1, c0, c1, 1, 1);
}

static void buddy_eye(DynVec *dv, float x, float y, float z, float s) {
    buddy_ell(dv, (float[3]){x, y, z}, (float[3]){0.055f*s, 0.045f*s, 0.065f*s},
              0.0f, 0.0f, BUDDY_WHITE, BUDDY_WHITE);
    buddy_ell(dv, (float[3]){x + 0.035f*s, y, z + 0.004f*s},
              (float[3]){0.026f*s, 0.024f*s, 0.036f*s}, 0.0f, 0.0f, BUDDY_DARK, BUDDY_DARK);
    buddy_ell(dv, (float[3]){x + 0.052f*s, y - 0.012f*s, z + 0.026f*s},
              (float[3]){0.010f*s, 0.010f*s, 0.010f*s}, 0.0f, 0.0f, BUDDY_WHITE, BUDDY_WHITE);
}

static void buddy_face(DynVec *dv, float x, float y, float z, float spacing, float s) {
    for (int side = -1; side <= 1; side += 2) {
        buddy_eye(dv, x, y + side * spacing, z, s);
        add_oriented_box(dv, (float[3]){x - 0.012f*s, y + side * spacing, z + 0.090f*s},
                         (float[3]){0.050f*s, 0.075f*s, 0.016f*s},
                         side * 0.18f, 0.0f, BUDDY_DARK, 1.0f, 0.85f);
    }
    for (int k = -1; k <= 1; ++k) {
        buddy_ell(dv, (float[3]){x + 0.008f*s, y + k * 0.042f*s, z - (0.10f + (k == 0 ? 0.018f : 0.0f))*s},
                  (float[3]){0.014f*s, 0.020f*s, 0.012f*s}, 0.0f, 0.0f, BUDDY_DARK, BUDDY_DARK);
    }
}

static void build_buddy_leaflet_mesh(DynVec *dv) {
    const float green[3] = {0.28f, 0.72f, 0.30f}, dark[3] = {0.10f, 0.40f, 0.16f};
    const float light[3] = {0.55f, 0.90f, 0.38f};
    buddy_ell(dv, (float[3]){0,0,0.48f}, (float[3]){0.36f,0.30f,0.40f}, 0,0, dark,green);
    buddy_ell(dv, (float[3]){0.27f,0,0.43f}, (float[3]){0.16f,0.21f,0.25f}, 0,0, BUDDY_CREAM,BUDDY_CREAM);
    buddy_tube(dv, (float[3]){0.12f,0,0.68f}, (float[3]){0.22f,0,0.82f}, 0.17f,0.16f, green,green);
    buddy_ell(dv, (float[3]){0.28f,0,0.88f}, (float[3]){0.29f,0.26f,0.25f}, 0,0, green,light);
    buddy_ell(dv, (float[3]){0.50f,0,0.83f}, (float[3]){0.17f,0.19f,0.12f}, 0,0, light,BUDDY_CREAM);
    buddy_face(dv, 0.53f, 0, 0.94f, 0.12f, 0.85f);
    for (int s = -1; s <= 1; s += 2) {
        buddy_limb(dv, (float[3]){0.02f,s*0.25f,0.58f}, (float[3]){0.24f,s*0.36f,0.40f}, 0.065f,0.055f, green,light);
        buddy_ell(dv, (float[3]){0.26f,s*0.37f,0.37f}, (float[3]){0.07f,0.06f,0.06f}, 0,0, light,light);
        buddy_limb(dv, (float[3]){-0.12f,s*0.17f,0.26f}, (float[3]){-0.10f,s*0.19f,0.06f}, 0.09f,0.075f, dark,green);
        buddy_ell(dv, (float[3]){0.01f,s*0.19f,0.055f}, (float[3]){0.15f,0.11f,0.07f}, 0,0, dark,dark);
        buddy_ell(dv, (float[3]){-0.02f,s*0.13f,1.34f}, (float[3]){0.20f,0.065f,0.045f}, -s*0.45f,s*0.25f, green,light);
    }
    buddy_cone(dv, (float[3]){-0.30f,0,0.48f}, (float[3]){-0.55f,0,0.68f}, 0.10f, green,light);
    buddy_tube(dv, (float[3]){0.18f,0,1.08f}, (float[3]){0.12f,0,1.36f}, 0.035f,0.028f, dark,dark);
}

static void build_buddy_emberpup_mesh(DynVec *dv) {
    const float orange[3] = {0.95f,0.32f,0.08f}, light[3] = {1.0f,0.65f,0.18f};
    const float dark[3] = {0.20f,0.12f,0.10f};
    buddy_ell(dv, (float[3]){0,0,0.50f}, (float[3]){0.40f,0.25f,0.27f}, 0,0, orange,light);
    buddy_ell(dv, (float[3]){0.24f,0,0.55f}, (float[3]){0.25f,0.23f,0.29f}, 0,0, orange,light);
    buddy_tube(dv, (float[3]){0.28f,0,0.68f}, (float[3]){0.40f,0,0.80f}, 0.18f,0.16f, orange,light);
    buddy_ell(dv, (float[3]){0.46f,0,0.86f}, (float[3]){0.26f,0.23f,0.24f}, 0,0, orange,light);
    buddy_ell(dv, (float[3]){0.66f,0,0.79f}, (float[3]){0.18f,0.16f,0.11f}, 0,0, BUDDY_CREAM,BUDDY_CREAM);
    buddy_ell(dv, (float[3]){0.80f,0,0.82f}, (float[3]){0.055f,0.07f,0.045f}, 0,0, dark,dark);
    buddy_face(dv, 0.60f, 0, 0.93f, 0.11f, 0.85f);
    for (int s = -1; s <= 1; s += 2) {
        buddy_ell(dv, (float[3]){0.36f,s*0.20f,1.04f}, (float[3]){0.11f,0.07f,0.20f}, -0.25f,s*0.35f, orange,dark);
        buddy_ell(dv, (float[3]){0.38f,s*0.20f,1.04f}, (float[3]){0.065f,0.035f,0.13f}, -0.25f,s*0.35f, light,light);
        for (int x = -1; x <= 1; x += 2) {
            float xx = x * 0.24f;
            buddy_limb(dv, (float[3]){xx,s*0.17f,0.34f}, (float[3]){xx+0.03f,s*0.18f,0.07f}, 0.075f,0.06f, orange,light);
            buddy_ell(dv, (float[3]){xx+0.09f,s*0.18f,0.055f}, (float[3]){0.13f,0.09f,0.06f}, 0,0, BUDDY_CREAM,BUDDY_CREAM);
        }
        buddy_cone(dv, (float[3]){-0.50f,s*0.07f,1.00f}, (float[3]){-0.46f,s*0.09f,1.18f}, 0.055f, light,orange);
    }
    buddy_tube(dv, (float[3]){-0.36f,0,0.55f}, (float[3]){-0.58f,0,0.72f}, 0.07f,0.06f, orange,light);
    buddy_tube(dv, (float[3]){-0.58f,0,0.72f}, (float[3]){-0.50f,0,0.94f}, 0.06f,0.045f, light,light);
    buddy_cone(dv, (float[3]){-0.50f,0,0.94f}, (float[3]){-0.48f,0,1.22f}, 0.10f, light,orange);
}

static void build_buddy_bubbles_mesh(DynVec *dv) {
    const float blue[3] = {0.12f,0.55f,0.85f}, light[3] = {0.35f,0.85f,1.0f};
    const float pink[3] = {0.95f,0.45f,0.65f};
    buddy_ell(dv, (float[3]){0,0,0.43f}, (float[3]){0.34f,0.29f,0.32f}, 0,0, blue,light);
    buddy_ell(dv, (float[3]){0.22f,0,0.80f}, (float[3]){0.31f,0.28f,0.25f}, 0,0, blue,light);
    buddy_ell(dv, (float[3]){0.38f,0,0.40f}, (float[3]){0.14f,0.20f,0.20f}, 0,0, BUDDY_CREAM,BUDDY_CREAM);
    buddy_face(dv, 0.46f, 0, 0.86f, 0.12f, 0.85f);
    for (int s = -1; s <= 1; s += 2) {
        for (int k = 0; k < 3; ++k) {
            float a[3] = {0.12f,s*0.24f,0.88f-k*0.10f};
            float b[3] = {0.02f,s*(0.42f+0.03f*k),0.98f-k*0.08f};
            buddy_tube(dv, a, b, 0.025f,0.020f, pink,light);
            buddy_ell(dv, b, (float[3]){0.045f,0.045f,0.045f}, 0,0, pink,light);
        }
        for (int x = -1; x <= 1; x += 2) {
            float xx = x * 0.18f;
            buddy_limb(dv, (float[3]){xx,s*0.20f,0.24f}, (float[3]){xx,s*0.22f,0.06f}, 0.065f,0.05f, blue,light);
            buddy_ell(dv, (float[3]){xx+0.05f,s*0.22f,0.05f}, (float[3]){0.11f,0.08f,0.05f}, 0,0, light,light);
        }
    }
    buddy_ell(dv, (float[3]){-0.40f,0,0.40f}, (float[3]){0.28f,0.07f,0.18f}, 0.35f,0, blue,light);
    buddy_ell(dv, (float[3]){-0.46f,0,0.62f}, (float[3]){0.18f,0.04f,0.14f}, -0.20f,0, pink,light);
    for (int k = 0; k < 3; ++k) {
        float x = -0.20f + k * 0.18f;
        buddy_cone(dv, (float[3]){x,0,0.66f}, (float[3]){x-0.04f,0,0.92f}, 0.07f, blue,light);
    }
    buddy_cone(dv, (float[3]){0.18f,0,1.02f}, (float[3]){0.12f,0,1.28f}, 0.08f, light,pink);
}

static void build_buddy_ziggy_mesh(DynVec *dv) {
    const float yellow[3] = {0.98f,0.82f,0.12f}, orange[3] = {0.95f,0.45f,0.08f};
    const float dark[3] = {0.25f,0.20f,0.08f};
    buddy_ell(dv, (float[3]){0,0,0.48f}, (float[3]){0.34f,0.24f,0.26f}, 0,0, yellow,orange);
    buddy_ell(dv, (float[3]){0.30f,0,0.80f}, (float[3]){0.26f,0.23f,0.23f}, 0,0, yellow,orange);
    buddy_ell(dv, (float[3]){0.36f,0,0.43f}, (float[3]){0.14f,0.17f,0.18f}, 0,0, BUDDY_CREAM,BUDDY_CREAM);
    buddy_face(dv, 0.50f, 0, 0.86f, 0.11f, 0.85f);
    for (int s = -1; s <= 1; s += 2) {
        buddy_cone(dv, (float[3]){0.22f,s*0.12f,1.00f}, (float[3]){0.12f,s*0.16f,1.42f}, 0.09f, yellow,dark);
        buddy_tube(dv, (float[3]){0.22f,s*0.12f,1.02f}, (float[3]){0.15f,s*0.15f,1.32f}, 0.045f,0.025f, orange,orange);
        buddy_ell(dv, (float[3]){0.46f,s*0.20f,0.74f}, (float[3]){0.065f,0.035f,0.065f}, 0,0, orange,orange);
        for (int x = -1; x <= 1; x += 2) {
            float xx = x * 0.20f;
            buddy_limb(dv, (float[3]){xx,s*0.16f,0.30f}, (float[3]){xx,s*0.18f,0.06f}, 0.065f,0.05f, yellow,orange);
            buddy_ell(dv, (float[3]){xx+0.06f,s*0.18f,0.05f}, (float[3]){0.11f,0.08f,0.05f}, 0,0, orange,orange);
        }
    }
    buddy_tube(dv, (float[3]){-0.32f,0,0.52f}, (float[3]){-0.52f,0.08f,0.64f}, 0.055f,0.05f, yellow,orange);
    buddy_tube(dv, (float[3]){-0.52f,0.08f,0.64f}, (float[3]){-0.40f,-0.06f,0.78f}, 0.05f,0.045f, yellow,orange);
    buddy_tube(dv, (float[3]){-0.40f,-0.06f,0.78f}, (float[3]){-0.62f,0,0.92f}, 0.045f,0.035f, yellow,orange);
    buddy_cone(dv, (float[3]){-0.62f,0,0.92f}, (float[3]){-0.70f,0,1.08f}, 0.08f, yellow,orange);
    add_oriented_box(dv, (float[3]){0.30f,0,1.04f}, (float[3]){0.04f,0.05f,0.10f}, 0.45f,0.0f, orange,1.0f,0.85f);
    add_oriented_box(dv, (float[3]){0.34f,0,1.12f}, (float[3]){0.04f,0.05f,0.08f}, -0.45f,0.0f, yellow,1.0f,0.85f);
}

static void build_buddy_puff_mesh(DynVec *dv) {
    const float cyan[3] = {0.35f,0.75f,1.0f}, orange[3] = {0.98f,0.55f,0.12f};
    buddy_ell(dv, (float[3]){0,0,0.50f}, (float[3]){0.31f,0.27f,0.35f}, 0,0, cyan,BUDDY_WHITE);
    buddy_ell(dv, (float[3]){0.20f,0,0.88f}, (float[3]){0.25f,0.23f,0.23f}, 0,0, BUDDY_WHITE,BUDDY_WHITE);
    buddy_ell(dv, (float[3]){0.30f,0,0.46f}, (float[3]){0.14f,0.18f,0.22f}, 0,0, BUDDY_CREAM,BUDDY_CREAM);
    buddy_face(dv, 0.38f, 0, 0.94f, 0.10f, 0.80f);
    buddy_cone(dv, (float[3]){0.38f,0,0.86f}, (float[3]){0.64f,0,0.82f}, 0.09f, orange,orange);
    for (int s = -1; s <= 1; s += 2) {
        buddy_ell(dv, (float[3]){-0.02f,s*0.29f,0.58f}, (float[3]){0.28f,0.09f,0.20f}, 0.15f,s*0.45f, cyan,BUDDY_WHITE);
        for (int k = 0; k < 3; ++k) {
            add_oriented_box(dv, (float[3]){-0.12f+k*0.10f,s*0.36f,0.48f-k*0.03f},
                             (float[3]){0.16f,0.05f,0.07f}, s*0.20f,0.0f, k==1?cyan:BUDDY_WHITE,1.0f,0.85f);
        }
        buddy_tube(dv, (float[3]){0.02f,s*0.12f,0.25f}, (float[3]){0.02f,s*0.12f,0.06f}, 0.025f,0.020f, orange,orange);
        for (int k = -1; k <= 1; ++k) {
            add_oriented_box(dv, (float[3]){0.08f+k*0.05f,s*0.12f,0.035f},
                             (float[3]){0.10f,0.035f,0.025f}, k*0.20f,0.0f, orange,1.0f,0.85f);
        }
        buddy_ell(dv, (float[3]){-0.32f,s*0.08f,0.64f+s*0.04f}, (float[3]){0.22f,0.055f,0.08f}, -0.35f+s*0.20f,0, cyan,BUDDY_WHITE);
        buddy_cone(dv, (float[3]){0.14f,s*0.06f,1.06f}, (float[3]){0.06f,s*0.09f,1.28f+s*0.03f}, 0.04f, BUDDY_WHITE,cyan);
    }
}

static void build_buddy_prismoth_mesh(DynVec *dv) {
    const float purple[3] = {0.65f,0.25f,0.75f}, pink[3] = {0.95f,0.45f,0.75f};
    const float cyan[3] = {0.25f,0.85f,1.0f};
    buddy_ell(dv, (float[3]){0,0,0.52f}, (float[3]){0.18f,0.16f,0.34f}, 0,0, purple,pink);
    buddy_ell(dv, (float[3]){0.16f,0,0.90f}, (float[3]){0.21f,0.19f,0.19f}, 0,0, purple,pink);
    buddy_face(dv, 0.32f, 0, 0.94f, 0.09f, 0.75f);
    for (int s = -1; s <= 1; s += 2) {
        buddy_ell(dv, (float[3]){-0.04f,s*0.36f,0.80f}, (float[3]){0.32f,0.25f,0.09f}, 0.10f,s*0.50f, purple,pink);
        buddy_ell(dv, (float[3]){-0.16f,s*0.28f,0.46f}, (float[3]){0.24f,0.19f,0.07f}, -0.15f,-s*0.35f, purple,cyan);
        buddy_ell(dv, (float[3]){0.02f,s*0.40f,0.84f}, (float[3]){0.10f,0.08f,0.025f}, 0,s*0.50f, BUDDY_CREAM,cyan);
        buddy_ell(dv, (float[3]){-0.16f,s*0.43f,0.76f}, (float[3]){0.07f,0.06f,0.02f}, 0,s*0.50f, pink,BUDDY_CREAM);
        buddy_ell(dv, (float[3]){-0.18f,s*0.30f,0.47f}, (float[3]){0.07f,0.06f,0.02f}, 0,-s*0.35f, BUDDY_CREAM,BUDDY_CREAM);
        buddy_tube(dv, (float[3]){0.20f,s*0.08f,1.04f}, (float[3]){0.34f,s*0.20f,1.34f}, 0.018f,0.012f, BUDDY_DARK,pink);
        buddy_tube(dv, (float[3]){0.27f,s*0.14f,1.20f}, (float[3]){0.38f,s*0.10f,1.26f}, 0.012f,0.008f, pink,cyan);
        buddy_tube(dv, (float[3]){0.27f,s*0.14f,1.20f}, (float[3]){0.30f,s*0.28f,1.30f}, 0.012f,0.008f, pink,cyan);
        buddy_ell(dv, (float[3]){0.34f,s*0.20f,1.34f}, (float[3]){0.025f,0.025f,0.025f}, 0,0, cyan,cyan);
        for (int k = 0; k < 3; ++k) {
            buddy_tube(dv, (float[3]){-0.06f+k*0.08f,s*0.12f,0.42f-k*0.08f},
                       (float[3]){-0.12f+k*0.08f,s*0.28f,0.12f}, 0.018f,0.012f, BUDDY_DARK,purple);
        }
    }
    buddy_tube(dv, (float[3]){0.32f,0,0.84f}, (float[3]){0.46f,0,0.70f}, 0.015f,0.012f, BUDDY_DARK,BUDDY_DARK);
    buddy_tube(dv, (float[3]){0.46f,0,0.70f}, (float[3]){0.42f,0,0.58f}, 0.012f,0.008f, BUDDY_DARK,BUDDY_DARK);
    buddy_cone(dv, (float[3]){0.16f,0,1.06f}, (float[3]){0.16f,0,1.32f}, 0.07f, cyan,pink);
}


static void build_mega_meshes(MK_Renderer *r) {
    DynVec dv;
    uint32_t v0;
    memset(&dv, 0, sizeof(dv));

    /* 0: Generic box */
    r->slices[MK_MESH_BOX].index_offset = dv.icount;
    add_box(&dv, 0.0f, 0.0f, 0.0f, 0.8f, 0.8f, 0.8f, 0.85f, 0.85f, 0.85f, 1.15f, 0.65f);
    r->slices[MK_MESH_BOX].index_count = dv.icount - r->slices[MK_MESH_BOX].index_offset;

    /* 1: Sculpted Tactical Operative (facing +X) */
    r->slices[MK_MESH_RANGER].index_offset = dv.icount;
    v0 = dv.vcount;
    build_ranger_mesh(&dv);
    bake_humanoid_crevice_ao(&dv, v0, dv.vcount);
    r->slices[MK_MESH_RANGER].index_count = dv.icount - r->slices[MK_MESH_RANGER].index_offset;

    /* 2: Sculpted Heavy Enforcer (facing +X) */
    r->slices[MK_MESH_ENEMY].index_offset = dv.icount;
    v0 = dv.vcount;
    build_enemy_mesh(&dv);
    bake_humanoid_crevice_ao(&dv, v0, dv.vcount);
    r->slices[MK_MESH_ENEMY].index_count = dv.icount - r->slices[MK_MESH_ENEMY].index_offset;

    /* 3: Tracer projectile */
    r->slices[MK_MESH_PROJECTILE].index_offset = dv.icount;
    add_box(&dv, 0.0f, 0.0f, 0.85f, 1.9f, 0.28f, 0.28f, 1.0f, 0.96f, 0.82f, 1.05f, 0.95f);
    r->slices[MK_MESH_PROJECTILE].index_count = dv.icount - r->slices[MK_MESH_PROJECTILE].index_offset;

    /* 4: Cover shield marker */
    r->slices[MK_MESH_MARKER].index_offset = dv.icount;
    add_octahedron(&dv, 1.88f, 0.20f, 0.22f, 1.0f, 1.0f, 1.0f);
    r->slices[MK_MESH_MARKER].index_count = dv.icount - r->slices[MK_MESH_MARKER].index_offset;

    /* 5: Unit sphere centered at z=0 (radius 0.5) for grenades, explosions, orbs, flares */
    r->slices[MK_MESH_SPHERE].index_offset = dv.icount;
    {
        const float w0[3] = { 0.86f, 0.86f, 0.88f };
        const float w1[3] = { 1.00f, 1.00f, 1.00f };
        add_ellipsoid(&dv, 0.0f, 0.0f, 0.0f, 0.5f, 0.5f, 0.5f, 0.0f, 0.0f, 10, 6, w0, w1);
    }
    r->slices[MK_MESH_SPHERE].index_count = dv.icount - r->slices[MK_MESH_SPHERE].index_offset;

    /* 6: Flat ground disc z=0..0.06 (radius 0.5) for mines, blast zones, beacons */
    r->slices[MK_MESH_DISC].index_offset = dv.icount;
    {
        const float d0[3] = { 0.88f, 0.88f, 0.90f };
        const float d1[3] = { 1.00f, 1.00f, 1.00f };
        add_bevel_plinth(&dv, 0.0f, 0.0f, 0.0f, 0.06f, 0.50f, 0.46f, 16, d0, d1);
    }
    r->slices[MK_MESH_DISC].index_count = dv.icount - r->slices[MK_MESH_DISC].index_offset;

    /* 7: Sculpted arachnid alien bug (facing +X) */
    r->slices[MK_MESH_ALIEN_BUG].index_offset = dv.icount;
    v0 = dv.vcount;
    build_alien_bug_mesh(&dv);
    bake_creature_crevice_ao(&dv, v0, dv.vcount);
    r->slices[MK_MESH_ALIEN_BUG].index_count = dv.icount - r->slices[MK_MESH_ALIEN_BUG].index_offset;

    /* 8: Sculpted hulking alien brute / matriarch (facing +X) */
    r->slices[MK_MESH_ALIEN_BRUTE].index_offset = dv.icount;
    v0 = dv.vcount;
    build_alien_brute_mesh(&dv);
    bake_creature_crevice_ao(&dv, v0, dv.vcount);
    r->slices[MK_MESH_ALIEN_BRUTE].index_count = dv.icount - r->slices[MK_MESH_ALIEN_BRUTE].index_offset;

    /* 9: Hollow beveled ground ring (outer radius 0.5, inner radius 0.37) */
    r->slices[MK_MESH_RING].index_offset = dv.icount;
    build_ring_mesh(&dv);
    r->slices[MK_MESH_RING].index_count = dv.icount - r->slices[MK_MESH_RING].index_offset;

    /* 10: Organic hive nest crater with chitin petals & glowing egg pods */
    r->slices[MK_MESH_ALIEN_NEST].index_offset = dv.icount;
    build_alien_nest_mesh(&dv);
    r->slices[MK_MESH_ALIEN_NEST].index_count = dv.icount - r->slices[MK_MESH_ALIEN_NEST].index_offset;

    /* 11: Explosive fuel barrel (hazard band, ribs, valve) */
    r->slices[MK_MESH_FUEL_BARREL].index_offset = dv.icount;
    build_fuel_barrel_mesh(&dv);
    r->slices[MK_MESH_FUEL_BARREL].index_count = dv.icount - r->slices[MK_MESH_FUEL_BARREL].index_offset;

    /* 12: Deployable sentry turret (facing +X) */
    r->slices[MK_MESH_TURRET].index_offset = dv.icount;
    build_turret_mesh(&dv);
    r->slices[MK_MESH_TURRET].index_count = dv.icount - r->slices[MK_MESH_TURRET].index_offset;

    /* 13: Unarmed civilian / inmate (facing +X) */
    r->slices[MK_MESH_CIVILIAN].index_offset = dv.icount;
    v0 = dv.vcount;
    build_civilian_mesh(&dv);
    bake_humanoid_crevice_ao(&dv, v0, dv.vcount);
    r->slices[MK_MESH_CIVILIAN].index_count = dv.icount - r->slices[MK_MESH_CIVILIAN].index_offset;

    /* 14: Long-coat clinic medic / archivist (facing +X) */
    r->slices[MK_MESH_MEDIC].index_offset = dv.icount;
    v0 = dv.vcount;
    build_medic_mesh(&dv);
    bake_humanoid_crevice_ao(&dv, v0, dv.vcount);
    r->slices[MK_MESH_MEDIC].index_count = dv.icount - r->slices[MK_MESH_MEDIC].index_offset;

    /* 15: Heavy-trenchcoat harbor trader / smuggler (facing +X) */
    r->slices[MK_MESH_TRADER].index_offset = dv.icount;
    v0 = dv.vcount;
    build_trader_mesh(&dv);
    bake_humanoid_crevice_ao(&dv, v0, dv.vcount);
    r->slices[MK_MESH_TRADER].index_count = dv.icount - r->slices[MK_MESH_TRADER].index_offset;

    /* 16: Industrial harbor streetlamp / cage worklight */
    r->slices[MK_MESH_LAMP_POST].index_offset = dv.icount;
    build_lamp_post_mesh(&dv);
    r->slices[MK_MESH_LAMP_POST].index_count = dv.icount - r->slices[MK_MESH_LAMP_POST].index_offset;

    /* 17: Weathered cargo crate stack + canvas tarp */
    r->slices[MK_MESH_CRATE_STACK].index_offset = dv.icount;
    build_crate_stack_mesh(&dv);
    r->slices[MK_MESH_CRATE_STACK].index_count = dv.icount - r->slices[MK_MESH_CRATE_STACK].index_offset;

    /* 18: Industrial riveted steam pipe manifold */
    r->slices[MK_MESH_PIPE_ARCH].index_offset = dv.icount;
    build_pipe_arch_mesh(&dv);
    r->slices[MK_MESH_PIPE_ARCH].index_count = dv.icount - r->slices[MK_MESH_PIPE_ARCH].index_offset;

    /* 19: Stacked curved tactical sandbag barricade */
    r->slices[MK_MESH_SANDBAGS].index_offset = dv.icount;
    build_sandbags_mesh(&dv);
    r->slices[MK_MESH_SANDBAGS].index_count = dv.icount - r->slices[MK_MESH_SANDBAGS].index_offset;

    /* 20: Angled CRT / hologram data terminal console */
    r->slices[MK_MESH_CONSOLE].index_offset = dv.icount;
    build_console_mesh(&dv);
    r->slices[MK_MESH_CONSOLE].index_count = dv.icount - r->slices[MK_MESH_CONSOLE].index_offset;

    /* 21: Sculpted extraction hover-skiff hull (Kestrel-9) */
    r->slices[MK_MESH_SKIFF].index_offset = dv.icount;
    build_skiff_mesh(&dv);
    r->slices[MK_MESH_SKIFF].index_count = dv.icount - r->slices[MK_MESH_SKIFF].index_offset;

    /* 22: Rounded companion primitive; the shader uses direct instance tint. */
    r->slices[MK_MESH_PET].index_offset = dv.icount;
    {
        const float p0[3] = { 0.80f, 0.80f, 0.80f };
        const float p1[3] = { 0.80f, 0.80f, 0.80f };
        add_ellipsoid(&dv, 0.0f, 0.0f, 0.0f, 0.5f, 0.5f, 0.5f, 0.0f, 0.0f, 10, 6, p0, p1);
    }
    r->slices[MK_MESH_PET].index_count = dv.icount - r->slices[MK_MESH_PET].index_offset;

    /* 23-28: Complete Beacon Buddy species with baked colors and connected anatomy. */
    r->slices[MK_MESH_BUDDY_LEAFLET].index_offset = dv.icount;
    v0 = dv.vcount; build_buddy_leaflet_mesh(&dv);
    bake_creature_crevice_ao(&dv, v0, dv.vcount);
    r->slices[MK_MESH_BUDDY_LEAFLET].index_count = dv.icount - r->slices[MK_MESH_BUDDY_LEAFLET].index_offset;
    r->slices[MK_MESH_BUDDY_EMBERPUP].index_offset = dv.icount;
    v0 = dv.vcount; build_buddy_emberpup_mesh(&dv);
    bake_creature_crevice_ao(&dv, v0, dv.vcount);
    r->slices[MK_MESH_BUDDY_EMBERPUP].index_count = dv.icount - r->slices[MK_MESH_BUDDY_EMBERPUP].index_offset;
    r->slices[MK_MESH_BUDDY_BUBBLES].index_offset = dv.icount;
    v0 = dv.vcount; build_buddy_bubbles_mesh(&dv);
    bake_creature_crevice_ao(&dv, v0, dv.vcount);
    r->slices[MK_MESH_BUDDY_BUBBLES].index_count = dv.icount - r->slices[MK_MESH_BUDDY_BUBBLES].index_offset;
    r->slices[MK_MESH_BUDDY_ZIGGY].index_offset = dv.icount;
    v0 = dv.vcount; build_buddy_ziggy_mesh(&dv);
    bake_creature_crevice_ao(&dv, v0, dv.vcount);
    r->slices[MK_MESH_BUDDY_ZIGGY].index_count = dv.icount - r->slices[MK_MESH_BUDDY_ZIGGY].index_offset;
    r->slices[MK_MESH_BUDDY_PUFF].index_offset = dv.icount;
    v0 = dv.vcount; build_buddy_puff_mesh(&dv);
    bake_creature_crevice_ao(&dv, v0, dv.vcount);
    r->slices[MK_MESH_BUDDY_PUFF].index_count = dv.icount - r->slices[MK_MESH_BUDDY_PUFF].index_offset;
    r->slices[MK_MESH_BUDDY_PRISMOTH].index_offset = dv.icount;
    v0 = dv.vcount; build_buddy_prismoth_mesh(&dv);
    bake_creature_crevice_ao(&dv, v0, dv.vcount);
    r->slices[MK_MESH_BUDDY_PRISMOTH].index_count = dv.icount - r->slices[MK_MESH_BUDDY_PRISMOTH].index_offset;

    glGenVertexArrays(1, &r->empty_vao);
    glGenVertexArrays(1, &r->mega_vao);
    glGenBuffers(1, &r->mega_vbo);
    glGenBuffers(1, &r->mega_joint_vbo);
    glGenBuffers(1, &r->mega_ibo);
    glGenBuffers(1, &r->inst_vbo);
    if (r->use_mdi) {
        glGenBuffers(1, &r->mdi_buf);
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, r->mdi_buf);
        glBufferData(GL_DRAW_INDIRECT_BUFFER, (GLsizeiptr)(MK_MESH_COUNT * sizeof(MK_MdiCmd)), NULL, GL_DYNAMIC_DRAW);
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
    }

    glBindVertexArray(r->mega_vao);
    glBindBuffer(GL_ARRAY_BUFFER, r->mega_vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(dv.vcount * sizeof(MeshVert)), dv.verts, GL_STATIC_DRAW);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, r->mega_ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(dv.icount * sizeof(uint32_t)), dv.inds, GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(MeshVert), (const void *)offsetof(MeshVert, px));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(MeshVert), (const void *)offsetof(MeshVert, nx));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, sizeof(MeshVert), (const void *)offsetof(MeshVert, r));

    glBindBuffer(GL_ARRAY_BUFFER, r->mega_joint_vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)((size_t)dv.vcount * 4u), dv.joints, GL_STATIC_DRAW);
    glEnableVertexAttribArray(7);
    glVertexAttribPointer(7, 4, GL_UNSIGNED_BYTE, GL_TRUE, 4, (const void *)0);

    glBindBuffer(GL_ARRAY_BUFFER, r->inst_vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)((size_t)r->max_instances * sizeof(MK_Instance)), NULL, GL_DYNAMIC_DRAW);

    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 4, GL_FLOAT, GL_FALSE, sizeof(MK_Instance), (const void *)offsetof(MK_Instance, wx));
    glVertexAttribDivisor(3, 1);
    glEnableVertexAttribArray(4);
    glVertexAttribPointer(4, 1, GL_UNSIGNED_SHORT, GL_TRUE, sizeof(MK_Instance), (const void *)offsetof(MK_Instance, yaw_u16));
    glVertexAttribDivisor(4, 1);
    glEnableVertexAttribArray(5);
    glVertexAttribPointer(5, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(MK_Instance), (const void *)offsetof(MK_Instance, rgba_tint));
    glVertexAttribDivisor(5, 1);
    glEnableVertexAttribArray(6);
    glVertexAttribPointer(6, 1, GL_UNSIGNED_SHORT, GL_TRUE, sizeof(MK_Instance), (const void *)offsetof(MK_Instance, height_q8));
    glVertexAttribDivisor(6, 1);
    glEnableVertexAttribArray(8);
    glVertexAttribPointer(8, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(MK_Instance), (const void *)offsetof(MK_Instance, entity_id));
    glVertexAttribDivisor(8, 1);

    glBindVertexArray(0);
    dv_free(&dv);
}

static float tile_occ(const MK_World *w, int32_t tx, int32_t ty, float base_h) {
    uint8_t t = mk_get_tile(w, tx, ty);
    float th = mk_get_tile_height(w, tx, ty);
    if ((t & MK_TILE_HIGH_COVER) || th > base_h + 0.5f) return 1.0f;
    if (t & MK_TILE_LOW_COVER) return 0.55f;
    return 0.0f;
}

static float calc_corner_ao(const MK_World *w, int32_t tx, int32_t ty, int32_t sx, int32_t sy, float h) {
    float s1 = tile_occ(w, tx + sx, ty, h);
    float s2 = tile_occ(w, tx, ty + sy, h);
    float dg = tile_occ(w, tx + sx, ty + sy, h);
    float occ = (s1 >= 0.99f && s2 >= 0.99f) ? 3.0f : (s1 + s2 + dg);
    return 1.0f - occ * 0.235f; /* [0.295 .. 1.00] deeper Wasteland contact AO */
}

/* Face-culled wall box (skips bottom & hidden adjacent interior faces -> fewer tris, zero seams). */
static void add_wall_culled(
    DynVec *dv,
    float x0, float y0, float x1, float y1, float z0, float z1,
    float r, float g, float b, float top_boost, float ao_base,
    int cull_n, int cull_s, int cull_e, int cull_w
) {
    float p000[3] = { x0, y0, z0 }, p100[3] = { x1, y0, z0 };
    float p110[3] = { x1, y1, z0 }, p010[3] = { x0, y1, z0 };
    float p001[3] = { x0, y0, z1 }, p101[3] = { x1, y0, z1 };
    float p111[3] = { x1, y1, z1 }, p011[3] = { x0, y1, z1 };
    float tr = fminf(1.0f, r * top_boost), tg = fminf(1.0f, g * top_boost), tb = fminf(1.0f, b * top_boost);
    add_quad(dv, p001, p101, p111, p011, 0.0f, 0.0f, 1.0f, tr, tg, tb);
    if (!cull_n) add_quad_ao(dv, p110, p010, p011, p111,  0.0f,  1.0f, 0.0f, r * 0.90f, g * 0.90f, b * 0.90f, ao_base, ao_base, 1.0f, 1.0f);
    if (!cull_s) add_quad_ao(dv, p000, p100, p101, p001,  0.0f, -1.0f, 0.0f, r, g, b, ao_base, ao_base, 1.0f, 1.0f);
    if (!cull_e) add_quad_ao(dv, p100, p110, p111, p101,  1.0f,  0.0f, 0.0f, r * 0.95f, g * 0.95f, b * 0.95f, ao_base, ao_base, 1.0f, 1.0f);
    if (!cull_w) add_quad_ao(dv, p010, p000, p001, p011, -1.0f,  0.0f, 0.0f, r * 0.66f, g * 0.66f, b * 0.68f, ao_base, ao_base, 1.0f, 1.0f);
}

static int is_high_neighbor(const MK_World *w, int32_t tx, int32_t ty, float h) {
    uint8_t t = mk_get_tile(w, tx, ty);
    if (!(t & MK_TILE_HIGH_COVER)) return 0;
    return fabsf(mk_get_tile_height(w, tx, ty) - h) < 0.15f;
}

static int is_cover_neighbor(const MK_World *w, int32_t tx, int32_t ty, float h) {
    uint8_t t = mk_get_tile(w, tx, ty);
    if (!(t & (MK_TILE_HIGH_COVER | MK_TILE_LOW_COVER))) return 0;
    return fabsf(mk_get_tile_height(w, tx, ty) - h) < 0.15f;
}

static uint8_t tile_style_at(const MK_Renderer *r, const MK_World *w, int32_t tx, int32_t ty) {
    uint32_t idx;
    if (!r->tile_colors || tx < 0 || ty < 0 ||
        (uint32_t)tx >= w->cfg.map_w || (uint32_t)ty >= w->cfg.map_h) {
        return 0xFFu;
    }
    idx = (uint32_t)ty * w->cfg.map_w + (uint32_t)tx;
    if (idx >= r->tile_color_count) return 0xFFu;
    {
        uint8_t a = (uint8_t)(r->tile_colors[idx] >> 24);
        return a ? a : 0xFFu;
    }
}

static int is_style_neighbor(const MK_Renderer *r, const MK_World *w,
                             int32_t tx, int32_t ty, float h, uint8_t flag_mask, uint8_t st) {
    uint8_t t = mk_get_tile(w, tx, ty);
    if (!(t & flag_mask)) return 0;
    if (fabsf(mk_get_tile_height(w, tx, ty) - h) >= 0.15f) return 0;
    return tile_style_at(r, w, tx, ty) == st;
}

/* Sample adjacent walkable floor RGB so props sit naturally on surrounding stone/deck instead of a colored square. */
static void sample_neighbor_floor_rgb(const MK_Renderer *r, const MK_World *w,
                                      int32_t tx, int32_t ty, float h,
                                      float def_r, float def_g, float def_b,
                                      float *out_r, float *out_g, float *out_b) {
    static const int32_t dirs[8][2] = {
        {1,0}, {-1,0}, {0,1}, {0,-1}, {1,1}, {-1,1}, {1,-1}, {-1,-1}
    };
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    int cnt = 0;
    for (int k = 0; k < 8; ++k) {
        int32_t nx = tx + dirs[k][0], ny = ty + dirs[k][1];
        uint8_t nt;
        uint32_t nidx;
        if (nx < 0 || ny < 0 || (uint32_t)nx >= w->cfg.map_w || (uint32_t)ny >= w->cfg.map_h) continue;
        nt = mk_get_tile(w, nx, ny);
        if (!(nt & MK_TILE_WALKABLE) || (nt & (MK_TILE_LOW_COVER | MK_TILE_HIGH_COVER))) continue;
        if (fabsf(mk_get_tile_height(w, nx, ny) - h) > 0.20f) continue;
        nidx = (uint32_t)ny * w->cfg.map_w + (uint32_t)nx;
        if (r->tile_colors && nidx < r->tile_color_count && (r->tile_colors[nidx] >> 24) != 0u) {
            uint32_t tc = r->tile_colors[nidx];
            sr += (float)(tc & 0xFFu) / 255.0f;
            sg += (float)((tc >> 8) & 0xFFu) / 255.0f;
            sb += (float)((tc >> 16) & 0xFFu) / 255.0f;
            cnt++;
            if (cnt >= 2 && k >= 3) break;
        }
    }
    if (cnt > 0) {
        float inv = 1.0f / (float)cnt;
        *out_r = sr * inv; *out_g = sg * inv; *out_b = sb * inv;
    } else {
        *out_r = def_r * 0.52f; *out_g = def_g * 0.52f; *out_b = def_b * 0.54f;
    }
}

/* Steel-framed detention bunk / cot with folded wool blanket & pillow (Cell 1 & Cell 2). */
static void add_tile_bunk(DynVec *dv, float cx, float cy, float h, int ew_axis) {
    float iron[3] = { 0.24f, 0.26f, 0.29f };
    float mat[3]  = { 0.34f, 0.36f, 0.38f };
    float blnk[3] = { 0.30f, 0.34f, 0.40f };
    float pil[3]  = { 0.68f, 0.66f, 0.60f };
    float sx = ew_axis ? 0.92f : 0.56f;
    float sy = ew_axis ? 0.56f : 0.92f;
    /* 4 steel frame legs */
    for (int px = -1; px <= 1; px += 2) {
        for (int py = -1; py <= 1; py += 2) {
            add_box(dv, cx + (float)px * (sx * 0.44f), cy + (float)py * (sy * 0.44f), h,
                    0.06f, 0.06f, 0.42f, iron[0], iron[1], iron[2], 1.08f, 0.72f);
        }
    }
    /* Steel bed frame + mattress + folded wool blanket + pillow + low headrail */
    add_box_ao(dv, cx, cy, h + 0.34f, sx, sy, 0.08f, iron[0], iron[1], iron[2], 1.10f, 0.65f, 0.65f);
    add_box(dv, cx, cy, h + 0.42f, sx - 0.06f, sy - 0.06f, 0.14f, mat[0], mat[1], mat[2], 1.08f, 0.78f);
    if (ew_axis) {
        add_box(dv, cx + 0.12f, cy, h + 0.55f, sx * 0.60f, sy - 0.04f, 0.05f, blnk[0], blnk[1], blnk[2], 1.08f, 0.80f);
        add_box(dv, cx - 0.28f, cy, h + 0.55f, 0.22f, sy - 0.16f, 0.08f, pil[0], pil[1], pil[2], 1.08f, 0.84f);
        add_box(dv, cx - 0.43f, cy, h + 0.42f, 0.05f, sy, 0.34f, iron[0], iron[1], iron[2], 1.12f, 0.70f);
    } else {
        add_box(dv, cx, cy + 0.12f, h + 0.55f, sx - 0.04f, sy * 0.60f, 0.05f, blnk[0], blnk[1], blnk[2], 1.08f, 0.80f);
        add_box(dv, cx, cy - 0.28f, h + 0.55f, sx - 0.16f, 0.22f, 0.08f, pil[0], pil[1], pil[2], 1.08f, 0.84f);
        add_box(dv, cx, cy - 0.43f, h + 0.42f, sx, 0.05f, 0.34f, iron[0], iron[1], iron[2], 1.12f, 0.70f);
    }
}

/* Recessed cast-iron floor drain grate + rusted wall breaker box & conduit pipe (Cell 1 Drain Stash). */
static void add_tile_drain_stash(DynVec *dv, float cx, float cy, float h) {
    float iron[3] = { 0.24f, 0.25f, 0.27f };
    float rust[3] = { 0.46f, 0.30f, 0.20f };
    float steel[3]= { 0.38f, 0.40f, 0.43f };
    float warn[3] = { 0.88f, 0.66f, 0.22f };
    float dark[3] = { 0.07f, 0.08f, 0.10f };
    /* Recessed sump rim + slotted cast-iron drain grille on floor */
    add_box(dv, cx, cy + 0.14f, h, 0.74f, 0.52f, 0.05f, iron[0], iron[1], iron[2], 1.06f, 0.72f);
    add_box(dv, cx, cy + 0.14f, h + 0.05f, 0.60f, 0.38f, 0.02f, dark[0], dark[1], dark[2], 1.0f, 0.90f);
    for (int s = -2; s <= 2; ++s) {
        add_box(dv, cx + (float)s * 0.11f, cy + 0.14f, h + 0.06f, 0.04f, 0.38f, 0.03f, steel[0], steel[1], steel[2], 1.12f, 0.75f);
    }
    /* Damp rusted breaker box + vertical drain conduit pipe on south edge */
    add_box_ao(dv, cx - 0.14f, cy - 0.26f, h, 0.46f, 0.30f, 0.74f, rust[0], rust[1], rust[2], 1.10f, 0.64f, 0.60f);
    add_box(dv, cx - 0.14f, cy - 0.10f, h + 0.44f, 0.32f, 0.04f, 0.18f, warn[0], warn[1], warn[2], 1.08f, 0.82f);
    add_smooth_tube(dv, (float[3]){ cx + 0.24f, cy - 0.26f, h }, (float[3]){ cx + 0.24f, cy - 0.26f, h + 0.92f },
                    0.075f, 0.075f, 8, 1, steel, rust, 1, 1);
    add_smooth_tube(dv, (float[3]){ cx + 0.24f, cy - 0.26f, h + 0.84f }, (float[3]){ cx + 0.24f, cy - 0.48f, h + 0.84f },
                    0.065f, 0.065f, 8, 1, steel, steel, 1, 1);
}

/* Horizontal cistern dewatering pump / iron pressure tank on steel saddles with intake pipe & brass gauge. */
static void add_tile_pump(DynVec *dv, float cx, float cy, float h, int ew_axis) {
    float iron[3]  = { 0.28f, 0.31f, 0.34f };
    float tank[3]  = { 0.38f, 0.43f, 0.46f };
    float rust[3]  = { 0.46f, 0.32f, 0.22f };
    float brass[3] = { 0.78f, 0.62f, 0.26f };
    /* Concrete mounting pad + twin saddle cradles */
    add_box_ao(dv, cx, cy, h, 0.88f, 0.72f, 0.10f, 0.34f, 0.35f, 0.36f, 1.05f, 0.68f, 0.65f);
    if (ew_axis) {
        add_box(dv, cx - 0.24f, cy, h + 0.10f, 0.12f, 0.56f, 0.26f, iron[0], iron[1], iron[2], 1.08f, 0.70f);
        add_box(dv, cx + 0.24f, cy, h + 0.10f, 0.12f, 0.56f, 0.26f, iron[0], iron[1], iron[2], 1.08f, 0.70f);
        add_smooth_tube(dv, (float[3]){ cx - 0.40f, cy, h + 0.48f }, (float[3]){ cx + 0.38f, cy, h + 0.48f },
                        0.23f, 0.23f, 8, 1, tank, rust, 1, 1);
        add_smooth_tube(dv, (float[3]){ cx - 0.14f, cy, h + 0.48f }, (float[3]){ cx - 0.08f, cy, h + 0.48f },
                        0.255f, 0.255f, 8, 1, iron, iron, 1, 1);
        add_smooth_tube(dv, (float[3]){ cx + 0.12f, cy, h + 0.48f }, (float[3]){ cx + 0.18f, cy, h + 0.48f },
                        0.255f, 0.255f, 8, 1, iron, iron, 1, 1);
        /* Vertical intake riser + pressure gauge */
        add_smooth_tube(dv, (float[3]){ cx + 0.26f, cy - 0.24f, h + 0.08f }, (float[3]){ cx + 0.26f, cy - 0.24f, h + 0.82f },
                        0.068f, 0.068f, 6, 1, iron, tank, 1, 1);
        add_ellipsoid(dv, cx + 0.26f, cy - 0.24f, h + 0.86f, 0.075f, 0.075f, 0.045f, 0.0f, 0.0f, 6, 3, brass, brass);
    } else {
        add_box(dv, cx, cy - 0.24f, h + 0.10f, 0.56f, 0.12f, 0.26f, iron[0], iron[1], iron[2], 1.08f, 0.70f);
        add_box(dv, cx, cy + 0.24f, h + 0.10f, 0.56f, 0.12f, 0.26f, iron[0], iron[1], iron[2], 1.08f, 0.70f);
        add_smooth_tube(dv, (float[3]){ cx, cy - 0.40f, h + 0.48f }, (float[3]){ cx, cy + 0.38f, h + 0.48f },
                        0.23f, 0.23f, 8, 1, tank, rust, 1, 1);
        add_smooth_tube(dv, (float[3]){ cx, cy - 0.14f, h + 0.48f }, (float[3]){ cx, cy - 0.08f, h + 0.48f },
                        0.255f, 0.255f, 8, 1, iron, iron, 1, 1);
        add_smooth_tube(dv, (float[3]){ cx, cy + 0.12f, h + 0.48f }, (float[3]){ cx, cy + 0.18f, h + 0.48f },
                        0.255f, 0.255f, 8, 1, iron, iron, 1, 1);
        add_smooth_tube(dv, (float[3]){ cx - 0.24f, cy + 0.26f, h + 0.08f }, (float[3]){ cx - 0.24f, cy + 0.26f, h + 0.82f },
                        0.068f, 0.068f, 6, 1, iron, tank, 1, 1);
        add_ellipsoid(dv, cx - 0.24f, cy + 0.26f, h + 0.86f, 0.075f, 0.075f, 0.045f, 0.0f, 0.0f, 6, 3, brass, brass);
    }
}

/* Concrete tactical jersey barricade topped with staggered woven burlap sandbags. */
static void add_tile_sandbag_wall(DynVec *dv, float cx, float cy, float h, int ew_axis) {
    float conc[3] = { 0.44f, 0.44f, 0.43f };
    float conc2[3]= { 0.32f, 0.33f, 0.34f };
    float bag1[3] = { 0.60f, 0.54f, 0.41f };
    float bag2[3] = { 0.50f, 0.45f, 0.34f };
    float len = 0.94f;
    if (ew_axis) {
        add_box_ao(dv, cx, cy, h, len, 0.54f, 0.18f, conc2[0], conc2[1], conc2[2], 1.05f, 0.65f, 0.60f);
        add_box_ao(dv, cx, cy, h + 0.18f, len, 0.40f, 0.34f, conc[0], conc[1], conc[2], 1.08f, 0.66f, 0.62f);
        for (int b = -1; b <= 1; ++b) {
            add_ellipsoid(dv, cx + (float)b * 0.28f, cy, h + 0.60f, 0.16f, 0.20f, 0.11f, 0.0f, 0.0f, 6, 3, bag2, bag1);
        }
        add_ellipsoid(dv, cx - 0.15f, cy, h + 0.76f, 0.17f, 0.18f, 0.10f, 0.0f, 0.0f, 6, 3, bag2, bag1);
        add_ellipsoid(dv, cx + 0.15f, cy, h + 0.76f, 0.17f, 0.18f, 0.10f, 0.0f, 0.0f, 6, 3, bag2, bag1);
    } else {
        add_box_ao(dv, cx, cy, h, 0.54f, len, 0.18f, conc2[0], conc2[1], conc2[2], 1.05f, 0.65f, 0.60f);
        add_box_ao(dv, cx, cy, h + 0.18f, 0.40f, len, 0.34f, conc[0], conc[1], conc[2], 1.08f, 0.66f, 0.62f);
        for (int b = -1; b <= 1; ++b) {
            add_ellipsoid(dv, cx, cy + (float)b * 0.28f, h + 0.60f, 0.20f, 0.16f, 0.11f, 0.0f, 0.0f, 6, 3, bag2, bag1);
        }
        add_ellipsoid(dv, cx, cy - 0.15f, h + 0.76f, 0.18f, 0.17f, 0.10f, 0.0f, 0.0f, 6, 3, bag2, bag1);
        add_ellipsoid(dv, cx, cy + 0.15f, h + 0.76f, 0.18f, 0.17f, 0.10f, 0.0f, 0.0f, 6, 3, bag2, bag1);
    }
}

/* Open slatted timber harbor pallet loaded with varied asymmetrical crates, straps & canvas tarp/sack. */
static void add_tile_pallet(DynVec *dv, float cx, float cy, float h, uint32_t th, float cr, float cg, float cb) {
    float wood[3] = { 0.44f, 0.33f, 0.21f };
    float c1[3]   = { fminf(1.0f, cr * 0.92f), fminf(1.0f, cg * 0.90f), fminf(1.0f, cb * 0.86f) };
    float c2[3]   = { 0.34f, 0.37f, 0.40f };
    float tarp[3] = { 0.52f, 0.49f, 0.40f };
    float band[3] = { 0.22f, 0.23f, 0.26f };
    float rot = ((th & 3u) == 0u) ? 0.08f : (((th & 3u) == 1u) ? -0.10f : (((th & 3u) == 2u) ? 0.14f : -0.06f));
    /* Slatted pallet base with forklift runners */
    add_box(dv, cx - 0.30f, cy, h, 0.12f, 0.84f, 0.08f, wood[0] * 0.75f, wood[1] * 0.75f, wood[2] * 0.75f, 1.0f, 0.75f);
    add_box(dv, cx,         cy, h, 0.12f, 0.84f, 0.08f, wood[0] * 0.75f, wood[1] * 0.75f, wood[2] * 0.75f, 1.0f, 0.75f);
    add_box(dv, cx + 0.30f, cy, h, 0.12f, 0.84f, 0.08f, wood[0] * 0.75f, wood[1] * 0.75f, wood[2] * 0.75f, 1.0f, 0.75f);
    add_box(dv, cx, cy, h + 0.08f, 0.88f, 0.86f, 0.04f, wood[0], wood[1], wood[2], 1.08f, 0.72f);
    /* Asymmetrical freight stack: main timber box + side steel supply case + lashed canvas roll */
    if (th & 1u) {
        add_oriented_box(dv, (float[3]){ cx - 0.12f, cy + 0.06f, h + 0.36f }, (float[3]){ 0.50f, 0.62f, 0.48f }, rot, 0.0f, c1, 1.10f, 0.66f);
        add_oriented_box(dv, (float[3]){ cx + 0.24f, cy - 0.10f, h + 0.29f }, (float[3]){ 0.30f, 0.44f, 0.34f }, -rot, 0.0f, c2, 1.12f, 0.68f);
        add_oriented_box(dv, (float[3]){ cx - 0.12f, cy + 0.06f, h + 0.36f }, (float[3]){ 0.52f, 0.06f, 0.50f }, rot, 0.0f, band, 1.04f, 0.75f);
        add_ellipsoid(dv, cx - 0.06f, cy + 0.04f, h + 0.68f, 0.24f, 0.18f, 0.11f, 0.0f, 0.0f, 6, 3, tarp, tarp);
    } else {
        add_oriented_box(dv, (float[3]){ cx + 0.06f, cy - 0.10f, h + 0.35f }, (float[3]){ 0.64f, 0.46f, 0.46f }, rot, 0.0f, c1, 1.10f, 0.66f);
        add_smooth_tube(dv, (float[3]){ cx - 0.20f, cy + 0.24f, h + 0.12f }, (float[3]){ cx - 0.20f, cy + 0.24f, h + 0.76f },
                        0.15f, 0.15f, 8, 1, c2, band, 1, 1);
        add_oriented_box(dv, (float[3]){ cx + 0.10f, cy - 0.08f, h + 0.68f }, (float[3]){ 0.42f, 0.34f, 0.20f }, -rot * 1.4f, 0.0f, tarp, 1.08f, 0.74f);
    }
}

/* Industrial pressurized steam manifold & crimson spoked valve wheel (Rust Foundry Steam Valve). */
static void add_tile_steam_valve(DynVec *dv, float cx, float cy, float h) {
    float iron[3]  = { 0.32f, 0.30f, 0.30f };
    float pipe[3]  = { 0.48f, 0.34f, 0.25f };
    float wheel[3] = { 0.84f, 0.20f, 0.16f };
    float brass[3] = { 0.84f, 0.68f, 0.28f };
    add_box_ao(dv, cx, cy, h, 0.76f, 0.76f, 0.14f, iron[0], iron[1], iron[2], 1.06f, 0.66f, 0.62f);
    /* Main vertical pressurized boiler riser + T-junction flange */
    add_smooth_tube(dv, (float[3]){ cx, cy, h + 0.12f }, (float[3]){ cx, cy, h + 1.12f }, 0.18f, 0.16f, 8, 1, iron, pipe, 1, 1);
    add_smooth_tube(dv, (float[3]){ cx, cy, h + 0.56f }, (float[3]){ cx, cy, h + 0.64f }, 0.23f, 0.23f, 8, 1, iron, iron, 1, 1);
    add_smooth_tube(dv, (float[3]){ cx - 0.38f, cy, h + 0.60f }, (float[3]){ cx + 0.38f, cy, h + 0.60f }, 0.11f, 0.11f, 8, 1, pipe, iron, 1, 1);
    /* Prominent crimson handwheel + spokes + top pressure dial */
    add_smooth_tube(dv, (float[3]){ cx, cy + 0.16f, h + 0.68f }, (float[3]){ cx, cy + 0.34f, h + 0.68f }, 0.04f, 0.04f, 6, 1, brass, brass, 1, 1);
    add_oriented_box(dv, (float[3]){ cx, cy + 0.34f, h + 0.68f }, (float[3]){ 0.38f, 0.05f, 0.05f }, 0.0f, 0.0f, wheel, 1.12f, 0.78f);
    add_oriented_box(dv, (float[3]){ cx, cy + 0.34f, h + 0.68f }, (float[3]){ 0.05f, 0.05f, 0.38f }, 0.0f, 0.0f, wheel, 1.12f, 0.78f);
    add_oriented_box(dv, (float[3]){ cx, cy + 0.34f, h + 0.86f }, (float[3]){ 0.36f, 0.06f, 0.05f }, 0.0f, 0.0f, wheel, 1.14f, 0.80f);
    add_oriented_box(dv, (float[3]){ cx, cy + 0.34f, h + 0.50f }, (float[3]){ 0.36f, 0.06f, 0.05f }, 0.0f, 0.0f, wheel, 1.10f, 0.76f);
    add_oriented_box(dv, (float[3]){ cx - 0.18f, cy + 0.34f, h + 0.68f }, (float[3]){ 0.05f, 0.06f, 0.36f }, 0.0f, 0.0f, wheel, 1.12f, 0.78f);
    add_oriented_box(dv, (float[3]){ cx + 0.18f, cy + 0.34f, h + 0.68f }, (float[3]){ 0.05f, 0.06f, 0.36f }, 0.0f, 0.0f, wheel, 1.12f, 0.78f);
    add_ellipsoid(dv, cx, cy, h + 1.16f, 0.11f, 0.11f, 0.06f, 0.0f, 0.0f, 6, 3, brass, brass);
}

/* Riveted foundry transformer / heat exchanger housing with radiator fins & ember vent. */
static void add_tile_forge_mach(DynVec *dv, float cx, float cy, float h, uint32_t th) {
    float iron[3]  = { 0.25f, 0.22f, 0.22f };
    float rust[3]  = { 0.45f, 0.28f, 0.20f };
    float cop[3]   = { 0.68f, 0.42f, 0.24f };
    float ember[3] = { 0.96f, 0.44f, 0.14f };
    int ew = (th & 1u) ? 1 : 0;
    add_box_ao(dv, cx, cy, h, 0.84f, 0.76f, 0.14f, iron[0], iron[1], iron[2], 1.06f, 0.64f, 0.60f);
    add_box_ao(dv, cx, cy, h + 0.14f, 0.66f, 0.58f, 0.62f, rust[0], rust[1], rust[2], 1.10f, 0.62f, 0.58f);
    /* Vertical cooling radiator fins on sides */
    for (int f = -2; f <= 2; ++f) {
        if (ew) {
            add_box(dv, cx + (float)f * 0.13f, cy, h + 0.20f, 0.05f, 0.70f, 0.48f, iron[0], iron[1], iron[2], 1.10f, 0.70f);
        } else {
            add_box(dv, cx, cy + (float)f * 0.13f, h + 0.20f, 0.70f, 0.05f, 0.48f, iron[0], iron[1], iron[2], 1.10f, 0.70f);
        }
    }
    /* Copper busbar coil + warm furnace vent glow + corner exhaust flue */
    add_smooth_tube(dv, (float[3]){ cx - 0.18f, cy, h + 0.76f }, (float[3]){ cx - 0.18f, cy, h + 0.94f }, 0.07f, 0.055f, 6, 1, cop, cop, 1, 1);
    add_smooth_tube(dv, (float[3]){ cx + 0.18f, cy, h + 0.76f }, (float[3]){ cx + 0.18f, cy, h + 0.94f }, 0.07f, 0.055f, 6, 1, cop, cop, 1, 1);
    add_box(dv, cx, cy + 0.30f, h + 0.34f, 0.34f, 0.04f, 0.18f, ember[0], ember[1], ember[2], 1.05f, 0.92f);
}

/* Connected multi-tile bazaar awning stall OR standalone timber harbor merchant handcart (ZERO phone-booth cubicles!). */
static void add_tile_stall(DynVec *dv, float cx, float cy, float h,
                           int sn, int ss, int se, int sw, float cr, float cg, float cb) {
    float wood[3]  = { 0.44f, 0.33f, 0.22f };
    float wood2[3] = { 0.54f, 0.42f, 0.28f };
    float post[3]  = { 0.28f, 0.22f, 0.16f };
    float sack[3]  = { 0.66f, 0.58f, 0.42f };
    float pot[3]   = { 0.62f, 0.34f, 0.22f };
    int paired_ew = (se || sw);
    int paired_ns = (sn || ss) && !paired_ew;

    if (paired_ew || paired_ns) {
        /* Multi-tile linked bazaar merchant bay: continuous counter + bridged pitched awning + wares */
        float sx = paired_ew ? 1.00f : 0.74f;
        float sy = paired_ns ? 1.00f : 0.74f;
        add_box_ao(dv, cx, cy, h, sx, sy, 0.72f, wood[0], wood[1], wood[2], 1.08f, 0.62f, 0.60f);
        add_box(dv, cx, cy, h + 0.72f, sx, sy + 0.06f, 0.07f, wood2[0], wood2[1], wood2[2], 1.08f, 0.72f);
        /* Market wares on counter (cloth bolts & spice baskets) */
        add_box(dv, cx - 0.18f, cy, h + 0.79f, 0.24f, 0.34f, 0.14f, sack[0], sack[1], sack[2], 1.08f, 0.76f);
        add_ellipsoid(dv, cx + 0.20f, cy - 0.06f, h + 0.89f, 0.11f, 0.11f, 0.13f, 0.0f, 0.0f, 6, 3, pot, pot);
        /* Outer corner timber posts only (none on shared seam!) */
        for (int px = -1; px <= 1; px += 2) {
            if ((px < 0 && sw) || (px > 0 && se)) continue;
            for (int py = -1; py <= 1; py += 2) {
                if ((py < 0 && ss) || (py > 0 && sn)) continue;
                add_box(dv, cx + (float)px * 0.40f, cy + (float)py * 0.30f, h + 0.78f,
                        0.065f, 0.065f, 1.02f, post[0], post[1], post[2], 1.06f, 0.72f);
            }
        }
        /* Continuous sloped fabric canopy bridging across all paired tiles */
        add_oriented_box(dv, (float[3]){ cx, cy, h + 1.84f }, (float[3]){ paired_ew ? 1.02f : 0.96f, paired_ns ? 1.02f : 0.96f, 0.09f },
                         0.0f, paired_ew ? 0.0f : 0.14f, (float[3]){ cr, cg, cb }, 1.14f, 0.70f);
    } else {
        /* Standalone tile: realistic wheeled wooden harbor merchant handcart stocked with crates, sacks & amphorae */
        float c_cloth[3] = { cr, cg, cb };
        add_box_ao(dv, cx, cy, h + 0.22f, 0.86f, 0.62f, 0.42f, wood[0], wood[1], wood[2], 1.10f, 0.66f, 0.64f);
        add_box(dv, cx, cy, h + 0.64f, 0.92f, 0.68f, 0.06f, wood2[0], wood2[1], wood2[2], 1.08f, 0.74f);
        /* Twin wooden cart wheels + front legs + push handles */
        add_smooth_tube(dv, (float[3]){ cx - 0.08f, cy - 0.36f, h + 0.24f }, (float[3]){ cx - 0.08f, cy - 0.30f, h + 0.24f },
                        0.23f, 0.23f, 8, 1, post, wood, 1, 1);
        add_smooth_tube(dv, (float[3]){ cx - 0.08f, cy + 0.30f, h + 0.24f }, (float[3]){ cx - 0.08f, cy + 0.36f, h + 0.24f },
                        0.23f, 0.23f, 8, 1, post, wood, 1, 1);
        add_box(dv, cx + 0.32f, cy - 0.24f, h, 0.06f, 0.06f, 0.24f, post[0], post[1], post[2], 1.05f, 0.72f);
        add_box(dv, cx + 0.32f, cy + 0.24f, h, 0.06f, 0.06f, 0.24f, post[0], post[1], post[2], 1.05f, 0.72f);
        add_box(dv, cx + 0.50f, cy - 0.24f, h + 0.40f, 0.24f, 0.05f, 0.05f, post[0], post[1], post[2], 1.08f, 0.72f);
        add_box(dv, cx + 0.50f, cy + 0.24f, h + 0.40f, 0.24f, 0.05f, 0.05f, post[0], post[1], post[2], 1.08f, 0.72f);
        /* Draped colored cloth + produce box + spice sack + ceramic jug on cart bed */
        add_box(dv, cx - 0.16f, cy, h + 0.70f, 0.36f, 0.48f, 0.16f, c_cloth[0], c_cloth[1], c_cloth[2], 1.12f, 0.74f);
        add_ellipsoid(dv, cx + 0.18f, cy - 0.12f, h + 0.79f, 0.15f, 0.13f, 0.11f, 0.0f, 0.0f, 6, 3, sack, sack);
        add_ellipsoid(dv, cx + 0.16f, cy + 0.14f, h + 0.81f, 0.10f, 0.10f, 0.14f, 0.0f, 0.0f, 6, 3, pot, pot);
    }
}

/* Open steel salvage battery-cell rack holding 3 amber power cells (Salvage Cell pickups). */
static void add_tile_salvage(DynVec *dv, float cx, float cy, float h) {
    float frame[3] = { 0.24f, 0.27f, 0.31f };
    float cell[3]  = { 0.86f, 0.64f, 0.20f };
    float glow[3]  = { 1.00f, 0.86f, 0.42f };
    add_box_ao(dv, cx, cy, h, 0.84f, 0.60f, 0.14f, frame[0], frame[1], frame[2], 1.08f, 0.66f, 0.62f);
    for (int px = -1; px <= 1; px += 2) {
        for (int py = -1; py <= 1; py += 2) {
            add_box(dv, cx + (float)px * 0.37f, cy + (float)py * 0.25f, h + 0.14f,
                    0.06f, 0.06f, 0.68f, frame[0], frame[1], frame[2], 1.10f, 0.72f);
        }
    }
    add_box(dv, cx, cy, h + 0.78f, 0.84f, 0.60f, 0.07f, frame[0] * 1.2f, frame[1] * 1.2f, frame[2] * 1.2f, 1.10f, 0.72f);
    for (int c = -1; c <= 1; ++c) {
        float x = cx + (float)c * 0.22f;
        add_smooth_tube(dv, (float[3]){ x, cy, h + 0.14f }, (float[3]){ x, cy, h + 0.74f }, 0.085f, 0.085f, 8, 1, cell, cell, 1, 1);
        add_smooth_tube(dv, (float[3]){ x, cy, h + 0.42f }, (float[3]){ x, cy, h + 0.56f }, 0.092f, 0.092f, 8, 1, glow, glow, 0, 0);
    }
}

/* Sloped flight-deck armored jet-blast deflector with rear gussets & yellow/black hazard trim (Sky-Dock / Crane). */
static void add_tile_blast_shield(DynVec *dv, float cx, float cy, float h, int ns_axis) {
    float steel[3] = { 0.34f, 0.38f, 0.44f };
    float dark[3]  = { 0.20f, 0.22f, 0.26f };
    float warn[3]  = { 0.90f, 0.72f, 0.16f };
    float yaw = ns_axis ? 1.5707963f : 0.0f;
    /* Heavy bolted deck baseplate */
    add_box_ao(dv, cx, cy, h, 0.86f, 0.86f, 0.10f, dark[0], dark[1], dark[2], 1.05f, 0.66f, 0.62f);
    /* Sloped armored deflector face + top yellow hazard bar */
    add_oriented_box(dv, (float[3]){ cx, cy, h + 0.50f }, (float[3]){ 0.14f, 0.88f, 0.86f }, yaw, 0.26f, steel, 1.14f, 0.68f);
    add_oriented_box(dv, (float[3]){ cx + (ns_axis ? 0.0f : 0.08f), cy + (ns_axis ? 0.08f : 0.0f), h + 0.88f },
                     (float[3]){ 0.15f, 0.86f, 0.09f }, yaw, 0.26f, warn, 1.10f, 0.80f);
    /* Twin rear angled structural gusset struts */
    for (int s = -1; s <= 1; s += 2) {
        float ox = ns_axis ? (float)s * 0.28f : -0.18f;
        float oy = ns_axis ? -0.18f : (float)s * 0.28f;
        add_oriented_box(dv, (float[3]){ cx + ox, cy + oy, h + 0.36f }, (float[3]){ 0.42f, 0.08f, 0.52f },
                         yaw, -0.35f, dark, 1.08f, 0.68f);
    }
}

/* Archive Vault mainframe server cabinet (replaces plain blue brick blocks!). */
static void add_tile_server_rack(DynVec *dv, float cx, float cy, float h) {
    float cab[3]  = { 0.14f, 0.18f, 0.24f };
    float rail[3] = { 0.26f, 0.33f, 0.44f };
    float led[3]  = { 0.24f, 0.72f, 1.00f };
    /* Grounded plinth + matte obsidian cabinet chassis */
    add_box_ao(dv, cx, cy, h, 0.88f, 0.88f, 0.14f, 0.10f, 0.12f, 0.16f, 1.04f, 0.66f, 0.62f);
    add_box_ao(dv, cx, cy, h + 0.14f, 0.80f, 0.76f, 2.04f, cab[0], cab[1], cab[2], 1.10f, 0.60f, 0.56f);
    /* Top cooling exhaust plenum */
    add_box(dv, cx, cy, h + 2.18f, 0.84f, 0.80f, 0.16f, rail[0], rail[1], rail[2], 1.12f, 0.72f);
    /* 6 horizontal blade server bays + subtle glowing sapphire LED indicator bars on front & back */
    for (int b = 0; b < 6; ++b) {
        float z = h + 0.32f + (float)b * 0.30f;
        add_box(dv, cx, cy, z, 0.83f, 0.68f, 0.05f, rail[0], rail[1], rail[2], 1.08f, 0.72f);
        add_box(dv, cx, cy, z + 0.10f, 0.84f, 0.46f, 0.045f, led[0], led[1], led[2], 1.06f, 0.90f);
    }
}

/* Sculpted Archon Solis mainframe crystal core spire (Vault centerpiece dais!). */
static void add_tile_archon_core(DynVec *dv, float cx, float cy, float h) {
    float obs[3]  = { 0.14f, 0.17f, 0.24f };
    float brnz[3] = { 0.54f, 0.46f, 0.34f };
    float core[3] = { 0.44f, 0.96f, 1.00f };
    /* Stepped octagonal obsidian & bronze dais pedestal */
    add_bevel_plinth(dv, cx, cy, h, h + 0.26f, 0.48f, 0.42f, 8, obs, brnz);
    add_bevel_plinth(dv, cx, cy, h + 0.26f, h + 0.44f, 0.38f, 0.32f, 8, brnz, obs);
    /* Radiant central crystal data core column */
    add_smooth_tube(dv, (float[3]){ cx, cy, h + 0.44f }, (float[3]){ cx, cy, h + 2.38f }, 0.19f, 0.15f, 8, 1, core, core, 1, 1);
    /* 4 dark vertical structural cooling fins framing the core + upper crown halo */
    for (int k = 0; k < 4; ++k) {
        float a = 0.785398f + (float)k * 1.5707963f;
        float fx = cx + cosf(a) * 0.28f, fy = cy + sinf(a) * 0.28f;
        add_oriented_box(dv, (float[3]){ fx, fy, h + 1.38f }, (float[3]){ 0.14f, 0.07f, 1.82f }, a, 0.0f, obs, 1.12f, 0.68f);
    }
    add_bevel_plinth(dv, cx, cy, h + 2.26f, h + 2.48f, 0.34f, 0.24f, 8, obs, brnz);
}

/* Industrial reinforced-concrete structural column with recessed steel H-beam flanges & bolted collar. */
static void add_tile_pillar(DynVec *dv, float cx, float cy, float h, float wr, float wg, float wb) {
    float steel[3] = { wr * 0.56f, wg * 0.58f, wb * 0.62f };
    float cap[3]   = { fminf(1.0f, wr * 1.14f), fminf(1.0f, wg * 1.14f), fminf(1.0f, wb * 1.14f) };
    /* Beveled dark plinth base */
    add_box_ao(dv, cx, cy, h, 0.94f, 0.94f, 0.22f, steel[0] * 0.85f, steel[1] * 0.85f, steel[2] * 0.88f, 1.05f, 0.66f, 0.60f);
    /* Core concrete shaft (inset slightly so steel H-flanges read cleanly) */
    add_box_ao(dv, cx, cy, h + 0.22f, 0.74f, 0.74f, 1.98f, wr, wg, wb, 1.10f, 0.56f, 0.54f);
    /* 4 corner steel angle flanges + mid-height bolted collar band + flared top capital */
    for (int sx = -1; sx <= 1; sx += 2) {
        for (int sy = -1; sy <= 1; sy += 2) {
            add_box(dv, cx + (float)sx * 0.36f, cy + (float)sy * 0.36f, h + 0.22f,
                    0.12f, 0.12f, 1.98f, steel[0], steel[1], steel[2], 1.10f, 0.72f);
        }
    }
    add_box(dv, cx, cy, h + 1.12f, 0.86f, 0.86f, 0.14f, steel[0], steel[1], steel[2], 1.12f, 0.74f);
    add_box(dv, cx, cy, h + 2.20f, 0.92f, 0.92f, 0.20f, cap[0], cap[1], cap[2], 1.08f, 0.76f);
}

/* Unified corrugated steel ISO shipping container tile (merges seamlessly across contiguous container blocks!). */
static void add_tile_container(DynVec *dv, float x0, float y0, float x1, float y1, float h, float top_h,
                               float cr, float cg, float cb, int cn, int cs, int ce, int cw) {
    float wx0 = cw ? x0 : (x0 + 0.04f), wx1 = ce ? x1 : (x1 - 0.04f);
    float wy0 = cs ? y0 : (y0 + 0.04f), wy1 = cn ? y1 : (y1 - 0.04f);
    float frame_r = cr * 0.56f, frame_g = cg * 0.56f, frame_b = cb * 0.58f;
    float roof_r = fminf(1.0f, cr * 1.10f), roof_g = fminf(1.0f, cg * 1.10f), roof_b = fminf(1.0f, cb * 1.10f);
    /* Main unified steel box body (interior seams culled!) + top/bottom steel frame rails */
    add_wall_culled(dv, wx0, wy0, wx1, wy1, h + 0.12f, h + top_h - 0.10f, cr, cg, cb, 1.08f, 0.56f, cn, cs, ce, cw);
    add_wall_culled(dv, wx0, wy0, wx1, wy1, h, h + 0.12f, frame_r, frame_g, frame_b, 1.02f, 0.66f, cn, cs, ce, cw);
    add_wall_culled(dv, wx0, wy0, wx1, wy1, h + top_h - 0.10f, h + top_h, roof_r, roof_g, roof_b, 1.06f, 0.76f, cn, cs, ce, cw);
    /* Corner ISO twist-lock steel posts wherever two exterior sides meet */
    if (!cn && !cw) add_box(dv, x0 + 0.07f, y1 - 0.07f, h, 0.11f, 0.11f, top_h + 0.03f, frame_r, frame_g, frame_b, 1.08f, 0.70f);
    if (!cn && !ce) add_box(dv, x1 - 0.07f, y1 - 0.07f, h, 0.11f, 0.11f, top_h + 0.03f, frame_r, frame_g, frame_b, 1.08f, 0.70f);
    if (!cs && !cw) add_box(dv, x0 + 0.07f, y0 + 0.07f, h, 0.11f, 0.11f, top_h + 0.03f, frame_r, frame_g, frame_b, 1.08f, 0.70f);
    if (!cs && !ce) add_box(dv, x1 - 0.07f, y0 + 0.07f, h, 0.11f, 0.11f, top_h + 0.03f, frame_r, frame_g, frame_b, 1.08f, 0.70f);
    /* Vertical corrugated steel ribs along every exposed outer face */
    if (!cn) {
        for (int k = 0; k < 3; ++k) {
            add_box(dv, x0 + 0.20f + (float)k * 0.30f, y1 - 0.03f, h + 0.14f, 0.10f, 0.05f, top_h - 0.26f,
                    cr * 0.84f, cg * 0.84f, cb * 0.86f, 1.06f, 0.70f);
        }
    }
    if (!cs) {
        for (int k = 0; k < 3; ++k) {
            add_box(dv, x0 + 0.20f + (float)k * 0.30f, y0 + 0.03f, h + 0.14f, 0.10f, 0.05f, top_h - 0.26f,
                    cr * 0.88f, cg * 0.88f, cb * 0.90f, 1.06f, 0.70f);
        }
    }
    if (!ce) {
        for (int k = 0; k < 3; ++k) {
            add_box(dv, x1 - 0.03f, y0 + 0.20f + (float)k * 0.30f, h + 0.14f, 0.05f, 0.10f, top_h - 0.26f,
                    cr * 0.86f, cg * 0.86f, cb * 0.88f, 1.06f, 0.70f);
        }
    }
    if (!cw) {
        for (int k = 0; k < 3; ++k) {
            add_box(dv, x0 + 0.03f, y0 + 0.20f + (float)k * 0.30f, h + 0.14f, 0.05f, 0.10f, top_h - 0.26f,
                    cr * 0.72f, cg * 0.72f, cb * 0.74f, 1.04f, 0.70f);
        }
    }
}

/* Iron prison bars / security rail (works on both HIGH_COVER and LOW_COVER tiles). */
static void add_tile_bars(DynVec *dv, float cx, float cy, float h, int ns_axis, int tall,
                          float cr, float cg, float cb) {
    float ir = cr * 0.85f, ig = cg * 0.88f, ib = cb * 0.94f;
    float bar_h = tall ? 1.88f : (ns_axis ? 1.44f : 1.02f);
    if (ns_axis) {
        add_box_ao(dv, cx, cy, h, 0.26f, 1.00f, 0.16f, cr * 0.52f, cg * 0.52f, cb * 0.55f, 1.05f, 0.65f, 0.60f);
        add_box(dv, cx, cy, h + bar_h, 0.22f, 1.00f, 0.14f, ir, ig, ib, 1.15f, 0.68f);
        add_box(dv, cx, cy, h + bar_h * 0.54f, 0.14f, 1.00f, 0.08f, ir * 0.9f, ig * 0.9f, ib * 0.9f, 1.10f, 0.70f);
        for (int b = -1; b <= 1; ++b) {
            add_box(dv, cx, cy + (float)b * 0.31f, h + 0.14f, 0.09f, 0.09f, bar_h - 0.10f, ir, ig, ib, 1.12f, 0.65f);
        }
    } else {
        add_box_ao(dv, cx, cy, h, 1.00f, 0.26f, 0.16f, cr * 0.52f, cg * 0.52f, cb * 0.55f, 1.05f, 0.65f, 0.60f);
        add_box(dv, cx, cy, h + bar_h, 1.00f, 0.20f, 0.12f, ir, ig, ib, 1.15f, 0.68f);
        if (tall) {
            add_box(dv, cx, cy, h + bar_h * 0.54f, 1.00f, 0.14f, 0.08f, ir * 0.9f, ig * 0.9f, ib * 0.9f, 1.10f, 0.70f);
        }
        for (int b = -1; b <= 1; ++b) {
            add_box(dv, cx + (float)b * 0.31f, cy, h + 0.14f, 0.09f, 0.09f, bar_h - 0.10f, ir, ig, ib, 1.12f, 0.65f);
        }
    }
}

/* Sculpt real 3D multi-step stair flight protruding 0.44m onto the lower walkable tile
 * (matches mk_sample_ground_z() continuous stair ramp to the millimeter!).
 * dir: 0=S (lo at y-1), 1=N (lo at y+1), 2=E (lo at x+1), 3=W (lo at x-1). */
static void add_stair_flight(
    DynVec *dv, const MK_World *w,
    int32_t tx, int32_t ty, int dir,
    float h_hi, float h_lo,
    float gr, float gg, float gb,
    float sr, float sg, float sb
) {
    const float run_tot = 0.44f;
    float dh = h_hi - h_lo;
    int n_steps = (dh >= 0.48f) ? 4 : ((dh >= 0.25f) ? 3 : 2);
    float step_run = run_tot / (float)n_steps;
    float step_rise = dh / (float)n_steps;
    float z_bias = (dir >= 2) ? 0.0015f : 0.0f; /* Prevents concave-corner coplanar z-fighting */
    float x0 = (float)tx, x1 = x0 + 1.0f;
    float y0 = (float)ty, y1 = y0 + 1.0f;
    /* Slightly warmer/brighter tread + high-contrast anti-slip nosing strip for clear readability */
    float tr = fminf(1.0f, gr * 0.98f + 0.02f), tg = fminf(1.0f, gg * 0.98f + 0.02f), tb = fminf(1.0f, gb * 0.98f + 0.02f);
    float nr = fminf(1.0f, gr * 1.18f + 0.05f), ng = fminf(1.0f, gg * 1.16f + 0.04f), nb = fminf(1.0f, gb * 1.12f + 0.03f);
    float rr = sr * 0.68f, rg = sg * 0.68f, rb = sb * 0.72f;
    float cr = sr * 0.78f, cg = sg * 0.78f, cb = sb * 0.82f;
    int cont_neg = 0, cont_pos = 0;

    if (dir == 0) {
        cont_neg = mk_is_stair_edge(w, tx - 1, ty, tx - 1, ty - 1);
        cont_pos = mk_is_stair_edge(w, tx + 1, ty, tx + 1, ty - 1);
    } else if (dir == 1) {
        cont_neg = mk_is_stair_edge(w, tx - 1, ty, tx - 1, ty + 1);
        cont_pos = mk_is_stair_edge(w, tx + 1, ty, tx + 1, ty + 1);
    } else if (dir == 2) {
        cont_neg = mk_is_stair_edge(w, tx, ty - 1, tx + 1, ty - 1);
        cont_pos = mk_is_stair_edge(w, tx, ty + 1, tx + 1, ty + 1);
    } else {
        cont_neg = mk_is_stair_edge(w, tx, ty - 1, tx - 1, ty - 1);
        cont_pos = mk_is_stair_edge(w, tx, ty + 1, tx - 1, ty + 1);
    }

    for (int k = 0; k < n_steps; ++k) {
        float zb = h_lo + step_rise * (float)k + z_bias;
        float zt = h_lo + step_rise * (float)(k + 1) + z_bias;
        float d0 = run_tot - step_run * (float)k;         /* front edge distance from upper tile edge */
        float d1 = run_tot - step_run * (float)(k + 1);   /* back edge distance */
        float dn = d0 - fminf(0.032f, step_run * 0.30f);  /* bright nosing strip */
        if (dir == 0) {
            /* South edge y0 -> protrudes toward y0 - 0.44 */
            float yf = y0 - d0, yn = y0 - dn, yb = y0 - d1;
            float a[3]={x0,yf,zb}, b[3]={x1,yf,zb}, c[3]={x1,yf,zt}, d[3]={x0,yf,zt};
            float n0[3]={x0,yf,zt}, n1[3]={x1,yf,zt}, n2[3]={x1,yn,zt}, n3[3]={x0,yn,zt};
            float t0[3]={x0,yn,zt}, t1[3]={x1,yn,zt}, t2[3]={x1,yb,zt}, t3[3]={x0,yb,zt};
            add_quad_ao(dv, a, b, c, d, 0.0f, -1.0f, 0.0f, rr, rg, rb, 0.46f, 0.46f, 0.96f, 0.96f);
            add_quad_ao(dv, n0, n1, n2, n3, 0.0f, 0.0f, 1.0f, nr, ng, nb, 1.0f, 1.0f, 0.98f, 0.98f);
            add_quad_ao(dv, t0, t1, t2, t3, 0.0f, 0.0f, 1.0f, tr, tg, tb, 0.96f, 0.96f, 0.78f, 0.78f);
            if (!cont_neg) {
                float s0[3]={x0,y0,h_lo+z_bias}, s1[3]={x0,yf,h_lo+z_bias}, s2[3]={x0,yf,zt}, s3[3]={x0,y0,zt};
                add_quad_ao(dv, s0, s1, s2, s3, -1.0f, 0.0f, 0.0f, cr, cg, cb, 0.55f, 0.55f, 0.95f, 0.95f);
            }
            if (!cont_pos) {
                float s0[3]={x1,yf,h_lo+z_bias}, s1[3]={x1,y0,h_lo+z_bias}, s2[3]={x1,y0,zt}, s3[3]={x1,yf,zt};
                add_quad_ao(dv, s0, s1, s2, s3,  1.0f, 0.0f, 0.0f, cr, cg, cb, 0.55f, 0.55f, 0.95f, 0.95f);
            }
        } else if (dir == 1) {
            /* North edge y1 -> protrudes toward y1 + 0.44 */
            float yf = y1 + d0, yn = y1 + dn, yb = y1 + d1;
            float a[3]={x1,yf,zb}, b[3]={x0,yf,zb}, c[3]={x0,yf,zt}, d[3]={x1,yf,zt};
            float n0[3]={x0,yn,zt}, n1[3]={x1,yn,zt}, n2[3]={x1,yf,zt}, n3[3]={x0,yf,zt};
            float t0[3]={x0,yb,zt}, t1[3]={x1,yb,zt}, t2[3]={x1,yn,zt}, t3[3]={x0,yn,zt};
            add_quad_ao(dv, a, b, c, d, 0.0f,  1.0f, 0.0f, rr * 0.88f, rg * 0.88f, rb * 0.92f, 0.46f, 0.46f, 0.96f, 0.96f);
            add_quad_ao(dv, n0, n1, n2, n3, 0.0f, 0.0f, 1.0f, nr, ng, nb, 0.98f, 0.98f, 1.0f, 1.0f);
            add_quad_ao(dv, t0, t1, t2, t3, 0.0f, 0.0f, 1.0f, tr, tg, tb, 0.78f, 0.78f, 0.96f, 0.96f);
            if (!cont_neg) {
                float s0[3]={x0,yf,h_lo+z_bias}, s1[3]={x0,y1,h_lo+z_bias}, s2[3]={x0,y1,zt}, s3[3]={x0,yf,zt};
                add_quad_ao(dv, s0, s1, s2, s3, -1.0f, 0.0f, 0.0f, cr, cg, cb, 0.55f, 0.55f, 0.95f, 0.95f);
            }
            if (!cont_pos) {
                float s0[3]={x1,y1,h_lo+z_bias}, s1[3]={x1,yf,h_lo+z_bias}, s2[3]={x1,yf,zt}, s3[3]={x1,y1,zt};
                add_quad_ao(dv, s0, s1, s2, s3,  1.0f, 0.0f, 0.0f, cr, cg, cb, 0.55f, 0.55f, 0.95f, 0.95f);
            }
        } else if (dir == 2) {
            /* East edge x1 -> protrudes toward x1 + 0.44 */
            float xf = x1 + d0, xn = x1 + dn, xb = x1 + d1;
            float a[3]={xf,y0,zb}, b[3]={xf,y1,zb}, c[3]={xf,y1,zt}, d[3]={xf,y0,zt};
            float n0[3]={xn,y0,zt}, n1[3]={xf,y0,zt}, n2[3]={xf,y1,zt}, n3[3]={xn,y1,zt};
            float t0[3]={xb,y0,zt}, t1[3]={xn,y0,zt}, t2[3]={xn,y1,zt}, t3[3]={xb,y1,zt};
            add_quad_ao(dv, a, b, c, d,  1.0f, 0.0f, 0.0f, rr * 0.94f, rg * 0.94f, rb * 0.96f, 0.46f, 0.46f, 0.96f, 0.96f);
            add_quad_ao(dv, n0, n1, n2, n3, 0.0f, 0.0f, 1.0f, nr, ng, nb, 0.98f, 1.0f, 1.0f, 0.98f);
            add_quad_ao(dv, t0, t1, t2, t3, 0.0f, 0.0f, 1.0f, tr, tg, tb, 0.78f, 0.96f, 0.96f, 0.78f);
            if (!cont_neg) {
                float s0[3]={x1,y0,h_lo+z_bias}, s1[3]={xf,y0,h_lo+z_bias}, s2[3]={xf,y0,zt}, s3[3]={x1,y0,zt};
                add_quad_ao(dv, s0, s1, s2, s3, 0.0f, -1.0f, 0.0f, cr, cg, cb, 0.55f, 0.55f, 0.95f, 0.95f);
            }
            if (!cont_pos) {
                float s0[3]={xf,y1,h_lo+z_bias}, s1[3]={x1,y1,h_lo+z_bias}, s2[3]={x1,y1,zt}, s3[3]={xf,y1,zt};
                add_quad_ao(dv, s0, s1, s2, s3, 0.0f,  1.0f, 0.0f, cr, cg, cb, 0.55f, 0.55f, 0.95f, 0.95f);
            }
        } else {
            /* West edge x0 -> protrudes toward x0 - 0.44 */
            float xf = x0 - d0, xn = x0 - dn, xb = x0 - d1;
            float a[3]={xf,y1,zb}, b[3]={xf,y0,zb}, c[3]={xf,y0,zt}, d[3]={xf,y1,zt};
            float n0[3]={xf,y0,zt}, n1[3]={xn,y0,zt}, n2[3]={xn,y1,zt}, n3[3]={xf,y1,zt};
            float t0[3]={xn,y0,zt}, t1[3]={xb,y0,zt}, t2[3]={xb,y1,zt}, t3[3]={xn,y1,zt};
            add_quad_ao(dv, a, b, c, d, -1.0f, 0.0f, 0.0f, rr * 0.80f, rg * 0.80f, rb * 0.84f, 0.46f, 0.46f, 0.96f, 0.96f);
            add_quad_ao(dv, n0, n1, n2, n3, 0.0f, 0.0f, 1.0f, nr, ng, nb, 1.0f, 0.98f, 0.98f, 1.0f);
            add_quad_ao(dv, t0, t1, t2, t3, 0.0f, 0.0f, 1.0f, tr, tg, tb, 0.96f, 0.78f, 0.78f, 0.96f);
            if (!cont_neg) {
                float s0[3]={xf,y0,h_lo+z_bias}, s1[3]={x0,y0,h_lo+z_bias}, s2[3]={x0,y0,zt}, s3[3]={xf,y0,zt};
                add_quad_ao(dv, s0, s1, s2, s3, 0.0f, -1.0f, 0.0f, cr, cg, cb, 0.55f, 0.55f, 0.95f, 0.95f);
            }
            if (!cont_pos) {
                float s0[3]={x0,y1,h_lo+z_bias}, s1[3]={xf,y1,h_lo+z_bias}, s2[3]={xf,y1,zt}, s3[3]={x0,y1,zt};
                add_quad_ao(dv, s0, s1, s2, s3, 0.0f,  1.0f, 0.0f, cr, cg, cb, 0.55f, 0.55f, 0.95f, 0.95f);
            }
        }
    }
}

static void rebuild_terrain_mesh(MK_Renderer *r, MK_World *w) {
    DynVec dv;
    uint32_t mw = w->cfg.map_w;
    uint32_t mh = w->cfg.map_h;
    const uint32_t cs = 16u;
    uint32_t cnx = (mw + cs - 1u) / cs;
    uint32_t cny = (mh + cs - 1u) / cs;
    uint32_t cmax = cnx * cny;
    memset(&dv, 0, sizeof(dv));

    if (cmax > r->terrain_chunk_cap) {
        TerrainChunk *p = (TerrainChunk *)realloc(r->terrain_chunks, (size_t)cmax * sizeof(TerrainChunk));
        if (p) {
            r->terrain_chunks = p;
            r->terrain_chunk_cap = cmax;
        }
    }
    r->terrain_chunk_count = 0u;

    for (uint32_t cy_i = 0u; cy_i < cny; ++cy_i) {
        uint32_t y_beg = cy_i * cs;
        uint32_t y_end = y_beg + cs;
        if (y_end > mh) y_end = mh;
        for (uint32_t cx_i = 0u; cx_i < cnx; ++cx_i) {
            uint32_t x_beg = cx_i * cs;
            uint32_t x_end = x_beg + cs;
            uint32_t v0 = dv.vcount;
            uint32_t i0 = dv.icount;
            if (x_end > mw) x_end = mw;
            for (uint32_t ty = y_beg; ty < y_end; ++ty) {
                for (uint32_t tx = x_beg; tx < x_end; ++tx) {
            uint32_t idx = ty * mw + tx;
            uint8_t tile = w->tiles[idx];
            float h = w->tile_height[idx];
            float x0 = (float)tx, x1 = x0 + 1.0f;
            float y0 = (float)ty, y1 = y0 + 1.0f;
            float gr, gg, gb;
            float checker = ((tx + ty) & 1u) ? 0.026f : 0.0f;
            int has_c = (r->tile_colors && idx < r->tile_color_count && (r->tile_colors[idx] >> 24) != 0u);
            uint8_t style = has_c ? (uint8_t)(r->tile_colors[idx] >> 24) : (uint8_t)MK_TSTYLE_AUTO;
            float raw_r = 0.0f, raw_g = 0.0f, raw_b = 0.0f;
            int need_floor_under_high = (style == MK_TSTYLE_SERVER_RACK || style == MK_TSTYLE_ARCHON_CORE ||
                                         style == MK_TSTYLE_PILLAR || style == MK_TSTYLE_CONTAINER ||
                                         style == MK_TSTYLE_BARS);

            if (has_c) {
                uint32_t tc = r->tile_colors[idx];
                raw_r = (float)(tc & 0xFFu) / 255.0f;
                raw_g = (float)((tc >> 8) & 0xFFu) / 255.0f;
                raw_b = (float)((tc >> 16) & 0xFFu) / 255.0f;
                gr = raw_r + checker; gg = raw_g + checker; gb = raw_b + checker;
                if (gr > 1.0f) gr = 1.0f;
                if (gg > 1.0f) gg = 1.0f;
                if (gb > 1.0f) gb = 1.0f;
            } else if (tile & MK_TILE_DIFFICULT) {
                gr = 0.44f + checker; gg = 0.34f + checker * 0.8f; gb = 0.24f + checker * 0.5f;
            } else if (h > 0.25f) {
                gr = 0.34f + checker; gg = 0.37f + checker; gb = 0.40f + checker;
            } else {
                gr = 0.30f + checker; gg = 0.31f + checker; gb = 0.28f + checker;
            }

            /* Floor quad: skip underneath solid full-tile walls; under cover props, inherit surrounding floor! */
            if (!(tile & MK_TILE_HIGH_COVER) || need_floor_under_high) {
                float p0[3] = { x0, y0, h }, p1[3] = { x1, y0, h };
                float p2[3] = { x1, y1, h }, p3[3] = { x0, y1, h };
                float ao0 = calc_corner_ao(w, (int32_t)tx, (int32_t)ty, -1, -1, h);
                float ao1 = calc_corner_ao(w, (int32_t)tx, (int32_t)ty,  1, -1, h);
                float ao2 = calc_corner_ao(w, (int32_t)tx, (int32_t)ty,  1,  1, h);
                float ao3 = calc_corner_ao(w, (int32_t)tx, (int32_t)ty, -1,  1, h);
                float fr = gr, fg = gg, fb = gb;
                if (tile & (MK_TILE_LOW_COVER | MK_TILE_HIGH_COVER)) {
                    sample_neighbor_floor_rgb(r, w, (int32_t)tx, (int32_t)ty, h, gr, gg, gb, &fr, &fg, &fb);
                    fr = fminf(1.0f, fr + checker);
                    fg = fminf(1.0f, fg + checker);
                    fb = fminf(1.0f, fb + checker);
                }
                add_quad_ao(&dv, p0, p1, p2, p3, 0.0f, 0.0f, 1.0f, fr, fg, fb, ao0, ao1, ao2, ao3);
            }
            {
                float hn = mk_get_tile_height(w, (int32_t)tx, (int32_t)ty + 1);
                float hs = mk_get_tile_height(w, (int32_t)tx, (int32_t)ty - 1);
                float he = mk_get_tile_height(w, (int32_t)tx + 1, (int32_t)ty);
                float hw = mk_get_tile_height(w, (int32_t)tx - 1, (int32_t)ty);
                float sr = has_c ? gr * 0.72f : 0.25f;
                float sg = has_c ? gg * 0.72f : 0.26f;
                float sb = has_c ? gb * 0.72f : 0.28f;
                if (h > hs + 0.01f) {
                    if (mk_is_stair_edge(w, (int32_t)tx, (int32_t)ty, (int32_t)tx, (int32_t)ty - 1)) {
                        add_stair_flight(&dv, w, (int32_t)tx, (int32_t)ty, 0, h, hs, gr, gg, gb, sr, sg, sb);
                    } else {
                        float a[3]={x0,y0,hs}, b[3]={x1,y0,hs}, c[3]={x1,y0,h}, d[3]={x0,y0,h};
                        add_quad_ao(&dv, a, b, c, d, 0.0f, -1.0f, 0.0f, sr, sg, sb, 0.45f, 0.45f, 1.0f, 1.0f);
                    }
                }
                if (h > hn + 0.01f) {
                    if (mk_is_stair_edge(w, (int32_t)tx, (int32_t)ty, (int32_t)tx, (int32_t)ty + 1)) {
                        add_stair_flight(&dv, w, (int32_t)tx, (int32_t)ty, 1, h, hn, gr, gg, gb, sr, sg, sb);
                    } else {
                        float a[3]={x1,y1,hn}, b[3]={x0,y1,hn}, c[3]={x0,y1,h}, d[3]={x1,y1,h};
                        add_quad_ao(&dv, a, b, c, d, 0.0f,  1.0f, 0.0f, sr * 0.86f, sg * 0.86f, sb * 0.90f, 0.45f, 0.45f, 1.0f, 1.0f);
                    }
                }
                if (h > he + 0.01f) {
                    if (mk_is_stair_edge(w, (int32_t)tx, (int32_t)ty, (int32_t)tx + 1, (int32_t)ty)) {
                        add_stair_flight(&dv, w, (int32_t)tx, (int32_t)ty, 2, h, he, gr, gg, gb, sr, sg, sb);
                    } else {
                        float a[3]={x1,y0,he}, b[3]={x1,y1,he}, c[3]={x1,y1,h}, d[3]={x1,y0,h};
                        add_quad_ao(&dv, a, b, c, d, 1.0f,  0.0f, 0.0f, sr * 0.92f, sg * 0.92f, sb * 0.96f, 0.45f, 0.45f, 1.0f, 1.0f);
                    }
                }
                if (h > hw + 0.01f) {
                    if (mk_is_stair_edge(w, (int32_t)tx, (int32_t)ty, (int32_t)tx - 1, (int32_t)ty)) {
                        add_stair_flight(&dv, w, (int32_t)tx, (int32_t)ty, 3, h, hw, gr, gg, gb, sr, sg, sb);
                    } else {
                        float a[3]={x0,y1,hw}, b[3]={x0,y0,hw}, c[3]={x0,y0,h}, d[3]={x0,y1,h};
                        add_quad_ao(&dv, a, b, c, d,-1.0f,  0.0f, 0.0f, sr * 0.78f, sg * 0.78f, sb * 0.82f, 0.45f, 0.45f, 1.0f, 1.0f);
                    }
                }
            }
            if (tile & MK_TILE_HIGH_COVER) {
                float wr = has_c ? gr : 0.56f, wg = has_c ? gg : 0.55f, wb = has_c ? gb : 0.53f;
                float cx = x0 + 0.5f, cy = y0 + 0.5f;
                if (style == MK_TSTYLE_BARS) {
                    int bn = is_high_neighbor(w, (int32_t)tx, (int32_t)ty + 1, h);
                    int bs = is_high_neighbor(w, (int32_t)tx, (int32_t)ty - 1, h);
                    int be = is_high_neighbor(w, (int32_t)tx + 1, (int32_t)ty, h);
                    int bw = is_high_neighbor(w, (int32_t)tx - 1, (int32_t)ty, h);
                    int ns_axis = (bn || bs) && !(be || bw);
                    add_tile_bars(&dv, cx, cy, h, ns_axis, 1, wr, wg, wb);
                } else if (style == MK_TSTYLE_SERVER_RACK) {
                    add_tile_server_rack(&dv, cx, cy, h);
                } else if (style == MK_TSTYLE_ARCHON_CORE) {
                    add_tile_archon_core(&dv, cx, cy, h);
                } else if (style == MK_TSTYLE_PILLAR) {
                    add_tile_pillar(&dv, cx, cy, h, wr, wg, wb);
                } else if (style == MK_TSTYLE_CONTAINER) {
                    int cn = is_style_neighbor(r, w, (int32_t)tx, (int32_t)ty + 1, h, MK_TILE_HIGH_COVER, MK_TSTYLE_CONTAINER);
                    int cs = is_style_neighbor(r, w, (int32_t)tx, (int32_t)ty - 1, h, MK_TILE_HIGH_COVER, MK_TSTYLE_CONTAINER);
                    int ce = is_style_neighbor(r, w, (int32_t)tx + 1, (int32_t)ty, h, MK_TILE_HIGH_COVER, MK_TSTYLE_CONTAINER);
                    int cw = is_style_neighbor(r, w, (int32_t)tx - 1, (int32_t)ty, h, MK_TILE_HIGH_COVER, MK_TSTYLE_CONTAINER);
                    add_tile_container(&dv, x0, y0, x1, y1, h, 2.30f, wr, wg, wb, cn, cs, ce, cw);
                } else {
                    int cn = is_high_neighbor(w, (int32_t)tx, (int32_t)ty + 1, h);
                    int cs = is_high_neighbor(w, (int32_t)tx, (int32_t)ty - 1, h);
                    int ce = is_high_neighbor(w, (int32_t)tx + 1, (int32_t)ty, h);
                    int cw = is_high_neighbor(w, (int32_t)tx - 1, (int32_t)ty, h);
                    int n_adj = cn + cs + ce + cw;
                    float cap_r = fminf(1.0f, wr * 1.16f), cap_g = fminf(1.0f, wg * 1.16f), cap_b = fminf(1.0f, wb * 1.16f);
                    if (n_adj == 4) {
                        float p0[3] = { x0, y0, h + 2.40f }, p1[3] = { x1, y0, h + 2.40f };
                        float p2[3] = { x1, y1, h + 2.40f }, p3[3] = { x0, y1, h + 2.40f };
                        add_quad(&dv, p0, p1, p2, p3, 0.0f, 0.0f, 1.0f, cap_r, cap_g, cap_b);
                    } else if (n_adj == 0) {
                        /* Standalone untagged column -> automatic industrial steel-flanged pillar */
                        add_tile_pillar(&dv, cx, cy, h, wr, wg, wb);
                    } else {
                        float wx0 = cw ? x0 : (x0 + 0.02f), wx1 = ce ? x1 : (x1 - 0.02f);
                        float wy0 = cs ? y0 : (y0 + 0.02f), wy1 = cn ? y1 : (y1 - 0.02f);
                        add_wall_culled(&dv, wx0, wy0, wx1, wy1, h + 0.16f, h + 2.22f, wr, wg, wb, 1.10f, 0.54f, cn, cs, ce, cw);
                        add_wall_culled(&dv, cw ? x0 : (x0 - 0.01f), cs ? y0 : (y0 - 0.01f),
                                             ce ? x1 : (x1 + 0.01f), cn ? y1 : (y1 + 0.01f),
                                             h + 2.22f, h + 2.40f, cap_r, cap_g, cap_b, 1.06f, 0.78f, cn, cs, ce, cw);
                        add_wall_culled(&dv, x0, y0, x1, y1, h, h + 0.18f, wr * 0.42f, wg * 0.42f, wb * 0.45f, 0.95f, 0.70f, cn, cs, ce, cw);
                        if (n_adj <= 2 && !((cn && cs) || (ce && cw))) {
                            add_box_ao(&dv, x0 + 0.5f, y0 + 0.5f, h + 0.18f, 1.02f, 1.02f, 2.02f,
                                       wr * 0.88f, wg * 0.88f, wb * 0.90f, 1.08f, 0.62f, 0.56f);
                        }
                    }
                }
            } else if (tile & MK_TILE_LOW_COVER) {
                float cr = has_c ? gr : 0.62f, cg = has_c ? gg : 0.46f, cb = has_c ? gb : 0.30f;
                float cx = x0 + 0.5f, cy = y0 + 0.5f;
                uint32_t th = (tx * 73856093u) ^ (ty * 19349663u);
                int ln = is_cover_neighbor(w, (int32_t)tx, (int32_t)ty + 1, h);
                int ls = is_cover_neighbor(w, (int32_t)tx, (int32_t)ty - 1, h);
                int le = is_cover_neighbor(w, (int32_t)tx + 1, (int32_t)ty, h);
                int lw = is_cover_neighbor(w, (int32_t)tx - 1, (int32_t)ty, h);
                /* Resolve explicit architectural style (or backward-compatible AUTO inference) */
                uint8_t st = style;
                if (st == MK_TSTYLE_AUTO) {
                    if (has_c && h < 0.12f && raw_b > raw_r + 0.045f && (raw_b - raw_r) < 0.145f &&
                        raw_b > 0.28f && raw_b < 0.415f && raw_g < 0.375f) {
                        st = MK_TSTYLE_BARS;
                    } else if (has_c && raw_b > raw_r * 1.35f && raw_b > 0.55f) {
                        st = MK_TSTYLE_CONSOLE;
                    } else if (has_c && raw_g > raw_r * 1.25f && raw_g > raw_b * 1.15f) {
                        st = MK_TSTYLE_MEDCHEST;
                    } else if (has_c && ((raw_r > 0.61f && raw_r > raw_g * 1.75f && raw_b < 0.28f) ||
                                         (raw_r > 0.62f && raw_g > 0.45f && raw_b < 0.228f))) {
                        st = MK_TSTYLE_STALL;
                    }
                }

                if (st == MK_TSTYLE_BARS) {
                    int ns_axis = (ln || ls) && !(le && lw);
                    add_tile_bars(&dv, cx, cy, h, ns_axis, 0, cr, cg, cb);
                } else if (st == MK_TSTYLE_CONSOLE) {
                    /* Sloped industrial CRT workstation desk + keyboard deck + glowing display hood */
                    add_box_ao(&dv, cx, cy, h, 0.78f, 0.64f, 0.66f, 0.20f, 0.24f, 0.30f, 1.10f, 0.62f, 0.58f);
                    add_box(&dv, cx, cy + 0.04f, h + 0.66f, 0.84f, 0.70f, 0.08f, 0.34f, 0.39f, 0.46f, 1.08f, 0.72f);
                    add_box(&dv, cx, cy + 0.22f, h + 0.74f, 0.62f, 0.20f, 0.05f, 0.16f, 0.19f, 0.24f, 1.08f, 0.76f);
                    add_box(&dv, cx, cy - 0.10f, h + 0.74f, 0.62f, 0.36f, 0.42f, 0.16f, 0.20f, 0.26f, 1.08f, 0.66f);
                    add_box(&dv, cx, cy + 0.09f, h + 0.82f, 0.50f, 0.05f, 0.26f,
                            fminf(1.0f, cr * 1.4f), fminf(1.0f, cg * 1.3f), fminf(1.0f, cb * 1.25f), 1.05f, 0.92f);
                } else if (st == MK_TSTYLE_MEDCHEST) {
                    add_box_ao(&dv, cx, cy, h, 0.84f, 0.58f, 0.60f, cr * 0.84f, cg * 0.88f, cb * 0.82f, 1.10f, 0.64f, 0.62f);
                    add_box(&dv, cx, cy, h + 0.60f, 0.88f, 0.62f, 0.11f, cr, cg, cb, 1.10f, 0.74f);
                    add_box(&dv, cx, cy, h + 0.71f, 0.34f, 0.12f, 0.04f, 0.94f, 0.96f, 0.96f, 1.05f, 0.90f);
                    add_box(&dv, cx, cy, h + 0.71f, 0.12f, 0.34f, 0.04f, 0.94f, 0.96f, 0.96f, 1.05f, 0.90f);
                } else if (st == MK_TSTYLE_BUNK) {
                    add_tile_bunk(&dv, cx, cy, h, (lw || le) ? 0 : 1);
                } else if (st == MK_TSTYLE_DRAIN_STASH) {
                    add_tile_drain_stash(&dv, cx, cy, h);
                } else if (st == MK_TSTYLE_PUMP) {
                    add_tile_pump(&dv, cx, cy, h, (th & 1u) ? 1 : 0);
                } else if (st == MK_TSTYLE_SANDBAG_WALL) {
                    int ew = (le || lw) ? 1 : ((ln || ls) ? 0 : ((th & 1u) ? 1 : 0));
                    add_tile_sandbag_wall(&dv, cx, cy, h, ew);
                } else if (st == MK_TSTYLE_PALLET) {
                    add_tile_pallet(&dv, cx, cy, h, th, cr, cg, cb);
                } else if (st == MK_TSTYLE_STEAM_VALVE) {
                    add_tile_steam_valve(&dv, cx, cy, h);
                } else if (st == MK_TSTYLE_FORGE_MACH) {
                    add_tile_forge_mach(&dv, cx, cy, h, th);
                } else if (st == MK_TSTYLE_STALL) {
                    int sn = is_style_neighbor(r, w, (int32_t)tx, (int32_t)ty + 1, h, MK_TILE_LOW_COVER, MK_TSTYLE_STALL);
                    int ss = is_style_neighbor(r, w, (int32_t)tx, (int32_t)ty - 1, h, MK_TILE_LOW_COVER, MK_TSTYLE_STALL);
                    int se = is_style_neighbor(r, w, (int32_t)tx + 1, (int32_t)ty, h, MK_TILE_LOW_COVER, MK_TSTYLE_STALL);
                    int sw = is_style_neighbor(r, w, (int32_t)tx - 1, (int32_t)ty, h, MK_TILE_LOW_COVER, MK_TSTYLE_STALL);
                    add_tile_stall(&dv, cx, cy, h, sn, ss, se, sw, cr, cg, cb);
                } else if (st == MK_TSTYLE_SALVAGE) {
                    add_tile_salvage(&dv, cx, cy, h);
                } else if (st == MK_TSTYLE_BLAST_SHIELD) {
                    add_tile_blast_shield(&dv, cx, cy, h, (ln || ls) ? 1 : 0);
                } else if (st == MK_TSTYLE_CONTAINER) {
                    int cn = is_style_neighbor(r, w, (int32_t)tx, (int32_t)ty + 1, h, MK_TILE_LOW_COVER, MK_TSTYLE_CONTAINER);
                    int cs = is_style_neighbor(r, w, (int32_t)tx, (int32_t)ty - 1, h, MK_TILE_LOW_COVER, MK_TSTYLE_CONTAINER);
                    int ce = is_style_neighbor(r, w, (int32_t)tx + 1, (int32_t)ty, h, MK_TILE_LOW_COVER, MK_TSTYLE_CONTAINER);
                    int cw = is_style_neighbor(r, w, (int32_t)tx - 1, (int32_t)ty, h, MK_TILE_LOW_COVER, MK_TSTYLE_CONTAINER);
                    add_tile_container(&dv, x0, y0, x1, y1, h, 1.12f, cr, cg, cb, cn, cs, ce, cw);
                } else if ((le || lw) && (ln || ls)) {
                    /* AUTO multi-tile 2D low-cover cluster -> unified corrugated cargo container (no mini-cubicle grid!) */
                    int cn = (mk_get_tile(w, (int32_t)tx, (int32_t)ty + 1) & MK_TILE_LOW_COVER) != 0u;
                    int cs = (mk_get_tile(w, (int32_t)tx, (int32_t)ty - 1) & MK_TILE_LOW_COVER) != 0u;
                    int ce = (mk_get_tile(w, (int32_t)tx + 1, (int32_t)ty) & MK_TILE_LOW_COVER) != 0u;
                    int cw = (mk_get_tile(w, (int32_t)tx - 1, (int32_t)ty) & MK_TILE_LOW_COVER) != 0u;
                    add_tile_container(&dv, x0, y0, x1, y1, h, 0.96f, cr, cg, cb, cn, cs, ce, cw);
                } else if ((le || lw) && !(ln || ls)) {
                    /* Linked E/W concrete/steel tactical jersey barricade */
                    add_box_ao(&dv, cx, cy, h, 1.00f, 0.56f, 0.78f, cr, cg, cb, 1.12f, 0.62f, 0.60f);
                    add_box(&dv, cx, cy, h + 0.78f, 1.00f, 0.44f, 0.14f, fminf(1.0f, cr * 1.14f), fminf(1.0f, cg * 1.14f), fminf(1.0f, cb * 1.14f), 1.06f, 0.72f);
                    add_box(&dv, cx, cy, h, 1.00f, 0.68f, 0.16f, cr * 0.50f, cg * 0.50f, cb * 0.52f, 1.0f, 0.78f);
                } else if ((ln || ls) && !(le || lw)) {
                    /* Linked N/S concrete/steel tactical jersey barricade */
                    add_box_ao(&dv, cx, cy, h, 0.56f, 1.00f, 0.78f, cr, cg, cb, 1.12f, 0.62f, 0.60f);
                    add_box(&dv, cx, cy, h + 0.78f, 0.44f, 1.00f, 0.14f, fminf(1.0f, cr * 1.14f), fminf(1.0f, cg * 1.14f), fminf(1.0f, cb * 1.14f), 1.06f, 0.72f);
                    add_box(&dv, cx, cy, h, 0.68f, 1.00f, 0.16f, cr * 0.50f, cg * 0.50f, cb * 0.52f, 1.0f, 0.78f);
                } else {
                    /* Default AUTO single low-cover -> realistic slatted cargo pallet instead of beehive cubicle */
                    add_tile_pallet(&dv, cx, cy, h, th, cr, cg, cb);
                }
            }
                }
            }
            if (dv.icount > i0 && dv.vcount > v0 && r->terrain_chunks && r->terrain_chunk_count < r->terrain_chunk_cap) {
                TerrainChunk *ch = &r->terrain_chunks[r->terrain_chunk_count++];
                float xlo = dv.verts[v0].px, xhi = xlo;
                float ylo = dv.verts[v0].py, yhi = ylo;
                float zlo = dv.verts[v0].pz, zhi = zlo;
                for (uint32_t vi = v0 + 1u; vi < dv.vcount; ++vi) {
                    float vx = dv.verts[vi].px, vy = dv.verts[vi].py, vz = dv.verts[vi].pz;
                    if (vx < xlo) xlo = vx; else if (vx > xhi) xhi = vx;
                    if (vy < ylo) ylo = vy; else if (vy > yhi) yhi = vy;
                    if (vz < zlo) zlo = vz; else if (vz > zhi) zhi = vz;
                }
                ch->first_idx   = i0;
                ch->index_count = dv.icount - i0;
                ch->min_x = xlo - 0.05f; ch->max_x = xhi + 0.05f;
                ch->min_y = ylo - 0.05f; ch->max_y = yhi + 0.05f;
                ch->min_z = zlo - 0.05f; ch->max_z = zhi + 0.05f;
            }
        }
    }

    if (!r->terrain_vao) {
        glGenVertexArrays(1, &r->terrain_vao);
        glGenBuffers(1, &r->terrain_vbo);
        glGenBuffers(1, &r->terrain_ibo);
    }
    glBindVertexArray(r->terrain_vao);
    glBindBuffer(GL_ARRAY_BUFFER, r->terrain_vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(dv.vcount * sizeof(MeshVert)), dv.verts, GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, r->terrain_ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(dv.icount * sizeof(uint32_t)), dv.inds, GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(MeshVert), (const void *)offsetof(MeshVert, px));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(MeshVert), (const void *)offsetof(MeshVert, nx));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, sizeof(MeshVert), (const void *)offsetof(MeshVert, r));
    glBindVertexArray(0);

    r->terrain_index_count = dv.icount;
    r->terrain_rebuilds++;
    r->terrain_dirty = 0;
    dv_free(&dv);
    mk_clear_dirty_atlas_bits(w);
}

/* =========================================================================
 * SHARED VERTEX SHADERS + FORWARD MULTI-LIGHT FRAGMENT SHADERS
 * ========================================================================= */
static const char *TERRAIN_VS =
    "#version 300 es\n"
    "layout(location=0) in vec3 aPos;\n"
    "layout(location=1) in vec3 aNormal;\n"
    "layout(location=2) in vec3 aColor;\n"
    "uniform mat4 uViewProj;\n"
    "out vec3 vWorldPos;\n"
    "out vec3 vNormal;\n"
    "out vec3 vColor;\n"
    "void main() {\n"
    "    vWorldPos = aPos;\n"
    "    vNormal = aNormal;\n"
    "    vColor = aColor;\n"
    "    gl_Position = uViewProj * vec4(aPos, 1.0);\n"
    "}\n";

/* Shared GPU biomechanical vertex animation (split into C99-safe chunks < 3500 B).
 * Uses location=7 (per-vertex bone/seg_t/weight/flags) and location=8 (per-instance
 * packed twist/move_angle/clip/stride_q/action_t in sorted_inst.entity_id). */
static const char *MK_INST_ANIM_GLSL_A =
"layout(location=7) in vec4 aJoint;\n"
"layout(location=8) in vec4 aInstAnim2;\n"
"void mkRotX(inout vec3 p, inout vec3 n, vec3 piv, float a){\n"
" float c=cos(a),s=sin(a);vec3 q=p-piv;\n"
" p=vec3(q.x,c*q.y-s*q.z,s*q.y+c*q.z)+piv;\n"
"#ifndef MK_ZONLY\n"
" n=vec3(n.x,c*n.y-s*n.z,s*n.y+c*n.z);\n"
"#endif\n"
"}\n"
"void mkRotY(inout vec3 p, inout vec3 n, vec3 piv, float a){\n"
" float c=cos(a),s=sin(a);vec3 q=p-piv;\n"
" p=vec3(c*q.x+s*q.z,q.y,-s*q.x+c*q.z)+piv;\n"
"#ifndef MK_ZONLY\n"
" n=vec3(c*n.x+s*n.z,n.y,-s*n.x+c*n.z);\n"
"#endif\n"
"}\n"
"void mkRotZ(inout vec3 p, inout vec3 n, vec3 piv, float a){\n"
" float c=cos(a),s=sin(a);vec3 q=p-piv;\n"
" p=vec3(c*q.x-s*q.y,s*q.x+c*q.y,q.z)+piv;\n"
"#ifndef MK_ZONLY\n"
" n=vec3(c*n.x-s*n.y,s*n.x+c*n.y,n.z);\n"
"#endif\n"
"}\n"
"vec3 mkRVZ(vec3 q, float a){float c=cos(a),s=sin(a);return vec3(c*q.x-s*q.y,s*q.x+c*q.y,q.z);}\n"
"vec3 mkRVX(vec3 q, float a){float c=cos(a),s=sin(a);return vec3(q.x,c*q.y-s*q.z,s*q.y+c*q.z);}\n"
"vec4 mkFootTgt(float u, float side, float yH, float Lc, float duty, vec2 uDir,\n"
"               float walkW, float runW, float strfW, float crStand, float cbtW, float wS, float stair){\n"
" float unl=max(0.0,-side*wS);\n"
" float climbUp=max(0.0,stair), climbDn=max(0.0,-stair);\n"
" vec3 idleA=vec3(side*(0.095*cbtW+0.025*(1.0-cbtW))+unl*0.032, side*(yH+0.018*cbtW+unl*0.014), 0.080);\n"
" float halfS=0.5*duty*Lc, d, lift=0.0, fp=0.0;\n"
" if(u<duty){\n"
"  float s=u/duty;\n"
"  d=(0.5-s)*duty*Lc;\n"
"  if(s<0.16){fp=-0.30*(1.0-s/0.16);}\n"
"  else if(s>0.76){float r=(s-0.76)/0.24; fp=0.46*r; lift=0.048*r;}\n"
" }else{\n"
"  float sw=(u-duty)/(1.0-duty);\n"
"  float es=sw*sw*(3.0-2.0*sw);\n"
"  d=mix(-halfS,halfS,es);\n"
"  float sSin=sin(sw*3.14159265);\n"
"  float kick=sin(clamp(sw*1.38,0.0,1.0)*3.14159265);\n"
"  lift=sSin*(0.078+0.085*runW)+kick*0.085*runW+sSin*(0.175*climbUp+0.045*climbDn);\n"
"  fp=mix(0.46,-0.28,es);\n"
" }\n"
" float stepZ=d*(0.62*climbUp-0.56*climbDn);\n"
" fp=fp*(1.0-0.45*climbUp)+0.24*climbDn;\n"
" float latPad=side*(0.048*strfW);\n"
" float swClr=(u>=duty)?(sin(((u-duty)/(1.0-duty))*3.14159265)*0.036*strfW):0.0;\n"
" vec3 walkA=vec3(uDir.x*d+swClr, side*yH+latPad+uDir.y*d, 0.080+lift+stepZ);\n"
" vec3 A=mix(idleA, walkA, walkW);\n"
" float P=mix(0.0, fp*uDir.x, walkW);\n"
" if(crStand>0.01){\n"
"  vec3 crA=(side>0.0)?vec3(0.195,yH+0.026,0.080):vec3(-0.275,-yH-0.016,0.105);\n"
"  A=mix(A,crA,crStand); P=mix(P,(side>0.0)?0.0:0.78,crStand);\n"
" }\n"
" return vec4(A,P);\n"
"}\n";

static const char *MK_INST_ANIM_GLSL_A2 =
"void mkLegIK(int sub, float side, float yH, vec3 H, vec4 At, float strfW, float crW, int clampZ, float floorZ, inout vec3 p, inout vec3 n){\n"
" vec3 A=At.xyz; float fP=At.w;\n"
" vec3 v=A-H; float vl=max(length(v),1e-4); vec3 dir=v/vl;\n"
" float d=clamp(vl,0.12,0.757); vec3 Ae=H+dir*d;\n"
" float h=sqrt(max(0.1444-0.25*d*d,0.0));\n"
" vec3 pole=normalize(vec3(1.0, side*(0.13+0.12*strfW+0.12*crW), 0.05));\n"
" vec3 pp=pole-dir*dot(pole,dir); float pl=length(pp);\n"
" pp=(pl>1e-4)?(pp/pl):vec3(1.0,0.0,0.0);\n"
" vec3 K=H+dir*(0.5*d)+pp*h;\n"
" if(sub==2){\n"
"  p=p-vec3(0.0,side*yH,0.080)+Ae;\n"
"  mkRotY(p,n,Ae,fP);\n"
"  mkRotZ(p,n,Ae,side*0.085);\n"
"  if(clampZ==1)p.z=max(p.z,floorZ);\n"
" }else{\n"
"  vec3 P0=(sub==0)?H:K; vec3 P1=(sub==0)?K:Ae;\n"
"  vec3 Pb=(sub==0)?vec3(0.0,side*yH,0.840):vec3(0.0,side*yH,0.460);\n"
"  vec3 ez=normalize(P0-P1); vec3 ey=normalize(cross(ez,pp)); vec3 ex=cross(ey,ez);\n"
"  vec3 rel=p-Pb;\n"
"  p=P0+ex*rel.x+ey*rel.y+ez*rel.z;\n"
"#ifndef MK_ZONLY\n"
"  n=ex*n.x+ey*n.y+ez*n.z;\n"
"#endif\n"
" }\n"
"}\n"
"void mkArmIK(int sub, vec3 Sb, vec3 Eb, vec3 Wb, vec3 Wt, vec3 pole, inout vec3 p, inout vec3 n){\n"
" float Lu=length(Eb-Sb), Lf=length(Wb-Eb);\n"
" vec3 v=Wt-Sb; float vl=max(length(v),1e-4); vec3 dir=v/vl;\n"
" float d=clamp(vl, abs(Lu-Lf)+0.025, (Lu+Lf)*0.992);\n"
" float cosA=clamp((d*d+Lu*Lu-Lf*Lf)/(2.0*d*Lu), -0.999, 0.999);\n"
" float sinA=sqrt(max(1.0-cosA*cosA, 0.0));\n"
" vec3 pp=pole-dir*dot(pole,dir); float pl=length(pp);\n"
" pp=(pl>1e-4)?(pp/pl):vec3(0.0,0.0,-1.0);\n"
" vec3 E=Sb+dir*(Lu*cosA)+pp*(Lu*sinA);\n"
" vec3 We=Sb+dir*d;\n"
" vec3 P0b=(sub==0)?Sb:Eb, P1b=(sub==0)?Eb:Wb;\n"
" vec3 P0 =(sub==0)?Sb:E,  P1 =(sub==0)?E :We;\n"
" vec3 ez0=normalize(P0b-P1b);\n"
" vec3 v0=pole-ez0*dot(pole,ez0); float l0=length(v0);\n"
" v0=(l0>1e-4)?(v0/l0):vec3(0.0,0.0,-1.0);\n"
" vec3 ey0=normalize(cross(ez0,v0)); vec3 ex0=cross(ey0,ez0);\n"
" vec3 ez1=normalize(P0-P1);\n"
" vec3 v1=pole-ez1*dot(pole,ez1); float l1=length(v1);\n"
" v1=(l1>1e-4)?(v1/l1):vec3(0.0,0.0,-1.0);\n"
" vec3 ey1=normalize(cross(ez1,v1)); vec3 ex1=cross(ey1,ez1);\n"
" vec3 rel=p-P0b;\n"
" vec3 loc=vec3(dot(rel,ex0), dot(rel,ey0), dot(rel,ez0));\n"
" p=P0+ex1*loc.x+ey1*loc.y+ez1*loc.z;\n"
"#ifndef MK_ZONLY\n"
" vec3 nloc=vec3(dot(n,ex0), dot(n,ey0), dot(n,ez0));\n"
" n=ex1*nloc.x+ey1*nloc.y+ez1*nloc.z;\n"
"#endif\n"
"}\n";

/* Detail-preserving character palette: armor/jackets take the team hue while skin,
 * hair, leather gear, boots, hats, weapons, and visors preserve natural material color. */
static const char *MK_INST_PALETTE_GLSL =
"vec3 mkDetailTint(vec3 base, vec3 tint, int mid, vec3 localPos, vec4 joint){\n"
" if(mid==22)return tint;\n"
" if(mid>=23)return base; /* Complete Buddy meshes keep baked species colors. */\n"
" float peak=max(tint.r,max(tint.g,tint.b));\n"
" vec3 hue=tint/max(peak,0.001);\n"
" vec3 accent=mix(hue*0.72,vec3(0.54,0.56,0.60),0.68);\n"
" float lum=dot(base,vec3(0.299,0.587,0.114));\n"
" float secondary=smoothstep(0.24,0.34,lum)*(1.0-smoothstep(0.42,0.56,lum));\n"
" if(mid==7||mid==8)secondary=0.0;\n"
" vec3 paint=mix(hue,accent,secondary*0.42);\n"
" float w=mix(0.14,0.76,smoothstep(0.20,0.58,lum));\n"
" w*=1.0-0.94*smoothstep(0.66,0.80,lum);\n"
" int bone=int(joint.x*255.0+0.5);\n"
" int jFlg=int(joint.w*255.0+0.5);\n"
" int keepNat=(jFlg/4)-(jFlg/8)*2;\n"
" if(bone==14||keepNat==1||((mid==13||mid==14||mid==15)&&bone==3))w=0.03;\n"
" return base*mix(vec3(1.0),paint,clamp(w,0.0,1.0));\n"
"}\n";

static const char *MK_INST_ANIM_GLSL_B =
"void mkApplyHumanoid(int mid, highp float raw, inout vec3 p, inout vec3 n){\n"
" int bone=int(aJoint.x*255.0+0.5);\n"
" if(bone==0)return;\n"
" float segT=aJoint.y; int jFlg=int(aJoint.w*255.0+0.5);\n"
" int isArm=jFlg-(jFlg/2)*2;\n"
" float twist=(aInstAnim2.x*255.0-128.0)*0.012368475;\n"
" float mAng=(aInstAnim2.y*255.0-128.0)*0.024736950;\n"
" highp float b2=floor(aInstAnim2.z*255.0+0.5);\n"
" int clip=int(mod(b2,16.0)+0.1);\n"
" float strideQ=floor(b2*0.0625);\n"
" float actT=aInstAnim2.w;\n"
" if((raw<0.5||abs(raw-256.0)<0.5)&&clip==0&&abs(twist)<0.01&&actT<0.01)return;\n"
" highp float g01=mod(raw,256.0)*0.00390625;\n"
" float ph=g01*6.2831853;\n"
" highp float hi=floor(raw*0.00390625);\n"
" float amp=mod(hi,64.0)*0.015873016;\n"
" float act=floor(hi*0.015625);\n"
" if(clip==0&&amp>0.14){clip=(act>0.5&&act<1.5)?7:((act>1.5&&act<2.5)?9:((act>2.5)?15:(amp>0.75?3:2)));}\n"
" int acroMode=(clip==15)?((act>0.5&&act<1.5)?1:((act>1.5&&act<2.5)?2:3)):0;\n"
" float crStand=(clip==7)?max(actT,max(amp,0.68)):0.0;\n"
" float crMove=(acroMode==0&&clip>=2&&clip<=10&&clip!=7&&act>0.5&&act<1.5)?1.0:0.0;\n"
" float crW=max(crStand, crMove*0.78);\n"
" float walkW=(acroMode==0)?(smoothstep(0.11,0.25,amp)*(1.0-crStand)):0.0;\n"
" float runW=clamp((strideQ-4.0)*0.10,0.0,1.0)*walkW;\n"
" if(clip==3)runW=max(runW,0.55*walkW); else if(clip==4)runW=walkW;\n"
" float strfW=smoothstep(0.50,0.85,abs(sin(mAng)))*step(abs(mAng),2.25)*walkW;\n"
" if(clip==5)strfW=walkW;\n"
" float cbtW=(clip==1||clip==5||clip==6||clip==8||clip==9||clip==10||crW>0.2)?1.0:0.0;\n"
" float aimLock=(clip==5||clip==6||clip==8||clip==9||clip==10||crMove>0.5)?1.0:0.0;\n"
" float calmLook=(cbtW<0.5&&acroMode==0&&clip<11)?1.0:0.0;\n"
" float Lc=0.76+strideQ*0.04; float duty=0.56-strideQ*0.0106667;\n"
" vec2 uDir=vec2(cos(mAng),sin(mAng));\n"
" float sPh=sin(ph), cPh=cos(ph), c2Ph=cos(ph*2.0);\n"
" float br=pow(clamp(0.5+0.5*sPh,0.0,1.0),1.6);\n"
" float macroT=(clip<=1||clip==8)?actT:0.0;\n"
" float isStair=(acroMode==0&&clip>=2&&clip<=6&&act>2.5)?1.0:0.0;\n"
" float stair=(isStair>0.5)?((actT-0.5)*2.0):0.0;\n"
" float climbUp=max(0.0,stair), climbDn=max(0.0,-stair);\n"
" float bank=(clip>=2&&clip<=6&&acroMode==0&&isStair<0.5)?((actT-0.5)*2.0):0.0;\n"
" float mAng0=macroT*6.2831853;\n"
" float wS=(clip==0&&walkW<0.1)?(smoothstep(-0.55,0.55,sin(mAng0))*2.0-1.0):0.0;\n"
" float yH=(mid==2)?0.130:0.116;\n"
" float walkB=-0.022-0.018*c2Ph;\n"
" float runB=-0.026+0.026*cos(ph*2.0+0.75);\n"
" float pelZ=-0.008*(1.0-walkW)+mix(walkB,runB,runW)*walkW-0.42*crStand-0.11*crMove-0.032*climbDn+0.016*climbUp*max(0.0,-c2Ph);\n"
" float pelY=sPh*(0.030*walkW*(1.0-0.45*runW)*(1.0-0.6*strfW))+(wS*0.026+(br-0.5)*0.008)*(1.0-walkW)*(1.0-crStand)+sPh*0.007*crStand;\n"
" float pelX=0.022*walkW+0.042*runW+0.048*climbUp-0.018*climbDn+0.06*crStand+0.035*crMove;\n"
" float fwdF=clamp(abs(uDir.x),0.2,1.0);\n"
" float pelYaw=-0.195*cPh*walkW*fwdF*(1.0-0.5*strfW)-0.14*cbtW*(1.0-walkW)-0.20*crStand;\n"
" float pelRoll=0.074*sPh*walkW*(1.0-0.35*strfW)+wS*0.044*(1.0-walkW)*(1.0-crStand)+bank*0.07*walkW;\n"
" float uPitch=0.02+0.07*cbtW*(1.0-walkW)+(0.06+0.15*runW+0.11*float(clip==4)+0.22*climbUp-0.14*climbDn)*walkW+0.36*crStand+0.22*crMove;\n"
" float uRoll=-0.078*sPh*walkW-uDir.y*0.14*strfW-wS*0.038*(1.0-walkW)*(1.0-crStand)+bank*0.20*walkW;\n"
" float clipYaw=0.0, hYaw=0.0, hPitch=-0.22*crStand-0.12*crMove+(-0.15*climbUp+0.14*climbDn)*walkW, hRoll=-bank*0.12*walkW;\n"
" float wPitch=0.04*cbtW*(1.0-walkW)+(0.18-0.07*runW+(0.055+0.04*runW)*sPh)*walkW*(1.0-aimLock)+0.08*crStand;\n"
" float wYaw=0.09*cbtW*(1.0-walkW)+(0.18+0.16*runW+(0.14+0.08*runW)*cPh)*walkW*(1.0-aimLock);\n"
" vec3 wOff=vec3(0.02*aimLock+0.02*crStand+0.02*c2Ph*walkW*(1.0-aimLock), (0.03*runW+0.042*sPh)*walkW*(1.0-aimLock), -0.02*crStand-0.018*c2Ph*walkW*(1.0-aimLock));\n"
" if(calmLook>0.5){\n"
"  wPitch=0.46*(1.0-walkW)+(0.40-0.06*runW+(0.06+0.04*runW)*sPh)*walkW;\n"
"  wYaw=0.35*(1.0-walkW)+(0.32+0.12*runW+(0.15+0.08*runW)*cPh)*walkW;\n"
"  wOff=vec3(0.04+0.022*c2Ph*walkW, -0.02+(0.03*runW+0.046*sPh)*walkW, -0.04-0.020*c2Ph*walkW);\n"
"  if(abs(twist)>0.04){hYaw=clamp(twist*0.82,-0.92,0.92);}\n"
" }\n";

static const char *MK_INST_ANIM_GLSL_B1 =
" float thrArm=0.0, thrRel=0.0, healK=0.0, melK=0.0;\n"
" if(clip==0&&walkW<0.1){\n"
"  float gz=smoothstep(0.18,0.44,sin(mAng0))-smoothstep(0.18,0.44,-sin(mAng0));\n"
"  if(abs(twist)<=0.04){hYaw=gz*0.34; hRoll+=gz*0.055; hPitch+=-0.045*smoothstep(0.52,0.85,cos(mAng0*2.0));}\n"
"  clipYaw=wS*0.045+(br-0.5)*0.025;\n"
" }else if(clip==1&&walkW<0.1){\n"
"  float gz=smoothstep(0.24,0.54,sin(mAng0))-smoothstep(0.24,0.54,-sin(mAng0));\n"
"  if(abs(twist)<=0.04){hYaw=gz*0.20; hRoll+=gz*0.03;}\n"
"  pelZ-=br*0.008; wPitch+=(br-0.5)*0.032; wOff.z+=(br-0.5)*0.010;\n"
" }else if(clip==7){\n"
"  pelZ+=(br-0.5)*0.016; hPitch+=(br-0.5)*0.05; wPitch+=(br-0.5)*0.024;\n"
"  if(abs(twist)<=0.04){float gz=smoothstep(0.22,0.55,sin(ph*0.5))-smoothstep(0.22,0.55,-sin(ph*0.5)); hYaw=gz*0.24; hRoll+=gz*0.035;}\n"
" }else if(clip==6){uPitch=-0.05+0.20*crMove; hPitch=0.10-0.10*crMove; wPitch=0.0; wYaw=0.0; wOff=vec3(0.02,0.0,0.03);}\n"
" else if(clip==8){uPitch=0.14+0.14*crMove; hRoll=-0.09; hPitch=0.06-0.08*crMove; wPitch=0.0; wYaw=0.0; wOff=vec3(0.03,0.01,0.04);}\n"
" else if(clip==9){float k=sin(min(actT*4.5,1.0)*1.5708)*exp(-actT*3.8);\n"
"  uPitch=0.13+0.14*crMove-0.12*k; clipYaw=-0.08*k; wPitch=-0.16*k; wYaw=0.0; wOff=vec3(0.03-0.07*k,0.01,0.04+0.02*k);}\n"
" else if(clip==10){float k=(0.55+0.45*sin(actT*28.0))*(1.0-0.25*actT);\n"
"  uPitch=0.15+0.14*crMove-0.09*k; clipYaw=-0.06*k; wPitch=-0.12*k; wYaw=0.0; wOff=vec3(0.03-0.06*k,0.01,0.04+0.02*k);}\n"
" else if(clip==11){float t=actT;\n"
"  float w=(t<0.30)?(-t/0.30):((t<0.58)?mix(-1.0,1.0,(t-0.30)/0.28):mix(1.0,0.0,(t-0.58)/0.42));\n"
"  melK=w; clipYaw=0.78*w; uPitch+=0.22*w; wOff.x+=max(0.0,w)*0.16;}\n";

static const char *MK_INST_ANIM_GLSL_B2 =
" else if(clip==12){float t=actT;\n"
"  if(t<0.38){float u=t/0.38; thrArm=2.25*u; thrRel=-1.10*u; clipYaw=-0.52*u; uPitch-=0.14*u;}\n"
"  else if(t<0.62){float u=(t-0.38)/0.24; thrArm=mix(2.25,4.95,u); thrRel=mix(-1.10,-0.25,u); clipYaw=mix(-0.52,0.58,u); uPitch+=mix(-0.14,0.24,u);}\n"
"  else{float u=(t-0.62)/0.38; thrArm=mix(-1.33,0.0,u); thrRel=-0.25*(1.0-u); clipYaw=0.58*(1.0-u); uPitch+=0.24*(1.0-u);}\n"
"  wPitch=0.28; wYaw=0.20; wOff=vec3(-0.02,0.04,-0.05);}\n"
" else if(clip==13){float k=sin(min(actT*3.8,1.0)*1.5708)*(1.0-actT);\n"
"  pelZ-=0.07*k; uPitch-=0.26*k; clipYaw+=0.24*k; uRoll+=0.12*k; hPitch-=0.20*k; wPitch-=0.18*k;}\n"
" else if(clip==14){healK=sin(actT*3.14159265);\n"
"  pelZ-=0.08*healK; uPitch+=0.34*healK; hPitch+=0.18*healK; wPitch=0.40*healK; wOff=vec3(0.08*healK,0.02*healK,-0.10*healK);}\n"
" float acroPitch=0.0, acroRoll=0.0, acroTuck=0.0, acroVaultL=0.0;\n"
" vec3 acroOff=vec3(0.0);\n"
" if(acroMode!=0){\n"
"  float t=clamp(actT,0.0,1.0);\n"
"  pelX=0.0; pelY=0.0; pelZ=0.0; pelYaw=0.0; pelRoll=0.0; uRoll=0.0;\n"
"  if(acroMode==3){\n"
"   if(t<0.30){float u=t/0.30; float e=u*u*(3.0-2.0*u);\n"
"    acroPitch=1.42*e; acroRoll=0.22*e; acroOff=vec3(0.08*u,0.0,0.16*sin(u*3.14159)-0.36*u);\n"
"    uPitch=0.18*e; hPitch=-0.35*e; wPitch=0.45*e; wYaw=0.35*e; wOff=vec3(-0.04*e,0.05*e,-0.08*e);}\n"
"   else if(t<0.72){float u=(t-0.30)/0.42;\n"
"    acroPitch=mix(1.42,6.283185,u); acroRoll=0.36*sin(u*3.14159);\n"
"    acroOff=vec3(0.08*(1.0-u),0.0,-0.42+0.06*sin(u*3.14159));\n"
"    acroTuck=sin(u*3.14159); uPitch=0.68; hPitch=0.42; wPitch=0.52; wYaw=0.42; wOff=vec3(-0.08,0.06,-0.10);}\n"
"   else{float u=(t-0.72)/0.28; float e=u*u*(3.0-2.0*u);\n"
"    acroOff=vec3(0.0,0.0,mix(-0.36,-0.06,e)); crStand=mix(0.85,0.10,e);\n"
"    uPitch=mix(0.36,0.10,e); hPitch=mix(-0.20,0.0,e); wPitch=mix(0.18,0.04,e); wYaw=0.08*(1.0-e); wOff=vec3(0.02,0.0,0.01);}\n"
"  }else if(acroMode==1){\n"
"   if(t<0.50){float u=t/0.50; float s=sin(u*1.5708);\n"
"    acroPitch=1.28*s; acroRoll=0.16*u; acroOff=vec3(0.10*sin(u*3.14159),0.0,0.18*sin(u*3.14159)-0.34*u);\n"
"    uPitch=0.22*s; hPitch=-0.30*s; wPitch=0.36*s; wYaw=0.25*s; wOff=vec3(-0.04*s,0.04*s,-0.06*s);}\n"
"   else{float u=(t-0.50)/0.50; float e=u*u*(3.0-2.0*u);\n"
"    acroPitch=mix(1.28,0.0,e); acroRoll=mix(0.16,0.0,e); acroOff=vec3(0.0,0.0,mix(-0.34,-0.43,e));\n"
"    crStand=e; uPitch=mix(0.24,0.36,e); hPitch=-0.22; wPitch=mix(0.32,0.12,e); wYaw=mix(0.22,0.08,e); wOff=vec3(0.02*e,0.0,-0.02*e);}\n"
"  }else{\n"
"   float arc=sin(t*3.14159265); float pk=pow(max(arc,0.0),0.72);\n"
"   float landC=smoothstep(0.72,0.92,t)*(1.0-smoothstep(0.92,1.0,t));\n"
"   acroOff=vec3(0.0,0.0,0.80*pk-0.24*landC); acroPitch=0.50*pk; acroRoll=0.42*pk;\n"
"   acroTuck=smoothstep(0.10,0.30,t)*(1.0-smoothstep(0.72,0.92,t));\n"
"   acroVaultL=smoothstep(0.12,0.28,t)*(1.0-smoothstep(0.58,0.78,t));\n"
"   uPitch=0.42*pk+0.26*landC; hPitch=-0.25*pk; wPitch=0.32*pk; wYaw=-0.24*pk; wOff=vec3(-0.02,-0.06*pk,-0.04*pk);\n"
"  }\n"
" }\n";

static const char *MK_INST_ANIM_GLSL_B3 =
" vec3 pelOff=vec3(pelX,pelY,pelZ);\n"
" float effTwist=(calmLook>0.5)?(twist*0.20):twist;\n"
" float uYaw=(acroMode!=0)?0.0:((effTwist-pelYaw)+cPh*(0.26*walkW+0.18*runW)*fwdF*(1.0-0.72*aimLock)+clipYaw);\n"
" if(bone>=4&&bone<=9){\n"
"  float side=(bone<=6)?1.0:-1.0; int sub=(bone<=6)?(bone-4):(bone-7);\n"
"  float uLeg=fract(g01+((side>0.0)?0.0:0.5));\n"
"  vec3 H=vec3(0.0,0.0,0.840)+pelOff+mkRVZ(mkRVX(vec3(0.0,side*yH,0.0),pelRoll),pelYaw);\n"
"  vec4 At=mkFootTgt(uLeg,side,yH,Lc,duty,uDir,walkW,runW,strfW,crStand,cbtW,wS,stair);\n"
"  if(acroMode!=0){\n"
"   float t=clamp(actT,0.0,1.0);\n"
"   if(acroMode==3&&t<0.72){\n"
"    vec3 flyA=vec3(-0.24+side*0.07,side*yH,0.16); vec3 tuckA=vec3(-0.08,side*(yH+0.03),0.38);\n"
"    float tk=(t<0.30)?0.0:smoothstep(0.30,0.44,t);\n"
"    At=vec4(mix(flyA,tuckA,tk), mix(0.68,0.48,tk));\n"
"   }else if(acroMode==1&&t<0.65){\n"
"    vec3 flyA=vec3(-0.26+side*0.06,side*yH,0.18);\n"
"    float b=smoothstep(0.38,0.65,t); At=mix(vec4(flyA,0.68),At,b);\n"
"   }else if(acroMode==2){\n"
"    vec3 vA=vec3(-0.16+side*0.10,side*(yH+0.07),0.38);\n"
"    At=mix(At,vec4(vA,0.52),acroTuck);\n"
"   }\n"
"  }\n"
"  float flZ=0.002-0.24*abs(stair);\n"
"  mkLegIK(sub,side,yH,H,At,strfW,crW,acroMode==0?1:0,flZ,p,n);\n"
" }else if(bone==1){\n"
"  mkRotX(p,n,vec3(0.0,0.0,0.840),pelRoll); mkRotZ(p,n,vec3(0.0,0.0,0.840),pelYaw); p+=pelOff;\n"
" }else if(bone==15){\n"
"  float hem=segT*segT; float sd=(p.y>=0.0)?1.0:-1.0;\n"
"  mkRotX(p,n,vec3(0.0,0.0,0.840),pelRoll); mkRotZ(p,n,vec3(0.0,0.0,0.840),pelYaw); p+=pelOff;\n"
"  p.x+=(cPh*0.14*sd*uDir.x-0.06*uDir.x)*walkW*hem-0.16*crW*hem+(br-0.5)*0.018*(1.0-walkW)*hem;\n"
"  p.y+=(cPh*0.09*sd*uDir.y-0.03*uDir.y)*walkW*hem+(wS*0.016*(1.0-walkW)+bank*0.06*walkW)*hem;\n"
"  if(acroMode==0)p.z=max(p.z,0.05+0.04*walkW*hem);\n"
" }else{\n"
"  float spT=(bone==2)?smoothstep(0.0,0.36,segT):1.0;\n"
"  if(bone==2||bone==3){\n"
"   float brC=(br-0.35)*(0.015+0.010*cbtW)*(1.0-walkW)*(acroMode==0?1.0:0.0);\n"
"   p.z+=brC*spT; p.x+=brC*0.38*spT;\n"
"  }\n"
"  if(bone==3){\n"
"   float hw=smoothstep(0.05,0.65,segT);\n"
"   float hYawUse=hYaw;\n"
"   if(walkW>0.2&&abs(twist)<=0.04&&clip>=2&&clip<=4){hYawUse-=uYaw*0.44;}\n"
"   mkRotX(p,n,vec3(0.012,0.0,1.390),hRoll*hw);\n"
"   mkRotY(p,n,vec3(0.012,0.0,1.390),(hPitch-uPitch*0.42)*hw);\n"
"   mkRotZ(p,n,vec3(0.012,0.0,1.390),hYawUse*hw);\n"
"  }else if(bone==14){\n"
"   float mS=(mid==14)?0.25:1.0;\n"
"   vec3 wPiv=(mid==14)?vec3(0.04,0.07,1.220):vec3(0.04,-0.06,1.220);\n"
"   mkRotY(p,n,wPiv,wPitch*mS); mkRotZ(p,n,wPiv,wYaw*mS); p+=wOff*mS;\n";

static const char *MK_INST_ANIM_GLSL_B4 =
"  }else if(bone>=10&&bone<=13){\n"
"   float side=(bone==10||bone==11)?1.0:-1.0; int sub=(bone==10||bone==12)?0:1;\n"
"   if(isArm==1&&!(clip==12&&side<0.0)){\n"
"    float mS=(mid==14)?0.25:1.0;\n"
"    vec3 wPiv=(mid==14)?vec3(0.04,0.07,1.220):vec3(0.04,-0.06,1.220);\n"
"    vec3 Sb,Eb,Wb;\n"
"    if(mid==2){\n"
"     Sb=(side>0.0)?vec3(0.022,0.228,1.280):vec3(0.018,-0.228,1.280);\n"
"     Eb=(side>0.0)?vec3(0.195,0.190,1.040):vec3(0.085,-0.256,1.045);\n"
"     Wb=(side>0.0)?vec3(0.450,-0.098,1.132):vec3(0.258,-0.128,1.120);\n"
"    }else if(mid==14){\n"
"     Sb=vec3(0.012,0.172,1.258); Eb=vec3(0.095,0.196,1.040); Wb=vec3(0.230,0.105,1.125);\n"
"    }else{\n"
"     Sb=(side>0.0)?vec3(0.022,0.200,1.265):vec3(0.016,-0.200,1.265);\n"
"     Eb=(side>0.0)?vec3(0.185,0.165,1.035):vec3(0.075,-0.230,1.035);\n"
"     Wb=(side>0.0)?vec3(0.435,-0.085,1.125):vec3(0.245,-0.115,1.115);\n"
"    }\n"
"    vec3 Wt=Wb, dn=vec3(0.0,0.0,1.0);\n"
"    mkRotY(Wt,dn,wPiv,wPitch*mS); mkRotZ(Wt,dn,wPiv,wYaw*mS); Wt+=wOff*mS;\n"
"    if(acroVaultL>0.05&&side>0.0){Wt=mix(Wt,vec3(0.16,0.25,0.94),acroVaultL);}\n"
"    vec3 pole=normalize(vec3(-0.14,side*0.76,-0.62));\n"
"    mkArmIK(sub,Sb,Eb,Wb,Wt,pole,p,n);\n"
"   }else{\n"
"    float ySh=(mid==15)?0.206:((mid==2)?0.228:((mid==1)?0.200:((mid==14)?0.172:0.182)));\n"
"    vec3 shP=vec3(0.010,side*ySh,(mid==13)?1.248:1.258); vec3 elP=vec3(0.006,side*(ySh+0.024),1.010);\n"
"    float idleSh=((side>0.0)?0.07:-0.04)+side*wS*0.055+side*(br-0.5)*0.032;\n"
"    float idleEl=((side>0.0)?-0.22:-0.14)-(br-0.5)*0.04;\n"
"    float shA=side*cPh*(0.58+0.52*runW+0.18*climbUp)*walkW*(1.0-0.6*strfW)+idleSh*(1.0-walkW);\n"
"    float elA=-(0.14+max(0.0,-shA)*0.56+0.72*runW+0.28*climbUp)*walkW+idleEl*(1.0-walkW);\n"
"    if(acroMode!=0){shA=(acroMode==2&&side>0.0)?-0.95*acroVaultL:-0.78; elA=-0.95;}\n"
"    else if(clip==12&&side<0.0){shA=thrArm; elA=thrRel*((isArm==1)?0.35:1.0);}\n"
"    else if(clip==12&&side>0.0){shA=-0.42*sin(actT*3.14159); elA=-0.58;}\n"
"    else if(clip==11&&side<0.0){shA=-1.15*max(0.0,melK)+0.65*max(0.0,-melK); elA=-0.65;}\n"
"    else if(clip==14){shA=-0.82*healK; elA=-0.58*healK;}\n"
"    if(sub==1){mkRotY(p,n,elP,elA);}\n"
"    if(acroMode==0){mkRotX(p,n,shP,side*(0.082-0.025*walkW+0.06*climbDn));}\n"
"    mkRotY(p,n,shP,shA);\n"
"    if(acroMode==0){p.y+=side*0.022*abs(uYaw);}\n"
"   }\n"
"  }\n"
"  vec3 wP=vec3(0.0,0.0,0.890);\n"
"  mkRotX(p,n,wP,uRoll*spT); mkRotY(p,n,wP,uPitch*spT); mkRotZ(p,n,wP,uYaw*spT);\n"
"  mkRotX(p,n,vec3(0.0,0.0,0.840),pelRoll); mkRotZ(p,n,vec3(0.0,0.0,0.840),pelYaw); p+=pelOff;\n"
" }\n"
" if(acroMode!=0){\n"
"  vec3 com=vec3(0.0,0.0,0.880);\n"
"  mkRotX(p,n,com,acroRoll); mkRotY(p,n,com,acroPitch); p+=acroOff; p.z=max(p.z,0.004);\n"
" }\n"
"}\n";

static const char *MK_INST_ANIM_GLSL_C =
"void mkApplyAnim(int mid, highp float an, inout vec3 p, inout vec3 n){\n"
" highp float raw=floor(an*65535.0+0.5);\n"
" if(mid==1||mid==2||mid==13||mid==14||mid==15){mkApplyHumanoid(mid,raw,p,n);return;}\n"
" if(raw<0.5||abs(raw-256.0)<0.5)return;\n"
" highp float ph=mod(raw,256.0)*0.0245436926;\n"
" highp float hi=floor(raw*0.00390625);\n"
" float amp=mod(hi,64.0)*0.015873016;\n"
" float act=floor(hi*0.015625);\n"
" float macC=aInstAnim2.w*6.2831853;\n"
" if(mid==7){\n"
"  if(act>0.5&&act<1.5){\n"
"   float u=mod(raw,256.0)*0.003921569;\n"
"   float r=(u<0.62)?(u/0.62):((u<0.80)?mix(1.0,-0.75,(u-0.62)/0.18):mix(-0.75,0.0,(u-0.80)/0.20));\n"
"   float lg=(u<0.62)?(-0.12*r):((u<0.80)?mix(-0.12,0.42,(u-0.62)/0.18):mix(0.42,0.0,(u-0.80)/0.20));\n"
"   mkRotY(p,n,vec3(-0.12,0.0,0.28),-0.45*r*amp);\n"
"   p.x+=lg*amp; p.z+=max(0.0,r)*0.16*amp;\n"
"  }else{\n"
"   float lw=smoothstep(0.16,0.29,abs(p.y));\n"
"   float g=(p.x>0.10?0.0:(p.x<-0.10?0.0:1.0));\n"
"   if(p.y<0.0)g=1.0-g;\n"
"   float lp=ph+g*3.14159265;\n"
"   float mv=smoothstep(0.12,0.30,amp);\n"
"   p.x+=sin(lp)*0.15*amp*lw*mv; p.z+=max(0.0,cos(lp))*0.12*amp*lw*mv;\n"
"   p.z+=(abs(sin(ph))*0.045*amp*mv+sin(ph)*0.025*(1.0-mv))*(1.0-lw);\n"
"   if(p.x<-0.18)p.y+=(sin(ph)*0.04*amp*mv+sin(macC)*0.03*(1.0-mv))*(1.0-lw);\n"
"   if(p.x>0.18&&mv<0.5){mkRotZ(p,n,vec3(0.18,0.0,0.28),sin(macC*2.0)*0.18*(1.0-mv));}\n"
"  }\n"
" }else if(mid==8){\n"
"  if(act>0.5&&act<1.5){\n"
"   float u=mod(raw,256.0)*0.003921569;\n"
"   float lf=(u<0.65)?(u/0.65):((u<0.82)?mix(1.0,-0.85,(u-0.65)/0.17):mix(-0.85,0.0,(u-0.82)/0.18));\n"
"   float aw=smoothstep(0.24,0.42,abs(p.y))*smoothstep(0.55,0.90,p.z);\n"
"   mkRotY(p,n,vec3(0.0,0.0,0.72),-0.34*lf*amp);\n"
"   p.z+=lf*0.34*amp*aw; p.x+=max(0.0,-lf)*0.42*amp*aw;\n"
"  }else if(p.z>0.04){\n"
"   float mv=smoothstep(0.12,0.30,amp);\n"
"   if(p.z<0.78){\n"
"    float sd=(p.y>=0.0)?1.0:-1.0; float lw=smoothstep(0.80,0.58,p.z);\n"
"    mkRotY(p,n,vec3(0.0,sd*0.24,0.78),sin(ph)*0.40*amp*sd*lw*mv);\n"
"    p.z=max(p.z,0.032+max(0.0,sin(ph)*sd)*0.08*amp*lw*mv);\n"
"   }else{\n"
"    p.z+=abs(sin(ph))*0.075*amp*mv+sin(ph)*0.036*(1.0-mv);\n"
"    mkRotX(p,n,vec3(0.0,0.0,0.80),sin(macC)*0.07*(1.0-mv));\n"
"    mkRotY(p,n,vec3(0.0,0.0,0.80),0.10*amp*mv+0.04*(1.0-mv));\n"
"   }\n"
"  }\n"
" }else if(mid==10){\n"
"  float pl=sin(ph)*0.07*amp+((act>0.5&&act<1.5)?0.16*amp:0.0);\n"
"  p.xy*=(1.0+pl*smoothstep(0.05,0.45,p.z)); p.z*=(1.0+pl*0.75);\n"
" }\n"
"}\n";

static const char *INST_VS =
    "layout(location=0) in vec3 aPos;\n"
    "layout(location=1) in vec3 aNormal;\n"
    "layout(location=2) in vec3 aColor;\n"
    "layout(location=3) in vec4 aInstPosScale;\n"
    "layout(location=4) in float aInstYawNorm;\n"
    "layout(location=5) in vec4 aInstTint;\n"
    "layout(location=6) in highp float aInstAnimNorm;\n"
    "uniform mat4 uViewProj;\n"
    "out vec3 vWorldPos;\n"
    "out vec3 vNormal;\n"
    "out vec3 vColor;\n"
    "void main() {\n"
    "    int mid = int(aInstTint.a * 255.0 + 0.5);\n"
    "    vec3 ap = aPos;\n"
    "    vec3 an = aNormal;\n"
    "    mkApplyAnim(mid, aInstAnimNorm, ap, an);\n"
    "    float ang = aInstYawNorm * 6.2831853;\n"
    "    float cs = cos(ang);\n"
    "    float sn = sin(ang);\n"
    "    vec3 lp = ap * aInstPosScale.w;\n"
    "    vec3 wp = vec3(lp.x * cs - lp.y * sn, lp.x * sn + lp.y * cs, lp.z) + aInstPosScale.xyz;\n"
    "    vec3 wn = vec3(an.x * cs - an.y * sn, an.x * sn + an.y * cs, an.z);\n"
    "    float crev = (aJoint.z > 0.001) ? mix(0.56, 1.0, aJoint.z) : 1.0;\n"
    "    vWorldPos = wp;\n"
    "    vNormal = wn;\n"
    "    vColor = mkDetailTint(aColor, aInstTint.rgb, mid, aPos, aJoint) * sqrt(crev);\n"
    "    gl_Position = uViewProj * vec4(wp, 1.0);\n"
    "}\n";

static const char *FWD_TERRAIN_FS =
    "#version 300 es\n"
    "precision highp float;\n"
    "in vec3 vWorldPos;\n"
    "in vec3 vNormal;\n"
    "in vec3 vColor;\n"
    "uniform vec2 uMapSize;\n"
    "uniform vec3 uEye;\n"
    "uniform vec3 uSunDir;\n"
    "uniform float uTime;\n"
    "uniform sampler2D uFoWTex;\n"
    "uniform sampler2D uDetailTex;\n"
    "uniform int uLightCount;\n"
    "uniform vec4 uLightPosRad[64];\n"
    "uniform vec4 uLightColInt[64];\n"
    "out vec4 outColor;\n"
    "void main() {\n"
    "    vec3 N = normalize(vNormal);\n"
    "    vec3 L = normalize(uSunDir);\n"
    "    vec3 V = normalize(uEye - vWorldPos);\n"
    "    vec3 base = pow(vColor, vec3(2.2));\n"
    "    vec3 surfMul = vec3(1.0);\n"
    "    vec3 sheenAdd = vec3(0.0);\n"
    "    if (N.z > 0.7) {\n"
    "        vec2 gf = abs(fract(vWorldPos.xy) - 0.5);\n"
    "        float mx = max(gf.x, gf.y);\n"
    "        float line = smoothstep(0.464, 0.494, mx);\n"
    "        float tn = fract(dot(floor(vWorldPos.xy), vec2(0.137, 0.293)));\n"
    "        if (vWorldPos.z < -0.08) {\n"
    "            float t0 = fract(uTime * 0.045);\n"
    "            float w1 = texture(uDetailTex, vWorldPos.xy * 0.20 + vec2(t0, t0 * 0.72)).g;\n"
    "            float w2 = texture(uDetailTex, vWorldPos.xy * 0.29 + vec2(-t0 * 0.82, t0 * 1.12)).g;\n"
    "            float rip = 0.5 * (w1 + w2);\n"
    "            float caus = smoothstep(0.40, 0.80, w1 * w2 * 1.95);\n"
    "            float isSlag = step(base.b * 1.5 + 0.02, base.r);\n"
    "            float foam = smoothstep(0.38, 0.49, mx) * (0.45 + 0.55 * caus) * (1.0 - isSlag);\n"
    "            vec3 wCol = mix(vec3(0.78, 0.94, 1.04), vec3(1.12, 1.14, 1.06), rip) * (1.0 - line * 0.12);\n"
    "            vec3 sCol = mix(vec3(0.42, 0.34, 0.32), vec3(1.25, 0.95, 0.75), caus);\n"
    "            surfMul = mix(wCol, sCol, isSlag);\n"
    "            sheenAdd = mix(vec3(0.06, 0.14, 0.18) * caus + base * (0.28 * caus) + vec3(0.09, 0.14, 0.16) * foam,\n"
    "                           vec3(0.46, 0.16, 0.02) * (0.22 + 0.95 * caus), isSlag);\n"
    "        } else if (vWorldPos.z > 0.28) {\n"
    "            vec4 dt = texture(uDetailTex, vWorldPos.xy * 0.25);\n"
    "            float tread = 0.92 + 0.24 * dt.a;\n"
    "            float rivet = (gf.x > 0.36 && gf.y > 0.36) ? 1.15 : 1.0;\n"
    "            vec3 plateTint = mix(vec3(0.95, 0.98, 1.04), vec3(1.06, 1.00, 0.94), tn);\n"
    "            surfMul = plateTint * ((1.0 - line * 0.38) * tread * rivet);\n"
    "            sheenAdd = vec3(0.026, 0.032, 0.042) * (1.0 - line) * (0.8 + 0.4 * tread);\n"
    "        } else {\n"
    "            vec4 dt = texture(uDetailTex, vWorldPos.xy * 0.25);\n"
    "            float isSnow = step(0.50, base.b) * step(base.r * 0.92, base.b);\n"
    "            float bevel = smoothstep(0.41, 0.464, mx) * (1.0 - line);\n"
    "            float pud = smoothstep(0.64, 0.82, dt.g) * (1.0 - line * 0.6) * (1.0 - isSnow);\n"
    "            vec3 slabTint = mix(vec3(0.93, 0.97, 1.04), vec3(1.07, 1.01, 0.93), tn * 0.60 + dt.g * 0.40);\n"
    "            float stoneG = (0.86 + 0.14 * tn + 0.22 * (dt.r - 0.5) + 0.08 * (dt.b - 0.5)) * (1.0 - line * 0.38 + bevel * 0.11) * mix(1.0, 0.78, pud);\n"
    "            float snowSpk = step(0.89, dt.b) * isSnow;\n"
    "            float snowG = (0.93 + 0.09 * dt.g + 0.06 * (dt.r - 0.5)) * (1.0 - line * 0.08);\n"
    "            surfMul = mix(slabTint * stoneG, vec3(0.97, 0.99, 1.03) * snowG, isSnow);\n"
    "            sheenAdd = vec3(0.030, 0.050, 0.072) * pud + vec3(0.09, 0.11, 0.15) * snowSpk;\n"
    "        }\n";
static const char *FWD_TERRAIN_FS_B =
    "    } else {\n"
    "        float uC = (abs(N.x) > 0.5) ? vWorldPos.y : vWorldPos.x;\n"
    "        float zRow = vWorldPos.z * 2.2;\n"
    "        float rowId = floor(zRow);\n"
    "        float hSeam = smoothstep(0.44, 0.49, abs(fract(zRow) - 0.5));\n"
    "        float vSeam = smoothstep(0.45, 0.495, abs(fract(uC * 1.4 + rowId * 0.5) - 0.5));\n"
    "        float bHash = fract(dot(vec2(floor(uC * 1.4 + rowId * 0.5), rowId), vec2(0.173, 0.317)));\n"
    "        vec4 dt = texture(uDetailTex, vec2(uC, vWorldPos.z) * 0.32);\n"
    "        float grime = mix(0.56, 1.06, clamp(vWorldPos.z * 0.52, 0.0, 1.0)) * (0.86 + 0.24 * dt.g);\n"
    "        float lip = smoothstep(2.14, 2.34, vWorldPos.z) * 0.16;\n"
    "        vec3 bTint = mix(vec3(0.93, 0.97, 1.04), vec3(1.07, 1.00, 0.93), bHash);\n"
    "        surfMul = bTint * ((0.88 + 0.15 * bHash + 0.14 * (dt.r - 0.5)) * (1.0 - max(hSeam, vSeam * 0.85) * 0.34) * grime) + vec3(lip);\n"
    "    }\n"
    "    float ao = (N.z > 0.7) ? 1.0 : mix(0.42, 1.0, clamp(vWorldPos.z / 0.9, 0.0, 1.0));\n"
    "    vec2 uv = clamp(vWorldPos.xy / uMapSize, 0.0, 1.0);\n"
    "    float rawFoW = texture(uFoWTex, uv).r;\n"
    "    float fowLit = smoothstep(0.18, 0.85, rawFoW);\n"
    "    float ndl = max(dot(N, L), 0.0);\n"
    "    vec3 hemi = mix(vec3(0.05, 0.05, 0.06), vec3(0.12, 0.16, 0.25), N.z * 0.5 + 0.5);\n"
    "    vec3 sunCol = vec3(0.88, 0.76, 0.64) * ndl;\n"
    "    vec3 pointSum = vec3(0.0);\n"
    "    for (int i = 0; i < 64; ++i) {\n"
    "        if (i >= uLightCount) break;\n"
    "        vec4 lp = uLightPosRad[i];\n"
    "        vec4 lc = uLightColInt[i];\n"
    "        vec3 toL = lp.xyz - vWorldPos;\n"
    "        float d2 = dot(toL, toL);\n"
    "        float r2 = lp.w * lp.w;\n"
    "        if (d2 < r2) {\n"
    "            float att = clamp(1.0 - d2 / r2, 0.0, 1.0);\n"
    "            att = (att * att) / (1.0 + d2 * 0.22);\n"
    "            float ndlp = max(dot(N, toL * inversesqrt(max(d2, 1e-4))), 0.0);\n"
    "            pointSum += lc.rgb * (lc.w * att * ndlp);\n"
    "        }\n"
    "    }\n"
    "    vec3 H = normalize(L + V);\n"
    "    float spec = pow(max(dot(N, H), 0.0), 32.0) * 0.06 * step(0.1, ndl);\n"
    "    vec3 lit = (base * (hemi + sunCol + pointSum) * ao) * surfMul + sheenAdd + vec3(spec);\n"
    "    vec3 shroud = mix(vec3(0.010, 0.014, 0.024), lit * vec3(0.24, 0.32, 0.46), smoothstep(0.05, 0.5, rawFoW));\n"
    "    lit = mix(shroud, lit, clamp(fowLit * 1.15, 0.0, 1.0));\n"
    "    float dist = length(uEye - vWorldPos);\n"
    "    float fog = clamp((dist - 24.0) / 52.0, 0.0, 0.46);\n"
    "    lit = mix(lit, vec3(0.014, 0.020, 0.032), fog);\n"
    "    lit = (lit * (2.51 * lit + 0.03)) / (lit * (2.43 * lit + 0.59) + 0.14);\n"
    "    lit = pow(clamp(lit, 0.0, 1.0), vec3(1.0 / 2.2));\n"
    "    outColor = vec4(lit, 1.0);\n"
    "}\n";

static const char *FWD_INST_FS =
    "#version 300 es\n"
    "precision highp float;\n"
    "in vec3 vWorldPos;\n"
    "in vec3 vNormal;\n"
    "in vec3 vColor;\n"
    "uniform vec3 uEye;\n"
    "uniform vec3 uSunDir;\n"
    "uniform float uTime;\n"
    "uniform int uLightCount;\n"
    "uniform vec4 uLightPosRad[64];\n"
    "uniform vec4 uLightColInt[64];\n"
    "out vec4 outColor;\n"
    "void main() {\n"
    "    vec3 N = normalize(vNormal);\n"
    "    vec3 L = normalize(uSunDir);\n"
    "    vec3 V = normalize(uEye - vWorldPos);\n"
    "    vec3 base = pow(vColor, vec3(2.2));\n"
    "    float ndl = max(dot(N, L), 0.0);\n"
    "    float rim = pow(1.0 - max(dot(N, V), 0.0), 2.8) * 0.24;\n"
    "    float coat = pow(max(N.z, 0.0), 12.0) * 0.08;\n"
    "    vec3 H = normalize(L + V);\n"
    "    float spec = pow(max(dot(N, H), 0.0), 28.0) * 0.14 * step(0.1, ndl);\n"
    "    vec3 hemi = mix(vec3(0.07, 0.07, 0.08), vec3(0.16, 0.22, 0.32), N.z * 0.5 + 0.5);\n"
    "    vec3 pointSum = vec3(0.0);\n"
    "    for (int i = 0; i < 64; ++i) {\n"
    "        if (i >= uLightCount) break;\n"
    "        vec4 lp = uLightPosRad[i];\n"
    "        vec4 lc = uLightColInt[i];\n"
    "        vec3 toL = lp.xyz - vWorldPos;\n"
    "        float d2 = dot(toL, toL);\n"
    "        float r2 = lp.w * lp.w;\n"
    "        if (d2 < r2) {\n"
    "            float att = clamp(1.0 - d2 / r2, 0.0, 1.0);\n"
    "            att = (att * att) / (1.0 + d2 * 0.22);\n"
    "            float ndlp = max(dot(N, toL * inversesqrt(max(d2, 1e-4))), 0.0);\n"
    "            pointSum += lc.rgb * (lc.w * att * ndlp);\n"
    "        }\n"
    "    }\n"
    "    vec3 sheen = mix(base, vec3(0.85, 0.92, 1.0), 0.35) * coat + vec3(spec);\n"
    "    vec3 lit = base * (hemi + vec3(0.95, 0.84, 0.72) * ndl + pointSum) + base * rim + sheen;\n"
    "    float lum = dot(vColor, vec3(0.299, 0.587, 0.114));\n"
    "    float sat = max(vColor.r, max(vColor.g, vColor.b)) - min(vColor.r, min(vColor.g, vColor.b));\n"
    "    if (lum > 0.78 && sat > 0.16) lit += base * (0.62 + 0.14 * sin(uTime * 5.0));\n"
    "    float dist = length(uEye - vWorldPos);\n"
    "    float fog = clamp((dist - 24.0) / 52.0, 0.0, 0.46);\n"
    "    lit = mix(lit, vec3(0.014, 0.020, 0.032), fog);\n"
    "    lit = (lit * (2.51 * lit + 0.03)) / (lit * (2.43 * lit + 0.59) + 0.14);\n"
    "    lit = pow(clamp(lit, 0.0, 1.0), vec3(1.0 / 2.2));\n"
    "    outColor = vec4(lit, 1.0);\n"
    "}\n";

static const char *ZONLY_TERRAIN_VS =
    "#version 300 es\n"
    "layout(location=0) in vec3 aPos;\n"
    "uniform mat4 uViewProj;\n"
    "void main() {\n"
    "    gl_Position = uViewProj * vec4(aPos, 1.0);\n"
    "}\n";

static const char *ZONLY_INST_VS =
    "layout(location=0) in vec3 aPos;\n"
    "layout(location=3) in vec4 aInstPosScale;\n"
    "layout(location=4) in float aInstYawNorm;\n"
    "layout(location=5) in vec4 aInstTint;\n"
    "layout(location=6) in highp float aInstAnimNorm;\n"
    "uniform mat4 uViewProj;\n"
    "void main() {\n"
    "    vec3 ap = aPos;\n"
    "    vec3 dummyN = vec3(0.0, 0.0, 1.0);\n"
    "    mkApplyAnim(int(aInstTint.a * 255.0 + 0.5), aInstAnimNorm, ap, dummyN);\n"
    "    float ang = aInstYawNorm * 6.2831853;\n"
    "    float cs = cos(ang); float sn = sin(ang);\n"
    "    vec3 lp = ap * aInstPosScale.w;\n"
    "    vec3 wp = vec3(lp.x * cs - lp.y * sn, lp.x * sn + lp.y * cs, lp.z) + aInstPosScale.xyz;\n"
    "    gl_Position = uViewProj * vec4(wp, 1.0);\n"
    "}\n";

static const char *ZONLY_FS =
    "#version 300 es\n"
    "void main() {}\n";

static const char *CSHADOW_VS =
    "#version 300 es\n"
    "layout(location=0) in vec2 aQuad;\n"
    "layout(location=3) in vec4 aInstPosScale;\n"
    "layout(location=5) in vec4 aInstTint;\n"
    "layout(location=6) in highp float aInstAnimNorm;\n"
    "layout(location=8) in vec4 aInstAnim2;\n"
    "uniform mat4 uViewProj;\n"
    "out vec2 vUv;\n"
    "out vec2 vWorldXY;\n"
    "out float vAlpha;\n"
    "void main() {\n"
    "    int mid = int(aInstTint.a * 255.0 + 0.5);\n"
    "    float rad = (mid == 8) ? 0.96 : ((mid == 7) ? 0.64 : 0.56);\n"
    "    float alpha = 0.40;\n"
    "    highp float b2 = floor(aInstAnim2.z * 255.0 + 0.5);\n"
    "    int clip = int(mod(b2, 16.0) + 0.1);\n"
    "    float actT = aInstAnim2.w;\n"
    "    if (clip == 15) {\n"
    "        float lift = sin(clamp(actT, 0.0, 1.0) * 3.14159265);\n"
    "        rad *= (1.0 + 0.24 * lift);\n"
    "        alpha *= (1.0 - 0.52 * lift);\n"
    "    } else if (clip == 7) {\n"
    "        rad *= 1.12;\n"
    "        alpha = 0.48;\n"
    "    }\n"
    "    vec2 xy = aInstPosScale.xy + aQuad * (rad * aInstPosScale.w);\n"
    "    vec3 wp = vec3(xy, aInstPosScale.z + 0.016);\n"
    "    vUv = aQuad;\n"
    "    vWorldXY = xy;\n"
    "    vAlpha = alpha;\n"
    "    gl_Position = uViewProj * vec4(wp, 1.0);\n"
    "}\n";

static const char *CSHADOW_FS =
    "#version 300 es\n"
    "precision mediump float;\n"
    "in vec2 vUv;\n"
    "in vec2 vWorldXY;\n"
    "in float vAlpha;\n"
    "uniform vec2 uMapSize;\n"
    "uniform sampler2D uFoWTex;\n"
    "out vec4 outColor;\n"
    "void main() {\n"
    "    float r2 = dot(vUv, vUv);\n"
    "    if (r2 >= 1.0) discard;\n"
    "    float fow = smoothstep(0.18, 0.72, texture(uFoWTex, clamp(vWorldXY / uMapSize, 0.0, 1.0)).r);\n"
    "    float fall = exp(-r2 * 3.6) * (1.0 - r2);\n"
    "    outColor = vec4(0.015, 0.020, 0.032, fall * vAlpha * fow);\n"
    "}\n";

static GLuint compile_shader_vec(GLenum type, const char *const *parts, GLsizei count, int quiet) {
    GLuint s = glCreateShader(type);
    const char *non_null[16];
    GLsizei n = 0;
    GLint ok = 0;
    for (GLsizei i = 0; i < count && n < 16; ++i) {
        if (parts[i]) non_null[n++] = parts[i];
    }
    glShaderSource(s, n, non_null, NULL);
    glCompileShader(s);
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(s, sizeof(log), NULL, log);
        if (!quiet) fprintf(stderr, "Shader compile error: %s\n", log);
        glDeleteShader(s);
        return 0;
    }
    return s;
}

static GLuint compile_shader_parts(GLenum type, const char *hdr, const char *src, const char *src2, int quiet) {
    const char *parts[3] = { hdr, src, src2 };
    return compile_shader_vec(type, parts, 3, quiet);
}

static GLuint link_program_shaders(GLuint vs, GLuint fs, int quiet) {
    GLuint p;
    GLint ok = 0;
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 0;
    }
    p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);
    glDeleteShader(vs);
    glDeleteShader(fs);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(p, sizeof(log), NULL, log);
        if (!quiet) fprintf(stderr, "Program link error: %s\n", log);
        glDeleteProgram(p);
        return 0;
    }
    return p;
}

static GLuint link_inst_program(const char *vs_hdr, const char *vs_body,
                                const char *fs_hdr, const char *fs_src, int quiet) {
    const char *vp[11] = { vs_hdr, MK_INST_ANIM_GLSL_A, MK_INST_ANIM_GLSL_A2, MK_INST_PALETTE_GLSL,
                           MK_INST_ANIM_GLSL_B, MK_INST_ANIM_GLSL_B1, MK_INST_ANIM_GLSL_B2,
                           MK_INST_ANIM_GLSL_B3, MK_INST_ANIM_GLSL_B4, MK_INST_ANIM_GLSL_C, vs_body };
    const char *fp[2] = { fs_hdr, fs_src };
    GLuint vs = compile_shader_vec(GL_VERTEX_SHADER, vp, 11, quiet);
    GLuint fs = compile_shader_vec(GL_FRAGMENT_SHADER, fp, 2, quiet);
    return link_program_shaders(vs, fs, quiet);
}

static GLuint link_program_vs2_fs2(const char *vs_hdr, const char *vs_src, const char *vs_src2,
                                  const char *fs_hdr, const char *fs_src, const char *fs_src2, int quiet) {
    GLuint vs = compile_shader_parts(GL_VERTEX_SHADER, vs_hdr, vs_src, vs_src2, quiet);
    GLuint fs = compile_shader_parts(GL_FRAGMENT_SHADER, fs_hdr, fs_src, fs_src2, quiet);
    return link_program_shaders(vs, fs, quiet);
}

static GLuint link_program_hdr2_fs2(const char *vs_hdr, const char *vs_src, const char *fs_hdr, const char *fs_src, const char *fs_src2, int quiet) {
    return link_program_vs2_fs2(vs_hdr, vs_src, NULL, fs_hdr, fs_src, fs_src2, quiet);
}

static GLuint link_program_hdr2_fs3(const char *vs_hdr, const char *vs_src,
                                    const char *fs_hdr, const char *fs_a, const char *fs_b, const char *fs_c, int quiet) {
    const char *vp[2] = { vs_hdr, vs_src };
    const char *fp[4] = { fs_hdr, fs_a, fs_b, fs_c };
    GLuint vs = compile_shader_vec(GL_VERTEX_SHADER, vp, 2, quiet);
    GLuint fs = compile_shader_vec(GL_FRAGMENT_SHADER, fp, 4, quiet);
    return link_program_shaders(vs, fs, quiet);
}

static GLuint link_program_hdr2(const char *vs_hdr, const char *vs_src, const char *fs_hdr, const char *fs_src, int quiet) {
    return link_program_hdr2_fs2(vs_hdr, vs_src, fs_hdr, fs_src, NULL, quiet);
}

static GLuint link_program(const char *vs_src, const char *fs_src, int quiet) {
    return link_program_hdr2(NULL, vs_src, NULL, fs_src, quiet);
}

static void fetch_uniforms(GLuint p, ProgUniforms *u) {
    memset(u, 0xff, sizeof(*u)); /* unset uniform locations are -1, never location 0 */
    u->uViewProj     = glGetUniformLocation(p, "uViewProj");
    u->uMapSize      = glGetUniformLocation(p, "uMapSize");
    u->uMapSizeI     = glGetUniformLocation(p, "uMapSizeI");
    u->uEye          = glGetUniformLocation(p, "uEye");
    u->uSunDir       = glGetUniformLocation(p, "uSunDir");
    u->uFoWTex       = glGetUniformLocation(p, "uFoWTex");
    u->uLightGridTex = glGetUniformLocation(p, "uLightGridTex");
    u->uDetailTex    = glGetUniformLocation(p, "uDetailTex");
    u->uTime         = glGetUniformLocation(p, "uTime");
    u->uLightCount   = glGetUniformLocation(p, "uLightCount");
    u->uLightPosRad  = glGetUniformLocation(p, "uLightPosRad");
    u->uLightColInt  = glGetUniformLocation(p, "uLightColInt");
    u->uLights       = glGetUniformLocation(p, "uLights");
    u->uShadowBiasVP = glGetUniformLocation(p, "uShadowBiasVP");
    u->uShadowMap    = glGetUniformLocation(p, "uShadowMap");
    u->uMeshId       = glGetUniformLocation(p, "uMeshId");
}

static void mat4_mul_cm(float out[16], const float a[16], const float b[16]) {
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            out[c * 4 + r] = a[0 * 4 + r] * b[c * 4 + 0]
                           + a[1 * 4 + r] * b[c * 4 + 1]
                           + a[2 * 4 + r] * b[c * 4 + 2]
                           + a[3 * 4 + r] * b[c * 4 + 3];
        }
    }
}

static void snap_sun_shadow_center(const float raw_center[3], const float sun_dir[3],
                                   int shadow_res, float out_center[3], int32_t out_snap[3]) {
    const float ext = 21.0f;
    float fx = -sun_dir[0], fy = -sun_dir[1], fz = -sun_dir[2];
    float sx = fy, sy = -fx, sz = 0.0f;
    float sl = sqrtf(sx * sx + sy * sy);
    float ux, uy, uz, texel, cs, cu, cf;
    int32_t is, iu, iff;
    if (sl > 1e-6f) { sx /= sl; sy /= sl; }
    ux = sy * fz - sz * fy;
    uy = sz * fx - sx * fz;
    uz = sx * fy - sy * fx;
    texel = (2.0f * ext) / (float)(shadow_res > 0 ? shadow_res : 512);
    cs = raw_center[0] * sx + raw_center[1] * sy + raw_center[2] * sz;
    cu = raw_center[0] * ux + raw_center[1] * uy + raw_center[2] * uz;
    cf = raw_center[0] * fx + raw_center[1] * fy + raw_center[2] * fz;
    is  = (int32_t)floorf(cs / texel + 0.5f);
    iu  = (int32_t)floorf(cu / texel + 0.5f);
    iff = (int32_t)floorf(cf * 2.0f + 0.5f);
    out_snap[0] = is; out_snap[1] = iu; out_snap[2] = iff;
    cs = (float)is * texel;
    cu = (float)iu * texel;
    cf = (float)iff * 0.5f;
    out_center[0] = sx * cs + ux * cu + fx * cf;
    out_center[1] = sy * cs + uy * cu + fy * cf;
    out_center[2] = sz * cs + uz * cu + fz * cf;
}

static void build_sun_shadow_matrices(const float center[3], const float sun_dir[3],
                                      float out_vp[16], float out_bias_vp[16]) {
    const float ext = 21.0f, zn = 2.0f, zf = 64.0f, dist = 32.0f;
    float ex = center[0] + sun_dir[0] * dist;
    float ey = center[1] + sun_dir[1] * dist;
    float ez = center[2] + sun_dir[2] * dist;
    /* Forward vector f = normalize(center - eye) = -sun_dir */
    float fx = -sun_dir[0], fy = -sun_dir[1], fz = -sun_dir[2];
    /* Right s = normalize(cross(f, up=(0,0,1))) = normalize(fy, -fx, 0) */
    float sx = fy, sy = -fx, sz = 0.0f;
    float sl = sqrtf(sx * sx + sy * sy);
    float ux, uy, uz;
    float view[16], ortho[16], bias[16];

    if (sl > 1e-6f) { sx /= sl; sy /= sl; }
    /* Up u = cross(s, f) */
    ux = sy * fz - sz * fy;
    uy = sz * fx - sx * fz;
    uz = sx * fy - sy * fx;

    memset(view, 0, sizeof(view));
    view[0] = sx; view[4] = sy; view[8]  = sz; view[12] = -(sx * ex + sy * ey + sz * ez);
    view[1] = ux; view[5] = uy; view[9]  = uz; view[13] = -(ux * ex + uy * ey + uz * ez);
    view[2] = -fx; view[6] = -fy; view[10] = -fz; view[14] = (fx * ex + fy * ey + fz * ez);
    view[15] = 1.0f;

    memset(ortho, 0, sizeof(ortho));
    ortho[0]  = 1.0f / ext;
    ortho[5]  = 1.0f / ext;
    ortho[10] = -2.0f / (zf - zn);
    ortho[14] = -(zf + zn) / (zf - zn);
    ortho[15] = 1.0f;

    mat4_mul_cm(out_vp, ortho, view);

    memset(bias, 0, sizeof(bias));
    bias[0]  = 0.5f; bias[5]  = 0.5f; bias[10] = 0.5f;
    bias[12] = 0.5f; bias[13] = 0.5f; bias[14] = 0.5f - 0.0045f; /* baked tiny depth bias */
    bias[15] = 1.0f;
    mat4_mul_cm(out_bias_vp, bias, out_vp);
}

static uint16_t f32_to_f16(float x) {
    uint32_t b;
    uint32_t sign, exp, mant;
    memcpy(&b, &x, sizeof(b));
    sign = (b >> 16) & 0x8000u;
    exp  = (b >> 23) & 0xFFu;
    mant = b & 0x7FFFFFu;
    if (exp == 0xFFu) return (uint16_t)(sign | 0x7C00u | (mant ? 1u : 0u));
    if (exp <= 112u)  return (uint16_t)sign;
    if (exp >= 143u)  return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((exp - 112u) << 10) | ((mant + 0x1000u) >> 13));
}

static uint32_t pack_half2(float a, float b) {
    return (uint32_t)f32_to_f16(a) | ((uint32_t)f32_to_f16(b) << 16);
}

static int has_ext(const char *exts, const char *name) {
    return (exts && name && strstr(exts, name) != NULL) ? 1 : 0;
}

MK_Renderer *mk_renderer_create(uint32_t max_instances, uint32_t map_w, uint32_t map_h, MK_RenderCaps *out_caps) {
    MK_Renderer *r = (MK_Renderer *)calloc(1u, sizeof(MK_Renderer));
    int has_fb = 0, has_pls = 0, has_aniso = 0;
    GLint num_ext = 0;
    const char *vend, *rend, *ver;

    if (!r) return NULL;
    r->max_instances = max_instances;
    r->map_w = map_w;
    r->map_h = map_h;

    r->fow_words = (map_w * map_h + 63u) / 64u;
    r->sorted_inst   = (MK_Instance *)malloc((size_t)max_instances * sizeof(MK_Instance));
    r->marker_inst   = (MK_Instance *)malloc((size_t)max_instances * sizeof(MK_Instance));
    r->fow_pixels      = (uint8_t *)malloc((size_t)map_w * (size_t)map_h);
    r->fow_prev        = (uint8_t *)malloc((size_t)map_w * (size_t)map_h);
    r->fow_vis_prev    = (uint64_t *)calloc((size_t)(r->fow_words ? r->fow_words : 1u), sizeof(uint64_t));
    r->fow_exp_prev    = (uint64_t *)calloc((size_t)(r->fow_words ? r->fow_words : 1u), sizeof(uint64_t));
    r->light_grid_px   = (uint8_t *)malloc((size_t)map_w * (size_t)map_h * 8u);
    r->light_grid_prev = (uint8_t *)malloc((size_t)map_w * (size_t)map_h * 8u);
    r->light_grid_sc   = (float *)malloc((size_t)map_w * (size_t)map_h * 8u * sizeof(float));
    r->light_grid_base_px  = (uint8_t *)calloc((size_t)map_w * (size_t)map_h, 8u);
    r->light_grid_base_sc  = (float *)calloc((size_t)map_w * (size_t)map_h * 8u, sizeof(float));
    r->light_grid_res      = (float *)calloc((size_t)map_w * (size_t)map_h * 3u, sizeof(float));
    r->light_grid_base_res = (float *)calloc((size_t)map_w * (size_t)map_h * 3u, sizeof(float));
    r->grid_tile_stamp     = (uint32_t *)calloc((size_t)map_w * (size_t)map_h, sizeof(uint32_t));
    r->grid_touched        = (uint32_t *)malloc((size_t)map_w * (size_t)map_h * sizeof(uint32_t));
    if (!r->sorted_inst || !r->marker_inst || !r->fow_pixels || !r->fow_prev ||
        !r->fow_vis_prev || !r->fow_exp_prev ||
        !r->light_grid_px || !r->light_grid_prev || !r->light_grid_sc ||
        !r->light_grid_base_px || !r->light_grid_base_sc || !r->light_grid_res ||
        !r->light_grid_base_res || !r->grid_tile_stamp || !r->grid_touched) {
        mk_renderer_destroy(r);
        return NULL;
    }

    r->fwd_terrain_prog = link_program_hdr2_fs2(NULL, TERRAIN_VS, NULL, FWD_TERRAIN_FS, FWD_TERRAIN_FS_B, 0);
    r->fwd_inst_prog    = link_inst_program("#version 300 es\n", INST_VS, NULL, FWD_INST_FS, 0);
    if (!r->fwd_terrain_prog || !r->fwd_inst_prog) {
        mk_renderer_destroy(r);
        return NULL;
    }
    fetch_uniforms(r->fwd_terrain_prog, &r->ft_u);
    fetch_uniforms(r->fwd_inst_prog, &r->fi_u);

    r->zonly_terrain_prog = link_program(ZONLY_TERRAIN_VS, ZONLY_FS, 0);
    r->zonly_inst_prog    = link_inst_program("#version 300 es\n#define MK_ZONLY 1\n", ZONLY_INST_VS, NULL, ZONLY_FS, 0);
    if (r->zonly_terrain_prog && r->zonly_inst_prog) {
        r->zt_uViewProj = glGetUniformLocation(r->zonly_terrain_prog, "uViewProj");
        r->zi_uViewProj = glGetUniformLocation(r->zonly_inst_prog, "uViewProj");
        r->zi_uMeshId   = glGetUniformLocation(r->zonly_inst_prog, "uMeshId");
    }

    {
        const char *hdr_g8 = "#version 300 es\n";
        const char *hdr_g4 = "#version 300 es\n#define MK_TOP4 1\n";
        const char *hdr_sh = "#version 300 es\n#define MK_SHADOWS 1\n";
        const char *hdr_g4_sh = "#version 300 es\n#define MK_TOP4 1\n#define MK_SHADOWS 1\n";

        r->amd_terrain_prog    = link_program_hdr2_fs3(hdr_g8, AMD_IGPU_TERRAIN_VS, hdr_g8, AMD_IGPU_TERRAIN_FS, AMD_IGPU_TERRAIN_FS_B, AMD_IGPU_TERRAIN_FS_C, 0);
        r->amd_inst_prog       = link_inst_program(hdr_g8, AMD_IGPU_INST_VS, hdr_g8, AMD_IGPU_INST_FS, 0);
        r->amd_terrain_g4_prog = link_program_hdr2_fs3(hdr_g8, AMD_IGPU_TERRAIN_VS, hdr_g4, AMD_IGPU_TERRAIN_FS, AMD_IGPU_TERRAIN_FS_B, AMD_IGPU_TERRAIN_FS_C, 0);
        r->amd_inst_g4_prog    = link_inst_program(hdr_g8, AMD_IGPU_INST_VS, hdr_g4, AMD_IGPU_INST_FS, 0);
        r->amd_terrain_sh_prog = link_program_hdr2_fs3(hdr_sh, AMD_IGPU_TERRAIN_VS, hdr_sh, AMD_IGPU_TERRAIN_FS, AMD_IGPU_TERRAIN_FS_B, AMD_IGPU_TERRAIN_FS_C, 0);
        r->amd_inst_sh_prog    = link_inst_program(hdr_sh, AMD_IGPU_INST_VS, hdr_sh, AMD_IGPU_INST_FS, 0);
        if (r->amd_terrain_prog && r->amd_inst_prog) {
            fetch_uniforms(r->amd_terrain_prog, &r->at_u);
            fetch_uniforms(r->amd_inst_prog, &r->ai_u);
        }
        if (r->amd_terrain_g4_prog && r->amd_inst_g4_prog) {
            fetch_uniforms(r->amd_terrain_g4_prog, &r->at4_u);
            fetch_uniforms(r->amd_inst_g4_prog, &r->ai4_u);
        }
        if (r->amd_terrain_sh_prog) fetch_uniforms(r->amd_terrain_sh_prog, &r->at_sh_u);
        if (r->amd_inst_sh_prog)    fetch_uniforms(r->amd_inst_sh_prog,    &r->ai_sh_u);

        r->mali_terrain_prog       = link_program_hdr2_fs3(hdr_g8, MALI_FWD_TERRAIN_VS, hdr_g8, MALI_FWD_TERRAIN_FS, MALI_FWD_TERRAIN_FS_B, MALI_FWD_TERRAIN_FS_C, 0);
        r->mali_inst_prog          = link_inst_program(hdr_g8, MALI_FWD_INST_VS, hdr_g8, MALI_FWD_INST_FS, 0);
        r->mali_terrain_g4_prog    = link_program_hdr2_fs3(hdr_g8, MALI_FWD_TERRAIN_VS, hdr_g4, MALI_FWD_TERRAIN_FS, MALI_FWD_TERRAIN_FS_B, MALI_FWD_TERRAIN_FS_C, 0);
        r->mali_inst_g4_prog       = link_inst_program(hdr_g8, MALI_FWD_INST_VS, hdr_g4, MALI_FWD_INST_FS, 0);
        r->mali_terrain_sh_prog    = link_program_hdr2_fs3(hdr_sh, MALI_FWD_TERRAIN_VS, hdr_sh, MALI_FWD_TERRAIN_FS, MALI_FWD_TERRAIN_FS_B, MALI_FWD_TERRAIN_FS_C, 0);
        r->mali_inst_sh_prog       = link_inst_program(hdr_sh, MALI_FWD_INST_VS, hdr_sh, MALI_FWD_INST_FS, 0);
        r->mali_terrain_g4_sh_prog = link_program_hdr2_fs3(hdr_g4_sh, MALI_FWD_TERRAIN_VS, hdr_g4_sh, MALI_FWD_TERRAIN_FS, MALI_FWD_TERRAIN_FS_B, MALI_FWD_TERRAIN_FS_C, 0);
        r->mali_inst_g4_sh_prog    = link_inst_program(hdr_g4_sh, MALI_FWD_INST_VS, hdr_g4_sh, MALI_FWD_INST_FS, 0);
        if (r->mali_terrain_prog && r->mali_inst_prog) {
            fetch_uniforms(r->mali_terrain_prog, &r->mt_u);
            fetch_uniforms(r->mali_inst_prog, &r->mi_u);
        }
        if (r->mali_terrain_g4_prog && r->mali_inst_g4_prog) {
            fetch_uniforms(r->mali_terrain_g4_prog, &r->mt4_u);
            fetch_uniforms(r->mali_inst_g4_prog, &r->mi4_u);
        }
        if (r->mali_terrain_sh_prog)    fetch_uniforms(r->mali_terrain_sh_prog,    &r->mt_sh_u);
        if (r->mali_inst_sh_prog)       fetch_uniforms(r->mali_inst_sh_prog,       &r->mi_sh_u);
        if (r->mali_terrain_g4_sh_prog) fetch_uniforms(r->mali_terrain_g4_sh_prog, &r->mt4_sh_u);
        if (r->mali_inst_g4_sh_prog)    fetch_uniforms(r->mali_inst_g4_sh_prog,    &r->mi4_sh_u);

        r->intel_terrain_prog    = link_program_hdr2_fs3(hdr_g8, INTEL_UHD_TERRAIN_VS, hdr_g8, INTEL_UHD_TERRAIN_FS, INTEL_UHD_TERRAIN_FS_B, INTEL_UHD_TERRAIN_FS_C, 0);
        r->intel_inst_prog       = link_inst_program(hdr_g8, INTEL_UHD_INST_VS, hdr_g8, INTEL_UHD_INST_FS, 0);
        r->intel_terrain_g4_prog = link_program_hdr2_fs3(hdr_g4, INTEL_UHD_TERRAIN_VS, hdr_g4, INTEL_UHD_TERRAIN_FS, INTEL_UHD_TERRAIN_FS_B, INTEL_UHD_TERRAIN_FS_C, 0);
        r->intel_inst_g4_prog    = link_inst_program(hdr_g4, INTEL_UHD_INST_VS, hdr_g4, INTEL_UHD_INST_FS, 0);
        r->intel_terrain_sh_prog = link_program_hdr2_fs3(hdr_sh, INTEL_UHD_TERRAIN_VS, hdr_sh, INTEL_UHD_TERRAIN_FS, INTEL_UHD_TERRAIN_FS_B, INTEL_UHD_TERRAIN_FS_C, 0);
        r->intel_inst_sh_prog    = link_inst_program(hdr_sh, INTEL_UHD_INST_VS, hdr_sh, INTEL_UHD_INST_FS, 0);
        r->intel_terrain_g4_sh_prog = link_program_hdr2_fs3(hdr_g4_sh, INTEL_UHD_TERRAIN_VS, hdr_g4_sh, INTEL_UHD_TERRAIN_FS, INTEL_UHD_TERRAIN_FS_B, INTEL_UHD_TERRAIN_FS_C, 0);
        r->intel_inst_g4_sh_prog = link_inst_program(hdr_g4_sh, INTEL_UHD_INST_VS, hdr_g4_sh, INTEL_UHD_INST_FS, 0);
        if (r->intel_terrain_g4_sh_prog) fetch_uniforms(r->intel_terrain_g4_sh_prog, &r->it4_sh_u);
        if (r->intel_inst_g4_sh_prog) fetch_uniforms(r->intel_inst_g4_sh_prog, &r->ii4_sh_u);
        if (r->intel_terrain_prog && r->intel_inst_prog) {
            fetch_uniforms(r->intel_terrain_prog, &r->it_u);
            fetch_uniforms(r->intel_inst_prog, &r->ii_u);
        }
        if (r->intel_terrain_g4_prog && r->intel_inst_g4_prog) {
            fetch_uniforms(r->intel_terrain_g4_prog, &r->it4_u);
            fetch_uniforms(r->intel_inst_g4_prog, &r->ii4_u);
        }
        if (r->intel_terrain_sh_prog) fetch_uniforms(r->intel_terrain_sh_prog, &r->it_sh_u);
        if (r->intel_inst_sh_prog)    fetch_uniforms(r->intel_inst_sh_prog,    &r->ii_sh_u);
    }

    /* Compact 512x512 DEPTH_COMPONENT16 (512 KB) hardware-PCF shadow map (lazy 1024x1024 opt-in) */
    if (r->zonly_terrain_prog && r->zonly_inst_prog) {
        const GLenum none_buf = GL_NONE;
        GLint prev_fbo = 0;
        r->shadow_res = 512;
        glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prev_fbo);
        glGenTextures(1, &r->shadow_tex);
        glBindTexture(GL_TEXTURE_2D, r->shadow_tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT16, r->shadow_res, r->shadow_res, 0,
                     GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, NULL);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
        glGenFramebuffers(1, &r->shadow_fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, r->shadow_fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, r->shadow_tex, 0);
        glDrawBuffers(1, &none_buf);
        glReadBuffer(GL_NONE);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
            r->shadow_ready = 1;
        }
        glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
    }

    glGetIntegerv(GL_NUM_EXTENSIONS, &num_ext);
    for (GLint i = 0; i < num_ext; ++i) {
        const char *e = (const char *)glGetStringi(GL_EXTENSIONS, (GLuint)i);
        if (has_ext(e, "GL_EXT_shader_framebuffer_fetch")) has_fb = 1;
        if (has_ext(e, "GL_EXT_shader_pixel_local_storage")) has_pls = 1;
        if (has_ext(e, "GL_EXT_texture_filter_anisotropic")) has_aniso = 1;
        if (has_ext(e, "GL_EXT_multi_draw_indirect")) r->use_mdi = 1;
    }
    if (r->use_mdi) {
        int has_base_inst = 0;
        for (GLint i = 0; i < num_ext; ++i) {
            const char *e = (const char *)glGetStringi(GL_EXTENSIONS, (GLuint)i);
            if (has_ext(e, "GL_EXT_base_instance")) { has_base_inst = 1; break; }
        }
        r->mdi_fn = (MK_MdiFn)eglGetProcAddress("glMultiDrawElementsIndirectEXT");
        if (!has_base_inst || !r->mdi_fn) { r->use_mdi = 0; r->mdi_fn = NULL; }
    }

    if (has_pls) {
        r->pls_clear_prog   = link_program(FS_TRI_VS,  PLS_CLEAR_FS,           0);
        r->pls_terrain_prog = link_program(TERRAIN_VS, PLS_TERRAIN_FS,         0);
        r->pls_inst_prog    = link_inst_program("#version 300 es\n", INST_VS, NULL, PLS_INST_FS, 0);
        r->pls_resolve_prog = link_program(FS_TRI_VS,  PLS_RESOLVE_FS,         0);
        r->pls_cluster_prog = link_program(FS_TRI_VS,  PLS_CLUSTER_RESOLVE_FS, 0);
        if (r->pls_clear_prog && r->pls_terrain_prog && r->pls_inst_prog && r->pls_resolve_prog) {
            r->pls_ready = 1;
            fetch_uniforms(r->pls_terrain_prog, &r->pt_u);
            fetch_uniforms(r->pls_inst_prog, &r->pi_u);
            r->pr_uInvVP       = glGetUniformLocation(r->pls_resolve_prog, "uInvViewProj");
            r->pr_uInvRes      = glGetUniformLocation(r->pls_resolve_prog, "uInvRes");
            r->pr_uEye         = glGetUniformLocation(r->pls_resolve_prog, "uEye");
            r->pr_uSunDir      = glGetUniformLocation(r->pls_resolve_prog, "uSunDir");
            r->pr_uTime        = glGetUniformLocation(r->pls_resolve_prog, "uTime");
            r->pr_uLightCount  = glGetUniformLocation(r->pls_resolve_prog, "uLightCount");
            r->pr_uLightPosRad = glGetUniformLocation(r->pls_resolve_prog, "uLightPosRad");
            r->pr_uLightColInt = glGetUniformLocation(r->pls_resolve_prog, "uLightColInt");
            if (r->pls_cluster_prog) {
                r->pc_uInvVP        = glGetUniformLocation(r->pls_cluster_prog, "uInvViewProj");
                r->pc_uInvRes       = glGetUniformLocation(r->pls_cluster_prog, "uInvRes");
                r->pc_uEye          = glGetUniformLocation(r->pls_cluster_prog, "uEye");
                r->pc_uSunDir       = glGetUniformLocation(r->pls_cluster_prog, "uSunDir");
                r->pc_uTime         = glGetUniformLocation(r->pls_cluster_prog, "uTime");
                r->pc_uMapSize      = glGetUniformLocation(r->pls_cluster_prog, "uMapSize");
                r->pc_uLightGridTex = glGetUniformLocation(r->pls_cluster_prog, "uLightGridTex");
                r->pc_uLightPosRad  = glGetUniformLocation(r->pls_cluster_prog, "uLightPosRad");
                r->pc_uLightColInt  = glGetUniformLocation(r->pls_cluster_prog, "uLightColInt");
            }
        }
    }

    vend = (const char *)glGetString(GL_VENDOR);
    rend = (const char *)glGetString(GL_RENDERER);
    ver  = (const char *)glGetString(GL_VERSION);

    /* Hardware profile auto-selection */
    if (r->mali_terrain_prog && r->mali_inst_prog && rend && strstr(rend, "Mali")) {
        r->profile     = MK_PROFILE_MALI_G57;
        r->active_path = MK_PATH_MALI_FPK;
    } else if (r->pls_ready && r->pls_cluster_prog && rend && strstr(rend, "Mali")) {
        r->profile     = MK_PROFILE_MALI_G57;
        r->active_path = MK_PATH_PLS_CLUSTERED;
    } else if (r->intel_terrain_prog && r->intel_inst_prog &&
               ((vend && strstr(vend, "Intel")) || (rend && strstr(rend, "Intel")))) {
        r->profile     = MK_PROFILE_INTEL_UHD;
        r->active_path = MK_PATH_INTEL_UHD;
    } else if (r->amd_terrain_prog && r->amd_inst_prog &&
               ((vend && strstr(vend, "AMD")) || (rend && (strstr(rend, "AMD") || strstr(rend, "Radeon") || strstr(rend, "raphael"))))) {
        r->profile     = MK_PROFILE_AMD_IGPU;
        r->active_path = MK_PATH_FWD_CLUSTERED;
    } else if (r->pls_ready && r->pls_cluster_prog) {
        r->profile     = MK_PROFILE_MALI_G57;
        r->active_path = MK_PATH_PLS_CLUSTERED;
    } else if (r->amd_terrain_prog && r->amd_inst_prog) {
        r->profile     = MK_PROFILE_GENERIC_FWD;
        r->active_path = MK_PATH_FWD_CLUSTERED;
    } else {
        r->profile     = MK_PROFILE_GENERIC_FWD;
        r->active_path = MK_PATH_FORWARD;
    }

    /* Auto-enable Z-only depth prepass only on silicon-verified Hi-Z/Early-Z profiles.
     * Mali TBDR (FPK) already discards occluded fragments inside tile SRAM (measured +0.16 ms slower). */
    r->flags = (r->profile == MK_PROFILE_AMD_IGPU || r->profile == MK_PROFILE_INTEL_UHD)
             ? MK_RF_DEPTH_PREPASS
             : MK_RF_NONE;

    build_mega_meshes(r);

    r->cshadow_prog = link_program(CSHADOW_VS, CSHADOW_FS, 0);
    if (r->cshadow_prog) {
        static const float quad_xy[12] = {
            -1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,
            -1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f
        };
        r->cs_uViewProj = glGetUniformLocation(r->cshadow_prog, "uViewProj");
        r->cs_uMapSize  = glGetUniformLocation(r->cshadow_prog, "uMapSize");
        r->cs_uFoWTex   = glGetUniformLocation(r->cshadow_prog, "uFoWTex");
        glGenVertexArrays(1, &r->cshadow_vao);
        glGenBuffers(1, &r->cshadow_vbo);
        glBindVertexArray(r->cshadow_vao);
        glBindBuffer(GL_ARRAY_BUFFER, r->cshadow_vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof(quad_xy), quad_xy, GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 8, (const void *)0);
        glBindBuffer(GL_ARRAY_BUFFER, r->inst_vbo);
        glEnableVertexAttribArray(3);
        glVertexAttribDivisor(3, 1);
        glEnableVertexAttribArray(5);
        glVertexAttribDivisor(5, 1);
        glEnableVertexAttribArray(6);
        glVertexAttribDivisor(6, 1);
        glEnableVertexAttribArray(8);
        glVertexAttribDivisor(8, 1);
        glBindVertexArray(0);
    }

    glGenTextures(1, &r->fow_tex);
    glBindTexture(GL_TEXTURE_2D, r->fow_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    memset(r->fow_pixels, 255, (size_t)map_w * (size_t)map_h);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, (GLsizei)map_w, (GLsizei)map_h, 0, GL_RED, GL_UNSIGNED_BYTE, r->fow_pixels);

    glGenTextures(1, &r->light_grid_tex);
    glBindTexture(GL_TEXTURE_2D, r->light_grid_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    memset(r->light_grid_px, 0, (size_t)map_w * (size_t)map_h * 8u);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, (GLsizei)map_w, (GLsizei)(map_h * 2u), 0, GL_RGBA, GL_UNSIGNED_BYTE, r->light_grid_px);

    /* Procedural 128x128 RGBA8 L1-cached mipmapped surface detail texture (replaces ~55 ALU ops/pixel!):
     * R = multi-scale stone/concrete grain, G = organic puddle/snowdrift/caustic fBm,
     * B = fine mineral grit / snow micro-sparkle, A = anti-aliased diamond-plate tread. */
    {
        enum { DT_N = 128 };
        uint8_t *dt = (uint8_t *)malloc((size_t)(DT_N * DT_N * 4));
        if (dt) {
            for (int py = 0; py < DT_N; ++py) {
                float v = (float)py / (float)DT_N;
                for (int px = 0; px < DT_N; ++px) {
                    float u = (float)px / (float)DT_N;
                    /* Seamless periodic value noise helper via 4-octave inline bilinear sampling */
                    float oct[4];
                    static const int freqs[4] = { 4, 8, 16, 32 };
                    static const uint32_t seeds[4] = { 0x13579BDFu, 0x2468ACE1u, 0x9E3779B9u, 0x7F4A7C15u };
                    for (int o = 0; o < 4; ++o) {
                        int f = freqs[o];
                        float fx = u * (float)f, fy = v * (float)f;
                        int ix = (int)floorf(fx), iy = (int)floorf(fy);
                        float tx = fx - (float)ix, ty = fy - (float)iy;
                        float sx = tx * tx * (3.0f - 2.0f * tx);
                        float sy = ty * ty * (3.0f - 2.0f * ty);
                        int x0 = ix & (f - 1), x1 = (ix + 1) & (f - 1);
                        int y0 = iy & (f - 1), y1 = (iy + 1) & (f - 1);
                        uint32_t s = seeds[o];
                        uint32_t h00 = ((uint32_t)x0 * 374761393u + (uint32_t)y0 * 668265263u) ^ s;
                        uint32_t h10 = ((uint32_t)x1 * 374761393u + (uint32_t)y0 * 668265263u) ^ s;
                        uint32_t h01 = ((uint32_t)x0 * 374761393u + (uint32_t)y1 * 668265263u) ^ s;
                        uint32_t h11 = ((uint32_t)x1 * 374761393u + (uint32_t)y1 * 668265263u) ^ s;
                        h00 = (h00 ^ (h00 >> 13)) * 1274126177u; h00 ^= (h00 >> 16);
                        h10 = (h10 ^ (h10 >> 13)) * 1274126177u; h10 ^= (h10 >> 16);
                        h01 = (h01 ^ (h01 >> 13)) * 1274126177u; h01 ^= (h01 >> 16);
                        h11 = (h11 ^ (h11 >> 13)) * 1274126177u; h11 ^= (h11 >> 16);
                        float v00 = (float)(h00 & 0xFFFFu) * (1.0f / 65535.0f);
                        float v10 = (float)(h10 & 0xFFFFu) * (1.0f / 65535.0f);
                        float v01 = (float)(h01 & 0xFFFFu) * (1.0f / 65535.0f);
                        float v11 = (float)(h11 & 0xFFFFu) * (1.0f / 65535.0f);
                        float a = v00 + (v10 - v00) * sx;
                        float b = v01 + (v11 - v01) * sx;
                        oct[o] = a + (b - a) * sy;
                    }
                    uint32_t fh = ((uint32_t)px * 2246822519u + (uint32_t)py * 3266489917u) ^ 0x51A7F00Du;
                    fh = (fh ^ (fh >> 15)) * 668265263u; fh ^= (fh >> 13);
                    float fine = (float)(fh & 0xFFFFu) * (1.0f / 65535.0f);
                    float r_ch = oct[1] * 0.42f + oct[2] * 0.36f + oct[3] * 0.22f;
                    float g_ch = oct[0] * 0.56f + oct[1] * 0.30f + oct[2] * 0.14f;
                    float b_ch = oct[3] * 0.35f + fine * 0.65f;
                    float d1 = (u + v) * 20.0f; d1 -= floorf(d1); d1 = fabsf(d1 - 0.5f);
                    float d2 = (u - v + 4.0f) * 20.0f; d2 -= floorf(d2); d2 = fabsf(d2 - 0.5f);
                    float dia = d1 * d2;
                    float a_ch = (dia - 0.05f) * (1.0f / 0.13f);
                    if (a_ch < 0.0f) a_ch = 0.0f; else if (a_ch > 1.0f) a_ch = 1.0f;
                    a_ch = a_ch * a_ch * (3.0f - 2.0f * a_ch);
                    size_t idx = ((size_t)py * (size_t)DT_N + (size_t)px) * 4u;
                    dt[idx + 0u] = (uint8_t)(r_ch * 255.0f + 0.5f);
                    dt[idx + 1u] = (uint8_t)(g_ch * 255.0f + 0.5f);
                    dt[idx + 2u] = (uint8_t)(b_ch * 255.0f + 0.5f);
                    dt[idx + 3u] = (uint8_t)(a_ch * 255.0f + 0.5f);
                }
            }
            glGenTextures(1, &r->detail_tex);
            glBindTexture(GL_TEXTURE_2D, r->detail_tex);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, DT_N, DT_N, 0, GL_RGBA, GL_UNSIGNED_BYTE, dt);
            glGenerateMipmap(GL_TEXTURE_2D);
            free(dt);
        }
        r->grid_prev_y0 = 0;
        r->grid_prev_y1 = -1;
    }

    if (out_caps) {
        snprintf(out_caps->renderer_str, sizeof(out_caps->renderer_str), "%s / %s",
                 vend ? vend : "?", rend ? rend : "?");
        snprintf(out_caps->version_str, sizeof(out_caps->version_str), "%s", ver ? ver : "?");
        out_caps->has_fb_fetch   = has_fb;
        out_caps->has_pls        = has_pls;
        out_caps->pls_ready      = r->pls_ready;
        out_caps->has_anisotropy = has_aniso;
        out_caps->profile        = r->profile;
    }
    return r;
}

int mk_renderer_set_path(MK_Renderer *r, MK_RenderPath path) {
    if (!r) return 0;
    if ((path == MK_PATH_PLS_DEFERRED && !r->pls_ready) ||
        (path == MK_PATH_PLS_CLUSTERED && !(r->pls_ready && r->pls_cluster_prog)) ||
        (path == MK_PATH_FWD_CLUSTERED && !(r->amd_terrain_prog && r->amd_inst_prog)) ||
        (path == MK_PATH_MALI_FPK && !(r->mali_terrain_prog && r->mali_inst_prog)) ||
        (path == MK_PATH_INTEL_UHD && !(r->intel_terrain_prog && r->intel_inst_prog))) {
        r->active_path = MK_PATH_FORWARD;
        return 0;
    }
    r->active_path = path;
    return 1;
}

MK_RenderPath mk_renderer_get_path(const MK_Renderer *r) {
    return r ? r->active_path : MK_PATH_FORWARD;
}

int mk_renderer_set_profile(MK_Renderer *r, MK_GpuProfile profile) {
    if (!r) return 0;
    if (profile == MK_PROFILE_AUTO) return 1;
    if (profile == MK_PROFILE_GENERIC_FWD) {
        if (!r->fwd_terrain_prog || !r->fwd_inst_prog) return 0;
        r->profile     = profile;
        r->active_path = MK_PATH_FORWARD;
        r->flags      &= ~MK_RF_DEPTH_PREPASS;
        return 1;
    }
    if (profile == MK_PROFILE_MALI_G57) {
        if (!r->mali_terrain_prog || !r->mali_inst_prog) return 0;
        r->profile     = profile;
        r->active_path = MK_PATH_MALI_FPK;
        r->flags      &= ~MK_RF_DEPTH_PREPASS;
        return 1;
    }
    if (profile == MK_PROFILE_INTEL_UHD) {
        if (!r->intel_terrain_prog || !r->intel_inst_prog) return 0;
        r->profile     = profile;
        r->active_path = MK_PATH_INTEL_UHD;
        r->flags      |= MK_RF_DEPTH_PREPASS;
        return 1;
    }
    if (profile == MK_PROFILE_AMD_IGPU) {
        if (!r->amd_terrain_prog || !r->amd_inst_prog) return 0;
        r->profile     = profile;
        r->active_path = MK_PATH_FWD_CLUSTERED;
        r->flags      |= MK_RF_DEPTH_PREPASS;
        return 1;
    }
    return 0;
}

MK_GpuProfile mk_renderer_get_profile(const MK_Renderer *r) {
    return r ? r->profile : MK_PROFILE_AUTO;
}

void mk_renderer_set_flags(MK_Renderer *r, uint32_t flags) {
    if (r) r->flags = flags;
}

uint32_t mk_renderer_get_flags(const MK_Renderer *r) {
    return r ? r->flags : 0u;
}

void mk_renderer_set_overlay(MK_Renderer *r, const MK_Instance *inst, uint32_t count) {
    if (!r) return;
    if (!inst || count == 0u) {
        r->overlay_count = 0u;
        return;
    }
    if (count > MK_MAX_OVERLAY) count = MK_MAX_OVERLAY;
    memcpy(r->overlay_inst, inst, (size_t)count * sizeof(MK_Instance));
    r->overlay_count = count;
}

void mk_renderer_set_tile_colors(MK_Renderer *r, const uint32_t *rgba_abgr, uint32_t count) {
    if (!r) return;
    if (!rgba_abgr || count == 0u) {
        r->tile_color_count = 0u;
        r->terrain_dirty = 1;
        return;
    }
    if (count > r->tile_color_cap) {
        uint32_t *p = (uint32_t *)realloc(r->tile_colors, (size_t)count * sizeof(uint32_t));
        if (!p) return;
        r->tile_colors = p;
        r->tile_color_cap = count;
    }
    memcpy(r->tile_colors, rgba_abgr, (size_t)count * sizeof(uint32_t));
    r->tile_color_count = count;
    r->terrain_dirty = 1;
}

void mk_renderer_set_entity_tints(MK_Renderer *r, const uint32_t *rgba_abgr, uint32_t count) {
    if (!r) return;
    if (!rgba_abgr || count == 0u) {
        r->entity_tint_count = 0u;
        return;
    }
    if (count > r->entity_tint_cap) {
        uint32_t *p = (uint32_t *)realloc(r->entity_tints, (size_t)count * sizeof(uint32_t));
        if (!p) return;
        r->entity_tints = p;
        r->entity_tint_cap = count;
    }
    memcpy(r->entity_tints, rgba_abgr, (size_t)count * sizeof(uint32_t));
    r->entity_tint_count = count;
}

void mk_renderer_destroy(MK_Renderer *r) {
    if (!r) return;
    if (r->zonly_terrain_prog) glDeleteProgram(r->zonly_terrain_prog);
    if (r->zonly_inst_prog)    glDeleteProgram(r->zonly_inst_prog);
    if (r->fwd_terrain_prog)   glDeleteProgram(r->fwd_terrain_prog);
    if (r->fwd_inst_prog)      glDeleteProgram(r->fwd_inst_prog);
    if (r->amd_terrain_prog)      glDeleteProgram(r->amd_terrain_prog);
    if (r->amd_inst_prog)         glDeleteProgram(r->amd_inst_prog);
    if (r->amd_terrain_g4_prog)   glDeleteProgram(r->amd_terrain_g4_prog);
    if (r->amd_inst_g4_prog)      glDeleteProgram(r->amd_inst_g4_prog);
    if (r->amd_terrain_sh_prog)   glDeleteProgram(r->amd_terrain_sh_prog);
    if (r->amd_inst_sh_prog)      glDeleteProgram(r->amd_inst_sh_prog);
    if (r->mali_terrain_prog)     glDeleteProgram(r->mali_terrain_prog);
    if (r->mali_inst_prog)        glDeleteProgram(r->mali_inst_prog);
    if (r->mali_terrain_g4_prog)  glDeleteProgram(r->mali_terrain_g4_prog);
    if (r->mali_inst_g4_prog)     glDeleteProgram(r->mali_inst_g4_prog);
    if (r->mali_terrain_sh_prog)    glDeleteProgram(r->mali_terrain_sh_prog);
    if (r->mali_inst_sh_prog)       glDeleteProgram(r->mali_inst_sh_prog);
    if (r->mali_terrain_g4_sh_prog) glDeleteProgram(r->mali_terrain_g4_sh_prog);
    if (r->mali_inst_g4_sh_prog)    glDeleteProgram(r->mali_inst_g4_sh_prog);
    if (r->intel_terrain_prog)    glDeleteProgram(r->intel_terrain_prog);
    if (r->intel_inst_prog)       glDeleteProgram(r->intel_inst_prog);
    if (r->intel_terrain_g4_prog) glDeleteProgram(r->intel_terrain_g4_prog);
    if (r->intel_inst_g4_prog)    glDeleteProgram(r->intel_inst_g4_prog);
    if (r->intel_terrain_sh_prog) glDeleteProgram(r->intel_terrain_sh_prog);
    if (r->intel_inst_sh_prog)    glDeleteProgram(r->intel_inst_sh_prog);
    if (r->intel_terrain_g4_sh_prog) glDeleteProgram(r->intel_terrain_g4_sh_prog);
    if (r->intel_inst_g4_sh_prog) glDeleteProgram(r->intel_inst_g4_sh_prog);
    if (r->pls_clear_prog)   glDeleteProgram(r->pls_clear_prog);
    if (r->pls_terrain_prog) glDeleteProgram(r->pls_terrain_prog);
    if (r->pls_inst_prog)    glDeleteProgram(r->pls_inst_prog);
    if (r->pls_resolve_prog) glDeleteProgram(r->pls_resolve_prog);
    if (r->pls_cluster_prog) glDeleteProgram(r->pls_cluster_prog);
    if (r->cshadow_prog)     glDeleteProgram(r->cshadow_prog);
    if (r->cshadow_vao)      glDeleteVertexArrays(1, &r->cshadow_vao);
    if (r->cshadow_vbo)      glDeleteBuffers(1, &r->cshadow_vbo);
    if (r->shadow_fbo)       glDeleteFramebuffers(1, &r->shadow_fbo);
    if (r->shadow_tex)       glDeleteTextures(1, &r->shadow_tex);
    if (r->empty_vao)        glDeleteVertexArrays(1, &r->empty_vao);
    if (r->mega_vao)         glDeleteVertexArrays(1, &r->mega_vao);
    if (r->mega_vbo)         glDeleteBuffers(1, &r->mega_vbo);
    if (r->mega_joint_vbo)   glDeleteBuffers(1, &r->mega_joint_vbo);
    if (r->mega_ibo)         glDeleteBuffers(1, &r->mega_ibo);
    if (r->inst_vbo)         glDeleteBuffers(1, &r->inst_vbo);
    if (r->mdi_buf)          glDeleteBuffers(1, &r->mdi_buf);
    if (r->terrain_vao)      glDeleteVertexArrays(1, &r->terrain_vao);
    if (r->terrain_vbo)      glDeleteBuffers(1, &r->terrain_vbo);
    if (r->terrain_ibo)      glDeleteBuffers(1, &r->terrain_ibo);
    if (r->fow_tex)          glDeleteTextures(1, &r->fow_tex);
    if (r->light_grid_tex)   glDeleteTextures(1, &r->light_grid_tex);
    if (r->detail_tex)       glDeleteTextures(1, &r->detail_tex);
    free(r->terrain_chunks);
    free(r->tile_colors);
    free(r->entity_tints);
    free(r->sorted_inst);
    free(r->marker_inst);
    free(r->fow_pixels);
    free(r->fow_prev);
    free(r->fow_vis_prev);
    free(r->fow_exp_prev);
    free(r->light_grid_px);
    free(r->light_grid_prev);
    free(r->light_grid_sc);
    free(r->light_grid_base_px);
    free(r->light_grid_base_sc);
    free(r->light_grid_res);
    free(r->light_grid_base_res);
    free(r->grid_tile_stamp);
    free(r->grid_touched);
    free(r);
}

static void bind_inst_attribs_at(uint32_t base_inst) {
    size_t off = (size_t)base_inst * sizeof(MK_Instance);
    glVertexAttribPointer(3, 4, GL_FLOAT, GL_FALSE, sizeof(MK_Instance),
                          (const void *)(off + offsetof(MK_Instance, wx)));
    glVertexAttribPointer(4, 1, GL_UNSIGNED_SHORT, GL_TRUE, sizeof(MK_Instance),
                          (const void *)(off + offsetof(MK_Instance, yaw_u16)));
    glVertexAttribPointer(5, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(MK_Instance),
                          (const void *)(off + offsetof(MK_Instance, rgba_tint)));
    glVertexAttribPointer(6, 1, GL_UNSIGNED_SHORT, GL_TRUE, sizeof(MK_Instance),
                          (const void *)(off + offsetof(MK_Instance, height_q8)));
    glVertexAttribPointer(8, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(MK_Instance),
                          (const void *)(off + offsetof(MK_Instance, entity_id)));
}

/* Fused instanced bucket dispatch.
 * Mirrors the monokernel idea of collapsing many dispatches into one: when
 * GL_EXT_multi_draw_indirect + GL_EXT_base_instance are available, every
 * non-empty mesh bucket is drawn by a SINGLE glMultiDrawElementsIndirectEXT
 * call (baseInstance selects each bucket's contiguous MK_Instance range, and
 * per-instance mesh_id is fed to the vertex shader as attribute location 7).
 * Fallback: one glDrawElementsInstanced per bucket for older GLES 3.0 drivers. */
static void draw_instanced_buckets_masked(MK_Renderer *r, uint32_t total_inst, int upload_vbo,
                                          uint32_t exclude_mask, uint32_t *draws) {
    MK_MdiCmd cmds[MK_MESH_COUNT];
    uint16_t bmesh[MK_MESH_COUNT];
    uint32_t ncmd = 0u, m;
    if (total_inst == 0u) return;
    glBindVertexArray(r->mega_vao);
    glBindBuffer(GL_ARRAY_BUFFER, r->inst_vbo);
    if (upload_vbo) {
        glBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)((size_t)total_inst * sizeof(MK_Instance)), r->sorted_inst);
    }
    for (m = 0u; m < MK_MESH_COUNT; ++m) {
        uint32_t cnt = r->mesh_counts[m];
        const MeshSlice *sl = &r->slices[m];
        if (cnt == 0u || sl->index_count == 0u || (exclude_mask & (1u << m))) continue;
        cmds[ncmd].count         = sl->index_count;
        cmds[ncmd].instanceCount = cnt;
        cmds[ncmd].firstIndex    = sl->index_offset;
        cmds[ncmd].baseVertex    = 0;
        cmds[ncmd].baseInstance  = r->mesh_offsets[m];
        bmesh[ncmd] = (uint16_t)m;
        ++ncmd;
    }
    if (ncmd == 0u) return;
    if (r->use_mdi && (r->flags & MK_RF_MULTI_DRAW)) {
        bind_inst_attribs_at(0u);
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, r->mdi_buf);
        glBufferSubData(GL_DRAW_INDIRECT_BUFFER, 0, (GLsizeiptr)(ncmd * sizeof(MK_MdiCmd)), cmds);
        r->mdi_fn(GL_TRIANGLES, GL_UNSIGNED_INT, (const void *)0, (GLsizei)ncmd, (GLsizei)sizeof(MK_MdiCmd));
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
        (*draws)++;
    } else {
        for (uint32_t k = 0u; k < ncmd; ++k) {
            const MeshSlice *sl = &r->slices[bmesh[k]];
            bind_inst_attribs_at(cmds[k].baseInstance);
            glDrawElementsInstanced(GL_TRIANGLES, (GLsizei)sl->index_count, GL_UNSIGNED_INT,
                                    (const void *)((size_t)sl->index_offset * sizeof(uint32_t)),
                                    (GLsizei)cmds[k].instanceCount);
            (*draws)++;
        }
    }
}

static void draw_instanced_buckets(MK_Renderer *r, uint32_t total_inst, int upload_vbo, uint32_t *draws) {
    draw_instanced_buckets_masked(r, total_inst, upload_vbo, 0u, draws);
}

/* Soft analytical elliptical ground contact shadow under every grounded humanoid & creature.
 * Draws after terrain & opaque instances (depth LEQUAL, depth-write off, alpha blend) so
 * boots write depth cleanly in front and the shadow grounds characters without ever floating. */
static void draw_contact_shadows(MK_Renderer *r, const MK_World *w, uint32_t *draws) {
    static const uint16_t actor_meshes[7] = {
        MK_MESH_RANGER, MK_MESH_ENEMY, MK_MESH_CIVILIAN, MK_MESH_MEDIC,
        MK_MESH_TRADER, MK_MESH_ALIEN_BUG, MK_MESH_ALIEN_BRUTE
    };
    uint32_t any = 0u;
    if (!r->cshadow_prog || !r->cshadow_vao) return;
    for (int i = 0; i < 7; ++i) any += r->mesh_counts[actor_meshes[i]];
    if (any == 0u) return;

    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    glDepthFunc(GL_LEQUAL);
    glDisable(GL_CULL_FACE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, r->fow_tex);

    glUseProgram(r->cshadow_prog);
    glUniformMatrix4fv(r->cs_uViewProj, 1, GL_FALSE, w->cam.view_proj);
    glUniform2f(r->cs_uMapSize, (float)r->map_w, (float)r->map_h);
    glUniform1i(r->cs_uFoWTex, 0);

    glBindVertexArray(r->cshadow_vao);
    glBindBuffer(GL_ARRAY_BUFFER, r->inst_vbo);
    for (int i = 0; i < 7; ++i) {
        uint16_t m = actor_meshes[i];
        uint32_t cnt = r->mesh_counts[m];
        size_t off;
        if (cnt == 0u) continue;
        off = (size_t)r->mesh_offsets[m] * sizeof(MK_Instance);
        glVertexAttribPointer(3, 4, GL_FLOAT, GL_FALSE, sizeof(MK_Instance),
                              (const void *)(off + offsetof(MK_Instance, wx)));
        glVertexAttribPointer(5, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(MK_Instance),
                              (const void *)(off + offsetof(MK_Instance, rgba_tint)));
        glVertexAttribPointer(6, 1, GL_UNSIGNED_SHORT, GL_TRUE, sizeof(MK_Instance),
                              (const void *)(off + offsetof(MK_Instance, height_q8)));
        glVertexAttribPointer(8, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(MK_Instance),
                              (const void *)(off + offsetof(MK_Instance, entity_id)));
        glDrawArraysInstanced(GL_TRIANGLES, 0, 6, (GLsizei)cnt);
        (*draws)++;
    }
    glDisable(GL_BLEND);
    glEnable(GL_CULL_FACE);
    glDepthMask(GL_TRUE);
    glDepthFunc(GL_LESS);
}

static inline void accum_residual_light(float *res, const MK_Renderer *r, const MK_World *w,
                                        uint32_t li, int32_t tx, int32_t ty, float tz) {
    const MK_Light *l = &w->lights[li];
    float rad = r->light_pos_rad[li * 4u + 3u];
    float inv_r = 1.0f / (rad > 1e-4f ? rad : 1e-4f);
    float inv_r2 = inv_r * inv_r;
    float dx = l->wx - ((float)tx + 0.5f);
    float dy = l->wy - ((float)ty + 0.5f);
    float dz = l->wz - tz;
    float d2 = dx * dx + dy * dy + dz * dz;
    float att = 1.0f - d2 * inv_r2;
    float att2, att4, wf;
    if (att <= 0.0f || dz <= 0.0f) return;
    att2 = att * att;
    att4 = att2 * att2;
    wf = att4 * (0.6f + 5.5f * att) * dz * inv_r * l->intensity;
    res[0] += l->r * wf;
    res[1] += l->g * wf;
    res[2] += l->b * wf;
}

/* Insert one light into a top-8 (or top-4 + residual RGB) world-space light cluster grid.
 * When `track` is set, each tile touched by this light is first restored from the cached
 * static-light base so only the moving dynamic lights need per-frame evaluation. */
static void light_grid_insert_light(MK_Renderer *r, const MK_World *w, uint32_t li, int max_slots,
                                    float *sc, uint8_t *px, float *res_rgb,
                                    int track, uint32_t stamp, uint32_t *ntouched) {
    uint32_t mw = r->map_w, mh = r->map_h;
    uint32_t tiles = mw * mh;
    int use_res = (max_slots <= 4);
    float lx = r->light_pos_rad[li * 4u + 0u];
    float ly = r->light_pos_rad[li * 4u + 1u];
    float lz = r->light_pos_rad[li * 4u + 2u];
    float rad = r->light_pos_rad[li * 4u + 3u];
    float inten = w->lights[li].intensity;
    float r2 = rad * rad;
    int32_t x0 = (int32_t)floorf(lx - rad);
    int32_t x1 = (int32_t)ceilf(lx + rad);
    int32_t y0 = (int32_t)floorf(ly - rad);
    int32_t y1 = (int32_t)ceilf(ly + rad);
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 >= (int32_t)mw) x1 = (int32_t)mw - 1;
    if (y1 >= (int32_t)mh) y1 = (int32_t)mh - 1;

    for (int32_t ty = y0; ty <= y1; ++ty) {
        float dy = ((float)ty + 0.5f) - ly;
        for (int32_t tx = x0; tx <= x1; ++tx) {
            uint32_t tidx = (uint32_t)ty * mw + (uint32_t)tx;
            float th = w->tile_height[tidx];
            float dx = ((float)tx + 0.5f) - lx;
            float dz = (th + 0.8f) - lz;
            float d2 = dx * dx + dy * dy + dz * dz * 0.25f;
            float att, score, min_v;
            int min_s = 0;
            if (d2 >= r2) continue;
            if (track && r->grid_tile_stamp[tidx] != stamp) {
                r->grid_tile_stamp[tidx] = stamp;
                memcpy(&sc[tidx * (uint32_t)max_slots], &r->light_grid_base_sc[tidx * (uint32_t)max_slots],
                       (size_t)max_slots * sizeof(float));
                memcpy(&px[tidx * 4u], &r->light_grid_base_px[tidx * 4u], 4u);
                memcpy(&px[(tiles + tidx) * 4u], &r->light_grid_base_px[(tiles + tidx) * 4u], 4u);
                if (use_res) {
                    memcpy(&res_rgb[tidx * 3u], &r->light_grid_base_res[tidx * 3u], 3u * sizeof(float));
                }
                r->grid_touched[(*ntouched)++] = tidx;
            }
            att = 1.0f - d2 / r2;
            score = inten * (att * att) / (1.0f + d2 * 0.22f);
            min_v = sc[tidx * (uint32_t)max_slots + 0u];
            for (int sl = 1; sl < max_slots; ++sl) {
                float sv = sc[tidx * (uint32_t)max_slots + (uint32_t)sl];
                if (sv < min_v) { min_v = sv; min_s = sl; }
            }
            if (score > min_v) {
                if (use_res) {
                    uint8_t prev = px[tidx * 4u + (uint32_t)min_s];
                    if (prev != 0u) {
                        accum_residual_light(&res_rgb[tidx * 3u], r, w, (uint32_t)(prev - 1u), tx, ty, th);
                    }
                }
                sc[tidx * (uint32_t)max_slots + (uint32_t)min_s] = score;
                if (min_s < 4) {
                    px[tidx * 4u + (uint32_t)min_s] = (uint8_t)(li + 1u);
                } else {
                    px[(tiles + tidx) * 4u + (uint32_t)(min_s - 4)] = (uint8_t)(li + 1u);
                }
            } else if (use_res) {
                accum_residual_light(&res_rgb[tidx * 3u], r, w, li, tx, ty, th);
            }
        }
    }
}

/* Bake the cached static-light base grid (only rebuilt when static lights or terrain change). */
static void build_light_grid_base(MK_Renderer *r, const MK_World *w, uint32_t n_static, int max_slots) {
    uint32_t tiles = r->map_w * r->map_h;
    int use_res = (max_slots <= 4);
    memset(r->light_grid_base_px, 0, (size_t)tiles * 8u);
    memset(r->light_grid_base_sc, 0, (size_t)tiles * (size_t)max_slots * sizeof(float));
    if (use_res) memset(r->light_grid_base_res, 0, (size_t)tiles * 3u * sizeof(float));
    for (uint32_t li = 0u; li < n_static; ++li) {
        light_grid_insert_light(r, w, li, max_slots, r->light_grid_base_sc, r->light_grid_base_px,
                                r->light_grid_base_res, 0, 0u, NULL);
    }
    if (use_res) {
        for (uint32_t i = 0u; i < tiles; ++i) {
            float rr = r->light_grid_base_res[i * 3u + 0u] * 0.25f;
            float rg = r->light_grid_base_res[i * 3u + 1u] * 0.25f;
            float rb = r->light_grid_base_res[i * 3u + 2u] * 0.25f;
            uint8_t *dst = &r->light_grid_base_px[(tiles + i) * 4u];
            dst[0] = (uint8_t)(sqrtf(rr < 1.0f ? (rr > 0.0f ? rr : 0.0f) : 1.0f) * 255.0f + 0.5f);
            dst[1] = (uint8_t)(sqrtf(rg < 1.0f ? (rg > 0.0f ? rg : 0.0f) : 1.0f) * 255.0f + 0.5f);
            dst[2] = (uint8_t)(sqrtf(rb < 1.0f ? (rb > 0.0f ? rb : 0.0f) : 1.0f) * 255.0f + 0.5f);
            dst[3] = 0u;
        }
    }
}

/* Coalesced 16x16-tile terrain chunk culling against any column-major view-projection matrix
 * (works identically for perspective camera view_proj and orthographic shadow_vp). */
static void draw_terrain_chunks_vp(const MK_Renderer *r, const float vp[16],
                                   uint32_t *draws, uint32_t *drawn_tris) {
    float pl[6][4];
    uint32_t run_first = 0u, run_count = 0u;
    if (r->terrain_index_count == 0u) return;
    glBindVertexArray(r->terrain_vao);
    if (r->terrain_chunk_count <= 1u) {
        glDrawElements(GL_TRIANGLES, (GLsizei)r->terrain_index_count, GL_UNSIGNED_INT, NULL);
        (*draws)++;
        if (drawn_tris) *drawn_tris += r->terrain_index_count / 3u;
        return;
    }
    pl[0][0] = vp[3] + vp[0]; pl[0][1] = vp[7] + vp[4]; pl[0][2] = vp[11] + vp[8];  pl[0][3] = vp[15] + vp[12];
    pl[1][0] = vp[3] - vp[0]; pl[1][1] = vp[7] - vp[4]; pl[1][2] = vp[11] - vp[8];  pl[1][3] = vp[15] - vp[12];
    pl[2][0] = vp[3] + vp[1]; pl[2][1] = vp[7] + vp[5]; pl[2][2] = vp[11] + vp[9];  pl[2][3] = vp[15] + vp[13];
    pl[3][0] = vp[3] - vp[1]; pl[3][1] = vp[7] - vp[5]; pl[3][2] = vp[11] - vp[9];  pl[3][3] = vp[15] - vp[13];
    pl[4][0] = vp[3] + vp[2]; pl[4][1] = vp[7] + vp[6]; pl[4][2] = vp[11] + vp[10]; pl[4][3] = vp[15] + vp[14];
    pl[5][0] = vp[3] - vp[2]; pl[5][1] = vp[7] - vp[6]; pl[5][2] = vp[11] - vp[10]; pl[5][3] = vp[15] - vp[14];

    for (uint32_t c = 0u; c < r->terrain_chunk_count; ++c) {
        const TerrainChunk *ch = &r->terrain_chunks[c];
        int vis = 1;
        for (int p = 0; p < 6; ++p) {
            float px = (pl[p][0] >= 0.0f) ? ch->max_x : ch->min_x;
            float py = (pl[p][1] >= 0.0f) ? ch->max_y : ch->min_y;
            float pz = (pl[p][2] >= 0.0f) ? ch->max_z : ch->min_z;
            if (pl[p][0] * px + pl[p][1] * py + pl[p][2] * pz + pl[p][3] < 0.0f) {
                vis = 0;
                break;
            }
        }
        if (vis) {
            if (run_count == 0u) {
                run_first = ch->first_idx;
                run_count = ch->index_count;
            } else if (run_first + run_count == ch->first_idx) {
                run_count += ch->index_count;
            } else {
                glDrawElements(GL_TRIANGLES, (GLsizei)run_count, GL_UNSIGNED_INT,
                               (const void *)((size_t)run_first * sizeof(uint32_t)));
                (*draws)++;
                if (drawn_tris) *drawn_tris += run_count / 3u;
                run_first = ch->first_idx;
                run_count = ch->index_count;
            }
        }
    }
    if (run_count > 0u) {
        glDrawElements(GL_TRIANGLES, (GLsizei)run_count, GL_UNSIGNED_INT,
                       (const void *)((size_t)run_first * sizeof(uint32_t)));
        (*draws)++;
        if (drawn_tris) *drawn_tris += run_count / 3u;
    }
}

void mk_renderer_render(MK_Renderer *r, MK_World *w, int viewport_w, int viewport_h, MK_RenderStats *out_stats) {
    const float sun_dir[3] = { -0.58222f, -0.44168f, 0.68260f };
    float sim_time = (float)w->stats.tick_index * (1.0f / 60.0f);
    uint32_t draws = 0u, tex_uploads = 0u, marker_cnt = 0u, inst_n = w->instance_count;
    uint32_t drawn_terrain_tris = 0u;
    uint32_t total_inst;
    uint32_t light_n = w->light_count;
    int use_grid     = (r->active_path == MK_PATH_PLS_CLUSTERED && r->pls_ready && r->pls_cluster_prog);
    int use_pls      = (use_grid || (r->active_path == MK_PATH_PLS_DEFERRED && r->pls_ready));
    int use_mali_fpk = (!use_pls && r->active_path == MK_PATH_MALI_FPK && r->mali_terrain_prog && r->mali_inst_prog);
    int use_intel    = (!use_pls && !use_mali_fpk && r->active_path == MK_PATH_INTEL_UHD && r->intel_terrain_prog && r->intel_inst_prog);
    int use_amd_grid = (!use_pls && !use_mali_fpk && !use_intel && r->active_path == MK_PATH_FWD_CLUSTERED && r->amd_terrain_prog && r->amd_inst_prog);

    int pack_pre     = (use_mali_fpk || use_intel || use_amd_grid);
    int use_top4     = (pack_pre && (r->flags & MK_RF_TOP4_LIGHTS) &&
                        ((use_mali_fpk && r->mali_terrain_g4_prog && r->mali_inst_g4_prog) ||
                         (use_intel && r->intel_terrain_g4_prog && r->intel_inst_g4_prog) ||
                         (use_amd_grid && r->amd_terrain_g4_prog && r->amd_inst_g4_prog)));
    int shadows_requested = (r->flags & (MK_RF_SHADOWS | MK_RF_SHADOWS_HIGH)) != 0;
    int g4_sh_ready = (use_intel && use_top4 && r->intel_terrain_g4_sh_prog && r->intel_inst_g4_sh_prog) ||
                      (use_mali_fpk && use_top4 && r->mali_terrain_g4_sh_prog && r->mali_inst_g4_sh_prog);
    /* If the specialized G4+shadow variant is unavailable, fall back to the
     * complete G8+shadow path before the light-grid layout is built. */
    if (use_top4 && shadows_requested && (use_intel || use_mali_fpk) && !g4_sh_ready) use_top4 = 0;

    if (inst_n > r->max_instances) inst_n = r->max_instances;
    if (light_n > MK_MAX_LIGHTS)   light_n = MK_MAX_LIGHTS;

    /* Pack compact 2 KB dynamic point light arrays */
    if (pack_pre) {
        r->mali_lpos[0] = 0.0f; r->mali_lpos[1] = 0.0f; r->mali_lpos[2] = 0.0f; r->mali_lpos[3] = 0.0f;
        r->mali_lcol[0] = 0.0f; r->mali_lcol[1] = 0.0f; r->mali_lcol[2] = 0.0f; r->mali_lcol[3] = 0.0f;
        r->mali_lpack[0] = 0u; r->mali_lpack[1] = 0u; r->mali_lpack[2] = 0u; r->mali_lpack[3] = 0u;
    }
    for (uint32_t i = 0u; i < light_n; ++i) {
        const MK_Light *l = &w->lights[i];
        float flicker = 1.0f + 0.08f * sinf(sim_time * 7.0f + (float)i * 2.3f);
        float eff_int = l->intensity * flicker;
        r->light_pos_rad[i * 4u + 0u] = l->wx;
        r->light_pos_rad[i * 4u + 1u] = l->wy;
        r->light_pos_rad[i * 4u + 2u] = l->wz;
        r->light_pos_rad[i * 4u + 3u] = l->radius;
        r->light_col_int[i * 4u + 0u] = l->r;
        r->light_col_int[i * 4u + 1u] = l->g;
        r->light_col_int[i * 4u + 2u] = l->b;
        r->light_col_int[i * 4u + 3u] = eff_int;
        if (pack_pre) {
            uint32_t o = (i + 1u) * 4u;
            float inv_r  = (l->radius > 1e-4f) ? (1.0f / l->radius) : 0.0f;
            float inv_r2 = inv_r * inv_r;
            float cr = l->r * eff_int, cg = l->g * eff_int, cb = l->b * eff_int;
            r->mali_lpos[o + 0u] = l->wx;
            r->mali_lpos[o + 1u] = l->wy;
            r->mali_lpos[o + 2u] = l->wz;
            r->mali_lpos[o + 3u] = inv_r2;
            r->mali_lcol[o + 0u] = cr;
            r->mali_lcol[o + 1u] = cg;
            r->mali_lcol[o + 2u] = cb;
            r->mali_lcol[o + 3u] = 0.0f;
            r->mali_lpack[o + 0u] = pack_half2(l->wx, l->wy);
            r->mali_lpack[o + 1u] = pack_half2(l->wz, inv_r2);
            r->mali_lpack[o + 2u] = pack_half2(cr * inv_r, cg * inv_r);
            r->mali_lpack[o + 3u] = pack_half2(cb * inv_r, 0.0f);
        }
    }

    if (!r->terrain_vao || r->terrain_dirty || w->stats.dirty_tiles > 0u) {
        rebuild_terrain_mesh(r, w);
    }

    {
        uint32_t words = w->bitset_words;
        size_t wbytes = (size_t)words * sizeof(uint64_t);
        int fow_changed = (!r->fow_valid || words != r->fow_words ||
                           memcmp(w->visible_bits, r->fow_vis_prev, wbytes) != 0 ||
                           memcmp(w->explored_bits, r->fow_exp_prev, wbytes) != 0);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, r->fow_tex);
        if (fow_changed) {
            if (words == r->fow_words) {
                memcpy(r->fow_vis_prev, w->visible_bits, wbytes);
                memcpy(r->fow_exp_prev, w->explored_bits, wbytes);
            }
            for (uint32_t wi = 0u; wi < words; ++wi) {
                uint32_t base = wi * 64u;
                uint32_t n = w->map_tiles - base;
                if (n > 64u) n = 64u;
                uint64_t vb = w->visible_bits[wi];
                uint64_t eb = w->explored_bits[wi];
                uint8_t *dst = &r->fow_pixels[base];
                if ((vb | eb) == 0u) {
                    memset(dst, 0, n);
                } else if (vb == ~UINT64_C(0)) {
                    memset(dst, 255, n);
                } else if (vb == 0u && eb == ~UINT64_C(0)) {
                    memset(dst, 128, n);
                } else {
                    for (uint32_t b = 0u; b < n; ++b) {
                        dst[b] = (vb & 1u) ? 255u : ((eb & 1u) ? 128u : 0u);
                        vb >>= 1;
                        eb >>= 1;
                    }
                }
            }
            if (!r->fow_valid) {
                memcpy(r->fow_prev, r->fow_pixels, (size_t)w->map_tiles);
                r->fow_valid = 1;
                glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, (GLsizei)r->map_w, (GLsizei)r->map_h,
                                GL_RED, GL_UNSIGNED_BYTE, r->fow_pixels);
                tex_uploads++;
            } else {
                uint32_t min_y = r->map_h, max_y = 0u;
                for (uint32_t y = 0u; y < r->map_h; ++y) {
                    size_t off = (size_t)y * (size_t)r->map_w;
                    if (memcmp(&r->fow_pixels[off], &r->fow_prev[off], (size_t)r->map_w) != 0) {
                        if (y < min_y) min_y = y;
                        max_y = y;
                    }
                }
                if (min_y <= max_y) {
                    size_t off = (size_t)min_y * (size_t)r->map_w;
                    uint32_t rows = max_y - min_y + 1u;
                    memcpy(&r->fow_prev[off], &r->fow_pixels[off], (size_t)rows * (size_t)r->map_w);
                    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
                    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, (GLint)min_y, (GLsizei)r->map_w, (GLsizei)rows,
                                    GL_RED, GL_UNSIGNED_BYTE, &r->fow_pixels[off]);
                    tex_uploads++;
                }
            }
        }
    }

    if (use_grid || pack_pre) {
        int max_slots = use_top4 ? 4 : 8;
        uint32_t tiles = r->map_w * r->map_h;
        uint32_t static_n = w->static_light_count;
        GLsizei gh    = (GLsizei)(r->map_h * 2u);
        int base_dirty, dyn_dirty = 0;
        if (static_n > light_n) static_n = light_n;
        base_dirty = (!r->grid_base_valid || r->grid_base_top4 != use_top4 ||
                      r->grid_base_static_n != static_n || r->grid_base_rebuilds != r->terrain_rebuilds);
        if (light_n != r->grid_key_n) {
            if (light_n < r->grid_key_n) dyn_dirty = 1;
            if (static_n != r->grid_base_static_n) base_dirty = 1;
        }
        for (uint32_t i = 0u; i < light_n; ++i) {
            const MK_Light *l = &w->lights[i];
            float *k = &r->grid_key_lights[i * 5u];
            int changed = (i >= r->grid_key_n) || k[0] != l->wx || k[1] != l->wy ||
                          k[2] != l->wz || k[3] != l->radius || k[4] != l->intensity;
            if (changed) {
                if (i < static_n) base_dirty = 1;
                else dyn_dirty = 1;
                k[0] = l->wx; k[1] = l->wy; k[2] = l->wz; k[3] = l->radius; k[4] = l->intensity;
            }
        }
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, r->light_grid_tex);
        if (base_dirty) {
            for (uint32_t i = 0u; i < static_n; ++i) {
                const MK_Light *l = &w->lights[i];
                float *k = &r->grid_base_key_lights[i * 5u];
                k[0] = l->wx; k[1] = l->wy; k[2] = l->wz; k[3] = l->radius; k[4] = l->intensity;
            }
            build_light_grid_base(r, w, static_n, max_slots);
            memcpy(r->light_grid_sc, r->light_grid_base_sc, (size_t)tiles * (size_t)max_slots * sizeof(float));
            memcpy(r->light_grid_px, r->light_grid_base_px, (size_t)tiles * 8u);
            r->grid_base_valid    = 1;
            r->grid_base_top4     = use_top4;
            r->grid_base_static_n = static_n;
            r->grid_base_rebuilds = r->terrain_rebuilds;
            r->grid_valid         = 1;
            r->grid_prev_top4     = use_top4;
            r->grid_prev_y0       = -1;
            r->grid_prev_y1       = -1;
        }
        {
            int need_base_upload = 0;
            int submitted_dynamic = 0;
            if (light_n > static_n && (base_dirty || dyn_dirty)) {
                uint32_t stamp = ++r->grid_stamp;
                uint32_t ntouched = 0u;
                if (stamp == 0u) {
                    memset(r->grid_tile_stamp, 0, (size_t)tiles * sizeof(uint32_t));
                    stamp = ++r->grid_stamp;
                }
                for (uint32_t li = static_n; li < light_n; ++li) {
                    light_grid_insert_light(r, w, li, max_slots, r->light_grid_sc, r->light_grid_px,
                                            r->light_grid_res, 1, stamp, &ntouched);
                }
                if (ntouched > 0u) {
                    uint32_t k;
                    int32_t cur_y0 = (int32_t)r->map_h, cur_y1 = -1;
                    for (k = 0u; k < ntouched; ++k) {
                        uint32_t tidx = r->grid_touched[k];
                        int32_t ty = (int32_t)(tidx / r->map_w);
                        if (ty < cur_y0) cur_y0 = ty;
                        if (ty > cur_y1) cur_y1 = ty;
                        if (max_slots <= 4) {
                            float rr = r->light_grid_res[tidx * 3u + 0u] * 0.25f;
                            float rg = r->light_grid_res[tidx * 3u + 1u] * 0.25f;
                            float rb = r->light_grid_res[tidx * 3u + 2u] * 0.25f;
                            uint8_t *dst = &r->light_grid_px[(tiles + tidx) * 4u];
                            dst[0] = (uint8_t)(sqrtf(rr < 1.0f ? (rr > 0.0f ? rr : 0.0f) : 1.0f) * 255.0f + 0.5f);
                            dst[1] = (uint8_t)(sqrtf(rg < 1.0f ? (rg > 0.0f ? rg : 0.0f) : 1.0f) * 255.0f + 0.5f);
                            dst[2] = (uint8_t)(sqrtf(rb < 1.0f ? (rb > 0.0f ? rb : 0.0f) : 1.0f) * 255.0f + 0.5f);
                            dst[3] = 0u;
                        }
                    }
                    /* Upload merged (base + dynamic) grid BEFORE restoring working arrays.
                     * When base is clean, upload only the union of current and previous dynamic rows. */
                    if (base_dirty) {
                        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, (GLsizei)r->map_w, gh,
                                        GL_RGBA, GL_UNSIGNED_BYTE, r->light_grid_px);
                        tex_uploads++;
                    } else {
                        int32_t up_y0 = cur_y0, up_y1 = cur_y1;
                        if (r->grid_prev_y0 >= 0 && r->grid_prev_y1 >= r->grid_prev_y0) {
                            if (r->grid_prev_y0 < up_y0) up_y0 = r->grid_prev_y0;
                            if (r->grid_prev_y1 > up_y1) up_y1 = r->grid_prev_y1;
                        }
                        if (up_y0 < 0) up_y0 = 0;
                        if (up_y1 >= (int32_t)r->map_h) up_y1 = (int32_t)r->map_h - 1;
                        if (up_y0 <= up_y1) {
                            GLsizei rows = (GLsizei)(up_y1 - up_y0 + 1);
                            size_t row_off = (size_t)up_y0 * (size_t)r->map_w;
                            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, (GLint)up_y0, (GLsizei)r->map_w, rows,
                                            GL_RGBA, GL_UNSIGNED_BYTE, &r->light_grid_px[row_off * 4u]);
                            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, (GLint)(r->map_h + (uint32_t)up_y0),
                                            (GLsizei)r->map_w, rows, GL_RGBA, GL_UNSIGNED_BYTE,
                                            &r->light_grid_px[(tiles + row_off) * 4u]);
                            tex_uploads += 2u;
                        }
                    }
                    r->grid_prev_y0 = cur_y0;
                    r->grid_prev_y1 = cur_y1;
                    submitted_dynamic = 1;
                    r->grid_last_dynamic = 1;
                    /* Restore touched tiles so the working grid equals the static base between frames */
                    for (k = 0u; k < ntouched; ++k) {
                        uint32_t tidx = r->grid_touched[k];
                        memcpy(&r->light_grid_sc[tidx * (uint32_t)max_slots],
                               &r->light_grid_base_sc[tidx * (uint32_t)max_slots],
                               (size_t)max_slots * sizeof(float));
                        memcpy(&r->light_grid_px[tidx * 4u], &r->light_grid_base_px[tidx * 4u], 4u);
                        memcpy(&r->light_grid_px[(tiles + tidx) * 4u], &r->light_grid_base_px[(tiles + tidx) * 4u], 4u);
                    }
                } else {
                    r->grid_last_dynamic = 0;
                    need_base_upload = 1;
                }
            } else if (light_n <= static_n && r->grid_last_dynamic) {
                /* Dynamic lights vanished: restore previously dirtied rows from cached static base */
                r->grid_last_dynamic = 0;
                if (!base_dirty && r->grid_prev_y0 >= 0 && r->grid_prev_y1 >= r->grid_prev_y0 &&
                    r->grid_prev_y1 < (int32_t)r->map_h) {
                    GLsizei rows = (GLsizei)(r->grid_prev_y1 - r->grid_prev_y0 + 1);
                    size_t row_off = (size_t)r->grid_prev_y0 * (size_t)r->map_w;
                    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, (GLint)r->grid_prev_y0, (GLsizei)r->map_w, rows,
                                    GL_RGBA, GL_UNSIGNED_BYTE, &r->light_grid_px[row_off * 4u]);
                    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, (GLint)(r->map_h + (uint32_t)r->grid_prev_y0),
                                    (GLsizei)r->map_w, rows, GL_RGBA, GL_UNSIGNED_BYTE,
                                    &r->light_grid_px[(tiles + row_off) * 4u]);
                    tex_uploads += 2u;
                    r->grid_prev_y0 = -1;
                    r->grid_prev_y1 = -1;
                } else {
                    need_base_upload = 1;
                }
            } else if (base_dirty && !submitted_dynamic) {
                need_base_upload = 1;
                r->grid_last_dynamic = 0;
            }
            if (need_base_upload) {
                /* light_grid_px equals the static base at this point (invariant) */
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, (GLsizei)r->map_w, gh,
                                GL_RGBA, GL_UNSIGNED_BYTE, r->light_grid_px);
                tex_uploads++;
                r->grid_prev_y0 = -1;
                r->grid_prev_y1 = -1;
            }
        }
        r->grid_key_n        = light_n;
        r->grid_key_rebuilds = r->terrain_rebuilds;
        glActiveTexture(GL_TEXTURE0);
    }

    /* Bucket MK_Instance[] by mesh_id + optional cover shield markers */
    memset(r->mesh_counts, 0, sizeof(r->mesh_counts));
    for (uint32_t i = 0u; i < inst_n; ++i) {
        const MK_Instance *in = &w->instances[i];
        uint16_t mid = in->mesh_id < MK_MESH_COUNT ? in->mesh_id : MK_MESH_BOX;
        uint8_t fl = (uint8_t)(in->flags_team & 0xFFu);
        uint8_t tm = (uint8_t)(in->flags_team >> 8);
        r->mesh_counts[mid]++;
        if (!(r->flags & MK_RF_NO_COVER_MARKERS) &&
            tm != MK_TEAM_PROJECTILE && (fl & MK_ENT_IN_COVER) &&
            (inst_n + marker_cnt) < r->max_instances) {
            MK_Instance *m = &r->marker_inst[marker_cnt++];
            *m = *in;
            m->scale     = 1.0f;
            m->mesh_id   = MK_MESH_MARKER;
            m->yaw_u16   = (uint16_t)(((uint32_t)w->stats.tick_index * 512u) & 0xFFFFu);
            m->rgba_tint = (fl & MK_ENT_FULL_COVER) ? 0xFF70F555u : 0xFF44DCFFu;
        }
    }
    if (r->overlay_count > 0u) {
        for (uint32_t i = 0u; i < r->overlay_count && (inst_n + marker_cnt) < r->max_instances; ++i) {
            MK_Instance ov = r->overlay_inst[i];
            if (ov.mesh_id >= MK_MESH_COUNT) ov.mesh_id = MK_MESH_MARKER;
            r->marker_inst[marker_cnt++] = ov;
        }
    }
    for (uint32_t i = 0u; i < marker_cnt; ++i) {
        uint16_t mid = r->marker_inst[i].mesh_id;
        r->mesh_counts[mid < MK_MESH_COUNT ? mid : MK_MESH_MARKER]++;
    }
    {
        uint32_t off = 0u;
        for (uint32_t m = 0u; m < MK_MESH_COUNT; ++m) {
            r->mesh_offsets[m] = off;
            r->mesh_cursors[m] = off;
            off += r->mesh_counts[m];
        }
        total_inst = off;
    }
    for (uint32_t i = 0u; i < inst_n; ++i) {
        MK_Instance dst = w->instances[i];
        uint32_t eid = dst.entity_id;
        uint16_t mid = dst.mesh_id < MK_MESH_COUNT ? dst.mesh_id : MK_MESH_BOX;
        if (r->entity_tints && eid < r->entity_tint_count) {
            uint32_t tint = r->entity_tints[eid];
            if ((tint >> 24) != 0u) dst.rgba_tint = tint;
        }
        /* alpha byte carries the per-instance mesh_id for vertex-shader animation selection */
        dst.rgba_tint = (dst.rgba_tint & 0x00FFFFFFu) | ((uint32_t)mid << 24);
        /* entity_id slot in GPU upload scratch carries 32-bit packed biomechanical pose */
        if (w->anim && eid < w->entity_count && w->anim[eid].initialized >= 2u) {
            dst.entity_id = w->anim[eid].packed_ext;
        } else {
            dst.entity_id = MK_ANIM2_DEFAULT;
        }
        r->sorted_inst[r->mesh_cursors[mid]++] = dst;
    }
    for (uint32_t i = 0u; i < marker_cnt; ++i) {
        MK_Instance dst = r->marker_inst[i];
        uint16_t mid = dst.mesh_id < MK_MESH_COUNT ? dst.mesh_id : MK_MESH_MARKER;
        dst.rgba_tint = (dst.rgba_tint & 0x00FFFFFFu) | ((uint32_t)mid << 24);
        if (dst.entity_id == 0u || dst.entity_id == UINT32_MAX) {
            dst.entity_id = MK_ANIM2_DEFAULT;
        }
        r->sorted_inst[r->mesh_cursors[mid]++] = dst;
    }

    glViewport(0, 0, viewport_w, viewport_h);
    glDisable(GL_BLEND);

    if (use_pls) {
        /* --- Single-Pass On-Chip Tile-SRAM Deferred Monokernel (zero G-buffer DRAM!) --- */
        /* Khronos EXT_shader_pixel_local_storage: GL_SHADER_PIXEL_LOCAL_STORAGE_EXT = 0x8F64 */
        const GLenum GL_PLS_EXT = 0x8F64;
        glDisable(GL_DITHER);
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
        glClear(GL_DEPTH_BUFFER_BIT);
        glDepthMask(GL_FALSE);
        glDisable(GL_CULL_FACE);

        glEnable(GL_PLS_EXT);

        /* 1. Clear on-chip PLS tile memory */
        glUseProgram(r->pls_clear_prog);
        glBindVertexArray(r->empty_vao);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        draws++;

        /* 2. Geometry pass -> on-chip PLS only (hardware depth test keeps nearest) */
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
        glDepthFunc(GL_LESS);
        glEnable(GL_CULL_FACE);
        glCullFace(GL_BACK);

        if (r->terrain_index_count > 0u) {
            glUseProgram(r->pls_terrain_prog);
            glUniformMatrix4fv(r->pt_u.uViewProj, 1, GL_FALSE, w->cam.view_proj);
            glUniform2f(r->pt_u.uMapSize, (float)r->map_w, (float)r->map_h);
            glUniform1i(r->pt_u.uFoWTex, 0);
            draw_terrain_chunks_vp(r, w->cam.view_proj, &draws, &drawn_terrain_tris);
        }
        if (total_inst > 0u) {
            glUseProgram(r->pls_inst_prog);
            glUniformMatrix4fv(r->pi_u.uViewProj, 1, GL_FALSE, w->cam.view_proj);
            draw_instanced_buckets(r, total_inst, 1, &draws);
        }

        /* 3. Resolve pass -> reads PLS tile SRAM, evaluates lights ONCE per pixel! */
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        glDisable(GL_CULL_FACE);
        if (use_grid) {
            glUseProgram(r->pls_cluster_prog);
            glUniformMatrix4fv(r->pc_uInvVP, 1, GL_FALSE, w->cam.inv_view_proj);
            glUniform2f(r->pc_uInvRes, 1.0f / (float)viewport_w, 1.0f / (float)viewport_h);
            glUniform3fv(r->pc_uEye, 1, w->cam.eye);
            glUniform3fv(r->pc_uSunDir, 1, sun_dir);
            glUniform1f(r->pc_uTime, sim_time);
            glUniform2i(r->pc_uMapSize, (GLint)r->map_w, (GLint)r->map_h);
            glUniform1i(r->pc_uLightGridTex, 1);
            if (light_n > 0u) {
                glUniform4fv(r->pc_uLightPosRad, (GLsizei)light_n, r->light_pos_rad);
                glUniform4fv(r->pc_uLightColInt, (GLsizei)light_n, r->light_col_int);
            }
        } else {
            glUseProgram(r->pls_resolve_prog);
            glUniformMatrix4fv(r->pr_uInvVP, 1, GL_FALSE, w->cam.inv_view_proj);
            glUniform2f(r->pr_uInvRes, 1.0f / (float)viewport_w, 1.0f / (float)viewport_h);
            glUniform3fv(r->pr_uEye, 1, w->cam.eye);
            glUniform3fv(r->pr_uSunDir, 1, sun_dir);
            glUniform1f(r->pr_uTime, sim_time);
            glUniform1i(r->pr_uLightCount, (GLint)light_n);
            if (light_n > 0u) {
                glUniform4fv(r->pr_uLightPosRad, (GLsizei)light_n, r->light_pos_rad);
                glUniform4fv(r->pr_uLightColInt, (GLsizei)light_n, r->light_col_int);
            }
        }
        glBindVertexArray(r->empty_vao);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        draws++;

        glDisable(GL_PLS_EXT);
        glDepthMask(GL_TRUE);
    } else if (pack_pre) {
        /* --- Specialized Forward+ Clustered (Mali FPK FP16, Intel Xe-LP FP16, or AMD RDNA 2/3) --- */
        int use_shadows = (shadows_requested && r->shadow_ready &&
                           r->zonly_terrain_prog && r->zonly_inst_prog && (!use_top4 || g4_sh_ready) &&
                           (use_mali_fpk ? (use_top4 ? r->mali_terrain_g4_sh_prog : r->mali_terrain_sh_prog)
                            : (use_intel ? (use_top4 ? r->intel_terrain_g4_sh_prog : r->intel_terrain_sh_prog)
                                         : r->amd_terrain_sh_prog)));
        GLuint i_sh_prog = use_mali_fpk ? (use_top4 ? r->mali_inst_g4_sh_prog : r->mali_inst_sh_prog)
                         : (use_intel ? (use_top4 ? r->intel_inst_g4_sh_prog : r->intel_inst_sh_prog)
                                      : r->amd_inst_sh_prog);
        int use_inst_sh = (use_shadows && (r->flags & MK_RF_SHADOWS_INST) && i_sh_prog != 0u);
        int want_shadow_res = (r->flags & MK_RF_SHADOWS_HIGH) ? 1024 : 512;
        GLuint t_prog = use_mali_fpk ? (use_shadows ? (use_top4 ? r->mali_terrain_g4_sh_prog : r->mali_terrain_sh_prog)
                                                    : (use_top4 ? r->mali_terrain_g4_prog : r->mali_terrain_prog))
                      : (use_intel   ? (use_shadows ? (use_top4 ? r->intel_terrain_g4_sh_prog : r->intel_terrain_sh_prog)
                                                   : (use_top4 ? r->intel_terrain_g4_prog : r->intel_terrain_prog))
                                     : (use_top4 ? r->amd_terrain_g4_prog : (use_shadows ? r->amd_terrain_sh_prog : r->amd_terrain_prog)));
        GLuint i_prog = use_mali_fpk ? (use_inst_sh ? (use_top4 ? r->mali_inst_g4_sh_prog : r->mali_inst_sh_prog)
                                                    : (use_top4 ? r->mali_inst_g4_prog : r->mali_inst_prog))
                      : (use_intel   ? (use_inst_sh ? (use_top4 ? r->intel_inst_g4_sh_prog : r->intel_inst_sh_prog)
                                                   : (use_top4 ? r->intel_inst_g4_prog : r->intel_inst_prog))
                                     : (use_top4 ? r->amd_inst_g4_prog : (use_inst_sh ? r->amd_inst_sh_prog : r->amd_inst_prog)));
        const ProgUniforms *tu = use_mali_fpk ? (use_shadows ? (use_top4 ? &r->mt4_sh_u : &r->mt_sh_u)
                                                             : (use_top4 ? &r->mt4_u : &r->mt_u))
                               : (use_intel   ? (use_shadows ? (use_top4 ? &r->it4_sh_u : &r->it_sh_u)
                                                            : (use_top4 ? &r->it4_u : &r->it_u))
                                              : (use_top4 ? &r->at4_u : (use_shadows ? &r->at_sh_u : &r->at_u)));
        const ProgUniforms *iu = use_mali_fpk ? (use_inst_sh ? (use_top4 ? &r->mi4_sh_u : &r->mi_sh_u)
                                                             : (use_top4 ? &r->mi4_u : &r->mi_u))
                               : (use_intel   ? (use_inst_sh ? (use_top4 ? &r->ii4_sh_u : &r->ii_sh_u)
                                                            : (use_top4 ? &r->ii4_u : &r->ii_u))
                                              : (use_top4 ? &r->ai4_u : (use_inst_sh ? &r->ai_sh_u : &r->ai_u)));
        const float *lpos = r->mali_lpos;
        const float *lcol = r->mali_lcol;
        GLsizei      lcnt = (GLsizei)(light_n + 1u);
        int          use_zpre = ((r->flags & MK_RF_DEPTH_PREPASS) &&
                                 r->zonly_terrain_prog && r->zonly_inst_prog);
        int          inst_uploaded = 0;

        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
        glDepthFunc(GL_LESS);
        glEnable(GL_CULL_FACE);
        glCullFace(GL_BACK);

        int shadow_due = 1;
        if (use_shadows && (r->flags & (MK_RF_SHADOW_HALF_RATE | MK_RF_SHADOW_THIRD_RATE))) {
            uint32_t frame = r->shadow_frame_counter++;
            uint32_t interval = (r->flags & MK_RF_SHADOW_THIRD_RATE) ? 3u : 2u;
            shadow_due = (frame % interval) == 0u || !r->shadow_key_valid ||
                         w->stats.tick_index == 0u || r->shadow_terrain_rebuilds != r->terrain_rebuilds;
        }
        if (use_shadows && !shadow_due) {
            glActiveTexture(GL_TEXTURE2);
            glBindTexture(GL_TEXTURE_2D, r->shadow_tex);
            glActiveTexture(GL_TEXTURE0);
        }
        if (use_shadows && shadow_due) {
            float snapped_center[3];
            int32_t snap_ijk[3];
            uint64_t sh = UINT64_C(14695981039346656037);
            uint32_t caster_cnt = 0u;
            if (r->shadow_res != want_shadow_res) {
                r->shadow_res = want_shadow_res;
                glActiveTexture(GL_TEXTURE2);
                glBindTexture(GL_TEXTURE_2D, r->shadow_tex);
                glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT16, want_shadow_res, want_shadow_res, 0,
                             GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, NULL);
                glActiveTexture(GL_TEXTURE0);
                r->shadow_key_valid = 0;
            }
            snap_sun_shadow_center(w->cam.target, sun_dir, want_shadow_res, snapped_center, snap_ijk);
            sh ^= (uint64_t)(uint32_t)want_shadow_res; sh *= UINT64_C(1099511628211);
            sh ^= (uint64_t)(uint32_t)snap_ijk[0]; sh *= UINT64_C(1099511628211);
            sh ^= (uint64_t)(uint32_t)snap_ijk[1]; sh *= UINT64_C(1099511628211);
            sh ^= (uint64_t)(uint32_t)snap_ijk[2]; sh *= UINT64_C(1099511628211);
            sh ^= (uint64_t)r->terrain_rebuilds; sh *= UINT64_C(1099511628211);
            for (uint32_t m = 0u; m < MK_MESH_COUNT; ++m) {
                uint32_t base_i = r->mesh_offsets[m], cnt = r->mesh_counts[m];
                if (m == MK_MESH_MARKER || m == MK_MESH_PROJECTILE ||
                    m == MK_MESH_DISC || m == MK_MESH_RING || m == MK_MESH_SPHERE || cnt == 0u) continue;
                caster_cnt += cnt;
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const MK_Instance *in = &r->sorted_inst[base_i + k];
                    uint32_t qx = (uint32_t)(int32_t)(in->wx * 16.0f);
                    uint32_t qy = (uint32_t)(int32_t)(in->wy * 16.0f);
                    uint32_t qz = (uint32_t)(int32_t)(in->wz * 16.0f);
                    sh ^= (uint64_t)qx; sh *= UINT64_C(1099511628211);
                    sh ^= (uint64_t)qy; sh *= UINT64_C(1099511628211);
                    sh ^= (uint64_t)qz; sh *= UINT64_C(1099511628211);
                    sh ^= (uint64_t)(in->yaw_u16 >> 4); sh *= UINT64_C(1099511628211);
                    /* Subtle idle breathing (amp6 <= 8, act == 0) should not invalidate the cached shadow map every frame */
                    if ((((in->height_q8 >> 8) & 63u) > 8u) || ((in->height_q8 >> 14) != 0u)) {
                        sh ^= (uint64_t)(in->height_q8 >> 2); sh *= UINT64_C(1099511628211);
                    }
                    if (in->entity_id != MK_ANIM2_DEFAULT) {
                        /* Quantize twist/travel/action progress, include full clip+stride byte;
                         * ignore slow idle gaze/twist and macro weight-shift so idle scenes stay cached. */
                        uint32_t clip_id = (in->entity_id >> 16) & 15u;
                        uint32_t mask = (clip_id <= 1u || clip_id == 8u) ? 0x00FF0000u : 0xF8FFF8F8u;
                        uint32_t ext_q = in->entity_id & mask;
                        sh ^= (uint64_t)ext_q; sh *= UINT64_C(1099511628211);
                    }
                }
            }
            if (!r->shadow_key_valid || r->shadow_key_hash != sh) {
                GLint prev_fbo = 0;
                build_sun_shadow_matrices(snapped_center, sun_dir, r->shadow_vp, r->shadow_bias_vp);
                glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prev_fbo);
                glBindFramebuffer(GL_FRAMEBUFFER, r->shadow_fbo);
                glViewport(0, 0, want_shadow_res, want_shadow_res);
                glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
                glEnable(GL_POLYGON_OFFSET_FILL);
                glPolygonOffset(1.5f, 2.0f);
                glClear(GL_DEPTH_BUFFER_BIT);
                if (r->terrain_index_count > 0u) {
                    glUseProgram(r->zonly_terrain_prog);
                    glUniformMatrix4fv(r->zt_uViewProj, 1, GL_FALSE, r->shadow_vp);
                    draw_terrain_chunks_vp(r, r->shadow_vp, &draws, NULL);
                }
                if (caster_cnt > 0u) {
                    const uint32_t shadow_exclude = (1u << MK_MESH_MARKER) | (1u << MK_MESH_PROJECTILE) |
                                                    (1u << MK_MESH_DISC) | (1u << MK_MESH_RING) |
                                                    (1u << MK_MESH_SPHERE);
                    glUseProgram(r->zonly_inst_prog);
                    glUniformMatrix4fv(r->zi_uViewProj, 1, GL_FALSE, r->shadow_vp);
                    draw_instanced_buckets_masked(r, total_inst, 1, shadow_exclude, &draws);
                    inst_uploaded = 1;
                }
                glDisable(GL_POLYGON_OFFSET_FILL);
                glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
                glViewport(0, 0, viewport_w, viewport_h);
                r->shadow_key_hash  = sh;
                r->shadow_key_valid = 1;
                r->shadow_terrain_rebuilds = r->terrain_rebuilds;
            }
            glActiveTexture(GL_TEXTURE2);
            glBindTexture(GL_TEXTURE_2D, r->shadow_tex);
            glActiveTexture(GL_TEXTURE0);
        }

        glClearColor(0.055f, 0.068f, 0.095f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        if (use_zpre) {
            glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
            if (total_inst > 0u) {
                glUseProgram(r->zonly_inst_prog);
                glUniformMatrix4fv(r->zi_uViewProj, 1, GL_FALSE, w->cam.view_proj);
                draw_instanced_buckets(r, total_inst, !inst_uploaded, &draws);
                inst_uploaded = 1;
            }
            if (r->terrain_index_count > 0u) {
                glUseProgram(r->zonly_terrain_prog);
                glUniformMatrix4fv(r->zt_uViewProj, 1, GL_FALSE, w->cam.view_proj);
                draw_terrain_chunks_vp(r, w->cam.view_proj, &draws, NULL);
            }
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            glDepthMask(GL_FALSE);
            glDepthFunc(GL_LEQUAL);
        }

        if (total_inst > 0u) {
            glUseProgram(i_prog);
            glUniformMatrix4fv(iu->uViewProj, 1, GL_FALSE, w->cam.view_proj);
            glUniform2i(iu->uMapSizeI, (GLint)r->map_w, (GLint)r->map_h);
            glUniform3fv(iu->uEye, 1, w->cam.eye);
            glUniform3fv(iu->uSunDir, 1, sun_dir);
            glUniform1f(iu->uTime, sim_time);
            glUniform1i(iu->uLightGridTex, 1);
            if (use_inst_sh && iu->uShadowBiasVP >= 0 && iu->uShadowMap >= 0) {
                glUniformMatrix4fv(iu->uShadowBiasVP, 1, GL_FALSE, r->shadow_bias_vp);
                glUniform1i(iu->uShadowMap, 2);
            }
            if (iu->uLights >= 0) {
                glUniform4uiv(iu->uLights, lcnt, r->mali_lpack);
            } else if (lcnt > 0 && iu->uLightPosRad >= 0) {
                glUniform4fv(iu->uLightPosRad, lcnt, lpos);
                glUniform4fv(iu->uLightColInt, lcnt, lcol);
            }
            draw_instanced_buckets(r, total_inst, !inst_uploaded, &draws);
        }
        if (r->terrain_index_count > 0u) {
            glActiveTexture(GL_TEXTURE3);
            glBindTexture(GL_TEXTURE_2D, r->detail_tex);
            glActiveTexture(GL_TEXTURE0);
            glUseProgram(t_prog);
            glUniformMatrix4fv(tu->uViewProj, 1, GL_FALSE, w->cam.view_proj);
            glUniform2f(tu->uMapSize, (float)r->map_w, (float)r->map_h);
            glUniform2i(tu->uMapSizeI, (GLint)r->map_w, (GLint)r->map_h);
            glUniform3fv(tu->uEye, 1, w->cam.eye);
            glUniform3fv(tu->uSunDir, 1, sun_dir);
            if (tu->uTime >= 0) glUniform1f(tu->uTime, sim_time);
            glUniform1i(tu->uFoWTex, 0);
            glUniform1i(tu->uLightGridTex, 1);
            if (tu->uDetailTex >= 0) glUniform1i(tu->uDetailTex, 3);
            if (use_shadows && tu->uShadowBiasVP >= 0 && tu->uShadowMap >= 0) {
                glUniformMatrix4fv(tu->uShadowBiasVP, 1, GL_FALSE, r->shadow_bias_vp);
                glUniform1i(tu->uShadowMap, 2);
            }
            if (tu->uLights >= 0) {
                glUniform4uiv(tu->uLights, lcnt, r->mali_lpack);
            } else if (lcnt > 0 && tu->uLightPosRad >= 0) {
                glUniform4fv(tu->uLightPosRad, lcnt, lpos);
                glUniform4fv(tu->uLightColInt, lcnt, lcol);
            }
            draw_terrain_chunks_vp(r, w->cam.view_proj, &draws, &drawn_terrain_tris);
        }
        if (use_zpre) {
            glDepthMask(GL_TRUE);
            glDepthFunc(GL_LESS);
        }
    } else {
        /* --- Single-Pass Forward Multi-Light Fallback (zero G-buffer DRAM!) --- */
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
        glDepthFunc(GL_LESS);
        glEnable(GL_CULL_FACE);
        glCullFace(GL_BACK);
        glClearColor(0.055f, 0.068f, 0.095f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        if (r->terrain_index_count > 0u) {
            glActiveTexture(GL_TEXTURE3);
            glBindTexture(GL_TEXTURE_2D, r->detail_tex);
            glActiveTexture(GL_TEXTURE0);
            glUseProgram(r->fwd_terrain_prog);
            glUniformMatrix4fv(r->ft_u.uViewProj, 1, GL_FALSE, w->cam.view_proj);
            glUniform2f(r->ft_u.uMapSize, (float)r->map_w, (float)r->map_h);
            glUniform3fv(r->ft_u.uEye, 1, w->cam.eye);
            glUniform3fv(r->ft_u.uSunDir, 1, sun_dir);
            if (r->ft_u.uTime >= 0) glUniform1f(r->ft_u.uTime, sim_time);
            glUniform1i(r->ft_u.uFoWTex, 0);
            if (r->ft_u.uDetailTex >= 0) glUniform1i(r->ft_u.uDetailTex, 3);
            glUniform1i(r->ft_u.uLightCount, (GLint)light_n);
            if (light_n > 0u) {
                glUniform4fv(r->ft_u.uLightPosRad, (GLsizei)light_n, r->light_pos_rad);
                glUniform4fv(r->ft_u.uLightColInt, (GLsizei)light_n, r->light_col_int);
            }
            draw_terrain_chunks_vp(r, w->cam.view_proj, &draws, &drawn_terrain_tris);
        }
        if (total_inst > 0u) {
            glUseProgram(r->fwd_inst_prog);
            glUniformMatrix4fv(r->fi_u.uViewProj, 1, GL_FALSE, w->cam.view_proj);
            glUniform3fv(r->fi_u.uEye, 1, w->cam.eye);
            glUniform3fv(r->fi_u.uSunDir, 1, sun_dir);
            glUniform1f(r->fi_u.uTime, sim_time);
            glUniform1i(r->fi_u.uLightCount, (GLint)light_n);
            if (light_n > 0u) {
                glUniform4fv(r->fi_u.uLightPosRad, (GLsizei)light_n, r->light_pos_rad);
                glUniform4fv(r->fi_u.uLightColInt, (GLsizei)light_n, r->light_col_int);
            }
            draw_instanced_buckets(r, total_inst, 1, &draws);
        }
    }

    if (total_inst > 0u) {
        draw_contact_shadows(r, w, &draws);
    }

    glBindVertexArray(0);

    if (out_stats) {
        out_stats->draw_calls       = draws;
        out_stats->terrain_rebuilds = r->terrain_rebuilds;
        out_stats->terrain_tris     = drawn_terrain_tris;
        out_stats->instances_drawn  = inst_n;
        out_stats->marker_instances = marker_cnt;
        out_stats->lights_used      = light_n;
        out_stats->tex_uploads      = tex_uploads;
        out_stats->active_path      = use_grid ? MK_PATH_PLS_CLUSTERED
                                    : (use_pls ? MK_PATH_PLS_DEFERRED
                                    : (use_mali_fpk ? MK_PATH_MALI_FPK
                                    : (use_intel ? MK_PATH_INTEL_UHD
                                    : (use_amd_grid ? MK_PATH_FWD_CLUSTERED : MK_PATH_FORWARD))));
    }
}

int mk_renderer_read_ppm(int viewport_w, int viewport_h, const char *path) {
    size_t row = (size_t)viewport_w * 3u;
    uint8_t *rgba = (uint8_t *)malloc((size_t)viewport_w * (size_t)viewport_h * 4u);
    uint8_t *rgb  = (uint8_t *)malloc(row * (size_t)viewport_h);
    FILE *fp;
    if (!rgba || !rgb) { free(rgba); free(rgb); return 0; }

    glFinish();
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, viewport_w, viewport_h, GL_RGBA, GL_UNSIGNED_BYTE, rgba);

    for (int y = 0; y < viewport_h; ++y) {
        int sy = viewport_h - 1 - y;
        const uint8_t *src = rgba + (size_t)sy * (size_t)viewport_w * 4u;
        uint8_t *dst = rgb + (size_t)y * row;
        for (int x = 0; x < viewport_w; ++x) {
            dst[x * 3 + 0] = src[x * 4 + 0];
            dst[x * 3 + 1] = src[x * 4 + 1];
            dst[x * 3 + 2] = src[x * 4 + 2];
        }
    }

    fp = fopen(path, "wb");
    if (!fp) { free(rgba); free(rgb); return 0; }
    fprintf(fp, "P6\n%d %d\n255\n", viewport_w, viewport_h);
    fwrite(rgb, 1u, row * (size_t)viewport_h, fp);
    fclose(fp);
    free(rgba);
    free(rgb);
    return 1;
}
