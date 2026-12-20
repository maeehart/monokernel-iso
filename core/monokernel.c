#include "monokernel.h"

#include <math.h>
#include <string.h>

/* ---- Alignment & arena bump helpers (zero heap allocation) ---- */
static size_t align_up(size_t v, size_t align) {
    size_t rem = v % align;
    return rem == 0u ? v : v + (align - rem);
}

static void *arena_alloc(uint8_t *base, size_t cap, size_t *used, size_t bytes, size_t align) {
    size_t off = align_up(*used, align);
    if (bytes > cap || off > cap - bytes) {
        return NULL;
    }
    *used = off + bytes;
    return base + off;
}

static uint32_t popcnt64(uint64_t x) {
    x -= (x >> 1) & UINT64_C(0x5555555555555555);
    x = (x & UINT64_C(0x3333333333333333)) + ((x >> 2) & UINT64_C(0x3333333333333333));
    x = (x + (x >> 4)) & UINT64_C(0x0f0f0f0f0f0f0f0f);
    return (uint32_t)((x * UINT64_C(0x0101010101010101)) >> 56);
}

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static int32_t clampi(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static float wrap_angle(float a) {
    const float two_pi = 2.0f * MK_PI_F;
    a = fmodf(a, two_pi);
    if (a < 0.0f) a += two_pi;
    return a;
}

static uint16_t pack_yaw_u16(float rad) {
    float norm = wrap_angle(rad) / (2.0f * MK_PI_F);
    int32_t q = (int32_t)(norm * 65536.0f);
    return (uint16_t)(q & 0xFFFF);
}

/* ---- Minimal 3D vector & column-major 4x4 matrix math ---- */
static void v3_sub(const float a[3], const float b[3], float o[3]) {
    o[0] = a[0] - b[0]; o[1] = a[1] - b[1]; o[2] = a[2] - b[2];
}
static float v3_dot(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
static void v3_cross(const float a[3], const float b[3], float o[3]) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}
static void v3_norm(float v[3]) {
    float l2 = v3_dot(v, v);
    if (l2 > 1e-12f) {
        float inv = 1.0f / sqrtf(l2);
        v[0] *= inv; v[1] *= inv; v[2] *= inv;
    }
}

static void mat4_mul(const float a[16], const float b[16], float o[16]) {
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            o[col * 4 + row] =
                a[0 * 4 + row] * b[col * 4 + 0] +
                a[1 * 4 + row] * b[col * 4 + 1] +
                a[2 * 4 + row] * b[col * 4 + 2] +
                a[3 * 4 + row] * b[col * 4 + 3];
        }
    }
}

static int mat4_invert(const float m[16], float out[16]) {
    float inv[16];
    float det;
    inv[0]  =  m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
    inv[4]  = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
    inv[8]  =  m[4]*m[9]*m[15]  - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
    inv[12] = -m[4]*m[9]*m[14]  + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
    inv[1]  = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
    inv[5]  =  m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
    inv[9]  = -m[0]*m[9]*m[15]  + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
    inv[13] =  m[0]*m[9]*m[14]  - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
    inv[2]  =  m[1]*m[6]*m[15]  - m[1]*m[7]*m[14]  - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7]  - m[13]*m[3]*m[6];
    inv[6]  = -m[0]*m[6]*m[15]  + m[0]*m[7]*m[14]  + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7]  + m[12]*m[3]*m[6];
    inv[10] =  m[0]*m[5]*m[15]  - m[0]*m[7]*m[13]  - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7]  - m[12]*m[3]*m[5];
    inv[14] = -m[0]*m[5]*m[14]  + m[0]*m[6]*m[13]  + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6]  + m[12]*m[2]*m[5];
    inv[3]  = -m[1]*m[6]*m[11]  + m[1]*m[7]*m[10]  + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7]   + m[9]*m[3]*m[6];
    inv[7]  =  m[0]*m[6]*m[11]  - m[0]*m[7]*m[10]  - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7]   - m[8]*m[3]*m[6];
    inv[11] = -m[0]*m[5]*m[11]  + m[0]*m[7]*m[9]   + m[4]*m[1]*m[11] - m[4]*m[3]*m[9]  - m[8]*m[1]*m[7]   + m[8]*m[3]*m[5];
    inv[15] =  m[0]*m[5]*m[10]  - m[0]*m[6]*m[9]   - m[4]*m[1]*m[10] + m[4]*m[2]*m[9]  + m[8]*m[1]*m[6]   - m[8]*m[2]*m[5];

    det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
    if (fabsf(det) < 1e-12f) {
        return 0;
    }
    det = 1.0f / det;
    for (int i = 0; i < 16; ++i) {
        out[i] = inv[i] * det;
    }
    return 1;
}

static void extract_plane(float out[4], float a, float b, float c, float d) {
    float len = sqrtf(a * a + b * b + c * c);
    float inv = (len > 1e-8f) ? (1.0f / len) : 1.0f;
    out[0] = a * inv;
    out[1] = b * inv;
    out[2] = c * inv;
    out[3] = d * inv;
}

/* ---- 3D Orbit Camera ---- */
void mk_cam_init_default(MK_Camera3D *c, float tx, float ty, float tz, float aspect) {
    memset(c, 0, sizeof(*c));
    c->target[0]       = tx;
    c->target[1]       = ty;
    c->target[2]       = tz;
    c->yaw             = 0.78539816f; /* 45 deg classic isometric orbit */
    c->pitch           = 0.80f;       /* ~46 deg Wasteland 3 tilt */
    c->distance        = 22.0f;
    c->fov_y_rad       = 0.72f;       /* ~41 deg crisp tactical perspective */
    c->aspect          = aspect > 0.1f ? aspect : (16.0f / 9.0f);
    c->near_z          = 0.5f;
    c->far_z           = 160.0f;
    c->cull_radius_pad = 1.5f;
    mk_cam_update(c);
}

void mk_cam_update(MK_Camera3D *c) {
    float world_up[3] = { 0.0f, 0.0f, 1.0f };
    float cp = cosf(c->pitch);
    float sp = sinf(c->pitch);
    float cy = cosf(c->yaw);
    float sy = sinf(c->yaw);
    float f = 1.0f / tanf(c->fov_y_rad * 0.5f);
    float nf = 1.0f / (c->near_z - c->far_z);
    const float *m;

    /* Orbit eye around target (Z-up) */
    c->eye[0] = c->target[0] + c->distance * cp * cy;
    c->eye[1] = c->target[1] + c->distance * cp * sy;
    c->eye[2] = c->target[2] + c->distance * sp;

    v3_sub(c->target, c->eye, c->forward);
    v3_norm(c->forward);
    v3_cross(c->forward, world_up, c->right);
    v3_norm(c->right);
    v3_cross(c->right, c->forward, c->up);
    v3_norm(c->up);

    /* Column-major lookAt view matrix */
    c->view[0]  = c->right[0];
    c->view[4]  = c->right[1];
    c->view[8]  = c->right[2];
    c->view[12] = -v3_dot(c->right, c->eye);

    c->view[1]  = c->up[0];
    c->view[5]  = c->up[1];
    c->view[9]  = c->up[2];
    c->view[13] = -v3_dot(c->up, c->eye);

    c->view[2]  = -c->forward[0];
    c->view[6]  = -c->forward[1];
    c->view[10] = -c->forward[2];
    c->view[14] = v3_dot(c->forward, c->eye);

    c->view[3]  = 0.0f;
    c->view[7]  = 0.0f;
    c->view[11] = 0.0f;
    c->view[15] = 1.0f;

    /* Column-major perspective projection (OpenGL NDC z in [-1, 1]) */
    memset(c->proj, 0, sizeof(c->proj));
    c->proj[0]  = f / c->aspect;
    c->proj[5]  = f;
    c->proj[10] = (c->far_z + c->near_z) * nf;
    c->proj[11] = -1.0f;
    c->proj[14] = (2.0f * c->far_z * c->near_z) * nf;

    mat4_mul(c->proj, c->view, c->view_proj);
    mat4_invert(c->view_proj, c->inv_view_proj);

    /* Gribb-Hartmann frustum planes from rows of column-major view_proj */
    m = c->view_proj;
    extract_plane(c->frustum[0], m[3] + m[0],  m[7] + m[4],  m[11] + m[8],  m[15] + m[12]); /* Left */
    extract_plane(c->frustum[1], m[3] - m[0],  m[7] - m[4],  m[11] - m[8],  m[15] - m[12]); /* Right */
    extract_plane(c->frustum[2], m[3] + m[1],  m[7] + m[5],  m[11] + m[9],  m[15] + m[13]); /* Bottom */
    extract_plane(c->frustum[3], m[3] - m[1],  m[7] - m[5],  m[11] - m[9],  m[15] - m[13]); /* Top */
    extract_plane(c->frustum[4], m[3] + m[2],  m[7] + m[6],  m[11] + m[10], m[15] + m[14]); /* Near */
    extract_plane(c->frustum[5], m[3] - m[2],  m[7] - m[6],  m[11] - m[10], m[15] - m[14]); /* Far */
}

void mk_cam_orbit(MK_Camera3D *c, float delta_yaw, float delta_pitch) {
    c->yaw   = wrap_angle(c->yaw + delta_yaw);
    c->pitch = clampf(c->pitch + delta_pitch, 0.28f, 1.48f);
    mk_cam_update(c);
}

void mk_cam_zoom(MK_Camera3D *c, float factor) {
    c->distance = clampf(c->distance * factor, 6.0f, 65.0f);
    mk_cam_update(c);
}

void mk_cam_pan_local(MK_Camera3D *c, float right_delta, float forward_delta, float map_w, float map_h) {
    /* Flatten forward/right onto ground XY plane so panning matches screen orientation at any yaw */
    float fx = c->forward[0];
    float fy = c->forward[1];
    float fl = sqrtf(fx * fx + fy * fy);
    if (fl > 1e-5f) { fx /= fl; fy /= fl; }
    else            { fx = -1.0f; fy = 0.0f; }

    c->target[0] = clampf(c->target[0] + c->right[0] * right_delta + fx * forward_delta, 1.0f, map_w - 1.0f);
    c->target[1] = clampf(c->target[1] + c->right[1] * right_delta + fy * forward_delta, 1.0f, map_h - 1.0f);
    mk_cam_update(c);
}

static void unproject_ndc(const float inv_vp[16], float x, float y, float z, float out[3]) {
    float rx = inv_vp[0]*x + inv_vp[4]*y + inv_vp[8]*z  + inv_vp[12];
    float ry = inv_vp[1]*x + inv_vp[5]*y + inv_vp[9]*z  + inv_vp[13];
    float rz = inv_vp[2]*x + inv_vp[6]*y + inv_vp[10]*z + inv_vp[14];
    float rw = inv_vp[3]*x + inv_vp[7]*y + inv_vp[11]*z + inv_vp[15];
    float inv_w = (fabsf(rw) > 1e-8f) ? (1.0f / rw) : 1.0f;
    out[0] = rx * inv_w;
    out[1] = ry * inv_w;
    out[2] = rz * inv_w;
}

int mk_cam_pick_ground(const MK_Camera3D *c, float ndc_x, float ndc_y, float plane_z, float out_xyz[3]) {
    float p0[3], p1[3], dir[3], t;
    unproject_ndc(c->inv_view_proj, ndc_x, ndc_y, -1.0f, p0);
    unproject_ndc(c->inv_view_proj, ndc_x, ndc_y,  1.0f, p1);
    v3_sub(p1, p0, dir);
    if (fabsf(dir[2]) < 1e-6f) {
        return 0;
    }
    t = (plane_z - p0[2]) / dir[2];
    if (t < 0.0f) {
        return 0;
    }
    out_xyz[0] = p0[0] + dir[0] * t;
    out_xyz[1] = p0[1] + dir[1] * t;
    out_xyz[2] = plane_z;
    return 1;
}

int mk_frustum_sphere_visible(const MK_Camera3D *c, float wx, float wy, float wz, float radius) {
    for (int i = 0; i < 6; ++i) {
        const float *p = c->frustum[i];
        float d = p[0] * wx + p[1] * wy + p[2] * wz + p[3];
        if (d < -radius) {
            return 0;
        }
    }
    return 1;
}

/* ---- Helpers ---- */
static uint32_t world_to_cell(const MK_Config *cfg, float wx, float wy) {
    float inv = 1.0f / cfg->cell_size;
    int32_t cx = clampi((int32_t)(wx * inv), 0, (int32_t)cfg->grid_w - 1);
    int32_t cy = clampi((int32_t)(wy * inv), 0, (int32_t)cfg->grid_h - 1);
    return (uint32_t)cy * cfg->grid_w + (uint32_t)cx;
}

static uint32_t default_tint(uint8_t team, uint8_t flags) {
    if (team == MK_TEAM_SQUAD) {
        return (flags & MK_ENT_FULL_COVER) ? 0xFF88F555u : ((flags & MK_ENT_IN_COVER) ? 0xFFE8E244u : 0xFFFFC838u);
    }
    if (team == MK_TEAM_ENEMY) {
        return (flags & MK_ENT_IN_COVER) ? 0xFF5560FFu : 0xFF3E45EBu;
    }
    if (team == MK_TEAM_PROJECTILE) {
        return 0xFF70EEFFu;
    }
    return 0xFFB0A8A0u;
}

/* ---- Arena sizing ---- */
static size_t calc_layout(const MK_Config *cfg, int include_aos_bench) {
    size_t max_e = (size_t)cfg->max_entities;
    size_t tiles = (size_t)cfg->map_w * (size_t)cfg->map_h;
    size_t words = (tiles + 63u) / 64u;
    size_t cells = (size_t)cfg->grid_w * (size_t)cfg->grid_h;
    size_t off   = 0u;

    /* Hot 3D SoA arrays */
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(float);    /* px */
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(float);    /* py */
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(float);    /* pz */
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(float);    /* vx */
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(float);    /* vy */
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(float);    /* vz */
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(float);    /* yaw */
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(float);    /* radius */
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(float);    /* hp */
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(float);    /* cooldown */
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(uint8_t);  /* team */
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(uint8_t);  /* flags */
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(uint16_t); /* mesh_id */
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(uint32_t); /* ent_cell */

    /* Cold array */
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(MK_UnitCold);

    /* Terrain map, heights & bitsets */
    off = align_up(off, MK_CACHE_LINE) + tiles * sizeof(uint8_t);
    off = align_up(off, MK_CACHE_LINE) + tiles * sizeof(float);
    off = align_up(off, MK_CACHE_LINE) + words * sizeof(uint64_t);
    off = align_up(off, MK_CACHE_LINE) + words * sizeof(uint64_t);
    off = align_up(off, MK_CACHE_LINE) + words * sizeof(uint64_t);

    /* Counting-sort CSR spatial grid */
    off = align_up(off, MK_CACHE_LINE) + cells * sizeof(uint32_t);
    off = align_up(off, MK_CACHE_LINE) + (cells + 1u) * sizeof(uint32_t);
    off = align_up(off, MK_CACHE_LINE) + cells * sizeof(uint32_t);
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(uint32_t);

    /* GPU instances & events */
    off = align_up(off, MK_CACHE_LINE) + (size_t)cfg->max_instances * sizeof(MK_Instance);
    off = align_up(off, MK_CACHE_LINE) + (size_t)MK_MAX_EVENTS * sizeof(MK_Event);

    if (include_aos_bench) {
        off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(MK_EntityAoS);
        off = align_up(off, MK_CACHE_LINE) + cells * sizeof(uint32_t);
    }
    return align_up(off, MK_CACHE_LINE);
}

size_t mk_required_bytes(const MK_Config *cfg, int include_aos_bench) {
    if (!cfg || cfg->max_entities == 0u || cfg->map_w == 0u || cfg->map_h == 0u ||
        cfg->grid_w == 0u || cfg->grid_h == 0u || cfg->cell_size <= 0.0f) {
        return 0u;
    }
    return calc_layout(cfg, include_aos_bench) + MK_CACHE_LINE;
}

int mk_world_init(MK_World *w, const MK_Config *cfg, void *backing, size_t backing_bytes, int include_aos_bench) {
    size_t needed;
    uintptr_t raw, aligned;
    size_t pad, cap, used = 0u;
    uint8_t *base;
    uint32_t tiles, words, cells;
    size_t max_e;

    if (!w || !cfg || !backing) return 0;
    needed = mk_required_bytes(cfg, include_aos_bench);
    if (needed == 0u || backing_bytes < needed) return 0;

    memset(w, 0, sizeof(*w));
    w->cfg = *cfg;

    raw     = (uintptr_t)backing;
    aligned = align_up((size_t)raw, MK_CACHE_LINE);
    pad     = (size_t)(aligned - raw);
    base    = (uint8_t *)backing + pad;
    cap     = backing_bytes - pad;
    memset(base, 0, cap);

    tiles = cfg->map_w * cfg->map_h;
    words = (tiles + 63u) / 64u;
    cells = cfg->grid_w * cfg->grid_h;
    max_e = (size_t)cfg->max_entities;

    w->arena_base   = backing;
    w->arena_size   = backing_bytes;
    w->map_tiles    = tiles;
    w->bitset_words = words;
    w->grid_cells   = cells;

#define SLICE(ptr, count, type) \
    do { \
        (ptr) = (type *)arena_alloc(base, cap, &used, (size_t)(count) * sizeof(type), MK_CACHE_LINE); \
        if (!(ptr)) return 0; \
    } while (0)

    SLICE(w->px,       max_e, float);
    SLICE(w->py,       max_e, float);
    SLICE(w->pz,       max_e, float);
    SLICE(w->vx,       max_e, float);
    SLICE(w->vy,       max_e, float);
    SLICE(w->vz,       max_e, float);
    SLICE(w->yaw,      max_e, float);
    SLICE(w->radius,   max_e, float);
    SLICE(w->hp,       max_e, float);
    SLICE(w->cooldown, max_e, float);
    SLICE(w->team,     max_e, uint8_t);
    SLICE(w->flags,    max_e, uint8_t);
    SLICE(w->mesh_id,  max_e, uint16_t);
    SLICE(w->ent_cell, max_e, uint32_t);

    SLICE(w->cold, max_e, MK_UnitCold);

    SLICE(w->tiles,            tiles, uint8_t);
    SLICE(w->tile_height,      tiles, float);
    SLICE(w->visible_bits,     words, uint64_t);
    SLICE(w->explored_bits,    words, uint64_t);
    SLICE(w->atlas_dirty_bits, words, uint64_t);

    SLICE(w->cell_count,  cells,       uint32_t);
    SLICE(w->cell_offset, cells + 1u,  uint32_t);
    SLICE(w->cell_cursor, cells,       uint32_t);
    SLICE(w->sorted_ids,  max_e,       uint32_t);

    SLICE(w->instances, cfg->max_instances, MK_Instance);
    SLICE(w->events,    MK_MAX_EVENTS,      MK_Event);

    if (include_aos_bench) {
        SLICE(w->aos_entities,  max_e, MK_EntityAoS);
        SLICE(w->aos_cell_head, cells, uint32_t);
    }

#undef SLICE

    w->arena_used = used + pad;

    memset(w->tiles, MK_TILE_WALKABLE | MK_TILE_DIRTY_ATLAS, tiles);
    for (uint32_t i = 0u; i < tiles; ++i) {
        w->tile_height[i] = 0.0f;
        mk_bitset_set(w->atlas_dirty_bits, i);
    }
    w->stats.dirty_tiles = tiles;

    mk_cam_init_default(&w->cam, (float)cfg->map_w * 0.5f, (float)cfg->map_h * 0.5f, 0.0f, 16.0f / 9.0f);
    return 1;
}

void mk_world_reset(MK_World *w) {
    w->entity_count   = 0u;
    w->instance_count = 0u;
    w->event_count    = 0u;
    memset(&w->stats, 0, sizeof(w->stats));
    w->static_light_count = 0u;
    w->light_count        = 0u;
    memset(w->visible_bits, 0, (size_t)w->bitset_words * sizeof(uint64_t));
    memset(w->explored_bits, 0, (size_t)w->bitset_words * sizeof(uint64_t));
    memset(w->flags, 0, (size_t)w->cfg.max_entities * sizeof(uint8_t));
    if (w->aos_entities) {
        memset(w->aos_entities, 0, (size_t)w->cfg.max_entities * sizeof(MK_EntityAoS));
    }
}

void mk_clear_static_lights(MK_World *w) {
    w->static_light_count = 0u;
    w->light_count        = 0u;
}

void mk_add_static_light(MK_World *w, float wx, float wy, float wz, float radius, float r, float g, float b, float intensity) {
    if (w->static_light_count >= MK_MAX_LIGHTS) return;
    MK_Light *l = &w->lights[w->static_light_count++];
    l->wx = wx; l->wy = wy; l->wz = wz; l->radius = radius;
    l->r  = r;  l->g  = g;  l->b  = b;  l->intensity = intensity;
    w->light_count = w->static_light_count;
}

void mk_push_dynamic_light(MK_World *w, float wx, float wy, float wz, float radius, float r, float g, float b, float intensity) {
    if (w->light_count >= MK_MAX_LIGHTS) return;
    MK_Light *l = &w->lights[w->light_count++];
    l->wx = wx; l->wy = wy; l->wz = wz; l->radius = radius;
    l->r  = r;  l->g  = g;  l->b  = b;  l->intensity = intensity;
}

void mk_set_tile(MK_World *w, uint32_t tx, uint32_t ty, uint8_t tile_flags) {
    uint32_t idx;
    if (tx >= w->cfg.map_w || ty >= w->cfg.map_h) return;
    idx = ty * w->cfg.map_w + tx;
    w->tiles[idx] = (uint8_t)(tile_flags | MK_TILE_DIRTY_ATLAS);
    mk_bitset_set(w->atlas_dirty_bits, idx);
}

void mk_set_tile_height(MK_World *w, uint32_t tx, uint32_t ty, float height_z) {
    uint32_t idx;
    if (tx >= w->cfg.map_w || ty >= w->cfg.map_h) return;
    idx = ty * w->cfg.map_w + tx;
    w->tile_height[idx] = height_z;
    w->tiles[idx] |= MK_TILE_DIRTY_ATLAS;
    mk_bitset_set(w->atlas_dirty_bits, idx);
}

uint8_t mk_get_tile(const MK_World *w, int32_t tx, int32_t ty) {
    if (tx < 0 || ty < 0 || tx >= (int32_t)w->cfg.map_w || ty >= (int32_t)w->cfg.map_h) {
        return MK_TILE_HIGH_COVER;
    }
    return w->tiles[(uint32_t)ty * w->cfg.map_w + (uint32_t)tx];
}

float mk_get_tile_height(const MK_World *w, int32_t tx, int32_t ty) {
    if (tx < 0 || ty < 0 || tx >= (int32_t)w->cfg.map_w || ty >= (int32_t)w->cfg.map_h) {
        return 0.0f;
    }
    return w->tile_height[(uint32_t)ty * w->cfg.map_w + (uint32_t)tx];
}

float mk_sample_ground_z(const MK_World *w, float wx, float wy) {
    int32_t tx = clampi((int32_t)wx, 0, (int32_t)w->cfg.map_w - 1);
    int32_t ty = clampi((int32_t)wy, 0, (int32_t)w->cfg.map_h - 1);
    return w->tile_height[(uint32_t)ty * w->cfg.map_w + (uint32_t)tx];
}

void mk_clear_dirty_atlas_bits(MK_World *w) {
    memset(w->atlas_dirty_bits, 0, (size_t)w->bitset_words * sizeof(uint64_t));
    for (uint32_t i = 0u; i < w->map_tiles; ++i) {
        w->tiles[i] = (uint8_t)(w->tiles[i] & (uint8_t)~MK_TILE_DIRTY_ATLAS);
    }
    w->stats.dirty_tiles = 0u;
}

uint32_t mk_spawn_entity(
    MK_World *w,
    float px, float py, float pz,
    float vx, float vy, float vz,
    float radius, float hp,
    float vision_range,
    uint8_t team, uint8_t flags,
    uint16_t mesh_id,
    uint16_t archetype
) {
    uint32_t id = w->entity_count;
    if (id >= w->cfg.max_entities) return UINT32_MAX;
    w->entity_count = id + 1u;

    w->px[id]       = px;
    w->py[id]       = py;
    w->pz[id]       = pz;
    w->vx[id]       = vx;
    w->vy[id]       = vy;
    w->vz[id]       = vz;
    w->yaw[id]      = (vx * vx + vy * vy > 1e-6f) ? atan2f(vy, vx) : 0.0f;
    w->radius[id]   = radius;
    w->hp[id]       = hp;
    w->cooldown[id] = 0.0f;
    w->team[id]     = team;
    w->flags[id]    = (uint8_t)(flags | MK_ENT_ACTIVE | MK_ENT_ALIVE);
    w->mesh_id[id]  = mesh_id;
    w->ent_cell[id] = world_to_cell(&w->cfg, px, py);

    w->cold[id].max_hp       = hp;
    w->cold[id].damage       = (team == MK_TEAM_PROJECTILE) ? 25.0f : 12.0f;
    w->cold[id].vision_range = vision_range;
    w->cold[id].weapon_range = 8.0f;
    w->cold[id].ap           = 10.0f;
    w->cold[id].max_ap       = 10.0f;
    w->cold[id].owner_id     = UINT32_MAX;
    w->cold[id].archetype    = archetype;
    w->cold[id].anim_frame   = 0u;
    return id;
}

void mk_sync_soa_to_aos(MK_World *w) {
    if (!w->aos_entities) return;
    for (uint32_t i = 0u; i < w->entity_count; ++i) {
        MK_EntityAoS *e = &w->aos_entities[i];
        e->px        = w->px[i];
        e->py        = w->py[i];
        e->pz        = w->pz[i];
        e->vx        = w->vx[i];
        e->vy        = w->vy[i];
        e->vz        = w->vz[i];
        e->yaw       = w->yaw[i];
        e->radius    = w->radius[i];
        e->hp        = w->hp[i];
        e->cooldown  = w->cooldown[i];
        e->team      = w->team[i];
        e->flags     = w->flags[i];
        e->mesh_id   = w->mesh_id[i];
        e->cold      = w->cold[i];
        e->cell_idx  = w->ent_cell[i];
        e->cell_next = UINT32_MAX;
    }
}

/* ---- Elevation-aware Bresenham LoS raycast (high ground sees farther over walls only if higher) ---- */
static uint32_t cast_vision_rays(MK_World *w, float ox, float oy, float oz, float range) {
    int32_t x0 = (int32_t)ox;
    int32_t y0 = (int32_t)oy;
    int32_t r  = (int32_t)ceilf(range);
    int32_t r2 = (int32_t)(range * range);
    float eye_z = oz + 1.45f;
    uint32_t mw = w->cfg.map_w;
    uint32_t mh = w->cfg.map_h;
    uint32_t rays = 0u;

    if (x0 >= 0 && y0 >= 0 && x0 < (int32_t)mw && y0 < (int32_t)mh) {
        uint32_t idx0 = (uint32_t)y0 * mw + (uint32_t)x0;
        mk_bitset_set(w->visible_bits, idx0);
        mk_bitset_set(w->explored_bits, idx0);
    }

    for (int32_t side = 0; side < 4; ++side) {
        for (int32_t t = -r; t < r; ++t) {
            int32_t dx_edge, dy_edge;
            int32_t x1, y1, cx = x0, cy = y0;
            int32_t adx, ady, sx, sy, err;

            if (side == 0)      { dx_edge = t;  dy_edge = -r; }
            else if (side == 1) { dx_edge = r;  dy_edge = t;  }
            else if (side == 2) { dx_edge = -t; dy_edge = r;  }
            else                { dx_edge = -r; dy_edge = -t; }

            x1  = x0 + dx_edge;
            y1  = y0 + dy_edge;
            adx = x1 >= x0 ? (x1 - x0) : (x0 - x1);
            ady = y1 >= y0 ? (y1 - y0) : (y0 - y1);
            sx  = x0 < x1 ? 1 : -1;
            sy  = y0 < y1 ? 1 : -1;
            err = adx - ady;
            ++rays;

            for (;;) {
                int32_t ddx = cx - x0;
                int32_t ddy = cy - y0;
                uint32_t idx;
                uint8_t tile;
                float top_z;
                int32_t e2;

                if (ddx * ddx + ddy * ddy > r2) break;
                if (cx < 0 || cy < 0 || cx >= (int32_t)mw || cy >= (int32_t)mh) break;

                idx  = (uint32_t)cy * mw + (uint32_t)cx;
                tile = w->tiles[idx];
                mk_bitset_set(w->visible_bits, idx);
                mk_bitset_set(w->explored_bits, idx);

                /* High cover blocks LoS unless viewer eye is meaningfully above wall top */
                top_z = w->tile_height[idx] + ((tile & MK_TILE_HIGH_COVER) ? 2.4f : 0.0f);
                if ((tile & MK_TILE_HIGH_COVER) && !(cx == x0 && cy == y0) && top_z > eye_z) break;
                if (cx == x1 && cy == y1) break;

                e2 = err * 2;
                if (e2 > -ady) { err -= ady; cx += sx; }
                if (e2 <  adx) { err += adx; cy += sy; }
            }
        }
    }
    return rays;
}

static uint8_t eval_cover_flags(const MK_World *w, int32_t tx, int32_t ty) {
    uint8_t out = 0u;
    uint8_t u = (uint8_t)(mk_get_tile(w, tx + 1, ty) |
                          mk_get_tile(w, tx - 1, ty) |
                          mk_get_tile(w, tx, ty + 1) |
                          mk_get_tile(w, tx, ty - 1));
    if (u & (MK_TILE_LOW_COVER | MK_TILE_HIGH_COVER)) out |= MK_ENT_IN_COVER;
    if (u & MK_TILE_HIGH_COVER) out |= MK_ENT_FULL_COVER;
    return out;
}

static void push_event(MK_World *w, uint32_t attacker, uint32_t target, float dmg, uint32_t kind) {
    if (w->event_count < MK_MAX_EVENTS) {
        MK_Event *ev = &w->events[w->event_count++];
        ev->attacker_id = attacker;
        ev->target_id   = target;
        ev->damage      = dmg;
        ev->kind        = kind;
    }
}

static void emit_instance_3d(
    MK_World *w,
    uint32_t id,
    float wx, float wy, float wz,
    float yaw, float radius,
    uint8_t team, uint8_t flags, uint16_t mesh_id
) {
    float cull_r;
    if (w->instance_count >= w->cfg.max_instances) return;

    cull_r = radius + w->cam.cull_radius_pad;
    if (!mk_frustum_sphere_visible(&w->cam, wx, wy, wz + 0.9f, cull_r)) {
        return;
    }

    {
        MK_Instance *inst = &w->instances[w->instance_count++];
        float scale = (team == MK_TEAM_PROJECTILE) ? 0.35f : 1.0f;
        inst->wx         = wx;
        inst->wy         = wy;
        inst->wz         = wz;
        inst->scale      = scale;
        inst->yaw_u16    = pack_yaw_u16(yaw);
        inst->mesh_id    = mesh_id;
        inst->flags_team = (uint16_t)((uint16_t)flags | ((uint16_t)team << 8));
        inst->height_q8  = 256u; /* 1.0 */
        inst->rgba_tint  = default_tint(team, flags);
        inst->entity_id  = id;
    }
}

/* =========================================================================
 * OPTIMIZED PATH: Fused 3D SoA Monokernel + CSR Spatial Grid + 6-Plane Cull
 * ========================================================================= */
void mk_step_fused_soa(MK_World *w, float dt) {
    const uint32_t n      = w->entity_count;
    const uint32_t gw     = w->cfg.grid_w;
    const uint32_t gh     = w->cfg.grid_h;
    const uint32_t mw     = w->cfg.map_w;
    const uint32_t mh     = w->cfg.map_h;
    const uint32_t cells  = w->grid_cells;
    const float    max_x  = (float)mw - 0.5f;
    const float    max_y  = (float)mh - 0.5f;
    const float    inv_cs = 1.0f / w->cfg.cell_size;
    const int      realtime = (w->cfg.mode == MK_MODE_REALTIME);

    float    *restrict px       = w->px;
    float    *restrict py       = w->py;
    float    *restrict pz       = w->pz;
    float    *restrict vx       = w->vx;
    float    *restrict vy       = w->vy;
    float    *restrict yaw      = w->yaw;
    float    *restrict radius   = w->radius;
    float    *restrict hp       = w->hp;
    float    *restrict cooldown = w->cooldown;
    uint8_t  *restrict team     = w->team;
    uint8_t  *restrict flags    = w->flags;
    uint16_t *restrict mesh_id  = w->mesh_id;
    uint32_t *restrict ent_cell = w->ent_cell;
    uint32_t *restrict c_count  = w->cell_count;
    uint32_t *restrict c_off    = w->cell_offset;
    uint32_t *restrict c_cur    = w->cell_cursor;
    uint32_t *restrict sorted   = w->sorted_ids;
    const uint8_t *restrict tiles   = w->tiles;
    const float   *restrict heights = w->tile_height;

    uint32_t active_cnt = 0u;
    uint32_t vis_ents   = 0u;
    uint32_t rays_cast  = 0u;

    memset(w->visible_bits, 0, (size_t)w->bitset_words * sizeof(uint64_t));
    memset(c_count, 0, (size_t)cells * sizeof(uint32_t));
    w->instance_count = 0u;
    w->event_count    = 0u;
    w->light_count    = w->static_light_count;

    /* Pass 1 (Fused): Move + terrain snap + slide-collide + cover + LoS/FoW + cell histogram */
    for (uint32_t i = 0u; i < n; ++i) {
        uint8_t fl = flags[i];
        float x, y, z;
        uint8_t tm;
        int32_t tx, ty;
        uint32_t cell;

        if ((fl & (MK_ENT_ACTIVE | MK_ENT_ALIVE)) != (MK_ENT_ACTIVE | MK_ENT_ALIVE)) {
            ent_cell[i] = UINT32_MAX;
            continue;
        }
        ++active_cnt;
        x  = px[i];
        y  = py[i];
        z  = pz[i];
        tm = team[i];

        if (cooldown[i] > 0.0f) {
            float cd = cooldown[i] - dt;
            cooldown[i] = cd > 0.0f ? cd : 0.0f;
        }

        if (realtime) {
            int32_t cur_tx = clampi((int32_t)x, 0, (int32_t)mw - 1);
            int32_t cur_ty = clampi((int32_t)y, 0, (int32_t)mh - 1);
            float speed_scale = (tiles[(uint32_t)cur_ty * mw + (uint32_t)cur_tx] & MK_TILE_DIFFICULT) ? 0.5f : 1.0f;

            if (tm == MK_TEAM_PROJECTILE) {
                float nx = x + vx[i] * dt;
                float ny = y + vy[i] * dt;
                int32_t ntx = (int32_t)nx;
                int32_t nty = (int32_t)ny;
                if (ntx < 0 || nty < 0 || ntx >= (int32_t)mw || nty >= (int32_t)mh ||
                    ((tiles[(uint32_t)nty * mw + (uint32_t)ntx] & MK_TILE_HIGH_COVER) &&
                     z < heights[(uint32_t)nty * mw + (uint32_t)ntx] + 2.4f)) {
                    flags[i] = (uint8_t)(fl & (uint8_t)~MK_ENT_ACTIVE);
                    ent_cell[i] = UINT32_MAX;
                    push_event(w, i, UINT32_MAX, 0.0f, 3u);
                    continue;
                }
                x = nx;
                y = ny;
                z += w->vz[i] * dt;
            } else {
                float dx = vx[i] * dt * speed_scale;
                float dy = vy[i] * dt * speed_scale;
                float cand_x = clampf(x + dx, 0.5f, max_x);
                float cand_y = clampf(y + dy, 0.5f, max_y);

                if (mk_get_tile(w, (int32_t)cand_x, (int32_t)y) & MK_TILE_WALKABLE) x = cand_x;
                else vx[i] = -vx[i];
                if (mk_get_tile(w, (int32_t)x, (int32_t)cand_y) & MK_TILE_WALKABLE) y = cand_y;
                else vy[i] = -vy[i];
                if (x <= 0.5f || x >= max_x) vx[i] = -vx[i];
                if (y <= 0.5f || y >= max_y) vy[i] = -vy[i];

                if (vx[i] * vx[i] + vy[i] * vy[i] > 1e-4f) {
                    yaw[i] = atan2f(vy[i], vx[i]);
                }
                z = mk_sample_ground_z(w, x, y);
            }
            px[i] = x;
            py[i] = y;
            pz[i] = z;
        }

        tx = clampi((int32_t)x, 0, (int32_t)mw - 1);
        ty = clampi((int32_t)y, 0, (int32_t)mh - 1);
        fl = (uint8_t)(fl & (uint8_t)~(MK_ENT_IN_COVER | MK_ENT_FULL_COVER | MK_ENT_VISIBLE));
        if (tm != MK_TEAM_PROJECTILE) {
            fl |= eval_cover_flags(w, tx, ty);
        }
        flags[i] = fl;

        if (fl & MK_ENT_HAS_VISION) {
            rays_cast += cast_vision_rays(w, x, y, z, w->cold[i].vision_range);
        }

        {
            int32_t cx = clampi((int32_t)(x * inv_cs), 0, (int32_t)gw - 1);
            int32_t cy = clampi((int32_t)(y * inv_cs), 0, (int32_t)gh - 1);
            cell = (uint32_t)cy * gw + (uint32_t)cx;
            ent_cell[i] = cell;
            c_count[cell]++;
        }
    }

    /* Prefix sum -> contiguous CSR offsets */
    {
        uint32_t sum = 0u;
        for (uint32_t c = 0u; c < cells; ++c) {
            c_off[c] = sum;
            c_cur[c] = sum;
            sum += c_count[c];
        }
        c_off[cells] = sum;
    }

    /* Linear scatter */
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t cell = ent_cell[i];
        if (cell != UINT32_MAX) sorted[c_cur[cell]++] = i;
    }

    /* Pass 2 (Fused): CSR 3x3 neighbor separation + projectile combat + FoW + 3D frustum cull + emit */
    for (uint32_t i = 0u; i < n; ++i) {
        uint8_t fl = flags[i];
        uint32_t cell = ent_cell[i];
        float x, y, z, ri;
        uint8_t tm;
        int32_t cx0, cy0, tx, ty;
        uint32_t tile_idx;
        float sep_x = 0.0f, sep_y = 0.0f;
        uint32_t neighbors = 0u;

        if (cell == UINT32_MAX) continue;
        x  = px[i];
        y  = py[i];
        z  = pz[i];
        ri = radius[i];
        tm = team[i];
        cx0 = (int32_t)(cell % gw);
        cy0 = (int32_t)(cell / gw);

        for (int32_t oy = -1; oy <= 1; ++oy) {
            int32_t cy = cy0 + oy;
            int32_t row_off;
            if (cy < 0 || cy >= (int32_t)gh) continue;
            row_off = cy * (int32_t)gw;

            for (int32_t ox = -1; ox <= 1; ++ox) {
                int32_t cx = cx0 + ox;
                uint32_t nc, start, end;
                if (cx < 0 || cx >= (int32_t)gw) continue;
                nc    = (uint32_t)(row_off + cx);
                start = c_off[nc];
                end   = c_off[nc + 1u];

                for (uint32_t k = start; k < end; ++k) {
                    uint32_t j = sorted[k];
                    float dx, dy, d2, min_d;
                    uint8_t tj;
                    if (j == i) continue;
                    tj = team[j];

                    if (tm == MK_TEAM_PROJECTILE) {
                        if (tj == MK_TEAM_PROJECTILE || !(flags[j] & MK_ENT_ALIVE)) continue;
                        dx = px[j] - x;
                        dy = py[j] - y;
                        min_d = ri + radius[j];
                        d2 = dx * dx + dy * dy;
                        if (d2 <= min_d * min_d) {
                            float dmg = w->cold[i].damage;
                            if (flags[j] & MK_ENT_FULL_COVER) dmg *= 0.5f;
                            else if (flags[j] & MK_ENT_IN_COVER) dmg *= 0.75f;
                            hp[j] -= dmg;
                            flags[i] = (uint8_t)(flags[i] & (uint8_t)~MK_ENT_ACTIVE);
                            fl = flags[i];
                            if (hp[j] <= 0.0f) {
                                hp[j] = 0.0f;
                                flags[j] = (uint8_t)(flags[j] & (uint8_t)~MK_ENT_ALIVE);
                                push_event(w, i, j, dmg, 2u);
                            } else {
                                push_event(w, i, j, dmg, 1u);
                            }
                            oy = 2; ox = 2;
                            break;
                        }
                    } else if (realtime && tj != MK_TEAM_PROJECTILE && neighbors < MK_MAX_NEIGHBOR) {
                        dx = x - px[j];
                        dy = y - py[j];
                        min_d = ri + radius[j];
                        d2 = dx * dx + dy * dy;
                        if (d2 > 1e-6f && d2 < min_d * min_d) {
                            float d = sqrtf(d2);
                            float push = (min_d - d) / d;
                            sep_x += dx * push;
                            sep_y += dy * push;
                            ++neighbors;
                        }
                    }
                }
            }
        }

        if (!(fl & MK_ENT_ACTIVE)) continue;
        if (neighbors > 0u) {
            vx[i] += sep_x * dt * 2.0f;
            vy[i] += sep_y * dt * 2.0f;
        }

        tx = clampi((int32_t)x, 0, (int32_t)mw - 1);
        ty = clampi((int32_t)y, 0, (int32_t)mh - 1);
        tile_idx = (uint32_t)ty * mw + (uint32_t)tx;
        if (tm == MK_TEAM_SQUAD || mk_bitset_test(w->visible_bits, tile_idx)) {
            fl |= MK_ENT_VISIBLE;
            ++vis_ents;
            emit_instance_3d(w, i, x, y, z, yaw[i], ri, tm, fl, mesh_id[i]);
            if (tm == MK_TEAM_PROJECTILE && w->light_count < MK_MAX_LIGHTS) {
                mk_push_dynamic_light(w, x, y, z + 0.9f, 5.5f, 1.0f, 0.80f, 0.34f, 4.2f);
            }
        }
        flags[i] = fl;
    }

    {
        uint32_t vt = 0u, dt_cnt = 0u;
        for (uint32_t wi = 0u; wi < w->bitset_words; ++wi) {
            vt     += popcnt64(w->visible_bits[wi]);
            dt_cnt += popcnt64(w->atlas_dirty_bits[wi]);
        }
        w->stats.active_count      = active_cnt;
        w->stats.visible_entities  = vis_ents;
        w->stats.visible_tiles     = vt;
        w->stats.instances_emitted = w->instance_count;
        w->stats.events_emitted    = w->event_count;
        w->stats.los_rays_cast     = rays_cast;
        w->stats.dirty_tiles       = dt_cnt;
        w->stats.tick_index++;
    }
}

/* =========================================================================
 * BASELINE PATH: Naive Multi-Pass AoS + Linked-List Spatial Grid
 * ========================================================================= */
void mk_step_baseline_aos(MK_World *w, float dt) {
    MK_EntityAoS *ents = w->aos_entities;
    uint32_t *head     = w->aos_cell_head;
    const uint32_t n   = w->entity_count;
    const uint32_t gw  = w->cfg.grid_w;
    const uint32_t gh  = w->cfg.grid_h;
    const uint32_t mw  = w->cfg.map_w;
    const uint32_t mh  = w->cfg.map_h;
    const float max_x  = (float)mw - 0.5f;
    const float max_y  = (float)mh - 0.5f;
    const float inv_cs = 1.0f / w->cfg.cell_size;
    const int realtime = (w->cfg.mode == MK_MODE_REALTIME);
    uint32_t active_cnt = 0u, vis_ents = 0u, rays_cast = 0u;

    if (!ents || !head) return;

    memset(w->visible_bits, 0, (size_t)w->bitset_words * sizeof(uint64_t));
    for (uint32_t c = 0u; c < w->grid_cells; ++c) head[c] = UINT32_MAX;
    w->instance_count = 0u;
    w->event_count    = 0u;

    for (uint32_t i = 0u; i < n; ++i) {
        MK_EntityAoS *e = &ents[i];
        if ((e->flags & (MK_ENT_ACTIVE | MK_ENT_ALIVE)) != (MK_ENT_ACTIVE | MK_ENT_ALIVE)) continue;
        ++active_cnt;
        if (e->cooldown > 0.0f) {
            e->cooldown -= dt;
            if (e->cooldown < 0.0f) e->cooldown = 0.0f;
        }
        if (realtime) {
            int32_t cur_tx = clampi((int32_t)e->px, 0, (int32_t)mw - 1);
            int32_t cur_ty = clampi((int32_t)e->py, 0, (int32_t)mh - 1);
            float speed_scale = (w->tiles[(uint32_t)cur_ty * mw + (uint32_t)cur_tx] & MK_TILE_DIFFICULT) ? 0.5f : 1.0f;
            if (e->team == MK_TEAM_PROJECTILE) {
                float nx = e->px + e->vx * dt;
                float ny = e->py + e->vy * dt;
                int32_t ntx = (int32_t)nx;
                int32_t nty = (int32_t)ny;
                if (ntx < 0 || nty < 0 || ntx >= (int32_t)mw || nty >= (int32_t)mh ||
                    ((w->tiles[(uint32_t)nty * mw + (uint32_t)ntx] & MK_TILE_HIGH_COVER) &&
                     e->pz < w->tile_height[(uint32_t)nty * mw + (uint32_t)ntx] + 2.4f)) {
                    e->flags = (uint8_t)(e->flags & (uint8_t)~MK_ENT_ACTIVE);
                    push_event(w, i, UINT32_MAX, 0.0f, 3u);
                    continue;
                }
                e->px = nx; e->py = ny; e->pz += e->vz * dt;
            } else {
                float cand_x = clampf(e->px + e->vx * dt * speed_scale, 0.5f, max_x);
                float cand_y = clampf(e->py + e->vy * dt * speed_scale, 0.5f, max_y);
                if (mk_get_tile(w, (int32_t)cand_x, (int32_t)e->py) & MK_TILE_WALKABLE) e->px = cand_x;
                else e->vx = -e->vx;
                if (mk_get_tile(w, (int32_t)e->px, (int32_t)cand_y) & MK_TILE_WALKABLE) e->py = cand_y;
                else e->vy = -e->vy;
                if (e->px <= 0.5f || e->px >= max_x) e->vx = -e->vx;
                if (e->py <= 0.5f || e->py >= max_y) e->vy = -e->vy;
                if (e->vx * e->vx + e->vy * e->vy > 1e-4f) e->yaw = atan2f(e->vy, e->vx);
                e->pz = mk_sample_ground_z(w, e->px, e->py);
            }
        }
    }

    for (uint32_t i = 0u; i < n; ++i) {
        MK_EntityAoS *e = &ents[i];
        int32_t tx, ty, cx, cy;
        uint32_t cell;
        if ((e->flags & (MK_ENT_ACTIVE | MK_ENT_ALIVE)) != (MK_ENT_ACTIVE | MK_ENT_ALIVE)) {
            e->cell_idx = UINT32_MAX; continue;
        }
        tx = clampi((int32_t)e->px, 0, (int32_t)mw - 1);
        ty = clampi((int32_t)e->py, 0, (int32_t)mh - 1);
        e->flags = (uint8_t)(e->flags & (uint8_t)~(MK_ENT_IN_COVER | MK_ENT_FULL_COVER | MK_ENT_VISIBLE));
        if (e->team != MK_TEAM_PROJECTILE) e->flags |= eval_cover_flags(w, tx, ty);
        cx = clampi((int32_t)(e->px * inv_cs), 0, (int32_t)gw - 1);
        cy = clampi((int32_t)(e->py * inv_cs), 0, (int32_t)gh - 1);
        cell = (uint32_t)cy * gw + (uint32_t)cx;
        e->cell_idx  = cell;
        e->cell_next = head[cell];
        head[cell]   = i;
    }

    for (uint32_t i = 0u; i < n; ++i) {
        MK_EntityAoS *e = &ents[i];
        if ((e->flags & (MK_ENT_ACTIVE | MK_ENT_ALIVE | MK_ENT_HAS_VISION)) ==
            (MK_ENT_ACTIVE | MK_ENT_ALIVE | MK_ENT_HAS_VISION)) {
            rays_cast += cast_vision_rays(w, e->px, e->py, e->pz, e->cold.vision_range);
        }
    }

    for (uint32_t i = 0u; i < n; ++i) {
        MK_EntityAoS *e = &ents[i];
        int32_t cx0, cy0;
        float sep_x = 0.0f, sep_y = 0.0f;
        uint32_t neighbors = 0u;
        if (e->cell_idx == UINT32_MAX || !(e->flags & MK_ENT_ACTIVE) || !(e->flags & MK_ENT_ALIVE)) continue;
        cx0 = (int32_t)(e->cell_idx % gw);
        cy0 = (int32_t)(e->cell_idx / gw);

        for (int32_t oy = -1; oy <= 1; ++oy) {
            int32_t cy = cy0 + oy;
            if (cy < 0 || cy >= (int32_t)gh) continue;
            for (int32_t ox = -1; ox <= 1; ++ox) {
                int32_t cx = cx0 + ox;
                uint32_t j;
                if (cx < 0 || cx >= (int32_t)gw) continue;
                for (j = head[(uint32_t)cy * gw + (uint32_t)cx]; j != UINT32_MAX; j = ents[j].cell_next) {
                    MK_EntityAoS *o = &ents[j];
                    float dx, dy, d2, min_d;
                    if (j == i) continue;
                    if (e->team == MK_TEAM_PROJECTILE) {
                        if (o->team == MK_TEAM_PROJECTILE || !(o->flags & MK_ENT_ALIVE)) continue;
                        dx = o->px - e->px; dy = o->py - e->py;
                        min_d = e->radius + o->radius;
                        d2 = dx * dx + dy * dy;
                        if (d2 <= min_d * min_d) {
                            float dmg = e->cold.damage;
                            if (o->flags & MK_ENT_FULL_COVER) dmg *= 0.5f;
                            else if (o->flags & MK_ENT_IN_COVER) dmg *= 0.75f;
                            o->hp -= dmg;
                            e->flags = (uint8_t)(e->flags & (uint8_t)~MK_ENT_ACTIVE);
                            if (o->hp <= 0.0f) {
                                o->hp = 0.0f;
                                o->flags = (uint8_t)(o->flags & (uint8_t)~MK_ENT_ALIVE);
                                push_event(w, i, j, dmg, 2u);
                            } else {
                                push_event(w, i, j, dmg, 1u);
                            }
                            oy = 2; ox = 2;
                            break;
                        }
                    } else if (realtime && o->team != MK_TEAM_PROJECTILE && neighbors < MK_MAX_NEIGHBOR) {
                        dx = e->px - o->px; dy = e->py - o->py;
                        min_d = e->radius + o->radius;
                        d2 = dx * dx + dy * dy;
                        if (d2 > 1e-6f && d2 < min_d * min_d) {
                            float d = sqrtf(d2);
                            float push = (min_d - d) / d;
                            sep_x += dx * push; sep_y += dy * push;
                            ++neighbors;
                        }
                    }
                }
            }
        }
        if (neighbors > 0u) {
            e->vx += sep_x * dt * 2.0f;
            e->vy += sep_y * dt * 2.0f;
        }
    }

    for (uint32_t i = 0u; i < n; ++i) {
        MK_EntityAoS *e = &ents[i];
        int32_t tx, ty;
        uint32_t tile_idx;
        if ((e->flags & (MK_ENT_ACTIVE | MK_ENT_ALIVE)) != (MK_ENT_ACTIVE | MK_ENT_ALIVE)) continue;
        tx = clampi((int32_t)e->px, 0, (int32_t)mw - 1);
        ty = clampi((int32_t)e->py, 0, (int32_t)mh - 1);
        tile_idx = (uint32_t)ty * mw + (uint32_t)tx;
        if (e->team == MK_TEAM_SQUAD || mk_bitset_test(w->visible_bits, tile_idx)) {
            e->flags |= MK_ENT_VISIBLE;
            ++vis_ents;
            emit_instance_3d(w, i, e->px, e->py, e->pz, e->yaw, e->radius, e->team, e->flags, e->mesh_id);
        }
    }

    {
        uint32_t vt = 0u, dt_cnt = 0u;
        for (uint32_t wi = 0u; wi < w->bitset_words; ++wi) {
            vt     += popcnt64(w->visible_bits[wi]);
            dt_cnt += popcnt64(w->atlas_dirty_bits[wi]);
        }
        w->stats.active_count      = active_cnt;
        w->stats.visible_entities  = vis_ents;
        w->stats.visible_tiles     = vt;
        w->stats.instances_emitted = w->instance_count;
        w->stats.events_emitted    = w->event_count;
        w->stats.los_rays_cast     = rays_cast;
        w->stats.dirty_tiles       = dt_cnt;
        w->stats.tick_index++;
    }
}

/* ---- FNV-1a determinism hash ---- */
static uint64_t fnv_bytes(uint64_t h, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0u; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

uint64_t mk_world_hash(const MK_World *w) {
    uint64_t h = UINT64_C(14695981039346656037);
    uint32_t n = w->entity_count;
    h = fnv_bytes(h, w->px,    (size_t)n * sizeof(float));
    h = fnv_bytes(h, w->py,    (size_t)n * sizeof(float));
    h = fnv_bytes(h, w->pz,    (size_t)n * sizeof(float));
    h = fnv_bytes(h, w->yaw,   (size_t)n * sizeof(float));
    h = fnv_bytes(h, w->hp,    (size_t)n * sizeof(float));
    h = fnv_bytes(h, w->flags, (size_t)n * sizeof(uint8_t));
    h = fnv_bytes(h, w->visible_bits, (size_t)w->bitset_words * sizeof(uint64_t));
    h = fnv_bytes(h, w->explored_bits, (size_t)w->bitset_words * sizeof(uint64_t));
    return h;
}

uint64_t mk_aos_hash(const MK_World *w) {
    uint64_t h = UINT64_C(14695981039346656037);
    if (!w->aos_entities) return 0u;
    for (uint32_t i = 0u; i < w->entity_count; ++i) {
        const MK_EntityAoS *e = &w->aos_entities[i];
        h = fnv_bytes(h, &e->px, sizeof(float));
        h = fnv_bytes(h, &e->py, sizeof(float));
        h = fnv_bytes(h, &e->pz, sizeof(float));
        h = fnv_bytes(h, &e->yaw, sizeof(float));
        h = fnv_bytes(h, &e->hp, sizeof(float));
        h = fnv_bytes(h, &e->flags, sizeof(uint8_t));
    }
    h = fnv_bytes(h, w->visible_bits, (size_t)w->bitset_words * sizeof(uint64_t));
    h = fnv_bytes(h, w->explored_bits, (size_t)w->bitset_words * sizeof(uint64_t));
    return h;
}
