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

    /* Cold arrays */
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(MK_UnitCold);
    off = align_up(off, MK_CACHE_LINE) + max_e * sizeof(MK_AnimState);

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

    /* Cold stamped A* pathfinding scratch arrays */
    off = align_up(off, MK_CACHE_LINE) + tiles * sizeof(float);    /* pf_g */
    off = align_up(off, MK_CACHE_LINE) + tiles * sizeof(uint32_t); /* pf_parent */
    off = align_up(off, MK_CACHE_LINE) + tiles * sizeof(uint32_t); /* pf_seen */
    off = align_up(off, MK_CACHE_LINE) + tiles * sizeof(uint32_t); /* pf_closed */
    off = align_up(off, MK_CACHE_LINE) + tiles * sizeof(uint32_t); /* pf_heap */
    off = align_up(off, MK_CACHE_LINE) + tiles * sizeof(float);    /* pf_heap_f */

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
    SLICE(w->anim, max_e, MK_AnimState);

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

    SLICE(w->pf_g,      tiles, float);
    SLICE(w->pf_parent, tiles, uint32_t);
    SLICE(w->pf_seen,   tiles, uint32_t);
    SLICE(w->pf_closed, tiles, uint32_t);
    SLICE(w->pf_heap,   tiles, uint32_t);
    SLICE(w->pf_heap_f, tiles, float);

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
    if (w->anim) {
        memset(w->anim, 0, (size_t)w->cfg.max_entities * sizeof(MK_AnimState));
    }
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

int mk_is_stair_edge(const MK_World *w, int32_t hi_x, int32_t hi_y, int32_t lo_x, int32_t lo_y) {
    uint8_t thi, tlo;
    float hhi, hlo, dh;
    if (!w) return 0;
    if (hi_x < 0 || hi_y < 0 || hi_x >= (int32_t)w->cfg.map_w || hi_y >= (int32_t)w->cfg.map_h) return 0;
    if (lo_x < 0 || lo_y < 0 || lo_x >= (int32_t)w->cfg.map_w || lo_y >= (int32_t)w->cfg.map_h) return 0;
    thi = w->tiles[(uint32_t)hi_y * w->cfg.map_w + (uint32_t)hi_x];
    tlo = w->tiles[(uint32_t)lo_y * w->cfg.map_w + (uint32_t)lo_x];
    if (!(thi & MK_TILE_WALKABLE) || (thi & (MK_TILE_LOW_COVER | MK_TILE_HIGH_COVER))) return 0;
    if (!(tlo & MK_TILE_WALKABLE) || (tlo & (MK_TILE_LOW_COVER | MK_TILE_HIGH_COVER))) return 0;
    hhi = w->tile_height[(uint32_t)hi_y * w->cfg.map_w + (uint32_t)hi_x];
    hlo = w->tile_height[(uint32_t)lo_y * w->cfg.map_w + (uint32_t)lo_x];
    if (hlo < -0.05f) return 0; /* Keep sunken water/slag basins as crisp dock curbs */
    dh = hhi - hlo;
    return (dh >= 0.13f && dh <= 0.80f) ? 1 : 0;
}

float mk_sample_ground_z(const MK_World *w, float wx, float wy) {
    const float run = 0.44f;
    const float inv_run = 1.0f / 0.44f;
    int32_t tx = clampi((int32_t)floorf(wx), 0, (int32_t)w->cfg.map_w - 1);
    int32_t ty = clampi((int32_t)floorf(wy), 0, (int32_t)w->cfg.map_h - 1);
    uint32_t idx = (uint32_t)ty * w->cfg.map_w + (uint32_t)tx;
    float h = w->tile_height[idx];
    uint8_t tile = w->tiles[idx];
    if (h >= -0.05f && (tile & MK_TILE_WALKABLE) && !(tile & (MK_TILE_LOW_COVER | MK_TILE_HIGH_COVER))) {
        float fx = wx - (float)tx;
        float fy = wy - (float)ty;
        float best = h;
        if (fx > 1.0f - run && mk_is_stair_edge(w, tx + 1, ty, tx, ty)) {
            float nh = w->tile_height[idx + 1u];
            float t = clampf((fx - (1.0f - run)) * inv_run, 0.0f, 1.0f);
            float z = h + (nh - h) * t;
            if (z > best) best = z;
        } else if (fx < run && mk_is_stair_edge(w, tx - 1, ty, tx, ty)) {
            float nh = w->tile_height[idx - 1u];
            float t = clampf((run - fx) * inv_run, 0.0f, 1.0f);
            float z = h + (nh - h) * t;
            if (z > best) best = z;
        }
        if (fy > 1.0f - run && mk_is_stair_edge(w, tx, ty + 1, tx, ty)) {
            float nh = w->tile_height[idx + w->cfg.map_w];
            float t = clampf((fy - (1.0f - run)) * inv_run, 0.0f, 1.0f);
            float z = h + (nh - h) * t;
            if (z > best) best = z;
        } else if (fy < run && mk_is_stair_edge(w, tx, ty - 1, tx, ty)) {
            float nh = w->tile_height[idx - w->cfg.map_w];
            float t = clampf((run - fy) * inv_run, 0.0f, 1.0f);
            float z = h + (nh - h) * t;
            if (z > best) best = z;
        }
        return best;
    }
    return h;
}

void mk_clear_dirty_atlas_bits(MK_World *w) {
    memset(w->atlas_dirty_bits, 0, (size_t)w->bitset_words * sizeof(uint64_t));
    for (uint32_t i = 0u; i < w->map_tiles; ++i) {
        w->tiles[i] = (uint8_t)(w->tiles[i] & (uint8_t)~MK_TILE_DIRTY_ATLAS);
    }
    w->stats.dirty_tiles = 0u;
}

void mk_reveal_circle(MK_World *w, float wx, float wy, float radius) {
    int32_t mw, mh, x0, x1, y0, y1, cx, cy;
    float r2;
    if (!w || radius <= 0.0f) return;
    mw = (int32_t)w->cfg.map_w;
    mh = (int32_t)w->cfg.map_h;
    r2 = radius * radius;
    x0 = clampi((int32_t)floorf(wx - radius), 0, mw - 1);
    x1 = clampi((int32_t)ceilf(wx + radius),  0, mw - 1);
    y0 = clampi((int32_t)floorf(wy - radius), 0, mh - 1);
    y1 = clampi((int32_t)ceilf(wy + radius),  0, mh - 1);
    for (cy = y0; cy <= y1; ++cy) {
        float dy = ((float)cy + 0.5f) - wy;
        float dy2 = dy * dy;
        for (cx = x0; cx <= x1; ++cx) {
            float dx = ((float)cx + 0.5f) - wx;
            if (dx * dx + dy2 <= r2) {
                uint32_t idx = (uint32_t)cy * (uint32_t)mw + (uint32_t)cx;
                mk_bitset_set(w->visible_bits, idx);
                mk_bitset_set(w->explored_bits, idx);
            }
        }
    }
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
    if (w->anim) {
        mk_anim_state_init(&w->anim[id], px, py, hp, w->yaw[id], id);
    }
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

static int mk_mesh_is_humanoid(uint16_t mid) {
    return (mid == MK_MESH_RANGER || mid == MK_MESH_ENEMY ||
            mid == MK_MESH_CIVILIAN || mid == MK_MESH_MEDIC || mid == MK_MESH_TRADER);
}

static int mk_mesh_is_creature(uint16_t mid) {
    return (mid == MK_MESH_ALIEN_BUG || mid == MK_MESH_ALIEN_BRUTE);
}

static inline float mk_frac01(float x) {
    return x - floorf(x);
}

static float mk_wrap_pi(float a) {
    if (a > MK_PI_F || a < -MK_PI_F) {
        const float two_pi = 2.0f * MK_PI_F;
        a -= floorf((a + MK_PI_F) * (1.0f / two_pi)) * two_pi;
    }
    return a;
}

void mk_anim_state_init(MK_AnimState *a, float px, float py, float hp, float yaw_rad, uint32_t seed) {
    uint32_t h1, h2;
    if (!a) return;
    memset(a, 0, sizeof(*a));
    a->prev_px        = px;
    a->prev_py        = py;
    a->prev_hp        = hp;
    a->seed           = seed;
    h1                = (seed * 2654435761u) & 0xFFFFu;
    h2                = (seed * 2246822519u + 1337u) & 0xFFFFu;
    a->idle_phase     = (float)h1 * (1.0f / 65536.0f);
    a->macro_phase    = (float)h2 * (1.0f / 65536.0f);
    a->move_yaw       = yaw_rad;
    a->prev_move_yaw  = yaw_rad;
    a->legs_yaw       = yaw_rad;
    a->aim_yaw        = yaw_rad;
    a->smooth_aim_yaw = yaw_rad;
    a->scale          = 1.0f;
    a->stride_q       = 6u;
    a->initialized    = 1u;
    a->packed_h       = mk_pack_anim((uint8_t)(a->idle_phase * 255.0f), 4u, 0u);
    a->packed_ext     = MK_ANIM2_DEFAULT;
}

void mk_anim_state_set_stance(MK_AnimState *a, uint8_t stance) {
    if (a) a->stance = stance;
}

void mk_anim_state_set_aim(MK_AnimState *a, float aim_yaw_rad) {
    if (!a) return;
    a->aim_yaw      = aim_yaw_rad;
    a->aim_override = 1u;
}

void mk_anim_state_set_scale(MK_AnimState *a, float scale) {
    if (a) a->scale = (scale > 0.05f) ? scale : 1.0f;
}

void mk_anim_state_set_climb(MK_AnimState *a, float climb_slope) {
    if (a) a->climb_target = clampf(climb_slope, -1.0f, 1.0f);
}

void mk_anim_state_trigger(MK_AnimState *a, uint8_t clip_id, float duration_sec) {
    if (!a || duration_sec <= 0.0f) return;
    /* Do not let minor flinch overwrite active melee/dash/dive/vault/fire/throw. */
    if (clip_id == MK_ANIM_FLINCH &&
        (a->action_clip == MK_ANIM_DASH || a->action_clip == MK_ANIM_DIVE_COVER ||
         a->action_clip == MK_ANIM_VAULT || a->action_clip == MK_ANIM_MELEE ||
         a->action_clip == MK_ANIM_FIRE_SNAP || a->action_clip == MK_ANIM_FIRE_BURST ||
         a->action_clip == MK_ANIM_THROW)) {
        return;
    }
    a->action_clip = clip_id;
    a->action_t    = 0.0f;
    a->action_dur  = duration_sec;
}

void mk_anim_state_snap(MK_AnimState *a, float px, float py, float hp, float yaw_rad) {
    float scale;
    uint8_t stance;
    uint32_t seed;
    if (!a) return;
    /* Preserve intentional visual scale/stance and unique actor seed, clearing transients. */
    scale  = a->scale;
    stance = a->stance;
    seed   = a->seed;
    mk_anim_state_init(a, px, py, hp, yaw_rad, seed);
    a->scale       = (scale > 0.05f) ? scale : 1.0f;
    a->stance      = stance;
    a->active_clip = (stance == MK_STANCE_AIM) ? MK_ANIM_AIM :
                     ((stance == MK_STANCE_COMBAT) ? MK_ANIM_IDLE_COMBAT : MK_ANIM_IDLE_CALM);
    a->packed_ext  = mk_pack_anim2(0.0f, 0.0f, a->active_clip, a->stride_q, a->macro_phase);
    a->initialized = 2u;
}

void mk_anim_state_write_instance(const MK_AnimState *a, MK_Instance *out) {
    if (!a || !out || a->initialized == 0u) return;
    out->height_q8 = a->packed_h;
    out->entity_id = a->packed_ext;
}

static int mk_anim_world_id_valid(const MK_World *w, uint32_t id) {
    return w && w->anim && id < w->entity_count && id < w->cfg.max_entities;
}

void mk_anim_set_stance(MK_World *w, uint32_t id, uint8_t stance) {
    if (mk_anim_world_id_valid(w, id)) mk_anim_state_set_stance(&w->anim[id], stance);
}

void mk_anim_set_aim(MK_World *w, uint32_t id, float aim_yaw_rad) {
    if (mk_anim_world_id_valid(w, id)) mk_anim_state_set_aim(&w->anim[id], aim_yaw_rad);
}

void mk_anim_set_scale(MK_World *w, uint32_t id, float scale) {
    if (mk_anim_world_id_valid(w, id)) mk_anim_state_set_scale(&w->anim[id], scale);
}

void mk_anim_trigger(MK_World *w, uint32_t id, uint8_t clip_id, float duration_sec) {
    if (mk_anim_world_id_valid(w, id)) mk_anim_state_trigger(&w->anim[id], clip_id, duration_sec);
}

void mk_anim_snap_pose(MK_World *w, uint32_t id) {
    if (mk_anim_world_id_valid(w, id)) {
        if (w->anim[id].seed == 0u) w->anim[id].seed = id + 1u;
        mk_anim_state_snap(&w->anim[id], w->px[id], w->py[id], w->hp[id], w->yaw[id]);
    }
}

void mk_anim_state_update(MK_AnimState *a, uint16_t mid, uint8_t team, uint8_t fl,
                          float px, float py, float hp, float yaw_rad, float dt) {
        int is_hum, is_cre, is_acrobatic;
        float dx, dy, ds2, ds, inst_spd, prev_spd, aim, sc;
        float pivot_w = 0.0f, act_t01 = 0.0f;
        float abs_sin_ma = 0.0f;
        uint8_t clip = MK_ANIM_IDLE_CALM;
        uint8_t legacy_act = 0u;

        if (!a) return;
        if (dt < 0.0f) dt = 0.0f;
        if (dt > 0.10f) dt = 0.10f;
        if ((fl & (MK_ENT_ACTIVE | MK_ENT_ALIVE)) != (MK_ENT_ACTIVE | MK_ENT_ALIVE)) return;
        if (team == MK_TEAM_PROJECTILE) return;
        is_hum = mk_mesh_is_humanoid(mid);
        is_cre = !is_hum && mk_mesh_is_creature(mid);
        if (!is_hum && !is_cre) return;

        if (a->scale < 0.05f) a->scale = 1.0f;
        sc = a->scale;

        if (a->initialized < 2u) {
            float y0 = a->aim_override ? a->aim_yaw : yaw_rad;
            a->prev_px        = px;
            a->prev_py        = py;
            a->prev_hp        = hp;
            a->move_yaw       = y0;
            a->prev_move_yaw  = y0;
            a->turn_bank      = 0.0f;
            a->legs_yaw       = y0;
            a->aim_yaw        = y0;
            a->smooth_aim_yaw = y0;
            a->torso_twist    = 0.0f;
            a->move_angle     = 0.0f;
            a->stride_q       = 6u;
            a->initialized    = 2u;
        }

        /* Automatic hit-flinch when entity takes damage */
        if (hp < a->prev_hp - 0.5f && a->action_clip == 0u) {
            mk_anim_state_trigger(a, MK_ANIM_FLINCH, 0.26f);
        }
        a->prev_hp = hp;

        /* True planar world displacement (works for both velocity-driven and position-driven games) */
        dx  = px - a->prev_px;
        dy  = py - a->prev_py;
        ds2 = dx * dx + dy * dy;
        ds  = (ds2 > 1e-10f) ? sqrtf(ds2) : 0.0f;
        a->prev_px = px;
        a->prev_py = py;

        aim = a->aim_override ? a->aim_yaw : yaw_rad;
        a->aim_yaw = aim;
        a->aim_override = 0u;

        if (ds > 2.2f) {
            /* Teleport / spawn warp: snap cleanly without phantom stride */
            ds = 0.0f;
            a->move_speed     = 0.0f;
            a->legs_yaw       = aim;
            a->move_yaw       = aim;
            a->prev_move_yaw  = aim;
            a->smooth_aim_yaw = aim;
            a->turn_bank      = 0.0f;
            a->climb_slope    = 0.0f;
            a->climb_target   = 0.0f;
            a->torso_twist    = 0.0f;
            a->move_angle     = 0.0f;
        }

        prev_spd = a->move_speed;
        inst_spd = (dt > 1e-4f) ? (ds / dt) : 0.0f;
        if (prev_spd > 0.0f || inst_spd >= 0.06f) {
            float rate = (inst_spd > prev_spd) ? 18.0f : 12.0f;
            a->move_speed += (inst_spd - a->move_speed) * clampf(dt * rate, 0.0f, 1.0f);
            if (a->move_speed < 0.06f && inst_spd < 0.06f) a->move_speed = 0.0f;
        }

        if (ds > 0.0015f) {
            float raw_my = atan2f(dy, dx);
            if (prev_spd < 0.22f) {
                a->move_yaw = raw_my;
                a->prev_move_yaw = raw_my;
            } else {
                a->move_yaw = mk_wrap_pi(a->move_yaw + mk_wrap_pi(raw_my - a->move_yaw) * clampf(dt * 18.0f, 0.0f, 1.0f));
            }
        }

        /* Centripetal turn-banking rate while carving turns during locomotion */
        if (a->move_speed > 0.35f && ds > 0.0015f && dt > 1e-4f) {
            float raw_turn = mk_wrap_pi(a->move_yaw - a->prev_move_yaw) / dt;
            float tgt_bank = clampf(raw_turn * 0.22f, -1.0f, 1.0f);
            a->turn_bank += (tgt_bank - a->turn_bank) * clampf(dt * 10.0f, 0.0f, 1.0f);
        } else if (a->turn_bank != 0.0f) {
            a->turn_bank += (0.0f - a->turn_bank) * clampf(dt * 8.0f, 0.0f, 1.0f);
            if (fabsf(a->turn_bank) < 0.005f) a->turn_bank = 0.0f;
        }
        a->prev_move_yaw = a->move_yaw;

        /* Smooth stair ascent (+1) / descent (-1) slope during locomotion */
        {
            float ct = (a->move_speed > 0.16f) ? a->climb_target : 0.0f;
            float rate = (fabsf(ct) > fabsf(a->climb_slope)) ? 18.0f : 11.0f;
            a->climb_slope += (ct - a->climb_slope) * clampf(dt * rate, 0.0f, 1.0f);
            if (fabsf(a->climb_slope) < 0.01f && ct == 0.0f) a->climb_slope = 0.0f;
            a->climb_target = 0.0f;
        }

        /* Advance active one-shot clip */
        if (a->action_clip != 0u) {
            a->action_t += dt;
            if (a->action_t >= a->action_dur) {
                if (a->action_clip == MK_ANIM_DIVE_COVER) a->crouch_w = 1.0f;
                a->action_clip = 0u;
                a->action_t    = 0.0f;
                a->action_dur  = 0.0f;
            } else {
                act_t01 = clampf(a->action_t / (a->action_dur > 1e-4f ? a->action_dur : 0.1f), 0.0f, 1.0f);
            }
        }

        /* Per-actor individualized breathing & slow ~12s posture/gaze rhythm */
        {
            float idle_rate  = 0.27f + (float)((a->seed * 37u) & 31u) * (0.14f / 31.0f);
            float macro_rate = 0.068f + (float)((a->seed * 53u) & 15u) * (0.028f / 15.0f);
            a->idle_phase  = mk_frac01(a->idle_phase + dt * idle_rate);
            a->macro_phase = mk_frac01(a->macro_phase + dt * macro_rate);
        }

        if (is_cre) {
            /* Distance-locked creature locomotion (Astral Breach bugs & brutes, Snowball Yeti) */
            float L_cre = (mid == MK_MESH_ALIEN_BRUTE ? 1.45f : 1.05f) * sc;
            float amp01 = clampf(a->move_speed * (1.0f / 2.2f), 0.0f, 1.0f);
            uint8_t act2 = (a->action_clip == MK_ANIM_MELEE) ? 1u : ((a->action_clip == MK_ANIM_DASH) ? 3u : 0u);
            if (ds > 1e-5f) {
                a->gait_phase = mk_frac01(a->gait_phase + ds / L_cre);
            }
            a->legs_yaw       = aim;
            a->smooth_aim_yaw = aim;
            a->torso_twist    = 0.0f;
            a->move_angle     = 0.0f;
            a->stride_q       = 6u;
            a->active_clip    = (a->action_clip != 0u) ? a->action_clip : (amp01 > 0.1f ? MK_ANIM_JOG : MK_ANIM_IDLE_COMBAT);
            {
                float ph = (act2 == 1u) ? act_t01 : (amp01 > 0.08f ? a->gait_phase : a->idle_phase);
                uint8_t ph8 = (uint8_t)((uint32_t)(ph * 256.0f) & 255u);
                uint8_t amp6 = (uint8_t)(clampf(act2 == 1u ? 1.0f : (amp01 > 0.06f ? amp01 : 0.10f), 0.0f, 1.0f) * 63.0f + 0.5f);
                a->packed_h   = mk_pack_anim(ph8, amp6, act2);
                a->packed_ext = mk_pack_anim2(0.0f, 0.0f, a->active_clip, a->stride_q,
                                              (a->action_clip != 0u) ? act_t01 : a->macro_phase);
            }
            return;
        }

        /* Damped natural head/torso follow (smooth organic glances in calm, crisp in combat/aim) */
        {
            float aim_rate = (a->action_clip != 0u || a->stance == MK_STANCE_AIM || a->stance == MK_STANCE_COMBAT)
                ? 22.0f
                : ((a->move_speed > 0.16f) ? 14.0f : 8.5f);
            a->smooth_aim_yaw = mk_wrap_pi(
                a->smooth_aim_yaw + mk_wrap_pi(aim - a->smooth_aim_yaw) * clampf(dt * aim_rate, 0.0f, 1.0f));
        }

        is_acrobatic = (a->action_clip == MK_ANIM_DASH ||
                        a->action_clip == MK_ANIM_DIVE_COVER ||
                        a->action_clip == MK_ANIM_VAULT) ? 1 : 0;

        /* ---- Humanoid Biomechanics: Independent Lower-Body Gait + Upper-Body Aim / Calm Look ---- */
        if (is_acrobatic) {
            /* Headfirst dive, ukemi roll, and vault ALWAYS orient body headfirst along travel vector! */
            float travel_yaw = (ds > 0.001f || a->move_speed > 0.15f) ? a->move_yaw : yaw_rad;
            a->legs_yaw    = mk_wrap_pi(a->legs_yaw + mk_wrap_pi(travel_yaw - a->legs_yaw) * clampf(dt * 28.0f, 0.0f, 1.0f));
            a->move_angle  = 0.0f;
            a->torso_twist = (act_t01 > 0.72f)
                ? clampf(mk_wrap_pi(aim - a->legs_yaw) * ((act_t01 - 0.72f) * (1.0f / 0.28f)), -1.45f, 1.45f)
                : 0.0f;
        } else if (a->move_speed > 0.16f) {
            float diff = mk_wrap_pi(a->move_yaw - aim);
            float adiff = fabsf(diff);
            float legs_tgt, legs_rate;
            if (adiff <= 1.05f) {
                /* Forward / diagonal movement: legs align along travel, torso/head tracks aim */
                legs_tgt  = a->move_yaw;
                legs_rate = 14.0f;
            } else if (adiff <= 2.20f) {
                /* Lateral strafe: hips angle gently into strafe while torso stays locked on target */
                legs_tgt  = mk_wrap_pi(aim + (diff > 0.0f ? 0.42f : -0.42f));
                legs_rate = 12.0f;
            } else {
                /* Backpedal: legs face threat so knees bend forward while feet step cleanly backward */
                legs_tgt  = aim;
                legs_rate = 12.0f;
            }
            a->legs_yaw    = mk_wrap_pi(a->legs_yaw + mk_wrap_pi(legs_tgt - a->legs_yaw) * clampf(dt * legs_rate, 0.0f, 1.0f));
            a->move_angle  = mk_wrap_pi(a->move_yaw - a->legs_yaw);
            a->torso_twist = clampf(mk_wrap_pi(a->smooth_aim_yaw - a->legs_yaw), -1.45f, 1.45f);
            abs_sin_ma     = fabsf(sinf(a->move_angle));
        } else {
            /* Standing idle: combat deadzone +/-41 deg; calm exploration allows wider +/-50 deg head glance! */
            float deadzone = (a->stance == MK_STANCE_CALM) ? 0.88f : 0.72f;
            float tw = mk_wrap_pi(aim - a->legs_yaw);
            float atw = fabsf(tw);
            if (atw > deadzone) {
                float step_a = tw * clampf(dt * 8.5f, 0.0f, 1.0f);
                a->legs_yaw   = mk_wrap_pi(a->legs_yaw + step_a);
                a->gait_phase = mk_frac01(a->gait_phase + fabsf(step_a) * 0.24f);
                pivot_w       = clampf((atw - (deadzone - 0.07f)) * (1.0f / 0.55f), 0.0f, 1.0f);
            }
            a->move_angle  = 0.0f;
            a->torso_twist = clampf(mk_wrap_pi(a->smooth_aim_yaw - a->legs_yaw), -1.45f, 1.45f);
        }

        /* Distance-locked zero-slip stride quantization: CPU & GPU use the EXACT same L_cycle! */
        if (a->move_speed > 0.16f || ds > 1e-5f) {
            int is_strafe = (a->move_speed > 0.16f && abs_sin_ma > 0.58f && fabsf(a->move_angle) < 2.25f);
            float target_L = is_strafe
                ? clampf(0.76f + 0.036f * a->move_speed, 0.76f, 0.96f)
                : clampf(0.76f + 0.072f * a->move_speed, 0.76f, 1.36f);
            int sq = (int)floorf((target_L - 0.76f) * 25.0f + 0.5f);
            float L_cycle;
            if (sq < 0) sq = 0; else if (sq > 15) sq = 15;
            a->stride_q = (uint8_t)sq;
            L_cycle = mk_anim_stride_cycle(a->stride_q) * sc;
            if (ds > 1e-5f && !is_acrobatic) {
                a->gait_phase = mk_frac01(a->gait_phase + ds / L_cycle);
            } else if (ds <= 1e-5f && a->move_speed < 0.55f && !is_acrobatic) {
                /* Braking to standstill: gently plant trailing foot at nearest double-support */
                float nearest = (a->gait_phase < 0.25f) ? 0.0f : ((a->gait_phase < 0.75f) ? 0.5f : 1.0f);
                a->gait_phase = mk_frac01(a->gait_phase + (nearest - a->gait_phase) * clampf(dt * 9.0f, 0.0f, 1.0f));
            }
        } else {
            a->stride_q = 0u;
        }

        /* Smooth tactical crouch / cover blend (deep under cover AND crouched during battle movement!) */
        {
            float c_goal = 0.0f;
            int in_cov = (fl & MK_ENT_IN_COVER) ? 1 : 0;
            int full_cov = (fl & MK_ENT_FULL_COVER) ? 1 : 0;
            if (a->stance == MK_STANCE_CROUCH) {
                c_goal = (a->move_speed < 0.35f) ? 1.0f : 0.86f;
            } else if (a->stance == MK_STANCE_COMBAT) {
                if (a->move_speed >= 0.16f) {
                    c_goal = 0.76f; /* Crouched combat stalk during firefights */
                } else if (in_cov) {
                    c_goal = full_cov ? 0.78f : 0.98f; /* Deep hunker beneath low cover */
                }
            } else if (a->stance == MK_STANCE_AIM) {
                if (in_cov) c_goal = full_cov ? 0.52f : 0.72f; /* Crouched cover peek-aim */
                else if (a->move_speed >= 0.16f) c_goal = 0.62f;
            }
            if (c_goal != a->crouch_w) {
                a->crouch_w += (c_goal - a->crouch_w) * clampf(dt * 12.0f, 0.0f, 1.0f);
                if (a->crouch_w < 0.01f && c_goal == 0.0f) a->crouch_w = 0.0f;
            }
        }

        /* Resolve active clip */
        if (a->action_clip != 0u) {
            clip = a->action_clip;
        } else if (a->crouch_w > 0.32f && a->move_speed < 0.25f && a->stance != MK_STANCE_AIM) {
            clip = MK_ANIM_CROUCH;
            act_t01 = a->crouch_w;
        } else if (a->move_speed > 0.16f) {
            if (fabsf(a->move_angle) > 2.20f)             clip = MK_ANIM_BACKPEDAL;
            else if (abs_sin_ma > 0.58f)                  clip = MK_ANIM_STRAFE;
            else if (a->move_speed >= 6.4f)               clip = MK_ANIM_SPRINT;
            else if (a->move_speed >= 3.8f)               clip = MK_ANIM_JOG;
            else                                          clip = MK_ANIM_WALK;
        } else if (a->stance == MK_STANCE_AIM) {
            clip = MK_ANIM_AIM;
        } else if (a->stance == MK_STANCE_COMBAT) {
            clip = MK_ANIM_IDLE_COMBAT;
        } else {
            clip = MK_ANIM_IDLE_CALM;
        }
        a->active_clip = clip;

        /* Pack backward-compatible height_q8 + rich 32-bit packed_ext */
        {
            float move_amp = clampf(a->move_speed * (1.0f / 2.2f), 0.0f, 1.0f);
            float amp01;
            float ph_use;
            float pack_act = act_t01;
            uint8_t ph8, amp6;
            uint8_t wire_clip = clip;

            if (clip == MK_ANIM_CROUCH) {
                legacy_act = 1u;
                amp01 = a->crouch_w;
                ph_use = a->idle_phase;
            } else if (clip == MK_ANIM_DASH) {
                wire_clip  = MK_ANIM_DASH;
                legacy_act = 3u; /* Full headfirst dive + 360 diagonal ukemi roll + recovery */
                amp01 = 1.0f;
                ph_use = a->gait_phase;
            } else if (clip == MK_ANIM_DIVE_COVER) {
                wire_clip  = MK_ANIM_DASH;
                legacy_act = 1u; /* Headfirst dive straight into deep cover crouch */
                amp01 = 1.0f;
                ph_use = a->gait_phase;
            } else if (clip == MK_ANIM_VAULT) {
                wire_clip  = MK_ANIM_DASH;
                legacy_act = 2u; /* Athletic one-hand parkour vault over low cover */
                amp01 = 1.0f;
                ph_use = a->gait_phase;
            } else {
                int is_loco = (clip >= MK_ANIM_WALK && clip <= MK_ANIM_BACKPEDAL) ? 1 : 0;
                int stair_active = (is_loco && a->action_clip == 0u && fabsf(a->climb_slope) > 0.14f) ? 1 : 0;
                int crouched_active = (!stair_active && a->crouch_w > 0.34f &&
                                       (clip == MK_ANIM_WALK || clip == MK_ANIM_JOG ||
                                        clip == MK_ANIM_SPRINT || clip == MK_ANIM_STRAFE ||
                                        clip == MK_ANIM_BACKPEDAL || clip == MK_ANIM_AIM ||
                                        clip == MK_ANIM_FIRE_SNAP || clip == MK_ANIM_FIRE_BURST));
                legacy_act = stair_active ? 3u :
                             (crouched_active ? 1u :
                             ((clip == MK_ANIM_FIRE_SNAP || clip == MK_ANIM_FIRE_BURST) ? 2u : 0u));
                if (a->action_clip == 0u) {
                    if (stair_active) {
                        /* Encode stair ascent (>0.5) / descent (<0.5) in action byte */
                        pack_act = clampf(0.5f + a->climb_slope * 0.5f, 0.0f, 1.0f);
                    } else if (is_loco) {
                        /* Repurpose unused action byte during flat locomotion for centripetal turn banking */
                        pack_act = clampf(0.5f + a->turn_bank * 0.5f, 0.0f, 1.0f);
                    } else {
                        /* Repurpose unused action byte during idle/aim for slow ~12s contrapposto/gaze cycle */
                        pack_act = a->macro_phase;
                    }
                }
                if (move_amp > 0.08f) {
                    amp01 = clampf(move_amp, 0.24f, 1.0f);
                    ph_use = a->gait_phase;
                } else if (pivot_w > 0.05f) {
                    amp01 = 0.24f * pivot_w;
                    ph_use = a->gait_phase;
                } else {
                    amp01 = 4.0f / 63.0f; /* Standing feet planted; macro_phase/action_t drives upper-body life! */
                    ph_use = a->idle_phase;
                }
            }

            ph8  = (uint8_t)((uint32_t)(ph_use * 256.0f) & 255u);
            amp6 = (uint8_t)(clampf(amp01, 0.0f, 1.0f) * 63.0f + 0.5f);
            if (amp6 > 63u) amp6 = 63u;
            a->packed_h   = mk_pack_anim(ph8, amp6, legacy_act);
            a->packed_ext = mk_pack_anim2(a->torso_twist, a->move_angle, wire_clip, a->stride_q, pack_act);
        }
}

static float mk_compute_ground_slope(const MK_World *w, const MK_AnimState *a, float px, float py) {
    float dx = px - a->prev_px;
    float dy = py - a->prev_py;
    float ds2 = dx * dx + dy * dy;
    float ux, uy, z_ahead, z_behind, dz;
    if (ds2 > 1e-6f && ds2 < 4.84f) {
        float inv = 1.0f / sqrtf(ds2);
        ux = dx * inv;
        uy = dy * inv;
    } else if (a->move_speed > 0.16f) {
        ux = cosf(a->move_yaw);
        uy = sinf(a->move_yaw);
    } else {
        return 0.0f;
    }
    z_ahead  = mk_sample_ground_z(w, px + ux * 0.34f, py + uy * 0.34f);
    z_behind = mk_sample_ground_z(w, px - ux * 0.34f, py - uy * 0.34f);
    dz = z_ahead - z_behind;
    if (fabsf(dz) < 0.04f || fabsf(dz) > 0.85f) return 0.0f;
    return clampf(dz / 0.36f, -1.0f, 1.0f);
}

void mk_anim_update_all(MK_World *w, float dt) {
    uint32_t n;
    const uint8_t *fl, *tm;
    const uint16_t *mid;
    if (!w || !w->anim) return;
    n   = w->entity_count;
    fl  = w->flags;
    tm  = w->team;
    mid = w->mesh_id;
    for (uint32_t i = 0u; i < n; ++i) {
        if ((fl[i] & (MK_ENT_ACTIVE | MK_ENT_ALIVE)) != (MK_ENT_ACTIVE | MK_ENT_ALIVE)) continue;
        if (tm[i] == MK_TEAM_PROJECTILE) continue;
        if (!mk_mesh_is_humanoid(mid[i]) && !mk_mesh_is_creature(mid[i])) continue;
        if (mk_mesh_is_humanoid(mid[i])) {
            w->anim[i].climb_target = mk_compute_ground_slope(w, &w->anim[i], w->px[i], w->py[i]);
        }
        mk_anim_state_update(&w->anim[i], mid[i], tm[i], fl[i],
                             w->px[i], w->py[i], w->hp[i], w->yaw[i], dt);
    }
}

static void emit_instance_3d(
    MK_World *w,
    uint32_t id,
    float wx, float wy, float wz,
    float yaw, float radius,
    uint8_t team, uint8_t flags, uint16_t mesh_id,
    float anim_dt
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
        float out_yaw = yaw;
        uint16_t out_h = 256u;
        if (team != MK_TEAM_PROJECTILE && w->anim && id < w->cfg.max_entities &&
            (mk_mesh_is_humanoid(mesh_id) || mk_mesh_is_creature(mesh_id))) {
            if (anim_dt >= 0.0f) {
                if (mk_mesh_is_humanoid(mesh_id)) {
                    w->anim[id].climb_target = mk_compute_ground_slope(w, &w->anim[id], wx, wy);
                }
                mk_anim_state_update(&w->anim[id], mesh_id, team, flags, wx, wy, w->hp[id], yaw, anim_dt);
            }
            if (w->anim[id].initialized >= 2u) {
                out_yaw = w->anim[id].legs_yaw;
                out_h   = w->anim[id].packed_h;
                if (w->anim[id].scale > 0.05f) scale = w->anim[id].scale;
            }
        }
        inst->wx         = wx;
        inst->wy         = wy;
        inst->wz         = wz;
        inst->scale      = scale;
        inst->yaw_u16    = pack_yaw_u16(out_yaw);
        inst->mesh_id    = mesh_id;
        inst->flags_team = (uint16_t)((uint16_t)flags | ((uint16_t)team << 8));
        inst->height_q8  = out_h;
        inst->rgba_tint  = default_tint(team, flags);
        inst->entity_id  = id;
    }
}

static float apply_directional_cover_damage(const MK_World *w, uint32_t target_id,
                                             float from_x, float from_y, float dmg) {
    int dir = -1;
    int tier = mk_cover_tier_toward(w, w->px[target_id], w->py[target_id], from_x, from_y, &dir);
    (void)dir;
    if (tier == 2) return dmg * 0.5f;
    if (tier == 1) return dmg * 0.75f;
    return dmg;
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

    /* Update zero-slip biomechanical animation state eagerly for normal scenes (<=256);
     * massive crowds (>256) update cold MK_AnimState lazily only for frustum-visible entities. */
    if (n <= 256u) {
        mk_anim_update_all(w, dt);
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
        /* Hoist cold projectile metadata out of the hot 3x3 neighbor loop */
        uint32_t p_owner = UINT32_MAX;
        float    p_dmg   = 0.0f;
        uint8_t  p_owner_team = 0u;

        if (cell == UINT32_MAX) continue;
        x  = px[i];
        y  = py[i];
        z  = pz[i];
        ri = radius[i];
        tm = team[i];
        cx0 = (int32_t)(cell % gw);
        cy0 = (int32_t)(cell / gw);
        if (tm == MK_TEAM_PROJECTILE) {
            const MK_UnitCold *ci = &w->cold[i];
            p_owner = ci->owner_id;
            p_dmg   = ci->damage;
            if (p_owner != UINT32_MAX && p_owner < n) p_owner_team = team[p_owner];
        }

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
                        if (p_owner != UINT32_MAX && p_owner < n && (j == p_owner || tj == p_owner_team)) continue;
                        dx = px[j] - x;
                        dy = py[j] - y;
                        min_d = ri + radius[j];
                        d2 = dx * dx + dy * dy;
                        if (d2 <= min_d * min_d) {
                            float dmg = p_dmg;
                            float from_x = (p_owner != UINT32_MAX && p_owner < n) ? px[p_owner] : (x - vx[i]);
                            float from_y = (p_owner != UINT32_MAX && p_owner < n) ? py[p_owner] : (y - vy[i]);
                            dmg = apply_directional_cover_damage(w, j, from_x, from_y, dmg);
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
        fl &= (uint8_t)~MK_ENT_VISIBLE;
        if (tm == MK_TEAM_SQUAD || mk_bitset_test(w->visible_bits, tile_idx)) {
            fl |= MK_ENT_VISIBLE;
            ++vis_ents;
            emit_instance_3d(w, i, x, y, z, yaw[i], ri, tm, fl, mesh_id[i], (n > 256u) ? dt : -1.0f);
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
                        uint32_t owner = e->cold.owner_id;
                        if (o->team == MK_TEAM_PROJECTILE || !(o->flags & MK_ENT_ALIVE)) continue;
                        if (owner != UINT32_MAX && owner < n && (j == owner || o->team == ents[owner].team)) continue;
                        dx = o->px - e->px; dy = o->py - e->py;
                        min_d = e->radius + o->radius;
                        d2 = dx * dx + dy * dy;
                        if (d2 <= min_d * min_d) {
                            float dmg = e->cold.damage;
                            float from_x = (owner != UINT32_MAX && owner < n) ? ents[owner].px : (e->px - e->vx);
                            float from_y = (owner != UINT32_MAX && owner < n) ? ents[owner].py : (e->py - e->vy);
                            dmg = apply_directional_cover_damage(w, j, from_x, from_y, dmg);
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
        e->flags &= (uint8_t)~MK_ENT_VISIBLE;
        if (e->team == MK_TEAM_SQUAD || mk_bitset_test(w->visible_bits, tile_idx)) {
            e->flags |= MK_ENT_VISIBLE;
            ++vis_ents;
            emit_instance_3d(w, i, e->px, e->py, e->pz, e->yaw, e->radius, e->team, e->flags, e->mesh_id, -1.0f);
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

/* =========================================================================
 * DETERMINISTIC 3D LoS, ZERO-ALLOC STAMPED A*, & TACTICAL COMBAT (Issue #9)
 * ========================================================================= */

static uint32_t tac_rng_next(uint32_t *state) {
    uint32_t x = (*state == 0u) ? 0x6D2B79F5u : *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static int is_tile_walkable(const MK_World *w, int32_t tx, int32_t ty) {
    uint8_t t = mk_get_tile(w, tx, ty);
    return ((t & MK_TILE_WALKABLE) && !(t & (MK_TILE_LOW_COVER | MK_TILE_HIGH_COVER))) ? 1 : 0;
}

static int tile_occupied_by_other(const MK_World *w, int32_t tx, int32_t ty, uint32_t ignore_id) {
    for (uint32_t i = 0u; i < w->entity_count; ++i) {
        if (i == ignore_id) continue;
        if (!(w->flags[i] & MK_ENT_ALIVE)) continue;
        if (w->team[i] != MK_TEAM_SQUAD && w->team[i] != MK_TEAM_ENEMY) continue;
        if ((int32_t)w->px[i] == tx && (int32_t)w->py[i] == ty) return 1;
    }
    return 0;
}

int mk_has_los_3d(const MK_World *w, float x0, float y0, float z0, float x1, float y1, float z1) {
    int32_t ix0 = (int32_t)x0, iy0 = (int32_t)y0;
    int32_t ix1 = (int32_t)x1, iy1 = (int32_t)y1;
    int32_t adx = ix1 >= ix0 ? (ix1 - ix0) : (ix0 - ix1);
    int32_t ady = iy1 >= iy0 ? (iy1 - iy0) : (iy0 - iy1);
    int32_t sx  = ix0 < ix1 ? 1 : -1;
    int32_t sy  = iy0 < iy1 ? 1 : -1;
    int32_t err = adx - ady;
    int32_t cx = ix0, cy = iy0;
    int32_t steps_total = adx > ady ? adx : ady;
    int32_t step = 0;
    float ez0 = z0 + 1.45f, ez1 = z1 + 1.45f;
    uint32_t mw = w->cfg.map_w, mh = w->cfg.map_h;

    if (steps_total == 0) return 1;
    for (;;) {
        if (!(cx == ix0 && cy == iy0) && !(cx == ix1 && cy == iy1)) {
            if (cx < 0 || cy < 0 || cx >= (int32_t)mw || cy >= (int32_t)mh) return 0;
            {
                uint32_t idx = (uint32_t)cy * mw + (uint32_t)cx;
                uint8_t tile = w->tiles[idx];
                if (tile & MK_TILE_HIGH_COVER) {
                    float t = (float)step / (float)steps_total;
                    float ray_z = ez0 + (ez1 - ez0) * t;
                    float top_z = w->tile_height[idx] + 2.4f;
                    if (top_z > ray_z) return 0;
                }
            }
        }
        if (cx == ix1 && cy == iy1) break;
        {
            int32_t e2 = err * 2;
            if (e2 > -ady) { err -= ady; cx += sx; }
            if (e2 <  adx) { err += adx; cy += sy; }
        }
        ++step;
    }
    return 1;
}

static void pf_heap_push(MK_World *w, uint32_t *heap_len, uint32_t tid, float f) {
    uint32_t i = (*heap_len)++;
    w->pf_heap[i]   = tid;
    w->pf_heap_f[i] = f;
    while (i > 0u) {
        uint32_t p = (i - 1u) >> 1;
        if (w->pf_heap_f[p] <= w->pf_heap_f[i]) break;
        {
            uint32_t ti = w->pf_heap[p]; float tf = w->pf_heap_f[p];
            w->pf_heap[p] = w->pf_heap[i]; w->pf_heap_f[p] = w->pf_heap_f[i];
            w->pf_heap[i] = ti;            w->pf_heap_f[i] = tf;
        }
        i = p;
    }
}

static uint32_t pf_heap_pop(MK_World *w, uint32_t *heap_len) {
    uint32_t top = w->pf_heap[0];
    uint32_t n = --(*heap_len);
    if (n > 0u) {
        uint32_t i = 0u;
        w->pf_heap[0]   = w->pf_heap[n];
        w->pf_heap_f[0] = w->pf_heap_f[n];
        for (;;) {
            uint32_t l = (i << 1) + 1u, r = l + 1u, m = i;
            if (l < n && w->pf_heap_f[l] < w->pf_heap_f[m]) m = l;
            if (r < n && w->pf_heap_f[r] < w->pf_heap_f[m]) m = r;
            if (m == i) break;
            {
                uint32_t ti = w->pf_heap[m]; float tf = w->pf_heap_f[m];
                w->pf_heap[m] = w->pf_heap[i]; w->pf_heap_f[m] = w->pf_heap_f[i];
                w->pf_heap[i] = ti;            w->pf_heap_f[i] = tf;
            }
            i = m;
        }
    }
    return top;
}

static float pf_octile_h(int32_t x, int32_t y, int32_t gx, int32_t gy) {
    float dx = (float)(gx >= x ? (gx - x) : (x - gx));
    float dy = (float)(gy >= y ? (gy - y) : (y - gy));
    float mn = dx < dy ? dx : dy;
    float mx = dx > dy ? dx : dy;
    return (mx - mn) + mn * 1.41421356f;
}

int mk_can_vault_between(const MK_World *w, int32_t ax, int32_t ay, int32_t bx, int32_t by) {
    int32_t dx, dy, mx, my;
    uint8_t mid;
    float ha, hm, hb;
    if (!w) return 0;
    dx = bx - ax; dy = by - ay;
    if (!((dx == 2 && dy == 0) || (dx == -2 && dy == 0) ||
          (dx == 0 && dy == 2) || (dx == 0 && dy == -2))) {
        return 0;
    }
    if (!is_tile_walkable(w, ax, ay) || !is_tile_walkable(w, bx, by)) return 0;
    mx = ax + dx / 2; my = ay + dy / 2;
    mid = mk_get_tile(w, mx, my);
    if (!(mid & MK_TILE_VAULTABLE) || !(mid & MK_TILE_LOW_COVER) || (mid & MK_TILE_HIGH_COVER)) {
        return 0;
    }
    ha = mk_get_tile_height(w, ax, ay);
    hm = mk_get_tile_height(w, mx, my);
    hb = mk_get_tile_height(w, bx, by);
    if (fabsf(hm - ha) > MK_MAX_STEP_HEIGHT || fabsf(hb - hm) > MK_MAX_STEP_HEIGHT ||
        fabsf(hb - ha) > MK_MAX_STEP_HEIGHT) {
        return 0;
    }
    return 1;
}

uint32_t mk_find_path(MK_World *w, int32_t sx, int32_t sy, int32_t gx, int32_t gy,
                      int32_t *out_xy, uint32_t max_steps, float *out_cost) {
    static const int8_t DX[8] = {  1, -1,  0,  0,  1, -1,  1, -1 };
    static const int8_t DY[8] = {  0,  0,  1, -1,  1,  1, -1, -1 };
    uint32_t mw = w->cfg.map_w, mh = w->cfg.map_h;
    uint32_t start_id, goal_id, heap_len = 0u, gen;
    int found = 0;

    if (out_cost) *out_cost = 0.0f;
    if (!w || !is_tile_walkable(w, sx, sy) || !is_tile_walkable(w, gx, gy)) return 0u;
    if (sx == gx && sy == gy) return 0u;

    gen = ++w->pf_gen;
    if (gen == 0u) {
        memset(w->pf_seen,   0, (size_t)w->map_tiles * sizeof(uint32_t));
        memset(w->pf_closed, 0, (size_t)w->map_tiles * sizeof(uint32_t));
        gen = w->pf_gen = 1u;
    }

    start_id = (uint32_t)sy * mw + (uint32_t)sx;
    goal_id  = (uint32_t)gy * mw + (uint32_t)gx;

    w->pf_seen[start_id]   = gen;
    w->pf_g[start_id]      = 0.0f;
    w->pf_parent[start_id] = start_id;
    pf_heap_push(w, &heap_len, start_id, pf_octile_h(sx, sy, gx, gy));

    while (heap_len > 0u) {
        uint32_t cur = pf_heap_pop(w, &heap_len);
        int32_t cx, cy;
        float cur_h, cur_g;
        if (w->pf_closed[cur] == gen) continue;
        w->pf_closed[cur] = gen;
        if (cur == goal_id) { found = 1; break; }

        cx = (int32_t)(cur % mw);
        cy = (int32_t)(cur / mw);
        cur_h = w->tile_height[cur];
        cur_g = w->pf_g[cur];

        for (int d = 0; d < 8; ++d) {
            int32_t nx = cx + DX[d];
            int32_t ny = cy + DY[d];
            uint32_t nid;
            float nh, step_len, move_mul, ng;
            if (nx < 0 || ny < 0 || nx >= (int32_t)mw || ny >= (int32_t)mh) continue;
            if (!is_tile_walkable(w, nx, ny)) {
                /* Cardinal 2-tile athletic vault over waist-high MK_TILE_VAULTABLE low cover */
                if (d < 4) {
                    int32_t vx = cx + DX[d] * 2;
                    int32_t vy = cy + DY[d] * 2;
                    if (vx >= 0 && vy >= 0 && vx < (int32_t)mw && vy < (int32_t)mh &&
                        mk_can_vault_between(w, cx, cy, vx, vy)) {
                        uint32_t vid = (uint32_t)vy * mw + (uint32_t)vx;
                        if (w->pf_closed[vid] != gen) {
                            float v_mul = (w->tiles[vid] & MK_TILE_DIFFICULT) ? 1.5f : 1.0f;
                            float vng = cur_g + 2.15f * v_mul;
                            if (w->pf_seen[vid] != gen || vng < w->pf_g[vid]) {
                                w->pf_seen[vid]   = gen;
                                w->pf_g[vid]      = vng;
                                w->pf_parent[vid] = cur;
                                pf_heap_push(w, &heap_len, vid, vng + pf_octile_h(vx, vy, gx, gy));
                            }
                        }
                    }
                }
                continue;
            }
            if (d >= 4) {
                /* Forbid diagonal corner-cutting across cover/walls */
                if (!is_tile_walkable(w, cx + DX[d], cy) || !is_tile_walkable(w, cx, cy + DY[d])) {
                    continue;
                }
            }
            nid = (uint32_t)ny * mw + (uint32_t)nx;
            if (w->pf_closed[nid] == gen) continue;
            nh = w->tile_height[nid];
            if (fabsf(nh - cur_h) > MK_MAX_STEP_HEIGHT) continue;

            step_len = (d < 4) ? 1.0f : 1.41421356f;
            move_mul = (w->tiles[nid] & MK_TILE_DIFFICULT) ? 2.0f : 1.0f;
            ng = cur_g + step_len * move_mul;

            if (w->pf_seen[nid] != gen || ng < w->pf_g[nid]) {
                w->pf_seen[nid]   = gen;
                w->pf_g[nid]      = ng;
                w->pf_parent[nid] = cur;
                pf_heap_push(w, &heap_len, nid, ng + pf_octile_h(nx, ny, gx, gy));
            }
        }
    }

    if (!found) return 0u;
    if (out_cost) *out_cost = w->pf_g[goal_id];

    {
        uint32_t len = 0u, cur = goal_id;
        while (cur != start_id) {
            cur = w->pf_parent[cur];
            ++len;
        }
        if (out_xy && len <= max_steps) {
            uint32_t idx = len;
            cur = goal_id;
            while (cur != start_id) {
                --idx;
                out_xy[idx * 2u + 0u] = (int32_t)(cur % mw);
                out_xy[idx * 2u + 1u] = (int32_t)(cur / mw);
                cur = w->pf_parent[cur];
            }
            return len;
        }
        return (out_xy == NULL) ? len : 0u;
    }
}

uint8_t mk_cover_direction_mask(const MK_World *w, int32_t tx, int32_t ty) {
    static const int8_t OX[4] = { 1, -1, 0, 0 };
    static const int8_t OY[4] = { 0, 0, 1, -1 };
    uint8_t mask = 0u;
    if (!w) return 0u;
    for (int d = 0; d < 4; ++d) {
        uint8_t tile = mk_get_tile(w, tx + OX[d], ty + OY[d]);
        if (tile & (MK_TILE_LOW_COVER | MK_TILE_HIGH_COVER)) mask |= (uint8_t)(1u << d);
    }
    return mask;
}

int mk_cover_tier_toward(const MK_World *w, float target_x, float target_y,
                         float from_x, float from_y, int *out_dir) {
    static const int8_t OX[4] = { 1, -1, 0, 0 };
    static const int8_t OY[4] = { 0, 0, 1, -1 };
    int32_t tx = (int32_t)floorf(target_x), ty = (int32_t)floorf(target_y);
    float dx = from_x - target_x, dy = from_y - target_y;
    float dist = sqrtf(dx * dx + dy * dy);
    int best = 0, best_dir = -1;
    if (out_dir) *out_dir = -1;
    if (!w) return 0;
    for (int d = 0; d < 4; ++d) {
        uint8_t tile = mk_get_tile(w, tx + OX[d], ty + OY[d]);
        int tier = (tile & MK_TILE_HIGH_COVER) ? 2 : ((tile & MK_TILE_LOW_COVER) ? 1 : 0);
        if (tier > best && dist > 1e-4f &&
            (dx * (float)OX[d] + dy * (float)OY[d]) / dist > 0.35f) {
            best = tier;
            best_dir = d;
        }
    }
    if (out_dir) *out_dir = best_dir;
    return best;
}

int mk_shot_los(const MK_World *w, float ax, float ay, float az,
                float tx, float ty, float tz, float *out_muzzle_x, float *out_muzzle_y,
                int *out_lean_dir) {
    static const int8_t OX[4] = { 1, -1, 0, 0 };
    static const int8_t OY[4] = { 0, 0, 1, -1 };
    float dx, dy, dist, px, py;
    int32_t ax0, ay0, tx0, ty0;
    int adjacent_full = 0;

    if (out_muzzle_x) *out_muzzle_x = ax;
    if (out_muzzle_y) *out_muzzle_y = ay;
    if (out_lean_dir) *out_lean_dir = 0;
    if (!w) return 0;
    if (mk_has_los_3d(w, ax, ay, az, tx, ty, tz)) return 1;

    /* Direct fire is blocked. Only a shooter next to full cover may lean around it. */
    ax0 = (int32_t)floorf(ax); ay0 = (int32_t)floorf(ay);
    tx0 = (int32_t)floorf(tx); ty0 = (int32_t)floorf(ty);
    for (int d = 0; d < 4; ++d) {
        if (mk_get_tile(w, ax0 + OX[d], ay0 + OY[d]) & MK_TILE_HIGH_COVER) {
            adjacent_full = 1;
            break;
        }
    }
    if (!adjacent_full) return 0;

    dx = tx - ax; dy = ty - ay;
    dist = sqrtf(dx * dx + dy * dy);
    if (dist < 1.0f) return 0;
    px = -dy / dist; py = dx / dist;
    for (int side_idx = 0; side_idx < 2; ++side_idx) {
        int side = (side_idx == 0) ? 1 : -1;
        for (int reach_idx = 0; reach_idx < 2; ++reach_idx) {
            float reach = (reach_idx == 0) ? 0.70f : 1.10f;
            float mx = ax + px * (float)side * reach;
            float my = ay + py * (float)side * reach;
            int32_t mx0 = (int32_t)floorf(mx), my0 = (int32_t)floorf(my);
            if (mx0 == tx0 && my0 == ty0) continue;
            if (!is_tile_walkable(w, mx0, my0)) continue;
            if (mk_has_los_3d(w, mx, my, az, tx, ty, tz)) {
                if (out_muzzle_x) *out_muzzle_x = mx;
                if (out_muzzle_y) *out_muzzle_y = my;
                if (out_lean_dir) *out_lean_dir = side;
                return 1;
            }
        }
    }
    return 0;
}

int mk_calc_shot_preview(const MK_World *w, uint32_t attacker_id, uint32_t target_id, MK_ShotPreview *out) {
    float dx, dy, dist, dz, chance, dmg;
    float muzzle_x, muzzle_y;
    int32_t tx, ty;
    int best_cover = 0, any_cover = 0, cover_dir = -1, lean_dir = 0;

    if (!w || !out) return 0;
    memset(out, 0, sizeof(*out));
    if (attacker_id >= w->entity_count || target_id >= w->entity_count || attacker_id == target_id) return 0;
    if (!(w->flags[attacker_id] & MK_ENT_ALIVE) || !(w->flags[target_id] & MK_ENT_ALIVE)) return 0;
    if (w->team[attacker_id] == w->team[target_id]) return 0;
    if (w->team[attacker_id] != MK_TEAM_SQUAD && w->team[attacker_id] != MK_TEAM_ENEMY) return 0;
    if (w->team[target_id]   != MK_TEAM_SQUAD && w->team[target_id]   != MK_TEAM_ENEMY) return 0;

    dx = w->px[attacker_id] - w->px[target_id];
    dy = w->py[attacker_id] - w->py[target_id];
    dz = w->pz[attacker_id] - w->pz[target_id];
    dist = sqrtf(dx * dx + dy * dy);
    out->distance = dist;
    out->ap_cost  = MK_TACTICAL_AP_SHOT;
    out->in_range = (dist <= w->cold[attacker_id].weapon_range) ? 1 : 0;
    out->has_los = mk_shot_los(w, w->px[attacker_id], w->py[attacker_id], w->pz[attacker_id],
                               w->px[target_id], w->py[target_id], w->pz[target_id],
                               &muzzle_x, &muzzle_y, &lean_dir);
    out->muzzle_x = muzzle_x;
    out->muzzle_y = muzzle_y;
    out->lean_dir = lean_dir;

    /* Cover protects only from its own side; evaluate from the actual shot origin. */
    tx = (int32_t)w->px[target_id];
    ty = (int32_t)w->py[target_id];
    any_cover = (mk_cover_direction_mask(w, tx, ty) != 0u) ? 1 : 0;
    best_cover = mk_cover_tier_toward(w, w->px[target_id], w->py[target_id],
                                      muzzle_x, muzzle_y, &cover_dir);
    out->cover_tier = best_cover;
    out->cover_dir  = cover_dir;
    out->flanked    = (any_cover && best_cover == 0) ? 1 : 0;

    chance = 0.80f;
    dmg    = w->cold[attacker_id].damage;
    if (dist > w->cold[attacker_id].weapon_range * 0.5f) {
        float excess = (dist - w->cold[attacker_id].weapon_range * 0.5f) /
                       fmaxf(w->cold[attacker_id].weapon_range * 0.5f, 1.0f);
        chance -= clampf(excess, 0.0f, 1.0f) * 0.20f;
    }
    if (dz > 0.8f) {
        out->high_ground = 1;
        chance += 0.15f;
        dmg    += 2.0f;
    } else if (dz < -0.8f) {
        out->high_ground = -1;
        chance -= 0.10f;
    }
    if (best_cover == 1) chance -= 0.25f;
    else if (best_cover == 2) chance -= 0.45f;

    out->hit_chance   = clampf(chance, 0.05f, 0.95f);
    out->expected_dmg = dmg;
    out->valid        = (out->has_los && out->in_range) ? 1 : 0;
    return out->valid;
}

static void tac_update_winner(MK_World *w) {
    int squad_alive = 0, enemy_alive = 0;
    for (uint32_t i = 0u; i < w->entity_count; ++i) {
        if (!(w->flags[i] & MK_ENT_ALIVE)) continue;
        if (w->team[i] == MK_TEAM_SQUAD) squad_alive = 1;
        else if (w->team[i] == MK_TEAM_ENEMY) enemy_alive = 1;
    }
    if (!squad_alive && !enemy_alive) w->tactical.winner_team = 255u;
    else if (!enemy_alive)            w->tactical.winner_team = MK_TEAM_SQUAD;
    else if (!squad_alive)            w->tactical.winner_team = MK_TEAM_ENEMY;
    else                              w->tactical.winner_team = 0u;
}

void mk_tactical_start(MK_World *w, uint32_t seed) {
    uint32_t cnt = 0u;
    if (!w) return;
    w->cfg.mode = MK_MODE_TACTICAL;
    memset(&w->tactical, 0, sizeof(w->tactical));
    w->tactical.active      = 1u;
    w->tactical.round_index = 1u;
    w->tactical.rng_state   = seed ? seed : 0xA341316Cu;

    for (uint32_t i = 0u; i < w->entity_count && cnt < MK_MAX_TACTICAL_UNITS; ++i) {
        if (!(w->flags[i] & MK_ENT_ALIVE)) continue;
        if (w->team[i] != MK_TEAM_SQUAD && w->team[i] != MK_TEAM_ENEMY) continue;
        w->cold[i].ap = w->cold[i].max_ap;
        w->flags[i] = (uint8_t)((w->flags[i] & (uint8_t)~(MK_ENT_IN_COVER | MK_ENT_FULL_COVER)) |
                                eval_cover_flags(w, (int32_t)w->px[i], (int32_t)w->py[i]));
        w->tactical.order_ids[cnt++] = i;
    }
    /* Deterministic insertion sort: max_ap desc, squad before enemy, entity_id asc */
    for (uint32_t i = 1u; i < cnt; ++i) {
        uint32_t key = w->tactical.order_ids[i];
        int32_t j = (int32_t)i - 1;
        while (j >= 0) {
            uint32_t prev = w->tactical.order_ids[j];
            int swap = 0;
            if (w->cold[key].max_ap > w->cold[prev].max_ap) swap = 1;
            else if (w->cold[key].max_ap == w->cold[prev].max_ap &&
                     w->team[key] < w->team[prev]) swap = 1;
            else if (w->cold[key].max_ap == w->cold[prev].max_ap &&
                     w->team[key] == w->team[prev] && key < prev) swap = 1;
            if (!swap) break;
            w->tactical.order_ids[j + 1] = prev;
            --j;
        }
        w->tactical.order_ids[j + 1] = key;
    }
    w->tactical.order_count = cnt;
    w->tactical.turn_cursor = 0u;
    tac_update_winner(w);
}

uint32_t mk_tactical_active_unit(const MK_World *w) {
    if (!w || !w->tactical.active || w->tactical.order_count == 0u || w->tactical.winner_team != 0u) {
        return UINT32_MAX;
    }
    return w->tactical.order_ids[w->tactical.turn_cursor];
}

int mk_tactical_move(MK_World *w, uint32_t unit_id, int32_t gx, int32_t gy) {
    int32_t sx, sy;
    float cost = 0.0f;
    uint32_t steps;
    if (!w || !w->tactical.active || w->tactical.winner_team != 0u) return 0;
    if (mk_tactical_active_unit(w) != unit_id) return 0;
    if (!is_tile_walkable(w, gx, gy) || tile_occupied_by_other(w, gx, gy, unit_id)) return 0;

    sx = (int32_t)w->px[unit_id];
    sy = (int32_t)w->py[unit_id];
    steps = mk_find_path(w, sx, sy, gx, gy, NULL, w->map_tiles, &cost);
    if (steps == 0u || cost > w->cold[unit_id].ap + 1e-4f) return 0;

    w->yaw[unit_id]      = atan2f((float)(gy - sy), (float)(gx - sx));
    w->px[unit_id]       = (float)gx + 0.5f;
    w->py[unit_id]       = (float)gy + 0.5f;
    w->pz[unit_id]       = mk_sample_ground_z(w, w->px[unit_id], w->py[unit_id]);
    w->ent_cell[unit_id] = world_to_cell(&w->cfg, w->px[unit_id], w->py[unit_id]);
    w->cold[unit_id].ap  = fmaxf(0.0f, w->cold[unit_id].ap - cost);
    w->flags[unit_id]    = (uint8_t)((w->flags[unit_id] & (uint8_t)~(MK_ENT_IN_COVER | MK_ENT_FULL_COVER)) |
                                     eval_cover_flags(w, gx, gy));
    return 1;
}

int mk_tactical_attack(MK_World *w, uint32_t attacker_id, uint32_t target_id) {
    MK_ShotPreview pv;
    float roll;
    if (!w || !w->tactical.active || w->tactical.winner_team != 0u) return 0;
    if (mk_tactical_active_unit(w) != attacker_id) return 0;
    if (!mk_calc_shot_preview(w, attacker_id, target_id, &pv)) return 0;
    if (w->cold[attacker_id].ap + 1e-4f < pv.ap_cost) return 0;

    w->yaw[attacker_id]     = atan2f(w->py[target_id] - w->py[attacker_id],
                                     w->px[target_id] - w->px[attacker_id]);
    w->cold[attacker_id].ap = fmaxf(0.0f, w->cold[attacker_id].ap - pv.ap_cost);

    roll = (float)(tac_rng_next(&w->tactical.rng_state) & 0x00FFFFFFu) / (float)0x01000000u;
    if (roll <= pv.hit_chance) {
        w->hp[target_id] -= pv.expected_dmg;
        if (w->hp[target_id] <= 0.0f) {
            w->hp[target_id] = 0.0f;
            w->flags[target_id] &= (uint8_t)~(MK_ENT_ALIVE | MK_ENT_ACTIVE);
            push_event(w, attacker_id, target_id, pv.expected_dmg, 2u);
            tac_update_winner(w);
            return 2; /* kill */
        }
        push_event(w, attacker_id, target_id, pv.expected_dmg, 1u);
        return 1; /* hit */
    }
    push_event(w, attacker_id, target_id, 0.0f, 4u);
    return -1; /* miss (valid shot executed) */
}

int mk_tactical_end_turn(MK_World *w) {
    uint32_t cnt, tried = 0u;
    if (!w || !w->tactical.active || w->tactical.order_count == 0u) return 0;
    tac_update_winner(w);
    if (w->tactical.winner_team != 0u) return 0;

    cnt = w->tactical.order_count;
    while (tried < cnt) {
        uint32_t next_id;
        w->tactical.turn_cursor++;
        if (w->tactical.turn_cursor >= cnt) {
            w->tactical.turn_cursor = 0u;
            w->tactical.round_index++;
        }
        next_id = w->tactical.order_ids[w->tactical.turn_cursor];
        if (w->flags[next_id] & MK_ENT_ALIVE) {
            w->cold[next_id].ap = w->cold[next_id].max_ap;
            return 1;
        }
        ++tried;
    }
    return 0;
}

int mk_tactical_step_enemy_ai(MK_World *w, uint32_t unit_id) {
    int actions = 0;
    uint32_t best_target = UINT32_MAX;
    float best_score = -1.0f;
    uint32_t nearest_sq = UINT32_MAX;
    float nearest_d2 = 1e30f;

    if (!w || !w->tactical.active || w->tactical.winner_team != 0u) return 0;
    if (mk_tactical_active_unit(w) != unit_id) return 0;
    if (w->team[unit_id] != MK_TEAM_ENEMY || !(w->flags[unit_id] & MK_ENT_ALIVE)) return 0;

    for (uint32_t i = 0u; i < w->entity_count; ++i) {
        MK_ShotPreview pv;
        float dx, dy, d2;
        if (!(w->flags[i] & MK_ENT_ALIVE) || w->team[i] != MK_TEAM_SQUAD) continue;
        dx = w->px[i] - w->px[unit_id];
        dy = w->py[i] - w->py[unit_id];
        d2 = dx * dx + dy * dy;
        if (d2 < nearest_d2) { nearest_d2 = d2; nearest_sq = i; }
        if (mk_calc_shot_preview(w, unit_id, i, &pv) && w->cold[unit_id].ap >= pv.ap_cost) {
            float sc = pv.hit_chance * pv.expected_dmg;
            if (sc > best_score) { best_score = sc; best_target = i; }
        }
    }
    if (best_target != UINT32_MAX) {
        if (mk_tactical_attack(w, unit_id, best_target) != 0) ++actions;
        return actions;
    }
    if (nearest_sq == UINT32_MAX) return 0;

    /* Move toward nearest squad member preferring tiles adjacent to cover with LoS */
    {
        int32_t ux = (int32_t)w->px[unit_id], uy = (int32_t)w->py[unit_id];
        int32_t tx = (int32_t)w->px[nearest_sq], ty = (int32_t)w->py[nearest_sq];
        int32_t best_x = ux, best_y = uy;
        float best_tile_sc = -1e9f;
        float cur_dist = sqrtf(nearest_d2);
        int32_t max_r = (int32_t)fminf(w->cold[unit_id].ap, 6.0f);

        for (int32_t dy = -max_r; dy <= max_r; ++dy) {
            for (int32_t dx = -max_r; dx <= max_r; ++dx) {
                int32_t cx = ux + dx, cy = uy + dy;
                float cost = 0.0f, nd, tsc;
                uint8_t cf;
                if (cx == ux && cy == uy) continue;
                if (!is_tile_walkable(w, cx, cy) || tile_occupied_by_other(w, cx, cy, unit_id)) continue;
                if (mk_find_path(w, ux, uy, cx, cy, NULL, w->map_tiles, &cost) == 0u) continue;
                if (cost > w->cold[unit_id].ap + 1e-4f) continue;

                nd = sqrtf((float)((tx - cx) * (tx - cx) + (ty - cy) * (ty - cy)));
                tsc = (cur_dist - nd) * 2.0f;
                cf = eval_cover_flags(w, cx, cy);
                if (cf & MK_ENT_FULL_COVER) tsc += 3.0f;
                else if (cf & MK_ENT_IN_COVER) tsc += 2.0f;
                if (mk_has_los_3d(w, (float)cx + 0.5f, (float)cy + 0.5f, mk_get_tile_height(w, cx, cy),
                                  w->px[nearest_sq], w->py[nearest_sq], w->pz[nearest_sq]) &&
                    nd <= w->cold[unit_id].weapon_range &&
                    (w->cold[unit_id].ap - cost) >= MK_TACTICAL_AP_SHOT) {
                    tsc += 8.0f;
                }
                if (tsc > best_tile_sc) { best_tile_sc = tsc; best_x = cx; best_y = cy; }
            }
        }
        if ((best_x != ux || best_y != uy) && mk_tactical_move(w, unit_id, best_x, best_y)) {
            ++actions;
            if (mk_tactical_attack(w, unit_id, nearest_sq) != 0) ++actions;
        }
    }
    return actions;
}
