#ifndef MONOKERNEL_H
#define MONOKERNEL_H

/*
 * Monokernel Iso Engine — Freestanding C99 3D Core ABI
 *
 * Principles:
 *   1. Zero heap allocation after mk_world_init() — caller owns the backing slab.
 *   2. Hot/cold SoA split — movement, collision, spatial grid, LoS/FoW, and 3D culling
 *      never touch cold RPG metadata.
 *   3. Right-handed Z-up 3D world (X=east, Y=north, Z=elevation) with full 360-degree
 *      orbit camera (yaw, pitch, zoom, FOV), 6-plane frustum culling, and ray picking.
 *   4. Single coalesced 32-byte MK_Instance output buffer (two vec4s, no mat4 bloat!)
 *      reconstructed in the vertex shader from (wx, wy, wz, scale, yaw_u16, height_q8).
 *   5. Same ABI wraps cleanly from Rust, Android JNI, Swift, WASM, Vulkan, or GLES3.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Limits & alignment ---- */
#define MK_CACHE_LINE          64u
#define MK_MAX_EVENTS          4096u
#define MK_MAX_LIGHTS          64u
#define MK_MAX_NEIGHBOR        8u
#define MK_MAX_TACTICAL_UNITS  64u
#define MK_TACTICAL_AP_SHOT    4.0f
#define MK_MAX_STEP_HEIGHT     1.5f
#define MK_PI_F                3.14159265358979323846f

/* ---- Simulation modes ---- */
typedef enum MK_Mode {
    MK_MODE_REALTIME = 0, /* 3D action ARPG / twin-stick: continuous movement & projectiles */
    MK_MODE_TACTICAL = 1  /* Wasteland 3 style: cover/LoS/FoW active, paused movement when idle */
} MK_Mode;

/* ---- Entity teams ---- */
enum {
    MK_TEAM_NEUTRAL    = 0,
    MK_TEAM_SQUAD      = 1,
    MK_TEAM_ENEMY      = 2,
    MK_TEAM_PROJECTILE = 3
};

/* ---- Entity hot flags (uint8_t) ---- */
enum {
    MK_ENT_ACTIVE      = 1u << 0,
    MK_ENT_ALIVE       = 1u << 1,
    MK_ENT_IN_COVER    = 1u << 2,
    MK_ENT_FULL_COVER  = 1u << 3,
    MK_ENT_VISIBLE     = 1u << 4,
    MK_ENT_HAS_VISION  = 1u << 5,
    MK_ENT_SELECTABLE  = 1u << 6
};

/* ---- Tile flags (uint8_t) ---- */
enum {
    MK_TILE_WALKABLE      = 1u << 0,
    MK_TILE_LOW_COVER     = 1u << 1, /* Half-height cover: blocks walk, allows sight over it */
    MK_TILE_HIGH_COVER    = 1u << 2, /* Full-height wall: blocks walk & sight */
    MK_TILE_DIFFICULT     = 1u << 3, /* Slows movement (rubble/mud) */
    MK_TILE_DIRTY_ATLAS   = 1u << 4, /* Needs re-bake into cached static 3D terrain mesh */
    MK_TILE_VAULTABLE     = 1u << 5  /* Waist-high cover obstacle units can vault/climb over */
};

/* Cardinal cover directions, used by simulation and UI (bit position == direction index). */
enum {
    MK_COVER_EAST  = 1u << 0,
    MK_COVER_WEST  = 1u << 1,
    MK_COVER_NORTH = 1u << 2,
    MK_COVER_SOUTH = 1u << 3
};

/* Architectural cover/tile style encoded in the upper byte (alpha) of tile_colors[].
 * 0x00 = unset/default; 0xFF = AUTO (100% backward-compatible for existing games). */
enum {
    MK_TSTYLE_AUTO         = 0xFF,
    MK_TSTYLE_BARS         = 0xFE, /* Iron prison bars / security rail */
    MK_TSTYLE_CONSOLE      = 0xFD, /* Angled industrial CRT terminal workstation */
    MK_TSTYLE_MEDCHEST     = 0xFC, /* Medical supply trauma chest with white cross */
    MK_TSTYLE_BUNK         = 0xFB, /* Steel-framed detention bunk / cot */
    MK_TSTYLE_DRAIN_STASH  = 0xFA, /* Recessed iron floor drain grate + damp breaker box */
    MK_TSTYLE_PUMP         = 0xF9, /* Horizontal cistern water pump / pressure tank */
    MK_TSTYLE_SANDBAG_WALL = 0xF8, /* Concrete jersey barrier topped with stacked sandbags */
    MK_TSTYLE_PALLET       = 0xF7, /* Slatted timber harbor pallet with strapped cargo */
    MK_TSTYLE_STEAM_VALVE  = 0xF6, /* Vertical riveted steam pipe manifold & spoked red valve */
    MK_TSTYLE_FORGE_MACH   = 0xF5, /* Riveted foundry furnace / transformer cooling housing */
    MK_TSTYLE_STALL        = 0xF4, /* Connected bazaar counter/canopy or merchant handcart */
    MK_TSTYLE_SALVAGE      = 0xF3, /* Open steel salvage battery-cell rack */
    MK_TSTYLE_BLAST_SHIELD = 0xF2, /* Sloped flight-deck armored jet-blast deflector */
    MK_TSTYLE_SERVER_RACK  = 0xF1, /* Archive mainframe server cabinet with glowing blade bays */
    MK_TSTYLE_ARCHON_CORE  = 0xF0, /* Sculpted octagonal Archon mainframe crystal spire */
    MK_TSTYLE_CONTAINER    = 0xEF, /* Unified corrugated steel ISO shipping container */
    MK_TSTYLE_PILLAR       = 0xEE  /* Structural concrete column with recessed steel H-beams */
};

#define MK_TILE_RGBA_STYLE(r, g, b, style) \
    (((uint32_t)(style) << 24) | ((uint32_t)((b) & 0xFFu) << 16) | \
     ((uint32_t)((g) & 0xFFu) << 8) | (uint32_t)((r) & 0xFFu))

/* ---- Procedural 3D mesh IDs (unified mega VBO/IBO) ---- */
enum {
    MK_MESH_BOX         = 0,
    MK_MESH_RANGER      = 1,
    MK_MESH_ENEMY       = 2,
    MK_MESH_PROJECTILE  = 3,
    MK_MESH_MARKER      = 4,
    MK_MESH_SPHERE      = 5,
    MK_MESH_DISC        = 6,
    MK_MESH_ALIEN_BUG   = 7,
    MK_MESH_ALIEN_BRUTE = 8,
    MK_MESH_RING        = 9,
    MK_MESH_ALIEN_NEST  = 10,
    MK_MESH_FUEL_BARREL = 11,
    MK_MESH_TURRET      = 12,
    MK_MESH_CIVILIAN    = 13,
    MK_MESH_MEDIC       = 14,
    MK_MESH_TRADER      = 15,
    MK_MESH_LAMP_POST   = 16,
    MK_MESH_CRATE_STACK = 17,
    MK_MESH_PIPE_ARCH   = 18,
    MK_MESH_SANDBAGS    = 19,
    MK_MESH_CONSOLE     = 20,
    MK_MESH_SKIFF       = 21,
    MK_MESH_PET         = 22, /* Direct-tint rounded primitive for effects and older companions */
    MK_MESH_BUDDY_LEAFLET  = 23, /* Complete species meshes with baked colors and connected anatomy */
    MK_MESH_BUDDY_EMBERPUP = 24,
    MK_MESH_BUDDY_BUBBLES  = 25,
    MK_MESH_BUDDY_ZIGGY    = 26,
    MK_MESH_BUDDY_PUFF     = 27,
    MK_MESH_BUDDY_PRISMOTH = 28,
    MK_MESH_COUNT       = 29
};

/* Pack procedural GPU animation parameters into MK_Instance.height_q8 (zero ABI change).
 * Legacy default 256u (0x0100) and 0u both remain strictly static/idle.
 *   bits  0..7 : phase8  (0..255 cycle phase or normalized action progress)
 *   bits  8..13: amp6    (0..63 animation amplitude)
 *   bits 14..15: action2 (0=walk/idle, 1=attack windup/strike, 2=fire recoil+walk, 3=dash/roar) */
static inline uint16_t mk_pack_anim(uint8_t phase8, uint8_t amp6, uint8_t action2) {
    uint16_t v = (uint16_t)(((uint16_t)(action2 & 3u) << 14) |
                            ((uint16_t)(amp6 & 63u) << 8) |
                            (uint16_t)phase8);
    return (v == 256u) ? 257u : v;
}

/* ---- Biomechanical animation clips (16 distinct full/upper-body motions) ---- */
typedef enum MK_AnimClip {
    MK_ANIM_IDLE_CALM   = 0,  /* Relaxed weight shift, calm breathing, low-ready carry */
    MK_ANIM_IDLE_COMBAT = 1,  /* Athletic staggered stance, sighted weapon, alert breathing */
    MK_ANIM_WALK        = 2,  /* Inverted-pendulum walk, zero-slip heel-to-toe roll */
    MK_ANIM_JOG         = 3,  /* Brisk tactical jog, clear forward torso lean & arm drive */
    MK_ANIM_SPRINT      = 4,  /* High-speed athletic lean, high knee lift, sprint carry */
    MK_ANIM_STRAFE      = 5,  /* Lateral tactical side-step with torso locked on aim */
    MK_ANIM_BACKPEDAL   = 6,  /* Cautious rearward stepping with forward-bent knees & aim */
    MK_ANIM_CROUCH      = 7,  /* Anatomical tactical kneel/crouch behind cover */
    MK_ANIM_AIM         = 8,  /* Sighted lean toward target, stabilized head & shoulders */
    MK_ANIM_FIRE_SNAP   = 9,  /* Crisp single-shot shoulder recoil + muzzle climb */
    MK_ANIM_FIRE_BURST  = 10, /* Sustained rhythmic full-auto kick + braced lean */
    MK_ANIM_MELEE       = 11, /* Torso coil windup -> explosive twist strike -> follow-through */
    MK_ANIM_THROW       = 12, /* Overhand shoulder pullback -> arc snap release */
    MK_ANIM_FLINCH      = 13, /* Snappy upper-body stagger reaction on taking damage */
    MK_ANIM_HEAL_USE    = 14, /* Forward lean + reaching hands (med-patch, console, loot) */
    MK_ANIM_DASH        = 15, /* Headfirst dive -> diagonal ukemi shoulder roll -> crouched recovery */
    MK_ANIM_DIVE_COVER  = 16, /* Headfirst leap into deep low cover crouch (wire: clip 15, act 1) */
    MK_ANIM_VAULT       = 17  /* One-hand athletic parkour vault over low cover (wire: clip 15, act 2) */
} MK_AnimClip;

typedef enum MK_AnimStance {
    MK_STANCE_CALM   = 0,
    MK_STANCE_COMBAT = 1,
    MK_STANCE_CROUCH = 2,
    MK_STANCE_AIM    = 3
} MK_AnimStance;

/* Exact shared CPU<->GPU zero-slip stride cycle length (m) & stance duty factor.
 * During stance [0..duty], planted foot moves by -(p)*L_cycle while root moves +p*L_cycle -> 0.000m slip! */
static inline float mk_anim_stride_cycle(uint8_t stride_q) {
    return 0.76f + (float)(stride_q & 15u) * (0.60f / 15.0f);
}
static inline float mk_anim_stance_duty(uint8_t stride_q) {
    return 0.56f - (float)(stride_q & 15u) * (0.16f / 15.0f);
}

/* Pack 32-bit extended biomechanical pose into sorted_inst.entity_id (zero ABI bloat!).
 *   byte 0: torso_twist [-pi/2 .. +pi/2] -> [0..255] (128 = 0 deg)
 *   byte 1: move_angle  [-pi   .. +pi  ] -> [0..255] (128 = 0 deg forward)
 *   byte 2: low4 = MK_AnimClip (0..15), high4 = stride_q (0..15)
 *   byte 3: action_t    [0..1] -> [0..255] */
#define MK_ANIM2_DEFAULT 0x00608080u

static inline uint32_t mk_pack_anim2(float torso_twist_rad, float move_angle_rad,
                                     uint8_t clip_id, uint8_t stride_q, float action_t01) {
    float tw = torso_twist_rad / (MK_PI_F * 0.5f);
    float ma = move_angle_rad / MK_PI_F;
    float at = action_t01;
    uint32_t b0, b1, b2, b3;
    if (tw < -1.0f) tw = -1.0f; else if (tw > 1.0f) tw = 1.0f;
    if (ma < -1.0f) ma = -1.0f; else if (ma > 1.0f) ma = 1.0f;
    if (at <  0.0f) at =  0.0f; else if (at > 1.0f) at = 1.0f;
    b0 = (uint32_t)(tw * 127.0f + 128.5f);
    b1 = (uint32_t)(ma * 127.0f + 128.5f);
    if (b0 > 255u) b0 = 255u;
    if (b1 > 255u) b1 = 255u;
    b2 = ((uint32_t)(stride_q & 15u) << 4) | (uint32_t)(clip_id & 15u);
    b3 = (uint32_t)(at * 255.0f + 0.5f);
    if (b3 > 255u) b3 = 255u;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

/* Cold per-entity biomechanical controller (zero hot-loop L1 cost). */
typedef struct MK_AnimState {
    float    prev_px, prev_py;
    float    prev_hp;
    float    gait_phase;     /* [0..1) distance-locked zero-slip gait phase */
    float    idle_phase;     /* [0..1) per-actor breathing cycle phase */
    float    macro_phase;    /* [0..1) slow ~12s contrapposto weight-shift & gaze cycle */
    float    move_speed;     /* Smoothed planar speed (m/s) */
    float    move_yaw;       /* Smoothed world travel direction (rad) */
    float    prev_move_yaw;  /* Previous tick move_yaw for centripetal turn banking */
    float    turn_bank;      /* Smoothed [-1..+1] turn-in lean rate while moving */
    float    climb_slope;    /* Smoothed [-1..+1] stair ascent (+1) / descent (-1) slope */
    float    climb_target;   /* Instantaneous lookahead stair slope fed by MK_World */
    float    legs_yaw;       /* Lower-body heading (rad) */
    float    aim_yaw;        /* Target upper-body aim heading (rad) */
    float    smooth_aim_yaw; /* Damped natural head/torso follow heading (rad) */
    float    torso_twist;    /* Clamped wrap(smooth_aim_yaw - legs_yaw) (rad) */
    float    move_angle;     /* Local step direction wrap(move_yaw - legs_yaw) (rad) */
    float    crouch_w;       /* Smooth [0..1] crouch/cover blend */
    float    scale;          /* Entity visual scale (default 1.0f) for zero-slip stride */
    float    action_t;       /* Active one-shot action elapsed time (s) */
    float    action_dur;     /* Active one-shot action duration (s) */
    uint32_t seed;           /* Deterministic per-actor tempo/phase offset (survives snap) */
    uint8_t  action_clip;    /* Active one-shot MK_AnimClip (0 if none) */
    uint8_t  stance;         /* MK_AnimStance */
    uint8_t  stride_q;       /* Quantized stride bucket [0..15] */
    uint8_t  active_clip;    /* Resolved MK_AnimClip for this tick */
    uint8_t  aim_override;   /* 1 if mk_anim_set_aim() was called this tick */
    uint8_t  initialized;    /* 1 after first spawn/step */
    uint16_t packed_h;       /* Ready height_q8 */
    uint32_t packed_ext;     /* Ready mk_pack_anim2 word */
} MK_AnimState;

/* ---- Compact damage / hit event (16 bytes) ---- */
typedef struct MK_Event {
    uint32_t attacker_id;
    uint32_t target_id;
    float    damage;
    uint32_t kind; /* 1=hit, 2=kill, 3=blocked_wall, 4=miss */
} MK_Event;

/* ---- Deterministic tactical shot preview ---- */
typedef struct MK_ShotPreview {
    int   valid;
    int   has_los;
    int   in_range;
    int   flanked;
    int   cover_tier;   /* 0=none/flanked, 1=low cover, 2=high cover */
    int   cover_dir;    /* 0=E, 1=W, 2=N, 3=S, -1=no covering direction */
    int   lean_dir;     /* 0=direct, +1=lean left, -1=lean right around adjacent full cover */
    int   high_ground;  /* +1 attacker elevated, -1 target elevated, 0=level */
    float muzzle_x;     /* Actual shot origin after any lean-out */
    float muzzle_y;
    float distance;
    float hit_chance;   /* [0.05 .. 0.95] */
    float expected_dmg;
    float ap_cost;
} MK_ShotPreview;

/* ---- Cold turn-based combat state (never touched in mk_step_fused_soa hot loop) ---- */
typedef struct MK_TacticalState {
    uint32_t active;
    uint32_t round_index;
    uint32_t turn_cursor;
    uint32_t order_count;
    uint32_t order_ids[MK_MAX_TACTICAL_UNITS];
    uint32_t winner_team; /* 0=in progress, MK_TEAM_SQUAD, MK_TEAM_ENEMY, 255=draw */
    uint32_t rng_state;   /* Deterministic xorshift32 state */
} MK_TacticalState;

/* ---- Compact dynamic point light (32 bytes = two vec4s) ---- */
typedef struct MK_Light {
    float wx, wy, wz, radius;
    float r, g, b, intensity;
} MK_Light;

/* ---- Cold entity data (never touched by hot movement/cull pass unless hit/UI) ---- */
typedef struct MK_UnitCold {
    float    max_hp;
    float    damage;
    float    vision_range;
    float    weapon_range;
    float    ap;
    float    max_ap;
    uint32_t owner_id;
    uint16_t archetype;
    uint16_t anim_frame;
} MK_UnitCold;

/* ---- Packed 3D GPU instance (exactly 32 bytes = two vec4 fetches, zero mat4 bloat) ---- */
typedef struct MK_Instance {
    float    wx;          /* World X */
    float    wy;          /* World Y */
    float    wz;          /* World Z (elevation) */
    float    scale;       /* Uniform scale */
    uint16_t yaw_u16;     /* [0..65535] -> [0..2*pi] (0.0055 deg precision) */
    uint16_t mesh_id;     /* MK_MESH_* index in unified mega VBO/IBO */
    uint16_t flags_team;  /* MK_ENT_* in low byte, team in high byte */
    uint16_t height_q8;   /* Q8.8 vertical scale / cover height modifier (256 = 1.0) */
    uint32_t rgba_tint;   /* Packed RGBA color tint */
    uint32_t entity_id;   /* CPU entity ID; renderer upload scratch carries MK_AnimState.packed_ext */
} MK_Instance;

/* ---- Baseline AoS entity (used ONLY by benchmark comparator) ---- */
typedef struct MK_EntityAoS {
    float    px, py, pz;
    float    vx, vy, vz;
    float    yaw;
    float    radius;
    float    hp;
    float    cooldown;
    uint8_t  team;
    uint8_t  flags;
    uint16_t mesh_id;
    uint32_t pad0;
    /* Cold fields interleaved inside the same struct (typical OOP/AoS layout) */
    MK_UnitCold cold;
    uint32_t cell_idx;
    uint32_t cell_next;
    uint8_t  pad_extra[44];
} MK_EntityAoS;

/* ---- True 3D Orbit Camera (Z-up, column-major matrices for GLES3 / Vulkan) ---- */
typedef struct MK_Camera3D {
    float target[3];         /* Focus point on world (X, Y, Z) */
    float yaw;               /* Horizontal orbit angle in radians (0..2*pi) */
    float pitch;             /* Tilt above horizon in radians (~0.30..1.48) */
    float distance;          /* Orbit distance from target */
    float fov_y_rad;         /* Vertical perspective FOV in radians */
    float aspect;            /* Viewport width / height */
    float near_z;            /* Near clip plane (>0) */
    float far_z;             /* Far clip plane */
    float cull_radius_pad;   /* Extra sphere padding for tall meshes/shadows */

    /* Derived by mk_cam_update() */
    float eye[3];
    float forward[3];
    float right[3];
    float up[3];
    float view[16];          /* Column-major */
    float proj[16];          /* Column-major */
    float view_proj[16];     /* Column-major */
    float inv_view_proj[16]; /* Column-major */
    float frustum[6][4];     /* Normalized planes (nx, ny, nz, d): dot(n,p)+d >= 0 is inside */
} MK_Camera3D;

/* ---- World configuration ---- */
typedef struct MK_Config {
    uint32_t max_entities;
    uint32_t map_w;
    uint32_t map_h;
    uint32_t grid_w;      /* Spatial hash width */
    uint32_t grid_h;      /* Spatial hash height */
    float    cell_size;   /* World units per spatial cell */
    uint32_t max_instances;
    uint32_t mode;        /* MK_Mode */
} MK_Config;

/* ---- Per-tick telemetry ---- */
typedef struct MK_Stats {
    uint32_t active_count;
    uint32_t visible_entities;
    uint32_t visible_tiles;
    uint32_t instances_emitted;
    uint32_t events_emitted;
    uint32_t los_rays_cast;
    uint32_t dirty_tiles;
    uint32_t tick_index;
} MK_Stats;

/* ---- Persistent 3D world state (all pointers slice into one caller-owned arena) ---- */
typedef struct MK_World {
    MK_Config   cfg;
    MK_Camera3D cam;
    MK_Stats    stats;

    void     *arena_base;
    size_t    arena_size;
    size_t    arena_used;

    uint32_t  entity_count;
    uint32_t  map_tiles;
    uint32_t  bitset_words; /* uint64_t words for map_tiles bits */
    uint32_t  grid_cells;

    /* Hot 3D SoA arrays (64-byte aligned, touched in fused hot loop) */
    float    *px;
    float    *py;
    float    *pz;
    float    *vx;
    float    *vy;
    float    *vz;
    float    *yaw;
    float    *radius;
    float    *hp;
    float    *cooldown;
    uint8_t  *team;
    uint8_t  *flags;
    uint16_t *mesh_id;
    uint32_t *ent_cell;

    /* Cold arrays (separate slab — never pollutes L1 during spatial/cull passes) */
    MK_UnitCold  *cold;
    MK_AnimState *anim;

    /* Persistent 3D terrain & fog-of-war / dirty-mesh bitsets */
    uint8_t  *tiles;             /* 1 byte flags per tile */
    float    *tile_height;       /* Terrain elevation Z per tile */
    uint64_t *visible_bits;      /* 1 bit per tile (cleared & rebuilt per tick) */
    uint64_t *explored_bits;     /* 1 bit per tile (persistent memory) */
    uint64_t *atlas_dirty_bits;  /* 1 bit per tile (for cached static 3D geometry re-bake) */

    /* Counting-sort CSR spatial grid (100% linear neighbor scans, zero malloc) */
    uint32_t *cell_count;        /* [grid_cells] */
    uint32_t *cell_offset;       /* [grid_cells + 1] */
    uint32_t *cell_cursor;       /* [grid_cells] */
    uint32_t *sorted_ids;        /* [max_entities] */

    /* Compact GPU upload buffer & event ring */
    MK_Instance *instances;      /* [max_instances] */
    MK_Event    *events;         /* [MK_MAX_EVENTS] */
    uint32_t     instance_count;
    uint32_t     event_count;

    /* Inline 2 KB dynamic point-light pool (static world lights + auto projectile/flash lights) */
    MK_Light     lights[MK_MAX_LIGHTS];
    uint32_t     static_light_count;
    uint32_t     light_count;

    /* Zero-alloc stamped A* pathfinding scratch buffers (cold, untouched by hot loop) */
    float    *pf_g;              /* [map_tiles] */
    uint32_t *pf_parent;         /* [map_tiles] */
    uint32_t *pf_seen;           /* [map_tiles] generation stamp */
    uint32_t *pf_closed;         /* [map_tiles] generation stamp */
    uint32_t *pf_heap;           /* [map_tiles] binary min-heap tile ids */
    float    *pf_heap_f;         /* [map_tiles] parallel f-score keys */
    uint32_t  pf_gen;

    /* Cold turn-based combat state */
    MK_TacticalState tactical;

    /* Optional AoS mirror for head-to-head benchmarking */
    MK_EntityAoS *aos_entities;
    uint32_t     *aos_cell_head;
} MK_World;

/* ---- Arena sizing & lifecycle ---- */
size_t mk_required_bytes(const MK_Config *cfg, int include_aos_bench);
int    mk_world_init(MK_World *w, const MK_Config *cfg, void *backing, size_t backing_bytes, int include_aos_bench);
void   mk_world_reset(MK_World *w);

/* ---- Dynamic point lights (zero malloc, L1-resident) ---- */
void mk_clear_static_lights(MK_World *w);
void mk_add_static_light(MK_World *w, float wx, float wy, float wz, float radius, float r, float g, float b, float intensity);
void mk_push_dynamic_light(MK_World *w, float wx, float wy, float wz, float radius, float r, float g, float b, float intensity);

/* ---- 3D Camera controls & frustum culling ---- */
void mk_cam_init_default(MK_Camera3D *c, float tx, float ty, float tz, float aspect);
void mk_cam_update(MK_Camera3D *c);
void mk_cam_orbit(MK_Camera3D *c, float delta_yaw, float delta_pitch);
void mk_cam_zoom(MK_Camera3D *c, float factor);
void mk_cam_pan_local(MK_Camera3D *c, float right_delta, float forward_delta, float map_w, float map_h);
int  mk_cam_pick_ground(const MK_Camera3D *c, float ndc_x, float ndc_y, float plane_z, float out_xyz[3]);
int  mk_frustum_sphere_visible(const MK_Camera3D *c, float wx, float wy, float wz, float radius);

/* ---- Map, elevation & fog-of-war helpers ---- */
static inline void mk_bitset_set(uint64_t *bits, uint32_t idx) {
    bits[idx >> 6] |= (UINT64_C(1) << (idx & 63u));
}
static inline int mk_bitset_test(const uint64_t *bits, uint32_t idx) {
    return (int)((bits[idx >> 6] >> (idx & 63u)) & UINT64_C(1));
}
void    mk_set_tile(MK_World *w, uint32_t tx, uint32_t ty, uint8_t tile_flags);
void    mk_set_tile_height(MK_World *w, uint32_t tx, uint32_t ty, float height_z);
uint8_t mk_get_tile(const MK_World *w, int32_t tx, int32_t ty);
float   mk_get_tile_height(const MK_World *w, int32_t tx, int32_t ty);
int     mk_is_stair_edge(const MK_World *w, int32_t hi_x, int32_t hi_y, int32_t lo_x, int32_t lo_y);
float   mk_sample_ground_z(const MK_World *w, float wx, float wy);

/* ---- Entity spawning ---- */
uint32_t mk_spawn_entity(
    MK_World *w,
    float px, float py, float pz,
    float vx, float vy, float vz,
    float radius, float hp,
    float vision_range,
    uint8_t team, uint8_t flags,
    uint16_t mesh_id,
    uint16_t archetype
);

/* ---- Mirror SoA -> AoS so benchmark starts from identical state ---- */
void mk_sync_soa_to_aos(MK_World *w);

/* ---- Core 3D simulation kernels ---- */
void mk_step_fused_soa(MK_World *w, float dt);     /* Optimized monokernel SoA + CSR + 3D cull */
void mk_step_baseline_aos(MK_World *w, float dt);  /* Naive multi-pass AoS baseline */

/* ---- Biomechanical animation controller (automatic in mk_step_fused_soa) ---- */
/* Standalone state API also drives overlay characters that are not MK_World entities. */
void mk_anim_state_init(MK_AnimState *a, float px, float py, float hp, float yaw_rad, uint32_t seed);
void mk_anim_state_snap(MK_AnimState *a, float px, float py, float hp, float yaw_rad);
void mk_anim_state_set_stance(MK_AnimState *a, uint8_t stance);
void mk_anim_state_set_aim(MK_AnimState *a, float aim_yaw_rad);
void mk_anim_state_set_scale(MK_AnimState *a, float scale);
void mk_anim_state_set_climb(MK_AnimState *a, float climb_slope);
void mk_anim_state_trigger(MK_AnimState *a, uint8_t clip_id, float duration_sec);
void mk_anim_state_update(MK_AnimState *a, uint16_t mesh_id, uint8_t team, uint8_t flags,
                          float px, float py, float hp, float yaw_rad, float dt);
void mk_anim_state_write_instance(const MK_AnimState *a, MK_Instance *out);

void mk_anim_update_all(MK_World *w, float dt);
void mk_anim_set_stance(MK_World *w, uint32_t id, uint8_t stance);
void mk_anim_set_aim(MK_World *w, uint32_t id, float aim_yaw_rad);
void mk_anim_set_scale(MK_World *w, uint32_t id, float scale);
void mk_anim_trigger(MK_World *w, uint32_t id, uint8_t clip_id, float duration_sec);
void mk_anim_snap_pose(MK_World *w, uint32_t id);

/* ---- Utility: deterministic FNV-1a state hash ---- */
uint64_t mk_world_hash(const MK_World *w);
uint64_t mk_aos_hash(const MK_World *w);

/* ---- Utility: mark static 3D terrain mesh clean after GPU re-bake ---- */
void mk_clear_dirty_atlas_bits(MK_World *w);

/* ---- Utility: temporarily reveal FoW circle (flares, blasts, muzzle flashes) ---- */
void mk_reveal_circle(MK_World *w, float wx, float wy, float radius);

/* ---- Deterministic 3D LoS, zero-alloc A* pathfinding, & tactical turn combat ---- */
int      mk_has_los_3d(const MK_World *w, float x0, float y0, float z0, float x1, float y1, float z1);
uint8_t  mk_cover_direction_mask(const MK_World *w, int32_t tx, int32_t ty);
int      mk_cover_tier_toward(const MK_World *w, float target_x, float target_y,
                              float from_x, float from_y, int *out_dir);
int      mk_shot_los(const MK_World *w, float ax, float ay, float az,
                     float tx, float ty, float tz, float *out_muzzle_x, float *out_muzzle_y,
                     int *out_lean_dir);
int      mk_can_vault_between(const MK_World *w, int32_t ax, int32_t ay, int32_t bx, int32_t by);
uint32_t mk_find_path(MK_World *w, int32_t sx, int32_t sy, int32_t gx, int32_t gy,
                      int32_t *out_xy, uint32_t max_steps, float *out_cost);
int      mk_calc_shot_preview(const MK_World *w, uint32_t attacker_id, uint32_t target_id, MK_ShotPreview *out);
void     mk_tactical_start(MK_World *w, uint32_t seed);
uint32_t mk_tactical_active_unit(const MK_World *w);
int      mk_tactical_move(MK_World *w, uint32_t unit_id, int32_t gx, int32_t gy);
int      mk_tactical_attack(MK_World *w, uint32_t attacker_id, uint32_t target_id);
int      mk_tactical_end_turn(MK_World *w);
int      mk_tactical_step_enemy_ai(MK_World *w, uint32_t unit_id);

#ifdef __cplusplus
}
#endif

#endif /* MONOKERNEL_H */
